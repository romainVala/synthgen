"""
Visibility of the anomalies in the random contrast (plan v2: no global adjacency graph).

Pairs to contrast
-----------------
* every anomaly class against its **host tissue**: the healthy labels found under
  the anomaly voxels in ``__label_without_lesion`` (histogram, all hosts kept unless
  ``host_min_fraction`` > 0);
* the classes of the **same lesion** against each other.

Which pairs matter depends on the sub-type (a meningioma has no necrosis vs ring
question, a glioblastoma has): the pairs are given per sub-type with *roles*
(``core``, ``enhancing``, ``necrosis``, ``calcification``, ``edema``, ``ms`` ...,
``host`` for the host tissues of the other side, ``*`` for every role of the lesion).

Sampling
--------
The healthy and anomaly means are first drawn freely (same draw as
``ContrastLabelsToImage.draw_free``).  The constraint is then imposed *after* this draw,
changing as little as possible:

1. healthy tissues fixed; anomaly classes placed one by one (most constrained
   first): the free value is kept when it is admissible, otherwise a value is drawn
   uniformly in the admissible set ``[lo, hi]`` minus ``]mu_j - delta, mu_j + delta[``;
2. if no admissible value exists (many hosts with spread intensities, e.g. the 50
   WM sub-labels of synth_col=label), the hosts are released too and the joint
   sequential sampler of :mod:`contrast_graph` is used (colouring fallback: always
   feasible since ``delta`` is capped by the greedy colouring of the pair graph).

The local random generator is seeded from the free draw, so that the global random
stream (and therefore every later transform: bias, noise ...) is the same with and
without the constraint: the two images differ only by the moved intensities.
"""
from __future__ import annotations

import fnmatch
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from .contrast_graph import (
    _admissible,
    _uniform_in,
    check_allocation,
    max_feasible_delta,
    sample_contrasted_means,
)

Edge = Tuple[int, int]

#: role of an anomaly label, from its name (fnmatch patterns, first match wins)
DEFAULT_ROLES = {
    "core": ["Tumor_core", "Tumor_cyst"],
    "enhancing": ["Tumor_enhancing"],
    "necrosis": ["Tumor_necrosis"],
    "calcification": ["Tumor_calcification"],
    "edema": ["edema_*", "*Edema*"],
    "ms": ["Lesion_MS*"],
    "stroke": ["Stroke_*"],
}

#: pairs to contrast per sub-type (roles). "host" = host tissues of the other side,
#: "*" = every role present in the lesion. "default" for the sub-types not listed.
DEFAULT_PAIRS = {
    "default": [["*", "host"], ["*", "*"]],
}


def role_of(name: str, roles: Dict[str, Sequence[str]]) -> str:
    for role, pats in roles.items():
        if any(fnmatch.fnmatch(name, p) for p in pats):
            return role
    return name


def compute_hosts(lesion_map: torch.Tensor, healthy_map: torch.Tensor, anomaly: Iterable[int],
                  host_min_fraction: float = 0.0, ignore: Iterable[int] = (0,)) -> Dict[int, Dict[int, float]]:
    """Host tissues of each anomaly label: histogram of the healthy labels under it.

    Returns {anomaly: {host: fraction of the anomaly voxels}} (fractions >= host_min_fraction).
    """
    lab = lesion_map.reshape(-1).long()
    hea = healthy_map.reshape(-1).long()
    ano = {int(a) for a in anomaly}
    ign = {int(i) for i in ignore} | ano
    out: Dict[int, Dict[int, float]] = {}
    for a in sorted(ano):
        m = lab == a
        n = int(m.sum())
        if n == 0:
            continue
        vals, cnt = torch.unique(hea[m], return_counts=True)
        hosts = {int(v): c / n for v, c in zip(vals.tolist(), cnt.tolist())
                 if int(v) not in ign and c / n >= host_min_fraction}
        out[a] = dict(sorted(hosts.items(), key=lambda kv: -kv[1]))
    return out


def lesion_pairs(lesions: Sequence[Dict], hosts: Dict[int, Dict[int, float]],
                 pairs_cfg: Dict[str, List], roles: Dict[str, Sequence[str]]) -> Tuple[List[Edge], List[Dict]]:
    """Edges (label pairs, in synth values) to contrast, with their origin.

    ``lesions``: one dict per inserted lesion, ``{"subtype": str, "labels": {value: name}}``.
    """
    edges: Dict[Edge, Dict] = {}
    for les in lesions:
        sub = les.get("subtype") or les.get("type") or "default"
        cfg = pairs_cfg.get(sub, pairs_cfg.get("default", DEFAULT_PAIRS["default"]))
        by_role: Dict[str, List[int]] = {}
        for v, name in les["labels"].items():
            if int(v) in hosts:  # present in the (pooled) label map
                by_role.setdefault(role_of(name, roles), []).append(int(v))

        def expand(r):
            if r == "*":
                return [v for vs in by_role.values() for v in vs]
            return by_role.get(r, [])

        for r1, r2 in cfg:
            if r2 == "host" or r1 == "host":
                r = r1 if r2 == "host" else r2
                for a in expand(r):
                    for h in hosts.get(a, {}):
                        e = (min(a, h), max(a, h))
                        edges.setdefault(e, {"pair": list(e), "kind": "host", "roles": [r, "host"],
                                             "subtype": sub, "host_fraction": round(hosts[a][h], 3)})
            else:
                for a in expand(r1):
                    for b in expand(r2):
                        if a == b:
                            continue
                        e = (min(a, b), max(a, b))
                        edges.setdefault(e, {"pair": list(e), "kind": "lesion", "roles": [r1, r2], "subtype": sub})
    return sorted(edges), [edges[e] for e in sorted(edges)]


def _neighbours(edges: Sequence[Edge]) -> Dict[int, Set[int]]:
    nb: Dict[int, Set[int]] = {}
    for a, b in edges:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    return nb


def place_anomalies(mu0: Dict[int, float], anomaly: Sequence[int], edges: Sequence[Edge], delta: float,
                    lo: float, hi: float, rng: random.Random, max_restarts: int = 20) -> Optional[Dict[int, float]]:
    """Stage 1: healthy fixed, anomaly values kept when admissible, else redrawn.

    Returns the means or None when some anomaly has no admissible value."""
    ano = [a for a in anomaly if a in mu0]
    nb = _neighbours(edges)
    for attempt in range(max_restarts):
        mu = dict(mu0)
        placed: Set[int] = set()
        todo = [a for a in ano if nb.get(a)]
        ok = True
        while todo:
            # most constrained first: fixed (healthy) + placed neighbours, then degree
            def key(l):
                return (sum(1 for j in nb[l] if j not in ano or j in placed), len(nb[l]), rng.random())
            a = max(todo, key=key)
            todo.remove(a)
            forb = [(mu[j] - delta, mu[j] + delta) for j in nb[a] if (j not in ano or j in placed) and j in mu]
            iv = _admissible(forb, lo, hi)
            if not iv:
                ok = False
                break
            keep = attempt == 0 and any(x <= mu0[a] <= y for x, y in iv)
            mu[a] = mu0[a] if keep else _uniform_in(iv, rng)
            placed.add(a)
        if ok:
            return mu
    return None


def constrain_means(mu0: Dict[int, float], anomaly: Sequence[int], edges: Sequence[Edge], delta: float,
                    lo: float, hi: float, rng: random.Random) -> Tuple[Dict[int, float], str]:
    """Impose |mu_a - mu_b| >= delta on ``edges`` after the free draw ``mu0``."""
    if not edges:
        return dict(mu0), "free"
    if not check_allocation(mu0, edges, delta):
        return dict(mu0), "already_ok"
    mu = place_anomalies(mu0, anomaly, edges, delta, lo, hi, rng)
    if mu is not None:
        return mu, "anomaly_only"
    labels = sorted({l for e in edges for l in e})
    mu, method = sample_contrasted_means(labels, edges, delta, lo, hi, init=mu0, rng=rng)
    out = dict(mu0)
    out.update(mu)
    return out, "hosts_released_" + method


def gaps(mu: Dict[int, float], edges: Sequence[Edge]) -> Dict[str, float]:
    return {f"{a}-{b}": round(abs(mu[a] - mu[b]), 4) for a, b in edges}


def feasible_delta_cap(edges: Sequence[Edge], lo: float, hi: float) -> float:
    labels = sorted({l for e in edges for l in e})
    return max_feasible_delta(labels, edges, lo, hi)
