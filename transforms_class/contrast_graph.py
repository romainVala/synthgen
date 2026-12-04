"""
Graph-constrained intensity sampling and contrast QC.

Pure numpy / torch helpers used by :class:`GraphContrastLabelsToImage`.

Principle
---------
1. The label pairs that must be contrasted are the pairs that are actually
   adjacent in the label map (6-connectivity), restricted to pairs involving at
   least one anomaly label.  Nothing has to be declared by the anomaly
   transforms.
2. Means are drawn label by label (most constrained first, DSATUR-like order)
   uniformly in the admissible set: [lo, hi] minus the open intervals
   ]mu_j - delta, mu_j + delta[ of already placed neighbours.
3. delta is capped by the graph: with k colours from a greedy colouring a
   solution always exists when delta <= (hi - lo) / (k - 1).  If the sequential
   draw fails after ``max_restarts`` the colouring solution is used, so a valid
   allocation is always returned.
"""
from __future__ import annotations

import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

Edge = Tuple[int, int]


# ---------------------------------------------------------------------------
# Adjacency
# ---------------------------------------------------------------------------
def to_discrete(label_map: torch.Tensor) -> torch.Tensor:
    """Return a 3D integer label volume from a (1,X,Y,Z) or one-hot (C,X,Y,Z) map."""
    if label_map.dim() == 4 and label_map.shape[0] > 1:
        return label_map.argmax(dim=0)
    return label_map.reshape(label_map.shape[-3:]).round().long()


def label_adjacency(labels: torch.Tensor, min_contact: int = 1) -> Dict[Edge, int]:
    """Count 6-connected contacts between distinct labels.

    Parameters
    ----------
    labels : (X,Y,Z) integer tensor
    min_contact : minimal number of contact faces for a pair to be kept

    Returns
    -------
    dict {(a, b): n_contacts} with a < b
    """
    lab = labels.long()
    counts: Dict[Edge, int] = {}
    for dim in range(3):
        a = lab.narrow(dim, 0, lab.shape[dim] - 1).reshape(-1)
        b = lab.narrow(dim, 1, lab.shape[dim] - 1).reshape(-1)
        diff = a != b
        if not diff.any():
            continue
        lo = torch.minimum(a[diff], b[diff])
        hi = torch.maximum(a[diff], b[diff])
        pairs, n = torch.unique(torch.stack([lo, hi], 1), dim=0, return_counts=True)
        for (x, y), c in zip(pairs.tolist(), n.tolist()):
            counts[(x, y)] = counts.get((x, y), 0) + c
    return {k: v for k, v in counts.items() if v >= min_contact}


def anomaly_edges(adjacency: Dict[Edge, int], anomaly_labels: Iterable[int],
                  ignore_labels: Iterable[int] = ()) -> List[Edge]:
    """Keep the adjacent pairs where at least one label is an anomaly."""
    ano = set(int(a) for a in anomaly_labels)
    ign = set(int(a) for a in ignore_labels)
    return sorted(e for e in adjacency
                  if (e[0] in ano or e[1] in ano) and e[0] not in ign and e[1] not in ign)


# ---------------------------------------------------------------------------
# Graph colouring / delta cap
# ---------------------------------------------------------------------------
def _neighbours(labels: Sequence[int], edges: Sequence[Edge]) -> Dict[int, Set[int]]:
    nb = {int(l): set() for l in labels}
    for i, j in edges:
        nb.setdefault(i, set()).add(j)
        nb.setdefault(j, set()).add(i)
    return nb


def greedy_colouring(labels: Sequence[int], edges: Sequence[Edge]) -> Dict[int, int]:
    """DSATUR greedy colouring. Returns {label: colour}."""
    nb = _neighbours(labels, edges)
    colour: Dict[int, int] = {}
    todo = set(nb)
    while todo:
        def sat(l):
            return (len({colour[j] for j in nb[l] if j in colour}), len(nb[l]), -l)
        l = max(todo, key=sat)
        used = {colour[j] for j in nb[l] if j in colour}
        c = 0
        while c in used:
            c += 1
        colour[l] = c
        todo.remove(l)
    return colour


def max_feasible_delta(labels: Sequence[int], edges: Sequence[Edge],
                       lo: float = 0.0, hi: float = 1.0) -> float:
    """Largest delta for which the colouring construction is guaranteed to work."""
    if not edges:
        return float("inf")
    k = max(greedy_colouring(labels, edges).values()) + 1
    return (hi - lo) / max(k - 1, 1)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def _admissible(forbidden: List[Tuple[float, float]], lo: float, hi: float) -> List[Tuple[float, float]]:
    iv = [(lo, hi)]
    for a, b in sorted(forbidden):
        new = []
        for x, y in iv:
            if b <= x or a >= y:
                new.append((x, y))
                continue
            if a > x:
                new.append((x, a))
            if b < y:
                new.append((b, y))
        iv = new
    return iv


def _uniform_in(iv: List[Tuple[float, float]], rng: random.Random) -> float:
    lens = [b - a for a, b in iv]
    tot = sum(lens)
    if tot <= 0:
        return iv[rng.randrange(len(iv))][0]
    r = rng.uniform(0, tot)
    for (a, b), L in zip(iv, lens):
        if r <= L:
            return a + r
        r -= L
    return iv[-1][1]


def _colouring_solution(labels, edges, delta, lo, hi, rng, init):
    """Always-valid fallback: spaced levels per colour, random permutation."""
    colour = greedy_colouring(labels, edges)
    k = max(colour.values()) + 1 if colour else 1
    slack = (hi - lo) - (k - 1) * delta
    slack = max(slack, 0.0)
    # k sorted uniform points with min gap delta (stick trick)
    base = sorted(rng.uniform(0, slack) for _ in range(k))
    levels = [lo + b + i * delta for i, b in enumerate(base)]
    perm = list(range(k))
    rng.shuffle(perm)
    mu = dict(init)
    for l, c in colour.items():
        mu[l] = levels[perm[c]]
    return mu


def sample_contrasted_means(labels: Sequence[int], edges: Sequence[Edge], delta: float,
                            lo: float = 0.0, hi: float = 1.0,
                            init: Optional[Dict[int, float]] = None,
                            max_restarts: int = 50,
                            rng: Optional[random.Random] = None) -> Tuple[Dict[int, float], str]:
    """Draw one mean per label so that |mu_i - mu_j| >= delta for every edge.

    Labels not involved in any edge keep their value from ``init`` (or a uniform
    draw).  Returns (means, method) with method in {"free", "sequential",
    "colouring"}.
    """
    rng = rng or random
    labels = [int(l) for l in labels]
    mu0 = {l: (init[l] if init and l in init else rng.uniform(lo, hi)) for l in labels}
    if not edges:
        return mu0, "free"
    nb = _neighbours(labels, edges)
    constrained = [l for l in labels if nb.get(l)]
    for _ in range(max_restarts):
        mu = {l: v for l, v in mu0.items() if l not in constrained}
        placed: Set[int] = set()
        todo = set(constrained)
        ok = True
        while todo:
            def key(l):
                return (sum(1 for j in nb[l] if j in placed), len(nb[l]), rng.random())
            l = max(todo, key=key)
            todo.remove(l)
            forb = [(mu[j] - delta, mu[j] + delta) for j in nb[l] if j in placed]
            iv = _admissible(forb, lo, hi)
            if not iv:
                ok = False
                break
            mu[l] = _uniform_in(iv, rng)
            placed.add(l)
        if ok:
            return mu, "sequential"
    return _colouring_solution(constrained, edges, delta, lo, hi, rng, mu0), "colouring"


def check_allocation(mu: Dict[int, float], edges: Sequence[Edge], delta: float) -> List[Edge]:
    return [(i, j) for i, j in edges if abs(mu[i] - mu[j]) < delta - 1e-9]


# ---------------------------------------------------------------------------
# QC on the rendered image (Rose-like contrast-to-noise ratio)
# ---------------------------------------------------------------------------
def _dilate(mask: np.ndarray, it: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, iterations=it) if it > 0 else mask


def contrast_qc(image: torch.Tensor, labels: torch.Tensor, edges: Sequence[Edge],
                band: int = 3, gap: int = 1, min_voxels: int = 10) -> List[dict]:
    """Measure the contrast of each edge on the final image.

    For a pair (i, j): the voxels of i lying within ``band`` voxels of j (and
    symmetrically), skipping the first ``gap`` voxels to avoid partial volume.
    CNR = |median_i - median_j| / sigma, with sigma the pooled robust std
    (1.4826 * MAD) of the two sides.  This is the Rose criterion measured
    against the local variation of the two tissues, as in Pathology-Randomizer.
    """
    img = image.reshape(image.shape[-3:]).detach().cpu().float().numpy()
    lab = labels.reshape(labels.shape[-3:]).detach().cpu().numpy()
    out = []
    for i, j in edges:
        mi, mj = lab == i, lab == j
        if not mi.any() or not mj.any():
            continue
        # work on the bounding box of the smaller label (+ band): fast on large volumes
        small = mi if mi.sum() <= mj.sum() else mj
        nz = np.nonzero(small)
        box = tuple(slice(max(0, int(a.min()) - band - 1), int(a.max()) + band + 2) for a in nz)
        mi, mj = mi[box], mj[box]
        img_b = img[box]
        near_j = _dilate(mj, band) & ~_dilate(mj, gap)
        near_i = _dilate(mi, band) & ~_dilate(mi, gap)
        si, sj = img_b[mi & near_j], img_b[mj & near_i]
        if si.size < min_voxels or sj.size < min_voxels:
            si, sj = img_b[mi], img_b[mj]
        if si.size < 2 or sj.size < 2:
            continue
        medi, medj = float(np.median(si)), float(np.median(sj))
        madi = 1.4826 * float(np.median(np.abs(si - medi)))
        madj = 1.4826 * float(np.median(np.abs(sj - medj)))
        sigma = float(np.sqrt(0.5 * (madi ** 2 + madj ** 2)))
        cnr = abs(medi - medj) / sigma if sigma > 1e-8 else float("inf")
        out.append({"pair": [int(i), int(j)], "median": [medi, medj], "sigma": sigma,
                    "cnr": cnr, "n": [int(si.size), int(sj.size)]})
    return out
