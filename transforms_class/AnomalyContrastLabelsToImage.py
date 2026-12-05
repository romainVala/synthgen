import hashlib
import logging
import random
from typing import Dict, List, Optional, Sequence, Union

import torch
import torchio as tio

from transforms_class.anomaly_contrast import (
    DEFAULT_PAIRS,
    DEFAULT_ROLES,
    compute_hosts,
    constrain_means,
    feasible_delta_cap,
    gaps,
    lesion_pairs,
)
from transforms_class.contrast_graph import check_allocation, to_discrete
from utils.logger import BLUE, RESET, YELLOW, configure_logging

logger = logging.getLogger(__name__)


class AnomalyContrastLabelsToImage(tio.RandomLabelsToImage):
    """Random label-to-image with a guaranteed visibility of the anomalies.

    Each anomaly class is contrasted with its host tissue (healthy labels under it, from
    ``__label_without_lesionLowRes``) and with the other classes of the same lesion; the
    pairs that matter are chosen per sub-type (``pairs``, see
    :mod:`transforms_class.anomaly_contrast`). Healthy/healthy pairs stay free.

    Parameters
    ----------
    min_gap : minimal intensity gap, relative to the range of ``default_mean``
        (number or [min, max] drawn per subject). Capped so that a solution always exists.
    pairs : {sub-type: [[role, role], ...]}; roles from ``roles``, ``host``, ``*``.
        ``default`` is used for the sub-types not listed.
    roles : {role: [name patterns]} (anomaly label name -> role).
    host_min_fraction : hosts covering less than this fraction of an anomaly are ignored
        (0: every host).
    apply_constraint : False keeps the free draw (comparison), the gaps are still reported.
    same_contrast_across_pools : generate.py draws the tissue intensities once (first pool) and
        reuses them for the other pools (``subject["imposed_means"]``); bias / noise / Perlin
        stay independent draws. Default True (False: one contrast per pool).
    qc / qc_band : CNR of every contrasted pair measured on the final image (generate.py).

    Input keys (filled by generate.py): ``anomaly_lesions`` (list of
    ``{"subtype", "labels": {synth value: name}}``), ``label_bin`` (discrete pooled map),
    ``__label_without_lesionLowRes``. Output: ``contrast_info`` (draw, hosts, pairs, gaps).
    """

    def __init__(
        self,
        min_gap: Union[float, Sequence[float]] = (0.15, 0.25),
        pairs: Optional[Dict[str, List]] = None,
        roles: Optional[Dict[str, List[str]]] = None,
        host_min_fraction: float = 0.0,
        apply_constraint: bool = True,
        healthy_key: str = "__label_without_lesionLowRes",
        discrete_key: str = "label_bin",
        qc: bool = True,
        qc_band: int = 3,
        qc_min_cnr: Optional[float] = None,
        qc_max_retry: int = 0,
        same_contrast_across_pools: bool = True,
        verbose_dev: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.min_gap = min_gap
        self.pairs = {**DEFAULT_PAIRS, **(pairs or {})}
        self.roles = roles or DEFAULT_ROLES
        self.host_min_fraction = host_min_fraction
        self.apply_constraint = apply_constraint
        self.healthy_key = healthy_key
        self.discrete_key = discrete_key
        self.qc = qc
        self.qc_band = qc_band
        self.qc_min_cnr = qc_min_cnr
        self.qc_max_retry = qc_max_retry
        self.same_contrast_across_pools = same_contrast_across_pools
        configure_logging(dev_mode=verbose_dev, module_name=__name__)
        self.args_names = ["label_key", "image_key", "used_labels", "ignore_background", "discretize",
                           "min_gap", "host_min_fraction", "apply_constraint"]

    def resolve_anatomy(self, name_map: Dict) -> None:  # names handled through anomaly_lesions
        return

    # ------------------------------------------------------------------
    def _labels(self, label_map):
        if label_map.shape[0] == 1 and bool(label_map.eq(label_map.float().round()).all()):
            labels = label_map.unique().long().tolist()
        elif self.discretize:
            max_label, arg = label_map.max(dim=0)
            labels = arg[max_label > 0].unique().long().tolist()
        else:
            labels = list(range(label_map.shape[0]))
        return [l for l in labels if l != -1]

    def compute_means(self, subject, labels):
        lo, hi = float(self.default_mean[0]), float(self.default_mean[1])
        mu0, stds = {}, {}
        imposed = subject.get("imposed_means")
        for label in labels:  # free draw (global random stream, as tio.RandomLabelsToImage)
            if imposed and int(label) in imposed["means"]:
                mu0[label], stds[label] = imposed["means"][int(label)], imposed["stds"][int(label)]
            else:
                mu0[label], stds[label] = self.get_params(label)
        lesions = subject.get("anomaly_lesions") or []
        anomaly = sorted({int(v) for les in lesions for v in les["labels"]})
        info = {"lo": lo, "hi": hi, "anomaly_labels": anomaly, "apply_constraint": self.apply_constraint}
        if not anomaly or self.healthy_key not in subject:
            info["method"] = "no_anomaly"
            info["means_all"] = {int(l): round(float(mu0[l]), 4) for l in labels}
            info["stds_all"] = {int(l): round(float(stds[l]), 4) for l in labels}
            return mu0, stds, info
        lab = to_discrete(subject[self.discrete_key].data if self.discrete_key in subject
                          else subject[self.label_key].data)
        healthy = to_discrete(subject[self.healthy_key].data)
        hosts = compute_hosts(lab, healthy, anomaly, self.host_min_fraction)
        edges, edge_info = lesion_pairs(lesions, hosts, self.pairs, self.roles)
        edges = [e for e in edges if e[0] in mu0 and e[1] in mu0]

        # local generator seeded by the free draw: global stream identical with / without constraint
        seed = int(hashlib.md5(repr(sorted(mu0.items())).encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        g = self.min_gap
        gap_rel = float(g) if isinstance(g, (int, float)) else rng.uniform(float(g[0]), float(g[1]))
        delta = gap_rel * (hi - lo)
        cap = feasible_delta_cap(edges, lo, hi) * 0.999 if edges else float("inf")
        delta_used = min(delta, cap)
        if imposed:  # same intensities as the first pool (already constrained there)
            mu, method = dict(mu0), "imposed_from_first_pool"
        elif self.apply_constraint:
            mu, method = constrain_means(mu0, anomaly, edges, delta_used, lo, hi, rng)
        else:
            mu, method = dict(mu0), "unconstrained"
        violations = check_allocation(mu, edges, delta_used)
        moved = {int(l): [round(mu0[l], 4), round(mu[l], 4)] for l in mu if abs(mu[l] - mu0[l]) > 1e-9}
        info.update({
            "delta_rel_drawn": round(gap_rel, 4), "delta": round(delta_used, 4), "delta_cap": round(cap, 4),
            "method": method, "lesions": lesions,
            "hosts": {int(a): {int(h): round(f, 3) for h, f in hs.items()} for a, hs in hosts.items()},
            "edges": [list(e) for e in edges], "pairs": edge_info,
            "means_free": {int(l): round(mu0[l], 4) for e in edges for l in e},
            "means": {int(l): round(mu[l], 4) for e in edges for l in e},
            "gaps_free": gaps(mu0, edges), "gaps": gaps(mu, edges),
            "moved": moved, "violations": [list(v) for v in violations],
            # every tissue (final draw), for the metrics
            "means_all": {int(l): round(float(mu[l]), 4) for l in labels},
            "stds_all": {int(l): round(float(stds[l]), 4) for l in labels},
        })
        logger.info("%s[AnomalyContrast]%s delta=%.3f (drawn %.3f, cap %.3f) | %d pairs, %d free violations, "
                    "method=%s, moved %s", BLUE, RESET, delta_used, delta, cap, len(edges),
                    len(check_allocation(mu0, edges, delta_used)), method, sorted(moved))
        if violations and self.apply_constraint:
            logger.warning("%s[AnomalyContrast]%s violations %s", YELLOW, RESET, violations)
        return mu, stds, info

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        if self.label_key is None:
            self.label_key = "label"
        label_map = subject[self.label_key].data
        labels = self._labels(label_map)
        mu, stds, info = self.compute_means(subject, labels)
        if label_map.shape[0] > 1:
            # partial volumes (float fractions, or uint8 counts with subject["pv_scale"]): rendered here
            # channel by channel, same model as tio.LabelsToImage (sum_c w_c * N(mu_c, std_c)) without
            # any full-size 4D float copy (0.5 mm from 0.25 mm labels)
            scale = float(subject.get("pv_scale") or 1.0)
            image = torch.zeros(label_map.shape[1:], dtype=torch.float32)
            for c in labels:
                if self.ignore_background and c == 0:
                    continue
                w = label_map[c]
                m = w > 0
                if not bool(m.any()):
                    continue
                wv = w[m].float() / scale
                image[m] += wv * (torch.randn(wv.shape) * stds[c] + mu[c])
            transformed = subject
            transformed.add_image(tio.ScalarImage(tensor=image[None], affine=subject[self.label_key].affine),
                                  self.image_key)
            transformed["contrast_info"] = info
            return transformed
        arguments = {
            "label_key": self.label_key,
            "mean": [mu[l] for l in labels],
            "std": [stds[l] for l in labels],
            "image_key": self.image_key,
            "used_labels": self.used_labels,
            "discretize": self.discretize,
            "ignore_background": self.ignore_background,
        }
        if hasattr(self, "add_include_exclude"):        # torchio <= 0.19 (fork used in production)
            arguments = self.add_include_exclude(arguments)
        elif hasattr(self, "_get_base_args"):           # recent torchio
            arguments.update(self._get_base_args())
        transformed = tio.LabelsToImage(**arguments)(subject)
        transformed["contrast_info"] = info
        return transformed
