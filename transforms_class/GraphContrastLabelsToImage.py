import logging
import random
from typing import Dict, List, Optional, Sequence, Union

import torch
import torchio as tio

from transforms_class import LabelTransform
from transforms_class.contrast_graph import (
    anomaly_edges,
    check_allocation,
    label_adjacency,
    max_feasible_delta,
    sample_contrasted_means,
    to_discrete,
)
from utils.logger import BLUE, GREEN, RESET, YELLOW, configure_logging

logger = logging.getLogger(__name__)


class GraphContrastLabelsToImage(tio.RandomLabelsToImage):
    """Label-to-image with a guaranteed contrast between adjacent anomaly labels.

    Replaces ``RandomLabelsToImageConstraint``. The pairs to contrast are not
    declared: they are the label pairs that touch each other in the label map
    (6-connectivity, at least ``min_contact`` faces) and involve at least one
    anomaly label. Healthy/healthy pairs keep a free random draw.

    The contrast ``delta`` is drawn per subject:

    * ``contrast_mode="rose"``: ``delta = k * rose_sigma`` with ``k ~ U(rose_k)``,
      ``rose_sigma`` being the expected std of the final image around the
      lesion (noise + texture), in the [default_mean] units. Rose criterion as
      used by Pathology-Randomizer (k in [1, 2.5] times the surround std).
    * ``contrast_mode="absolute"``: ``delta ~ U(minimal_contrast)``.

    ``delta`` is then capped so that a solution always exists
    ((hi - lo) / (n_colours - 1) for a greedy colouring of the graph), and
    the means are drawn sequentially, uniformly in the admissible set.

    Anomaly labels come from ``subject["anomaly_synth_labels"]`` (filled by
    generate.py from the anomaly transforms) and/or the ``anomaly_labels``
    argument (names or values).

    The draw is written in ``subject["contrast_info"]`` (used for the QC).
    """

    def __init__(
        self,
        contrast_mode: str = "rose",
        rose_k: Union[float, Sequence[float]] = (1.0, 2.5),
        rose_sigma: float = 0.1,
        minimal_contrast: Union[float, Sequence[float]] = (0.15, 0.25),
        anomaly_labels: Optional[List[Union[int, str]]] = None,
        ignore_labels: Optional[List[Union[int, str]]] = None,
        min_contact: int = 1,
        max_restarts: int = 50,
        qc: bool = True,
        qc_band: int = 3,
        qc_min_cnr: Optional[float] = None,
        qc_max_retry: int = 0,
        verbose_dev: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if contrast_mode not in ("rose", "absolute"):
            raise ValueError(f"contrast_mode must be 'rose' or 'absolute', got {contrast_mode}")
        self.contrast_mode = contrast_mode
        self.rose_k = rose_k
        self.rose_sigma = rose_sigma
        self.minimal_contrast = minimal_contrast
        self.anomaly_labels = anomaly_labels
        self.ignore_labels = ignore_labels
        self.min_contact = min_contact
        self.max_restarts = max_restarts
        self.qc = qc
        self.qc_band = qc_band
        self.qc_min_cnr = qc_min_cnr
        self.qc_max_retry = qc_max_retry
        configure_logging(dev_mode=verbose_dev, module_name=__name__)
        self.args_names = [
            "label_key", "image_key", "used_labels", "ignore_background", "discretize",
            "contrast_mode", "rose_k", "rose_sigma", "minimal_contrast", "min_contact",
        ]

    # -- configuration -----------------------------------------------------
    def resolve_anatomy(self, name_map: Dict) -> None:
        for attr in ("anomaly_labels", "ignore_labels"):
            value = getattr(self, attr)
            if value is None:
                continue
            resolved = LabelTransform.resolve_value(value, name_map)
            setattr(self, attr, resolved if isinstance(resolved, list) else [resolved])

    @staticmethod
    def _draw(value) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        return random.uniform(float(value[0]), float(value[1]))

    def draw_delta(self):
        if self.contrast_mode == "rose":
            k = self._draw(self.rose_k)
            return k * self.rose_sigma, k
        return self._draw(self.minimal_contrast), None

    # -- core --------------------------------------------------------------
    def compute_means(self, label_map: torch.Tensor, labels: List[int], anomaly: List[int]):
        lo, hi = float(self.default_mean[0]), float(self.default_mean[1])
        discrete = to_discrete(label_map)
        adjacency = label_adjacency(discrete, self.min_contact)
        ignore = [int(v) for v in (self.ignore_labels or [])]
        edges = anomaly_edges(adjacency, anomaly, ignore)

        delta, k = self.draw_delta()
        constrained = sorted({l for e in edges for l in e})
        cap = max_feasible_delta(constrained, edges, lo, hi) * 0.999
        delta_used = min(delta, cap)

        init_mu, stds = {}, {}
        for label in labels:
            m, s = self.get_params(label)
            init_mu[label], stds[label] = m, s
        mu, method = sample_contrasted_means(labels, edges, delta_used, lo, hi,
                                             init=init_mu, max_restarts=self.max_restarts)
        violations = check_allocation(mu, edges, delta_used)
        info = {
            "delta_drawn": delta,
            "delta": delta_used,
            "delta_cap": cap,
            "rose_k": k,
            "method": method,
            "anomaly_labels": sorted(int(a) for a in anomaly),
            "edges": [list(e) for e in edges],
            "contacts": {f"{a}-{b}": adjacency[(a, b)] for a, b in edges},
            "means": {int(l): float(mu[l]) for l in constrained},
            "violations": [list(v) for v in violations],
        }
        msg = (f"{BLUE}[GraphContrast]{RESET} delta={delta_used:.3f}"
               + (f" (k={k:.2f}*sigma={self.rose_sigma})" if k is not None else "")
               + (f" capped from {delta:.3f}" if delta_used < delta else "")
               + f" | {len(edges)} anomaly pairs, method={method}")
        logger.info(msg)
        if edges:
            logger.info("%s[GraphContrast]%s means: %s", BLUE, RESET,
                        ", ".join(f"{l}:{mu[l]:.2f}" for l in constrained))
        if violations:
            logger.warning("%s[GraphContrast]%s violations %s", YELLOW, RESET, violations)
        return [mu[l] for l in labels], [stds[l] for l in labels], info

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        if self.label_key is None:
            for name, image in subject.get_images_dict(intensity_only=False).items():
                if isinstance(image, tio.LabelMap):
                    self.label_key = name
                    break
            else:
                raise RuntimeError(f"No label maps found in subject: {subject}")

        label_map = subject[self.label_key].data
        all_discrete = label_map.eq(label_map.float().round()).all()
        is_discretized = bool(all_discrete) and label_map.shape[0] == 1
        if is_discretized:
            labels = label_map.unique().long().tolist()
            if -1 in labels:
                labels.remove(-1)
        elif self.discretize:
            # same rule as tio.LabelsToImage: argmax, voxels with all-zero channels dropped
            max_label, arg = label_map.max(dim=0)
            labels = arg[max_label > 0].unique().long().tolist()
        else:
            labels = list(range(label_map.shape[0]))

        anomaly = set()
        if "anomaly_synth_labels" in subject:
            anomaly |= {int(a) for a in subject["anomaly_synth_labels"]}
        if self.anomaly_labels:
            anomaly |= {int(a) for a in self.anomaly_labels}

        means, stds, info = self.compute_means(label_map, labels, sorted(anomaly))

        arguments = {
            "label_key": self.label_key,
            "mean": means,
            "std": stds,
            "image_key": self.image_key,
            "used_labels": self.used_labels,
            "discretize": self.discretize,
            "ignore_background": self.ignore_background,
        }
        if hasattr(self, "add_include_exclude"):        # torchio <= 0.19 (fork used in production)
            arguments = self.add_include_exclude(arguments)
        elif hasattr(self, "_get_base_args"):           # recent torchio
            arguments.update(self._get_base_args())
        transform = tio.LabelsToImage(**arguments)
        transformed = transform(subject)
        transformed["contrast_info"] = info
        return transformed
