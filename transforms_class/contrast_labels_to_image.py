"""Constrained label-to-image on the TorchIO 2 ``LabelsToImage`` (base of the contrast transforms).

TorchIO 2 ``LabelsToImage`` draws the tissue intensities in ``make_params`` (it sees the label map)
and records them in the history; ``apply_with_params`` imposes them. :class:`ContrastLabelsToImage`
keeps that design and adds what synthgen needs:

* ``make_params``: free draw of one mean / std per label in ``default_mean`` / ``default_std``
  (or the ``imposed_means`` of the subject: same tissue intensities on every pool), then
  :meth:`constrain` (subclasses: contrast of the anomaly pairs) -> params
  ``{"means": {label: mu}, "stds": {label: sigma}, "seed": s, "contrast_info": {...}}``,
  one set per subject. The history therefore holds the intensities actually used.
* ``apply_transform``: rendering, ``N(mu_l, sigma_l)`` on the voxels of each label (no full-volume
  noise per label), discrete label map or partial volumes (C > 1 channels, float fractions or
  uint8 counts with ``subject["pv_scale"]``: ``sum_c w_c N(mu_c, sigma_c)``). The noise is drawn
  under ``seed``: ``apply_with_params`` replays the image exactly.

Needs TorchIO 2.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torchio as tio

from transforms_class.tio_base import seeded_rng
from utils.logger import configure_logging
from utils.tio_compat import TIO2, affine_array, scalar_image

logger = logging.getLogger(__name__)

_Base = tio.LabelsToImage if TIO2 else object
Range = Union[float, Sequence[float]]


def _bounds(value: Range) -> Tuple[float, float]:
    if isinstance(value, (int, float)):
        return float(value), float(value)
    lo, hi = (float(v) for v in value)
    if lo > hi:
        raise ValueError(f"range must be (min, max), got {value}")
    return lo, hi


def labels_of(label_data: torch.Tensor) -> List[int]:
    """Labels to render: values of a discrete map (1 channel), non-empty channels of partial volumes."""
    if label_data.shape[0] == 1:
        return [int(v) for v in label_data.unique().tolist() if v >= 0]
    flat = label_data.reshape(label_data.shape[0], -1)
    return [int(c) for c in torch.nonzero(flat.any(dim=1)).flatten().tolist()]


def _int_keys(d: Dict) -> Dict[int, float]:
    return {int(k): float(v) for k, v in d.items()}


class ContrastLabelsToImage(_Base):
    """Label-to-image with per-subject tissue draws recorded in the history (see module docstring).

    Parameters
    ----------
    label_key, image_key : input label map (discrete or partial volumes) / output image.
    default_mean, default_std : ranges of the free draw (``mean`` in [default_mean]).
    ignore_background : label / channel 0 left at 0.
    qc, qc_band, qc_min_cnr, qc_max_retry : contrast QC done by generate.py on the final image.
    """

    def __init__(self, label_key: Optional[str] = "label", image_key: str = "image_from_labels",
                 default_mean: Range = (0.1, 0.9), default_std: Range = (0.01, 0.1),
                 ignore_background: bool = False, qc: bool = True, qc_band: int = 3,
                 qc_min_cnr: Optional[float] = None, qc_max_retry: int = 0, verbose_dev: bool = True,
                 **kwargs):
        if not TIO2:
            raise RuntimeError(f"{type(self).__name__} needs TorchIO 2 (with TorchIO 1, the JSON parser builds a plain "
                               "RandomLabelsToImage instead)")
        lo, hi = _bounds(default_mean)
        slo, shi = _bounds(default_std)
        super().__init__(label_key, image_key=image_key, default_mean=(lo, hi), default_std=(slo, shi),
                         ignore_background=ignore_background, **kwargs)
        self.mean_bounds = (lo, hi)
        self.std_bounds = (slo, shi)
        self.qc = qc
        self.qc_band = qc_band
        self.qc_min_cnr = qc_min_cnr
        self.qc_max_retry = qc_max_retry
        configure_logging(dev_mode=verbose_dev, module_name=__name__)

    def resolve_anatomy(self, name_map: Dict) -> None:
        return

    # ---- draws -----------------------------------------------------------------------------------
    def draw_free(self, labels: Sequence[int]) -> Tuple[Dict[int, float], Dict[int, float]]:
        """One mean / std per label, uniform in default_mean / default_std (torch RNG)."""
        (lo, hi), (slo, shi) = self.mean_bounds, self.std_bounds
        mu, sd = {}, {}
        for label in labels:
            mu[int(label)] = lo + (hi - lo) * float(torch.rand(()))
            sd[int(label)] = slo + (shi - slo) * float(torch.rand(()))
        return mu, sd

    def constrain(self, subject: tio.Subject, labels: List[int], mu0: Dict[int, float],
                  stds: Dict[int, float], imposed: bool) -> Tuple[Dict[int, float], Dict[int, float], Dict]:
        """Final means / stds and the contrast info; base class: free draw kept."""
        return dict(mu0), dict(stds), {"method": "free"}

    def subject_params(self, subject: tio.Subject, seed: int) -> Dict:
        with seeded_rng(seed):
            label_data = subject[self.label_key].data
            labels = labels_of(label_data)
            if self.ignore_background:
                labels = [l for l in labels if l != 0]
            imposed = subject.get("imposed_means")
            mu0, stds = self.draw_free(labels)
            if imposed:
                for l in labels:
                    if l in imposed["means"]:
                        mu0[l], stds[l] = float(imposed["means"][l]), float(imposed["stds"][l])
            mu, stds, info = self.constrain(subject, labels, mu0, stds, bool(imposed))
        info["means_all"] = {int(l): round(float(mu[l]), 4) for l in labels}
        info["stds_all"] = {int(l): round(float(stds[l]), 4) for l in labels}
        return {"means": {int(l): float(mu[l]) for l in labels}, "stds": {int(l): float(stds[l]) for l in labels},
                "seed": int(seed), "contrast_info": info}

    # ---- TorchIO 2 hooks ------------------------------------------------------------------------
    def make_params(self, batch) -> Dict:
        subjects = batch.unbatch()
        n = self._resolve_n(batch)
        if n is None:  # one draw (on the first subject) shared by the batch
            return self.subject_params(subjects[0], int(torch.randint(0, 2 ** 31 - 1, (1,))))
        per = [self.subject_params(s, int(torch.randint(0, 2 ** 31 - 1, (1,)))) for s in subjects]
        keys = ["means", "stds", "seed", "contrast_info"]
        params = {k: [p[k] for p in per] for k in keys}
        self._tag_batched(params, batch, n, None, keys)
        return params

    def apply_transform(self, batch, params: Dict):
        keys = ("means", "stds", "seed", "contrast_info")
        if self._is_per_instance_params(params):
            per = [dict(zip(keys, v)) for v in zip(*(params[k] for k in keys))]
        else:
            per = [{k: params[k] for k in keys}] * batch.batch_size
        it = iter(per)
        return batch.map_subjects(lambda s: self.render(s, next(it)), copy=False)

    def render(self, subject: tio.Subject, p: Dict) -> tio.Subject:
        label_image = subject[self.label_key]
        label_data = label_image.data
        means, stds = _int_keys(p["means"]), _int_keys(p["stds"])
        image = torch.zeros(label_data.shape[1:], dtype=torch.float32, device=label_data.device)
        # noise stream decorrelated from the draw of the means (same seed)
        with seeded_rng(int(p["seed"]) ^ 0x5BD1E995):
            if label_data.shape[0] == 1:
                lab = label_data[0]
                for label, mu in means.items():
                    if self.ignore_background and label == 0:
                        continue
                    m = lab == label
                    k = int(m.sum())
                    if k:
                        image[m] = torch.randn(k).to(image.device) * stds[label] + mu
            else:  # partial volumes
                scale = float(subject.get("pv_scale") or 1.0)
                for c, mu in means.items():
                    if self.ignore_background and c == 0:
                        continue
                    w = label_data[c]
                    m = w > 0
                    if not bool(m.any()):
                        continue
                    wv = w[m].float() / scale
                    image[m] += wv * (torch.randn(wv.shape).to(image.device) * stds[c] + mu)
        subject.add_image(scalar_image(image[None].cpu(), affine_array(label_image)), self.image_key)
        subject["contrast_info"] = dict(p["contrast_info"])
        return subject
