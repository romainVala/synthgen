"""Constrained label-to-image on the TorchIO 2 ``LabelsToImage`` (base of the contrast transforms).

TorchIO 2 ``LabelsToImage`` draws the tissue intensities in ``make_params`` (it sees the label map)
and records them in the history; ``apply_with_params`` imposes them. :class:`ContrastLabelsToImage`
keeps that design and adds what synthgen needs:

* ``make_params``: free draw of one mean / std per label in ``default_mean`` / ``default_std``
  (or the ``imposed_means`` of the subject: same tissue intensities on every pool), then
  :meth:`constrain` (subclasses: contrast of the anomaly pairs) -> params
  ``{"means": {label: mu}, "stds": {label: sigma}, "seed": s, "subvoxels": n, "contrast_info": {...}}``,
  one set per subject. The history therefore holds the intensities actually used.
* ``apply_transform``: rendering delegated to the generation of ``tio.LabelsToImage``
  (``_generate_element``: by slabs, ``N(mu_l, sigma_l)`` on the voxels of each label), discrete label
  map or partial volumes (C > 1 channels, float fractions, or integer counts divided by their sum:
  ``sum_c w_c N(mu_c, sigma_c)``), optional ``subvoxels``. The noise is drawn under ``seed``:
  ``apply_with_params`` replays the image exactly.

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

if TIO2:
    from torchio.transforms.intensity.labels_to_image import _generate_element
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


_PARAM_KEYS = ("means", "stds", "seed", "subvoxels", "contrast_info")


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
    noise_resolution : resolution at which the tissue stds apply. "lr" (default): the voxels of the label
        map rendered (output resolution). "hr": the voxels of the label map before pooling, i.e.
        ``subvoxels = subject["pv_scale"]`` = p^3 for the counts pooled by p in generate.py (noise
        sigma sqrt(w / p^3), law of an image generated at 0.25 mm then averaged); without pv_scale
        (label map not pooled), same as "lr".
    subvoxels : explicit number n of fine voxels per voxel (noise sigma sqrt(w / n)); overrides
        noise_resolution. "auto" = noise_resolution "hr".
    The n used is recorded in the params (``"subvoxels"``, None = "lr"): history, Info json, exact replay.
    """

    def __init__(self, label_key: Optional[str] = "label", image_key: str = "image_from_labels",
                 default_mean: Range = (0.1, 0.9), default_std: Range = (0.01, 0.1),
                 ignore_background: bool = False, qc: bool = True, qc_band: int = 3,
                 qc_min_cnr: Optional[float] = None, qc_max_retry: int = 0, verbose_dev: bool = True,
                 noise_resolution: str = "lr", subvoxels: Union[None, int, str] = None, **kwargs):
        if not TIO2:
            raise RuntimeError(f"{type(self).__name__} needs TorchIO 2 (with TorchIO 1, the JSON parser builds a plain "
                               "RandomLabelsToImage instead)")
        if noise_resolution not in ("lr", "hr"):
            raise ValueError(f'noise_resolution must be "lr" or "hr", got {noise_resolution!r}')
        lo, hi = _bounds(default_mean)
        slo, shi = _bounds(default_std)
        super().__init__(label_key, image_key=image_key, default_mean=(lo, hi), default_std=(slo, shi),
                         ignore_background=ignore_background,
                         subvoxels=None if subvoxels == "auto" else subvoxels, **kwargs)
        self.noise_resolution = noise_resolution
        self.subvoxels_auto = subvoxels == "auto" or (subvoxels is None and noise_resolution == "hr")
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
                "seed": int(seed), "subvoxels": self.subvoxels_for(subject), "contrast_info": info}

    # ---- TorchIO 2 hooks ------------------------------------------------------------------------
    def make_params(self, batch) -> Dict:
        subjects = batch.unbatch()
        n = self._resolve_n(batch)
        if n is None:  # one draw (on the first subject) shared by the batch
            return self.subject_params(subjects[0], int(torch.randint(0, 2 ** 31 - 1, (1,))))
        per = [self.subject_params(s, int(torch.randint(0, 2 ** 31 - 1, (1,)))) for s in subjects]
        keys = list(_PARAM_KEYS)
        params = {k: [p[k] for p in per] for k in keys}
        self._tag_batched(params, batch, n, None, keys)
        return params

    def apply_transform(self, batch, params: Dict):
        keys = [k for k in _PARAM_KEYS if k in params]  # no "subvoxels" in histories before it
        if self._is_per_instance_params(params):
            per = [dict(zip(keys, v)) for v in zip(*(params[k] for k in keys))]
        else:
            per = [{k: params[k] for k in keys}] * batch.batch_size
        it = iter(per)
        return batch.map_subjects(lambda s: self.render(s, next(it)), copy=False)

    def render(self, subject: tio.Subject, p: Dict) -> tio.Subject:
        """Image of one subject from its final means / stds, generated by ``tio.LabelsToImage``.

        ``p["subvoxels"]`` (recorded by :meth:`subject_params`) sets the noise resolution.
        Discrete map: ``N(mu_l, sigma_l)`` on the voxels of label l. Partial volumes (C > 1 channels):
        ``sum_c w_c (mu_c + sigma_c eps_c)``, float fractions as they are, integer counts divided by
        their sum over the channels. With ``subvoxels`` n the noise of channel c is
        ``sigma_c sqrt(w_c / n) eps_c`` (image generated n times finer, then averaged).
        """
        label_image = subject[self.label_key]
        label_data = label_image.data
        means, stds = _int_keys(p["means"]), _int_keys(p["stds"])
        if self.ignore_background:
            means.pop(0, None)
        # noise stream decorrelated from the draw of the means (same seed)
        subvoxels = p["subvoxels"] if "subvoxels" in p else self.subvoxels_for(subject)
        image = _generate_element(label_data, means, stds, int(p["seed"]) ^ 0x5BD1E995, subvoxels=subvoxels)
        subject.add_image(scalar_image(image.cpu(), affine_array(label_image)), self.image_key)
        subject["contrast_info"] = dict(p["contrast_info"])
        return subject

    def subvoxels_for(self, subject: tio.Subject) -> Optional[int]:
        """Number of fine voxels per voxel for the noise: ``subvoxels``, or ``pv_scale`` = p^3 for "hr"."""
        if self.subvoxels_auto:
            scale = subject.get("pv_scale")
            return int(scale) if scale else None
        return self.subvoxels
