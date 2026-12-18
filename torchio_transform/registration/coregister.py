"""ElastixCoregister: Elastix-style intensity-based coregistration onto a target image (CPU or GPU).

The registration is the one of ElastixTorch (``elastixtorch`` copied next to this file): multi-resolution
pyramid, Mattes mutual information (or MSE / NCC) on 2048 random positions per iteration, adaptive
stochastic gradient descent, final resampling with cubic B-splines. Everything runs on ``device``.

Typical use: realign an image corrupted by :class:`KSpaceMotion` on its motion-free version, kept with the
torchio ``keep`` argument::

    [{"name": "KSpaceMotion", "attributes": {"keep": {"image": "image_still"}}},
     {"name": "ElastixCoregister", "attributes": {"target": "image_still", "estimation_mapping": "image"}}]
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchio as tio

from utils.tio_compat import TIO2, affine_array, label_map, scalar_image

from ..common.fields import default_device
from .elastixtorch import Registration, RegistrationResult, resample
from .elastixtorch.resample import grid_points

logger = logging.getLogger(__name__)


def _geometry(image: tio.Image) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spacing (3,), direction cosines (3, 3, columns = axes) and origin (3,) of a torchio image."""
    affine = np.asarray(image.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    return spacing, affine[:3, :3] / spacing, affine[:3, 3]


class ElastixCoregister(tio.SpatialTransform):
    r"""Coregister images of the subject onto a target image (Elastix algorithm in PyTorch).

    The estimated transform maps the target grid to the moving image; the moving images are resampled on the
    grid of the target and take its affine.

    Parameters
    ----------
    target : the fixed image: a key of the subject (excluded from the transform), a path, a
        :class:`torchio.Image`, or a (X, Y, Z) / (C, X, Y, Z) tensor (identity affine). Only its first
        channel is used.
    estimation_mapping : which registration is applied to which image:
        - None: every scalar image is registered separately (label maps untouched);
        - a key: the registration estimated on this image is applied to all the images (scalar images and
          label maps);
        - a dict ``{"t1": ["t1", "t2", "label"]}``: estimated on ``t1``, applied to the listed images.
    transform : ``"euler"`` / ``"rigid"`` (default), ``"translation"``, ``"similarity"`` or ``"affine"``.
    metric : ``"mattes"`` (mutual information, default), ``"mse"`` or ``"ncc"``.
    num_resolutions, max_iterations, num_samples, num_bins, max_step_length, A, alpha : see
        :class:`elastixtorch.Registration` (Elastix defaults: 4, 250, 2048, 32).
    final_order : B-spline order of the resampling of the scalar images (1 or 3); label maps use the
        nearest neighbour.
    default_value : value of the points that fall outside the moving image.
    seed : seed of the random sampling (default: fixed, as in ElastixTorch).

    No ``device`` argument: the registration and the resampling run on the synthgen device, one setting for
    the whole run (``generate.py --device``, else ``$SYNTHGEN_DEVICE``, else cuda; ``set_device``).
    The transform is deterministic (fixed seed): with TorchIO 2 its history holds no parameter.

    The images must have the same orientation as the target (direction cosines); the spacings and the
    origins may differ (the registration is done in mm). The estimated parameters are appended to
    ``subject["applied_params"]`` and the :class:`RegistrationResult` kept in ``self.results``.
    """

    def __init__(
        self,
        target: Union[str, Path, tio.Image, np.ndarray, torch.Tensor],
        estimation_mapping: Union[str, Dict[str, Union[str, Sequence[str]]], None] = None,
        transform: str = "euler",
        metric: str = "mattes",
        num_resolutions: int = 4,
        max_iterations: Union[int, Sequence[int]] = 250,
        num_samples: Union[int, Sequence[int]] = 2048,
        num_bins: int = 32,
        final_order: int = 3,
        max_step_length: Optional[float] = None,
        A: float = 20.0,
        alpha: float = 1.0,
        default_value: float = 0.0,
        seed: int = 0,
        verbose: bool = False,
        **kwargs,
    ):
        if "device" in kwargs:
            raise TypeError("ElastixCoregister: no 'device' argument, the device is one setting for the whole run: "
                            "generate.py --device, else $SYNTHGEN_DEVICE (torchio_transform.common.set_device)")
        for key in ("include", "exclude"):  # "exclude": "label" (JSON) -> ["label"]
            if isinstance(kwargs.get(key), str):
                kwargs[key] = [kwargs[key]]
        super().__init__(**kwargs)
        self.target = target
        self.estimation_mapping = estimation_mapping
        self.transform = transform
        self.metric = metric
        self.num_resolutions = num_resolutions
        self.max_iterations = max_iterations
        self.num_samples = num_samples
        self.num_bins = num_bins
        self.final_order = final_order
        self.max_step_length = max_step_length
        self.A, self.alpha = A, alpha
        self.default_value = default_value
        self.seed = seed
        self.verbose = verbose
        # validates the options now rather than at the first subject
        self._registration()
        self.results: Dict[str, RegistrationResult] = {}
        self.args_names = ["target", "estimation_mapping", "transform", "metric", "num_resolutions",
                           "max_iterations", "num_samples", "num_bins", "final_order", "default_value", "seed"]

    @property
    def device(self) -> torch.device:
        """The run device (:func:`default_device`), read at each application."""
        return default_device()

    def _registration(self) -> Registration:
        return Registration(transform=self.transform, metric=self.metric, num_resolutions=self.num_resolutions,
                            max_iterations=self.max_iterations, num_samples=self.num_samples,
                            num_bins=self.num_bins, final_order=self.final_order,
                            max_step_length=self.max_step_length, A=self.A, alpha=self.alpha, seed=self.seed,
                            device=self.device, verbose=self.verbose)

    # ------------------------------------------------------------------ target and mapping
    def _target_image(self, subject: tio.Subject) -> tio.Image:
        target = self.target
        if isinstance(target, tio.Image):
            return target
        if isinstance(target, (np.ndarray, torch.Tensor)):
            data = torch.as_tensor(target)
            data = data[None] if data.ndim == 3 else data
            if data.ndim != 4:
                raise ValueError(f"ElastixCoregister: target must be (X, Y, Z) or (C, X, Y, Z), got {tuple(data.shape)}")
            return scalar_image(data, np.eye(4))
        if isinstance(target, str) and target in subject:
            return subject[target]
        if Path(str(target)).is_file():
            return tio.ScalarImage(target)
        raise KeyError(f"ElastixCoregister: target {target!r} is neither a key of the subject nor a file")

    def _mapping(self, images: Dict[str, tio.Image]) -> Dict[str, List[str]]:
        m = self.estimation_mapping
        if m is None:
            return {k: [k] for k, im in images.items() if isinstance(im, tio.ScalarImage)}
        if isinstance(m, str):
            if m not in images:
                raise KeyError(f"ElastixCoregister: estimation image {m!r} not in the subject")
            return {m: list(images)}
        out = {}
        for est, names in m.items():
            names = [names] if isinstance(names, str) else list(names)
            missing = [n for n in [est, *names] if n not in images]
            if missing:
                raise KeyError(f"ElastixCoregister: images {missing} not in the subject")
            out[est] = names
        return out

    # ------------------------------------------------------------------ geometry
    def _local_origin(self, image: tio.Image, target: tio.Image) -> torch.Tensor:
        """Origin of ``image`` in the frame of the target (origin of the target at 0, axes of the arrays): the
        registration works in mm along the array axes, which needs the same direction cosines."""
        _, d_t, o_t = _geometry(target)
        _, d_m, o_m = _geometry(image)
        if not np.allclose(d_t, d_m, atol=1e-3):
            raise ValueError("ElastixCoregister: the images must have the same orientation as the target "
                             f"(direction cosines {d_m.round(3).tolist()} vs {d_t.round(3).tolist()}); "
                             "reorient them first (e.g. tio.ToCanonical)")
        return torch.tensor(d_t.T @ (o_m - o_t), dtype=torch.float32)

    def _resample(self, image: tio.Image, result: RegistrationResult, target: tio.Image) -> torch.Tensor:
        """Every channel of ``image`` on the grid of the target, through the estimated transform."""
        device = self.device
        shape = tuple(target.spatial_shape)
        f_spacing = torch.tensor(_geometry(target)[0], dtype=torch.float32, device=device)
        m_spacing = torch.tensor(_geometry(image)[0], dtype=torch.float32, device=device)
        m_origin = self._local_origin(image, target).to(device)
        f_origin = torch.zeros(3, dtype=torch.float32, device=device)
        matrix = result.matrix.to(device=device, dtype=torch.float32)
        data = image.data
        out = torch.empty((data.shape[0], *shape), dtype=data.dtype)
        label = isinstance(image, tio.LabelMap)
        for c in range(data.shape[0]):
            channel = data[c].to(device)
            if label:
                moved = self._nearest(channel, matrix, m_spacing, m_origin, shape, f_spacing, f_origin)
            else:
                moved = resample(channel.float(), matrix, m_spacing, m_origin, shape, f_spacing, f_origin,
                                 self.final_order, self.default_value)
                if not data.dtype.is_floating_point:
                    moved = moved.round()
            out[c] = moved.to(device="cpu", dtype=data.dtype)
        return out

    def _nearest(self, volume, matrix, m_spacing, m_origin, shape, f_spacing, f_origin, chunk: int = 1_000_000):
        """Nearest-neighbour resampling (label maps); outside the moving image: ``default_value``."""
        points = grid_points(shape, f_spacing, f_origin)
        linear, offset = matrix[:3, :3], matrix[:3, 3]
        upper = torch.tensor(volume.shape, device=volume.device) - 1
        strides = torch.tensor([volume.shape[1] * volume.shape[2], volume.shape[2], 1], device=volume.device)
        flat = volume.reshape(-1)
        out = torch.empty(points.shape[0], dtype=volume.dtype, device=volume.device)
        fill = torch.tensor(self.default_value, device=volume.device).to(volume.dtype)
        for s in range(0, points.shape[0], chunk):
            idx = torch.round(((points[s:s + chunk] @ linear.T + offset) - m_origin) / m_spacing).long()
            inside = ((idx >= 0) & (idx <= upper)).all(1)
            values = flat[(idx.clamp_min(0).minimum(upper) * strides).sum(1)]
            out[s:s + chunk] = torch.where(inside, values, fill)
        return out.reshape(shape)

    # ------------------------------------------------------------------ torchio
    def _images(self, subject: tio.Subject) -> Dict[str, tio.Image]:
        """All the images of the subject (scalar images and label maps), filtered by include / exclude."""
        images = dict(subject.images) if TIO2 else dict(subject.get_images_dict(intensity_only=False))
        if self.include is not None:
            images = {k: v for k, v in images.items() if k in self.include}
        if self.exclude is not None:
            images = {k: v for k, v in images.items() if k not in self.exclude}
        return images

    if TIO2:
        def apply_transform(self, batch, params: Dict):
            return batch.map_subjects(self.apply_to_subject, copy=False)
    else:
        def apply_transform(self, subject: tio.Subject) -> tio.Subject:
            return self.apply_to_subject(subject)

    def apply_to_subject(self, subject: tio.Subject) -> tio.Subject:
        target = self._target_image(subject)
        images = {k: v for k, v in self._images(subject).items()
                  if not (isinstance(self.target, str) and k == self.target)}
        fixed = target.data[0].to(self.device, torch.float32)
        f_spacing = tuple(float(s) for s in _geometry(target)[0])
        registration = self._registration()
        self.results = {}
        applied = []
        for est, names in self._mapping(images).items():
            moving_img = images[est]
            moving = moving_img.data[0].to(self.device, torch.float32)
            result = registration.register(fixed, moving, fixed_spacing=f_spacing,
                                           moving_spacing=tuple(float(s) for s in _geometry(moving_img)[0]),
                                           fixed_origin=0.0,
                                           moving_origin=self._local_origin(moving_img, target).to(self.device))
            self.results[est] = result
            for name in names:
                moved = self._resample(images[name], result, target)
                if TIO2:  # TorchIO 2: data and affine are replaced together (new image of the same class)
                    make = label_map if isinstance(images[name], tio.LabelMap) else scalar_image
                    subject[name] = make(moved, affine_array(target))
                else:
                    images[name].set_data(moved)
                    images[name].affine = np.asarray(target.affine).copy()
            parameters = result.parameters.cpu()
            info = {"name": "ElastixCoregister", "estimated_on": est, "applied_to": names,
                    "transform": self.transform, "parameters": [round(float(v), 6) for v in parameters],
                    "matrix": result.matrix.cpu().double().round(decimals=6).tolist()}
            if self.transform in ("euler", "rigid", "similarity"):
                info["rotation_deg"] = [round(math.degrees(float(v)), 4) for v in parameters[:3]]
                info["translation_mm"] = [round(float(v), 4) for v in parameters[3:6]]
            last = result.losses[-1][-20:] if result.losses and result.losses[-1] else []
            if last:
                info["final_loss"] = round(sum(last) / len(last), 6)
            applied.append(info)
            logger.info("[ElastixCoregister] %s -> target: %s", est,
                        {k: info[k] for k in ("rotation_deg", "translation_mm") if k in info} or info["parameters"])
        subject["applied_params"] = list(subject.get("applied_params", [])) + applied
        return subject
