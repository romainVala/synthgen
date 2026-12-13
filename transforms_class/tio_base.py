"""Base of the transforms_class transforms, on TorchIO 1.x and 2.x.

The transforms of this package were written for the TorchIO 1 API: one subject in,
``apply_transform(subject)``, random draws from the global RNGs (torch, numpy, random).
They now implement :meth:`SynthTransform.transform_subject` and this base adapts them:

* TorchIO 1: ``apply_transform(subject)`` calls ``transform_subject`` (unchanged behaviour,
  same random stream as before);
* TorchIO 2: ``make_params`` draws one seed per subject from the torch RNG (so
  ``torch.manual_seed`` makes a run reproducible) and ``apply_transform(batch, params)`` runs
  ``transform_subject`` on every subject with the global RNGs seeded by that seed and restored
  afterwards. The history then holds ``{"seed": s}`` and ``apply_with_params`` replays exactly,
  as for ``torchio_transform.common.anomaly.AnomalyTransform``.

Also here, because TorchIO 2 removed them: ``LabelTransform`` / ``IntensityTransform`` (image
filters). The label-to-image transforms are built on the TorchIO 2 ``LabelsToImage`` instead
(:mod:`transforms_class.contrast_labels_to_image`).
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchio as tio

from utils.tio_compat import TIO2

# keyword arguments of the TorchIO 1 Transform that TorchIO 2 does not have (dropped there)
_TIO1_ONLY_KWARGS = ("keys", "keep", "parse_input", "label_keys")


@contextmanager
def seeded_rng(seed: int):
    """Global RNGs (python, numpy, torch CPU and CUDA) seeded by ``seed``, restored on exit."""
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed % 2 ** 32)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def images_dict(subject) -> Dict[str, tio.Image]:
    """All the images of a subject, by name."""
    if TIO2:
        return dict(subject.images)
    return dict(subject.get_images_dict(intensity_only=False))


def first_label_key(subject) -> str:
    for name, image in images_dict(subject).items():
        if isinstance(image, tio.LabelMap):
            return name
    raise RuntimeError(f"No label maps found in subject: {subject}")


class SynthTransform(tio.Transform):
    """Subject-level transform; subclasses implement :meth:`transform_subject`."""

    #: image classes returned by :meth:`get_images` (None: every image)
    image_types: Optional[Tuple[type, ...]] = None

    def __init__(self, **kwargs):
        if TIO2:
            for k in _TIO1_ONLY_KWARGS:
                kwargs.pop(k, None)
        super().__init__(**kwargs)

    def transform_subject(self, subject: tio.Subject) -> tio.Subject:
        raise NotImplementedError

    # ---- images selected by include / exclude and image_types -----------------------------
    def get_images_dict(self, subject) -> Dict[str, tio.Image]:
        include, exclude = getattr(self, "include", None), getattr(self, "exclude", None)
        out = {}
        for name, image in images_dict(subject).items():
            if include is not None and name not in include:
                continue
            if exclude is not None and name in exclude:
                continue
            if self.image_types is not None and not isinstance(image, self.image_types):
                continue
            out[name] = image
        return out

    def get_images(self, subject) -> List[tio.Image]:
        return list(self.get_images_dict(subject).values())

    def base_kwargs(self) -> Dict:
        """Arguments for a transform applied inside this one (same images, no extra copy)."""
        return {"include": self.include, "exclude": self.exclude, "copy": False}

    @staticmethod
    def sample_uniform(a: float, b: float) -> float:
        return torch.FloatTensor(1).uniform_(a, b).item()  # as TorchIO 1 RandomTransform

    # ---- TorchIO-version specific entry points -----------------------------------------------
    if TIO2:
        @property
        def supports_per_instance_params(self) -> bool:
            return True

        @staticmethod
        def draw_seed() -> int:
            return int(torch.randint(0, 2 ** 31 - 1, (1,)).item())

        def make_params(self, batch) -> Dict:
            n = self._resolve_n(batch)
            if n is None:
                return {"seed": self.draw_seed()}
            params = {"seed": [self.draw_seed() for _ in range(n)]}
            self._tag_batched(params, batch, n, None, ["seed"])
            return params

        def apply_transform(self, batch, params: Dict):
            seeds = params["seed"]
            seeds = list(seeds) if isinstance(seeds, (list, tuple)) else [seeds] * batch.batch_size
            it = iter(seeds)
            return batch.map_subjects(lambda subject: self._run_seeded(subject, int(next(it))), copy=False)

        def _run_seeded(self, subject, seed: int):
            with seeded_rng(seed):
                return self.transform_subject(subject)
    else:
        def apply_transform(self, subject):
            return self.transform_subject(subject)


class LabelTransform(SynthTransform):
    image_types = (tio.LabelMap,)


class IntensityTransform(SynthTransform):
    image_types = (tio.ScalarImage,)
