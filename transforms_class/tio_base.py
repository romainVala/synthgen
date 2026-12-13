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

Also here, because TorchIO 2 removed or changed them: ``LabelTransform`` /
``IntensityTransform`` (image filters), and ``LabelsToImage`` / ``RandomLabelsToImage``
(partial-volume label maps), copied from TorchIO 1.2.1 (Apache 2.0, (c) Fernando
Pérez-García and contributors) and rebased on :class:`SynthTransform`.
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchio as tio

from utils.tio_compat import TIO2, affine_array, scalar_image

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


# ---------------------------------------------------------------------------------------------
# Label map -> image (TorchIO 1.2.1 RandomLabelsToImage / LabelsToImage)
# ---------------------------------------------------------------------------------------------
TypeRangeFloat = Union[float, Tuple[float, float]]


def _is_discretized(label_map: torch.Tensor) -> bool:
    all_discrete = label_map.eq(label_map.float().round()).all()
    same_num_dims = label_map.squeeze().dim() < label_map.dim()
    return bool(all_discrete and same_num_dims)


class LabelsToImage(IntensityTransform):
    """Image from a label map (one Gaussian per label), discrete or partial-volume (4D) label map.

    Same arguments and result as TorchIO 1 ``LabelsToImage``: ``mean`` / ``std`` give one value per
    label found in the map (discrete) or per channel (partial volumes, image = sum_c w_c N(mu_c, std_c)).
    """

    def __init__(self, label_key: str, mean: Optional[Sequence[float]], std: Optional[Sequence[float]],
                 image_key: str = "image_from_labels", used_labels: Optional[Sequence[int]] = None,
                 ignore_background: bool = False, discretize: bool = False, **kwargs):
        super().__init__(**kwargs)
        parsed = _parse_label_key(label_key)
        assert parsed is not None
        self.label_key = parsed
        self.used_labels = _parse_used_labels(used_labels)
        self.means = mean
        self.stds = std
        self.image_key = image_key
        self.ignore_background = ignore_background
        self.discretize = discretize

    def transform_subject(self, subject):
        original_image = subject[self.image_key] if self.image_key in subject else None
        label_map_image = subject[self.label_key]
        label_map = label_map_image.data
        affine = affine_array(label_map_image)
        is_discretized = _is_discretized(label_map)
        if not is_discretized and self.discretize:
            # label with the highest value in each voxel; -1 where every channel is 0
            max_label, label_map = label_map.max(dim=0, keepdim=True)
            label_map[max_label == 0] = -1
            is_discretized = True
        else:
            label_map = label_map.clone()  # modified below (unused labels)
        tissues = torch.zeros(1, *label_map_image.spatial_shape).float()
        if is_discretized:
            labels_in_image = label_map.unique().long().tolist()
            if -1 in labels_in_image:
                labels_in_image.remove(-1)
        else:
            labels_in_image = range(label_map.shape[0])
        _check_mean_and_std_length(labels_in_image, self.means, self.stds)
        for i, label in enumerate(labels_in_image):
            if label == 0 and self.ignore_background:
                continue
            if self.used_labels is None or label in self.used_labels:
                mask = label_map == label if is_discretized else label_map[label]
                tissues += self.generate_tissue(mask, self.means[i], self.stds[i])
            elif is_discretized:
                label_map[label_map == label] = -1
            else:
                label_map[label] = 0
        final_image = scalar_image(tissues, affine)
        if original_image is not None:
            bg_mask = label_map == -1 if is_discretized else label_map.sum(dim=0, keepdim=True) < 0.5
            final_image.data[bg_mask] = original_image.data[bg_mask].float()
        subject.add_image(final_image, self.image_key)
        return subject

    def _get_named_arguments(self) -> Dict:  # TorchIO 1 history
        return {"label_key": self.label_key, "mean": self.means, "std": self.stds, "image_key": self.image_key,
                "used_labels": self.used_labels, "ignore_background": self.ignore_background,
                "discretize": self.discretize}

    @staticmethod
    def generate_tissue(data: torch.Tensor, mean: float, std: float) -> torch.Tensor:
        gaussian = torch.randn(data.shape) * std + mean
        return gaussian * data


class RandomLabelsToImage(IntensityTransform):
    """TorchIO 1 ``RandomLabelsToImage``: means / stds drawn per label, then :class:`LabelsToImage`."""

    def __init__(self, label_key: Optional[str] = None, used_labels: Optional[Sequence[int]] = None,
                 image_key: str = "image_from_labels", mean: Optional[Sequence[TypeRangeFloat]] = None,
                 std: Optional[Sequence[TypeRangeFloat]] = None, default_mean: TypeRangeFloat = (0.1, 0.9),
                 default_std: TypeRangeFloat = (0.01, 0.1), discretize: bool = False,
                 ignore_background: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.label_key = _parse_label_key(label_key)
        self.used_labels = _parse_used_labels(used_labels)
        self.mean_ranges, self.std_ranges = self.parse_mean_and_std(mean, std)
        self.default_mean = self.parse_gaussian_parameter(default_mean, "default_mean")
        self.default_std = self.parse_gaussian_parameter(default_std, "default_std")
        self.image_key = image_key
        self.discretize = discretize
        self.ignore_background = ignore_background

    def parse_mean_and_std(self, mean, std):
        if mean is not None:
            mean = self.parse_gaussian_parameters(mean, "mean")
        if std is not None:
            std = self.parse_gaussian_parameters(std, "std")
        if mean is not None and std is not None:
            assert len(mean) == len(std), 'If both "mean" and "std" are defined they must have the same length'
        return mean, std

    def parse_gaussian_parameters(self, params, name: str) -> List[Tuple[float, float]]:
        _check_sequence(params, name)
        parsed = [self.parse_gaussian_parameter(p, f"{name}[{i}]") for i, p in enumerate(params)]
        if self.used_labels is not None:
            assert len(parsed) == len(self.used_labels), \
                f'If both "{name}" and "used_labels" are defined, they must have the same length'
        return parsed

    @staticmethod
    def parse_gaussian_parameter(nums_range: TypeRangeFloat, name: str) -> Tuple[float, float]:
        if isinstance(nums_range, (int, float)):
            return nums_range, nums_range
        if len(nums_range) != 2:
            raise ValueError(f"If {name} is a sequence, it must be of len 2, not {nums_range}")
        min_value, max_value = nums_range
        if min_value > max_value:
            raise ValueError(f"If {name} is a sequence, the second value must be equal or greater than the "
                             f"first, not {nums_range}")
        return min_value, max_value

    def _guess_label_key(self, subject) -> None:
        if self.label_key is None:
            self.label_key = first_label_key(subject)

    def transform_subject(self, subject):
        self._guess_label_key(subject)
        label_map = subject[self.label_key].data
        is_discretized = _is_discretized(label_map)
        if not is_discretized and self.discretize:
            max_label, label_map = label_map.max(dim=0, keepdim=True)
            label_map[max_label == 0] = -1
            is_discretized = True
        if is_discretized:
            labels = label_map.unique().long().tolist()
            if -1 in labels:
                labels.remove(-1)
        else:
            labels = range(label_map.shape[0])
        _check_mean_and_std_length(labels, self.mean_ranges, self.std_ranges)
        means, stds = [], []
        for label in labels:
            mean, std = self.get_params(label)
            means.append(mean)
            stds.append(std)
        return self.labels_to_image(subject, means, stds)

    def labels_to_image(self, subject, means, stds):
        """The image of the drawn means / stds (TorchIO 1 LabelsToImage), added to the subject."""
        transform = LabelsToImage(label_key=self.label_key, mean=means, std=stds, image_key=self.image_key,
                                  used_labels=self.used_labels, ignore_background=self.ignore_background,
                                  discretize=self.discretize, **self.base_kwargs())
        # called as a transform (not transform_subject): TorchIO 1 draws torch.rand(1) for p, keep the
        # random stream of the previous versions
        return transform(subject)

    def _get_named_arguments(self) -> Dict:  # TorchIO 1 history
        return {"label_key": self.label_key, "used_labels": self.used_labels, "image_key": self.image_key,
                "mean": self.mean_ranges, "std": self.std_ranges, "default_mean": self.default_mean,
                "default_std": self.default_std, "discretize": self.discretize,
                "ignore_background": self.ignore_background}

    def get_params(self, label: int) -> Tuple[float, float]:
        mean_range = self.default_mean if self.mean_ranges is None else self.mean_ranges[label]
        std_range = self.default_std if self.std_ranges is None else self.std_ranges[label]
        return self.sample_uniform(*mean_range), self.sample_uniform(*std_range)


def _check_sequence(value, name: str) -> None:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise TypeError(f'"{name}" must be a sequence, not {type(value)}')


def _parse_label_key(label_key: Optional[str]) -> Optional[str]:
    if label_key is not None and not isinstance(label_key, str):
        raise TypeError(f'"label_key" must be a string or None, not {type(label_key)}')
    return label_key


def _parse_used_labels(used_labels: Optional[Sequence[int]]) -> Optional[Sequence[int]]:
    if used_labels is None:
        return None
    _check_sequence(used_labels, "used_labels")
    for e in used_labels:
        if not isinstance(e, int):
            raise ValueError(f'Items in "used_labels" must be integers, but some are not: {used_labels}')
    return used_labels


def _check_mean_and_std_length(labels, means, stds) -> None:
    num_labels = len(labels)
    if means is not None and len(means) != num_labels:
        raise RuntimeError(f'"mean" must define a value for each label but length of "mean" is {len(means)} '
                           f"while {num_labels} labels were found")
    if stds is not None and len(stds) != num_labels:
        raise RuntimeError(f'"std" must define a value for each label but length of "std" is {len(stds)} '
                           f"while {num_labels} labels were found")
