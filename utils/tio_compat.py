"""The few TorchIO 1.x / 2.x differences the utilities rely on.

* image built from a tensor: ``LabelMap(tensor=t)`` in 1.x, ``LabelMap(t)`` in 2.x (the keyword
  ``tensor=`` is silently stored as metadata in 2.x);
* ``image.affine``: a numpy array in 1.x, an ``AffineMatrix`` in 2.x;
* transforms applied to a subject: ``subject.history`` (transform objects) in 1.x,
  ``subject.applied_transforms`` (``AppliedTransform(name, params)`` records) in 2.x.
"""
from typing import List, Optional

import numpy as np
import torch
import torchio as tio

TIO2 = hasattr(tio, "SubjectsBatch")


def _image(cls, tensor: torch.Tensor, affine: Optional[np.ndarray]):
    if TIO2:
        return cls(tensor, affine=affine)
    return cls(tensor=tensor, affine=affine)


def label_map(tensor: torch.Tensor, affine: Optional[np.ndarray] = None) -> tio.LabelMap:
    return _image(tio.LabelMap, tensor, affine)


def scalar_image(tensor: torch.Tensor, affine: Optional[np.ndarray] = None) -> tio.ScalarImage:
    return _image(tio.ScalarImage, tensor, affine)


def affine_array(image) -> np.ndarray:
    """4x4 float64 numpy affine of an image."""
    return np.asarray(image.affine, dtype=np.float64)


def applied_transforms(subject) -> List:
    """Transforms applied to the subject so far (1.x: objects, 2.x: AppliedTransform records)."""
    if TIO2:
        return list(subject.applied_transforms)
    return list(subject.history)
