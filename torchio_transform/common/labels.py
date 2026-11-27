"""Label helpers: masks defined by contact, sub-label filling."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _bbox(mask: np.ndarray, margin: Sequence[int]):
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return None
    return tuple(slice(max(0, int(i.min()) - m), min(s, int(i.max()) + 1 + m))
                 for i, m, s in zip(idx, margin, mask.shape))


def mask_of(labels: torch.Tensor, ids: Sequence[int]) -> torch.Tensor:
    return torch.isin(labels, torch.as_tensor(list(ids), dtype=labels.dtype, device=labels.device))


def near_contact(
    labels: torch.Tensor,
    target_ids: Sequence[int],
    contact_ids: Sequence[int],
    distance_mm: float,
    spacing: Sequence[float],
) -> torch.Tensor:
    """Voxels of ``target_ids`` lying within ``distance_mm`` of ``contact_ids``.

    Example: the dura attached to the skull = ``near_contact(lab, dura, skull, 5)``
    (skull dilated by 5 mm intersected with the dura). The distance map is
    computed on the bounding box of the target only, so it stays cheap at 0.25 mm.
    """
    from scipy.ndimage import distance_transform_edt

    lab = labels.cpu().numpy()
    target = np.isin(lab, list(target_ids))
    margin = [int(np.ceil(distance_mm / s)) + 1 for s in spacing]
    box = _bbox(target, margin)
    out = np.zeros_like(target)
    if box is None:
        return torch.from_numpy(out)
    contact = np.isin(lab[box], list(contact_ids))
    if contact.any():
        dist = distance_transform_edt(~contact, sampling=tuple(float(s) for s in spacing))
        out[box] = target[box] & (dist <= distance_mm)
    return torch.from_numpy(out)
