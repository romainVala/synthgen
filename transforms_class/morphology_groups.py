"""Erosion / dilation of label GROUPS on a full label volume (GPU, torch).

Used by RandomMorphologyTransform when its names are resolved to groups of labels
(full label volumes, see ``RandomMorphologyTransform.resolve_groups``): the union of a
group (e.g. every GM sub-region) is dilated or eroded once, and the voxels that change
take the label of the nearest voxel of the right group (propagation of the labels voxel
by voxel), which is what add_subregions did with the separate sub-region files.

Neighbourhood: 6-connectivity, like scipy.ndimage binary_dilation / binary_erosion by default.
"""
from typing import List, Optional, Sequence

import torch

from torchio_transform.common.labels import mask_of


def _shifts(x: torch.Tensor):
    """The 6 face neighbours of every voxel (zero / False padded), as views of a padded copy."""
    # same dtype as x (bool as uint8): float copies of a 0.25 mm volume do not fit on the GPU
    y = x.to(torch.uint8) if x.dtype == torch.bool else x
    p = torch.nn.functional.pad(y[None, None], (1, 1, 1, 1, 1, 1))[0, 0]
    D, H, W = x.shape
    return [p[2:, 1:H + 1, 1:W + 1], p[:D, 1:H + 1, 1:W + 1], p[1:D + 1, 2:, 1:W + 1],
            p[1:D + 1, :H, 1:W + 1], p[1:D + 1, 1:H + 1, 2:], p[1:D + 1, 1:H + 1, :W]]


_OFF18 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
          if 0 < abs(a) + abs(b) + abs(c) <= 2]


def _shifts18(x: torch.Tensor):
    y = x.to(torch.uint8) if x.dtype == torch.bool else x
    p = torch.nn.functional.pad(y[None, None], (1, 1, 1, 1, 1, 1))[0, 0]
    D, H, W = x.shape
    for a, b, c in _OFF18:
        yield p[1 + a:D + 1 + a, 1 + b:H + 1 + b, 1 + c:W + 1 + c]


def dilate_mask(m: torch.Tensor, iterations: int, connectivity: int = 6) -> torch.Tensor:
    shifts = _shifts if connectivity == 6 else _shifts18
    for _ in range(int(iterations)):
        n = m.clone()
        for s in shifts(m):
            n |= s > 0
        m = n
    return m


def erode_mask(m: torch.Tensor, iterations: int) -> torch.Tensor:
    return ~dilate_mask(~m, iterations)


def propagate(labels: torch.Tensor, fill: torch.Tensor, max_iter: int = 10000) -> torch.Tensor:
    """Give the voxels of ``fill`` (labels == 0 there) the label of the nearest labelled voxel,
    growing the labels one voxel at a time (6-neighbours, ties -> largest label value)."""
    lab = labels.clone()
    todo = fill & (lab == 0)
    for _ in range(max_iter):
        if not todo.any():
            break
        best = torch.zeros_like(lab)
        for s in _shifts(lab):
            best = torch.maximum(best, s)
        newly = todo & (best > 0)
        if not newly.any():
            break
        lab[newly] = best[newly].to(lab.dtype)
        todo &= ~newly
    return lab


def _bbox(mask: torch.Tensor, margin: int):
    idx = [torch.nonzero(mask.any(dim=tuple(j for j in range(3) if j != a))).flatten() for a in range(3)]
    if any(len(i) == 0 for i in idx):
        return None
    return tuple(slice(max(0, int(i.min()) - margin), min(s, int(i.max()) + margin + 1)) for i, s in zip(idx, mask.shape))


def dilate_groups(data: torch.Tensor, groups: Sequence[Sequence[int]], iterations: int,
                  within: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Dilate each group (union of its labels) by ``iterations`` voxels into ``within``
    (any label if None); the new voxels take the nearest label of the group."""
    for g in groups:
        m = mask_of(data, g)
        box = _bbox(m, int(iterations) + 1)
        if box is None:
            continue
        sub, mb = data[box], m[box]
        new = dilate_mask(mb, iterations) & ~mb
        if within:
            new &= mask_of(sub, within)
        if not new.any():
            continue
        seed = torch.where(mb, sub, torch.zeros_like(sub))
        filled = propagate(seed, new, max_iter=int(iterations) + 1)
        sub[new] = filled[new]
        data[box] = sub
    return data


def erode_groups(data: torch.Tensor, groups: Sequence[Sequence[int]], iterations: int,
                 within: Sequence[int]) -> torch.Tensor:
    """Erode each group by ``iterations`` voxels; the removed voxels take the nearest label of
    ``within`` (the tissue that replaces it)."""
    for g in groups:
        m = mask_of(data, g)
        box = _bbox(m, int(iterations) + 2)
        if box is None:
            continue
        sub, mb = data[box], m[box]
        keep = erode_mask(mb, iterations)
        if not keep.any():
            raise ValueError(f"erosion with iterations={iterations} removes the label group {list(g)[:5]}... entirely")
        removed = mb & ~keep
        seed = torch.where(mask_of(sub, within), sub, torch.zeros_like(sub))
        filled = propagate(seed, removed)
        sub[removed] = filled[removed]
        data[box] = sub
    return data


def carve_groups(data: torch.Tensor, gm: Sequence[int], wm: Sequence[int], replace: Sequence[int],
                 iterations: int) -> torch.Tensor:
    """Group version of RandomMorphologyTransform._wm_carve_gm: the GM becomes the
    ``replace`` tissue (nearest label), the WM is dilated, and the new GM = the dilated WM ring
    inside the old GM boundary (dilated by 2), with the nearest original GM label."""
    box = _bbox(mask_of(data, list(gm) + list(wm)), int(iterations) + 3)
    if box is None:
        return data
    data[box] = _carve(data[box].clone(), gm, wm, replace, iterations)
    return data


def _carve(data, gm, wm, replace, iterations):
    gm_m, wm_m = mask_of(data, gm), mask_of(data, wm)
    gm_labels = torch.where(gm_m, data, torch.zeros_like(data))
    ring = dilate_mask(wm_m, iterations, connectivity=18) & ~wm_m  # as generate_binary_structure(3, 2)
    boundary = dilate_mask(gm_m, 2)
    new_gm = ring & boundary
    seed = torch.where(mask_of(data, replace), data, torch.zeros_like(data))
    rep = propagate(seed, gm_m)
    data = torch.where(gm_m, rep, data)
    gm_new = propagate(gm_labels, new_gm & ~gm_m)
    data = torch.where(new_gm, torch.where(gm_m, gm_labels, gm_new), data)
    return data
