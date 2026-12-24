"""Deferred spatial state: one interpolation of each label source, whatever the
number of deformations and lesion insertions.

The state holds
* ``base``: the original healthy labels, never modified;
* ``displacement``: composition of all deformations (final space -> base space);
* ``layers``: inserted lesions (or edits of the healthy volume), each defined
  on a crop in the space of the moment it was inserted, with its own field
  ``psi`` = composition of the deformations added *after* it.

Deformations are composed into ``displacement`` and into every existing layer's
``psi``: a second tumour's mass effect also pushes the first tumour. A
transform that needs to look at the current geometry asks for a :meth:`view`
on a crop (temporary, nothing stored changes). :meth:`flush` interpolates the
base once through ``displacement`` and each layer once through its ``psi``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .labels import mask_of
from .warp import WarpGrid, apply_to_labels, compose, sample_labels_at, _full_sampling_coords


@dataclass
class Layer:
    """A lesion (or healthy-volume edit) inserted on a crop.

    ``values``: (dz,dy,dx) either integer labels (0 = transparent) when
    ``soft`` is False, or a float map in [0,1] painted with ``label`` where it
    exceeds 0.5 when ``soft`` is True. ``offset``: full-resolution voxel index
    of the crop corner. ``target``: ``"labels"`` (lesion, painted on the label
    map) or ``"healthy"`` (edit of the healthy volume, e.g. GM eaten by edema).
    ``only_on``: optional label values the layer may overwrite.
    """

    values: torch.Tensor
    offset: Tuple[int, int, int]
    soft: bool = False
    label: int = 0
    target: str = "labels"
    only_on: Optional[Sequence[int]] = None
    psi: Optional[torch.Tensor] = None
    name: str = ""
    #: values given on a coarser work grid: work voxel i sits at full voxel offset + i * scale;
    #: integer labels are then up-sampled smoothly (per label, linear) when painted
    scale: int = 1
    #: optional level of the layer, > 0 inside: a function of continuous coordinates in the grid of
    #: ``values`` (3, ...) -> (...), evaluated at every full-resolution voxel (exact zero level of
    #: the shape), or a map on the grid of ``values`` (up-sampled linearly). The painted extent is
    #: then where the level is > 0 (instead of the up-sampled mask > 0.5); the labels still come
    #: from ``values`` (per-label linear interpolation, argmax).
    level: Optional[object] = None


@dataclass
class DeferredState:
    base: torch.Tensor  # (D,H,W) integer labels
    grid: WarpGrid
    displacement: Optional[torch.Tensor] = None
    layers: List[Layer] = dc_field(default_factory=list)
    history: List[dict] = dc_field(default_factory=list)

    # ---------------------------------------------------------------- deform
    def add_deformation(self, d: torch.Tensor, info: Optional[dict] = None) -> None:
        """Compose a new deformation after everything already in the state."""
        self.displacement = compose(self.displacement, d, self.grid)
        for layer in self.layers:
            layer.psi = compose(layer.psi, d, self.grid)
        self.history.append({"op": "deformation", **(info or {})})

    def add_layer(self, layer: Layer, info: Optional[dict] = None) -> None:
        self.layers.append(layer)
        self.history.append({"op": "layer", "name": layer.name, **(info or {})})

    @property
    def n_deformations(self) -> int:
        return sum(1 for h in self.history if h["op"] == "deformation")

    # ------------------------------------------------------------- sampling
    def _sample_base(self, region: Tuple[slice, slice, slice]) -> torch.Tensor:
        """Base labels warped by ``displacement`` on a full-resolution region (nearest);
        a region step > 1 samples every step-th voxel (work grid)."""
        S = self.grid.full_shape
        z0, z1 = region[0].start or 0, region[0].stop or S[0]
        y0, y1 = region[1].start or 0, region[1].stop or S[1]
        x0, x1 = region[2].start or 0, region[2].stop or S[2]
        step = region[0].step or 1
        coords = _full_sampling_coords(self.displacement, self.grid, z0, z1, y0, y1, x0, x1, step=step)
        return _nearest_from(self.base, coords, self.grid.device)

    def _paint_layer(self, out: torch.Tensor, healthy: torch.Tensor, layer: Layer,
                     region: Tuple[slice, slice, slice]) -> None:
        """Paint ``layer`` (warped by its psi) into ``out``/``healthy`` on ``region`` (in place).
        ``region`` may have a step (work-grid view): ``out`` then holds every step-th voxel."""
        S = self.grid.full_shape
        step = region[0].step or 1
        starts = [r.start or 0 for r in region]
        stops = [r.stop if r.stop is not None else S[a] for a, r in enumerate(region)]
        sc = int(layer.scale)
        # restrict to where the layer can land: its extent dilated by max |psi|
        margin = 1 + sc
        if layer.psi is not None:
            margin += int(math.ceil(float(layer.psi.abs().max())))
        ext = [layer.values.shape[a] * sc for a in range(3)]
        lo = [max(starts[a], layer.offset[a] - margin) for a in range(3)]
        hi = [min(stops[a], layer.offset[a] + ext[a] + margin) for a in range(3)]
        # align on the region grid (k = index in the region arrays)
        k0 = [-(-(lo[a] - starts[a]) // step) for a in range(3)]
        k1 = [-(-(hi[a] - starts[a]) // step) for a in range(3)]
        if any(b <= a_ for a_, b in zip(k0, k1)):
            return
        # by slabs along the first axis (memory of the coordinates at 0.25 mm)
        ch = max(1, int(2 ** 24 // max(1, (k1[1] - k0[1]) * (k1[2] - k0[2]))))
        for z in range(k0[0], k1[0], ch):
            self._paint_block(out, healthy, layer, starts, step, [z, k0[1], k0[2]], [min(z + ch, k1[0]), k1[1], k1[2]])

    def _paint_block(self, out, healthy, layer, starts, step, k0, k1) -> None:
        sc = int(layer.scale)
        p0 = [starts[a] + k0[a] * step for a in range(3)]
        p1 = [starts[a] + k1[a] * step for a in range(3)]
        coords = _full_sampling_coords(layer.psi, self.grid, p0[0], p1[0], p0[1], p1[1], p0[2], p1[2], step=step)
        dev = self.grid.device
        vals = layer.values.to(dev)
        local = (coords - torch.tensor(layer.offset, device=dev, dtype=torch.float32).view(3, 1, 1, 1)) / sc
        n = [2 * local[a] / max(vals.shape[a] - 1, 1) - 1 for a in range(3)]
        g = torch.stack(n[::-1], dim=-1)[None]
        if layer.soft:
            p = F.grid_sample(vals[None, None].float(), g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
            paint = p > 0.5
            new = torch.full_like(paint, int(layer.label), dtype=out.dtype)
        elif sc > 1:  # smooth up-sampling of the labels: per-label linear interpolation, argmax
            labels_v = [int(v) for v in torch.unique(vals).tolist() if v != 0]
            best_p = torch.zeros(coords.shape[1:], device=dev)
            new = torch.zeros(coords.shape[1:], dtype=out.dtype, device=dev)
            for v in labels_v:
                pv = F.grid_sample((vals == v).float()[None, None], g, mode="bilinear", padding_mode="zeros",
                                   align_corners=True)[0, 0]
                better = pv > best_p
                best_p = torch.where(better, pv, best_p)
                new = torch.where(better, torch.full_like(new, v), new)
            if layer.level is not None:  # painted where the level is > 0
                if callable(layer.level):
                    lev = layer.level(local)
                else:
                    lev = F.grid_sample(layer.level.to(dev).float()[None, None], g, mode="bilinear",
                                        padding_mode="border", align_corners=True)[0, 0]
                paint = (lev > 0) & (new != 0)
            else:  # painted where the lesion as a whole (all labels) covers more than half
                tot = F.grid_sample((vals != 0).float()[None, None], g, mode="bilinear", padding_mode="zeros",
                                    align_corners=True)[0, 0]
                paint = tot > 0.5
        else:
            new = F.grid_sample(vals[None, None].float(), g, mode="nearest", padding_mode="zeros",
                                align_corners=True)[0, 0].round().to(out.dtype)
            paint = new != 0
        sl = tuple(slice(k0[a], k1[a]) for a in range(3))
        dst = out if layer.target == "labels" else healthy
        old_healthy = healthy[sl].to(dev)
        if layer.only_on is not None:
            paint = paint & mask_of(old_healthy, layer.only_on)  # LUT: isin broadcasts on big blocks
        if layer.target == "healthy":
            # edit of the healthy volume; visible in the labels only where no lesion was painted
            out_sub = out[sl].to(dev)
            show = paint & (out_sub == old_healthy)
            out[sl] = torch.where(show, new.to(out_sub.dtype), out_sub).to(out.device)
        sub = dst[sl].to(dev)
        sub = torch.where(paint, new.to(sub.dtype), sub)
        dst[sl] = sub.to(dst.device)

    def view(self, region: Tuple[slice, slice, slice]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Current (labels, healthy) on a full-resolution region. Temporary: nothing changes."""
        healthy = self._sample_base(region)
        out = healthy.clone()
        for layer in self.layers:
            self._paint_layer(out, healthy, layer, region)
        return out, healthy

    # ---------------------------------------------------------------- flush
    def flush(self, mode: str = "nearest", slab: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Final labels and healthy labels, each source interpolated once."""
        healthy = apply_to_labels(self.base, self.displacement, self.grid, mode=mode, slab=slab)
        out = healthy.clone()
        full = tuple(slice(0, s) for s in self.grid.full_shape)
        for layer in self.layers:
            self._paint_layer(out, healthy, layer, full)
        return out, healthy


def _nearest_from(volume: torch.Tensor, coords: torch.Tensor, device) -> torch.Tensor:
    """Nearest-neighbour sampling of a full (D,H,W) volume at voxel coordinates (3,...)."""
    S = volume.shape
    lo = int(max(0, math.floor(float(coords[0].min())) - 1))
    hi = int(min(S[0], math.ceil(float(coords[0].max())) + 2))
    block = volume[lo:hi].to(device)
    return sample_labels_at(block, coords, mode="nearest", z_offset=lo).to(volume.device)
