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
        """Base labels warped by ``displacement`` on a full-resolution region (nearest)."""
        S = self.grid.full_shape
        z0, z1 = region[0].start or 0, region[0].stop or S[0]
        coords = _full_sampling_coords(self.displacement, self.grid, z0, z1)[:, :, region[1], region[2]]
        return _nearest_from(self.base, coords, self.grid.device)

    def _paint_layer(self, out: torch.Tensor, healthy: torch.Tensor, layer: Layer,
                     region: Tuple[slice, slice, slice]) -> None:
        """Paint ``layer`` (warped by its psi) into ``out``/``healthy`` on ``region`` (in place)."""
        S = self.grid.full_shape
        starts = [r.start or 0 for r in region]
        stops = [r.stop if r.stop is not None else S[a] for a, r in enumerate(region)]
        # restrict to where the layer can land: its crop dilated by max |psi|
        margin = 1
        if layer.psi is not None:
            margin += int(math.ceil(float(layer.psi.abs().max())))
        lo = [max(starts[a], layer.offset[a] - margin) for a in range(3)]
        hi = [min(stops[a], layer.offset[a] + layer.values.shape[a] + margin) for a in range(3)]
        if any(h <= l for l, h in zip(lo, hi)):
            return
        coords = _full_sampling_coords(layer.psi, self.grid, lo[0], hi[0])[:, :, lo[1]:hi[1], lo[2]:hi[2]]
        dev = self.grid.device
        vals = layer.values.to(dev)
        local = coords - torch.tensor(layer.offset, device=dev, dtype=torch.float32).view(3, 1, 1, 1)
        n = [2 * local[a] / max(vals.shape[a] - 1, 1) - 1 for a in range(3)]
        g = torch.stack(n[::-1], dim=-1)[None]
        if layer.soft:
            p = F.grid_sample(vals[None, None].float(), g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
            paint = p > 0.5
            new = torch.full_like(paint, int(layer.label), dtype=out.dtype)
        else:
            new = F.grid_sample(vals[None, None].float(), g, mode="nearest", padding_mode="zeros",
                                align_corners=True)[0, 0].round().to(out.dtype)
            paint = new != 0
        sl = tuple(slice(lo[a] - starts[a], hi[a] - starts[a]) for a in range(3))
        dst = out if layer.target == "labels" else healthy
        old_healthy = healthy[sl].to(dev)
        if layer.only_on is not None:
            paint = paint & torch.isin(old_healthy, torch.tensor(list(layer.only_on), device=dev))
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
