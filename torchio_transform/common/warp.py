"""Displacement fields in pure torch: primitives, constraints, diffeomorphic
integration, composition and (single) application to label maps.

Representation
--------------
All fields live on a *coarse grid* (:class:`WarpGrid`) whose nodes span the
full-resolution volume corner to corner (node ``j`` of axis ``a`` sits at
full-resolution voxel ``j * (S_a - 1) / (s_a - 1)``). Displacements are stored
in **full-resolution voxel units**, channel order = array axes ``(i, j, k)``.

Convention: *pull-back*. A displacement ``d`` warps an image ``I`` into
``I'(x) = I(x + d(x))``. So, to push tissue away from a point ``c``, the
displacement near ``c`` points *towards* ``c`` (each output voxel fetches
tissue that was closer to ``c``).

Composition: applying ``d1`` then ``d2`` gives ``I''(x) = I(x + d2(x) + d1(x + d2(x)))``,
i.e. ``compose(d1, d2) = d2 + d1 o (id + d2)``. Labels are interpolated only
once, by :func:`apply_to_labels`, with the composed field.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .fields import (
    _per_axis,
    as5d,
    default_device,
    gaussian_blur,
    gaussian_random_field,
    mm_to_vox,
    signed_distance,
    smoothstep,
    surface_normals,
)

Number = Union[int, float]


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------
@dataclass
class WarpGrid:
    """Coarse grid on which displacement fields are computed.

    Parameters
    ----------
    full_shape : shape (D, H, W) of the label volume.
    full_spacing : voxel size (mm) of the label volume.
    field_spacing_mm : target node spacing of the coarse grid (mm). Fields are
        smooth, so 1-2 mm is enough even for 0.25 mm labels.
    """

    full_shape: Tuple[int, int, int]
    full_spacing: Tuple[float, float, float]
    field_spacing_mm: float = 2.0
    device: Optional[Union[str, torch.device]] = None
    shape: Tuple[int, int, int] = field(init=False)

    def __post_init__(self):
        self.full_shape = tuple(int(s) for s in self.full_shape)
        self.full_spacing = tuple(float(s) for s in self.full_spacing)
        self.device = default_device(self.device)
        shape = []
        for S, sp in zip(self.full_shape, self.full_spacing):
            n = int(round((S - 1) * sp / self.field_spacing_mm)) + 1
            shape.append(max(4, min(S, n)))
        self.shape = tuple(shape)

    # node spacing expressed in full-resolution voxels / in mm
    @property
    def node_step_vox(self) -> Tuple[float, float, float]:
        return tuple((S - 1) / max(s - 1, 1) for S, s in zip(self.full_shape, self.shape))

    @property
    def spacing(self) -> Tuple[float, float, float]:
        return tuple(h * sp for h, sp in zip(self.node_step_vox, self.full_spacing))

    def zeros(self) -> torch.Tensor:
        return torch.zeros((1, 3) + self.shape, device=self.device)

    def node_coords(self) -> torch.Tensor:
        """Full-resolution voxel coordinates of the nodes, (1,3,s0,s1,s2)."""
        axes = [torch.linspace(0, S - 1, s, device=self.device) for S, s in zip(self.full_shape, self.shape)]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]

    def vox_to_norm_scale(self) -> torch.Tensor:
        """Factor converting a displacement in full voxels to normalized grid_sample units."""
        return torch.tensor([2.0 / max(S - 1, 1) for S in self.full_shape], device=self.device).view(1, 3, 1, 1, 1)

    def to_coarse(self, full_mask: torch.Tensor) -> torch.Tensor:
        """Fraction of a full-resolution mask in each coarse cell, (1,1,*shape), on grid device."""
        m = as5d(full_mask).to(self.device, torch.float32)
        return F.adaptive_avg_pool3d(m, self.shape)

    def mm_to_full_vox(self, mm: Union[Number, Sequence[Number]]) -> torch.Tensor:
        """Per-axis conversion mm -> full voxels, (1,3,1,1,1)."""
        return torch.tensor(mm_to_vox(mm, self.full_spacing), device=self.device).view(1, 3, 1, 1, 1)


# ---------------------------------------------------------------------------
# low level helpers
# ---------------------------------------------------------------------------
def _norm_grid_from_coarse(d: torch.Tensor, grid: WarpGrid) -> torch.Tensor:
    """Sampling grid (1,s0,s1,s2,3) for grid_sample: coarse nodes + d, normalized, (x,y,z) order."""
    axes = [torch.linspace(-1, 1, s, device=d.device) for s in grid.shape]
    base = torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]
    g = base + d * grid.vox_to_norm_scale()
    return g.flip(1).permute(0, 2, 3, 4, 1)


def sample_field(f: torch.Tensor, norm_grid: torch.Tensor) -> torch.Tensor:
    """Trilinear sampling of a coarse field at normalized positions (border padding)."""
    return F.grid_sample(f, norm_grid, mode="bilinear", padding_mode="border", align_corners=True)


def compose(d_first: Optional[torch.Tensor], d_second: Optional[torch.Tensor], grid: WarpGrid) -> Optional[torch.Tensor]:
    """Displacement equivalent to applying ``d_first`` then ``d_second`` (pull-back)."""
    if d_first is None:
        return d_second
    if d_second is None:
        return d_first
    return d_second + sample_field(d_first, _norm_grid_from_coarse(d_second, grid))


def exp_velocity(v: torch.Tensor, grid: WarpGrid, steps: int = 7) -> torch.Tensor:
    """Scaling and squaring: displacement of the flow of a stationary velocity
    field after unit time. Diffeomorphic (invertible) for smooth ``v``."""
    d = v / (2 ** steps)
    for _ in range(steps):
        d = compose(d, d, grid)
    return d


def jacobian_determinant(d: torch.Tensor, grid: WarpGrid) -> torch.Tensor:
    """det(I + grad d) on the coarse grid, (s0,s1,s2). Negative = folding."""
    h = grid.node_step_vox
    rows = []
    for c in range(3):
        g = torch.gradient(d[0, c], spacing=h)
        rows.append(torch.stack(g))
    J = torch.stack(rows) + torch.eye(3, device=d.device).view(3, 3, 1, 1, 1)
    return torch.linalg.det(J.permute(2, 3, 4, 0, 1))


def field_stats(d: torch.Tensor, grid: WarpGrid) -> dict:
    """Jacobian and displacement statistics of a (pull-back) field, on the coarse grid.

    ``min_jacobian`` <= 0 means folding (the labels are torn / duplicated);
    ``frac_jacobian_le0`` is the fraction of the moving nodes (non-zero displacement)
    where it happens; ``min``/``max_jacobian`` < 1 / > 1 = local stretching /
    compression of the tissue (pull-back: det > 1 samples a larger source region).
    Cheap: the coarse grid has ~1e6 nodes whatever the label resolution."""
    disp_mm = d / grid.mm_to_full_vox(1.0)
    jac = jacobian_determinant(d, grid)
    norm = disp_mm.norm(dim=1)[0]
    moving = norm > 1e-3
    n_mov = int(moving.sum())
    return {
        "min_jacobian": float(jac.min()),
        "max_jacobian": float(jac.max()),
        "frac_jacobian_le0": float((jac[moving] <= 0).sum()) / n_mov if n_mov else 0.0,
        "max_displacement_mm": float(norm.max()),
    }


# ---------------------------------------------------------------------------
# B-spline control points (same model as sitk.BSplineTransform)
# ---------------------------------------------------------------------------
def bspline_evaluate(
    control_points: torch.Tensor,
    out_shape: Sequence[int],
    domain: Optional[Sequence[Tuple[float, float]]] = None,
) -> torch.Tensor:
    """Evaluate a cubic B-spline tensor-product field on a regular grid.

    ``control_points`` (1,C,g0,g1,g2): control grid with one extra node of
    support on each side (like sitk, where mesh_size = g - 3): nodes 1..g-2
    span the transform domain. By default the domain goes from the first to
    the last output sample. ``domain`` gives, per axis, the (start, end) of the
    domain in output-index units instead (sitk: (-0.625, n - 0.375) for a
    unit-spacing image, see the tests). Returns (1,C,*out_shape).
    """
    out = control_points
    for axis, n in enumerate(out_shape):
        g = out.shape[2 + axis]
        if g < 4:
            raise ValueError("a cubic B-spline needs at least 4 control points per axis")
        if domain is None:
            t = torch.linspace(1, g - 2, int(n), device=out.device)
        else:
            a, b = domain[axis]
            idx = torch.arange(int(n), device=out.device, dtype=torch.float32)
            t = 1 + (idx - a) / (b - a) * (g - 3)
        i = t.floor().long().clamp(1, g - 3)
        u = t - i
        w = torch.stack([(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6,
                         (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6])
        idx = torch.stack([i - 1, i, i + 1, i + 2])
        acc = 0
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = int(n)
        for k in range(4):
            acc = acc + out.index_select(2 + axis, idx[k]) * w[k].view(shape)
        out = acc
    return out


def control_point_velocity(
    grid: WarpGrid,
    cp_spacing_mm: float,
    amplitude_mm: float,
    generator: Optional[torch.Generator] = None,
    distribution: str = "normal",
) -> torch.Tensor:
    """Random B-spline velocity: control points every ``cp_spacing_mm`` with
    displacements of std (``normal``) or max (``uniform``) ``amplitude_mm``."""
    n = []
    for S, sp in zip(grid.full_shape, grid.full_spacing):
        mesh = max(1, int(math.ceil((S - 1) * sp / cp_spacing_mm)))
        n.append(mesh + 3)
    if distribution == "normal":
        cp = torch.randn((1, 3) + tuple(n), generator=generator)
    elif distribution == "uniform":
        cp = torch.rand((1, 3) + tuple(n), generator=generator) * 2 - 1
    else:
        raise ValueError(f"unknown distribution {distribution}")
    cp = cp.to(grid.device) * grid.mm_to_full_vox(amplitude_mm)
    return bspline_evaluate(cp, grid.shape)


# ---------------------------------------------------------------------------
# geometric primitives
# ---------------------------------------------------------------------------
def anchored_velocity(
    grid: WarpGrid,
    center_vox: Sequence[Number],
    radius_mm: Union[Number, Sequence[Number]],
    amplitude_mm: float,
    push: bool = True,
) -> torch.Tensor:
    """Radial push (tissue moves away from ``center``) or pull (towards it).

    The displacement magnitude is ``amplitude_mm`` at distance ``radius_mm``
    from the centre, grows linearly inside and decays as a gaussian outside:
    ``A * (r/R) * exp((1 - (r/R)^2) / 2)``. ``radius_mm`` may be per axis
    (ellipsoidal effect). ``center_vox`` is in full-resolution voxels.
    """
    x = grid.node_coords()
    c = torch.tensor([float(v) for v in center_vox], device=grid.device).view(1, 3, 1, 1, 1)
    diff_vox = x - c
    diff_mm = diff_vox / grid.mm_to_full_vox(1.0)
    R = torch.tensor(_per_axis(radius_mm), device=grid.device).view(1, 3, 1, 1, 1)
    rho = (diff_mm / R).norm(dim=1, keepdim=True)  # normalised (ellipsoidal) radius
    dist_mm = diff_mm.norm(dim=1, keepdim=True) + 1e-6
    unit = diff_mm / dist_mm
    mag_mm = amplitude_mm * rho * torch.exp(0.5 * (1 - rho ** 2))
    sign = -1.0 if push else 1.0  # pull-back: push => fetch from closer to the centre
    return sign * mag_mm * unit * grid.mm_to_full_vox(1.0)


def surface_velocity(
    grid: WarpGrid,
    mask_coarse: torch.Tensor,
    amplitude_mm: float,
    band_mm: float,
    push: bool = True,
    smooth_mm: float = 2.0,
    modulation: float = 0.0,
    modulation_size_mm: float = 10.0,
    side: str = "both",
    regularize_mm: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Displacement along the outward normal of a mask surface.

    ``push`` moves the surface outwards (smooth dilation), ``pull`` inwards
    (smooth erosion). The magnitude is ``amplitude_mm`` on the surface and
    decays as a gaussian of width ``band_mm`` away from it (``side`` restricts
    the effect to ``inside``/``outside``/``both``). ``modulation`` > 0 multiplies the
    amplitude by ``1 + modulation * GRF`` (clipped at 0) so the surface does not
    move uniformly. ``mask_coarse`` is a (fractional) mask on the coarse grid.
    Normals flip across thin structures and at medial axes, so the velocity
    is regularised by a gaussian of ``regularize_mm`` (default ``band_mm / 2``,
    at least 2 mm) before integration.
    """
    m = (as5d(mask_coarse) >= 0.5)
    sd = signed_distance(m, grid.spacing).clamp(-1e4, 1e4)
    normals = surface_normals(m, grid.spacing, smooth_mm=smooth_mm, signed_dist=sd)
    prof = torch.exp(-(sd / band_mm) ** 2)
    if side == "inside":
        prof = prof * (sd >= 0)
    elif side == "outside":
        prof = prof * (sd <= 0)
    amp = torch.full_like(sd, float(amplitude_mm))
    if modulation > 0:
        grf = gaussian_random_field(grid.shape, mm_to_vox(modulation_size_mm, grid.spacing),
                                    device=grid.device, generator=generator)
        amp = amp * (1 + modulation * grf).clamp(min=0)
    sign = -1.0 if push else 1.0  # push: fetch from inside (against the normal)
    v = sign * amp * prof * normals
    reg = max(band_mm / 2.0, 2.0) if regularize_mm is None else regularize_mm
    if reg > 0:
        raw = v
        v = gaussian_blur(v, mm_to_vox(reg, grid.spacing))
        # the blur lowers the amplitude: rescale so that the mean displacement
        # on the surface is again the requested one
        surf = (sd.abs() <= max(grid.spacing)) & (prof > 0)  # surface nodes on the active side
        if surf.any():
            ratio = raw.norm(dim=1, keepdim=True)[surf].mean() / (v.norm(dim=1, keepdim=True)[surf].mean() + 1e-8)
            v = v * ratio
    return v * grid.mm_to_full_vox(1.0)


def mass_effect_velocity(
    grid: WarpGrid,
    potential_coarse: torch.Tensor,
    amplitude_mm: float,
    blur_mm: float = 5.0,
    push: bool = True,
) -> torch.Tensor:
    """Pathology-Randomizer style mass effect: gradient of a blurred potential
    (e.g. a lesion mask), normalised so that its peak is ``amplitude_mm``."""
    p = gaussian_blur(as5d(potential_coarse).float(), mm_to_vox(blur_mm, grid.spacing))
    g = torch.stack(torch.gradient(p[0, 0], spacing=grid.spacing))[None]  # d p / d mm
    g = g / (g.norm(dim=1, keepdim=True).max() + 1e-8)
    # potential decreases outwards; push => fetch from where potential is higher (towards the source)
    sign = 1.0 if push else -1.0
    return sign * amplitude_mm * g * grid.mm_to_full_vox(1.0)


# ---------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------
def fixed_region_weight(
    grid: WarpGrid,
    fixed_coarse: torch.Tensor,
    ramp_mm: float = 3.0,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Weight (1,1,*shape): 0 inside the fixed region, smooth C1 ramp to 1 over
    ``ramp_mm`` outside. ``fixed_coarse`` = fraction of fixed voxels per cell;
    a cell is fixed as soon as more than ``threshold`` of it is (default 0: any
    fixed voxel fixes its cell, so no fixed voxel ever moves and the moving
    side stays smooth; conservative for thin structures such as the dura)."""
    f = as5d(fixed_coarse) > threshold
    if not f.any():
        return torch.ones((1, 1) + grid.shape, device=grid.device)
    dist = (-signed_distance(f, grid.spacing)).clamp(min=0)
    if ramp_mm <= 0:
        return (dist > 0).float()
    return smoothstep(dist / ramp_mm)


def moving_region_weight(grid: WarpGrid, moving_coarse: torch.Tensor, decay_mm: float = 5.0,
                         threshold: float = 0.5) -> torch.Tensor:
    """Weight 1 inside the moving region, gaussian decay of ``decay_mm`` outside."""
    m = as5d(moving_coarse) >= threshold
    dist = (-signed_distance(m, grid.spacing)).clamp(min=0)
    return torch.exp(-(dist / max(decay_mm, 1e-6)) ** 2)


def border_weight(grid: WarpGrid, width_mm: float = 5.0) -> torch.Tensor:
    """Smooth lock of the volume borders (0 on the border)."""
    w = torch.ones((1, 1) + grid.shape, device=grid.device)
    for axis, (s, sp) in enumerate(zip(grid.shape, grid.spacing)):
        pos = torch.arange(s, device=grid.device, dtype=torch.float32) * sp
        d = torch.minimum(pos, pos[-1] - pos)
        ramp = smoothstep(d / max(width_mm, 1e-6))
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = s
        w = w * ramp.view(shape)
    return w


def finalize(
    v: torch.Tensor,
    grid: WarpGrid,
    weight: Optional[torch.Tensor] = None,
    diffeomorphic: bool = True,
    steps: int = 7,
) -> torch.Tensor:
    """Apply the constraint weight to a velocity field and integrate it.

    The weight multiplies the *velocity*, so points of zero weight never move
    and the integrated displacement stays invertible next to them."""
    if weight is not None:
        v = v * weight
    d = exp_velocity(v, grid, steps) if diffeomorphic else v
    if weight is not None:
        d = d * (weight > 0)  # exact zero in the fixed region (removes ~1e-7 interpolation leaks)
    return d


# ---------------------------------------------------------------------------
# application to full-resolution volumes (slab by slab)
# ---------------------------------------------------------------------------
def _full_sampling_coords(d: Optional[torch.Tensor], grid: WarpGrid, z0: int, z1: int,
                          y0: int = 0, y1: Optional[int] = None, x0: int = 0, x1: Optional[int] = None,
                          step: int = 1) -> torch.Tensor:
    """Full-resolution source coordinates x + D(x) (voxels) for the block z0:z1, y0:y1, x0:x1
    (default: whole rows), (3,dz,dy,dx). Only the block is computed (0.25 mm volumes)."""
    S = grid.full_shape
    dev = grid.device
    y1 = S[1] if y1 is None else y1
    x1 = S[2] if x1 is None else x1
    zi = torch.arange(z0, z1, step, device=dev, dtype=torch.float32)
    yi = torch.arange(y0, y1, step, device=dev, dtype=torch.float32)
    xi = torch.arange(x0, x1, step, device=dev, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(zi, yi, xi, indexing="ij")
    coords = torch.stack([zz, yy, xx])
    if d is None:
        return coords
    n = [2 * zz / max(S[0] - 1, 1) - 1, 2 * yy / max(S[1] - 1, 1) - 1, 2 * xx / max(S[2] - 1, 1) - 1]
    g = torch.stack(n[::-1], dim=-1)[None]  # (1,dz,H,W,3) in (x,y,z)
    disp = F.grid_sample(d, g, mode="bilinear", padding_mode="border", align_corners=True)[0]
    return coords + disp


def sample_labels_at(volume: torch.Tensor, coords: torch.Tensor, mode: str = "nearest",
                     z_offset: int = 0) -> torch.Tensor:
    """Sample an integer label block at full-resolution voxel coordinates.

    ``volume`` (dz,H,W) block whose first row is full-resolution row
    ``z_offset``; ``coords`` (3, ...) voxel coordinates (border clamping).
    ``nearest``: label of the closest voxel. ``onehot_linear``: argmax of the
    trilinear interpolation of the label indicators, computed exactly from the
    8 corner labels (interior voxels, whose 8 corners agree, are shortcut).
    """
    dev = volume.device
    shp = coords.shape[1:]
    c = coords.reshape(3, -1).to(dev)
    lim = torch.tensor([z_offset + volume.shape[0] - 1, volume.shape[1] - 1, volume.shape[2] - 1],
                       device=dev, dtype=c.dtype).view(3, 1)
    off = torch.tensor([z_offset, 0, 0], device=dev, dtype=c.dtype).view(3, 1)
    c = torch.minimum(torch.maximum(c, off), lim) - off
    size = torch.tensor(volume.shape, device=dev).view(3, 1)
    if mode == "nearest":
        i = c.round().long()
        return volume[i[0], i[1], i[2]].reshape(shp)
    if mode != "onehot_linear":
        raise ValueError(f"unknown mode {mode}")
    f = c.floor().long()
    f = torch.minimum(f, (size - 2).clamp(min=0))
    t = (c - f).clamp(0, 1)
    labs, wts = [], []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                o = torch.tensor([dz, dy, dx], device=dev).view(3, 1)
                idx = torch.minimum(f + o, size - 1)
                labs.append(volume[idx[0], idx[1], idx[2]])
                w = (t[0] if dz else 1 - t[0]) * (t[1] if dy else 1 - t[1]) * (t[2] if dx else 1 - t[2])
                wts.append(w)
    labs = torch.stack(labs)  # (8,N)
    out = labs[0].clone()
    border = (labs != labs[0:1]).any(0)
    if border.any():
        L = labs[:, border]
        W = torch.stack(wts)[:, border]
        score = ((L[:, None, :] == L[None, :, :]).float() * W[None, :, :]).sum(1)  # (8,Nb)
        out[border] = L.gather(0, score.argmax(0, keepdim=True))[0]
    return out.reshape(shp)


def apply_to_labels(
    labels: torch.Tensor,
    d: Optional[torch.Tensor],
    grid: WarpGrid,
    mode: str = "nearest",
    slab: Optional[int] = None,
) -> torch.Tensor:
    """Warp a full-resolution label map with a coarse displacement (one interpolation).

    ``labels`` (D,H,W) or (1,D,H,W) integer tensor, any device (kept there).
    ``mode``: ``nearest`` or ``onehot_linear`` (linear interpolation of each
    label's indicator, then argmax: smoother, more faithful boundaries).
    Processed by slabs (default: ~4 M voxels each); only the source rows a
    slab needs are moved to the compute device, so memory stays bounded at 0.25 mm.
    """
    squeeze = labels.dim() == 4
    lab = labels[0] if squeeze else labels
    if d is None:
        return labels.clone()
    S = grid.full_shape
    if tuple(lab.shape) != S:
        raise ValueError(f"labels shape {tuple(lab.shape)} != grid full shape {S}")
    if slab is None:
        slab = max(1, int(4e6 // (S[1] * S[2])))
    out = torch.empty_like(lab)
    dev = grid.device
    for z0 in range(0, S[0], slab):
        z1 = min(S[0], z0 + slab)
        src = _full_sampling_coords(d, grid, z0, z1)  # (3,dz,H,W)
        lo = int(max(0, math.floor(float(src[0].min())) - 1))
        hi = int(min(S[0], math.ceil(float(src[0].max())) + 2))
        block = lab[lo:hi].to(dev)
        out[z0:z1] = sample_labels_at(block, src, mode=mode, z_offset=lo).to(out.device)
    return out[None] if squeeze else out


def apply_to_image(image: torch.Tensor, d: Optional[torch.Tensor], grid: WarpGrid, slab: int = 32) -> torch.Tensor:
    """Linear warp of a scalar full-resolution image (D,H,W) with a coarse displacement."""
    if d is None:
        return image.clone()
    S = grid.full_shape
    out = torch.empty_like(image, dtype=torch.float32)
    dev = grid.device
    for z0 in range(0, S[0], slab):
        z1 = min(S[0], z0 + slab)
        src = _full_sampling_coords(d, grid, z0, z1)
        lo = int(max(0, math.floor(float(src[0].min())) - 1))
        hi = int(min(S[0], math.ceil(float(src[0].max())) + 2))
        block = image[lo:hi].to(dev).float()
        nz = hi - lo
        gz = 2 * (src[0] - lo) / max(nz - 1, 1) - 1 if nz > 1 else torch.zeros_like(src[0])
        g = torch.stack([2 * src[2] / max(S[2] - 1, 1) - 1, 2 * src[1] / max(S[1] - 1, 1) - 1, gz], dim=-1)[None]
        out[z0:z1] = F.grid_sample(block[None, None], g, mode="bilinear", padding_mode="border",
                                   align_corners=True)[0, 0].to(out.device)
    return out
