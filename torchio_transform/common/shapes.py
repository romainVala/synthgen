"""Shape primitives for lesions (pure torch, computed on a crop).

Every primitive returns a *level* map on the crop: > 0 inside the shape, < 0
outside, roughly a signed distance in units of the shape radius near the
boundary. Thresholding at 0 gives the mask; the level can also be used to
build nested structures (core / ring / necrosis).

All sizes are in mm; ``spacing`` is the voxel size of the crop.

With ``exact=True`` a primitive also returns its level as a function of continuous crop
voxel coordinates ``points`` (3, ...): the analytic parts (ellipsoid, gaussian priors) are
evaluated exactly, only the random fields (warp, irregularity, texture) are interpolated
linearly from the crop. The level map returned is then this function on the crop voxels, so
that the layer can be painted at a finer resolution with the exact zero level.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .fields import (as5d, default_device, distance_to, gaussian_random_field, mm_to_vox,
                     random_rotation_matrix, rotate_field, signed_distance)


def _rand(gen: Optional[torch.Generator], lo: float = 0.0, hi: float = 1.0) -> float:
    return float(lo + (hi - lo) * torch.rand(1, generator=gen))


def offsets_mm(shape: Sequence[int], center_vox: Sequence[float], spacing: Sequence[float], device=None) -> torch.Tensor:
    """(3, *shape) offsets in mm from ``center_vox``."""
    dev = default_device(device)
    axes = [(torch.arange(s, device=dev, dtype=torch.float32) - float(c)) * float(sp)
            for s, c, sp in zip(shape, center_vox, spacing)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


def random_radii(radius_mm: float, max_aspect: float, gen=None) -> Tuple[float, float, float]:
    """Three radii with geometric mean ``radius_mm`` and longest/shortest ratio <= ``max_aspect``."""
    logs = [math.log(_rand(gen, 1.0, max_aspect)) for _ in range(3)]
    m = sum(logs) / 3
    return tuple(radius_mm * math.exp(l - m) for l in logs)


def grid_points(shape: Sequence[int], device=None) -> torch.Tensor:
    """(3, *shape) voxel coordinates of a crop."""
    dev = default_device(device)
    axes = [torch.arange(s, device=dev, dtype=torch.float32) for s in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


def sample_at(field: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Trilinear value of a (D,H,W) map at continuous voxel coordinates (3, ...) (border padding).
    Infinite values (distances beyond their cap) are taken as +-(2 max|finite| + 1): just beyond the
    cap, so that they interpolate neither to NaN nor to large values through rounding weights."""
    fin = torch.isfinite(field)
    if not fin.all():
        big = 2 * float(field[fin].abs().max()) + 1 if fin.any() else 1.0
        field = torch.nan_to_num(field.float(), posinf=big, neginf=-big)
    shp = field.shape
    pts = points.to(field.device, torch.float32)
    n = [2 * pts[a] / max(shp[a] - 1, 1) - 1 for a in range(3)]
    g = torch.stack(n[::-1], dim=-1).reshape(1, -1, 1, 1, 3)
    out = F.grid_sample(field.float()[None, None], g, mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(points.shape[1:])


def points_mm(points: torch.Tensor, center_vox, spacing) -> torch.Tensor:
    """Offsets in mm from ``center_vox`` of voxel coordinates ``points`` (3, ...) (cf. :func:`offsets_mm`)."""
    shp = (3,) + (1,) * (points.dim() - 1)
    c = torch.tensor([float(v) for v in center_vox], device=points.device).view(shp)
    sp = torch.tensor([float(v) for v in spacing], device=points.device).view(shp)
    return (points - c) * sp


def level_support(level: torch.Tensor) -> torch.Tensor:
    """Work voxels within one voxel of ``level > 0``: where a layer painted from its exact level needs
    labels (the per-label interpolation only paints next to labelled work voxels)."""
    return F.max_pool3d((level > 0).float()[None, None], 3, 1, 1)[0, 0] > 0


def ellipsoid_level_at(points: torch.Tensor, center_vox, radii_mm, spacing,
                       rotation: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Level 1 - rho of an ellipsoid at voxel coordinates ``points`` (3, ...)."""
    c = torch.tensor([float(v) for v in center_vox], device=points.device).view(3, *([1] * (points.dim() - 1)))
    sp = torch.tensor([float(v) for v in spacing], device=points.device).view_as(c)
    x = (points - c) * sp
    if rotation is not None:
        x = torch.einsum("ij,j...->i...", rotation.to(x), x)
    r = torch.tensor(radii_mm, device=x.device, dtype=x.dtype).view_as(c)
    return 1.0 - (x / r).norm(dim=0)


def warped_ellipsoid_fn(center_vox, radii_mm, spacing, rotation, disp_vox: Optional[torch.Tensor] = None,
                        irregularity: float = 0.0, irr_field: Optional[torch.Tensor] = None):
    """Level function of an ellipsoid pulled back by ``disp_vox`` (3,D,H,W, voxels, interpolated)
    plus ``irregularity`` x ``irr_field`` (interpolated)."""
    def fn(points):
        q = points
        if disp_vox is not None:
            q = points + torch.stack([sample_at(disp_vox[k], points) for k in range(3)])
        lev = ellipsoid_level_at(q, center_vox, radii_mm, spacing, rotation)
        if irr_field is not None and irregularity > 0:
            lev = lev + irregularity * sample_at(irr_field, points)
        return lev
    return fn


def ellipsoid_level(shape, center_vox, radii_mm, spacing, rotation: Optional[torch.Tensor] = None,
                    device=None) -> torch.Tensor:
    """Level 1 - rho of an ellipsoid (rho = normalised ellipsoidal radius)."""
    x = offsets_mm(shape, center_vox, spacing, device)
    if rotation is not None:
        x = torch.einsum("ij,j...->i...", rotation.to(x), x)
    r = torch.tensor(radii_mm, device=x.device, dtype=x.dtype).view(3, 1, 1, 1)
    rho = (x / r).norm(dim=0)
    return 1.0 - rho


def _warp_crop(field: torch.Tensor, disp_vox: torch.Tensor) -> torch.Tensor:
    """Pull-back warp of a (D,H,W) map by a displacement (3,D,H,W) in voxels (border padding)."""
    shp = field.shape
    axes = [torch.arange(s, device=field.device, dtype=torch.float32) for s in shp]
    base = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    src = base + disp_vox
    n = [2 * src[a] / max(shp[a] - 1, 1) - 1 for a in range(3)]
    g = torch.stack(n[::-1], dim=-1)[None]
    return F.grid_sample(field[None, None], g, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def deformed_ellipsoid(
    shape, center_vox, radius_mm: float, spacing,
    max_aspect: float = 1.6, deform: float = 0.25, irregularity: float = 0.15,
    gen: Optional[torch.Generator] = None, device=None, exact: bool = False,
):
    """Our current strategy (sphere / ellipse deformed), in torch.

    Random ellipsoid (geometric-mean radius ``radius_mm``, aspect <= ``max_aspect``,
    random orientation), warped by a smooth random displacement of amplitude
    ``deform`` x radius (size of the undulations ~ radius / 2), boundary made
    irregular by adding ``irregularity`` x a finer GRF (size ~ radius / 5).
    """
    dev = default_device(device)
    radii = random_radii(radius_mm, max_aspect, gen)
    rot = random_rotation_matrix(gen)
    level = ellipsoid_level(shape, center_vox, radii, spacing, rot, dev)
    disp = irr = None
    if deform > 0:
        size = mm_to_vox(radius_mm / 2, spacing)
        disp = gaussian_random_field(shape, size, n_channels=3, device=dev, generator=gen)[0]
        disp = disp * torch.tensor(mm_to_vox(deform * radius_mm, spacing), device=dev).view(3, 1, 1, 1)
        level = _warp_crop(level, disp)
    if irregularity > 0:
        irr = gaussian_random_field(shape, mm_to_vox(max(radius_mm / 5, 1.0), spacing), device=dev, generator=gen)[0, 0]
        level = level + irregularity * irr
    info = {"shape": "deformed_ellipsoid", "radii_mm": [round(r, 1) for r in radii],
            "deform": deform, "irregularity": irregularity}
    if not exact:
        return level, info
    fn = warped_ellipsoid_fn(center_vox, radii, spacing, rot, disp, irregularity, irr)
    return fn(grid_points(shape, dev)), info, fn


def grf_blob(
    shape, center_vox, radius_mm: float, spacing,
    keep_frac: Tuple[float, float] = (0.35, 0.8), n_foci: Tuple[int, int] = (1, 3),
    max_elongation: float = 2.0, size_ratio: float = 0.4,
    gen: Optional[torch.Generator] = None, device=None, exact: bool = False,
):
    """Pathology-Randomizer strategy: a focal prior says WHERE, an anisotropic
    gaussian random field says the TEXTURE within it.

    Prior = max of 1-3 gaussian envelopes (foci within radius/2 of the centre),
    support = prior > 0.05 (radius ~ ``radius_mm``). The GRF (blob size
    ``size_ratio`` x radius, elongated up to ``max_elongation``, random
    orientation) is thresholded at the quantile that keeps ``keep_frac`` of the
    support.
    """
    dev = default_device(device)
    nf = int(torch.randint(n_foci[0], n_foci[1] + 1, (1,), generator=gen))
    sigma = radius_mm / math.sqrt(2 * math.log(20.0))  # support (prior > 0.05) radius = radius_mm
    prior = torch.zeros(shape, device=dev)
    foci = []
    for i in range(nf):
        off = [0.0, 0.0, 0.0] if i == 0 else [_rand(gen, -0.5, 0.5) * radius_mm / sp for sp in spacing]
        c = [cv + o for cv, o in zip(center_vox, off)]
        foci.append(c)
        r2 = offsets_mm(shape, c, spacing, dev).pow(2).sum(0)
        prior = torch.maximum(prior, torch.exp(-r2 / (2 * sigma ** 2)))
    elong = _rand(gen, 1.0, max_elongation)
    size = radius_mm * size_ratio
    field = gaussian_random_field(shape, mm_to_vox((size * elong, size, size / elong ** 0.5), spacing),
                                  device=dev, generator=gen)
    field = rotate_field(field, random_rotation_matrix(gen))[0, 0]
    support = prior > 0.05
    kf = _rand(gen, *keep_frac)
    inside = field[support]
    thr = torch.quantile(inside[torch.randperm(inside.numel(), generator=gen)[:200000].to(dev)]
                         if inside.numel() > 200000 else inside, 1 - kf)
    std = field.std() + 1e-6
    level = torch.where(support, (field - thr) / std, torch.full_like(field, -10.0))
    # soften the border of the support so that the shape does not get clipped flat
    level = torch.minimum(level, (prior - 0.05) * 20)
    info = {"shape": "grf_blob", "n_foci": nf, "keep_frac": round(kf, 2), "elongation": round(elong, 2)}
    if not exact:
        return level, info
    sp_t = torch.tensor([float(v) for v in spacing], device=dev)

    def fn(points):
        shp = (3,) + (1,) * (points.dim() - 1)
        pr = torch.zeros(points.shape[1:], device=points.device)
        for c in foci:
            ct = torch.tensor([float(v) for v in c], device=points.device).view(shp)
            r2 = ((points - ct) * sp_t.to(points.device).view(shp)).pow(2).sum(0)
            pr = torch.maximum(pr, torch.exp(-r2 / (2 * sigma ** 2)))
        f = sample_at(field, points)
        lev = torch.where(pr > 0.05, (f - thr) / std, torch.full_like(f, -10.0))
        return torch.minimum(lev, (pr - 0.05) * 20)
    return fn(grid_points(shape, dev)), info, fn


SHAPES = {"deformed_ellipsoid": deformed_ellipsoid, "grf_blob": grf_blob}


def draw_shape(modes: dict, shape, center_vox, radius_mm, spacing, gen=None, device=None, exact: bool = False, **kw):
    """Draw a shape mode according to weights ``modes`` (name -> weight) and build it:
    ``(level, info)``, or ``(level, info, level_fn)`` with ``exact``."""
    names = list(modes)
    w = torch.tensor([float(modes[n]) for n in names])
    name = names[int(torch.multinomial(w / w.sum(), 1, generator=gen))]
    return SHAPES[name](shape, center_vox, radius_mm, spacing, gen=gen, device=device, exact=exact, **kw.get(name, {}))


def inner_distance(mask: torch.Tensor, spacing) -> torch.Tensor:
    """Distance (mm) to the outside of ``mask``, 0 outside, (D,H,W)."""
    sd = signed_distance(mask, spacing)[0, 0]
    return sd.clamp(min=0)


def outer_distance(mask: torch.Tensor, spacing) -> torch.Tensor:
    """Distance (mm) to ``mask``, 0 inside, (D,H,W)."""
    return distance_to(mask, spacing)[0, 0]
