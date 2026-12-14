"""Scalar field primitives in pure torch.

Conventions used everywhere in ``torchio_transform.common``:

* volumes are 5D tensors ``(1, C, D, H, W)`` (batch, channel, then the three
  array axes, in the same order as the torchio data array, without the
  channel-first ``(C, X, Y, Z)`` -> here ``D, H, W`` are simply the 3 array
  axes ``i, j, k``);
* vector fields have 3 channels ordered like the array axes ``(i, j, k)``;
* sizes given in mm are converted with the voxel spacing of the grid they are
  computed on.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

Number = Union[int, float]


_DEVICE: Optional[torch.device] = None


def set_device(device: Optional[Union[str, torch.device]]) -> None:
    """Set the synthgen device, the single setting every transform and helper follows
    (``generate.py --device``); ``None`` goes back to the default (see :func:`default_device`)."""
    global _DEVICE
    _DEVICE = None if device in (None, "") else torch.device(device)


def default_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """The synthgen device: the one set by :func:`set_device`, else ``$SYNTHGEN_DEVICE``, else cuda when
    available. ``device`` (low-level helpers and their tests only) overrides it."""
    if device is not None:
        return torch.device(device)
    if _DEVICE is not None:
        return _DEVICE
    env = os.environ.get("SYNTHGEN_DEVICE")
    if env:
        return torch.device(env)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def as5d(x: torch.Tensor) -> torch.Tensor:
    """(D,H,W) or (C,D,H,W) -> (1,C,D,H,W)."""
    if x.dim() == 3:
        return x[None, None]
    if x.dim() == 4:
        return x[None]
    if x.dim() == 5:
        return x
    raise ValueError(f"expected a 3D, 4D or 5D tensor, got shape {tuple(x.shape)}")


def _per_axis(value: Union[Number, Sequence[Number]]) -> Tuple[float, float, float]:
    if isinstance(value, (int, float)):
        return (float(value),) * 3
    value = tuple(float(v) for v in value)
    if len(value) != 3:
        raise ValueError(f"expected 3 values, got {value}")
    return value


def mm_to_vox(mm: Union[Number, Sequence[Number]], spacing: Sequence[Number]) -> Tuple[float, float, float]:
    """Convert a length (scalar or per axis) in mm to voxels of a grid of ``spacing``."""
    mm3 = _per_axis(mm)
    return tuple(m / float(s) for m, s in zip(mm3, spacing))


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------
def gaussian_blur(x: torch.Tensor, sigma_vox: Union[Number, Sequence[Number]], truncate: float = 3.0) -> torch.Tensor:
    """Separable gaussian blur of a (1,C,D,H,W) tensor, replicate padding.

    ``sigma_vox`` is in voxels (scalar or one value per axis)."""
    x = as5d(x)
    sig = _per_axis(sigma_vox)
    C = x.shape[1]
    for axis, s in enumerate(sig):
        if s <= 0:
            continue
        r = max(1, int(math.ceil(truncate * s)))
        r = min(r, x.shape[2 + axis] - 1) if x.shape[2 + axis] > 1 else 0
        if r == 0:
            continue
        t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (t / s) ** 2)
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0] * 6
        pad[2 * (2 - axis)] = r
        pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape).repeat(C, 1, 1, 1, 1), groups=C)
    return x


# ---------------------------------------------------------------------------
# gaussian random fields
# ---------------------------------------------------------------------------
def gaussian_random_field(
    shape: Sequence[int],
    size_vox: Union[Number, Sequence[Number]],
    n_channels: int = 1,
    device: Optional[Union[str, torch.device]] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Zero-mean, unit-std gaussian random field of shape (1, n_channels, *shape).

    White noise filtered in Fourier space by a gaussian kernel: ``size_vox`` is
    the standard deviation (voxels, scalar or per axis) of the equivalent
    spatial smoothing, i.e. the typical size of the blobs. Anisotropic sizes
    give elongated structures along the axes; rotate with :func:`rotate_field`.
    """
    dev = default_device(device)
    shape = tuple(int(s) for s in shape)
    sig = _per_axis(size_vox)
    if generator is not None and generator.device != dev:
        noise = torch.randn((1, n_channels) + shape, generator=generator).to(dev)  # CPU generator: reproducible on any device
    else:
        noise = torch.randn((1, n_channels) + shape, device=dev, generator=generator)
    freqs = [torch.fft.fftfreq(shape[0], device=dev), torch.fft.fftfreq(shape[1], device=dev),
             torch.fft.rfftfreq(shape[2], device=dev)]
    fz, fy, fx = torch.meshgrid(*freqs, indexing="ij")
    filt = torch.exp(-2.0 * math.pi ** 2 * ((fz * sig[0]) ** 2 + (fy * sig[1]) ** 2 + (fx * sig[2]) ** 2))
    field = torch.fft.irfftn(torch.fft.rfftn(noise, dim=(-3, -2, -1)) * filt, s=shape, dim=(-3, -2, -1))
    mean = field.mean(dim=(-3, -2, -1), keepdim=True)
    std = field.std(dim=(-3, -2, -1), keepdim=True) + 1e-8
    return (field - mean) / std


def random_rotation_matrix(generator: Optional[torch.Generator] = None, max_deg: float = 180.0) -> torch.Tensor:
    """3x3 rotation, Euler angles uniform in [-max_deg, max_deg]."""
    a = (torch.rand(3, generator=generator) * 2 - 1) * math.radians(max_deg)
    cx, sx = math.cos(a[0]), math.sin(a[0])
    cy, sy = math.cos(a[1]), math.sin(a[1])
    cz, sz = math.cos(a[2]), math.sin(a[2])
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    return rz @ ry @ rx


def rotate_field(field: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Resample a scalar field (1,C,D,H,W) rotated about the volume centre
    (in voxel space, reflection padding). Used to orient anisotropic GRFs."""
    field = as5d(field)
    theta = torch.zeros(1, 3, 4, device=field.device, dtype=field.dtype)
    # affine_grid works in (x, y, z) = (k, j, i) order
    perm = torch.tensor([2, 1, 0])
    theta[0, :, :3] = rotation.to(field)[perm][:, perm]
    grid = F.affine_grid(theta, field.shape, align_corners=True)
    return F.grid_sample(field, grid, mode="bilinear", padding_mode="reflection", align_corners=True)


# ---------------------------------------------------------------------------
# distances and normals
# ---------------------------------------------------------------------------
def signed_distance(mask: torch.Tensor, spacing: Sequence[Number] = (1.0, 1.0, 1.0)) -> torch.Tensor:
    """Signed euclidean distance in mm, positive inside ``mask``, negative outside
    (scipy EDT, computed on CPU, returned on the mask device as (1,1,D,H,W))."""
    from scipy.ndimage import distance_transform_edt

    m = as5d(mask)[0, 0].bool().cpu().numpy()
    sp = tuple(float(s) for s in spacing)
    if m.all():
        inside = np.full(m.shape, np.inf, dtype=np.float32)
    else:
        inside = distance_transform_edt(m, sampling=sp).astype(np.float32)
    if not m.any():
        outside = np.full(m.shape, np.inf, dtype=np.float32)
    else:
        outside = distance_transform_edt(~m, sampling=sp).astype(np.float32)
    sd = np.where(m, inside, -outside)
    return torch.from_numpy(sd).to(as5d(mask).device)[None, None]


def distance_to(mask: torch.Tensor, spacing: Sequence[Number] = (1.0, 1.0, 1.0)) -> torch.Tensor:
    """Unsigned distance (mm) to ``mask`` (0 inside), (1,1,D,H,W)."""
    sd = signed_distance(mask, spacing)
    return (-sd).clamp(min=0)


def surface_normals(
    mask: torch.Tensor,
    spacing: Sequence[Number] = (1.0, 1.0, 1.0),
    smooth_mm: float = 2.0,
    signed_dist: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unit outward normals of ``mask`` (1,3,D,H,W), from the gradient of the
    smoothed signed distance (smoothing avoids crossing normals in concavities).
    Components follow the array axes and are expressed per mm."""
    sd = signed_distance(mask, spacing) if signed_dist is None else signed_dist
    sd = sd.clamp(-1e4, 1e4)
    if smooth_mm > 0:
        sd = gaussian_blur(sd, mm_to_vox(smooth_mm, spacing))
    g = torch.gradient(sd[0, 0], spacing=tuple(float(s) for s in spacing))
    n = -torch.stack(g)[None]  # sd decreases outwards -> outward normal = -grad
    return n / (n.norm(dim=1, keepdim=True) + 1e-8)


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    """C1 ramp 0 -> 1 on [0, 1]."""
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def downsample_mask(mask: torch.Tensor, out_shape: Sequence[int]) -> torch.Tensor:
    """Fraction of ``mask`` (1,1,D,H,W) covered in each cell of a coarser grid
    ``out_shape`` (adaptive average pooling), float in [0,1]."""
    m = as5d(mask).float()
    return F.adaptive_avg_pool3d(m, tuple(int(s) for s in out_shape))


def closing(mask: torch.Tensor, radius_mm: float, spacing: Sequence[Number] = (1.0, 1.0, 1.0)) -> torch.Tensor:
    """Morphological closing (dilation then erosion by ``radius_mm``) of a binary
    mask, via distance maps. Gives the smooth envelope of a folded structure
    (e.g. the brain without its sulci), (1,1,D,H,W) bool."""
    m = as5d(mask).bool()
    dil = distance_to(m, spacing) <= radius_mm
    return ~(distance_to(~dil, spacing) <= radius_mm)


def distance_to_capped(mask: torch.Tensor, spacing: Sequence[Number] = (1.0, 1.0, 1.0),
                       max_mm: float = 10.0) -> torch.Tensor:
    """Approximate distance (mm) to ``mask`` up to ``max_mm`` (inf beyond), (D,H,W) float.

    Fast GPU alternative to :func:`distance_to` for short ranges: successive
    dilations alternating 6- and 26-connectivity (octagonal metric, error of
    a few %), one step per voxel. Isotropic voxels assumed (uses the mean spacing).
    """
    m = as5d(mask).float()
    dev = default_device()
    m = m.to(dev)
    sp = float(sum(float(s) for s in spacing) / 3)
    n = int(math.ceil(max_mm / sp))
    dist = torch.full(m.shape, float("inf"), device=dev)
    dist[m > 0] = 0.0
    cur = m
    k6 = torch.zeros(1, 1, 3, 3, 3, device=dev)
    k6[0, 0, 1, 1, :] = k6[0, 0, 1, :, 1] = k6[0, 0, :, 1, 1] = 1
    for i in range(1, n + 1):
        if i % 2:
            nxt = (F.conv3d(cur, k6, padding=1) > 0).float()
        else:
            nxt = F.max_pool3d(cur, 3, stride=1, padding=1)
        new = (nxt > 0) & (cur == 0)
        dist[new] = i * sp
        cur = nxt
    return dist[0, 0]


def geodesic_distance(seed: torch.Tensor, speed: torch.Tensor, spacing: Sequence[Number] = (1.0, 1.0, 1.0),
                      max_mm: float = 30.0, max_iter: Optional[int] = None) -> torch.Tensor:
    """Geodesic (travel-time) distance in mm from ``seed`` through a medium of
    local ``speed`` (0 = not crossable), (D,H,W) float, inf where not reached.

    Iterative relaxation on the 26-neighbourhood (GPU friendly): the cost of a
    step is its length / mean speed of the two voxels. The result is a
    connected growth from the seed (it never jumps across a zero-speed gap),
    and distances beyond ``max_mm`` are left at inf.
    """
    sp = [float(s) for s in spacing]
    dev = speed.device
    D = torch.full(speed.shape, float("inf"), device=dev)
    D[seed.to(dev).bool()] = 0.0
    sp_ = speed.float().clamp(min=0)
    INF = float("inf")
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    lens = [math.sqrt((a * sp[0]) ** 2 + (b * sp[1]) ** 2 + (c * sp[2]) ** 2) for a, b, c in offs]
    n_iter = max_iter or int(math.ceil(max_mm / min(sp) / max(float(sp_[sp_ > 0].min()) if (sp_ > 0).any() else 1.0, 0.05))) + 2
    pad = lambda x, v: F.pad(x[None, None], (1, 1, 1, 1, 1, 1), value=v)[0, 0]
    sp_pad = pad(sp_, 0.0)
    for _ in range(n_iter):
        Dp = pad(D, INF)
        new = D
        for (a, b, c), L in zip(offs, lens):
            sl = (slice(1 + a, Dp.shape[0] - 1 + a), slice(1 + b, Dp.shape[1] - 1 + b), slice(1 + c, Dp.shape[2] - 1 + c))
            v = 0.5 * (sp_ + sp_pad[sl])
            cand = Dp[sl] + torch.where(v > 0, L / v.clamp(min=1e-6), torch.full_like(v, INF))
            new = torch.minimum(new, cand)
        new = torch.where(sp_ > 0, new, D)  # only crossable voxels get updated
        new = torch.where(new > max_mm, torch.full_like(new, INF), new)
        if torch.equal(new, D):
            break
        D = new
    return D
