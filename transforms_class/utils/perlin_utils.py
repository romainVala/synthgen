"""Fractal Perlin (gradient) noise in torch.

Replaces the ``noise`` library (``pnoise3`` called voxel by voxel through
``np.vectorize``: minutes per volume, core dumps for large ``base``). Vectorised on a
lattice of random unit gradients, quintic fade, octaves summed with amplitude
``persistence ** o`` and frequency ``lacunarity ** o``, normalised by the sum of the
amplitudes (same convention as ``pnoise3``: values roughly in [-1, 1]). Octaves whose
period is below ``min_period`` voxels are skipped (invisible, pure cost).
Runs on CPU or GPU; reproducible with ``base`` (seed).
"""
from typing import Optional, Sequence

import numpy as np
import torch


def random_perlin_threshold(end: float = 0.4, step: float = 0.05, start: float = 0.0) -> float:
    """Biased random float between start and end (step size), smaller values more likely."""
    values = np.arange(start, end + step, step)
    weights = np.exp(-np.arange(len(values)))
    weights /= weights.sum()
    return np.random.choice(values, p=weights)


def _fade(t: torch.Tensor) -> torch.Tensor:
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin_octave(shape: Sequence[int], period: float, gen: torch.Generator,
                  device: Optional[torch.device] = None) -> torch.Tensor:
    """One octave of 3D Perlin noise with a lattice spacing of ``period`` voxels."""
    device = device or torch.device("cpu")
    coords, cells = [], []
    for n in shape:
        p = torch.arange(n, dtype=torch.float32) / period + float(torch.rand(1, generator=gen))  # random offset
        i = torch.floor(p).long()
        coords.append((p - i).to(device))
        cells.append(i.to(device))
    gshape = [int(c.max()) + 2 for c in cells]
    g = torch.randn(*gshape, 3, generator=gen).to(device)
    g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    fx, fy, fz = coords
    ix, iy, iz = cells
    u, v, w = _fade(fx)[:, None, None], _fade(fy)[None, :, None], _fade(fz)[None, None, :]
    out = None
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                gc = g[(ix + dx)[:, None, None], (iy + dy)[None, :, None], (iz + dz)[None, None, :]]
                dot = (gc[..., 0] * (fx - dx)[:, None, None] + gc[..., 1] * (fy - dy)[None, :, None]
                       + gc[..., 2] * (fz - dz)[None, None, :])
                wgt = (u if dx else 1 - u) * (v if dy else 1 - v) * (w if dz else 1 - w)
                out = dot * wgt if out is None else out + dot * wgt
    # scaled to the same spread as noise.pnoise3 (std ~0.27 for one octave), values within [-1, 1]
    return out * 1.41


def fractal_perlin(shape: Sequence[int], scale: float = 20.0, octaves: int = 4, lacunarity: float = 2.0,
                   persistence: float = 0.5, base: int = 0, min_period: float = 2.0,
                   device: Optional[torch.device] = None) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(int(base))
    total, amp_sum = None, 0.0
    for o in range(max(1, int(octaves))):
        period = scale / (lacunarity ** o)
        if o > 0 and period < min_period:
            break
        amp = persistence ** o
        n = perlin_octave(shape, period, gen, device) * amp
        total = n if total is None else total + n
        amp_sum += amp
    return total / amp_sum


def generate_perlin_map(
    shape: tuple,
    scale: float = 20.0,
    octaves: int = 4,
    lacunarity: float = 2.0,
    base: int = 0,
    threshold: Optional[float] = None,
    normalize: bool = False,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Perlin noise volume of ``shape`` (torch tensor).

    threshold : values below it (raw noise, ~[-1, 1]) are set to 0.
    normalize : min-max normalisation to [0, 1] (constant map -> zeros).
    """
    out = fractal_perlin(shape, scale=scale, octaves=octaves, lacunarity=lacunarity, base=base, device=device)
    if threshold is not None:
        out = torch.where(out < threshold, torch.zeros_like(out), out)
    if normalize:
        rng = out.max() - out.min()
        out = (out - out.min()) / rng if rng > 1e-8 else torch.zeros_like(out)
    return out
