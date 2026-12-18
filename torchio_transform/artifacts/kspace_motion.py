"""KSpaceMotion: MRI motion artefact simulated in k-space (CPU or GPU).

Port of ``RandomMotionGPU`` / ``MotionGPU`` of ``kspace_motion`` (Cartesian sampling):

1. a random time course of the rigid pose of the head (3 translations in voxels, 3 rotations
   in degrees) is drawn: Perlin noise + swallowing-like movements + sudden steps, then
   rescaled so that the largest pose difference matches a global amplitude (Gallichan et al.,
   retroMoCo);
2. the time course is interpolated to the planes of the slowest phase-encoding axis: every
   plane of k-space is acquired at its own pose;
3. a rigid motion (R, t) of the object seen in k-space: the sample at the nominal position ``k``
   is the k-space of the still object at ``R.T k``, times the phase ``exp(-i t . k)``. Computed
   with a type-2 NUFFT (``pytorch_finufft``: finufft on CPU, cufinufft on GPU);
4. the image is the magnitude of the inverse FFT of this corrupted k-space.

All the k-space work (coordinates, NUFFT, FFT) runs on ``device``: the coordinates of all the
planes are rotated at once (no python loop), in float32 (fast on GPU).
"""
from __future__ import annotations

import logging
import math
import random
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio
from scipy.interpolate import pchip_interpolate

from ..common.fields import default_device

logger = logging.getLogger(__name__)

Range = Union[float, Sequence[float]]


# ---------------------------------------------------------------------------- rotations
# axis sequences for Euler angles (from transforms3d.euler, M. Brett), batched in torch
_NEXT_AXIS = [1, 2, 0, 1]
_AXES2TUPLE = {"sxyz": (0, 0, 0, 0), "syxz": (1, 1, 0, 0)}


def euler2mat(ai: torch.Tensor, aj: torch.Tensor, ak: torch.Tensor, axes: str = "sxyz") -> torch.Tensor:
    """Rotation matrices (L, 3, 3) from Euler angles (L,) in radians (static frame, no repetition)."""
    firstaxis, parity, repetition, frame = _AXES2TUPLE[axes]
    i = firstaxis
    j = _NEXT_AXIS[i + parity]
    k = _NEXT_AXIS[i - parity + 1]
    if frame:
        ai, ak = ak, ai
    if parity:
        ai, aj, ak = -ai, -aj, -ak
    si, sj, sk = torch.sin(ai), torch.sin(aj), torch.sin(ak)
    ci, cj, ck = torch.cos(ai), torch.cos(aj), torch.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    M = torch.eye(3, device=ai.device, dtype=ai.dtype).repeat(*ai.shape, 1, 1)
    M[..., i, i] = cj * ck
    M[..., i, j] = sj * sc - cs
    M[..., i, k] = sj * cc + ss
    M[..., j, i] = cj * sk
    M[..., j, j] = sj * ss + cc
    M[..., j, k] = sj * cs - sc
    M[..., k, i] = -sj
    M[..., k, j] = cj * si
    M[..., k, k] = cj * ci
    return M


def pose_matrices(poses: torch.Tensor, rot_order: str = "yxz") -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotations (L, 3, 3) and translations (L, 3) of L poses (6, L) = (tx, ty, tz, rx, ry, rz in degrees).
    Default ``yxz``: same convention as SimpleITK (and kspace_motion)."""
    rot = torch.deg2rad(poses[3:6])
    if rot_order == "xyz":
        R = euler2mat(rot[0], rot[1], rot[2], axes="sxyz")
    elif rot_order == "yxz":
        R = euler2mat(rot[1], rot[0], rot[2], axes="syxz")
    else:
        raise NotImplementedError(f"rotation order {rot_order} not implemented")
    return R, poses[:3].T.contiguous()


# ---------------------------------------------------------------------------- NUFFT backend
def _nufft_type2(points: torch.Tensor, image: torch.Tensor, eps: float) -> torch.Tensor:
    """Type-2 NUFFT (uniform image -> non-uniform k-space points), modes centred, isign -1.
    On CUDA without cufinufft, falls back on finufft (CPU) with a warning."""
    import pytorch_finufft  # lazy: optional dependency of synthgen
    from pytorch_finufft import functional as pf

    device = image.device
    if device.type == "cuda" and not getattr(pf, "CUFINUFFT_AVAIL", False):
        warnings.warn("KSpaceMotion: cufinufft is not installed, the NUFFT runs on CPU (pip install cufinufft)")
        out = pf.finufft_type2(points.cpu(), image.cpu(), modeord=0, isign=-1, eps=eps)
        return out.to(device)
    return pf.finufft_type2(points, image, modeord=0, isign=-1, eps=eps)


# ---------------------------------------------------------------------------- transform
class KSpaceMotion(tio.IntensityTransform):
    r"""Simulate a motion artefact in k-space, from a random time course of rigid head poses.

    The same motion is applied to every scalar image of the subject (label maps untouched).

    Time course (6 x ``n_t``: 3 translations in voxels, 3 rotations in degrees), redrawn at
    every call unless ``euler_motion_params`` is given:

    Parameters
    ----------
    n_t : number of points of the simulated time course (interpolated afterwards to the
        number of planes of the slowest phase-encoding axis).
    max_disp, max_rot : (min, max) amplitude of the Perlin noise in translation / rotation.
    noise_base : (min, max) number of octaves of the Perlin noise; optional third value =
        probability of adding this noise.
    swallow_frequency : (min, max) number of swallowing movements (z translation + pitch),
        max excluded (``(0, 1)`` -> none); optional third value = probability.
    swallow_magnitude : (min, max) magnitude of the swallowing movements.
    sudden_frequency : (min, max) number of sudden movements (steps in every direction),
        max excluded; optional third value = probability.
    sudden_magnitude : (min, max) magnitude of the sudden movements.
    max_global_disp, max_global_rot : (min, max): the time course is rescaled so that the
        largest distance between two poses (translation / rotation) is a value drawn in this
        range. None: no rescaling.
    preserve_center_frequency_pct : fraction of the time course, around its middle (the
        centre of k-space for the linear order), set to the reference pose (0).
    euler_motion_params : fixed time course (6, T) (array, list or tensor); nothing is drawn
        then (the transform is deterministic, apart from ``phase_encoding_choice``).
    phase_encoding_choice : candidate axes for the slowest phase-encoding axis (one drawn at
        every call); the motion happens between its planes.
    kspace_order : fixed k-space axis order (the last one is the slowest); overrides
        ``phase_encoding_choice``.
    rot_order : Euler convention, ``yxz`` (SimpleITK) or ``xyz``.
    nufft_eps : tolerance of the NUFFT.
    device : where the k-space is computed (default: ``$SYNTHGEN_DEVICE``, else cuda when
        available). The NUFFT needs ``finufft`` on CPU, ``cufinufft`` on GPU.
    seed : optional seed of the draws (same time course at every call).

    The drawn values are appended to ``subject["applied_params"]`` and kept in
    ``self.last_params`` / ``self.last_euler_motion_params``.
    """

    def __init__(
        self,
        n_t: int = 200,
        max_disp: Range = (8, 10),
        max_rot: Range = (8, 10),
        noise_base: Sequence[float] = (5, 15),
        swallow_frequency: Sequence[float] = (1, 5),
        swallow_magnitude: Range = (5, 10),
        sudden_frequency: Sequence[float] = (1, 5),
        sudden_magnitude: Range = (5, 10),
        max_global_disp: Optional[Range] = (5, 10),
        max_global_rot: Optional[Range] = (5, 10),
        preserve_center_frequency_pct: float = 0.0,
        euler_motion_params: Optional[Union[List, np.ndarray, torch.Tensor]] = None,
        phase_encoding_choice: Union[int, Sequence[int]] = (1,),
        kspace_order: Optional[Sequence[int]] = None,
        rot_order: str = "yxz",
        nufft_eps: float = 1e-6,
        device: Optional[str] = None,
        seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_t = int(n_t)
        self.max_disp = max_disp
        self.max_rot = max_rot
        self.noise_base = noise_base
        self.swallow_frequency = swallow_frequency
        self.swallow_magnitude = swallow_magnitude
        self.sudden_frequency = sudden_frequency
        self.sudden_magnitude = sudden_magnitude
        self.max_global_disp = max_global_disp
        self.max_global_rot = max_global_rot
        self.preserve_center_frequency_pct = preserve_center_frequency_pct
        if isinstance(phase_encoding_choice, int):
            phase_encoding_choice = [phase_encoding_choice]
        self.phase_encoding_choice = [int(a) for a in phase_encoding_choice]
        self.kspace_order = None if kspace_order is None else [int(a) for a in kspace_order]
        self.rot_order = rot_order
        self.nufft_eps = nufft_eps
        self.device = default_device(device)
        self.seed = seed

        if euler_motion_params is not None:
            p = torch.as_tensor(np.asarray(euler_motion_params, dtype=np.float64))
            if p.ndim != 2 or p.shape[0] != 6:
                raise ValueError(f"KSpaceMotion: euler_motion_params must be (6, T), got {tuple(p.shape)}")
            euler_motion_params = p
        self.euler_motion_params = euler_motion_params
        if self.kspace_order is not None and sorted(self.kspace_order) != [0, 1, 2]:
            raise ValueError(f"KSpaceMotion: kspace_order must be a permutation of (0, 1, 2), got {self.kspace_order}")
        if any(a not in (0, 1, 2) for a in self.phase_encoding_choice):
            raise ValueError(f"KSpaceMotion: phase_encoding_choice must be axes in (0, 1, 2), got {phase_encoding_choice}")
        if euler_motion_params is None and all(self._proba(v) == 0 for v in
                                               (noise_base, swallow_frequency, sudden_frequency)):
            raise ValueError("KSpaceMotion: noise, swallow and sudden movements all have a probability 0")

        self.args_names = [
            "n_t", "max_disp", "max_rot", "noise_base", "swallow_frequency", "swallow_magnitude",
            "sudden_frequency", "sudden_magnitude", "max_global_disp", "max_global_rot",
            "preserve_center_frequency_pct", "phase_encoding_choice", "kspace_order", "rot_order", "seed",
        ]
        self.last_params: Dict = {}
        self.last_euler_motion_params: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ random draws
    def generator(self) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed if self.seed is not None else random.randint(0, 2 ** 31 - 1))
        return g

    @staticmethod
    def _uniform(gen: torch.Generator, lo: float = 0.0, hi: float = 1.0, n: Optional[int] = None):
        u = torch.rand(1 if n is None else n, generator=gen, dtype=torch.float64)
        u = lo + (hi - lo) * u
        return float(u) if n is None else u.numpy()

    def _range(self, value: Range, gen: torch.Generator) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        return self._uniform(gen, float(value[0]), float(value[1]))

    @staticmethod
    def _proba(value) -> float:
        return float(value[2]) if isinstance(value, (list, tuple)) and len(value) == 3 else 1.0

    @staticmethod
    def _randint(value, gen: torch.Generator) -> int:
        """Integer in [min, max) (kspace_motion convention), or the given integer."""
        if isinstance(value, (int, float)):
            return int(value)
        lo, hi = int(value[0]), int(value[1])
        return lo if hi <= lo else int(torch.randint(lo, hi, (1,), generator=gen))

    def random_params(self, gen: torch.Generator) -> Dict:
        p = {
            "max_disp": self._range(self.max_disp, gen),
            "max_rot": self._range(self.max_rot, gen),
            "noise_base": self._range(self.noise_base[:2] if not isinstance(self.noise_base, (int, float))
                                      else self.noise_base, gen),
            "swallow_magnitude": [self._range(self.swallow_magnitude, gen), self._range(self.swallow_magnitude, gen)],
            "sudden_magnitude": [self._range(self.sudden_magnitude, gen), self._range(self.sudden_magnitude, gen)],
            "swallow_frequency": self._randint(self.swallow_frequency, gen),
            "sudden_frequency": self._randint(self.sudden_frequency, gen),
            "max_global_disp": self._range(self.max_global_disp, gen) if self.max_global_disp is not None else None,
            "max_global_rot": self._range(self.max_global_rot, gen) if self.max_global_rot is not None else None,
        }
        # types of movement included (at least one)
        probas = [self._proba(v) for v in (self.noise_base, self.swallow_frequency, self.sudden_frequency)]
        do = [False, False, False]
        while not any(do):
            do = [self._uniform(gen) <= pr for pr in probas]
        if not do[0]:
            p["noise_base"] = 0
        if not do[1]:
            p["swallow_frequency"] = 0
        if not do[2]:
            p["sudden_frequency"] = 0
        return p

    def _perlin_noise_1d(self, npts: int, octaves: float, gen: torch.Generator) -> np.ndarray:
        """1D Perlin-like noise in [0, 1]: sum of PCHIP-interpolated random values, octave i
        (2**i times fewer nodes) weighted by 2**i."""
        weights = np.power(2.0, np.arange(int(round(octaves))))
        xvals = np.linspace(0, 1, npts)
        total = np.zeros(npts)
        for i, w in enumerate(weights):
            this_npts = round(npts / 2 ** i)
            if this_npts > 1:
                total += w * pchip_interpolate(np.linspace(0, 1, this_npts), self._uniform(gen, n=this_npts), xvals)
        total = total - total.min()
        mx = total.max()
        return total / mx if mx > 0 else total

    def simulate_trajectory(self, gen: torch.Generator) -> Tuple[np.ndarray, Dict]:
        """Random time course (6, n_t): translations (voxels) then rotations (degrees)."""
        p = self.random_params(gen)
        n_t = self.n_t
        if p["noise_base"] > 0:
            params = np.stack([self._perlin_noise_1d(n_t, p["noise_base"], gen) - 0.5 for _ in range(6)])
            params[:3] *= p["max_disp"]
            params[3:] *= p["max_rot"]
        else:
            params = np.zeros((6, n_t))

        # swallowing-like movements: z translation and pitch
        if p["swallow_frequency"] > 0:
            base = np.exp(-np.linspace(0, 100, n_t))
            trace = np.zeros(n_t)
            for _ in range(p["swallow_frequency"]):
                trace += np.roll(base, int(round(self._uniform(gen) * n_t)))
            params[2] += p["swallow_magnitude"][0] * trace
            params[3] += p["swallow_magnitude"][1] * trace

        # sudden movements in any direction (steps)
        if p["sudden_frequency"] > 0:
            trace = np.zeros_like(params)
            for _ in range(p["sudden_frequency"]):
                it = int(np.ceil(self._uniform(gen) * n_t))
                step = np.concatenate([p["sudden_magnitude"][0] * (2 * self._uniform(gen, n=3) - 1),
                                       p["sudden_magnitude"][1] * (2 * self._uniform(gen, n=3) - 1)])
                trace[:, it:] += step[:, None]
            params += trace

        if self.preserve_center_frequency_pct:
            c = n_t // 2
            nb = int(np.floor(n_t * self.preserve_center_frequency_pct / 2))
            params[:, c - nb:c + nb] = 0

        # rescale so that the largest distance between two poses is the drawn global amplitude
        for sl, key in ((slice(0, 3), "max_global_disp"), (slice(3, 6), "max_global_rot")):
            if p[key] is None:
                continue
            x = torch.from_numpy(params[sl].T)
            dmax = float(torch.cdist(x, x).max())
            if dmax > 0:
                params[sl] *= p[key] / dmax
        return params, p

    def draw_kspace_order(self, gen: torch.Generator) -> List[int]:
        """Slowest axis drawn among ``phase_encoding_choice`` (last), the two others in random order."""
        if self.kspace_order is not None:
            return list(self.kspace_order)
        slow = self.phase_encoding_choice[int(torch.randint(len(self.phase_encoding_choice), (1,), generator=gen))]
        others = [a for a in torch.randperm(3, generator=gen).tolist() if a != slow]
        return others + [slow]

    # ------------------------------------------------------------------ k-space
    @staticmethod
    def interpolate_time_course(params: torch.Tensor, n: int) -> torch.Tensor:
        """Linear interpolation of the time course (6, T) to n evenly spaced instants (6, n)."""
        if params.shape[1] == n:
            return params
        if params.shape[1] == 1:
            return params.expand(6, n).clone()
        return F.interpolate(params[None], size=n, mode="linear", align_corners=True)[0]

    def kspace_coordinates(self, poses: torch.Tensor, shape: Sequence[int], slow: int
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Moved k-space coordinates (3, N) and phases (N,) of the N samples (C order of ``shape``),
        the planes of the axis ``slow`` acquired at the poses (6, shape[slow])."""
        device = poses.device
        poses = poses.clone()
        # odd sizes: the NUFFT grid is offset by half a sample w.r.t. the FFT one (one voxel compensation)
        poses[:3] -= torch.tensor([float(s % 2) for s in shape], device=device, dtype=poses.dtype)[:, None]
        R, t = pose_matrices(poses, self.rot_order)
        R, t = R.float(), t.float()                                         # (P, 3, 3), (P, 3)
        axes = [(torch.arange(n, device=device, dtype=torch.float32) / n - 0.5) * (2 * math.pi) for n in shape]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"))            # (3, X, Y, Z)
        g = grid.movedim(slow + 1, 1)                                       # (3, P, A, B)
        moved = torch.einsum("pji,jpab->ipab", R, g)                        # R.T k
        phase = torch.einsum("pj,jpab->pab", t, g)                          # t . k
        moved = moved.movedim(1, slow + 1).reshape(3, -1).contiguous()
        phase = phase.movedim(0, slow).reshape(-1).contiguous()
        return moved, phase

    def corrupt(self, image: torch.Tensor, params: torch.Tensor, slow: int) -> torch.Tensor:
        """Magnitude image of the k-space of ``image`` (3D, on the compute device) acquired with the
        time course ``params`` (6, T) along the planes of the axis ``slow``."""
        shape = tuple(image.shape)
        poses = self.interpolate_time_course(params.to(device=image.device, dtype=torch.float64), shape[slow])
        values = image.to(torch.complex64)
        if bool(torch.any(poses != 0)):
            points, phase = self.kspace_coordinates(poses, shape, slow)
            k = _nufft_type2(points, values, self.nufft_eps)
            k = (k * torch.exp(-1j * phase)).reshape(shape)
        else:  # no motion: plain FFT (same centring as the NUFFT)
            k = torch.fft.fftshift(torch.fft.fftn(torch.fft.fftshift(values)))
        return torch.abs(torch.fft.ifftshift(torch.fft.ifftn(k)))

    # ------------------------------------------------------------------ torchio
    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        gen = self.generator()
        order = self.draw_kspace_order(gen)
        if self.euler_motion_params is not None:
            params_np, drawn = self.euler_motion_params.numpy(), {}
        else:
            params_np, drawn = self.simulate_trajectory(gen)
        params = torch.as_tensor(params_np, dtype=torch.float64)
        slow = order[-1]

        for name, image in self.get_images_dict(subject).items():
            data = image.data
            out = torch.empty_like(data)
            for c in range(data.shape[0]):
                corrupted = self.corrupt(data[c].to(self.device, torch.float32), params, slow)
                out[c] = corrupted.to(device=data.device, dtype=data.dtype)
            image.set_data(out)

        trans, rot = params[:3], params[3:]
        self.last_euler_motion_params = params
        self.last_params = {
            "name": "KSpaceMotion", "kspace_order": order, **drawn,
            "max_abs_translation_vox": round(float(trans.abs().max()), 3),
            "max_abs_rotation_deg": round(float(rot.abs().max()), 3),
            "max_pose_distance_vox": round(float(torch.cdist(trans.T, trans.T).max()), 3),
            "max_pose_distance_deg": round(float(torch.cdist(rot.T, rot.T).max()), 3),
        }
        subject["applied_params"] = list(subject.get("applied_params", [])) + [self.last_params]
        logger.info("[KSpaceMotion] kspace_order=%s, max |t|=%.2f vox, max |r|=%.2f deg", order,
                    self.last_params["max_abs_translation_vox"], self.last_params["max_abs_rotation_deg"])
        return subject
