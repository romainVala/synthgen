"""KSpaceMotion: MRI motion artefact simulated in k-space (CPU or GPU).

Port of ``RandomMotionGPU`` / ``MotionGPU`` of ``kspace_motion`` (Cartesian sampling), itself a port of the
TorchIO 1 ``RandomMotionFromTimeCourse`` (finufft on numpy + SimpleITK Elastix):

1. a random time course of the rigid pose of the head (3 translations in mm, 3 rotations
   in degrees) is drawn: Perlin noise + swallowing-like movements + sudden steps, then
   rescaled so that the largest pose difference matches a global amplitude (Gallichan et al.,
   retroMoCo);
2. the time course is interpolated to the planes of the slowest phase-encoding axis: every
   plane of k-space is acquired at its own pose; optionally shifted so that the reference pose
   is the one of the k-space centre (``displacement_shift_strategy``);
3. a rigid motion (R, t) of the object seen in k-space: the sample at the nominal position ``k``
   is the k-space of the still object at ``R.T k``, times the phase ``exp(-i t . k)``. Computed
   with a type-2 NUFFT (``pytorch_finufft``: finufft on CPU, cufinufft on GPU);
4. the image is the magnitude of the inverse FFT of this corrupted k-space, optionally
   coregistered back onto the still image (``coregistration_to_orig``, Elastix algorithm of
   :mod:`torchio_transform.registration.elastixtorch`).

All the k-space work runs on the synthgen device (:func:`torchio_transform.common.fields.default_device`,
one setting for the whole run: ``generate.py --device``, else ``$SYNTHGEN_DEVICE``, else cuda); on a GPU
error (out of memory, cufinufft missing or failing) the image is redone on CPU, with a warning.

TorchIO 2: ``make_params`` draws one seed per subject; the history holds ``{"seed": s}`` and
``apply_with_params(subject, {"seed": s})`` replays exactly (as the anomaly transforms). The detailed
draws are appended to the subject metadata ``applied_params``. TorchIO 1: same draws, the seed is only in
``applied_params``.
"""
from __future__ import annotations

import ctypes
import importlib.util
import logging
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio
from scipy.interpolate import pchip_interpolate

from utils.tio_compat import TIO2

from ..common.fields import default_device

logger = logging.getLogger(__name__)

Range = Union[float, Sequence[float]]
SHIFT_STRATEGIES = (None, "center_zero", "1D_wFT", "1D_wFT2")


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
_PF = None
_WARNED = set()
_EPS_OK: Dict = {}  # (grid shape, device type) -> tolerance accepted by finufft (no retry, no stderr message)


def _warn_once(key: str, msg: str):
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(msg)


def _preload_cuda12_wheels():
    """The cufinufft wheels link the CUDA 12 runtime and cuFFT (libcudart.so.12, libcufft.so.11), which a
    torch built for CUDA 13 does not bring: load them from the ``nvidia-cuda-runtime-cu12`` /
    ``nvidia-cufft-cu12`` wheels when they are installed (pip install nvidia-cuda-runtime-cu12 nvidia-cufft-cu12)."""
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    for root in spec.submodule_search_locations:
        for sub, pattern in (("cuda_runtime", "libcudart.so.12*"), ("nvjitlink", "libnvJitLink.so.12*"),
                             ("cufft", "libcufft.so.11*")):
            for lib in sorted((Path(root) / sub / "lib").glob(pattern))[:1]:
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _nufft_module():
    """``pytorch_finufft.functional``, with cufinufft made available when possible (lazy: optional dependency)."""
    global _PF
    if _PF is not None:
        return _PF
    try:
        import cufinufft  # noqa: F401
    except Exception:  # ImportError, or OSError of a missing CUDA library
        _preload_cuda12_wheels()
    try:
        from pytorch_finufft import functional as pf
    except ImportError as e:
        raise ImportError("KSpaceMotion needs pytorch_finufft and finufft (CPU) / cufinufft (GPU): "
                          "pip install pytorch-finufft finufft cufinufft") from e
    if not getattr(pf, "CUFINUFFT_AVAIL", False):
        try:
            import cufinufft
            pf.cufinufft, pf.CUFINUFFT_AVAIL = cufinufft, True
        except Exception:
            pass
    _PF = pf
    return pf


def _nufft_type2(points: torch.Tensor, image: torch.Tensor, eps: float) -> Tuple[torch.Tensor, Dict]:
    """Type-2 NUFFT (uniform image -> non-uniform k-space points), modes centred, isign -1, on the device of
    ``image``. In single precision finufft refuses a tolerance below its conditioning limit (~1e-6 for a 16^3
    grid, more for larger ones): the tolerance is then relaxed by 10 until accepted (up to 1e-3).
    On CUDA without a working cufinufft (or out of GPU memory), runs on CPU with a warning.
    Returns the samples and ``{"nufft": backend, "nufft_eps": eps used}``."""
    pf = _nufft_module()
    device = image.device
    if device.type == "cuda" and not getattr(pf, "CUFINUFFT_AVAIL", False):
        _warn_once("nocufinufft", "KSpaceMotion: cufinufft is not importable, the NUFFT runs on CPU "
                                  "(pip install cufinufft nvidia-cuda-runtime-cu12 nvidia-cufft-cu12)")
        k, info = _nufft_type2(points.cpu(), image.cpu(), eps)
        return k.to(device), info
    key = (tuple(image.shape), device.type)
    e = max(float(eps), _EPS_OK.get(key, 0.0))
    if device.type == "cpu":  # finufft single precision: limit ~6.4e-8 x the largest size (checked 16 to 468)
        e = max(e, 7e-8 * max(image.shape))
    else:  # cufinufft allocates outside the torch caching allocator: give it back what torch holds unused
        torch.cuda.empty_cache()
    while True:
        try:
            out = pf.finufft_type2(points, image, modeord=0, isign=-1, eps=e)
            _EPS_OK[key] = e
            return out, {"nufft": "cufinufft" if device.type == "cuda" else "finufft", "nufft_eps": e}
        except RuntimeError as err:
            if "tolerance" in str(err) and e < 1e-3:
                e *= 10
                continue
            if device.type == "cuda":
                _warn_once(f"gpufail{tuple(image.shape)}", f"KSpaceMotion: cufinufft failed on {tuple(image.shape)} "
                                                           f"({err}), NUFFT on CPU")
                torch.cuda.empty_cache()
                k, info = _nufft_type2(points.cpu(), image.cpu(), eps)
                return k.to(device), info
            raise


# ---------------------------------------------------------------------------- transform
class KSpaceMotion(tio.IntensityTransform):
    r"""Simulate a motion artefact in k-space, from a random time course of rigid head poses.

    The same motion is applied to every scalar image of the subject (label maps untouched).

    Time course (6 x ``n_t``: 3 translations in mm, 3 rotations in degrees), redrawn at
    every call unless ``euler_motion_params`` is given. Translations are in **mm** by default
    (``translation_unit="mm"``): the same motion at every resolution; they are converted to voxels with the
    spacing of each image. ``translation_unit="vox"``: voxels, as in ``RandomMotionFromTimeCourse`` (identical
    at 1 mm). The rotations act on the voxel grid: exact for isotropic images only (warning otherwise).

    Parameters (``RandomMotionFromTimeCourse`` name in brackets, see ``utils.tio_v1_names``)
    ----------
    n_t (nT) : number of points of the simulated time course (interpolated afterwards to the
        number of planes of the slowest phase-encoding axis).
    max_disp, max_rot (maxDisp, maxRot) : (min, max) amplitude of the Perlin noise in translation / rotation.
    noise_base (noiseBasePars) : (min, max) number of octaves of the Perlin noise; optional third value =
        probability of adding this noise.
    swallow_frequency (swallowFrequency) : (min, max) number of swallowing movements (z translation + pitch),
        max excluded (``(0, 1)`` -> none); optional third value = probability.
    swallow_magnitude (swallowMagnitude) : (min, max) magnitude of the swallowing movements.
    sudden_frequency (suddenFrequency) : (min, max) number of sudden movements (steps in every direction),
        max excluded; optional third value = probability.
    sudden_magnitude (suddenMagnitude) : (min, max) magnitude of the sudden movements.
    max_global_disp, max_global_rot (maxGlobalDisp, maxGlobalRot) : (min, max): the time course is rescaled
        so that the largest distance between two poses (translation / rotation) is a value drawn in this
        range. None: no rescaling.
    preserve_center_frequency_pct : fraction of the time course, around its middle (the
        centre of k-space for the linear order), set to the reference pose (0).
    euler_motion_params : fixed time course (6, T) (array, list or tensor); nothing is drawn
        then (the transform is deterministic, apart from ``phase_encoding_choice``).
    phase_encoding_choice : candidate axes for the slowest phase-encoding axis (one drawn at
        every call); the motion happens between its planes.
    kspace_order : fixed k-space axis order (the last one is the slowest); overrides
        ``phase_encoding_choice``.
    displacement_shift_strategy : reference pose of the time course, subtracted after the interpolation to
        the planes (as in ``RandomMotionFromTimeCourse``): None (the pose 0 of the draw), ``"center_zero"``
        (pose of the k-space centre plane), ``"1D_wFT"`` (mean pose weighted by the k-space energy of each
        plane, sqrt(sum |FT|^2) over the two fast axes), ``"1D_wFT2"`` (weights |sum FT^2|).
    coregistration_to_orig : realign the corrupted image on the still one (rigid, Mattes mutual information,
        Elastix algorithm of ``elastixtorch``, cubic resampling, values clamped at 0): removes the global
        displacement that no shift strategy removes exactly.
    coregistration_options : options of :class:`elastixtorch.Registration` (default rigid ``euler``, 4
        resolutions, 250 iterations, seed 0: the Elastix ``rigid`` default map).
    oversampling_pct : zero-padding of every axis by this fraction of its size before the motion (the
        ghosts of the image then fall in the padding), removed afterwards.
    translation_unit : ``"mm"`` (default) or ``"vox"``: unit of the translations (time course, amplitudes,
        ``euler_motion_params``).
    rot_order : Euler convention, ``yxz`` (SimpleITK) or ``xyz``.
    nufft_eps : tolerance of the NUFFT (relaxed automatically if finufft refuses it in single precision).
    seed : optional fixed seed of the draws (same time course at every call).

    No ``device`` argument: one device for the whole run (``torchio_transform.common.set_device``).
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
        displacement_shift_strategy: Optional[str] = None,
        coregistration_to_orig: bool = False,
        coregistration_options: Optional[Dict] = None,
        oversampling_pct: float = 0.0,
        translation_unit: str = "mm",
        rot_order: str = "yxz",
        nufft_eps: float = 1e-6,
        seed: Optional[int] = None,
        **kwargs,
    ):
        if "device" in kwargs:
            raise TypeError("KSpaceMotion: no 'device' argument, the device is one setting for the whole run: "
                            "generate.py --device, else $SYNTHGEN_DEVICE (torchio_transform.common.set_device)")
        for key in ("include", "exclude"):  # "exclude": "label" (JSON) -> ["label"] (not a substring test)
            if isinstance(kwargs.get(key), str):
                kwargs[key] = [kwargs[key]]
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
        self.displacement_shift_strategy = displacement_shift_strategy
        self.coregistration_to_orig = bool(coregistration_to_orig)
        self.coregistration_options = dict(coregistration_options or {})
        self.oversampling_pct = float(oversampling_pct)
        if translation_unit not in ("mm", "vox"):
            raise ValueError(f"KSpaceMotion: translation_unit must be 'mm' or 'vox', got {translation_unit!r}")
        self.translation_unit = translation_unit
        self.rot_order = rot_order
        self.nufft_eps = nufft_eps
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
        if displacement_shift_strategy not in SHIFT_STRATEGIES:
            raise ValueError(f"KSpaceMotion: displacement_shift_strategy must be one of {SHIFT_STRATEGIES}, "
                             f"got {displacement_shift_strategy!r}")
        if not 0 <= self.oversampling_pct < 1:
            raise ValueError(f"KSpaceMotion: oversampling_pct must be in [0, 1), got {oversampling_pct}")
        if euler_motion_params is None and all(self._proba(v) == 0 for v in
                                               (noise_base, swallow_frequency, sudden_frequency)):
            raise ValueError("KSpaceMotion: noise, swallow and sudden movements all have a probability 0")
        if self.coregistration_to_orig:
            self._registration()  # validates the options now rather than at the first subject

        self.args_names = [
            "n_t", "max_disp", "max_rot", "noise_base", "swallow_frequency", "swallow_magnitude",
            "sudden_frequency", "sudden_magnitude", "max_global_disp", "max_global_rot",
            "preserve_center_frequency_pct", "phase_encoding_choice", "kspace_order", "displacement_shift_strategy",
            "coregistration_to_orig", "oversampling_pct", "translation_unit", "rot_order", "seed",
        ]
        self.last_params: Dict = {}
        self.last_euler_motion_params: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        """The run device (:func:`default_device`), read at each application."""
        return default_device()

    # ------------------------------------------------------------------ random draws
    def draw_seed(self) -> int:
        """The seed of one application: ``self.seed`` if set, else drawn from the torch RNG
        (so ``torch.manual_seed`` makes a whole pipeline reproducible)."""
        if self.seed is not None:
            return int(self.seed)
        return int(torch.randint(0, 2 ** 31 - 1, (1,)))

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
        # types of movement included (at least one); NB: in RandomMotionFromTimeCourse these probabilities had
        # no effect (the three movements were always added)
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
        """Random time course (6, n_t): translations (``translation_unit``) then rotations (degrees)."""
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

    @staticmethod
    def centred_fft(values: torch.Tensor) -> torch.Tensor:
        """k-space with the centring of the NUFFT (index n // 2 = frequency 0 on every axis)."""
        return torch.fft.fftshift(torch.fft.fftn(torch.fft.fftshift(values)))

    def shift_reference(self, poses: torch.Tensor, image: torch.Tensor, slow: int) -> Optional[torch.Tensor]:
        """Reference pose (6,) of ``displacement_shift_strategy`` for the poses (6, P) of the planes of ``slow``."""
        strategy = self.displacement_shift_strategy
        if strategy is None:
            return None
        if strategy == "center_zero":
            return poses[:, poses.shape[1] // 2].clone()
        k = self.centred_fft(image.to(torch.complex64))
        fast = tuple(a for a in range(3) if a != slow)
        if strategy == "1D_wFT":
            w = torch.sqrt((k.real ** 2 + k.imag ** 2).sum(fast))
        else:  # 1D_wFT2
            w = (k ** 2).sum(fast).abs()
        w = (w / w.sum()).to(poses.dtype)
        return poses @ w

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
        del grid, g
        moved = moved.movedim(1, slow + 1).reshape(3, -1).contiguous()
        phase = phase.movedim(0, slow).reshape(-1).contiguous()
        return moved, phase

    def corrupt(self, image: torch.Tensor, poses: torch.Tensor, slow: int) -> Tuple[torch.Tensor, Dict]:
        """Magnitude image of the k-space of ``image`` (3D, on the compute device) acquired with the poses
        (6, shape[slow]) of the planes of the axis ``slow``."""
        shape = tuple(image.shape)
        values = image.to(torch.complex64)
        info: Dict = {}
        if bool(torch.any(poses != 0)):
            points, phase = self.kspace_coordinates(poses, shape, slow)
            k, info = _nufft_type2(points, values, self.nufft_eps)
            del points
            k = (k * torch.exp(-1j * phase)).reshape(shape)
            del phase
        else:  # no motion: plain FFT (same centring as the NUFFT)
            k = self.centred_fft(values)
        return torch.abs(torch.fft.ifftshift(torch.fft.ifftn(k))), info

    def _registration(self):
        from ..registration.elastixtorch import Registration
        options = {"transform": "euler", "seed": 0, **self.coregistration_options}
        return Registration(**options)

    def coregister(self, corrupted: torch.Tensor, still: torch.Tensor, spacing: Sequence[float]
                   ) -> Tuple[torch.Tensor, Dict]:
        """``corrupted`` realigned (rigid) on ``still``, both 3D on the compute device."""
        reg = self._registration()
        reg.device = corrupted.device
        sp = tuple(float(s) for s in spacing)
        # deterministic index_add of the joint histogram on CUDA (atomics otherwise): exact replay
        previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            result = reg.register(still.float(), corrupted.float(), fixed_spacing=sp)
        finally:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        out = result.resample(corrupted.float()).clamp_min(0)
        params = result.parameters.detach().cpu()
        info = {"coreg_rotation_deg": [round(math.degrees(float(v)), 3) for v in params[:3]],
                "coreg_translation_mm": [round(float(v), 3) for v in params[3:6]]}
        return out.to(corrupted.dtype), info

    def motion_one_channel(self, data: torch.Tensor, params: torch.Tensor, slow: int, spacing, device
                           ) -> Tuple[torch.Tensor, Dict]:
        """One 3D channel on ``device``: oversampling, time course on the planes, shift, k-space corruption,
        crop, coregistration."""
        still = data.to(device, torch.float32)
        image = still
        pad = [0, 0, 0]
        if self.oversampling_pct > 0:
            pad = [int(math.ceil(s * self.oversampling_pct / 2)) for s in still.shape]
            image = F.pad(still, [p for a in reversed(pad) for p in (a, a)])
        poses = self.interpolate_time_course(params.to(device=device, dtype=torch.float64), image.shape[slow])
        info: Dict = {}
        ref = self.shift_reference(poses, image, slow)
        if ref is not None:
            poses = poses - ref[:, None]
            info["shift_reference"] = [round(float(v), 4) for v in ref]
        if self.translation_unit == "mm":  # mm -> voxels of this image, per axis
            if max(spacing) - min(spacing) > 1e-3 * max(spacing):
                _warn_once("aniso", f"KSpaceMotion: anisotropic spacing {spacing}: the rotations act on the voxel grid")
            poses = poses.clone()
            poses[:3] /= torch.tensor(spacing, device=device, dtype=poses.dtype)[:, None]
        out, nufft_info = self.corrupt(image, poses, slow)
        info.update(nufft_info)
        if any(pad):
            out = out[tuple(slice(a, s - a) for a, s in zip(pad, out.shape))]
        if self.coregistration_to_orig:
            out, reg_info = self.coregister(out, still, spacing)
            info.update(reg_info)
        return out, info

    def _images(self, subject) -> Dict[str, tio.Image]:
        """Scalar images of the subject, filtered by include / exclude."""
        if TIO2:
            images = {k: v for k, v in subject.images.items() if isinstance(v, tio.ScalarImage)}
        else:
            images = dict(subject.get_images_dict(intensity_only=True))
        if self.include is not None:
            images = {k: v for k, v in images.items() if k in self.include}
        if self.exclude is not None:
            images = {k: v for k, v in images.items() if k not in self.exclude}
        return images

    def apply_to_subject(self, subject: tio.Subject, seed: int) -> tio.Subject:
        """The motion on one subject, draws seeded by ``seed``."""
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        order = self.draw_kspace_order(gen)
        if self.euler_motion_params is not None:
            params_np, drawn = self.euler_motion_params.numpy(), {}
        else:
            params_np, drawn = self.simulate_trajectory(gen)
        params = torch.as_tensor(params_np, dtype=torch.float64)
        slow = order[-1]

        per_image = {}
        for name, image in self._images(subject).items():
            data = image.data
            spacing = tuple(float(s) for s in image.spacing)
            out = torch.empty_like(data)
            for c in range(data.shape[0]):
                device = self.device
                try:
                    corrupted, info = self.motion_one_channel(data[c], params, slow, spacing, device)
                except torch.cuda.OutOfMemoryError:
                    _warn_once(f"oom{tuple(data.shape)}", f"KSpaceMotion: out of GPU memory on {tuple(data.shape)}, "
                                                          "redone on CPU")
                    torch.cuda.empty_cache()
                    corrupted, info = self.motion_one_channel(data[c], params, slow, spacing, torch.device("cpu"))
                out[c] = corrupted.to(device=data.device, dtype=data.dtype)
                if c == 0:
                    per_image[name] = info
            image.set_data(out)

        trans, rot = params[:3], params[3:]
        self.last_euler_motion_params = params
        self.last_params = {
            "name": "KSpaceMotion", "seed": int(seed), "kspace_order": order, **drawn,
            f"max_abs_translation_{self.translation_unit}": round(float(trans.abs().max()), 3),
            "max_abs_rotation_deg": round(float(rot.abs().max()), 3),
            f"max_pose_distance_{self.translation_unit}": round(float(torch.cdist(trans.T, trans.T).max()), 3),
            "max_pose_distance_deg": round(float(torch.cdist(rot.T, rot.T).max()), 3),
            "images": per_image,
        }
        subject["applied_params"] = list(subject.get("applied_params", [])) + [self.last_params]
        logger.info("[KSpaceMotion] seed=%d kspace_order=%s, max |t|=%.2f %s, max |r|=%.2f deg", seed, order,
                    self.last_params[f"max_abs_translation_{self.translation_unit}"], self.translation_unit,
                    self.last_params["max_abs_rotation_deg"])
        return subject

    # ------------------------------------------------------------------ torchio
    if TIO2:
        @property
        def supports_per_instance_params(self) -> bool:
            return True

        def make_params(self, batch) -> Dict:
            n = self._resolve_n(batch)
            if n is None:
                return {"seed": self.draw_seed()}
            params = {"seed": [self.draw_seed() for _ in range(n)]}
            self._tag_batched(params, batch, n, None, ["seed"])
            return params

        def apply_transform(self, batch, params: Dict):
            seeds = params["seed"]
            seeds = list(seeds) if isinstance(seeds, (list, tuple)) else [seeds] * batch.batch_size
            it = iter(seeds)
            return batch.map_subjects(lambda subject: self.apply_to_subject(subject, next(it)), copy=False)
    else:  # TorchIO 1 (reference runs): same draws, the seed is only in applied_params
        def apply_transform(self, subject: tio.Subject) -> tio.Subject:
            return self.apply_to_subject(subject, self.draw_seed())
