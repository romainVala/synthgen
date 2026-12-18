"""TorchIO 1 transform names / arguments of the JSON configs -> TorchIO 2.

TorchIO 2 dropped the ``Random`` prefix and changed the meaning of a single number: in 1.x
``RandomAffine(degrees=20)`` draws an angle in [-20, 20], in 2.x ``Affine(degrees=20)`` is a fixed
20 degrees rotation. :func:`translate` rewrites a 1.x definition into the 2.x transform with the
same distribution, so the existing JSON files keep their meaning.

Exact translations (same distributions; checked for Affine and Noise by prototypes/affine_noise_metrics.py, KS p >= 0.4,
experiences/2026-12-14_affine_noise_v1_v2; the rotation is composed as inv(R_xyz S) in 2.x, slightly differently
in 1.x, so fixed angles do not give the same image): RandomAffine, RandomElasticDeformation, RandomNoise, RandomAnisotropy,
RescaleIntensity. RandomBiasField -> BiasField is matched on global metrics of the field (see ``_bias``).
"""
import logging
from numbers import Number
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def _sym(value, name: str):
    """1.x scalar d -> (-d, d); ranges / per-axis ranges kept."""
    if isinstance(value, Number):
        return (-float(value), float(value))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        # 1.x: (d1, d2, d3) -> U(-di, di) per axis
        return tuple(x for d in value for x in (-float(d), float(d)))
    return tuple(value)


def _scales(value):
    """1.x scales s -> (1 - s, 1 + s); (a, b) / 6 values kept; 3 values (s1, s2, s3) per axis."""
    if isinstance(value, Number):
        return (1 - float(value), 1 + float(value))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(x for s in value for x in (1 - float(s), 1 + float(s)))
    return tuple(value)


def _positive(value):
    """1.x scalar s -> U(0, s) (noise std)."""
    if isinstance(value, Number):
        return (0.0, float(value))
    return tuple(value)


def _affine(a: Dict) -> Dict:
    a = dict(a)
    for k in ("degrees", "translation"):
        if k in a:
            a[k] = _sym(a[k], k)
    if "scales" in a:
        a["scales"] = _scales(a["scales"])
    a.setdefault("degrees", (-10.0, 10.0))  # 1.x defaults
    a.setdefault("scales", (0.9, 1.1))
    return a


def _elastic(a: Dict) -> Dict:
    a = dict(a)
    a.setdefault("num_control_points", 7)  # 1.x defaults
    a.setdefault("max_displacement", 7.5)
    return a


def _noise(a: Dict) -> Dict:
    a = dict(a)
    if "mean" in a:
        a["mean"] = _sym(a["mean"], "mean") if a["mean"] else 0.0
    a["std"] = _positive(a.get("std", (0, 0.25)))
    return a


# 1.x polynomial field (order 3, coefficients c) vs 2.x upsampled log-normal grid: matched on the log-field std,
# the p99/p1 intensity ratio and the autocorrelation length in a brain mask (prototypes/bias_field_metrics.py,
# experiences/2026-12-13_biasfield_v1_v2): c=0.5 -> std 0.4 gives the same strength (log std 0.20, ratio 2.4,
# ~29 mm). 2.x ``scale`` is relative to the matrix: the coarse grid has max(round(n*scale), 4) nodes, so a
# small scale keeps 4 nodes (same smoothness in mm) at 1 mm and at 0.5 mm; 0.025 gives a twice rougher field
# at 0.5 mm.
BIAS_COEF_TO_STD = 0.8
BIAS_SCALE = 0.01


def _bias(a: Dict) -> Dict:
    a = dict(a)
    c = a.pop("coefficients", 0.5)
    order = a.pop("order", 3)
    if isinstance(c, Number):
        a["std"] = BIAS_COEF_TO_STD * abs(float(c))
    else:
        a["std"] = tuple(BIAS_COEF_TO_STD * abs(float(x)) for x in c)
    a.setdefault("scale", BIAS_SCALE)
    if order != 3:
        logger.warning("RandomBiasField(order=%s): matched for order 3 only", order)
    return a


def _anisotropy(a: Dict) -> Dict:
    a = dict(a)
    if "axes" in a:
        a["axes"] = tuple(a["axes"])
    if "downsampling" in a and isinstance(a["downsampling"], (list, tuple)):
        a["downsampling"] = tuple(a["downsampling"])
    a.setdefault("downsampling", (1.5, 5.0))  # 1.x default
    return a


def _rescale(a: Dict) -> Dict:
    a = dict(a)
    out = a.pop("out_min_max", (0, 1))
    if isinstance(out, Number):
        out = (-float(out), float(out))
    a["out_min"], a["out_max"] = float(out[0]), float(out[1])
    if "in_min_max" in a:
        a["in_min"], a["in_max"] = (float(x) for x in a.pop("in_min_max"))
    pct = a.pop("percentiles", (0, 100))
    if isinstance(pct, Number):
        pct = (float(pct), 100.0 - float(pct))
    a["percentile_low"], a["percentile_high"] = float(pct[0]), float(pct[1])
    return a


# RandomMotionFromTimeCourse (romainVala/torchio, finufft + SimpleITK) -> KSpaceMotion (torchio_transform.artifacts)
MOTION_V1_NAMES = {
    "nT": "n_t", "maxDisp": "max_disp", "maxRot": "max_rot", "noiseBasePars": "noise_base",
    "swallowFrequency": "swallow_frequency", "swallowMagnitude": "swallow_magnitude",
    "suddenFrequency": "sudden_frequency", "suddenMagnitude": "sudden_magnitude",
    "maxGlobalDisp": "max_global_disp", "maxGlobalRot": "max_global_rot",
}
MOTION_V1_DROPPED = ("metrics", "nufft_type")


def _motion(a: Dict) -> Dict:
    """Arguments of RandomMotionFromTimeCourse -> KSpaceMotion: camelCase names -> snake_case, the defaults
    of RandomMotionFromTimeCourse kept (they differ from those of KSpaceMotion), ``metrics`` / ``nufft_type``
    dropped. NB: the third value (probability) of noiseBasePars / swallowFrequency / suddenFrequency had no
    effect in RandomMotionFromTimeCourse (bug: the three movements were always added); KSpaceMotion applies it.
    The translations were in voxels in RandomMotionFromTimeCourse, they are in mm in KSpaceMotion (same at 1 mm;
    ``"translation_unit": "vox"`` for the 1.x meaning)."""
    a = dict(a)
    dropped = [k for k in MOTION_V1_DROPPED if a.pop(k, None) is not None]
    if dropped:
        logger.info("RandomMotionFromTimeCourse -> KSpaceMotion: %s ignored", dropped)
    out = {"n_t": 200, "max_disp": (2, 5), "max_rot": (2, 5), "noise_base": (5, 15), "swallow_frequency": (0, 5),
           "swallow_magnitude": (2, 6), "sudden_frequency": (0, 5), "sudden_magnitude": (2, 6),
           "max_global_disp": (1, 2), "max_global_rot": (1, 2), "oversampling_pct": 0.3}  # 1.x defaults
    out.update({MOTION_V1_NAMES.get(k, k): v for k, v in a.items()})
    return out


V1_TO_V2 = {
    "RandomMotionFromTimeCourse": ("KSpaceMotion", _motion),
    "RandomAffine": ("Affine", _affine),
    "RandomElasticDeformation": ("ElasticDeformation", _elastic),
    "RandomNoise": ("Noise", _noise),
    "RandomBiasField": ("BiasField", _bias),
    "RandomAnisotropy": ("Anisotropy", _anisotropy),
    "RescaleIntensity": ("Normalize", _rescale),
}


def translate(name: str, attrs: Dict) -> Tuple[str, Dict]:
    """(TorchIO 2 name, arguments) of a TorchIO 1 definition; other names returned unchanged."""
    if name not in V1_TO_V2:
        return name, attrs
    new_name, fn = V1_TO_V2[name]
    return new_name, fn(attrs)
