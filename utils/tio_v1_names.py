"""TorchIO 1 transform names / arguments of the JSON configs -> TorchIO 2.

TorchIO 2 dropped the ``Random`` prefix and changed the meaning of a single number: in 1.x
``RandomAffine(degrees=20)`` draws an angle in [-20, 20], in 2.x ``Affine(degrees=20)`` is a fixed
20 degrees rotation. :func:`translate` rewrites a 1.x definition into the 2.x transform with the
same distribution, so the existing JSON files keep their meaning.

Exact translations: RandomAffine, RandomElasticDeformation, RandomNoise, RandomAnisotropy,
RescaleIntensity. Approximate: RandomBiasField (2.x uses another field model; ``coefficients``
becomes the ``std`` of the 2.x field, a warning is logged: retune it).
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


def _bias(a: Dict) -> Dict:
    a = dict(a)
    c = a.pop("coefficients", 0.5)
    order = a.pop("order", 3)
    a["std"] = float(c) if isinstance(c, Number) else tuple(abs(float(x)) for x in c)
    logger.warning("RandomBiasField(coefficients=%s, order=%s) -> BiasField(std=%s): TorchIO 2 bias field "
                   "model differs (approximate translation, retune)", c, order, a["std"])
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


V1_TO_V2 = {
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
