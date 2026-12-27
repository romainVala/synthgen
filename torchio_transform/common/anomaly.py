"""Base class of the anomaly transforms.

Handles what is common to every anomaly transform (contract with the
contrast part, see the plans):

* label groups resolved by name through a :class:`LabelTable`;
* the deferred spatial state (healthy base + composed deformation + lesion
  layers), flushed once at the end of the transform;
* the healthy volume ``__label_without_lesion`` in the deformed geometry;
* ``anomaly_groups``: one entry per inserted lesion, with the declared host
  tissue of each of its labels;
* every random draw recorded in ``anomaly_params`` (for the history / CSV).

TorchIO v2: the transform is a ``tio.Transform`` (``nn.Module``) with the hooks
``make_params(batch)`` / ``apply_transform(batch, params)``. The only parameter drawn
before the data is seen is a **seed**: every anomaly draw depends on the labels
(points picked in masks...), so it is done inside :meth:`generate` with a generator
seeded by it. The history then holds ``{"seed": s}`` and
``transform.apply_with_params(subject, {"seed": s})`` replays the exact anomaly; the
detailed draws stay in the subject metadata ``anomaly_params``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchio as tio

from utils.tio_compat import TIO2, image_like

from .deferred import DeferredState, Layer
from .fields import default_device
from .labels import LabelTable, near_contact
from .warp import WarpGrid, field_stats, finalize, fixed_region_weight


def draw_range(value, gen: torch.Generator, log: bool = False) -> float:
    """A number, or a uniform (log-uniform if ``log``) draw in a [min, max] range."""
    if isinstance(value, (int, float)):
        return float(value)
    lo, hi = float(value[0]), float(value[1])
    u = float(torch.rand(1, generator=gen))
    if log and lo > 0:
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    return lo + u * (hi - lo)


def draw_int(value, gen: torch.Generator) -> int:
    if isinstance(value, int):
        return value
    return int(torch.randint(int(value[0]), int(value[1]) + 1, (1,), generator=gen))


def bernoulli(p: float, gen: torch.Generator) -> bool:
    return float(torch.rand(1, generator=gen)) < p


BASE_KWARGS = ("labels_csv", "groups", "groups_file", "label_key", "field_spacing_mm", "flush_interpolation",
               "seed", "fixed", "dura_contact_mm", "p", "copy", "include", "exclude", "work_spacing_mm",
               "paint_level")


def preset_init(obj, cls, type, kwargs) -> bool:
    """Sub-type presets: ``type`` = a key of ``cls.TYPE_PRESETS`` (explicit kwargs win), or
    a list / ``"all"`` (= ``cls.ALL_TYPES``): one sub-type drawn uniformly at each call.
    Returns True when ``obj`` is a dispatcher (its ``sub`` holds one instance per type)."""
    if type == "all":
        type = list(cls.ALL_TYPES)
    if isinstance(type, (list, tuple)):
        obj.sub = [cls(type=t, **kwargs) for t in type]
        obj.type = list(type)
        AnomalyTransform.__init__(obj, **{k: v for k, v in kwargs.items() if k in BASE_KWARGS})
        return True
    if type not in cls.TYPE_PRESETS:
        raise ValueError(f"{cls.__name__}: unknown type {type!r}, expected one of {list(cls.TYPE_PRESETS)} or 'all'")
    obj.sub = None
    obj.type = type
    obj._init(**{**cls.TYPE_PRESETS[type], **kwargs})
    return False


def dispatch_generate(obj, state, lab, spacing, gen, params, groups) -> bool:
    """For a dispatcher, draw a sub-type and delegate; returns True when it did."""
    if getattr(obj, "sub", None) is None:
        return False
    k = int(torch.randint(len(obj.sub), (1,), generator=gen))
    obj.sub[k].generate(state, lab, spacing, gen, params, groups)
    params.setdefault("type", obj.sub[k].type)
    return True


class WorkState:
    """The deferred state seen on a coarser work grid (every ``f``-th voxel, f = work /
    label spacing): shapes, distances and fields of the anomalies are computed at the work
    resolution (patches stay small at 0.25 mm); the layers are painted smoothly at full
    resolution and the healthy labels are interpolated once at full resolution.

    Work voxel i <-> full voxel i * f + f // 2.
    """

    def __init__(self, state: DeferredState, f: int):
        self.s, self.f, self.c = state, int(f), int(f) // 2

    @property
    def grid(self):
        return self.s.grid

    @property
    def displacement(self):
        return self.s.displacement

    def to_full(self, p):
        return [int(v) * self.f + self.c for v in p]

    def view(self, box):
        region = tuple(slice(b.start * self.f + self.c, (b.stop - 1) * self.f + self.c + 1, self.f) for b in box)
        return self.s.view(region)

    def add_deformation(self, d, info=None):
        self.s.add_deformation(d, info)

    def add_layer(self, layer: Layer, info=None):
        layer.offset = tuple(self.to_full(layer.offset))
        layer.scale = self.f
        self.s.add_layer(layer, info)


class AnomalyTransform(tio.Transform):
    """Common machinery; subclasses implement :meth:`generate`.

    Parameters
    ----------
    labels_csv : label table (columns ``label``, ``Name``, ``tissueRegion_Name``).
    groups / groups_file : extra label groups (see :class:`LabelTable`).
    label_key : name of the label map in the subject.
    field_spacing_mm : node spacing of the deformation grid.
    flush_interpolation : ``nearest`` or ``onehot_linear``.
    seed : optional seed (reproducible draws).
    fixed : label groups that never move under the deformations of the transform.
    dura_contact_mm : the dura within this distance of the skull is fixed too (0: off).
    work_spacing_mm : resolution at which the anomalies are computed (shapes, distances,
        edema growth) when the labels are finer (0.25 mm); the result is painted smoothly at
        full resolution, the healthy tissue is interpolated once at full resolution.
    paint_level : the transforms that support it give each layer its continuous level (shape
        level, edema distance...): the extent painted at full resolution is the zero level of the
        up-sampled level, and the tissue restriction is applied on the full-resolution healthy
        labels (instead of up-sampling the binary mask of the work grid). Supported by
        PushingAnomaly, MSLesions, StrokeLesion, PeriventricularLesions and WMHyperintensities.
        Default True; False gives the former painting (up-sampled binary mask).
    """

    def __init__(
        self,
        labels_csv: str,
        groups: Optional[Dict] = None,
        groups_file: Optional[str] = None,
        label_key: str = "label",
        field_spacing_mm: float = 2.0,
        flush_interpolation: str = "nearest",
        seed: Optional[int] = None,
        fixed: Sequence = ("background", "Head", "Skull"),
        dura_contact_mm: float = 5.0,
        work_spacing_mm: float = 1.0,
        paint_level: bool = True,
        **kwargs,
    ):
        if "device" in kwargs:
            raise TypeError(f"{type(self).__name__}: no 'device' argument, the device is one setting for the whole "
                            "run: generate.py --device, else $SYNTHGEN_DEVICE (torchio_transform.common.set_device)")
        super().__init__(**kwargs)
        self.table = LabelTable(labels_csv, groups=groups, groups_file=groups_file)
        self.labels_csv = labels_csv
        self.label_key = label_key
        self.field_spacing_mm = field_spacing_mm
        self.flush_interpolation = flush_interpolation
        self.seed = seed
        self.fixed = list(fixed)
        self.dura_contact_mm = dura_contact_mm
        self.work_spacing_mm = work_spacing_mm
        self.paint_level = paint_level

    @property
    def device(self) -> torch.device:
        """The run device (:func:`default_device`), read at each application."""
        return default_device()

    # ------------------------------------------------------------------ helpers
    def draw_seed(self) -> int:
        """The seed of one application: ``self.seed`` if set, else drawn from the torch RNG
        (so ``torch.manual_seed`` makes a whole pipeline reproducible)."""
        if self.seed is not None:
            return int(self.seed)
        return int(torch.randint(0, 2 ** 31 - 1, (1,)))

    def generator(self, seed: Optional[int] = None) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.draw_seed() if seed is None else int(seed))
        return g

    def fixed_mask(self, lab: torch.Tensor, spacing) -> torch.Tensor:
        m = self.table.mask(lab, self.fixed)
        if self.dura_contact_mm > 0:
            m = m | near_contact(lab, self.table.ids("Dura"), self.table.ids("Skull"), self.dura_contact_mm,
                                 spacing).to(m.device)
        return m

    def pick_point(self, mask: torch.Tensor, gen: torch.Generator) -> Tuple[int, int, int]:
        idx = torch.nonzero(mask)
        if len(idx) == 0:
            raise ValueError(f"{type(self).__name__}: empty target mask")
        return tuple(int(v) for v in idx[int(torch.randint(len(idx), (1,), generator=gen))])

    @staticmethod
    def crop_box(center, half_vox, shape):
        lo = [max(0, int(c) - h) for c, h in zip(center, half_vox)]
        hi = [min(s, int(c) + h + 1) for c, h, s in zip(center, half_vox, shape)]
        return tuple(slice(l, h) for l, h in zip(lo, hi)), lo

    # ---------------------------------------------------------------- torchio
    if TIO2:
        @property
        def supports_per_instance_params(self) -> bool:
            return True

        def make_params(self, batch: tio.SubjectsBatch) -> Dict:
            n = self._resolve_n(batch)
            if n is None:
                return {"seed": self.draw_seed()}
            params = {"seed": [self.draw_seed() for _ in range(n)]}
            self._tag_batched(params, batch, n, None, ["seed"])
            return params

        def apply_transform(self, batch: tio.SubjectsBatch, params: Dict) -> tio.SubjectsBatch:
            seeds = params["seed"]
            seeds = list(seeds) if isinstance(seeds, (list, tuple)) else [seeds] * batch.batch_size
            it = iter(seeds)
            return batch.map_subjects(lambda subject: self.apply_to_subject(subject, next(it)), copy=False)
    else:  # TorchIO 1 (reference runs): same draws, the seed is only in anomaly_params
        def apply_transform(self, subject: tio.Subject) -> tio.Subject:
            return self.apply_to_subject(subject, self.draw_seed())

    def apply_to_subject(self, subject: tio.Subject, seed: int) -> tio.Subject:
        """The anomaly on one subject (3D label map), draws seeded by ``seed``."""
        img = subject[self.label_key]
        lab = img.data[0].to(torch.int16)
        spacing = tuple(float(s) for s in img.spacing)
        grid = WarpGrid(lab.shape, spacing, field_spacing_mm=self.field_spacing_mm, device=self.device)
        if "__label_without_lesion" in subject:
            # chained anomaly transforms: restart from the healthy tissue of the previous one;
            # its anomalies become a layer, moved by our deformations, painted under ours
            healthy0 = subject["__label_without_lesion"].data[0].to(torch.int16)
            state = DeferredState(base=healthy0, grid=grid)
            diff = lab != healthy0
            if diff.any():
                idx = torch.nonzero(diff.any(2).any(1)).flatten(), torch.nonzero(diff.any(2).any(0)).flatten(), \
                    torch.nonzero(diff.any(1).any(0)).flatten()
                lo = [int(i.min()) for i in idx]
                hi = [int(i.max()) + 1 for i in idx]
                box = tuple(slice(l, h) for l, h in zip(lo, hi))
                prev = torch.where(diff[box], lab[box], torch.zeros_like(lab[box]))
                state.add_layer(Layer(values=prev, offset=tuple(lo), name="previous_anomalies"))
        else:
            state = DeferredState(base=lab, grid=grid)
        f = max(1, int(round(self.work_spacing_mm / min(spacing)))) if self.work_spacing_mm else 1
        ws = WorkState(state, f)
        lab_w = lab[ws.c::f, ws.c::f, ws.c::f].contiguous().to(self.device) if f > 1 else lab
        spacing_w = tuple(sp * f for sp in spacing)
        gen = self.generator(seed)
        params: Dict = {"seed": int(seed)}
        groups: List[Dict] = []
        self.generate(ws, lab_w, spacing_w, gen, params, groups)
        if f > 1:  # centres reported in full-resolution voxels
            for p in [params] + list(params.get("instances", [])):
                if "center_vox" in p:
                    p["center_vox"] = ws.to_full(p["center_vox"])
            params["work_factor"] = f
        labels, healthy = state.flush(mode=self.flush_interpolation)
        if state.displacement is not None:  # local deformation: jacobian / displacement statistics
            params.update({k: round(v, 4) for k, v in field_stats(state.displacement, grid).items()})
        img.set_data(labels[None].to(img.data.dtype))
        subject["__label_without_lesion"] = image_like(img, healthy[None].to(img.data.dtype))
        subject["anomaly_groups"] = list(subject.get("anomaly_groups", [])) + groups
        # compatibility with the generate.py pipeline (anomaly maps, contrast)
        subject["lesion_label_values"] = sorted(
            {int(v) for g in subject["anomaly_groups"] for v in g.get("labels", {})})
        subject["anomaly_params"] = list(subject.get("anomaly_params", [])) + [
            {"transform": type(self).__name__, **params}]
        self.last_params = params
        return subject

    def generate(self, state: DeferredState, lab: torch.Tensor, spacing, gen, params: Dict, groups: List[Dict]):
        raise NotImplementedError
