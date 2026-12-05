"""DeformTissue: spatial deformations of the label map (no lesion), built on the
torch primitives, ready for the generate.py JSON configs.

One transform, a list of elementary deformations composed into a single field
(the labels are interpolated once):

* ``surface``: push (dilation) / pull (erosion) along the normal of a label group
  surface, amplitude A at the surface, gaussian band, optional spatial modulation;
* ``anchored``: radial push / pull around a point drawn in a label group (R, A);
* ``control_points``: random elastic deformation (B-spline control points).

Regions declared fixed never move (zero velocity, smooth ramp around), so there
is no copy-paste of labels. ``fixed_contact`` adds the voxels of a group lying
within some mm of another group (e.g. the dura touching the skull, the 1 mm GM
layer touching the CSF). Sub-types (``type``) give the presets validated on the
planches; ``type="all"`` (or a list) draws one preset at each call.

Chained after anomaly transforms, the previous anomalies are moved with the
tissue (base class), and ``__label_without_lesion`` is deformed the same way.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from ..common.anomaly import AnomalyTransform, bernoulli, dispatch_generate, draw_range, preset_init
from ..common.fields import closing
from ..common.labels import near_contact
from ..common.warp import (anchored_velocity, control_point_velocity, finalize, fixed_region_weight,
                           surface_velocity)

FIX_OUTSIDE = ["background", "Head", "Skull"]


class DeformTissue(AnomalyTransform):
    """
    Parameters
    ----------
    deformations : list of dicts, applied in order and composed. Common keys:
        ``mode`` (``surface`` / ``anchored`` / ``control_points``), ``p`` (probability,
        default 1), ``fixed`` (label groups, default the transform ``fixed``),
        ``fixed_contact`` (list of ``[group, contact_groups, distance_mm]``),
        ``ramp_mm`` (width of the transition around the fixed region, default 3).
        Ranges ``[min, max]`` are drawn at each call.

        surface : ``target`` (label group), ``invert`` (use the complement, e.g. the
            head outline = not background), ``closing_mm`` (smooth envelope, e.g. the brain
            without its sulci), ``push`` (bool, or ``p_push``), ``amplitude_mm``,
            ``band_mm``, ``side`` (both / inside / outside), ``modulation``,
            ``modulation_size_mm``, ``regularize_mm``.
        anchored : ``target`` (group where the centre is drawn), ``radius_mm``,
            ``amplitude_mm``, ``push`` (or ``p_push``).
        control_points : ``spacing_mm``, ``amplitude_mm`` (std of each control point).
    """

    TYPE_PRESETS = {
        "custom": {},
        "ventricles_push": {
            "dura_contact_mm": 0.0,
            "deformations": [{"mode": "surface", "target": "Vent12", "push": True, "amplitude_mm": (2.0, 8.0),
                              "band_mm": 10.0, "modulation": 0.5, "fixed": FIX_OUTSIDE}]},
        "ventricles_pull": {
            "deformations": [{"mode": "surface", "target": "Ventricles", "push": False, "amplitude_mm": (1.0, 4.0),
                              "band_mm": 4.0, "modulation": 0.5}]},
        "head_thinning": {
            "dura_contact_mm": 0.0,
            "deformations": [{"mode": "surface", "target": "background", "invert": True, "push": False,
                              "amplitude_mm": (2.0, 8.0), "band_mm": (6.0, 12.0), "side": "inside",
                              "modulation": 0.5, "modulation_size_mm": 15.0, "fixed": ["Intracranial"]}]},
        "expand_csf": {
            "deformations": [
                {"mode": "surface", "target": ["Brain", "Ventricles"], "closing_mm": 6.0, "push": False,
                 "amplitude_mm": (1.0, 4.0), "band_mm": 5.0, "modulation": 0.5},
                {"mode": "anchored", "target": "CSF", "radius_mm": (10.0, 20.0), "amplitude_mm": (2.0, 8.0),
                 "push": True}]},
        "wm_push": {
            "field_spacing_mm": 0.5,
            "deformations": [{"mode": "surface", "target": "WM", "push": True, "amplitude_mm": (0.25, 0.75),
                              "band_mm": 2.0, "fixed": [{"minus": ["Intracranial", "Brain"]}, "background", "Head",
                                                        "Skull"],
                              "fixed_contact": [["GM", ["CSF", "Ventricles", "Dura"], 1.0]], "ramp_mm": 0.5}]},
        "wm_pull": {
            "field_spacing_mm": 0.5,
            "deformations": [{"mode": "surface", "target": "WM", "push": False, "amplitude_mm": (0.25, 0.75),
                              "band_mm": 2.0, "fixed": [{"minus": ["Intracranial", "Brain"]}, "background", "Head",
                                                        "Skull"],
                              "fixed_contact": [["GM", ["CSF", "Ventricles", "Dura"], 1.0]], "ramp_mm": 0.5}]},
        "elastic": {
            "dura_contact_mm": 0.0,
            "deformations": [{"mode": "control_points", "spacing_mm": 20.0, "amplitude_mm": (1.0, 4.0),
                              "fixed": ["background"]}]},
    }
    ALL_TYPES = ["ventricles_push", "ventricles_pull", "head_thinning", "expand_csf", "wm_push", "wm_pull", "elastic"]

    def __init__(self, type="custom", **kwargs):
        preset_init(self, DeformTissue, type, kwargs)
        if self.type == "custom":  # torchio rebuilds the transform from its history with these arguments
            self.args_names = ["labels_csv", "type", "deformations"]

    def _init(self, deformations: Optional[Sequence[Dict]] = None, **kwargs):
        super().__init__(**kwargs)
        self.deformations = [dict(d) for d in (deformations or [])]
        if not self.deformations and self.type == "custom":
            raise ValueError("DeformTissue: give a list of deformations or a preset type")

    # ------------------------------------------------------------------ helpers
    def _weight(self, spec: Dict, base: torch.Tensor, grid, cache: Dict):
        fixed = spec.get("fixed", self.fixed)
        contact = spec.get("fixed_contact", [])
        ramp = float(spec.get("ramp_mm", 3.0))
        key = repr((fixed, contact, ramp, self.dura_contact_mm))
        if key not in cache:
            sp = grid.full_spacing
            m = self.table.mask(base, list(fixed)) if fixed else torch.zeros_like(base, dtype=torch.bool)
            if self.dura_contact_mm > 0:
                m |= near_contact(base, self.table.ids("Dura"), self.table.ids("Skull"), self.dura_contact_mm, sp)
            for grp, cont, dist in contact:
                m |= near_contact(base, self.table.ids(grp), self.table.ids(cont), float(dist), sp)
            cache[key] = fixed_region_weight(grid, grid.to_coarse(m), ramp_mm=ramp) if m.any() else None
        return cache[key]

    def _push(self, spec, gen) -> bool:
        if "p_push" in spec:
            return bernoulli(float(spec["p_push"]), gen)
        return bool(spec.get("push", True))

    # ---------------------------------------------------------------- generate
    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        if dispatch_generate(self, state, lab, spacing, gen, params, groups):
            return
        params.setdefault("type", self.type)
        st = state.s if hasattr(state, "s") else state  # full-resolution deferred state
        grid, base = st.grid, st.base
        cache: Dict = {}
        applied = []
        for spec in self.deformations:
            if not bernoulli(float(spec.get("p", 1.0)), gen):
                continue
            mode = spec["mode"]
            info: Dict = {"mode": mode}
            if mode == "surface":
                m = self.table.mask(base, spec["target"])
                if spec.get("invert"):
                    m = ~m
                mc = grid.to_coarse(m)
                if spec.get("closing_mm"):
                    mc = closing(mc >= 0.5, float(spec["closing_mm"]), grid.spacing).float()
                push = self._push(spec, gen)
                a = draw_range(spec["amplitude_mm"], gen)
                band = draw_range(spec.get("band_mm", 4.0), gen)
                mod = draw_range(spec.get("modulation", 0.0), gen)
                v = surface_velocity(grid, mc, a, band_mm=band, push=push, modulation=mod,
                                     modulation_size_mm=float(spec.get("modulation_size_mm", 10.0)),
                                     side=spec.get("side", "both"), regularize_mm=spec.get("regularize_mm"),
                                     generator=gen)
                info.update({"target": spec["target"], "push": push, "amplitude_mm": round(a, 2),
                             "band_mm": round(band, 2), "modulation": round(mod, 2)})
            elif mode == "anchored":
                c = self.pick_point(self.table.mask(base, spec["target"]), gen)
                push = self._push(spec, gen)
                R = draw_range(spec["radius_mm"], gen)
                a = draw_range(spec["amplitude_mm"], gen)
                v = anchored_velocity(grid, c, R, a, push=push)
                info.update({"target": spec["target"], "center_vox": list(c), "push": push, "radius_mm": round(R, 1),
                             "amplitude_mm": round(a, 2)})
            elif mode == "control_points":
                cs = float(spec.get("spacing_mm", 20.0))
                a = draw_range(spec["amplitude_mm"], gen)
                v = control_point_velocity(grid, cs, a, generator=gen)
                info.update({"spacing_mm": cs, "amplitude_mm": round(a, 2)})
            else:
                raise ValueError(f"DeformTissue: unknown mode {mode}")
            d = finalize(v, grid, self._weight(spec, base, grid, cache))
            st.add_deformation(d, info)
            applied.append(info)
        params["deformations"] = applied
