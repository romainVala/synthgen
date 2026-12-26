"""StrokeLesion: ischemic stroke (vascular mode of Pathology-Randomizer).

Geometries (``modes``):

* ``lacune``  : small irregular blob (3-15 mm) in the perforator territory
                (thalamus, basal ganglia, internal capsule = WM next to them, pons);
* ``wedge``   : territorial infarct, cone from a deep apex (periventricular WM)
                towards a cortical point, widening to a broad cortical base (GM + WM);
* ``column``  : cylinder going inward from a cortical point along the inward
                normal (aspect length / diameter 1.5-6), e.g. watershed infarct.

Each shape is made irregular (GRF added to the level, GRF gating of the support).

Stage (``chronic_proba``): acute = one label ``core_label``. Chronic =
encephalomalacia: the inside becomes a fluid cavity (``cavity_label``, by default
the anomaly label ``Stroke_cavity``, CSF-like intensity), a rim of gliosis of 1-3 mm keeps
``gliosis_label``, and an *ex vacuo* effect pulls the surrounding tissue
(ventricles, sulci widen towards the lesion) with an anchored pull.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from ..common.anomaly import AnomalyTransform, dispatch_generate, preset_init, bernoulli, draw_range
from ..common.deferred import Layer
from ..common.fields import distance_to_capped, gaussian_blur, gaussian_random_field, mm_to_vox
from ..common.shapes import draw_shape, inner_distance, grid_points, level_support, offsets_mm, points_mm, sample_at
from ..common.warp import anchored_velocity, finalize, fixed_region_weight
from .ms import HOST_GROUPS, MS_GROUPS

_ACA = ["*medial_frontal_cortex", "*sup_frontal_gyrus_medial_segment", "*precentral_gyrus_medial_segment",
        "*postcentral_gyrus_medial_segment", "*supplementary_motor_cortex", "*anterior_cingulate_gyrus",
        "*middle_cingulate_gyrus", "*gyrus_rectus", "*subcallosal_area", "*precuneus", "*medial_orbital_gyrus"]
_PCA = ["*calcarine_cortex", "*cuneus", "*lingual_gyrus", "*occipital_gyrus", "*occipital_pole",
        "*occipital_fusiform_gyrus", "*_fusiform_gyrus", "*inf_temporal_gyrus", "*parahippocampal_gyrus",
        "*posterior_cingulate_gyrus", "*entorhinal_area"]
STROKE_GROUPS = {
    "ACA": {"union": [{"region": ["GM"], "names": _ACA}]},
    "PCA": {"union": [{"region": ["GM"], "names": _PCA}]},
    "MCA": {"minus": ["GM", "ACA", "PCA"]},
    "Perforator": {"union": ["Thal", "deep_nuclei", {"names": ["*pons*", "*pontine*"]}]},
    "Cerebrum": {"union": ["WM_cerebral", "GM", "Thal", "deep_nuclei", "MTL"]},
}
DEFAULT_MODES = {"lacune": 0.4, "wedge": 0.35, "column": 0.25}


class StrokeLesion(AnomalyTransform):
    """
    Parameters (ranges drawn at each call)
    ----------
    modes : geometry -> weight.
    lacune_radius_mm : lacune radius.
    wedge_half_angle_deg / wedge_reach_mm : cone half angle, apex-cortex distance.
    territories : vascular territory of the wedge target (ACA / MCA / PCA, by GM label names), weights.
    column_length_mm / column_aspect : cylinder length, length / diameter.
    keep_frac : fraction of the shape support kept by the GRF gate (GRF size = length / 4).
    chronic_proba : probability of the chronic stage (cavity + gliosis + ex vacuo).
    gliosis_mm : gliosis rim thickness (chronic).
    ex_vacuo_frac : pull amplitude = frac x equivalent radius (chronic).
    core_label / gliosis_label / cavity_label : label names. ``cavity_label`` is by
        default its own anomaly label (intensity to draw close to the CSF); ``"CSF_side"``
        codes the cavity as CSF (R_CSF / L_CSF according to the side of the lesion).
    """

    TYPE_PRESETS = {
        "mixed": {},
        "lacunar": {"modes": {"lacune": 1.0}},
        "territorial": {"modes": {"wedge": 1.0}},
        "watershed": {"modes": {"column": 1.0}},
    }
    ALL_TYPES = ["lacunar", "territorial", "watershed"]

    def __init__(self, type="mixed", **kwargs):
        preset_init(self, StrokeLesion, type, kwargs)

    def _init(
        self,
        modes: Optional[Dict[str, float]] = None,
        lacune_radius_mm=(2.0, 7.5),
        wedge_half_angle_deg=(15.0, 40.0),
        wedge_reach_mm=(30.0, 65.0),
        column_length_mm=(15.0, 45.0),
        column_aspect=(1.5, 6.0),
        keep_frac=(0.75, 1.0),
        territories: Optional[Dict[str, float]] = None,
        chronic_proba: float = 0.5,
        gliosis_mm=(1.0, 3.0),
        ex_vacuo_frac=(0.1, 0.35),
        core_label: str = "Stroke_core",
        gliosis_label: str = "Stroke_gliosis",
        cavity_label: str = "Stroke_cavity",
        groups: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(groups={**MS_GROUPS, **STROKE_GROUPS, **(groups or {})}, **kwargs)
        self.modes = modes or DEFAULT_MODES
        self.lacune_radius_mm = lacune_radius_mm
        self.wedge_half_angle_deg, self.wedge_reach_mm = wedge_half_angle_deg, wedge_reach_mm
        self.column_length_mm, self.column_aspect = column_length_mm, column_aspect
        self.keep_frac = keep_frac
        self.territories = territories or {"ACA": 1.0, "MCA": 1.0, "PCA": 1.0}
        self.chronic_proba, self.gliosis_mm, self.ex_vacuo_frac = chronic_proba, gliosis_mm, ex_vacuo_frac
        self.core_v = self.table.value(core_label)
        self.gliosis_v = self.table.value(gliosis_label)
        self.cavity_label = cavity_label

    # ------------------------------------------------------------- geometry
    def _grf(self, shape, size_mm, spacing, gen):
        return gaussian_random_field(shape, mm_to_vox(size_mm, spacing), device=self.device, generator=gen)[0, 0]

    def _gate(self, support, spacing, gen, info, size_mm=4.0):
        """Support kept where a GRF exceeds its quantile, and the gate level (GRF - threshold,
        interpolated) as a function of crop voxel coordinates (None if not gated)."""
        keep = draw_range(self.keep_frac, gen)
        g = self._grf(support.shape, size_mm, spacing, gen)
        v = g[support]
        gate_fn = None
        if v.numel() > 27:
            thr = float(torch.quantile(v.float()[:500000], 1 - keep))
            support = support & (g >= thr)
            gate_fn = lambda p: sample_at(g, p) - thr  # noqa: E731
        info["keep"] = round(keep, 2)
        return support, gate_fn

    def lacune(self, lab, spacing, gen, info):
        T = self.table
        perf = T.mask(lab, "Perforator")
        caps = T.mask(lab, "WM_cerebral") & (distance_to_capped(T.mask(lab, ["Thal", "deep_nuclei"]), spacing, 6.0) <= 5.0)
        center = self.pick_point(perf | caps, gen)
        R = draw_range(self.lacune_radius_mm, gen, log=True)
        half = [int(math.ceil((3 * R + 3) / sp)) for sp in spacing]
        box, lo = self.crop_box(center, half, lab.shape)
        cshape = tuple(b.stop - b.start for b in box)
        res = draw_shape({"deformed_ellipsoid": 0.5, "grf_blob": 0.5}, cshape, [c - l for c, l in zip(center, lo)],
                         R, spacing, gen=gen, device=self.device, exact=self.paint_level)
        level, sinfo = res[:2]
        info.update({"radius_mm": round(R, 2), "center_vox": list(center), "shape": sinfo["shape"]})
        return level, (res[2] if self.paint_level else None), box, lo

    def wedge(self, lab, spacing, gen, info):
        T = self.table
        wm = T.mask(lab, "WM_cerebral")
        dv = distance_to_capped(T.mask(lab, "Lat_vent"), spacing, 12.0)
        apex = self.pick_point(wm & (dv <= 10.0), gen)
        reach = draw_range(self.wedge_reach_mm, gen)
        # cortical target in a vascular territory (drawn by weight), same hemisphere as the apex
        terr = list(self.territories)
        tw = torch.tensor([float(self.territories[k]) for k in terr])
        territory = terr[int(torch.multinomial(tw / tw.sum(), 1, generator=gen))]
        side = T.names.get(int(lab[apex]), "")[:2]
        gm = T.mask(lab, territory + ("_R" if side == "R_" else "_L" if side == "L_" else ""))
        if not gm.any():
            gm = T.mask(lab, "GM")
        info["territory"] = territory
        idx = torch.nonzero(gm).float()
        d = ((idx - torch.tensor(apex, device=idx.device).float()) * torch.tensor(spacing, device=idx.device)).norm(dim=1)
        cand = idx[(d >= 0.8 * reach) & (d <= 1.2 * reach)]
        if len(cand) == 0:
            cand = idx
        target = cand[int(torch.randint(len(cand), (1,), generator=gen))]
        axis = (target - torch.tensor(apex, device=idx.device).float()) * torch.tensor(spacing, device=idx.device)
        L = float(axis.norm()) + 5.0
        axis = axis / axis.norm()
        ha = math.radians(draw_range(self.wedge_half_angle_deg, gen))
        rmax = L * math.tan(ha)
        half = [int(math.ceil((max(L, rmax) + 5) / sp)) for sp in spacing]
        box, lo = self.crop_box(apex, half, lab.shape)
        cshape = tuple(b.stop - b.start for b in box)
        a_loc = [a - l for a, l in zip(apex, lo)]
        irr = self._grf(cshape, max(rmax / 3, 3.0), spacing, gen)

        def level_of(x, irr_v):  # positive inside the cone (radial), between apex and reach (+ irregular border)
            along = torch.einsum("i,i...->...", axis.to(x), x)
            perp = (x.pow(2).sum(0) - along ** 2).clamp(min=0).sqrt()
            radial = (along * math.tan(ha) - perp) / max(rmax, 1.0)
            return torch.minimum(radial + 0.15 * irr_v, torch.minimum(along / 5.0, (L - along) / 5.0))
        level = level_of(offsets_mm(cshape, a_loc, spacing, self.device), irr)
        fn = (lambda p: level_of(points_mm(p, a_loc, spacing), sample_at(irr, p))) if self.paint_level else None
        info.update({"apex_vox": list(apex), "length_mm": round(L, 1), "half_angle_deg": round(math.degrees(ha), 1),
                     "center_vox": [int(round(a + float(v) * 0.6 * L / sp)) for a, v, sp in zip(apex, axis, spacing)]})
        return level, fn, box, lo

    def column(self, lab, spacing, gen, info):
        T = self.table
        gm = T.mask(lab, "GM")
        brain = T.mask(lab, "Cerebrum")
        # cortical points facing the WM
        dmax = max(1.0, max(spacing))  # adjacent work voxels at any work spacing
        start = self.pick_point(gm & (distance_to_capped(T.mask(lab, "WM_cerebral"), spacing, 2 * dmax) <= dmax), gen)
        Lc = draw_range(self.column_length_mm, gen)
        asp = draw_range(self.column_aspect, gen)
        r = max(Lc / (2 * asp), 1.5)
        # inward direction: towards the brain centre of mass, jittered
        com = torch.nonzero(brain).float().mean(0)
        axis = (com - torch.tensor(start, device=com.device).float()) * torch.tensor(spacing, device=com.device)
        axis = axis / axis.norm() + 0.3 * torch.randn(3, generator=gen).to(com.device)
        axis = axis / axis.norm()
        half = [int(math.ceil((Lc + r + 5) / sp)) for sp in spacing]
        box, lo = self.crop_box(start, half, lab.shape)
        cshape = tuple(b.stop - b.start for b in box)
        s_loc = [s - l for s, l in zip(start, lo)]
        irr = self._grf(cshape, max(r / 2, 2.0), spacing, gen)

        def level_of(x, irr_v):
            along = torch.einsum("i,i...->...", axis.to(x), x)
            perp = (x.pow(2).sum(0) - along ** 2).clamp(min=0).sqrt()
            return torch.minimum((r - perp) / r + 0.2 * irr_v, torch.minimum((along + r) / r, (Lc - along) / r))
        level = level_of(offsets_mm(cshape, s_loc, spacing, self.device), irr)
        fn = (lambda p: level_of(points_mm(p, s_loc, spacing), sample_at(irr, p))) if self.paint_level else None
        info.update({"start_vox": list(start), "length_mm": round(Lc, 1), "radius_mm": round(r, 1),
                     "center_vox": [int(round(s + float(v) * 0.5 * Lc / sp)) for s, v, sp in zip(start, axis, spacing)]})
        return level, fn, box, lo

    # ---------------------------------------------------------------- main
    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        if dispatch_generate(self, state, lab, spacing, gen, params, groups):
            return
        params.setdefault("type", self.type)
        dev = self.device
        T = self.table
        labd = lab.to(dev)
        names = [k for k, v in self.modes.items() if v > 0]
        w = torch.tensor([float(self.modes[k]) for k in names])
        mode = names[int(torch.multinomial(w / w.sum(), 1, generator=gen))]
        info = {"mode": mode}
        level, level_fn, box, lo = getattr(self, mode)(labd, spacing, gen, info)
        shape_mask = level > 0
        params.update(info)
        chronic = bernoulli(self.chronic_proba, gen)
        params["stage"] = "chronic" if chronic else "acute"

        if chronic:  # ex vacuo: pull of the surroundings towards the lesion (before the view)
            vol_mm3 = float(shape_mask.sum()) * float(spacing[0] * spacing[1] * spacing[2])
            R_eq = (3 * vol_mm3 / (4 * math.pi)) ** (1 / 3)
            A = draw_range(self.ex_vacuo_frac, gen) * R_eq
            if A > 0.3:
                c = info["center_vox"]
                wfix = fixed_region_weight(state.grid, state.grid.to_coarse(self.fixed_mask(lab, spacing)), ramp_mm=3.0)
                d = finalize(anchored_velocity(state.grid, state.to_full(c), max(R_eq, 2.0), A, push=False), state.grid, wfix)
                state.add_deformation(d, {"name": "stroke_ex_vacuo", "A_mm": A, "R_mm": R_eq})
            params["ex_vacuo_A_mm"] = round(A, 2)

        _, healthy = state.view(box)
        healthy = healthy.to(dev)
        allowed_spec = "Cerebrum" if mode != "lacune" else ["Cerebrum", "Perforator"]
        allowed = T.mask(healthy, allowed_spec)
        m = shape_mask & allowed
        gate_fn = None
        if mode != "lacune":
            scale = float(info.get("length_mm", info.get("radius_mm", 16.0)))
            m, gate_fn = self._gate(m, spacing, gen, params, size_mm=max(4.0, scale / 4))
        if not m.any():
            m = shape_mask & allowed
            gate_fn = None
        vals = torch.zeros(m.shape, dtype=torch.int16, device=dev)
        labels_hosts = {}
        hosts = [g for g in HOST_GROUPS if (m & T.mask(healthy, g)).any()]
        if chronic:
            # gliosis rim, at most 0.3 x the equivalent radius (keeps a cavity in small lesions)
            r_eq = (3 * float(m.sum()) * float(spacing[0] * spacing[1] * spacing[2]) / (4 * math.pi)) ** (1 / 3)
            g_mm = max(min(draw_range(self.gliosis_mm, gen), 0.3 * r_eq), min(spacing))
            din = inner_distance(m, spacing).to(dev)
            rim = m & (din <= g_mm)
            cav = m & ~rim
            if self.cavity_label == "CSF_side":
                sides = [T.names.get(int(v), "") for v in healthy[m].unique()]
                nR = sum(s.startswith("R_") for s in sides)
                nL = sum(s.startswith("L_") for s in sides)
                cav_v = T.value("R_CSF" if nR >= nL else "L_CSF")
            else:
                cav_v = T.value(self.cavity_label)
            vals[cav] = cav_v
            vals[rim] = self.gliosis_v
            labels_hosts[self.gliosis_v] = hosts
            if cav.any():
                labels_hosts[cav_v] = hosts
            params.update({"gliosis_mm": round(g_mm, 2), "cavity_vox": int(cav.sum())})
        else:
            vals[m] = self.core_v
            labels_hosts[self.core_v] = hosts
        if self.paint_level:  # extent = exact zero level (shape and gate) at full resolution, tissues at full resolution
            fn = level_fn if gate_fn is None else (lambda p: torch.minimum(level_fn(p), gate_fn(p)))
            lev = level if gate_fn is None else torch.minimum(level, gate_fn(grid_points(level.shape, dev)))
            ext = level_support(lev) & (vals == 0)  # labels just around: the outer label (core or gliosis)
            vals[ext] = self.gliosis_v if chronic else self.core_v
            state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name="stroke", level=fn,
                                  only_on=T.ids(allowed_spec)))
        else:
            state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name="stroke"))
        params["volume_vox"] = int(m.sum())
        groups.append({"type": "stroke", "stage": params["stage"], "labels": labels_hosts})
