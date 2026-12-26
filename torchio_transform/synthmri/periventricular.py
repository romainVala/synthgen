"""PeriventricularLesions: periventricular WM lesions (replaces PeriventricularMS).

Instead of the uniform dilation of the ventricles, 1-2 patterns drawn among:

* ``rim``       : band of variable thickness t(x) = t0 (1 + a GRF) along the
                  ventricles, partial (kept where a low-frequency GRF exceeds the
                  quantile giving the drawn ``coverage``);
* ``caps``      : caps around the tips of the frontal / occipital horns (1-4 horns);
* ``slab``      : plate tangent to the ventricle wall (Pathology-Randomizer),
                  thin along the normal, gated by a GRF;
* ``confluent`` : thick, strongly modulated rim (advanced stages / leukoaraiosis).

All patterns are restricted to the cerebral WM. Everything is computed on the
crop around the ventricles. One label; hosts into ``anomaly_groups``.

With ``paint_level`` each pattern also gives its level (min of its conditions: thickness -
distance, gate GRF - threshold, plate bounds; union = max), evaluated at every full-resolution
voxel; distances and GRFs are interpolated from the work grid, the WM restriction is done on the
full-resolution healthy labels.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from ..common.anomaly import AnomalyTransform, draw_int, draw_range
from ..common.deferred import Layer
from ..common.fields import distance_to_capped, gaussian_blur, gaussian_random_field, mm_to_vox
from ..common.shapes import grid_points, level_support, points_mm, sample_at
from .ms import HOST_GROUPS, MS_GROUPS

PV_GROUPS = {
    "Horn_tips": {"names": ["*anterior_horn_of_lateral_ventricle", "*posterior_horn_of_lateral_ventricle"]},
}
DEFAULT_MODES = {"rim": 0.35, "caps": 0.25, "slab": 0.2, "confluent": 0.2}


def quantile_threshold(field: torch.Tensor, region: torch.Tensor, keep: float) -> float:
    v = field[region]
    if v.numel() == 0:
        return float("inf")
    if v.numel() > 500000:
        v = v[torch.randint(v.numel(), (500000,), device=v.device)]
    return float(torch.quantile(v.float(), 1.0 - keep))


class PeriventricularLesions(AnomalyTransform):
    """
    Parameters (ranges drawn at each call)
    ----------
    modes : pattern -> weight.  n_patterns : number of patterns (union).
    ventricles : label group of the reference ventricles.
    rim_mm / rim_mod / rim_coverage : rim thickness t0, relative GRF modulation a, kept fraction.
    cap_mm / n_caps / cap_keep : cap extent from the horn, number of horns, kept fraction (GRF gate).
    slab_thick_mm / slab_extent_mm / slab_keep / slab_max_dist_mm : tangent plate, kept
        only within ``slab_max_dist_mm`` of the ventricle.
    confluent_mm / confluent_coverage : thick rim.
    grf_mm : size of the modulation / gating GRFs.
    lesion_label : output label name.
    """

    def __init__(
        self,
        modes: Optional[Dict[str, float]] = None,
        n_patterns=(1, 2),
        ventricles="Lat_vent",
        rim_mm=(1.5, 5.0),
        rim_mod=(0.3, 0.8),
        rim_coverage=(0.3, 0.9),
        cap_mm=(2.0, 7.0),
        cap_keep=(0.6, 1.0),
        n_caps=(1, 4),
        slab_thick_mm=(2.0, 6.0),
        slab_extent_mm=(10.0, 35.0),
        slab_keep=(0.5, 0.9),
        confluent_mm=(4.0, 9.0),
        confluent_coverage=(0.5, 0.9),
        slab_max_dist_mm=(6.0, 15.0),
        grf_mm=(4.0, 10.0),
        lesion_label: str = "Lesion_MS_WM",
        groups: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(groups={**MS_GROUPS, **PV_GROUPS, **(groups or {})}, **kwargs)
        self.modes = modes or DEFAULT_MODES
        self.n_patterns, self.ventricles = n_patterns, ventricles
        self.rim_mm, self.rim_mod, self.rim_coverage = rim_mm, rim_mod, rim_coverage
        self.cap_mm, self.n_caps, self.cap_keep = cap_mm, n_caps, cap_keep
        self.slab_thick_mm, self.slab_extent_mm, self.slab_keep = slab_thick_mm, slab_extent_mm, slab_keep
        self.confluent_mm, self.confluent_coverage = confluent_mm, confluent_coverage
        self.slab_max_dist_mm = slab_max_dist_mm
        self.grf_mm = grf_mm
        self.lesion_v = self.table.value(lesion_label)
        self.max_mm = max(self._hi(confluent_mm), self._hi(cap_mm), self._hi(slab_extent_mm), self._hi(rim_mm) * 2) + 3

    @staticmethod
    def _hi(v):
        return float(v if isinstance(v, (int, float)) else v[1])

    # ------------------------------------------------------------- patterns
    def _grf(self, shape, spacing, gen, size_mm=None):
        s = draw_range(self.grf_mm, gen) if size_mm is None else size_mm
        return gaussian_random_field(shape, mm_to_vox(s, spacing), device=self.device, generator=gen)[0, 0]

    def rim(self, ctx, gen, thick, mod, coverage, info):
        dv, wm, spacing = ctx["dv"], ctx["wm"], ctx["spacing"]
        t = thick * (1 + mod * self._grf(dv.shape, spacing, gen)).clamp(min=0.2)
        band = wm & (dv <= t)
        gate = self._grf(dv.shape, spacing, gen, size_mm=draw_range((8.0, 20.0), gen))
        thr = quantile_threshold(gate, band, coverage)
        info.update({"thick_mm": round(thick, 2), "mod": round(mod, 2), "coverage": round(coverage, 2)})
        fn = lambda p: torch.minimum(sample_at(t, p) - sample_at(dv, p), sample_at(gate, p) - thr)  # noqa: E731
        return band & (gate >= thr), fn

    def caps(self, ctx, gen, info):
        lab, spacing, wm = ctx["lab"], ctx["spacing"], ctx["wm"]
        horns = [h for h in self.table.ids("Horn_tips") if (lab == h).any()]
        if not horns:
            return torch.zeros_like(wm), None
        k = min(draw_int(self.n_caps, gen), len(horns))
        chosen = [horns[int(i)] for i in torch.randperm(len(horns), generator=gen)[:k]]
        out = torch.zeros_like(wm)
        other = ctx["vent"] & ~torch.isin(lab, torch.tensor(horns, device=lab.device))
        d_other = distance_to_capped(other, spacing, self.max_mm)
        exts, fns = [], []
        for h in chosen:
            ext = draw_range(self.cap_mm, gen)
            dh = distance_to_capped(lab == h, spacing, ext * 1.6 + 1)
            t = ext * (1 + 0.4 * self._grf(lab.shape, spacing, gen)).clamp(min=0.3)
            # around the tip: closer to this horn than to the rest of the ventricle
            cap = wm & (dh <= t) & (d_other > dh + 3.0)
            gate = self._grf(lab.shape, spacing, gen)
            thr = quantile_threshold(gate, cap, draw_range(self.cap_keep, gen))
            out |= cap & (gate >= thr)
            exts.append(round(ext, 1))
            fns.append(lambda p, dh=dh, t=t, gate=gate, thr=thr: torch.minimum(
                torch.minimum(sample_at(t, p) - sample_at(dh, p), sample_at(d_other, p) - sample_at(dh, p) - 3.0),
                sample_at(gate, p) - thr))
        info.update({"horns": [self.table.names[h] for h in chosen], "extent_mm": exts})
        return out, (lambda p: torch.stack([f(p) for f in fns]).amax(0))

    def slab(self, ctx, gen, info):
        dv, wm, spacing = ctx["dv"], ctx["wm"], ctx["spacing"]
        band = wm & (dv > 0) & (dv <= 3.0)
        if not band.any():
            return torch.zeros_like(wm), None
        p = self.pick_point(band, gen)
        g = torch.stack(torch.gradient(gaussian_blur(dv.clamp(max=15)[None, None], mm_to_vox(2.0, spacing))[0, 0],
                                       spacing=tuple(spacing)))
        n = g[(slice(None),) + p]
        n = n / (n.norm() + 1e-8)
        th, ext = draw_range(self.slab_thick_mm, gen), draw_range(self.slab_extent_mm, gen)
        axes = [(torch.arange(s, device=dv.device, dtype=torch.float32) - c) * sp
                for s, c, sp in zip(dv.shape, p, spacing)]
        x = torch.stack(torch.meshgrid(*axes, indexing="ij"))
        perp = (x * n.view(3, 1, 1, 1)).sum(0)
        r = x.norm(dim=0)
        # plate on the parenchyma side of the wall (perp >= -1 mm), thickness th
        rad = ext * (1 + 0.25 * self._grf(dv.shape, spacing, gen))
        plate = (perp >= -1.0) & (perp <= th) & (r <= rad)
        keep = draw_range(self.slab_keep, gen)
        gate = self._grf(dv.shape, spacing, gen)
        dmax = draw_range(self.slab_max_dist_mm, gen)
        sup = plate & wm & (dv <= dmax)  # keeps the plate along the wall
        thr = quantile_threshold(gate, sup, keep)
        info.update({"thick_mm": round(th, 1), "extent_mm": round(ext, 1), "keep": round(keep, 2),
                     "max_dist_mm": round(dmax, 1),
                     "anchor_vox": [int(v) + o for v, o in zip(p, ctx["lo"])]})

        def fn(q):
            y = points_mm(q, p, spacing)
            pp = torch.einsum("i,i...->...", n.to(y), y)
            lev = torch.minimum(pp + 1.0, th - pp)
            lev = torch.minimum(lev, sample_at(rad, q) - y.norm(dim=0))
            lev = torch.minimum(lev, dmax - sample_at(dv, q))
            return torch.minimum(lev, sample_at(gate, q) - thr)
        return sup & (gate >= thr), fn

    # ---------------------------------------------------------------- main
    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        dev = self.device
        T = self.table
        vent_full = T.mask(lab, self.ventricles)
        if not vent_full.any():
            raise ValueError("PeriventricularLesions: no ventricle in the label map")
        idx = torch.nonzero(vent_full)
        m = [int(math.ceil(self.max_mm / sp)) + 2 for sp in spacing]
        lo = [max(0, int(idx[:, a].min()) - m[a]) for a in range(3)]
        hi = [min(lab.shape[a], int(idx[:, a].max()) + m[a] + 1) for a in range(3)]
        box = tuple(slice(l, h) for l, h in zip(lo, hi))
        _, healthy = state.view(box)
        healthy = healthy.to(dev)
        vent = T.mask(healthy, self.ventricles)
        ctx = {"lab": healthy, "spacing": spacing, "vent": vent, "wm": T.mask(healthy, "WM_cerebral"),
               "dv": distance_to_capped(vent, spacing, self.max_mm), "lo": lo}
        names = [k for k, v in self.modes.items() if v > 0]
        w = torch.tensor([float(self.modes[k]) for k in names])
        n = draw_int(self.n_patterns, gen)
        out = torch.zeros_like(vent)
        patterns, fns = [], []
        for _ in range(n):
            mode = names[int(torch.multinomial(w / w.sum(), 1, generator=gen))]
            info = {"mode": mode}
            if mode == "rim":
                pm, fn = self.rim(ctx, gen, draw_range(self.rim_mm, gen), draw_range(self.rim_mod, gen),
                                  draw_range(self.rim_coverage, gen), info)
            elif mode == "confluent":
                pm, fn = self.rim(ctx, gen, draw_range(self.confluent_mm, gen), 0.6,
                                  draw_range(self.confluent_coverage, gen), info)
            elif mode == "caps":
                pm, fn = self.caps(ctx, gen, info)
            else:
                pm, fn = self.slab(ctx, gen, info)
            if fn is not None and pm.any():
                fns.append(fn)
            info["volume_vox"] = int(pm.sum())
            patterns.append(info)
            out |= pm
        vals = torch.zeros(out.shape, dtype=torch.int16, device=dev)
        vals[out] = self.lesion_v
        if self.paint_level and fns:  # extent = exact zero level at full resolution, WM at full resolution
            fn = lambda q: torch.stack([f(q) for f in fns]).amax(0)  # noqa: E731
            vals[level_support(fn(grid_points(out.shape, dev)))] = self.lesion_v
            state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name="periventricular", level=fn,
                                  only_on=T.ids("WM_cerebral")))
        else:
            state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name="periventricular"))
        hosts = [g for g in HOST_GROUPS if (out & T.mask(healthy, g)).any()]
        params.update({"n_patterns": n, "mode": "+".join(p["mode"] for p in patterns), "patterns": patterns,
                       "volume_vox": int(out.sum())})
        groups.append({"type": "periventricular", "labels": {self.lesion_v: hosts}})
