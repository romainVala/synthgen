"""PushingAnomaly: space-occupying anomaly (core / ring / necrosis / edema) with a
mass effect on the healthy tissue, built on the torch primitives.

``type`` selects a preset of the settings (any argument given explicitly wins):

* ``tumor`` : core, enhancing ring, necrosis, edema per host tissue, satellite
  foci, infiltrating mode (previous TumorLesion);
* ``cyst``  : smooth fluid pocket (``Cyst_fluid``, CSF-like intensity) pushing the
  tissue, no necrosis and no edema; with probability ``ring_proba`` a thin cyst
  wall (``Cyst_wall``), otherwise just a fluid pocket.

Sequence (one interpolation of the healthy labels):
1. centre drawn in the target tissue; radius drawn, then capped by the depth
   of the centre inside the deep tissues (small near GM / sulci, large in the centre);
2. core shape (deformed ellipsoid or gated GRF) on a crop;
3. mass effect = anchored push centred on the tumour (R = core radius,
   A = fraction of R), fixed: background, head, skull, dura near the skull;
4. view of the deformed healthy tissue on the crop -> edema hosts;
5. lesion inserted as a layer (no interpolation), optional "GM eaten" edit of
   the healthy volume; single flush by the base class.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from ..common.anomaly import AnomalyTransform, bernoulli, draw_int, draw_range
from ..common.deferred import Layer
from ..common.fields import gaussian_random_field, mm_to_vox
from ..common.shapes import draw_shape, inner_distance, outer_distance
from ..common.warp import anchored_velocity, finalize, fixed_region_weight

DEFAULT_EDEMA_SPEED = {"WM": 1.0, "Thal": 0.8, "deep_nuclei": 0.8, "Cereb": 0.6, "MTL": 0.6, "GM": 0.35}
DEFAULT_EDEMA_LABELS = {"WM": "edema_WM", "GM": "edema_GM", "Cereb": "edema_Cereb", "Thal": "edema_Thal",
                        "deep_nuclei": "edema_Stria", "MTL": "edema_GM"}


TYPE_PRESETS = {
    "tumor": {},
    "cyst": {
        "radius_mm": (5.0, 25.0),
        "shape_modes": {"deformed_ellipsoid": 1.0},
        "shape_kwargs": {"deformed_ellipsoid": {"max_aspect": 1.4, "deform": 0.12, "irregularity": 0.03}},
        "n_foci": (1, 2),
        "infiltrating_proba": 0.0,
        "necrosis_proba": 0.0,
        "ring_proba": 0.5,
        "ring_mm": (0.7, 2.0),
        "ring_modulation": 0.1,
        "edema_proba": 0.0,
        "p_eat_gm": 0.0,
        "mass_effect_frac": (0.3, 0.9),
        "core_label": "Cyst_fluid",
        "ring_label": "Cyst_wall",
        "necrosis_label": "Cyst_fluid",
        "anomaly_name": "cyst",
    },
}


class PushingAnomaly(AnomalyTransform):
    """
    Parameters (ranges [min, max] are drawn at each call)
    ----------
    type : preset of the settings (``tumor`` or ``cyst``, see :data:`TYPE_PRESETS`).
    target : label group where the tumour centre is drawn (default ``WM``).
    radius_mm : core radius range.
    depth_groups / depth_factor : the radius is capped at ``depth_factor`` x
        (distance of the centre to the outside of ``depth_groups``) + 2 mm
        (the core may overflow into the GM, it is only clipped to the brain).
    n_foci : number of foci; the extra ones are satellites of radius 0.4-0.8 R
        at 0.6-1.1 R from the centre (union of the shapes).
    infiltrating_proba : probability of an infiltrating tumour: no mass effect,
        edema extent x 1.5.
    shape_modes : weights of the shape primitives.
    necrosis_proba / necrosis_frac : necrosis where the depth inside the core
        exceeds ``necrosis_frac`` x radius (modulated by a GRF).
    ring_proba / ring_mm : enhancing ring thickness.
    edema_proba / edema_mm : edema extent from the core, scaled by the tissue
        speed (``edema_speed``) and modulated by a GRF.
    edema_labels : host group -> edema label name.
    p_eat_gm : probability that the GM under the edema is "eaten": GM edema
        becomes WM edema and the healthy volume turns GM -> WM there.
    mass_effect_frac / mass_effect_max_mm : push amplitude A = frac x radius, capped.
    ring_modulation : relative GRF modulation of the ring thickness.
    anomaly_name : name of the layer and of the ``anomaly_groups`` entry.
    """

    def __init__(self, type: str = "tumor", **kwargs):
        if type not in TYPE_PRESETS:
            raise ValueError(f"PushingAnomaly: unknown type {type!r}, expected one of {list(TYPE_PRESETS)}")
        self.type = type
        self._init(**{**TYPE_PRESETS[type], **kwargs})

    def _init(
        self,
        target="WM",
        radius_mm=(5.0, 20.0),
        depth_groups=("WM", "Thal", "deep_nuclei"),
        depth_factor: float = 1.5,
        n_foci=(1, 2),
        infiltrating_proba: float = 0.2,
        shape_modes: Optional[Dict[str, float]] = None,
        shape_kwargs: Optional[Dict] = None,
        necrosis_proba: float = 0.7,
        necrosis_frac=(0.3, 0.6),
        ring_proba: float = 0.6,
        ring_mm=(1.0, 4.0),
        edema_proba: float = 0.8,
        edema_mm=(5.0, 25.0),
        edema_speed: Optional[Dict[str, float]] = None,
        edema_labels: Optional[Dict[str, str]] = None,
        p_eat_gm: float = 0.25,
        mass_effect_frac=(0.3, 0.8),
        mass_effect_max_mm: float = 16.0,
        core_label="Tumor_core",
        necrosis_label="Tumor_necrosis",
        ring_label="Tumor_enhancing",
        ring_modulation: float = 0.3,
        anomaly_name: str = "tumor",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target = target
        self.radius_mm = radius_mm
        self.depth_groups = list(depth_groups)
        self.depth_factor = depth_factor
        self.n_foci = n_foci
        self.infiltrating_proba = infiltrating_proba
        self.shape_modes = shape_modes or {"deformed_ellipsoid": 0.5, "grf_blob": 0.5}
        self.shape_kwargs = shape_kwargs or {}
        self.necrosis_proba, self.necrosis_frac = necrosis_proba, necrosis_frac
        self.ring_proba, self.ring_mm = ring_proba, ring_mm
        self.edema_proba, self.edema_mm = edema_proba, edema_mm
        self.edema_speed = edema_speed or DEFAULT_EDEMA_SPEED
        self.edema_labels = edema_labels or DEFAULT_EDEMA_LABELS
        self.p_eat_gm = p_eat_gm
        self.mass_effect_frac, self.mass_effect_max_mm = mass_effect_frac, mass_effect_max_mm
        self.core_v = self.table.value(core_label)
        self.necro_v = self.table.value(necrosis_label)
        self.ring_v = self.table.value(ring_label)
        self.ring_modulation = ring_modulation
        self.anomaly_name = anomaly_name

    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        dev = self.device
        target = self.table.mask(lab, self.target)
        deep = self.table.mask(lab, self.depth_groups)
        depth = inner_distance(deep, spacing)  # mm, full volume
        r_min = float(self.radius_mm if isinstance(self.radius_mm, (int, float)) else self.radius_mm[0])
        depth = depth.to(target.device)
        # radius first, then a centre deep enough for it (big tumours end up in
        # the centre of the WM, small ones anywhere, also near the GM / sulci)
        R0 = draw_range(self.radius_mm, gen)
        need = max((R0 - 2.0) / self.depth_factor, 0.0)
        ok = target & (depth >= need)
        if not ok.any():  # too big for this brain: the deepest places
            dmax = float(depth[target].max()) if target.any() else 0.0
            ok = target & (depth >= 0.8 * dmax)
        center = self.pick_point(ok if ok.any() else target, gen)
        cap = self.depth_factor * float(depth[center]) + 2.0
        R = min(R0, cap)
        params.update({"center_vox": list(center), "radius_drawn_mm": round(R0, 1), "depth_mm": round(float(depth[center]), 1),
                       "radius_mm": round(R, 1)})

        # ---- crop and core shape (in the space of the insertion = final space)
        e_max = self.edema_mm if isinstance(self.edema_mm, (int, float)) else self.edema_mm[1]
        half = [int(round((2.2 * R + 1.5 * e_max + 5) / sp)) for sp in spacing]
        box, lo = self.crop_box(center, half, lab.shape)
        cshape = tuple(b.stop - b.start for b in box)
        c_loc = [c - l for c, l in zip(center, lo)]
        level, sinfo = draw_shape(self.shape_modes, cshape, c_loc, R, spacing, gen=gen, device=dev, **self.shape_kwargs)
        params["shape"] = sinfo
        # satellite foci (multi-focal tumour): smaller shapes around the main one
        nf = draw_int(self.n_foci, gen)
        sat = []
        for _ in range(nf - 1):
            r = R * draw_range((0.4, 0.8), gen)
            u = torch.randn(3, generator=gen)
            u = u / u.norm()
            dist = R * draw_range((0.6, 1.1), gen)
            c_k = [c + float(ui) * dist / sp for c, ui, sp in zip(c_loc, u, spacing)]
            lk, _ = draw_shape(self.shape_modes, cshape, c_k, r, spacing, gen=gen, device=dev, **self.shape_kwargs)
            level = torch.maximum(level, lk)
            sat.append(round(r, 1))
        params["n_foci"] = nf
        if sat:
            params["satellite_radii_mm"] = sat
        infiltrating = bernoulli(self.infiltrating_proba, gen)
        params["infiltrating"] = infiltrating

        # ---- mass effect on the healthy tissue (anchored push at the centre)
        A = 0.0 if infiltrating else min(draw_range(self.mass_effect_frac, gen) * R, self.mass_effect_max_mm)
        params["mass_effect_A_mm"] = round(A, 2)
        if A > 0:
            w = fixed_region_weight(state.grid, state.grid.to_coarse(self.fixed_mask(lab, spacing)), ramp_mm=3.0)
            d = finalize(anchored_velocity(state.grid, center, R, A, push=True), state.grid, w)
            state.add_deformation(d, {"name": "tumor_mass_effect", "A_mm": A, "R_mm": R})

        _, healthy = state.view(box)
        healthy = healthy.to(dev)
        brain = self.table.mask(healthy, "Brain")
        core = (level > 0) & brain
        if not core.any():  # degenerate draw: at least a small ball
            core = (level > level.max() - 0.2) & brain
        din = inner_distance(core, spacing).to(dev)
        lesion = torch.zeros(cshape, dtype=torch.int16, device=dev)
        lesion[core] = self.core_v
        grf = lambda s: gaussian_random_field(cshape, mm_to_vox(s, spacing), device=dev, generator=gen)[0, 0]

        ring = bernoulli(self.ring_proba, gen)
        if ring:
            th = max(draw_range(self.ring_mm, gen), min(spacing))  # at least one voxel
            shell = core & (din <= th * (1 + self.ring_modulation * grf(max(R / 3, 2))).clamp(min=0.3))
            lesion[shell] = self.ring_v
            params["ring_mm"] = round(th, 2)
        necro = bernoulli(self.necrosis_proba, gen)
        if necro:
            frac = draw_range(self.necrosis_frac, gen)
            inner = core & (din > frac * din.max() * (1 + 0.3 * grf(max(R / 3, 2))))
            lesion[inner] = self.necro_v
            params["necrosis_frac"] = round(frac, 2)
        params.update({"ring": ring, "necrosis": necro})

        # ---- edema, extent scaled by the tissue speed of the (deformed) host
        labels_hosts: Dict[int, List[str]] = {self.core_v: [str(self.target)]}
        if ring:
            labels_hosts[self.ring_v] = [str(self.target)]
        if necro:
            labels_hosts[self.necro_v] = [str(self.target)]
        eat = False
        if bernoulli(self.edema_proba, gen):
            ext = draw_range(self.edema_mm, gen) * (1.5 if infiltrating else 1.0)
            speed = torch.zeros(cshape, device=dev)
            for g_name, sp_v in self.edema_speed.items():
                speed[self.table.mask(healthy, g_name)] = sp_v
            dout = outer_distance(core, spacing).to(dev)
            edema = (~core) & (speed > 0) & (dout < ext * speed * (1 + 0.4 * grf(8.0)).clamp(min=0.2))
            eat = bernoulli(self.p_eat_gm, gen)
            gm_edema = edema & self.table.mask(healthy, "GM")
            for g_name, e_name in self.edema_labels.items():
                m = edema & self.table.mask(healthy, g_name)
                if not m.any():
                    continue
                if eat and g_name == "GM":
                    e_name, host = self.edema_labels["WM"], "WM"
                else:
                    host = g_name
                v = self.table.value(e_name)
                lesion[m] = v
                labels_hosts.setdefault(v, [])
                if host not in labels_hosts[v]:
                    labels_hosts[v].append(host)
            params.update({"edema_mm": round(ext, 1), "gm_eaten": bool(eat and gm_edema.any())})
            if eat and gm_edema.any():
                # healthy volume: GM -> nearest WM label under the eaten edema
                from scipy.ndimage import distance_transform_edt
                wm = self.table.mask(healthy, "WM").cpu().numpy()
                if wm.any():
                    _, ind = distance_transform_edt(~wm, return_indices=True)
                    h = healthy.cpu().numpy()
                    nearest_wm = torch.from_numpy(h[tuple(ind)])
                    edit = torch.where(gm_edema.cpu(), nearest_wm, torch.zeros_like(nearest_wm))
                    state.add_layer(Layer(values=edit.to(torch.int16), offset=tuple(lo), target="healthy",
                                          name="gm_eaten"))
        state.add_layer(Layer(values=lesion.cpu(), offset=tuple(lo), name=self.anomaly_name))
        params["type"] = self.type
        groups.append({"type": self.anomaly_name, "labels": {int(k): v for k, v in labels_hosts.items()}})
