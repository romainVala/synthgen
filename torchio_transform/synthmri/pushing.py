"""PushingAnomaly: space-occupying anomaly (core / ring / necrosis / edema) with a
mass effect on the healthy tissue, built on the torch primitives.

``type`` selects a preset of the settings (any argument given explicitly wins):

* ``tumor`` : core, enhancing ring, necrosis, edema per host tissue, satellite
  foci, infiltrating mode (previous TumorLesion);
* ``cyst``  : pocket in the extra-cerebral CSF pushing the brain. With probability
  ``cyst_anomaly_proba`` it looks like a tumour (core / necrosis / ring, no
  edema), otherwise it is a plain CSF pocket (no anomaly label: CSF push only,
  the healthy volume gets the pocket too).

Edema: geodesic growth from the core through the tissues of ``edema_speed`` (WM by
default; with probability ``edema_extra_proba`` also those of ``edema_extra_speed``,
GM and cerebellar GM by default)
(one connected component with the core, never jumping across the CSF); it
takes the edema label of the tissue it crosses (WM -> edema_WM, GM -> edema_GM...).
Necrosis: several components inside the core (threshold of a central bias + GRF).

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
from ..common.fields import gaussian_random_field, geodesic_distance, mm_to_vox
from ..common.shapes import draw_shape, inner_distance, outer_distance
from ..common.warp import anchored_velocity, finalize, fixed_region_weight
from .ms import MS_GROUPS

DEFAULT_EDEMA_SPEED = {"WM": 1.0}
DEFAULT_EDEMA_EXTRA_SPEED = {"GM": 0.35, "Cereb": 0.35}
#: the tumour (core / ring / necrosis) is not painted on the deep nuclei: an anomaly
#: label covering a whole nucleus would look like a healthy one
DEFAULT_PAINT_ON = {"minus": ["Brain", "Thal", "deep_nuclei"]}
DEFAULT_EDEMA_LABELS = {"WM": "edema_WM", "GM": "edema_GM", "Cereb": "edema_Cereb", "Thal": "edema_Thal",
                        "deep_nuclei": "edema_Stria", "MTL": "edema_GM"}


TYPE_PRESETS = {
    "tumor": {},
    "cyst": {
        "target": "CSF",
        "depth_groups": (),
        "paint_on": ["Brain", "CSF", "Ventricles"],
        "radius_mm": (4.0, 15.0),
        "shape_modes": {"deformed_ellipsoid": 1.0},
        "shape_kwargs": {"deformed_ellipsoid": {"max_aspect": 1.5, "deform": 0.15, "irregularity": 0.05}},
        "n_foci": (1, 1),
        "infiltrating_proba": 0.0,
        "edema_proba": 0.0,
        "p_eat_gm": 0.0,
        "mass_effect_frac": (0.6, 1.0),
        "cyst_anomaly_proba": 0.5,
        "n_anomalies": (1, 5),
        "anomaly_name": "cyst",
    },
}


def drop_small(mask: torch.Tensor, spacing, min_mm3: float) -> torch.Tensor:
    """Remove the 26-connected components smaller than ``min_mm3``."""
    from scipy.ndimage import label
    import numpy as np
    m = mask.cpu().numpy()
    lab, n = label(m, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return mask
    vox = float(np.prod(spacing))
    sizes = np.bincount(lab.ravel()) * vox
    keep = sizes >= min_mm3
    keep[0] = False
    if not keep[1:].any():
        keep[np.argmax(sizes[1:]) + 1] = True
    return torch.from_numpy(keep[lab]).to(mask.device)


def connected_to(mask: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Voxels of ``mask`` in the 26-connected components of ``mask | seed`` touching ``seed``."""
    from scipy.ndimage import label
    import numpy as np
    both = (mask | seed).cpu().numpy()
    lab, n = label(both, structure=np.ones((3, 3, 3)))
    ids = np.unique(lab[seed.cpu().numpy()])
    ids = ids[ids > 0]
    return mask & torch.from_numpy(np.isin(lab, ids)).to(mask.device)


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
    edema_extra_proba / edema_extra_speed : probability that the edema may also grow in
        the extra tissues (GM, cerebellar GM) and their speeds.
    paint_on : tissues the tumour may be painted on (default: brain minus the deep nuclei).
    n_anomalies : number of anomalies inserted by one call (cyst preset: 1-5).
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
        target="WM_cerebral",
        radius_mm=(5.0, 20.0),
        depth_groups=("WM_cerebral",),
        depth_factor: float = 1.5,
        n_foci=(1, 2),
        infiltrating_proba: float = 0.2,
        shape_modes: Optional[Dict[str, float]] = None,
        shape_kwargs: Optional[Dict] = None,
        necrosis_proba: float = 0.7,
        necrosis_frac=(0.15, 0.5),
        necrosis_blob=(0.04, 0.12),
        ring_proba: float = 0.6,
        ring_mm=(1.0, 4.0),
        edema_proba: float = 0.8,
        edema_mm=(3.0, 15.0),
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
        paint_on=None,
        edema_extra_proba: float = 0.5,
        edema_extra_speed: Optional[Dict[str, float]] = None,
        cyst_anomaly_proba: float = 1.0,
        n_anomalies=1,
        **kwargs,
    ):
        groups = {**MS_GROUPS, **(kwargs.pop("groups", None) or {})}
        super().__init__(groups=groups, **kwargs)
        self.target = target
        self.radius_mm = radius_mm
        self.depth_groups = list(depth_groups or [])
        self.depth_factor = depth_factor
        self.n_foci = n_foci
        self.infiltrating_proba = infiltrating_proba
        self.shape_modes = shape_modes or {"deformed_ellipsoid": 0.5, "grf_blob": 0.5}
        self.shape_kwargs = shape_kwargs or {}
        self.necrosis_proba, self.necrosis_frac, self.necrosis_blob = necrosis_proba, necrosis_frac, necrosis_blob
        self.paint_on = paint_on if paint_on is not None else DEFAULT_PAINT_ON
        self.cyst_anomaly_proba = cyst_anomaly_proba
        self.n_anomalies = n_anomalies
        self.edema_extra_proba = edema_extra_proba
        self.edema_extra_speed = DEFAULT_EDEMA_EXTRA_SPEED if edema_extra_speed is None else edema_extra_speed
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
        n = draw_int(self.n_anomalies, gen)
        instances = []
        for _ in range(n):
            p: Dict = {}
            self._generate_one(state, lab, spacing, gen, p, groups)
            instances.append(p)
        params.update(instances[0])  # first one at top level (centre for the planches)
        params["n_anomalies"] = n
        if n > 1:
            params["instances"] = instances

    def _generate_one(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        dev = self.device
        target = self.table.mask(lab, self.target)
        R0 = draw_range(self.radius_mm, gen)
        if not self.depth_groups:  # no depth constraint (e.g. cyst in the CSF)
            center = self.pick_point(target, gen)
            R = R0
            params.update({"center_vox": list(center), "radius_mm": round(R, 1)})
            return self._build(state, lab, spacing, gen, params, groups, center, R)
        deep = self.table.mask(lab, self.depth_groups)
        depth = inner_distance(deep, spacing)  # mm, full volume
        depth = depth.to(target.device)
        # radius first, then a centre deep enough for it (big tumours end up in
        # the centre of the WM, small ones anywhere, also near the GM / sulci)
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
        return self._build(state, lab, spacing, gen, params, groups, center, R)

    def _build(self, state, lab, spacing, gen, params, groups, center, R):
        dev = self.device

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
        brain = self.table.mask(healthy, self.paint_on)
        core = (level > 0) & brain
        if not core.any():  # degenerate draw: at least a small ball
            core = (level > level.max() - 0.2) & brain
        core = drop_small(core, spacing, 20.0)
        if self.type == "cyst":
            anomaly = bernoulli(self.cyst_anomaly_proba, gen)
            params["cyst_anomaly"] = anomaly
            if not anomaly:  # plain CSF pocket: most frequent CSF label under it, in both volumes
                csf_ids = torch.tensor(self.table.ids(["CSF", "Ventricles"]), device=dev)
                under = healthy[core & torch.isin(healthy, csf_ids)]
                if under.numel():
                    v = int(torch.mode(under.flatten()).values)
                else:
                    v = self.table.value("R_CSF")
                pocket = torch.zeros(cshape, dtype=torch.int16, device=dev)
                pocket[core] = v
                state.add_layer(Layer(values=pocket.cpu(), offset=tuple(lo), target="healthy", name="csf_pocket"))
                state.add_layer(Layer(values=pocket.cpu(), offset=tuple(lo), name="csf_pocket"))
                params.update({"type": self.type, "pocket_label": self.table.names.get(v, v),
                               "volume_vox": int(core.sum())})
                return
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
            # granular: central bias (weight w) + fine GRF (blobs ~ necrosis_blob x R, >= 1 voxel)
            # + half a coarser GRF (3x), thresholded to keep ``frac`` of the inside of the core
            # thresholded to keep ``frac`` of the inside of the core
            frac = draw_range(self.necrosis_frac, gen)
            blob = max(draw_range(self.necrosis_blob, gen) * R, 1.0 * min(spacing))
            wc = draw_range((0.0, 0.8), gen)
            inside = core & (lesion != self.ring_v)
            if inside.any():
                field = wc * din / (din.max() + 1e-6) * 2 + grf(blob) + 0.5 * grf(3 * blob)
                vals = field[inside]
                thr = float(torch.quantile(vals.float()[:2000000], 1 - frac))
                lesion[inside & (field > thr)] = self.necro_v
            params.update({"necrosis_frac": round(frac, 2), "necrosis_blob_mm": round(blob, 1),
                           "necrosis_central_w": round(wc, 2)})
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
            extra = bernoulli(self.edema_extra_proba, gen)
            params["edema_extra"] = extra
            speeds = {**self.edema_speed, **(self.edema_extra_speed if extra else {})}
            for g_name, sp_v in speeds.items():
                speed[self.table.mask(healthy, g_name)] = sp_v
            # geodesic growth from the core through the edema tissues (connected)
            spd = speed.clone()
            spd[core] = 1.0
            mod = (1 + 0.4 * grf(8.0)).clamp(min=0.3)
            gd = geodesic_distance(core, spd, spacing, max_mm=ext * 1.5)
            edema = (~core) & (speed > 0) & (gd < ext * mod)
            edema = connected_to(edema, core)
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
        params["volume_vox"] = int((lesion > 0).sum())
        params["type"] = self.type
        groups.append({"type": self.anomaly_name, "labels": {int(k): v for k, v in labels_hosts.items()}})
