"""PushingAnomaly: space-occupying anomaly (core / ring / necrosis / edema) with a
mass effect on the healthy tissue, built on the torch primitives.

``type`` selects a preset of the settings (any argument given explicitly wins):

* ``tumor`` : core, enhancing ring, necrosis, edema per host tissue, satellite
  foci, infiltrating mode (previous TumorLesion);
* ``cyst``  : pocket in the extra-cerebral CSF pushing the brain. With probability
  ``cyst_anomaly_proba`` it looks like a tumour (core / necrosis / ring, no
  edema), otherwise it is a plain CSF pocket (no anomaly label: CSF push only).
  In both cases the healthy volume gets the CSF pocket.

The anomalies only add labels and a deformation: the healthy volume is the input deformed
by the mass effect, except under a cyst (CSF).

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
import torch.nn.functional as F

from ..common.anomaly import AnomalyTransform, bernoulli, draw_int, draw_range
from ..common.deferred import Layer
from ..common.labels import mask_of
from ..common.fields import distance_to_capped, gaussian_random_field, geodesic_distance, mm_to_vox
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


PUSH_GROUPS = {
    "Cerebellum": {"union": ["Cereb", {"names": ["*white_matter_of_hindbrain*", "*cerebellar_peduncle*"]}]},
    "Midline": {"union": ["Thal", {"names": ["*pons*", "*pontine*", "*midbrain*", "*medulla*"]}]},
    "Fourth_ventricle": {"names": ["*fourth_ventricle*"]},
}

_SMOOTH = {"deformed_ellipsoid": {"max_aspect": 1.3, "deform": 0.1, "irregularity": 0.03}}

#: With a random contrast per label (synth_col = label), only the geometry matters:
#: the cyst of ``cystic_nodule`` uses the core label (homogeneous region + enhancing
#: nodule). Calcifications keep their own label (Tumor_calcification): a tumour may
#: have both necrosis and calcifications, which must not share one intensity.
#: clinical sub-types (see the doc "Tumeurs cérébrales : sous-types cliniques"); the
#: point is variability, not the real frequencies: draw them uniformly (type="all")
TYPE_PRESETS = {
    "tumor": {},
    "glioblastoma": {
        "radius_mm": (10.0, 30.0), "n_foci": (1, 3), "callosal_proba": 0.25,
        "shape_modes": {"grf_blob": 0.4, "deformed_ellipsoid": 0.6},
        "ring_proba": 0.95, "ring_mm": (1.5, 4.0), "ring_modulation": 0.4,
        "necrosis_proba": 0.95, "necrosis_frac": (0.5, 0.9),
        "edema_proba": 0.95, "edema_mm": (6.0, 15.0), "edema_extra_proba": 0.5,
        "mass_effect_frac": (0.4, 0.8), "infiltrating_proba": 0.2,
    },
    "low_grade": {
        "target": {"WM_cerebral": 0.5, "juxtacortical": 0.5}, "depth_groups": (),
        "radius_mm": (8.0, 25.0), "n_foci": (1, 1), "shape_modes": {"grf_blob": 1.0},
        "ring_proba": 0.1, "ring_mm": (1.0, 3.0), "ring_modulation": 0.8, "necrosis_proba": 0.05,
        "edema_proba": 0.3, "edema_mm": (2.0, 6.0), "edema_extra_proba": 0.8,
        "mass_effect_frac": (0.1, 0.4), "infiltrating_proba": 0.5,
    },
    "oligodendroglioma": {
        "target": "juxtacortical", "depth_groups": (),
        "radius_mm": (8.0, 25.0), "n_foci": (1, 1), "shape_modes": {"grf_blob": 1.0},
        "ring_proba": 0.4, "ring_mm": (1.0, 3.0), "ring_modulation": 0.8,
        "necrosis_proba": 0.0,
        "calcification_proba": 0.8, "calcification_frac": (0.02, 0.08),
        "edema_proba": 0.3, "edema_mm": (2.0, 5.0), "edema_extra_proba": 0.8,
        "mass_effect_frac": (0.1, 0.3), "infiltrating_proba": 0.4,
    },
    "metastasis": {
        "target": {"juxtacortical": 0.8, "Cerebellum": 0.2}, "depth_groups": (),
        "radius_mm": (2.0, 15.0), "radius_log": True, "n_anomalies": (1, 8), "n_foci": (1, 1),
        "shape_modes": {"deformed_ellipsoid": 1.0}, "shape_kwargs": _SMOOTH,
        "solid_proba": 0.3, "ring_proba": 0.9, "ring_mm": (1.0, 3.0), "ring_modulation": 0.1,
        "necrosis_proba": 0.8, "necrosis_min_radius_mm": 8.0, "necrosis_frac": (0.3, 0.8),
        "edema_proba": 0.9, "edema_rel": (1.0, 3.0), "edema_mm": (3.0, 12.0), "edema_extra_proba": 0.0,
        "mass_effect_frac": (0.3, 0.6), "infiltrating_proba": 0.0,
    },
    "lymphoma": {
        "target": {"periventricular": 0.6, "Callosum": 0.2, "deep_nuclei": 0.1, "Thal": 0.1}, "depth_groups": (),
        "paint_on": "Brain", "radius_mm": (6.0, 20.0), "n_anomalies": (1, 3), "n_foci": (1, 1),
        "callosal_proba": 0.2,
        "shape_modes": {"deformed_ellipsoid": 1.0},
        "shape_kwargs": {"deformed_ellipsoid": {"max_aspect": 1.6, "deform": 0.2, "irregularity": 0.15}},
        "solid_proba": 1.0, "necrosis_proba": 0.05,
        "edema_proba": 0.7, "edema_mm": (3.0, 10.0), "mass_effect_frac": (0.1, 0.3), "infiltrating_proba": 0.3,
    },
    "meningioma": {
        "target": "dural", "depth_groups": (), "paint_on": ["Brain", "CSF", "Ventricles", "Dura"],
        "radius_mm": (8.0, 25.0), "n_foci": (1, 1),
        "shape_modes": {"deformed_ellipsoid": 1.0}, "shape_kwargs": _SMOOTH,
        "solid_proba": 1.0, "necrosis_proba": 0.1, "necrosis_min_radius_mm": 15.0,
        "calcification_proba": 0.2, "calcification_frac": (0.01, 0.05),
        "edema_proba": 0.4, "edema_mm": (3.0, 10.0), "edema_extra_proba": 1.0,
        "mass_effect_frac": (0.6, 1.0), "infiltrating_proba": 0.0,
    },
    "cystic_nodule": {
        "target": {"Cerebellum": 0.6, "WM_cerebral": 0.4}, "depth_groups": (),
        "radius_mm": (8.0, 22.0), "n_foci": (1, 1),
        "shape_modes": {"deformed_ellipsoid": 1.0}, "shape_kwargs": _SMOOTH,
        "cystic_nodule_proba": 1.0, "ring_proba": 0.3, "ring_mm": (1.0, 2.0), "ring_modulation": 0.1,
        "edema_proba": 0.3, "edema_mm": (2.0, 6.0), "mass_effect_frac": (0.5, 0.9), "infiltrating_proba": 0.0,
    },
    "midline_glioma": {
        "target": "Midline", "depth_groups": (), "paint_on": "Brain",
        "radius_mm": (8.0, 20.0), "n_foci": (1, 1), "shape_modes": {"grf_blob": 1.0},
        "ring_proba": 0.15, "ring_modulation": 0.8, "necrosis_proba": 0.1,
        "edema_proba": 0.2, "edema_mm": (2.0, 5.0), "mass_effect_frac": (0.2, 0.5), "infiltrating_proba": 0.5,
    },
    "posterior_fossa": {
        "target": "near_4th_ventricle", "depth_groups": (), "paint_on": ["Brain", "Ventricles"],
        "radius_mm": (10.0, 25.0), "n_foci": (1, 2),
        "ring_proba": 0.5, "ring_mm": (1.0, 4.0), "ring_modulation": 0.8,
        "necrosis_proba": 0.4, "necrosis_frac": (0.1, 0.3),
        "calcification_proba": 0.3, "calcification_frac": (0.01, 0.05),
        "edema_proba": 0.2, "edema_mm": (2.0, 6.0), "mass_effect_frac": (0.4, 0.8), "infiltrating_proba": 0.1,
    },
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
        "mass_effect_frac": (0.6, 1.0),
        "cyst_anomaly_proba": 0.5,
        "n_anomalies": (1, 5),
        "anomaly_name": "cyst",
    },
}
ALL_TUMORS = ["glioblastoma", "low_grade", "oligodendroglioma", "metastasis", "lymphoma", "meningioma",
              "cystic_nodule", "midline_glioma", "posterior_fossa"]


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
    edema_modulation : relative amplitude of that GRF (irregular edema border; 0 = smooth).
    edema_extra_proba / edema_extra_speed : probability that the edema may also grow in
        the extra tissues (GM, cerebellar GM) and their speeds.
    paint_on : tissues the tumour may be painted on (default: brain minus the deep nuclei).
    n_anomalies : number of anomalies inserted by one call (cyst preset: 1-5).
    edema_labels : host group -> edema label name.
    mass_effect_frac / mass_effect_max_mm : push amplitude A = frac x radius, capped.
    ring_modulation : relative GRF modulation of the ring thickness.
    anomaly_name : name of the layer and of the ``anomaly_groups`` entry.
    """

    def __init__(self, type="tumor", **kwargs):
        if type == "all":
            type = ALL_TUMORS
        if isinstance(type, (list, tuple)):  # one sub-type drawn uniformly at each call
            self.sub = [PushingAnomaly(type=t, **kwargs) for t in type]
            self.type = list(type)
            AnomalyTransform.__init__(self, **{k: v for k, v in kwargs.items()
                                                if k in ("labels_csv", "groups", "groups_file", "label_key",
                                                         "field_spacing_mm", "flush_interpolation", "seed",
                                                         "fixed", "dura_contact_mm", "p", "copy",
                                                         "include", "exclude", "work_spacing_mm",
                                                         "paint_level")})
            return
        if type not in TYPE_PRESETS:
            raise ValueError(f"PushingAnomaly: unknown type {type!r}, expected one of {list(TYPE_PRESETS)} or 'all'")
        self.sub = None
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
        edema_modulation: float = 0.4,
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
        radius_log: bool = False,
        solid_proba: float = 0.0,
        necrosis_min_radius_mm: float = 0.0,
        edema_rel=None,
        callosal_proba: float = 0.0,
        cystic_nodule_proba: float = 0.0,
        nodule_frac=(0.25, 0.45),
        calcification_proba: float = 0.0,
        calcification_frac=(0.02, 0.08),
        cyst_label="Tumor_core",
        calcification_label="Tumor_calcification",
        **kwargs,
    ):
        groups = {**MS_GROUPS, **PUSH_GROUPS, **(kwargs.pop("groups", None) or {})}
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
        self.edema_modulation = edema_modulation
        self.mass_effect_frac, self.mass_effect_max_mm = mass_effect_frac, mass_effect_max_mm
        self.core_v = self.table.value(core_label)
        self.necro_v = self.table.value(necrosis_label)
        self.ring_v = self.table.value(ring_label)
        self.ring_modulation = ring_modulation
        self.anomaly_name = anomaly_name
        self.radius_log, self.solid_proba = radius_log, solid_proba
        self.necrosis_min_radius_mm, self.edema_rel = necrosis_min_radius_mm, edema_rel
        self.callosal_proba = callosal_proba
        self.cystic_nodule_proba, self.nodule_frac = cystic_nodule_proba, nodule_frac
        self.calcification_proba, self.calcification_frac = calcification_proba, calcification_frac
        self.cyst_label, self.calcification_label = cyst_label, calcification_label
        self.cyst_v = self.table.value(cyst_label) if cyst_label in self.table.value_of else None
        self.calc_v = self.table.value(calcification_label) if calcification_label in self.table.value_of else None

    # ------------------------------------------------------------- targets
    def target_mask(self, lab, spacing, spec):
        """Label group, or a site: juxtacortical / periventricular / dural / near_4th_ventricle."""
        T = self.table
        if spec == "juxtacortical":
            return T.mask(lab, "WM_cerebral") & (distance_to_capped(T.mask(lab, "GM"), spacing, 4.0) <= 3.0)
        if spec == "periventricular":
            return T.mask(lab, "WM_cerebral") & (distance_to_capped(T.mask(lab, "Lat_vent"), spacing, 11.0) <= 10.0)
        if spec == "dural":  # extra-cerebral CSF along the dura (meningioma)
            return T.mask(lab, "CSF") & (distance_to_capped(T.mask(lab, "Dura"), spacing, 3.0) <= 2.0)
        if spec == "near_4th_ventricle":
            dom = T.mask(lab, ["Cerebellum", "Infratentorial_WM", "Fourth_ventricle"])
            return dom & (distance_to_capped(T.mask(lab, "Fourth_ventricle"), spacing, 13.0) <= 12.0)
        return T.mask(lab, spec)

    @staticmethod
    def _hi(v):
        return float(v if isinstance(v, (int, float)) else v[1])

    def callosal_centres(self, lab, spacing, center):
        """Butterfly extension: nearest corpus callosum voxel (rel. radius 0.4) and the
        mirror of the centre in the other hemisphere (rel. radius 0.6)."""
        T = self.table
        cc = torch.nonzero(T.mask(lab, "Callosum")).float()
        if len(cc) == 0:
            return []
        c = torch.tensor(center, dtype=torch.float32, device=cc.device)
        sp = torch.tensor(spacing, dtype=torch.float32, device=cc.device)
        p = cc[((cc - c) * sp).norm(dim=1).argmin()]
        names = T.names
        ids_r = [k for k, n in names.items() if n.startswith("R_")]
        ids_l = [k for k, n in names.items() if n.startswith("L_")]
        lr = (torch.nonzero(torch.isin(lab, torch.tensor(ids_l, device=lab.device))).float().mean(0)
              - torch.nonzero(torch.isin(lab, torch.tensor(ids_r, device=lab.device))).float().mean(0)).to(cc.device)
        lr = lr / lr.norm()
        mirror = c - 2 * ((c - p) @ lr) * lr
        clip = lambda q: [int(min(max(round(float(v)), 0), s - 1)) for v, s in zip(q, lab.shape)]
        return [(clip(p), 0.4), (clip(mirror), 0.6)]

    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        if self.sub is not None:
            k = int(torch.randint(len(self.sub), (1,), generator=gen))
            return self.sub[k].generate(state, lab, spacing, gen, params, groups)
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
        spec = self.target
        if isinstance(spec, dict):
            keys = list(spec)
            w = torch.tensor([float(spec[k]) for k in keys])
            spec = keys[int(torch.multinomial(w / w.sum(), 1, generator=gen))]
        params["site"] = str(spec)
        target = self.target_mask(lab.to(dev), spacing, spec)
        if not target.any():
            target = self.table.mask(lab.to(dev), "WM_cerebral")
        R0 = draw_range(self.radius_mm, gen, log=self.radius_log)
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
        cap = self.depth_factor * float(depth.to(target.device)[center]) + 2.0
        R = min(R0, cap)
        params.update({"center_vox": list(center), "radius_drawn_mm": round(R0, 1), "depth_mm": round(float(depth[center]), 1),
                       "radius_mm": round(R, 1)})
        return self._build(state, lab, spacing, gen, params, groups, center, R)

    def _level_layer(self, lesion, fns, R, edema_phi, nodule, brain_spec, speeds, lo, spacing) -> Layer:
        """Layer painted from its level (mm, > 0 inside), evaluated at every full-resolution voxel:
        core = union of the exact shape levels (x R) and of the mural nodule ball, edema = extent -
        geodesic distance (interpolated from the work grid). Kept within one work voxel of the binary
        lesion (what the binary steps removed stays removed); tissues restricted on the
        full-resolution healthy labels."""
        from ..common.shapes import sample_at
        near = F.max_pool3d((lesion != 0).float()[None, None], 3, 1, 1)[0, 0]
        sp = torch.tensor([float(v) for v in spacing])

        def fn(p):
            phi = torch.stack([f(p) for f in fns]).amax(0) * R
            if nodule is not None:
                cn, rn = nodule
                c = torch.tensor(cn, device=p.device, dtype=p.dtype).view(3, *([1] * (p.dim() - 1)))
                d = ((p - c) * sp.to(p.device).view_as(c)).norm(dim=0)
                phi = torch.maximum(phi, rn - d)
            if edema_phi is not None:
                phi = torch.maximum(phi, sample_at(edema_phi, p))
            return torch.where(sample_at(near, p) > 0.5, phi, torch.full_like(phi, -1.0))

        ids = set(self.table.ids(brain_spec)) | {i for g in speeds for i in self.table.ids(g)}
        return Layer(values=lesion.cpu(), offset=tuple(lo), name=self.anomaly_name, level=fn, only_on=sorted(ids))

    def _build(self, state, lab, spacing, gen, params, groups, center, R):
        dev = self.device

        # ---- crop and core shape (in the space of the insertion = final space)
        e_max = self.edema_mm if isinstance(self.edema_mm, (int, float)) else self.edema_mm[1]
        if self.edema_rel is not None:
            e_max = min(e_max, self._hi(self.edema_rel) * R)
        half = [int(round((2.2 * R + 1.5 * e_max + 5) / sp)) for sp in spacing]
        extra_centres = []
        if bernoulli(self.callosal_proba, gen):
            extra_centres = self.callosal_centres(lab, spacing, center)
            params["callosal"] = bool(extra_centres)
        pts = [list(center)] + [list(c) for c, _ in extra_centres]
        lo = [max(0, min(p[a] for p in pts) - half[a]) for a in range(3)]
        hi = [min(lab.shape[a], max(p[a] for p in pts) + half[a] + 1) for a in range(3)]
        box = tuple(slice(l, h) for l, h in zip(lo, hi))
        cshape = tuple(b.stop - b.start for b in box)
        c_loc = [c - l for c, l in zip(center, lo)]
        ex = bool(self.paint_level)
        res = draw_shape(self.shape_modes, cshape, c_loc, R, spacing, gen=gen, device=dev, exact=ex, **self.shape_kwargs)
        level, sinfo = res[:2]
        fns = [res[2]] if ex else []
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
            res = draw_shape(self.shape_modes, cshape, c_k, r, spacing, gen=gen, device=dev, exact=ex, **self.shape_kwargs)
            level = torch.maximum(level, res[0])
            fns += [res[2]] if ex else []
            sat.append(round(r, 1))
        for (c_x, rel) in extra_centres:  # butterfly: corpus callosum + other hemisphere
            ck = [c - l for c, l in zip(c_x, lo)]
            res = draw_shape(self.shape_modes, cshape, ck, rel * R, spacing, gen=gen, device=dev, exact=ex,
                             **self.shape_kwargs)
            level = torch.maximum(level, res[0])
            fns += [res[2]] if ex else []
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
            d = finalize(anchored_velocity(state.grid, state.to_full(center), R, A, push=True), state.grid, w)
            state.add_deformation(d, {"name": "tumor_mass_effect", "A_mm": A, "R_mm": R})

        _, healthy = state.view(box)
        healthy = healthy.to(dev)
        brain = self.table.mask(healthy, self.paint_on)
        core = (level > 0) & brain
        if not core.any():  # degenerate draw: at least a small ball
            core = (level > level.max() - 0.2) & brain
        core = drop_small(core, spacing, 20.0)
        if self.type == "cyst":
            # a cyst is a CSF pocket: the healthy volume gets the pocket (most frequent CSF label under
            # it), also when it looks like a tumour (the anomaly labels are painted on top)
            anomaly = bernoulli(self.cyst_anomaly_proba, gen)
            params["cyst_anomaly"] = anomaly
            csf_ids = torch.tensor(self.table.ids(["CSF", "Ventricles"]), device=dev)
            under = healthy[core & torch.isin(healthy, csf_ids)]
            v = int(torch.mode(under.flatten()).values) if under.numel() else self.table.value("R_CSF")
            pocket = torch.zeros(cshape, dtype=torch.int16, device=dev)
            pocket[core] = v
            state.add_layer(Layer(values=pocket.cpu(), offset=tuple(lo), target="healthy", name="csf_pocket"))
            params["pocket_label"] = self.table.names.get(v, v)
            if not anomaly:  # plain CSF pocket, no anomaly label
                state.add_layer(Layer(values=pocket.cpu(), offset=tuple(lo), name="csf_pocket"))
                params.update({"type": self.type, "volume_vox": int(core.sum())})
                return
        din = inner_distance(core, spacing).to(dev)
        lesion = torch.zeros(cshape, dtype=torch.int16, device=dev)
        lesion[core] = self.core_v
        grf = lambda s: gaussian_random_field(cshape, mm_to_vox(s, spacing), device=dev, generator=gen)[0, 0]

        solid = bernoulli(self.solid_proba, gen)
        cystic = self.cyst_v is not None and bernoulli(self.cystic_nodule_proba, gen)
        nodule = None
        params.update({"solid": solid, "cystic_nodule": cystic})
        if solid:  # homogeneous enhancement of the whole core
            lesion[core] = self.ring_v
        if cystic:  # fluid cyst + enhancing mural nodule on its wall
            lesion[core] = self.cyst_v
            u = torch.randn(3, generator=gen)
            u = u / u.norm()
            rn = max(draw_range(self.nodule_frac, gen) * R, 1.5)
            cn = [c + float(ui) * 0.75 * R / sp for c, ui, sp in zip(c_loc, u, spacing)]
            ax = [(torch.arange(n_, device=dev, dtype=torch.float32) - c) * sp for n_, c, sp in zip(cshape, cn, spacing)]
            zz, yy, xx = torch.meshgrid(*ax, indexing="ij")
            nod = ((zz ** 2 + yy ** 2 + xx ** 2) <= rn ** 2) & brain
            nodule = (cn, rn)
            lesion[nod] = self.ring_v
            core = core | nod
            params["nodule_mm"] = round(rn, 1)
        ring = (not solid) and bernoulli(self.ring_proba, gen)
        if ring:
            # at least one voxel, at most a quarter of the radius (keeps room for the necrosis)
            th = max(min(draw_range(self.ring_mm, gen), 0.25 * R), min(spacing))
            shell = core & (din <= th * (1 + self.ring_modulation * grf(max(R / 3, 2))).clamp(min=0.3))
            lesion[shell] = self.ring_v
            params["ring_mm"] = round(th, 2)
        necro = (not cystic) and R >= self.necrosis_min_radius_mm and bernoulli(self.necrosis_proba, gen)
        if necro:
            # granular: central bias (weight w) + fine GRF (blobs ~ necrosis_blob x R, >= 1 voxel)
            # + half a coarser GRF (3x), thresholded to keep ``frac`` of the inside of the core
            # thresholded to keep ``frac`` of the inside of the core
            frac = draw_range(self.necrosis_frac, gen)
            blob = max(draw_range(self.necrosis_blob, gen) * R, 1.0 * min(spacing))
            wc = draw_range((0.0, 0.8), gen)
            if solid:  # necrosis of a solid tumour: keep an enhancing rim of >= 1 voxel
                inside = core & (din > max(min(spacing), 1.0))
            else:
                inside = core & (lesion != self.ring_v)
            if inside.any():
                field = wc * din / (din.max() + 1e-6) * 2 + grf(blob) + 0.5 * grf(3 * blob)
                vals = field[inside]
                thr = float(torch.quantile(vals.float()[:2000000], 1 - frac))
                lesion[inside & (field > thr)] = self.necro_v
            params.update({"necrosis_frac": round(frac, 2), "necrosis_blob_mm": round(blob, 1),
                           "necrosis_central_w": round(wc, 2)})
        calc = self.calc_v is not None and bernoulli(self.calcification_proba, gen)
        if calc:  # punctate calcifications inside the tumour (voxel-size spots)
            cf = draw_range(self.calcification_frac, gen)
            g = grf(max(0.7, 0.7 * min(spacing)))
            inside = core & (lesion != self.cyst_v) if cystic else core
            vals = g[inside]
            if vals.numel() > 10:
                thr = float(torch.quantile(vals.float()[:2000000], 1 - cf))
                lesion[inside & (g > thr)] = self.calc_v
            params["calcification_frac"] = round(cf, 3)
        params.update({"ring": ring, "necrosis": necro, "calcification": calc})

        # ---- edema, extent scaled by the tissue speed of the (deformed) host
        site = params.get("site", str(self.target))
        labels_hosts: Dict[int, List[str]] = {int(v): [site] for v in lesion.unique().tolist() if v != 0}
        edema_phi, speeds_used, brain_spec = None, {}, self.paint_on
        if bernoulli(self.edema_proba, gen):
            if self.edema_rel is not None:
                ext = min(draw_range(self.edema_rel, gen) * R, self._hi(self.edema_mm))
            else:
                ext = draw_range(self.edema_mm, gen)
            ext *= 1.5 if infiltrating else 1.0
            speed = torch.zeros(cshape, device=dev)
            extra = bernoulli(self.edema_extra_proba, gen)
            params["edema_extra"] = extra
            speeds = {**self.edema_speed, **(self.edema_extra_speed if extra else {})}
            for g_name, sp_v in speeds.items():
                speed[self.table.mask(healthy, g_name)] = sp_v
            # geodesic growth from the core through the edema tissues (connected)
            spd = speed.clone()
            spd[core] = 1.0
            mod = (1 + self.edema_modulation * grf(8.0)).clamp(min=0.3)
            gd = geodesic_distance(core, spd, spacing, max_mm=ext * 1.5)
            edema = (~core) & (speed > 0) & (gd < ext * mod)
            edema = connected_to(edema, core)
            # extent - geodesic distance (mm); one voxel below 0 outside the edema tissues (the tissues
            # are then restricted on the full-resolution labels)
            edema_phi = torch.where(speed > 0, (ext * mod - gd).clamp(min=-ext), torch.full_like(gd, -min(spacing)))
            speeds_used = speeds
            for g_name, e_name in self.edema_labels.items():
                m = edema & self.table.mask(healthy, g_name)
                if not m.any():
                    continue
                v = self.table.value(e_name)
                lesion[m] = v
                labels_hosts.setdefault(v, [])
                if g_name not in labels_hosts[v]:
                    labels_hosts[v].append(g_name)
            params["edema_mm"] = round(ext, 1)
        if self.paint_level:
            state.add_layer(self._level_layer(lesion, fns, R, edema_phi, nodule, brain_spec, speeds_used, lo, spacing))
        else:
            state.add_layer(Layer(values=lesion.cpu(), offset=tuple(lo), name=self.anomaly_name))
        params["volume_vox"] = int((lesion > 0).sum())
        params["type"] = self.type
        groups.append({"type": self.anomaly_name, "subtype": self.type,
                       "labels": {int(k): v for k, v in labels_hosts.items()}})
