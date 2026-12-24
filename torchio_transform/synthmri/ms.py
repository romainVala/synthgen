"""MSLesions: multiple sclerosis-like lesions (replaces MSTransform).

N lesions, each placed in a *site* drawn from a mixture:

* ``periventricular`` : cerebral WM within ``periv_mm`` of the lateral ventricles,
  ovoid elongated along the ventricle normal (Dawson's fingers);
* ``callosal``        : corpus callosum, also elongated along the ventricle normal;
* ``deep_wm``         : cerebral WM away from the ventricles and the cortex;
* ``juxtacortical``   : cerebral WM within ``juxta_mm`` of the GM (may touch the GM);
* ``infratentorial``  : brainstem / cerebellar peduncles / hindbrain WM;
* ``cortical``        : cortical GM (small);
* ``random``          : anywhere in WM / cortical GM / cerebellum (no deep nuclei), uniform
  over voxels, no orientation — sub-type ``random`` adds spatial variability.

Shapes: the two primitives of :mod:`common.shapes` (deformed ellipsoid / gated
GRF), except the Dawson lesions which are oriented deformed ellipsoids. One
label (all MS lesions share one intensity); the host tissues go into
``anomaly_groups``. No deformation of the healthy tissue.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from ..common.anomaly import AnomalyTransform, dispatch_generate, preset_init, draw_int, draw_range
from ..common.deferred import Layer
from ..common.fields import distance_to_capped, gaussian_blur, mm_to_vox
from ..common.shapes import (_rand, _warp_crop, draw_shape, ellipsoid_level, grid_points, random_rotation_matrix,
                             warped_ellipsoid_fn)
from ..common.fields import gaussian_random_field

MS_GROUPS = {
    "Callosum": {"names": ["*corpus_callosum*"]},
    "WM_cerebral": {"names": ["?_WM", "*corpus_callosum*", "*optic_radiation*", "*anterior_commissure*"]},
    "Infratentorial_WM": {"names": ["*pons*", "*pontine*", "*medulla*", "*midbrain*", "*cerebellar_peduncle*",
                                    "*white_matter_of_hindbrain*", "*cerebral_peduncle*"]},
    "Lat_vent": {"names": ["*lateral_ventricle*"]},
}
HOST_GROUPS = ("WM", "GM", "Cereb", "Thal", "deep_nuclei", "MTL")
RANDOM_TISSUES = ["WM", "GM", "Cereb"]  # all MS target tissues (never the deep grey nuclei)
DEFAULT_SITES = {"periventricular": 0.3, "deep_wm": 0.25, "juxtacortical": 0.2, "callosal": 0.1,
                 "infratentorial": 0.15, "cortical": 0.0}


def frame_from_axis(n: torch.Tensor, gen=None) -> torch.Tensor:
    """Rotation whose first row is the unit vector ``n`` (random roll about it)."""
    n = n / (n.norm() + 1e-8)
    a = torch.randn(3, generator=gen)
    t1 = a - (a @ n) * n
    t1 = t1 / (t1.norm() + 1e-8)
    t2 = torch.linalg.cross(n, t1)
    return torch.stack([n, t1, t2])


class MSLesions(AnomalyTransform):
    """
    Parameters (ranges [min, max] drawn at each call)
    ----------
    n_lesions : number of lesions.
    radius_mm : lesion radius, drawn log-uniform (many small, few large).
    sites : site name -> weight (see module doc).
    periv_mm / juxta_mm / deep_margin_mm : site definitions (distances).
    dawson_aspect : long / short axis of the periventricular and callosal ovoids.
    dawson_proba : fraction of periventricular / callosal lesions drawn as Dawson ovoids
        (the others use ``shape_modes``).
    shape_modes / shape_kwargs : primitives for the other lesions.
    lesion_label : output label name (one intensity for all MS lesions).
    """

    TYPE_PRESETS = {
        "classic": {},
        "periventricular": {"sites": {"periventricular": 0.7, "callosal": 0.3}, "dawson_proba": 1.0,
                            "n_lesions": (5, 20), "radius_mm": (1.5, 6.0)},
        "juxtacortical_infratentorial": {"sites": {"juxtacortical": 0.5, "infratentorial": 0.4, "cortical": 0.1},
                                         "n_lesions": (5, 15)},
        "tumefactive": {"sites": {"deep_wm": 0.5, "periventricular": 0.5}, "n_lesions": (1, 3),
                        "radius_mm": (8.0, 20.0), "dawson_proba": 0.0,
                        "shape_modes": {"grf_blob": 0.6, "deformed_ellipsoid": 0.4}},
        "random": {"sites": {"random": 1.0}, "n_lesions": (5, 40), "radius_mm": (1.0, 6.0),
                   "dawson_proba": 0.0},
    }
    ALL_TYPES = ["classic", "periventricular", "juxtacortical_infratentorial", "tumefactive", "random"]

    def __init__(self, type="classic", **kwargs):
        preset_init(self, MSLesions, type, kwargs)

    def _init(
        self,
        n_lesions=(3, 20),
        radius_mm=(1.0, 6.0),
        sites: Optional[Dict[str, float]] = None,
        periv_mm: float = 10.0,
        juxta_mm: float = 3.0,
        deep_margin_mm: float = 5.0,
        dawson_aspect=(1.5, 3.0),
        dawson_proba: float = 0.7,
        shape_modes: Optional[Dict[str, float]] = None,
        shape_kwargs: Optional[Dict] = None,
        lesion_label: str = "Lesion_MS_WM",
        groups: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(groups={**MS_GROUPS, **(groups or {})}, **kwargs)
        self.n_lesions, self.radius_mm = n_lesions, radius_mm
        self.sites = sites or DEFAULT_SITES
        self.periv_mm, self.juxta_mm, self.deep_margin_mm = periv_mm, juxta_mm, deep_margin_mm
        self.dawson_aspect, self.dawson_proba = dawson_aspect, dawson_proba
        self.shape_modes = shape_modes or {"deformed_ellipsoid": 0.6, "grf_blob": 0.4}
        self.shape_kwargs = shape_kwargs or {"grf_blob": {"n_foci": (1, 2)}}
        self.lesion_v = self.table.value(lesion_label)

    def site_masks(self, lab, spacing):
        T = self.table
        lab = lab.to(self.device)
        wm = T.mask(lab, "WM_cerebral")
        gm = T.mask(lab, "GM")
        dv = distance_to_capped(T.mask(lab, "Lat_vent"), spacing, max(self.periv_mm, 15.0))
        dg = distance_to_capped(gm, spacing, max(self.juxta_mm, self.deep_margin_mm) + 1)
        masks = {
            "periventricular": wm & (dv <= self.periv_mm),
            "callosal": T.mask(lab, "Callosum"),
            "deep_wm": wm & (dv > self.periv_mm) & (dg > self.deep_margin_mm),
            "juxtacortical": wm & (dg <= self.juxta_mm),
            "infratentorial": T.mask(lab, "Infratentorial_WM"),
            "cortical": gm & (distance_to_capped(wm, spacing, 2.0) > 1.0),
            "random": T.mask(lab, RANDOM_TISSUES),
        }
        return masks, dv

    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        if dispatch_generate(self, state, lab, spacing, gen, params, groups):
            return
        params.setdefault("type", self.type)
        dev = self.device
        T = self.table
        masks, dv = self.site_masks(lab, spacing)
        names = [s for s, w in self.sites.items() if w > 0 and masks[s].any()]
        w = torch.tensor([float(self.sites[s]) for s in names])
        # ventricle normal field (outward), smoothed, for the Dawson orientation
        gdv = torch.stack(torch.gradient(gaussian_blur(dv.clamp(max=15)[None, None].float(),
                                                       mm_to_vox(2.0, spacing))[0, 0],
                                         spacing=tuple(spacing)))
        allowed_all = T.mask(lab, ["WM", "GM", "Cereb", "Thal", "deep_nuclei", "MTL"])
        n = draw_int(self.n_lesions, gen)
        lesions, hosts = [], set()
        lo_r, hi_r = (self.radius_mm, self.radius_mm) if isinstance(self.radius_mm, (int, float)) else self.radius_mm
        for i in range(n):
            site = names[int(torch.multinomial(w / w.sum(), 1, generator=gen))]
            center = self.pick_point(masks[site], gen)
            R = draw_range((lo_r, hi_r), gen, log=True)
            half = [int(math.ceil((3.5 * R + 3) / sp)) for sp in spacing]
            box, lo = self.crop_box(center, half, lab.shape)
            cshape = tuple(b.stop - b.start for b in box)
            c_loc = [c - l for c, l in zip(center, lo)]
            info = {"site": site, "radius_mm": round(R, 2), "center_vox": list(center)}
            if site in ("periventricular", "callosal") and float(torch.rand(1, generator=gen)) < self.dawson_proba:
                nrm = gdv[(slice(None),) + tuple(center)].cpu()
                if nrm.norm() < 1e-6:
                    nrm = torch.randn(3, generator=gen)
                a = draw_range(self.dawson_aspect, gen)
                radii = (R * a ** (2 / 3), R / a ** (1 / 3), R / a ** (1 / 3))  # same volume as the sphere R
                rot = frame_from_axis(nrm, gen)
                level = ellipsoid_level(cshape, c_loc, radii, spacing, rot, dev)
                disp = gaussian_random_field(cshape, mm_to_vox(max(R / 2, 1.0), spacing), n_channels=3,
                                             device=dev, generator=gen)[0]
                disp = disp * 0.2 * R / torch.tensor(spacing, device=dev).view(3, 1, 1, 1)
                if self.paint_level:
                    level_fn = warped_ellipsoid_fn(c_loc, radii, spacing, rot, disp)
                    level = level_fn(grid_points(cshape, dev))
                else:
                    level = _warp_crop(level, disp)
                info.update({"shape": "dawson", "aspect": round(a, 2)})
            else:
                res = draw_shape(self.shape_modes, cshape, c_loc, R, spacing, gen=gen, device=dev,
                                 exact=self.paint_level, **self.shape_kwargs)
                level, sinfo = res[:2]
                level_fn = res[2] if self.paint_level else None
                info["shape"] = sinfo["shape"]
            _, healthy = state.view(box)
            healthy = healthy.to(dev)
            if site in ("juxtacortical", "cortical"):
                allowed_spec = ["WM", "GM"]
            elif site == "infratentorial":
                allowed_spec = ["WM", "Cereb"]
            elif site == "random":
                allowed_spec = RANDOM_TISSUES
            else:
                allowed_spec = "WM"
            allowed = T.mask(healthy, allowed_spec)
            m = (level > 0) & allowed
            if not m.any():
                m[tuple(c_loc)] = bool(allowed[tuple(c_loc)])
            vals = torch.zeros(cshape, dtype=torch.int16, device=dev)
            if self.paint_level:  # extent = exact zero level at full resolution, tissues at full resolution
                vals[level * R > -max(spacing)] = self.lesion_v  # labels also just around (argmax support)
                vals[tuple(c_loc)] = self.lesion_v
                state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name=f"ms_{i}", level=level_fn,
                                      only_on=T.ids(allowed_spec)))
            else:
                vals[m] = self.lesion_v
                state.add_layer(Layer(values=vals.cpu(), offset=tuple(lo), name=f"ms_{i}"))
            for g_name in HOST_GROUPS:
                if (m & T.mask(healthy, g_name)).any():
                    hosts.add(g_name)
            info["volume_vox"] = int(m.sum())
            lesions.append(info)
        params.update({"n_lesions": n, "lesions": lesions,
                       "sites_count": {s: sum(l["site"] == s for l in lesions) for s in names}})
        groups.append({"type": "ms", "labels": {self.lesion_v: sorted(hosts)}})
