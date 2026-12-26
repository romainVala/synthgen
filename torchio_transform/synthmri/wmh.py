"""WMHyperintensities: white matter hyperintensities of vascular origin (leukoaraiosis),
driven by a Fazekas grade (tract + global modes of Pathology-Randomizer).

Two components, both with the MS label (one "anomaly" class for detection):

* periventricular (Fazekas PV): 0 none / thin caps, 1 caps or pencil-thin rim,
  2 smooth halo, 3 irregular confluent rim extending into the deep WM;
* deep (Fazekas D): 1 punctate foci, 2 beginning confluence, 3 large confluent areas.

Built with :class:`PeriventricularLesions` and :class:`MSLesions` (deep WM site)
with grade-dependent parameters, in the same deferred state.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..common.anomaly import AnomalyTransform, dispatch_generate, preset_init, draw_int
from .ms import MS_GROUPS, MSLesions
from .periventricular import PV_GROUPS, PeriventricularLesions

PV_BY_GRADE = {
    0: {"modes": {"caps": 1.0}, "cap_mm": (1.0, 3.0), "n_caps": (0, 2), "cap_keep": (0.3, 0.7)},
    1: {"modes": {"caps": 0.5, "rim": 0.5}, "rim_mm": (1.0, 2.0), "rim_coverage": (0.3, 0.6),
        "cap_mm": (2.0, 5.0), "n_caps": (1, 4)},
    2: {"modes": {"rim": 1.0}, "rim_mm": (2.5, 5.0), "rim_mod": (0.2, 0.5), "rim_coverage": (0.5, 0.85)},
    3: {"modes": {"confluent": 1.0}, "confluent_mm": (5.0, 9.0), "confluent_coverage": (0.6, 0.9)},
}
DEEP_BY_GRADE = {
    0: None,
    1: {"n_lesions": (3, 15), "radius_mm": (1.0, 2.5)},
    2: {"n_lesions": (10, 30), "radius_mm": (2.0, 5.0)},
    3: {"n_lesions": (15, 30), "radius_mm": (3.0, 7.0),
        "shape_modes": {"grf_blob": 1.0}, "shape_kwargs": {"grf_blob": {"n_foci": (2, 3)}}},
}


class WMHyperintensities(AnomalyTransform):
    """
    Parameters
    ----------
    fazekas_pv / fazekas_deep : grades (int or [min, max]); ``fazekas_deep`` = None
        draws it within +-1 of the periventricular grade.
    pv_by_grade / deep_by_grade : parameter overrides per grade.
    lesion_label : output label (default the MS label).
    """

    TYPE_PRESETS = {
        "mixed": {},
        "fazekas1": {"fazekas_pv": 1, "fazekas_deep": (0, 1)},
        "fazekas2": {"fazekas_pv": 2, "fazekas_deep": (1, 2)},
        "fazekas3": {"fazekas_pv": 3, "fazekas_deep": (2, 3)},
    }
    ALL_TYPES = ["fazekas1", "fazekas2", "fazekas3"]

    def __init__(self, type="mixed", **kwargs):
        preset_init(self, WMHyperintensities, type, kwargs)

    def _init(self, fazekas_pv=(1, 3), fazekas_deep=None, pv_by_grade: Optional[Dict] = None,
                 deep_by_grade: Optional[Dict] = None, lesion_label: str = "Lesion_MS_WM",
                 groups: Optional[Dict] = None, **kwargs):
        super().__init__(groups={**MS_GROUPS, **PV_GROUPS, **(groups or {})}, **kwargs)
        self.fazekas_pv, self.fazekas_deep = fazekas_pv, fazekas_deep
        self.pv_by_grade = {**PV_BY_GRADE, **{int(k): v for k, v in (pv_by_grade or {}).items()}}
        self.deep_by_grade = {**DEEP_BY_GRADE, **{int(k): v for k, v in (deep_by_grade or {}).items()}}
        self.lesion_label = lesion_label
        self._common = {"labels_csv": self.labels_csv, "lesion_label": lesion_label, "paint_level": self.paint_level}

    def generate(self, state, lab, spacing, gen, params: Dict, groups: List[Dict]):
        if dispatch_generate(self, state, lab, spacing, gen, params, groups):
            return
        params.setdefault("type", self.type)
        g_pv = draw_int(self.fazekas_pv, gen)
        if self.fazekas_deep is None:
            g_d = min(3, max(0, g_pv + int(draw_int((-1, 1), gen))))
        else:
            g_d = draw_int(self.fazekas_deep, gen)
        params.update({"fazekas": f"PV{g_pv}/D{g_d}"})
        sub_groups: List[Dict] = []
        kw = dict(self.pv_by_grade[g_pv])
        pv = PeriventricularLesions(n_patterns=1, **self._common, **kw)
        p_pv: Dict = {}
        pv.generate(state, lab, spacing, gen, p_pv, sub_groups)
        params["periventricular"] = p_pv
        if self.deep_by_grade.get(g_d):
            deep = MSLesions(sites={"deep_wm": 1.0}, **self._common, **self.deep_by_grade[g_d])
            p_d: Dict = {}
            deep.generate(state, lab, spacing, gen, p_d, sub_groups)
            params["deep"] = {"n_lesions": p_d["n_lesions"],
                              "volume_vox": sum(l["volume_vox"] for l in p_d["lesions"])}
        hosts = sorted({h for g in sub_groups for v in g["labels"].values() for h in v})
        v = self.table.value(self.lesion_label)
        groups.append({"type": "wmh", "fazekas": params["fazekas"], "labels": {v: hosts}})
