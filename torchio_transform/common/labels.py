"""Label helpers: masks defined by contact, sub-label filling."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _bbox(mask: np.ndarray, margin: Sequence[int]):
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return None
    return tuple(slice(max(0, int(i.min()) - m), min(s, int(i.max()) + 1 + m))
                 for i, m, s in zip(idx, margin, mask.shape))


def mask_of(labels: torch.Tensor, ids: Sequence[int]) -> torch.Tensor:
    """Boolean mask of the voxels whose label is in ``ids``.

    Look-up table indexed by the labels, by slabs: ``torch.isin`` broadcasts
    (voxels x ids) and needs tens of GB on a 0.25 mm volume.
    """
    ids = [int(i) for i in ids]
    out = torch.zeros(labels.shape, dtype=torch.bool, device=labels.device)
    if not ids or labels.numel() == 0:
        return out
    lo = int(labels.min())
    hi = max(int(labels.max()), max(ids))
    lut = torch.zeros(hi - min(lo, 0) + 1, dtype=torch.bool, device=labels.device)
    off = -min(lo, 0)
    keep = [i + off for i in ids if 0 <= i + off < lut.numel()]
    lut[torch.as_tensor(keep, dtype=torch.long, device=labels.device)] = True
    step = max(1, int(2 ** 26 // max(1, labels[0].numel()))) if labels.dim() >= 1 else 1
    for z in range(0, labels.shape[0], step):
        out[z:z + step] = lut[labels[z:z + step].long() + off]
    return out


def near_contact(
    labels: torch.Tensor,
    target_ids: Sequence[int],
    contact_ids: Sequence[int],
    distance_mm: float,
    spacing: Sequence[float],
) -> torch.Tensor:
    """Voxels of ``target_ids`` lying within ``distance_mm`` of ``contact_ids``.

    Example: the dura attached to the skull = ``near_contact(lab, dura, skull, 5)``
    (skull dilated by 5 mm intersected with the dura). The distance map is
    computed on the bounding box of the target only, so it stays cheap at 0.25 mm.
    """
    from scipy.ndimage import distance_transform_edt

    lab = labels.cpu().numpy()
    target = np.isin(lab, list(target_ids))
    margin = [int(np.ceil(distance_mm / s)) + 1 for s in spacing]
    box = _bbox(target, margin)
    out = np.zeros_like(target)
    if box is None:
        return torch.from_numpy(out)
    contact = np.isin(lab[box], list(contact_ids))
    if contact.any():
        dist = distance_transform_edt(~contact, sampling=tuple(float(s) for s in spacing))
        out[box] = target[box] & (dist <= distance_mm)
    return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# label groups defined by rules on the label names
# ---------------------------------------------------------------------------
import fnmatch
import json
from typing import Dict, List, Optional, Union

GroupSpec = Union[str, int, List, Dict]

#: default groups, valid for the RL_All label tables (Allen-based subjects)
DEFAULT_GROUPS: Dict[str, GroupSpec] = {
    "background": {"names": ["background"]},
    "Head": {"region": ["Head"]},
    "Skull": {"region": ["Skull"]},
    "Dura": {"names": ["R_Dura", "L_Dura"]},
    "Ventricles": {"region": ["CSF"], "names": ["*ventricle*", "*aqueduct*"]},
    "Vent12": {"names": ["*lateral_ventricle*"]},
    "CSF": {"minus": [{"region": ["CSF"]}, "Ventricles", "Dura"]},
    "WM": {"region": ["WM"]},
    "GM": {"region": ["GM"]},
    "Cereb": {"region": ["Cereb", "Cereb_nu"]},
    "Thal": {"region": ["Thal"]},
    "deep_nuclei": {"region": ["Caud", "Put", "Pal", "Stri", "Claus", "ACC", "RU", "SN", "STN"]},
    "MTL": {"region": ["Hippo", "Amyg"]},
    "Brain": {"union": ["WM", "GM", "Cereb", "Thal", "deep_nuclei", "MTL"]},
    "Intracranial": {"union": ["Brain", "CSF", "Ventricles", "Dura"]},
    "Lesion": {"region": ["Lesion"]},
}


class LabelTable:
    """Label values, names and tissue regions, plus named groups.

    Groups are rules on the names, so a new label joins the right groups as
    soon as its name follows the convention:

    * ``{"names": ["*lateral_ventricle*"]}``  glob patterns on the label name;
    * ``{"region": ["WM"]}``                   tissueRegion_Name of the table;
    * ``{"union": [...]}`` / ``{"minus": [first, *removed]}``;
    * a string: a group name, a label name or a tissue region; an int: a value;
    * several keys in one dict are intersected (``region`` + ``names``).

    A ``_L`` / ``_R`` suffix on any group name keeps the left / right labels
    (names starting with ``L_`` / ``R_``).
    """

    def __init__(self, csv_path: str, groups: Optional[Dict[str, GroupSpec]] = None,
                 groups_file: Optional[str] = None, region_col: str = "tissueRegion_Name"):
        import pandas as pd

        tab = pd.read_csv(csv_path)
        self.names: Dict[int, str] = {int(k): str(v) for k, v in zip(tab["label"], tab["Name"])}
        self.region: Dict[int, str] = ({int(k): str(v) for k, v in zip(tab["label"], tab[region_col])}
                                       if region_col in tab else {k: "" for k in self.names})
        self.value_of = {v: k for k, v in self.names.items()}
        self.groups = dict(DEFAULT_GROUPS)
        if groups_file:
            with open(groups_file) as f:
                self.groups.update(json.load(f))
        if groups:
            self.groups.update(groups)

    def ids(self, spec: GroupSpec) -> List[int]:
        return sorted(self._resolve(spec, depth=0))

    def _resolve(self, spec: GroupSpec, depth: int) -> set:
        if depth > 20:
            raise ValueError(f"label group recursion too deep at {spec}")
        if isinstance(spec, (int, np.integer)):
            return {int(spec)}
        if isinstance(spec, (list, tuple)):
            out = set()
            for s in spec:
                out |= self._resolve(s, depth + 1)
            return out
        if isinstance(spec, str):
            side = None
            base = spec
            if spec[-2:] in ("_L", "_R") and spec[:-2] in self.groups:
                base, side = spec[:-2], spec[-1]
            if base in self.groups:
                out = self._resolve(self.groups[base], depth + 1)
            elif base in self.value_of:
                out = {self.value_of[base]}
            elif base in set(self.region.values()):
                out = {k for k, r in self.region.items() if r == base}
            else:
                raise KeyError(f"unknown label group / name / region: {spec}")
            if side is not None:
                out = {k for k in out if self.names[k].startswith(side + "_")}
            return out
        if isinstance(spec, dict):
            sets = []
            if "names" in spec:
                pats = spec["names"]
                sets.append({k for k, n in self.names.items() if any(fnmatch.fnmatch(n, p) for p in pats)})
            if "region" in spec:
                sets.append({k for k, r in self.region.items() if r in spec["region"]})
            if "union" in spec:
                sets.append(self._resolve(list(spec["union"]), depth + 1))
            if "minus" in spec:
                first, *rest = spec["minus"]
                s = self._resolve(first, depth + 1)
                for r in rest:
                    s -= self._resolve(r, depth + 1)
                sets.append(s)
            if "values" in spec:
                sets.append({int(v) for v in spec["values"]})
            if not sets:
                raise ValueError(f"empty group spec {spec}")
            out = sets[0]
            for s in sets[1:]:
                out &= s
            return out
        raise TypeError(f"bad group spec {spec!r}")

    def mask(self, labels: torch.Tensor, spec: GroupSpec) -> torch.Tensor:
        return mask_of(labels, self.ids(spec))

    def value(self, name_or_value: Union[str, int]) -> int:
        if isinstance(name_or_value, (int, np.integer)):
            return int(name_or_value)
        return self.value_of[name_or_value]
