"""Connected components of tissue groups (topology metrics of the generated label maps), and
volumetry of the anomalies against the healthy tissues (:func:`anomaly_overlap`).

A deformation that is a diffeomorphism keeps the number of connected components of
every tissue; a tear (folding field, nearest-neighbour aliasing, label edits such as the
"GM eaten" of the tumours) creates islands. Counted at the tissue level (groups of the
label table, e.g. ``GM`` = every label whose tissueRegion_Name is GM), 26-connectivity.

Cost (SujAllen, scipy.ndimage.label, one CPU core): one group on the whole volume
~6 s at 0.25 mm (788x932x756), ~0.5 s at 0.5 mm; every label of the table, each in its
bounding box, ~15 s at 0.25 mm and ~1.3 s at 0.5 mm.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

_ST26 = np.ones((3, 3, 3), bool)


def components(mask: np.ndarray, voxel_mm3: float) -> Dict[str, float]:
    """Number of 26-connected components of ``mask``, and the volume outside the largest one."""
    from scipy import ndimage as ndi
    if not mask.any():
        return {"n": 0, "islands_mm3": 0.0, "n_islands_le_1mm3": 0}
    cc, n = ndi.label(mask, structure=_ST26)
    sizes = np.bincount(cc.ravel())[1:]
    rest = int(sizes.sum() - sizes.max())
    return {"n": int(n), "islands_mm3": round(rest * voxel_mm3, 3),
            "n_islands_le_1mm3": int((sizes[sizes < sizes.max()] * voxel_mm3 <= 1.0).sum())}


def group_components(label: torch.Tensor, spacing: Sequence[float], groups: Sequence[str],
                     labels_csv: Optional[str]) -> Dict[str, Dict[str, float]]:
    """:func:`components` of each tissue group of the label table, ``{group: {...}}``."""
    if not groups or not labels_csv:
        return {}
    from torchio_transform.common.labels import LabelTable, mask_of
    table = LabelTable(labels_csv)
    lab = label[0] if label.dim() == 4 else label
    vox = float(np.prod(spacing))
    out = {}
    for g in groups:
        ids = table.ids(g)
        if not ids:
            continue
        out[g] = components(mask_of(lab, ids).cpu().numpy(), vox)
    return out


def anomaly_overlap(label: torch.Tensor, healthy: torch.Tensor, anomaly_groups: Sequence[Dict],
                    spacing: Sequence[float], labels_csv: Optional[str], slab: int = 32,
                    min_component_mm3: float = 1.0) -> Dict[str, Dict]:
    """Volumetry of the anomalies against the healthy tissues under them (tissueRegion of the table).

    For the union of all the anomaly labels (``total``) and for each anomaly subtype:

    * ``volume_mm3``; ``n_components``: 26-connected components of all its sub-labels together of at
      least ``min_component_mm3``, ``n_small_components``: the smaller ones (``small_mm3`` in all);
    * ``in_tissue``: share of the anomaly volume lying on each healthy tissue (deformed healthy volume);
    * ``tissue_hit``: for each tissue touched, share of its healthy volume covered by the anomaly.
    """
    if not anomaly_groups or not labels_csv:
        return {}
    from torchio_transform.common.labels import LabelTable, mask_of
    table = LabelTable(labels_csv)
    lab = label[0] if label.dim() == 4 else label
    hl = healthy[0] if healthy.dim() == 4 else healthy
    vox = float(np.prod(spacing))
    regions = sorted(set(table.region.values()) | {"unknown"})
    hi = max(int(hl.max()), max(table.region)) + 1
    lut = torch.full((hi,), regions.index("unknown"), dtype=torch.long)
    for v, r in table.region.items():
        if v >= 0:
            lut[v] = regions.index(r)
    lut = lut.to(hl.device)
    nreg = len(regions)
    tissue_tot = torch.zeros(nreg, dtype=torch.long)
    for z in range(0, hl.shape[0], slab):
        tissue_tot += torch.bincount(lut[hl[z:z + slab].long().clamp(min=0)].flatten(), minlength=nreg).cpu()
    by_type: Dict[str, set] = {}
    for g in anomaly_groups:
        name = str(g.get("subtype", g.get("type")))
        by_type.setdefault(name, set()).update(int(v) for v in g.get("labels", {}))
    sets = {"total": set().union(*by_type.values())}
    if len(by_type) > 1:
        sets.update(by_type)
    else:
        sets["total"] = next(iter(by_type.values()))
    out: Dict[str, Dict] = {}
    for name, ids in sets.items():
        mask = mask_of(lab, sorted(ids))
        n = int(mask.sum())
        if n == 0:
            out[name] = {"volume_mm3": 0.0, "n_components": 0, "n_small_components": 0, "small_mm3": 0.0}
            continue
        cnt = torch.bincount(lut[hl[mask].long().clamp(min=0)], minlength=nreg).cpu()
        m = mask.cpu().numpy()
        idx = [np.nonzero(m.any(axis=tuple(j for j in range(3) if j != a)))[0] for a in range(3)]
        box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
        from scipy import ndimage as ndi
        sizes = np.bincount(ndi.label(m[box], structure=_ST26)[0].ravel())[1:] * vox
        small = sizes < min_component_mm3
        out[name] = {
            "volume_mm3": round(n * vox, 3), "n_components": int((~small).sum()),
            "n_small_components": int(small.sum()), "small_mm3": round(float(sizes[small].sum()), 3),
            "in_tissue": {regions[i]: round(int(c) / n, 4) for i, c in enumerate(cnt) if c > 0},
            "tissue_hit": {regions[i]: round(int(c) / int(tissue_tot[i]), 5) for i, c in enumerate(cnt)
                           if c > 0 and tissue_tot[i] > 0},
        }
    if len(by_type) == 1:
        out["total"]["subtype"] = next(iter(by_type))
    return out
