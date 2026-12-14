"""Connected components of tissue groups (topology metrics of the generated label maps).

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
