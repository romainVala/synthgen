"""Small synthetic head phantom built on the RL_All label table, for tests without data.

Nested ellipsoids: head > skull > dura > CSF > cortex (GM) > WM, with lateral ventricles,
thalami and a cerebellum. Left / right labels by hemisphere (first axis).
"""
from __future__ import annotations

from pathlib import Path

import torch

LABELS_CSV = str(Path(__file__).resolve().parents[1] / "labels" / "RL_All_label_remap.csv")

# (right, left) label values in RL_All_label_remap.csv
HEAD = (15, 16)        # FAT_SKIN
SKULL = (329, 330)
DURA = (7, 8)
CSF = (1, 2)
VENTRICLE = (195, 196)  # body of lateral ventricle
THAL = (253, 254)
CEREB = (215, 216)      # Lobules I-II
WM = (153, 154)         # R_WM / L_WM
CALLOSUM = (157, 158)
PONS = (171, 172)
FOURTH_VENTRICLE = (207, 208)
GM = (47, 48)           # angular gyrus


def make_phantom(shape=(80, 88, 80), spacing=1.0):
    """Label map (1, I, J, K) int16 and affine (4, 4) of a synthetic head."""
    gm, wm = GM, WM
    i, j, k = torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing="ij")
    c = [(n - 1) / 2 for n in shape]
    x, y, z = (i - c[0]) * spacing, (j - c[1]) * spacing, (k - c[2]) * spacing
    half = [n * spacing / 2 for n in shape]

    def ell(rx, ry, rz, cx=0.0, cy=0.0, cz=0.0):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 <= 1

    lab = torch.zeros(shape, dtype=torch.int16)
    right = x >= 0

    def paint(mask, pair):
        lab[mask & right] = pair[0]
        lab[mask & ~right] = pair[1]

    r = [0.95 * h for h in half]
    for f, pair in ((1.0, HEAD), (0.92, SKULL), (0.86, DURA), (0.83, CSF), (0.79, gm), (0.66, wm)):
        paint(ell(r[0] * f, r[1] * f, r[2] * f), pair)
    paint(ell(0.25 * r[0], 0.3 * r[1], 0.25 * r[2], cy=-0.45 * r[1], cz=-0.4 * r[2]), CEREB)
    paint(ell(0.12 * r[0], 0.12 * r[1], 0.2 * r[2], cy=-0.15 * r[1], cz=-0.45 * r[2]), PONS)
    paint(ell(0.04 * r[0], 0.05 * r[1], 0.06 * r[2], cy=-0.3 * r[1], cz=-0.4 * r[2]), FOURTH_VENTRICLE)
    paint(ell(0.3 * r[0], 0.4 * r[1], 0.05 * r[2], cz=0.25 * r[2]), CALLOSUM)
    for side in (1, -1):
        paint(ell(0.08 * r[0], 0.3 * r[1], 0.1 * r[2], cx=side * 0.14 * r[0], cz=0.1 * r[2]), VENTRICLE)
        paint(ell(0.1 * r[0], 0.1 * r[1], 0.08 * r[2], cx=side * 0.12 * r[0], cy=-0.05 * r[1], cz=-0.12 * r[2]),
              THAL)
    affine = torch.diag(torch.tensor([spacing, spacing, spacing, 1.0], dtype=torch.float64))
    return lab[None], affine


def phantom_subject(**kwargs):
    """Subject with the phantom as ``label`` (TorchIO 1.x or 2.x); kwargs go to make_phantom."""
    import torchio as tio

    from utils.tio_compat import label_map

    lab, affine = make_phantom(**kwargs)
    return tio.Subject(label=label_map(lab, affine.numpy()))
