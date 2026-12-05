"""WM thickness change: surface push/pull (torch, CSF + 1 mm GM layer fixed) vs
morphological dilate/erode (RandomMorphologyTransform), same steps, at 0.25 mm.

Morphology is done like transforms_class/RandomMorphologyTransform (scipy
binary_dilation / binary_erosion, default 6-connected structure, one
iteration = one voxel = 0.25 mm), on the WM group: dilation only inside the GM,
erosion gives the eroded voxels to the GM. With the full labels (56 WM labels,
100 GM labels) each new voxel takes the label of the nearest voxel of the
receiving group.

Writes into OUT: planche.png (coronal), zoom_cortex.png, one 4D NIfTI per row,
params.txt and a copy of this script.
"""
import argparse
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

from torchio_transform.common import (WarpGrid, apply_to_labels, field_stats, finalize, fixed_region_weight,
                                      surface_velocity)
from torchio_transform.common.labels import LabelTable, near_contact

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="test_data_synth/spatial/step1_wm_vs_morpho_r025_skul06")
ap.add_argument("--subject", default="test_data_synth/data/labels_full_r025_crops/Skul_06_coronal_slab50mm_r025.nii.gz")
ap.add_argument("--labels-csv", default="labelAllen_v1/skull/RL_All_label_remap.csv")
ap.add_argument("--steps", default="0.5,1,1.5,2")
ap.add_argument("--band-push", type=float, default=2.0)
ap.add_argument("--band-pull", type=float, default=2.0)
ap.add_argument("--field-mm", type=float, default=0.5)
args = ap.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
steps = [float(s) for s in args.steps.split(",")]

tab = LabelTable(args.labels_csv)
img = nib.load(args.subject)
lab = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
vox = spacing[0]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = WarpGrid(lab.shape, spacing, field_spacing_mm=args.field_mm, device=dev)

WM, GM = tab.ids("WM"), tab.ids("GM")
brain = tab.mask(lab, "Brain")
gm_skin = near_contact(lab, GM, tab.ids(["CSF", "Ventricles", "Dura"]), 1.0, spacing)
W = fixed_region_weight(g, g.to_coarse(~brain | gm_skin), ramp_mm=0.5)
m_wm = g.to_coarse(tab.mask(lab, "WM"))


def surface(a, push):
    band = args.band_push if push else args.band_pull
    d = finalize(surface_velocity(g, m_wm, a, band_mm=band, push=push), g, W)
    st = field_stats(d, g)
    return apply_to_labels(lab, d, g), f"Jmin {st['min_jacobian']:.2f}"


lab_np = lab.numpy()
wm_np = np.isin(lab_np, WM)
gm_np = np.isin(lab_np, GM)
_near = {}


def nearest_label(group_mask, key):
    """label of the nearest voxel of ``group_mask`` (EDT indices), cached."""
    if key not in _near:
        _, ind = distance_transform_edt(~group_mask, return_indices=True)
        _near[key] = lab_np[tuple(ind)]
    return _near[key]


def morpho(a, dilate):
    it = int(round(a / vox))
    out = lab_np.copy()
    if dilate:  # like _morphology_dilate(target=WM, within=GM)
        new = binary_dilation(wm_np, iterations=it) & gm_np
        out[new] = nearest_label(wm_np, "wm")[new]
    else:  # like _morphology_erode(target=WM, within=GM)
        er = wm_np & ~binary_erosion(wm_np, iterations=it)
        out[er] = nearest_label(gm_np, "gm")[er]
    return torch.from_numpy(out), f"{it} itérations"


ROWS = [
    ("surface_push_wm", "push de surface (GM amincie)", lambda a: surface(a, True)),
    ("morpho_dilate_wm", "dilatation morphologique WM dans GM", lambda a: morpho(a, True)),
    ("surface_pull_wm", "pull de surface (GM épaissie)", lambda a: surface(a, False)),
    ("morpho_erode_wm", "érosion morphologique WM -> GM", lambda a: morpho(a, False)),
]

# display
colors = ["#1f3b70", "#2ca02c", "#f5f5dc", "#ff7f0e", "#17becf", "#d62728", "#e377c2", "#aec7e8", "#8c8c8c", "#4b6cd6"]
lut = np.full(max(tab.names) + 1, 8, dtype=np.int16)
for grp, col in [("background", 0), ("Head", 1), ("Skull", 2), ("WM", 3), ("GM", 4), ("Cereb", 5), ("Dura", 6),
                 ("CSF", 7), ("Ventricles", 9)]:
    lut[tab.ids(grp)] = col
cmap = ListedColormap(colors)
y = lab.shape[1] // 2
zoom = (slice(int(0.6 * lab.shape[0]), int(0.6 * lab.shape[0]) + int(60 / vox)),
        slice(int(0.56 * lab.shape[2]), int(0.56 * lab.shape[2]) + int(60 / vox)))

results = {}
lines = [
    "Test : épaisseur de WM, déformation de surface vs erode/dilate morphologique, mêmes pas",
    f"Date : {time.strftime('%Y-%m-%d %H:%M')}",
    f"Sujet : {args.subject} ({tuple(lab.shape)}, {spacing} mm)",
    f"Pas : {steps} mm ; morphologie : 1 itération = 1 voxel = {vox} mm (structure 6-connexe scipy, comme RandomMorphologyTransform)",
    f"Surface : grille {args.field_mm} mm, bande push {args.band_push} mm, bande pull {args.band_pull} mm, champ lissé, "
    "fixe = hors cerveau + GM à moins de 1 mm du LCR/ventricules/dure-mère, rampe 0.5 mm",
    "Morphologie : dilatation de l'union WM limitée à la GM, érosion de la WM rendue à la GM ; nouveau voxel = label "
    "du voxel le plus proche du groupe receveur",
    "",
]
for name, desc, fn in ROWS:
    vols, infos = [lab], []
    t0 = time.time()
    for a in steps:
        o, info = fn(a)
        vols.append(o)
        infos.append(info)
    dt = time.time() - t0
    results[name] = (vols, infos)
    nib.save(nib.Nifti1Image(torch.stack(vols, -1).numpy(), img.affine), os.path.join(OUT, f"{name}.nii.gz"))
    lines.append(f"[{name}] {desc} ({dt:.0f} s pour {len(steps)} niveaux)")
    for a, v, info in zip(steps, vols[1:], infos):
        n_wm = int(torch.isin(v, torch.tensor(WM)).sum()) / int(torch.isin(lab, torch.tensor(WM)).sum())
        n_gm = int(torch.isin(v, torch.tensor(GM)).sum()) / int(torch.isin(lab, torch.tensor(GM)).sum())
        lines.append(f"    pas {a} mm : {info} ; volume WM x{n_wm:.3f}, volume GM x{n_gm:.3f}")
    lines.append("")

for kind, sl_fn, fname in [("coupe", lambda v: v[:, y, :], "planche.png"),
                           ("zoom", lambda v: v[:, y, :][zoom], "zoom_cortex.png")]:
    fig, axes = plt.subplots(len(ROWS), len(steps) + 1, figsize=(3.6 * (len(steps) + 1), 3.8 * len(ROWS)))
    for r, (name, desc, _) in enumerate(ROWS):
        vols, infos = results[name]
        for c, v in enumerate(vols):
            ax = axes[r, c]
            ax.imshow(np.rot90(lut[sl_fn(v).numpy().astype(np.int64)]), cmap=cmap, vmin=0, vmax=len(colors) - 1,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{desc}\n" + ("original" if c == 0 else f"pas {steps[c - 1]} mm, {infos[c - 1]}"), fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=90)
    plt.close(fig)

shutil.copy(os.path.abspath(__file__), OUT)
lines += ["Couleurs : WM orange, GM cyan, LCR bleu clair, dure-mère rose, crâne beige, peau vert, ventricules bleu",
          f"zoom_cortex.png : 60 x 60 mm, index {zoom[0].start}:{zoom[0].stop} x {zoom[1].start}:{zoom[1].stop}, coupe {y}",
          f"Lancement : cd ~/synthgen && env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/compare_wm_morpho.py {OUT}"]
open(os.path.join(OUT, "params.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
