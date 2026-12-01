"""Planche: visibility of a tumour in the random contrast, with / without the constraint.

For one case (generate.py output dirs of the same seed, with and without
``apply_constraint``): axial / coronal / sagittal slices through the tumour centre,
zoomed; columns = tissueSynth labels | image free draw | image constrained |
constrained + lesion contours. Caption: intensity drawn per class and host (free ->
constrained), gap obtained, CNR measured on the final image.

  env -u PYTHONPATH PYTHONPATH=$PWD ~/synthgen/.venv/bin/python prototypes/planche_anomaly_contrast.py \
      --constr RUN_constr --free RUN_free --out planche.png --title "..."
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--constr", required=True)
ap.add_argument("--free", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="")
ap.add_argument("--labels-csv", default="labels/RL_All_label_remap.csv")
ap.add_argument("--margin-mm", type=float, default=20.0)
ap.add_argument("--min-half-mm", type=float, default=35.0)
args = ap.parse_args()

tab = pd.read_csv(args.labels_csv)
synth_name = dict(zip(tab["tissueSynth"].astype(int), tab["tissueSynth_Name"]))
SHORT = {"Lesion_Tumor_core": "core", "Lesion_Tumor_necrosis": "necrosis", "Lesion_Tumor_enhancing": "enhancing",
         "Lesion_Tumor_calcification": "calcif", "Tumor_Edema_WM": "edema_WM", "Tumor_Edema_GM": "edema_GM",
         "Tumor_Edema_Cereb": "edema_Cereb", "Tumor_Edema_Thal": "edema_Thal", "Tumor_Edema_Stria": "edema_Stria"}
LES_COL = {27: "#e41a1c", 28: "#4d2c10", 29: "#ffd92f", 39: "#ffffff", 30: "#00e5ff", 31: "#377eb8",
           32: "#984ea3", 33: "#f781bf", 34: "#a65628"}


def nm(v):
    n = synth_name.get(int(v), str(v))
    return f"{SHORT.get(n, n)}({int(v)})"


def find(d, pat):
    f = sorted(glob.glob(os.path.join(d, "generate_*", pat)))
    if not f:
        raise FileNotFoundError(f"{pat} in {d}")
    return f[0]


def load(path):
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj).squeeze(), img.header.get_zooms()[:3]


lab, zooms = load(find(args.constr, "Lab-P*.nii.gz"))
lab = lab.astype(int)
im_c, _ = load(find(args.constr, "Sim-P*.nii.gz"))
im_f, _ = load(find(args.free, "Sim-P*.nii.gz"))
lab_f, _ = load(find(args.free, "Lab-P*.nii.gz"))
info = json.load(open(find(args.constr, "ContrastInfo-P*.json")))
info_f = json.load(open(find(args.free, "ContrastInfo-P*.json")))
same_geom = bool((lab_f.astype(int) == lab).all())

ano = [int(a) for a in info["anomaly_labels"] if (lab == int(a)).any()]
les = np.isin(lab, ano)
from scipy.ndimage import label as cc_label
cc, ncc = cc_label(les, structure=np.ones((3, 3, 3)))
n_lesions = ncc
if ncc > 1:  # several lesions (metastases): slices through the largest one
    les = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
idx = np.argwhere(les)
center = np.round(idx.mean(0)).astype(int)
lo_b, hi_b = idx.min(0), idx.max(0)
half = np.maximum((hi_b - lo_b) / 2 * np.array(zooms) + args.margin_mm, args.min_half_mm)
half_v = np.ceil(half.max() / np.array(zooms)).astype(int)
mid = ((lo_b + hi_b) / 2).round().astype(int)


def win(im):
    lo, hi = np.percentile(im[im > 0] if (im > 0).any() else im, [0.5, 99.5])
    return lo, hi


wc, wf = win(im_c), win(im_f)
nlab = max(int(lab.max()), 40) + 1
rng = np.random.RandomState(3)
base = plt.cm.tab20(np.linspace(0, 1, 20))
colors = np.array([base[i % 20] * 0.55 + 0.25 for i in range(nlab)])
colors[:, 3] = 1
colors[0] = (0, 0, 0, 1)
for v, c in LES_COL.items():
    if v < nlab:
        colors[v] = matplotlib.colors.to_rgba(c)
cmap = ListedColormap(colors)


def cut(vol, axis):
    """Slice through the lesion centre (axis 0 = sagittal, 1 = coronal, 2 = axial), zoomed."""
    sl = [slice(max(0, m - h), m + h + 1) for m, h in zip(mid, half_v)]
    sl[axis] = center[axis]
    return np.rot90(vol[tuple(sl)])


views = [(2, "axial"), (1, "coronal"), (0, "sagittal")]
fig = plt.figure(figsize=(13.5, 14))
gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.95], hspace=0.08, wspace=0.03)
cols = ["tissueSynth labels", "image, free draw (no constraint)", "image, constrained", "constrained + contours"]
for r, (ax_i, vname) in enumerate(views):
    L = cut(lab, ax_i)
    C, F = cut(im_c, ax_i), cut(im_f, ax_i)
    for c in range(4):
        ax = fig.add_subplot(gs[r, c])
        if c == 0:
            ax.imshow(L, cmap=cmap, vmin=0, vmax=nlab - 1, interpolation="nearest")
        elif c == 1:
            ax.imshow(F, cmap="gray", vmin=wf[0], vmax=wf[1], interpolation="nearest")
        else:
            ax.imshow(C, cmap="gray", vmin=wc[0], vmax=wc[1], interpolation="nearest")
        if c == 3:
            for v in ano:
                m = (L == v).astype(float)
                if m.any():
                    ax.contour(m, levels=[0.5], colors=[LES_COL.get(v, "m")], linewidths=0.9)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(cols[c], fontsize=11)
        if c == 0:
            ax.set_ylabel(vname, fontsize=11)

# ---- caption
qc_c = {tuple(q["pair"]): q["cnr"] for q in (info.get("qc_pairs") or [])}
qc_f = {tuple(q["pair"]): q["cnr"] for q in (info_f.get("qc_pairs") or [])}
d = info["delta"]
lines = [f"min gap delta = {d:.3f} (relative draw {info['delta_rel_drawn']:.3f}, feasibility cap {info['delta_cap']:.3f})"
         f" | method: {info['method']} | moved labels: {', '.join(nm(k) for k in info['moved']) or 'none'}"
         + ("" if same_geom else "  [WARNING: free/constrained geometries differ]"),
         f"{n_lesions} connected lesion component(s)" + (" - slices through the largest" if n_lesions > 1 else "")
         + " | hosts = healthy tissue under each class (fraction of its voxels):"]
lines += ["   " + f"{nm(a)}: " + ", ".join(f"{nm(h)} {f:.2f}" for h, f in list(hs.items())[:5])
          for a, hs in info["hosts"].items() if int(a) in ano]
lines += [
         "",
         f"{'pair (roles)':44s} {'mu free':>15s} {'gap free':>9s} {'mu constrained':>16s} {'gap':>7s} "
         f"{'CNR free':>9s} {'CNR constr':>10s}"]
for p in info["pairs"]:
    a, b = p["pair"]
    k = f"{a}-{b}"
    mf = info["means_free"]; mc = info["means"]
    gf, gc = info["gaps_free"][k], info["gaps"][k]
    tag = f"{nm(a)} vs {nm(b)} [{p['kind']}]"
    lines.append(f"{tag:44s} {mf[str(a)]:6.2f} / {mf[str(b)]:5.2f} {gf:8.2f}{'!' if gf < d else ' '} "
                 f"{mc[str(a)]:7.2f} / {mc[str(b)]:5.2f} {gc:7.2f}{'!' if gc < d - 1e-6 else ' '} "
                 f"{qc_f.get((a, b), float('nan')):9.2f} {qc_c.get((a, b), float('nan')):10.2f}")
lines.append("! = gap below delta.  CNR = |median_a - median_b| / pooled robust sigma near the interface (final image,"
             " after bias field + noise).")
axt = fig.add_subplot(gs[3, :])
axt.axis("off")
axt.text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=8.3, va="top", ha="left", transform=axt.transAxes)
handles = [Patch(facecolor=LES_COL.get(v, "m"), edgecolor="k", label=nm(v)) for v in ano]
fig.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=9, frameon=False,
           bbox_to_anchor=(0.98, 0.995))
fig.suptitle(args.title, x=0.02, ha="left", fontsize=13, y=0.995)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=110, bbox_inches="tight")
print("saved", args.out)
