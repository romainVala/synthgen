"""Planche of one generate.py sample (new outputs): tumour seen at every pool resolution.

Rows = axial / coronal / sagittal through the largest lesion; columns = Tis<res> labels of the
finest pool, then Sim<res> of each pool, then the finest image with the lesion contours.
Caption from Info_*.json: contrast per pair (drawn means, gap, CNR) for each pool, files.

  python prototypes/planche_generate_outputs.py GENERATE_DIR out.png --title "..."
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
from scipy.ndimage import label as cc_label

ap = argparse.ArgumentParser()
ap.add_argument("gendir")
ap.add_argument("out")
ap.add_argument("--title", default="")
ap.add_argument("--half-mm", type=float, default=45.0)
args = ap.parse_args()

info = json.load(open(glob.glob(os.path.join(args.gendir, "Info_*.json"))[0]))
pools = sorted(info["pools"], key=lambda p: p["res_mm"][0])
LES_COL = {27: "#e41a1c", 28: "#4d2c10", 29: "#ffd92f", 39: "#ffffff", 30: "#00e5ff", 31: "#377eb8",
           32: "#984ea3", 33: "#f781bf", 34: "#a65628"}
SHORT = {27: "core", 28: "necrosis", 29: "enhancing", 39: "calcif", 30: "edema_WM", 31: "edema_GM",
         32: "edema_Cereb", 33: "edema_Thal", 34: "edema_Stria"}


def tag(res):
    return f"{res:g}".replace(".", "") + "mm"


def load(pat):
    f = glob.glob(os.path.join(args.gendir, pat))[0]
    img = nib.as_closest_canonical(nib.load(f))
    return np.asarray(img.dataobj).squeeze(), np.array(img.header.get_zooms()[:3]), img.affine


fine = pools[0]
tis, zf, aff_f = load(f"Tis{tag(fine['res_mm'][0])}_*.nii.gz")
tis = tis.astype(int)
ano = sorted(v for v in LES_COL if (tis == v).any())
les = np.isin(tis, ano)
cc, n = cc_label(les, structure=np.ones((3, 3, 3)))
if n > 1:
    les = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
center_w = nib.affines.apply_affine(aff_f, np.argwhere(les).mean(0))  # world mm

images = []
for p in pools:
    im, z, aff = load(f"Sim{tag(p['res_mm'][0])}_*_Contrast1.nii.gz")
    images.append((p, im, z, aff))

nlab = max(int(tis.max()), 40) + 1
base = plt.cm.tab20(np.linspace(0, 1, 20))
colors = np.array([base[i % 20] * 0.55 + 0.25 for i in range(nlab)])
colors[:, 3] = 1
colors[0] = (0, 0, 0, 1)
for v, c in LES_COL.items():
    colors[v] = matplotlib.colors.to_rgba(c)
cmap = ListedColormap(colors)


def cut(vol, aff, zooms, axis):
    c = np.round(nib.affines.apply_affine(np.linalg.inv(aff), center_w)).astype(int)
    h = np.ceil(args.half_mm / zooms).astype(int)
    sl = [slice(max(0, ci - hi), ci + hi + 1) for ci, hi in zip(c, h)]
    sl[axis] = int(np.clip(c[axis], 0, vol.shape[axis] - 1))
    return np.rot90(vol[tuple(sl)])


def win(im, aff, zooms):
    """Display window from the zoomed region around the lesion (each image has its own contrast)."""
    c = np.round(nib.affines.apply_affine(np.linalg.inv(aff), center_w)).astype(int)
    h = np.ceil(args.half_mm / zooms).astype(int)
    box = im[tuple(slice(max(0, ci - hi), ci + hi + 1) for ci, hi in zip(c, h))]
    return np.percentile(box, [1, 99])


views = [(2, "axial"), (1, "coronal"), (0, "sagittal")]
ncol = 2 + len(images)
fig = plt.figure(figsize=(3.4 * ncol, 13))
gs = fig.add_gridspec(4, ncol, height_ratios=[1, 1, 1, 0.9], hspace=0.06, wspace=0.03)
for r, (ax_i, vname) in enumerate(views):
    T = cut(tis, aff_f, zf, ax_i)
    ax = fig.add_subplot(gs[r, 0])
    ax.imshow(T, cmap=cmap, vmin=0, vmax=nlab - 1, interpolation="nearest")
    ax.set_ylabel(vname)
    if r == 0:
        ax.set_title(f"Tis{tag(fine['res_mm'][0])} (tissue labels)", fontsize=10)
    for j, (p, im, z, aff) in enumerate(images):
        ax = fig.add_subplot(gs[r, 1 + j])
        w = win(im, aff, z)
        ax.imshow(cut(im, aff, z, ax_i), cmap="gray", vmin=w[0], vmax=w[1], interpolation="nearest")
        if r == 0:
            ax.set_title(f"Sim{tag(p['res_mm'][0])}", fontsize=10)
    ax = fig.add_subplot(gs[r, ncol - 1])
    p, im, z, aff = images[0]
    w = win(im, aff, z)
    ax.imshow(cut(im, aff, z, ax_i), cmap="gray", vmin=w[0], vmax=w[1], interpolation="nearest")
    for v in ano:
        m = (T == v).astype(float)
        if m.any():
            ax.contour(m, levels=[0.5], colors=[LES_COL[v]], linewidths=0.8)
    if r == 0:
        ax.set_title(f"Sim{tag(p['res_mm'][0])} + contours", fontsize=10)
for a in fig.axes:
    a.set_xticks([]); a.set_yticks([])

lines = [f"{info['subject']} | anomaly: " + ", ".join(
    f"{a.get('transform')} {a.get('type', '')}" for a in info["anomaly_params"])]
for p in pools:
    c = p["contrasts"][0]
    ci = c["contrast_info"]
    qc = {tuple(q["pair"]): q["cnr"] for q in (ci.get("qc_pairs") or [])}
    lines.append(f"-- {tag(p['res_mm'][0])}: delta {ci.get('delta')} method {ci.get('method')} | "
                 f"pairs (mu_a / mu_b  gap  CNR):")
    items = []
    for e in ci.get("edges", []):
        a, b = e
        k = f"{a}-{b}"
        items.append(f"{SHORT.get(a, a)}/{SHORT.get(b, b)} {ci['means'][str(a)]:.2f}/{ci['means'][str(b)]:.2f} "
                     f"{ci['gaps'][k]:.2f} {qc.get((a, b), float('nan')):.1f}")
    for i in range(0, len(items), 4):
        lines.append("   " + " | ".join(items[i:i + 4]))
    pv = [a for a in c.get("applied_params", [])]
    if pv:
        lines.append("   Perlin: " + ", ".join(f"alpha {d['alpha']} thr {d['threshold']} grad {d['p_gradient']}" for d in pv))
lines.append("lesion volumes HR (mm3): " + ", ".join(
    f"{k} {v:.0f}" for k, v in info["volumes_hr_mm3"].items()
    if k.startswith(("Tumor", "edema"))))
axt = fig.add_subplot(gs[3, :])
axt.axis("off")
axt.text(0, 1, "\n".join(lines), family="monospace", fontsize=8, va="top", transform=axt.transAxes)
fig.legend(handles=[Patch(facecolor=LES_COL[v], edgecolor="k", label=SHORT[v]) for v in ano],
           loc="upper right", ncol=len(ano), frameon=False, fontsize=9)
fig.suptitle(args.title, x=0.02, ha="left", y=0.995)
fig.savefig(args.out, dpi=110, bbox_inches="tight")
print("saved", args.out)
