"""Review of generate.py --get_label_only outputs (anomalies).

For every Lab_*.nii.gz under ROOT (with its LabNoLes_* healthy volume):
  * writes LabSynth_*.nii.gz = Lab remapped to the tissueSynth column (the tissues that
    will be the input of the contrast generation; vessels and deformations visible);
  * one planche per sample: input | healthy (after push) | tissue + anomaly | tissueSynth, coronal / axial /
    sagittal through the anomaly (slice with the most anomaly voxels), zoomed.

  env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/review_generate_labels.py ROOT
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from planche_anomaly import make_cmap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--labels-csv", default="labels/RL_All_label_remap.csv")
ap.add_argument("--zoom-mm", type=float, default=40.0, help="half width of the zoom (mm)")
args = ap.parse_args()

tab = pd.read_csv(args.labels_csv)
cmap, nlab = make_cmap(tab)
names = tab.set_index("label")["Name"]
synth = dict(zip(tab["label"], tab["tissueSynth"]))
lut = np.zeros(int(tab["label"].max()) + 1, dtype=np.int16)
for k, v in synth.items():
    lut[int(k)] = int(v)
nsynth = int(tab["tissueSynth"].max()) + 1
synth_cmap = plt.get_cmap("tab20", nsynth)
anomaly_ids = set(int(k) for k, r in zip(tab["label"], tab["tissueRegion_Name"]) if r == "Lesion")

for lab_path in sorted(glob.glob(os.path.join(args.root, "**", "Lab_*.nii.gz"), recursive=True)):
    d = os.path.dirname(lab_path)
    base = os.path.basename(lab_path)[len("Lab_"):]
    img = nib.load(lab_path)
    lab = np.asarray(img.dataobj).astype(np.int16)
    noles_p = os.path.join(d, "LabNoLes_" + base)
    healthy = np.asarray(nib.load(noles_p).dataobj).astype(np.int16) if os.path.exists(noles_p) else lab
    orig_p = os.path.join(d, "Original_" + base)  # input label (symlink written by generate.py)
    orig = np.asarray(nib.load(orig_p).dataobj).astype(np.int16) if os.path.exists(orig_p) else healthy
    syn = lut[np.clip(lab, 0, len(lut) - 1)]
    nib.save(nib.Nifti1Image(syn, img.affine), os.path.join(d, "LabSynth_" + base))
    les = np.isin(lab, list(anomaly_ids))
    if les.any():
        c = [int(np.argmax(les.sum(axis=tuple(j for j in range(3) if j != a)))) for a in range(3)]
    else:  # e.g. plain CSF pocket: where the labels differ from the healthy ones... or the centre
        diff = lab != orig  # plain CSF pocket: where the push moved the tissues
        c = [int(v) for v in (np.argwhere(diff).mean(0) if diff.any() else np.array(lab.shape) // 2)]
    sp = float(img.header.get_zooms()[0])
    H = int(args.zoom_mm / sp)
    x, y, z = c
    zoom = lambda a, i0, i1: a[max(0, i0 - H):i0 + H, max(0, i1 - H):i1 + H]
    cuts = [("coronal", lambda v: zoom(v[:, y, :], x, z)), ("axial", lambda v: zoom(v[:, :, z], x, y)),
            ("sagittal", lambda v: zoom(v[x, :, :], y, z))]
    fig, axs = plt.subplots(3, 4, figsize=(17, 13))
    for r, (cname, cut) in enumerate(cuts):
        for j, (vol, cm, vmax, ttl) in enumerate([(orig, cmap, nlab - 1, "entrée (avant push)"),
                                                    (healthy, cmap, nlab - 1, "tissu sain (après push)"), (lab, cmap, nlab - 1, "tissu + anomalie"),
                                                    (syn, synth_cmap, nsynth - 1, "tissueSynth (entrée du contraste)")]):
            a = axs[r, j]
            a.imshow(np.rot90(cut(vol)), cmap=cm, vmin=0, vmax=vmax, interpolation="nearest")
            a.axis("off")
            if r == 0:
                a.set_title(ttl, fontsize=11)
        axs[r, 0].text(-0.04, 0.5, cname, transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center")
    present = sorted({int(v) for v in np.unique(lab[les])})
    if present:
        fig.legend(handles=[Patch(color=cmap(v / (nlab - 1)), label=names.get(v, str(v))) for v in present],
                   loc="upper center", ncol=min(len(present), 6), fontsize=9)
    fig.suptitle(os.path.relpath(lab_path, args.root), y=0.995, fontsize=9)
    fig.tight_layout(rect=(0.02, 0, 1, 0.96))
    out = os.path.join(d, "planche_" + base.replace(".nii.gz", ".png"))
    fig.savefig(out, dpi=70)
    plt.close(fig)
    print(out, "anomaly labels:", [names.get(v, v) for v in present])
