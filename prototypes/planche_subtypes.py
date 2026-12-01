"""Overview planche of the PushingAnomaly sub-types: N rows per sub-type, only the sub-type
name as title (no parameters). Several images of ``--per-image`` sub-types.

  env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/planche_subtypes.py OUT
"""
import argparse
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torchio as tio

sys.path.insert(0, os.path.dirname(__file__))
from planche_anomaly import make_cmap  # noqa: E402
from torchio_transform.synthmri.pushing import ALL_TUMORS, PushingAnomaly  # noqa: E402

NAMES_FR = {"glioblastoma": "glioblastome", "low_grade": "gliome de bas grade", "oligodendroglioma": "oligodendrogliome",
            "metastasis": "métastases", "lymphoma": "lymphome", "meningioma": "méningiome",
            "cystic_nodule": "kyste + nodule mural (pilocytique)", "midline_glioma": "gliome de la ligne médiane",
            "posterior_fossa": "fosse postérieure (médulloblastome / épendymome)", "cyst": "poche CSF (cyst)"}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--subject", default="test_data_synth/data/labels_full_1mm/Skul_06_label_full_1mm.nii.gz")
ap.add_argument("--labels-csv", default="labels/RL_All_label_remap.csv")
ap.add_argument("--rows", type=int, default=2)
ap.add_argument("--per-image", type=int, default=3)
ap.add_argument("--seed", type=int, default=10)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
shutil.copy(__file__, args.out)
tab = pd.read_csv(args.labels_csv)
cmap, nlab = make_cmap(tab)
names = tab.set_index("label")["Name"]
img = nib.load(args.subject)
base = np.asarray(img.dataobj).astype(np.int16)
H = 45
types = ALL_TUMORS + ["cyst"]
log = [f"command: {' '.join(sys.argv)}", f"subject: {args.subject}", "sub-type presets: TYPE_PRESETS in pushing.py",
       f"{args.rows} draws per sub-type, seeds {args.seed}..", ""]
vols = {}
for k in range(0, len(types), args.per_image):
    chunk = types[k:k + args.per_image]
    rows = []
    for t in chunk:
        for i in range(args.rows):
            tr = PushingAnomaly(type=t, labels_csv=args.labels_csv, seed=args.seed + i)
            o = tr(tio.Subject(label=tio.LabelMap(tensor=torch.from_numpy(base)[None], affine=img.affine)))
            res = o["label"].data[0].numpy().astype(np.int16)
            p = tr.last_params
            c = p.get("center_vox")
            rows.append((t, res, c))
            vols.setdefault(t, [base]).append(res)
            log.append(f"[{t} #{i}] seed {args.seed + i} params: {p}")
    fig, axs = plt.subplots(len(rows), 5, figsize=(17, 3.4 * len(rows)))
    for r, (t, res, c) in enumerate(rows):
        x, y, z = c
        zoom = lambda sl, i0, i1: sl[max(0, i0 - H):i0 + H, max(0, i1 - H):i1 + H]
        views = [res[:, y, :], zoom(base[:, y, :], x, z), zoom(res[:, y, :], x, z), zoom(res[:, :, z], x, y),
                 zoom(res[x, :, :], y, z)]
        first = r % args.rows == 0
        for j, (a, sl) in enumerate(zip(axs[r], views)):
            a.imshow(np.rot90(sl), cmap=cmap, vmin=0, vmax=nlab - 1, interpolation="nearest")
            a.axis("off")
            if r == 0 and j > 0:
                a.set_title(["coronal entier", "original", "coronal", "axial", "sagittal"][j], fontsize=10)
        if first:  # sub-type name as a title line above its first row
            axs[r, 0].set_title(NAMES_FR.get(t, t), loc="left", fontsize=13, fontweight="bold")
    present = sorted({int(v) for _, res, _ in rows for v in np.unique(res) if v >= 353})
    fig.legend(handles=[Patch(color=cmap(v / (nlab - 1)), label=names.get(v, str(v))) for v in present],
               loc="upper center", ncol=min(len(present), 6), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(args.out, f"sous_types_{k // args.per_image + 1}.png"), dpi=70)
    plt.close(fig)
    print("done", chunk)
for t, v in vols.items():  # 4D NIfTI per sub-type: original + draws
    nib.save(nib.Nifti1Image(np.stack(v, -1), img.affine), os.path.join(args.out, f"{t}_4d.nii.gz"))
open(os.path.join(args.out, "params.txt"), "w").write("\n".join(log) + "\n")
