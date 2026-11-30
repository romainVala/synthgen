"""Test planche for an anomaly transform (torchio_transform), centred on the lesion.

For each parameter set (JSON file: {"set_name": {kwargs}, ...}) runs N draws on a
subject and writes into OUT:
  planche_<set>.png   one row per draw: healthy coronal | result coronal | axial | sagittal,
                      slices through the lesion centre
  <set>_4d.nii.gz     original + one volume per draw (3D viewer)
  params.txt          launch command, parameter sets, per-draw drawn parameters, volumes, times

Example:
  env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/planche_anomaly.py \
      test_data_synth/anomalies/tumor_v1 --transform PushingAnomaly --sets sets_tumor.json
"""
import argparse
import importlib
import json
import os
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torchio as tio

TRANSFORMS = {
    "PushingAnomaly": "torchio_transform.synthmri.pushing",
    "MSLesions": "torchio_transform.synthmri.ms",
    "PeriventricularLesions": "torchio_transform.synthmri.periventricular",
    "StrokeLesion": "torchio_transform.synthmri.stroke",
    "WMHyperintensities": "torchio_transform.synthmri.wmh",
}

REGION_COLORS = {
    "background": (0, 0, 0), "CSF": (0.55, 0.75, 1.0), "WM": (0.95, 0.95, 0.85), "GM": (0.55, 0.55, 0.55),
    "Cereb": (0.6, 0.5, 0.45), "Cereb_nu": (0.75, 0.6, 0.5), "Head": (0.85, 0.65, 0.55), "Skull": (0.75, 0.9, 0.7),
    "Thal": (0.4, 0.6, 0.4), "Hippo": (0.5, 0.45, 0.65), "Amyg": (0.5, 0.45, 0.65),
}
DEEP = (0.45, 0.5, 0.6)
LESION_COLORS = {
    "Tumor_core": (0.9, 0.1, 0.1), "Tumor_necrosis": (0.3, 0.0, 0.3), "Tumor_enhancing": (1.0, 0.85, 0.0),
    "edema_WM": (0.2, 0.8, 0.9), "edema_GM": (0.1, 0.5, 0.9), "edema_Cereb": (0.2, 0.9, 0.5),
    "edema_Thal": (0.4, 0.9, 0.3), "edema_Stria": (0.0, 0.45, 0.25),
    "Cyst_fluid": (0.1, 0.2, 0.8), "Cyst_wall": (1.0, 0.55, 0.0),
    "Tumor_cyst": (0.15, 0.25, 0.75), "Tumor_calcification": (1.0, 1.0, 1.0),
    "Lesion_MS_WM": (0.95, 0.4, 0.1), "Lesion_MS_GM": (0.95, 0.4, 0.1), "Lesion_MS_Striatum": (0.95, 0.4, 0.1),
    "Lesion_MS_Thal": (0.95, 0.4, 0.1), "Lesion_MS_MTL": (0.95, 0.4, 0.1),
    "Stroke_core": (1.0, 0.3, 0.7), "Stroke_gliosis": (1.0, 0.75, 0.85), "Stroke_cavity": (0.45, 0.1, 0.5),
}
OTHER_LESION = (1.0, 0.3, 0.7)


def make_cmap(tab):
    n = int(tab["label"].max()) + 1
    cols = np.zeros((n, 3))
    for k, name, reg in zip(tab["label"], tab["Name"], tab["tissueRegion_Name"]):
        if reg == "Lesion":
            cols[k] = LESION_COLORS.get(name, OTHER_LESION)
        else:
            cols[k] = REGION_COLORS.get(reg, DEEP)
    return ListedColormap(cols), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--transform", required=True, choices=sorted(TRANSFORMS))
    ap.add_argument("--sets", required=True, help="JSON file {set_name: kwargs}")
    ap.add_argument("--subject", default="test_data_synth/data/labels_full_1mm/Skul_06_label_full_1mm.nii.gz")
    ap.add_argument("--labels-csv", default="labels/RL_All_label_remap.csv")
    ap.add_argument("--n", type=int, default=5, help="draws per parameter set")
    ap.add_argument("--zoom", type=int, default=45, help="half width (vox) of the zoom around the lesion, 0 = full slices")
    ap.add_argument("--seed", type=int, default=0, help="seed of the first draw (draw i uses seed+i)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    shutil.copy(__file__, args.out)
    shutil.copy(args.sets, args.out)

    tab = pd.read_csv(args.labels_csv)
    cmap, nlab = make_cmap(tab)
    cls = getattr(importlib.import_module(TRANSFORMS[args.transform]), args.transform)
    sets = json.load(open(args.sets))
    img = nib.load(args.subject)
    base = np.asarray(img.dataobj).astype(np.int16)

    log = [f"command: {' '.join(sys.argv)}", f"subject: {args.subject}", f"transform: {args.transform}",
           f"draws per set: {args.n}, seeds {args.seed}..{args.seed + args.n - 1}", "",
           "parameter sets:", json.dumps(sets, indent=1), ""]
    for set_name, kw in sets.items():
        vols, rows = [base], []
        for i in range(args.n):
            t = cls(labels_csv=args.labels_csv, seed=args.seed + i, **kw)
            subj = tio.Subject(label=tio.LabelMap(tensor=torch.from_numpy(base)[None], affine=img.affine))
            t0 = time.time()
            out = t(subj)
            dt = time.time() - t0
            res = out["label"].data[0].numpy().astype(np.int16)
            healthy = out["__label_without_lesion"].data[0].numpy().astype(np.int16)
            vols.append(res)
            p = t.last_params
            les = res >= 353
            c = p.get("center_vox")
            if c is None:  # several lesions: on each axis the slice with the most lesion voxels
                if les.any():
                    c = [int(np.argmax(les.sum(axis=tuple(j for j in range(3) if j != a)))) for a in range(3)]
                else:
                    c = [s // 2 for s in res.shape]
            vals, cnt = np.unique(res[les], return_counts=True)
            vol = {tab.set_index("label").loc[v, "Name"]: int(n) for v, n in zip(vals, cnt)}
            log.append(f"[{set_name} #{i}] {dt:.1f} s  volumes(mm3 @1mm): {vol}")
            log.append(f"    params: {json.dumps(p, default=str)}")
            log.append(f"    anomaly_groups: {json.dumps(out['anomaly_groups'], default=str)}")
            rows.append((healthy, res, c, p))
            print(log[-3])

        H = args.zoom if args.zoom > 0 else 10000  # half width (vox) of the zoom around the lesion centre
        fig, axs = plt.subplots(len(rows), 5, figsize=(17, 3.6 * len(rows)))
        axs = np.atleast_2d(axs)
        for r, (healthy, res, c, p) in enumerate(rows):
            x, y, z = c
            def zoom(sl, i0, i1):
                return sl[max(0, i0 - H):i0 + H, max(0, i1 - H):i1 + H]
            views = [(res[:, y, :], "cor (entier)"), (zoom(base[:, y, :], x, z), "original cor"),
                     (zoom(res[:, y, :], x, z), "cor"), (zoom(res[:, :, z], x, y), "ax"),
                     (zoom(res[x, :, :], y, z), "sag")]
            for a, (sl, ttl) in zip(axs[r], views):
                a.imshow(np.rot90(sl), cmap=cmap, vmin=0, vmax=nlab - 1, interpolation="nearest")
                a.set_title(ttl, fontsize=9)
                a.axis("off")
            desc = ", ".join(f"{k}={p[k]}" for k in ("radius_mm", "n_foci", "infiltrating", "mass_effect_A_mm",
                                                      "edema_mm", "gm_eaten", "mode", "n_lesions", "sites_count", "fazekas", "stage", "type", "site", "solid", "cystic_nodule", "calcification", "callosal") if k in p)
            import textwrap
            axs[r, 0].set_title("\n".join(textwrap.wrap(f"#{r} {desc}", 45)), fontsize=8, loc="left")
        # legend: anomaly labels present in this set
        from matplotlib.patches import Patch
        present = sorted({int(v) for _, res, _, _ in rows for v in np.unique(res) if v >= 353})
        names = tab.set_index("label")["Name"]
        handles = [Patch(color=cmap(v / (nlab - 1)), label=names.get(v, str(v))) for v in present]
        if handles:
            fig.legend(handles=handles, loc="upper right", ncol=min(len(handles), 5), fontsize=9)
        fig.suptitle(f"{args.transform} / {set_name}", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"planche_{set_name}.png"), dpi=80)
        plt.close(fig)
        nib.save(nib.Nifti1Image(np.stack(vols, -1), img.affine), os.path.join(args.out, f"{set_name}_4d.nii.gz"))
        log.append("")
    with open(os.path.join(args.out, "params.txt"), "w") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
