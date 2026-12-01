"""Time / GPU memory of each anomaly family on a full 0.25 mm label volume.

  env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/bench_anomaly_r025.py [subject] [family ...]
"""
import sys
import time

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from torchio_transform.synthmri import ANOMALY_TRANSFORMS

CSV = "labels/RL_All_label_remap.csv"
FAMILIES = {
    "tumor": ("PushingAnomaly", {"type": "all"}), "cyst": ("PushingAnomaly", {"type": "cyst"}),
    "ms": ("MSLesions", {"type": "all"}), "periv": ("PeriventricularLesions", {}),
    "stroke": ("StrokeLesion", {"type": "all"}), "wmh": ("WMHyperintensities", {"type": "all"}),
}
subj = sys.argv[1] if len(sys.argv) > 1 else "test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz"
fams = sys.argv[2:] or list(FAMILIES)
img = nib.load(subj)
base = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
print("shape", tuple(base.shape), "spacing", img.header.get_zooms()[:3], flush=True)
for f in fams:
    name, kw = FAMILIES[f]
    for seed in (0, 1):
        torch.cuda.reset_peak_memory_stats()
        t = ANOMALY_TRANSFORMS[name](labels_csv=CSV, seed=seed, **kw)
        s = tio.Subject(label=tio.LabelMap(tensor=base[None].clone(), affine=img.affine))
        t0 = time.time()
        o = t(s)
        dt = time.time() - t0
        p = t.last_params
        print(f"{f} seed {seed}: {dt:6.1f} s  peak GPU {torch.cuda.max_memory_allocated() / 2**30:5.1f} GB  "
              f"type={p.get('type')} n={p.get('n_anomalies', p.get('n_lesions'))}", flush=True)
