"""Stack the draws of a generate.py run into 4D volumes (one per kind of output).

For each job directory given (it holds the generate_* directories), writes next to them:
  <job>_Lab05mm_4D.nii.gz       tissue + anomaly labels   (one volume per draw)
  <job>_LabNoLes05mm_4D.nii.gz  healthy labels (when the transform saves them)
  <job>_Sim05mm_4D.nii.gz       contrast image

  env -u PYTHONPATH .venv/bin/python prototypes/stack_generate_4d.py JOB_DIR [JOB_DIR ...] [--res 05mm]
"""
import argparse
import glob
import os
import re

import nibabel as nib
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("jobs", nargs="+")
ap.add_argument("--res", default="05mm")
args = ap.parse_args()

KINDS = [("Lab", f"Lab{args.res}_gen*.nii.gz", np.int16), ("LabNoLes", f"LabNoLes{args.res}_gen*.nii.gz", np.int16),
         ("Sim", f"Sim{args.res}_gen*_Contrast1.nii.gz", np.float32)]
gen_num = lambda p: int(re.search(r"_gen(\d+)_", os.path.basename(p)).group(1))

for job in args.jobs:
    name = os.path.basename(os.path.normpath(job))
    for kind, pattern, dtype in KINDS:
        files = sorted(glob.glob(os.path.join(job, "generate_*", pattern)), key=gen_num)
        if not files:
            print(f"{name}: no {kind}")
            continue
        imgs = [nib.load(f) for f in files]
        data = np.stack([np.asarray(i.dataobj).astype(dtype) for i in imgs], -1)
        out = os.path.join(job, f"{name}_{kind}{args.res}_4D.nii.gz")
        nib.save(nib.Nifti1Image(data, imgs[0].affine), out)
        print(f"{name}: {kind} {data.shape} <- {len(files)} draws -> {os.path.basename(out)}")
