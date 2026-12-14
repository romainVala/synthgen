"""Compare RandomAffine / RandomNoise of TorchIO 1.x with the 2.x transforms that ``utils/tio_v1_names.translate``
builds from the same JSON attributes. Runs in both venvs; same command, then compare the CSV files.

Affine: the image holds its own world coordinates (3 channels) plus a validity channel; after the transform each
valid voxel holds the source point it was sampled from, so the applied output->source matrix is fitted by least
squares. Per draw: rotation angle (deg), the three scales, the translation of the image centre (mm), and the mean
/ max displacement inside a 70 mm sphere. ``--fixed`` applies one fixed affine and prints the fitted matrix (sign
and order conventions).

Noise: applied to an image of zeros; per draw the mean and std of the added noise.

    python prototypes/affine_noise_metrics.py -n 300 --out v2.csv
    python prototypes/affine_noise_metrics.py --fixed
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchio as tio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tio_v1_names import translate  # noqa: E402

TIO2 = hasattr(tio, "SubjectsBatch")
AFFINE = {"degrees": 20, "scales": 0.3, "translation": 10}  # run_jobs_with_config/configs/transform_spatialNO.json
NOISE = {"mean": 0, "std": [0.01, 0.1]}  # configs/local_test/transform_intensity_nomotion.json
FIXED = {"scales": (1.2, 0.9, 1.0), "degrees": (10.0, -5.0, 20.0), "translation": (5.0, -3.0, 8.0)}


def make_transform(v1_name, attrs):
    if TIO2:
        name, a = translate(v1_name, dict(attrs))
        return getattr(tio, name)(**a)
    return getattr(tio, v1_name)(**attrs)


def coord_image(shape=(80, 96, 80), spacing=2.0):
    affine = np.diag([spacing] * 3 + [1.0])
    affine[:3, 3] = -spacing * (np.array(shape) - 1) / 2  # world origin at the image centre
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")).reshape(3, -1)
    xyz = (affine[:3, :3] @ ijk + affine[:3, 3:]).reshape(3, *shape)
    valid = np.ones((1, *shape))
    valid[:, 0], valid[:, -1], valid[:, :, 0], valid[:, :, -1], valid[..., 0], valid[..., -1] = 0, 0, 0, 0, 0, 0
    data = torch.as_tensor(np.concatenate([xyz + 1000.0, valid]), dtype=torch.float32)  # +1000: no padding value clash
    img = tio.ScalarImage(data, affine=affine) if TIO2 else tio.ScalarImage(tensor=data, affine=affine)
    return tio.Subject(t1=img), xyz.reshape(3, -1)


def fit(subject, xyz):
    out = subject["t1"].data.numpy().reshape(4, -1).astype(np.float64)
    ok = out[3] > 0.999
    src = out[:3, ok] - 1000.0
    X = np.vstack([xyz[:, ok], np.ones(ok.sum())])
    M = np.linalg.lstsq(X.T, src.T, rcond=None)[0].T  # 3x4 output -> source
    resid = np.abs(M @ X - src).max()
    return M, resid


def affine_metrics(M, radius=70.0):
    A, t = M[:, :3], M[:, 3]
    u, s, vt = np.linalg.svd(A)
    R = u @ vt
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    g = np.random.default_rng(0).normal(size=(3, 4000))
    pts = g / np.linalg.norm(g, axis=0) * radius * np.random.default_rng(1).random(4000) ** (1 / 3)
    d = np.linalg.norm(A @ pts + t[:, None] - pts, axis=0)
    return dict(angle_deg=angle, s1=s[0], s2=s[1], s3=s[2], det=np.linalg.det(A), trans_mm=np.linalg.norm(t),
                disp_mean_mm=d.mean(), disp_max_mm=d.max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--fixed", action="store_true")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    subject, xyz = coord_image()
    if a.fixed:
        tr = tio.Affine(**FIXED) if TIO2 else tio.Affine(**FIXED)
        M, resid = fit(tr(subject), xyz)
        np.set_printoptions(precision=4, suppress=True)
        print("torchio", tio.__version__, "fitted output->source matrix (max residual %.2e mm)" % resid)
        print(M)
        print(affine_metrics(M))
        return
    rows = []
    taff, tnoise = make_transform("RandomAffine", AFFINE), make_transform("RandomNoise", NOISE)
    zeros = torch.zeros(1, 64, 64, 64)
    zimg = tio.ScalarImage(zeros, affine=np.eye(4)) if TIO2 else tio.ScalarImage(tensor=zeros, affine=np.eye(4))
    for i in range(a.n):
        M, resid = fit(taff(subject), xyz)
        m = affine_metrics(M)
        m["fit_resid_mm"] = resid
        nz = tnoise(tio.Subject(t1=zimg))["t1"].data
        m["noise_mean"], m["noise_std"] = float(nz.mean()), float(nz.std())
        rows.append(m)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.insert(0, "torchio", tio.__version__)
    q = df.drop(columns="torchio").quantile([0.05, 0.5, 0.95]).T
    q["min"], q["max"] = df.drop(columns="torchio").min(), df.drop(columns="torchio").max()
    print("torchio", tio.__version__)
    print(q.round(3).to_string())
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
