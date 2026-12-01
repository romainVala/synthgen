"""Benchmark of the torch spatial building blocks, GPU vs CPU.

Example:
  python prototypes/bench_torch_warp.py LABEL.nii.gz --device cuda --surface-labels 269-286 --anchor-label 22
Prints one line per stage with its time, and optionally saves the warped labels.
"""
import argparse
import time

import nibabel as nib
import numpy as np
import torch

from torchio_transform.common import (
    DeferredState, Layer, WarpGrid, anchored_velocity, control_point_velocity, field_stats, finalize,
    fixed_region_weight, surface_velocity,
)


def parse_ids(spec):
    ids = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids += list(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return ids


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--field-mm", type=float, default=2.0)
    ap.add_argument("--surface-labels", default="1")
    ap.add_argument("--anchor-label", type=int, default=18)
    ap.add_argument("--fixed-labels", default="0")
    ap.add_argument("--modes", default="nearest,onehot_linear")
    ap.add_argument("--save", default=None, help="prefix to save warped labels")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    torch.manual_seed(0)

    t = time.time()
    img = nib.load(a.label)
    lab = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    print(f"load {tuple(lab.shape)} spacing {spacing}: {time.time() - t:.1f}s  (device {dev}, threads {torch.get_num_threads()})")

    times = {}
    sync(dev); t0 = time.time()
    g = WarpGrid(lab.shape, spacing, field_spacing_mm=a.field_mm, device=dev)
    lab_dev = lab  # stays on CPU, moved slab by slab
    fixed_c = g.to_coarse(torch.isin(lab_dev, torch.tensor(parse_ids(a.fixed_labels))))
    surf_c = g.to_coarse(torch.isin(lab_dev, torch.tensor(parse_ids(a.surface_labels))))
    anchor = torch.nonzero(lab_dev == a.anchor_label).float().mean(0).tolist()
    sync(dev); times["masks (full res -> coarse)"] = time.time() - t0

    t0 = time.time()
    w = fixed_region_weight(g, fixed_c, ramp_mm=3)
    st = DeferredState(base=lab, grid=g)
    gen = torch.Generator().manual_seed(0)
    d_cp = finalize(control_point_velocity(g, 20, 2, generator=gen), g, w)
    st.add_deformation(d_cp, {"name": "control_points"})
    d_surf = finalize(surface_velocity(g, surf_c, amplitude_mm=2, band_mm=4, push=True, modulation=0.5), g, w)
    st.add_deformation(d_surf, {"name": "surface_push"})
    d_anc = finalize(anchored_velocity(g, anchor, radius_mm=15, amplitude_mm=6, push=True), g, w)
    st.add_deformation(d_anc, {"name": "anchored_push"})
    r = 10.0 / spacing[0]
    n = int(2 * r + 1)
    zz, yy, xx = np.indices((n, n, n))
    sphere = torch.from_numpy((((zz - r) ** 2 + (yy - r) ** 2 + (xx - r) ** 2) <= r * r).astype(np.float32))
    st.add_layer(Layer(values=sphere, offset=tuple(int(c - r) for c in anchor), soft=True, label=999, name="lesion"))
    sync(dev); times[f"fields: 3 deformations + SVF + composition (coarse grid {g.shape})"] = time.time() - t0
    stats = field_stats(st.displacement, g)

    for mode in a.modes.split(","):
        sync(dev); t0 = time.time()
        out, healthy = st.flush(mode=mode)
        sync(dev); times[f"flush {mode} (full res, labels + healthy + 1 layer)"] = time.time() - t0
        changed = float((healthy != lab).float().mean())
        print(f"  {mode}: {100 * changed:.1f}% voxels changed, lesion voxels {int((out == 999).sum())}")
        if a.save:
            nib.save(nib.Nifti1Image(out.numpy(), img.affine), f"{a.save}_{mode}.nii.gz")

    for k, v in times.items():
        print(f"{v:8.2f}s  {k}")
    print(f"total {sum(times.values()):.1f}s   min jacobian {stats['min_jacobian']:.3f}  max disp {stats['max_displacement_mm']:.1f} mm")


if __name__ == "__main__":
    main()
