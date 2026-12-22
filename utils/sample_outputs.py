"""Outputs of one generated sample: pooled label maps and simple metrics.

Files written by generate.py for a sample ``<name>``, all after the spatial transforms
(``<res>`` = resolution of the pool: 05mm, 1mm ...):

* ``HRLab_<name>``         full labels (with anomalies), native resolution
* ``HRLabNoLes_<name>``    full labels of the healthy tissue (same geometry)
* ``Lab<res>_<name>``      full labels pooled (majority vote)
* ``LabNoLes<res>_<name>`` same for the healthy tissue
* ``Tis<res>_<name>``      tissue labels (synth column, with anomalies), 3D, majority vote
* ``Tis4D<res>_<name>``    tissue partial volumes (4D, one channel per tissue value), stored as
  uint8 voxel counts with scl_slope = 1/p^3 (read back as exact fractions): input of the contrast,
  to regenerate contrasts quickly
* ``Sim<res>_<name>_Contrast<k>`` synthetic image
* ``Info_<name>.json``     parameters + metrics of the sample; one row per (pool, contrast) in
  ``metrics.csv`` of the output directory.
"""
from __future__ import annotations

import csv
import json
import os
import os.path as op
from typing import Dict, Iterable, List, Optional

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from utils.tio_compat import affine_array, label_map


def pad_for_pooling(image, multiple: int, block: Optional[int] = None):
    """Pad with background (0) up to a multiple of `multiple` on each axis, with the padding before each axis a
    multiple of `block` (default `multiple`; give the pooling size, or the lcm of all pooling sizes).

    The pooled grid then stays anchored on voxel 0 of the input: blocks [0, p-1], [p, 2p-1]... as mrgrid,
    tio.Resample and sitk.BinShrink when the size is a multiple of p, whatever the input shape. A symmetric padding
    (tio.EnsureShapeMultiple) shifts the pooled grid by half a pooled voxel on the axes that get p extra voxels.
    Pools of several sizes padded with the same `multiple` and `block` are nested and cover the same field of view.
    """
    block = int(block or multiple)
    pads = []
    for n in image.shape[1:]:
        total = -int(n) % int(multiple)
        before = block * (total // (2 * block))
        pads += [before, total - before]
    if not any(pads):
        return image
    return tio.Pad(padding=tuple(pads))(image)


def pool_mode(label: tio.LabelMap, pooling_size: int, ensure_multiple: Optional[int] = None,
              affine_fn=None, slab: int = 16, pad_block: Optional[int] = None) -> tio.LabelMap:
    """Majority-vote pooling of an integer label map (no one-hot: works with hundreds of labels).

    Same padding and affine as ``pool_remap`` (``affine_fn`` = rescale_affine_corrected)."""
    p = int(pooling_size)
    img = pad_for_pooling(label, ensure_multiple or p, pad_block or p)
    lab = img.data[0]
    dtype = torch.int16 if int(lab.max()) < 32767 else torch.int32
    lab = lab.to(dtype)
    X, Y, Z = lab.shape
    out = torch.zeros((X // p, Y // p, Z // p), dtype=dtype)
    step = slab * p
    for x0 in range(0, X, step):
        blk = lab[x0:x0 + step]
        nx = blk.shape[0] // p
        b = blk.reshape(nx, p, Y // p, p, Z // p, p).permute(0, 2, 4, 1, 3, 5).reshape(-1, p ** 3)
        out[x0 // p:x0 // p + nx] = torch.mode(b, dim=1).values.reshape(nx, Y // p, Z // p)
    shape = np.array(lab.shape)
    new_shape = shape // p
    img_affine = affine_array(img)
    zooms = nib.affines.voxel_sizes(img_affine) * p
    affine = affine_fn(img_affine, shape, zooms, new_shape) if affine_fn else img_affine
    return label_map(out[None], affine)


def pool_counts(lab: torch.Tensor, pooling_size: int, n_channels: int, slab: int = 8) -> torch.Tensor:
    """Voxel counts of each label value in every p^3 block (uint8, C x X/p x Y/p x Z/p).

    One pass with bincount (no float one-hot at full resolution): partial volumes =
    counts / p^3, majority label = argmax over the channels."""
    p = int(pooling_size)
    X, Y, Z = lab.shape
    out = torch.zeros((n_channels, X // p, Y // p, Z // p), dtype=torch.uint8)
    nyz = (Y // p) * (Z // p)
    for x0 in range(0, X, slab * p):
        blk = lab[x0:x0 + slab * p].long()
        nx = blk.shape[0] // p
        b = blk.reshape(nx, p, Y // p, p, Z // p, p).permute(0, 2, 4, 1, 3, 5).reshape(nx * nyz, p ** 3)
        idx = (torch.arange(nx * nyz)[:, None] * n_channels + b).reshape(-1)
        cnt = torch.bincount(idx, minlength=nx * nyz * n_channels).reshape(nx, Y // p, Z // p, n_channels)
        out[:, x0 // p:x0 // p + nx] = cnt.permute(3, 0, 1, 2).to(torch.uint8)
    return out


def save_image_int16(image: tio.ScalarImage, path: str) -> None:
    """Synthetic image saved as int16 with scl_slope = max|x| / 32767 (read back as float, ~4x smaller
    than float32 once compressed; quantisation step ~3e-5 of the range)."""
    data = image.data[0].float().numpy()
    amax = float(np.abs(data).max()) or 1.0
    slope = amax / 32767.0
    img = nib.Nifti1Image(np.round(data / slope).astype(np.int16), affine_array(image))
    img.header.set_data_dtype(np.int16)
    img.header.set_slope_inter(slope, 0.0)
    nib.save(img, path)


def save_partial_volumes(label_4d: tio.LabelMap, pooling_size: int, path: str) -> None:
    """4D partial volumes (fractions k / p^3) saved as uint8 counts with scl_slope = 1/p^3."""
    n = int(pooling_size) ** 3
    d = label_4d.data
    counts = (d if d.dtype == torch.uint8 else torch.round(d * n).to(torch.uint8)).numpy()
    data = np.moveaxis(counts, 0, -1)  # (X, Y, Z, C)
    img = nib.Nifti1Image(data, affine_array(label_4d))
    img.header.set_data_dtype(np.uint8)
    img.header.set_slope_inter(1.0 / n, 0.0)
    nib.save(img, path)


def label_volumes(label: torch.Tensor, spacing, names: Dict[int, str]) -> Dict[str, float]:
    """Volume (mm3) of every label present, keyed by name (value when unnamed)."""
    lab = label.reshape(-1).long()
    cnt = torch.bincount(lab - lab.min()) if lab.numel() else torch.zeros(0)
    off = int(lab.min()) if lab.numel() else 0
    vox = float(np.prod(spacing))
    return {names.get(i + off, str(i + off)): round(float(c) * vox, 2)
            for i, c in enumerate(cnt.tolist()) if c > 0 and i + off != 0}


def tissue_intensity_stats(image: torch.Tensor, label: torch.Tensor) -> Dict[int, Dict[str, float]]:
    """Mean / std of the image in each label (measured on the final image)."""
    img = image.reshape(-1).double()
    lab = label.reshape(-1).long()
    n = torch.bincount(lab).double()
    s = torch.bincount(lab, weights=img)
    s2 = torch.bincount(lab, weights=img * img)
    out = {}
    for v in torch.nonzero(n).flatten().tolist():
        m = float(s[v] / n[v])
        out[int(v)] = {"mean": round(m, 4), "std": round(float(max(s2[v] / n[v] - m * m, 0.0)) ** 0.5, 4),
                       "n": int(n[v])}
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        return x.tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def transform_params(history: Iterable) -> List[Dict]:
    """Parameters actually applied, from a torchio history (one dict per transform).

    Entries: dicts, TorchIO 2 ``AppliedTransform`` records (name + sampled params) or TorchIO 1
    transform objects (their ``args_names`` attributes).
    """
    out = []
    for entry in history or []:
        if isinstance(entry, dict):
            out.append(_jsonable(entry))
            continue
        if hasattr(entry, "params") and isinstance(getattr(entry, "params"), dict):  # TorchIO 2
            out.append({"name": entry.name, **_jsonable(entry.params)})
            continue
        d = {"name": getattr(entry, "name", type(entry).__name__)}
        for arg in getattr(entry, "args_names", []):
            v = getattr(entry, arg, None)
            if callable(v):  # e.g. tio method shadowing an argument name
                continue
            if isinstance(v, torch.Tensor) and v.numel() > 64:
                v = f"tensor{tuple(v.shape)}"
            d[arg] = _jsonable(v)
        out.append(d)
    return out


def write_info(path: str, info: Dict) -> None:
    with open(path, "w") as f:
        json.dump(_jsonable(info), f, indent=1)


def append_metrics_row(csv_path: str, row: Dict) -> None:
    """Append one row; the header is the union of the columns (file rewritten if new columns)."""
    rows, header = [], []
    if os.path.isfile(csv_path):
        with open(csv_path) as f:
            r = csv.DictReader(f)
            header = list(r.fieldnames or [])
            rows = list(r)
    new_cols = [k for k in row if k not in header]
    header += new_cols
    rows.append({k: row.get(k, "") for k in header})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def build_output_path(
    output_dir: str, output_path: str, prefix: str, suffix: str, short_name: str
) -> str:
    """
    Construct output filename with prefix, suffix, and short_name.
    """
    base = op.splitext(op.basename(output_path))[0].replace(".nii", "")
    name = base if base in short_name else base + short_name

    parts = [p for p in [prefix, name, suffix] if p]
    filename = "_".join(parts) + ".nii.gz"

    return op.join(output_dir, filename)


def res_tag(res: float) -> str:
    """Resolution tag of the output prefixes: 0.5 -> '05mm', 1 -> '1mm', 0.25 -> '025mm'."""
    return f"{res:g}".replace(".", "") + "mm"


def sym_original(
    output_dir: str,
    output_name: str,
    subject_anomalies: tio.Subject,
    label_file: str):
    """
    Create a symlink to the original label file in the output directory for reference.

    Parameters
    ----------
    output_dir : str
        Output directory where the symlink will be created.
    output_name : str
        Base name for the output files.
    subject_anomalies : tio.Subject
        The subject after anomaly transforms (used for suffix).
    label_file : str
        Path to the original label image file.
    """
    # Create output directory and symlink to the original label
    os.makedirs(output_dir, exist_ok=True)
    original_file = build_output_path(
            output_dir, output_name, "Original", subject_anomalies["suffix"], "st"
        )
    if not os.path.isfile(original_file):
        os.symlink(label_file, original_file)


def metrics_row(info: Dict, pool_info: Dict, c_entry: Dict, tissue_names: Dict[int, str]) -> Dict:
    """One flat row (sample, pool, contrast) for metrics.csv."""
    ci = c_entry["contrast_info"]
    qc = [q["cnr"] for q in (ci.get("qc_pairs") or []) if q.get("cnr") is not None]
    row = {
        "output_name": info["output_name"], "subject": info["subject"], "pool": pool_info["pool"],
        "res_mm": pool_info["res_mm"][0], "contrast": c_entry["contrast"], "image": c_entry["image"],
        "anomaly_transforms": "+".join(p.get("transform", "") for p in info["anomaly_params"]),
        "anomaly_subtypes": "+".join(sorted({str(g.get("subtype", g.get("type"))) for g in info["anomaly_groups"]})),
        "n_lesions": len(info["anomaly_groups"]),
        "contrast_method": ci.get("method", ""), "contrast_delta": ci.get("delta", ""),
        "n_contrast_pairs": len(ci.get("edges", []) or []),
        "min_cnr": round(min(qc), 3) if qc else "",
        "time_s": c_entry["time_s"],
    }
    # local deformation of the anomalies (coarse-grid jacobian of the composed field, per transform)
    fs = [p for p in info["anomaly_params"] if "min_jacobian" in p]
    if fs:
        row["min_jacobian"] = min(p["min_jacobian"] for p in fs)
        row["frac_jacobian_le0"] = max(p.get("frac_jacobian_le0", 0.0) for p in fs)
        row["max_displacement_mm"] = max(p.get("max_displacement_mm", 0.0) for p in fs)
    # connected components of the tissue groups: input, healthy output (HR), healthy output (this pool)
    topo = info.get("topology") or {}
    out_hr = topo.get("output_healthy", topo.get("output", {}))
    for g, st in (topo.get("input") or {}).items():
        row[f"ncc_{g}_in"] = st["n"]
    for g, st in out_hr.items():
        row[f"ncc_{g}_out"] = st["n"]
        row[f"islands_{g}_out_mm3"] = st["islands_mm3"]
    for g, st in (pool_info.get("topology") or {}).items():
        row[f"ncc_{g}_pool"] = st["n"]
    # anomalies against the healthy tissues (HR): volume, components, share per tissue
    tot = (info.get("anomaly_overlap") or {}).get("total")
    if tot:
        row["anomaly_mm3"], row["anomaly_ncc"] = tot["volume_mm3"], tot["n_components"]
        row["anomaly_ncc_small"] = tot.get("n_small_components", 0)
        for t, f in (tot.get("in_tissue") or {}).items():
            row[f"anom_in_{t}"] = f
        for t, f in (tot.get("tissue_hit") or {}).items():
            row[f"anom_hit_{t}"] = f
    for name, vol in pool_info["volumes_tissue_mm3"].items():
        row[f"vol_{name}"] = vol
    drawn = ci.get("means_all") or {}
    for v, m in drawn.items():
        row[f"mu_{tissue_names.get(int(v), v)}"] = m
    for name, st in c_entry["tissue_intensity"].items():
        row[f"img_{name}"] = st["mean"]
    return row
