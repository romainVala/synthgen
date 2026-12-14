"""Full label map of a subject: tissueRegion map + the subregion maps of ``<subject>_region/`` (no transform).

The tissueRegion map (``<subject>_r025s05_remap_tissueRegion_*.nii.gz``, one value per tissue) is replaced
voxel-wise by the fine labels of the region files ``*crop_<region>.nii.gz`` + ``csv_reg_<region>.csv``
(``label, Name``; the names are those of the label table). Each fine label is written only on the voxels of
its own tissue (``tissueRegion`` column) or of the main tissue of its region file: the region maps are
dilated, this keeps them inside their tissue, and a label whose tissue changed in the table after the maps
were made (e.g. the lateral geniculate nucleus, region file WM, tissue Thal) still lands. Region files are
applied in the given order, later ones win. Cropped region files are pasted back on the full grid.

Checks: every non-background voxel gets a fine label. A few unlabelled voxels of a tissue (region maps not
covering it, at most ``--fill-max`` per tissue) take the label of the nearest labelled voxel of the same tissue
(counted in the json report); more is an error.

    python regroup_subregions.py LABEL_MAP --table labels/RL_All_label_remap.csv \
        --regions CSF WM Cereb Head GM Thal deep_nuclei Skull -o OUT_DIR
"""
import argparse
import glob
import json
import logging
import os
import re
import time

import nibabel as nib
import numpy as np
import pandas as pd

logger = logging.getLogger("regroup")

VASCULAR_REGIONS = ["CSF", "WM", "Cereb", "Head", "GM", "Thal", "deep_nuclei", "Skull"]


def region_dir(label_map: str) -> str:
    """``<dir>/<subject>_region`` of ``<dir>/<subject>_r025...nii.gz``."""
    d, f = os.path.split(label_map)
    suj = re.split(r"_r0\d\d", f)[0]
    out = os.path.join(d, f"{suj}_region")
    if not os.path.isdir(out):
        raise FileNotFoundError(out)
    return out


def paste(img: nib.Nifti1Image, ref: nib.Nifti1Image) -> np.ndarray:
    """Data of ``img`` on the grid of ``ref`` (same axis-aligned voxel size, integer offset)."""
    data = np.asarray(img.dataobj)
    if img.shape == ref.shape and np.allclose(img.affine, ref.affine, atol=1e-3):
        return data
    a, r = img.affine, ref.affine
    if not np.allclose(a[:3, :3], r[:3, :3], atol=1e-4):  # same voxel axes (oblique allowed)
        raise ValueError(f"{img.get_filename()}: grid not compatible with the label map")
    off = np.linalg.solve(r[:3, :3], a[:3, 3] - r[:3, 3])
    if not np.allclose(off, np.round(off), atol=1e-2):
        raise ValueError(f"{img.get_filename()}: non-integer offset {off}")
    off = np.round(off).astype(int)
    out = np.zeros(ref.shape, dtype=data.dtype)
    src, dst = [], []
    for o, n_img, n_ref in zip(off, img.shape, ref.shape):
        lo, hi = max(o, 0), min(o + n_img, n_ref)
        dst.append(slice(lo, hi))
        src.append(slice(lo - o, hi - o))
    out[tuple(dst)] = data[tuple(src)]
    return out


def fill_nearest(out: np.ndarray, tissue: np.ndarray, t: int, fill_max: int) -> int:
    """Unlabelled voxels of tissue ``t`` take the fine label of the nearest labelled voxel of the same tissue
    (only if they are at most ``fill_max`` voxels); returns the number filled."""
    from scipy.ndimage import distance_transform_edt
    gap = (tissue == t) & (out == 0)
    n = int(gap.sum())
    if n == 0 or n > fill_max:
        return 0
    idx = np.argwhere(tissue == t)
    lo, hi = idx.min(0), idx.max(0) + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    o, g = out[box], gap[box]
    src = (tissue[box] == t) & (o > 0)
    if not src.any():
        return 0
    _, near = distance_transform_edt(~src, return_indices=True)
    o[g] = o[tuple(ix[g] for ix in near)]
    return n


def regroup(label_map: str, table: pd.DataFrame, regions, region_path: str = None, fill_max: int = 0):
    ref = nib.load(label_map)
    tissue = np.asarray(ref.dataobj).astype(np.int16)
    region_path = region_path or region_dir(label_map)
    by_name = table.set_index("Name")
    n_tissue = int(max(table["tissueRegion"].max(), tissue.max())) + 1
    out = np.zeros(tissue.shape, dtype=np.int16)
    report = {"label_map": label_map, "region_dir": region_path, "regions": {}}
    for reg in regions:
        nii = [f for f in glob.glob(os.path.join(region_path, "*.nii.gz")) if re.search(rf"crop_{reg}\.nii\.gz$", f)]
        csv = os.path.join(region_path, f"csv_reg_{reg}.csv")
        if len(nii) != 1 or not os.path.isfile(csv):
            raise FileNotFoundError(f"{reg}: {nii}, {csv}")
        df = pd.read_csv(csv)
        missing = [n for n in df.Name if n not in by_name.index]
        if missing:
            raise ValueError(f"{reg}: names not in the table: {missing}")
        values = by_name.loc[df.Name, "label"].astype(int).to_numpy()
        tissues = by_name.loc[df.Name, "tissueRegion"].astype(int).to_numpy()
        main = int(pd.Series(tissues).mode()[0])
        code_max = int(df.label.max())
        lut = np.zeros(code_max + 1, dtype=np.int16)
        lut[df.label.to_numpy()] = values
        allowed = np.zeros((code_max + 1, n_tissue), dtype=bool)
        allowed[df.label.to_numpy(), tissues] = True
        allowed[df.label.to_numpy(), main] = True
        allowed[0, :] = False
        codes = paste(nib.load(nii[0]), ref)
        unknown = sorted(set(np.unique(codes).tolist()) - set(df.label.tolist()) - {0})
        if unknown:
            raise ValueError(f"{reg}: codes {unknown} of {nii[0]} not in {csv}")
        m = allowed[codes, tissue]
        out[m] = lut[codes[m]]
        report["regions"][reg] = {"file": os.path.basename(nii[0]), "main_tissue": main, "voxels": int(m.sum()),
                                  "other_tissue_labels": sorted(set(by_name.loc[df.Name[tissues != main], "label"]
                                                                    .astype(int).tolist()))}
        logger.info("%s: %d voxels (main tissue %d)", reg, int(m.sum()), main)
    names = table.drop_duplicates("tissueRegion").set_index("tissueRegion")["tissueRegion_Name"]
    gap = (tissue > 0) & (out == 0)
    report["filled_nearest_per_tissue"] = {}
    if fill_max and gap.any():
        for t in np.unique(tissue[gap]).tolist():
            n = fill_nearest(out, tissue, int(t), fill_max)
            if n:
                report["filled_nearest_per_tissue"][str(names.get(int(t), t))] = n
        gap = (tissue > 0) & (out == 0)
    report["unlabelled_per_tissue"] = {str(names.get(int(t), t)): int(c)
                                       for t, c in zip(*np.unique(tissue[gap], return_counts=True))}
    vals, counts = np.unique(out, return_counts=True)
    report["n_labels"] = int((vals > 0).sum())
    report["absent_table_labels"] = sorted(set(table.label.astype(int)) - set(vals.tolist()) - {0})
    return nib.Nifti1Image(out, ref.affine, ref.header), report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("label_maps", nargs="+")
    p.add_argument("--table", required=True)
    p.add_argument("--regions", nargs="+", default=VASCULAR_REGIONS)
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--suffix", default="_r025_label_full")
    p.add_argument("--fill-max", type=int, default=100000,
                   help="per tissue, at most this many unlabelled voxels are filled by nearest neighbour (0: none)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    table = pd.read_csv(a.table, comment="#").dropna(subset=["label", "tissueRegion"])
    os.makedirs(a.out_dir, exist_ok=True)
    for f in a.label_maps:
        t0 = time.time()
        img, rep = regroup(f, table, a.regions, fill_max=a.fill_max)
        suj = re.split(r"_r0\d\d", os.path.basename(f))[0]
        out = os.path.join(a.out_dir, f"{suj}{a.suffix}.nii.gz")
        img.header.set_data_dtype(np.int16)
        nib.save(img, out)
        rep.update(output=out, table=os.path.abspath(a.table), time_s=round(time.time() - t0, 1))
        with open(out.replace(".nii.gz", "_regroup.json"), "w") as fh:
            json.dump(rep, fh, indent=1)
        bad = rep["unlabelled_per_tissue"]
        logger.info("%s -> %s : %d labels, unlabelled %s, %.0fs", suj, out, rep["n_labels"], bad or "none",
                    rep["time_s"])
        if bad:
            logger.error("%s: voxels without fine label %s", suj, bad)


if __name__ == "__main__":
    main()
