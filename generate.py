import argparse
import logging
import math
import os
import os.path as op
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchio as tio

# Local imports
from transforms_class.AnomalyContrastLabelsToImage import AnomalyContrastLabelsToImage
from transforms_class.contrast_labels_to_image import ContrastLabelsToImage
from transforms_class.contrast_graph import contrast_qc, to_discrete
from utils.config import get_label_set_config, load_config, tissue_names_from
from utils.transform_parsing import get_default_labels_csv, resolve_transform_anatomies
from utils.resample import pool_remap, reduce_resolution, rescale_affine_corrected
from utils.subject_loading import add_subregions_labels, load_subject
from utils.topology import anomaly_overlap, group_components
from utils.sample_outputs import (append_metrics_row, build_output_path, label_volumes, metrics_row, pool_mode,
                                  res_tag, save_image_int16, save_partial_volumes, sym_original,
                                  tissue_intensity_stats, transform_params, write_info)
from utils.tio_compat import applied_transforms
from utils.logger import BLUE, GREEN, RESET, RED, configure_logging

# Configure logging
logger = logging.getLogger(__name__)
configure_logging(dev_mode=True, module_name=__name__)


# -----------------------------------------------------------------------------
# Args parser
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for synthetic subject generation.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing:
        - dataset (int): labelset dataset.
        - nb_gen (int): number of generated images per subject
        - outputdir (str): directory where transform JSON files are stored
        - config_filename (str): config file name

    """
    parser = argparse.ArgumentParser(description="Batch generate synthetic subjects.")
    parser.add_argument(
        "-d",
        "--dataset",
        help="Dataset IDs corresponding to ids in the config file, default=1",
        default=1,
        type=int,
        required=False,
    )
    
    parser.add_argument(
        "-a",
        "--anomaly_type",
        help="Anomaly type IDs corresponding to ids in the config file, default=1",
        default=None,
        type=int,
        required=False,
    )

    parser.add_argument(
        "-n",
        "--nb_gen",
        help="number of generated images per subject (default=1)",
        default=1,
        type=int,
        required=False,
    )

    parser.add_argument(
        "-o",
        "--outputdir",
        help="output directory where transform JSON files are stored",
        default=".",
        type=str,
        required=False,
    )
    parser.add_argument(
        "-c",
        "--config_filename",
        help="Config filename, default=configs.ini",
        default="configs.ini",
        type=str,
        required=False,
    )

    parser.add_argument(
        "-s",
        "--subject_idx",
        help="Index (1-based) of the subject to generate (optional)",
        default=None,
        type=int,
        required=False,
    )

    parser.add_argument(
        "-z",
        "--nb_contrast",
        help="number of ouput contrast per subject (default 1)",
        default=1,
        type=int,
        required=False,
    )

    parser.add_argument(
        "--get_label_only",
        help="If set, only generate labels without synthetic images",
        action="store_true",
    )
    
    parser.add_argument(
        "--get_nb_subjects",
        help="If set, only return the number of subjects in the dataset",
        action="store_true",
    )
    parser.add_argument(
        "--seed",
        help="seed of the python / numpy / torch random generators (reproducible runs)",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--device",
        help="device of the whole run (cpu, cuda, cuda:1); default $SYNTHGEN_DEVICE, else cuda when available",
        default=None,
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Main Subject Generation
# add_subregions_labels new version for old one compatibility take add_subregions_labels_v4
# -----------------------------------------------------------------------------


def load_and_preprocess_subject(
    label_file: str,
    transforms: Dict[str, tio.Transform],
    label_name_few_to_label_name_all: Dict[str, str],
    pre_pool_after_preproc_dilate: int,
    add_subregions: bool,
    directory_path_add_subregions: str,
    add_subregions_lab: List[str],
    label_name_to_value: Dict[str, int],
    preprocessing_target_map: Optional[Dict[int, int]]
) -> tio.Subject:
    """
    Preprocess a subject's label image using specified transforms and optionally add subregion labels.

    This function applies preprocessing transforms, handles optional pooling/resampling, and adds subregion labels if requested.

    Parameters
    ----------
    subject : tio.Subject
        The subject to preprocess.
    transforms : dict
        Dictionary of preprocessing transforms (must include 'preprocessing').
    name_map_current : dict
        Mapping from region names to label values for anatomy resolution.
    label_name_few_to_label_name_all : dict
        Mapping from short label names to full label names (for subregions).
    pre_pool_after_preproc_dilate : int
        If 2, applies special pooling/resampling for BigBrain dataset.
    add_subregions : bool
        Whether to add subregion labels.
    directory_path_add_subregions : str
        Directory containing subregion label files.
    add_subregions_lab : list of str
        List of subregion labels to add.
    label_name_to_value : dict
        Mapping from region names to label values.
    preprocessing_target_map : dict or None
        Optional preprocessing target map for remapping.

    Returns
    -------
    tio.Subject
        The preprocessed subject with updated label image.
    """
    subject, name_map_current = load_subject(
        label_file=label_file,
        label_name_to_value=label_name_to_value,
        preprocessing_target_map=preprocessing_target_map
    )
    # -----------------------
    # Preprocessing transform
    # -----------------------
    logger.info(
        "%s==>%s Starting %sPreprocessing%s transforms", GREEN, RESET, BLUE, RESET
    )

    # full label volume (tissue_region table, no add_subregions): the morphology names (GM,
    # CSF, Pal, deep_nuclei...) are tissue regions / groups of the full labels -> label groups
    label_table = None
    if preprocessing_target_map is not None and not add_subregions and get_default_labels_csv():
        from torchio_transform.common.labels import LabelTable
        label_table = LabelTable(get_default_labels_csv())
    preprocessing_transform = resolve_transform_anatomies(
        transforms["preprocessing"], name_map_current, label_name_few_to_label_name_all, label_table=label_table
    )
    logger.info("%s[GENERATE]%s Resolved anatomies for preprocessing transforms", GREEN, RESET)
    preprocessed_subject = preprocessing_transform(subject)

    logger.info(
        "%s[GENERATE]%s Preprocessing done -> suffix %s%s%s",
        GREEN,
        RESET,
        BLUE,
        preprocessed_subject["suffix"],
        RESET,
    )
    if pre_pool_after_preproc_dilate==2 :
        # Special case for BigBrain starting label at 0.1 mm, and we want to continue with 0.25mm
        label_bin, _ = pool_remap(preprocessed_subject.label, pooling_size=2, ensure_multiple=4)
        treslice = tio.Resample(target=0.25)
        label_bin = treslice(label_bin)
        preprocessed_subject.remove_image('label')
        preprocessed_subject.add_image(label_bin, 'label')
        print(f"resample image to {label_bin}")

    if add_subregions:
        logger.info("%s==>%s Start adding labels with ass and yep", GREEN, RESET)
        label_img = add_subregions_labels(
            directory_path_add_subregions,
            add_subregions_lab,
            preprocessed_subject.label,
            label_name_to_value, 
            preprocessing_target_map[1]
        )
        
        # Use remove_image/add_image to properly replace the label in the Subject.
        # Direct assignment (subject.label = ...) does not update TorchIO's internal state.
        # This ensures both the attribute and the internal dict are consistent, avoiding subtle bugs downstream.
        preprocessed_subject.remove_image('label')
        preprocessed_subject.add_image(label_img, 'label')
    return preprocessed_subject


def anomaly_lesions_synth(anomaly_groups: List[Dict], label_name_to_value: Dict[str, int],
                          synth_map: Optional[Dict[int, int]]) -> List[Dict]:
    """anomaly_groups (label values) -> [{"type", "subtype", "labels": {synth value: label name}}]."""
    value_to_name = {int(v): k for k, v in label_name_to_value.items()}
    out = []
    for g in anomaly_groups:
        labels = {}
        for v in g.get("labels", {}):
            sv = int(synth_map.get(int(v), int(v))) if synth_map else int(v)
            labels[sv] = value_to_name.get(int(v), str(v))
        out.append({"type": g.get("type"), "subtype": g.get("subtype", g.get("type")), "labels": labels})
    return out


    


def anomalies_subject(
    preprocessed_subject: tio.Subject,
    transforms: Dict[str, tio.Transform],
    label_name_to_value: Dict[str, int],
    label_name_few_to_label_name_all: Dict[str, str],
) -> Tuple[tio.Subject, Dict[str, int]]:
    """
    Apply anomaly transforms to a preprocessed subject, if specified.

    This function applies anomaly transforms (if present in the transforms dict) to the subject, updates suffixes,
    and handles lesion label names and anomaly type attributes.

    Parameters
    ----------
    preprocessed_subject : tio.Subject
        The subject after preprocessing.
    transforms : dict
        Dictionary of transforms (may include 'anomalies').
    label_name_to_value : dict
        Mapping from region names to label values.
    label_name_few_to_label_name_all : dict
        Mapping from short label names to full label names.

    Returns
    -------
    Tuple[tio.Subject, dict]
        subject_anomalies : tio.Subject
            The subject after anomaly transforms.
        label_name_to_value : dict
            Mapping from region names to label values (unchanged).
    """
    # -------------------
    # Anomalies transform (optional)
    # -------------------
    if "anomalies" in transforms:
        preprocessed_subject["suffix"] += "Ano"
        logger.info("%s==>%s Starting %sAnomalies%s transforms", GREEN, RESET, BLUE, RESET)
        
        # anatomical names already resolved in generate_one_subject
        subject_anomalies = transforms["anomalies"](preprocessed_subject)

        if "anomaly_type" in subject_anomalies:
            logger.info("Anomalies transforms type: %s%s%s", BLUE, subject_anomalies["anomaly_type"], RESET)

    else:
        logger.info("%s==>%s No %sAnomalies%s transforms specified", GREEN, RESET, BLUE, RESET)
        subject_anomalies = preprocessed_subject

    return subject_anomalies, label_name_to_value


def lab2img_postprocessed(
    subject_synth: tio.Subject,
    transforms: Dict[str, tio.Transform],
    synth_map: Dict[int, int]
) -> tio.Subject:
    """
    Apply label-to-image synthesis and post-processing transforms to generate a synthetic image.

    This function applies the label-to-image transform, then applies intensity transforms if specified.

    Parameters
    ----------
    transforms_labelToImage : tio.Transform
        Transform to convert label maps to synthetic images.
    subject_synth : tio.Subject
        Subject after spatial transforms.
    transforms : dict
        Dictionary of transforms (may include 'intensity').
    synth_map : dict
        Mapping from label values to synthetic tissue classes.

    Returns
    -------
    tio.Subject
        The subject with synthetic image after all transforms.
    """
    # -----------------------
    # Label 2 image transform
    # -----------------------
    if synth_map is not None:
        subject_synth = tio.RemapLabels(synth_map)(subject_synth)
    else:
        subject_synth = subject_synth

    subject_img = transforms["label_to_image"](subject_synth)
    
    # --------------------
    # Intensity transforms
    # --------------------
    logger.info("%s==>%s Starting %sIntensity%s transforms", GREEN, RESET, BLUE, RESET)
    
    
    if "intensity" in transforms:
        subject_img = transforms["intensity"](subject_img)
    logger.info("%sIntensity%s transforms done -> suffix %s%s%s", GREEN, RESET, BLUE, subject_img["suffix"], RESET)
        
    return subject_img
            
def log_contrast_qc(subject_img: tio.Subject, band: int = 3) -> List[dict]:
    """Rose-like CNR of every adjacent anomaly pair on the final image (logged)."""
    info = subject_img.get("contrast_info")
    if not info or not info.get("edges"):
        return []
    labels = to_discrete(subject_img["label_bin"].data if "label_bin" in subject_img else subject_img["label"].data)
    qc = contrast_qc(subject_img["synth_mri"].data, labels, [tuple(e) for e in info["edges"]], band=band)
    rose = info.get("rose_k")
    logger.info("%s[ContrastQC]%s delta=%.3f%s  (CNR = |median_i - median_j| / sigma_band)", BLUE, RESET,
                info["delta"], f" k_rose={rose:.2f}" if rose else "")
    for q in qc:
        i, j = q["pair"]
        color = GREEN if q["cnr"] >= (rose or 1.0) else RED
        logger.info("%s[ContrastQC]%s %4d-%-4d  mu_drawn %.2f/%.2f  median %.3f/%.3f  sigma %.3f  %sCNR %.2f%s",
                    BLUE, RESET, i, j, info["means"].get(i, float("nan")), info["means"].get(j, float("nan")),
                    q["median"][0], q["median"][1], q["sigma"], color, q["cnr"], RESET)
    return qc


def lab2img_postprocessed_qc(subject_down: tio.Subject, transforms: Dict[str, tio.Transform]) -> tio.Subject:
    """lab2img + intensity, then contrast QC; optional re-draw if a pair is below qc_min_cnr."""
    t = transforms["label_to_image"].transforms[0]
    if subject_down.get("pv_scale") and not isinstance(t, ContrastLabelsToImage) \
            and subject_down.label.data.dtype == torch.uint8:
        # partial volumes as float fractions for the label-to-image transforms that need them
        subject_down.label.set_data(subject_down.label.data.float() / subject_down["pv_scale"])
        subject_down["pv_scale"] = None
    if not isinstance(t, ContrastLabelsToImage) or not t.qc:
        return lab2img_postprocessed(subject_down, transforms, None)
    for attempt in range(t.qc_max_retry + 1):
        subject_img = lab2img_postprocessed(subject_down, transforms, None)
        qc = log_contrast_qc(subject_img, band=t.qc_band)
        min_cnr = min((q["cnr"] for q in qc), default=float("inf"))
        subject_img["contrast_qc"] = {"attempt": attempt, "min_cnr": min_cnr,
                                      "info": subject_img.get("contrast_info"), "pairs": qc}
        if t.qc_min_cnr is None or min_cnr >= t.qc_min_cnr:
            break
        logger.info("%s[ContrastQC]%s min CNR %.2f < %.2f, redraw (%d/%d)", RED, RESET,
                    min_cnr, t.qc_min_cnr, attempt + 1, t.qc_max_retry)
    return subject_img


def resolve_subject_transforms(transforms: Dict[str, tio.Transform], label_name_to_value: Dict[str, int],
                               label_name_few_to_label_name_all: Dict[str, List[str]],
                               synth_map: Optional[Dict[int, int]]) -> None:
    """Anatomical names of the anomaly, label-to-image and intensity transforms -> label values (in place, once)."""
    if "anomalies" in transforms:
        transforms["anomalies"] = resolve_transform_anatomies(
            transforms["anomalies"], label_name_to_value, label_name_few_to_label_name_all
        )
    transforms["label_to_image"] = resolve_transform_anatomies(
        transforms["label_to_image"], label_name_to_value, label_name_few_to_label_name_all, synth_map
    )
    transforms["intensity"] = resolve_transform_anatomies(
        transforms["intensity"], label_name_to_value, label_name_few_to_label_name_all, synth_map
    )


def stage_history(subject: tio.Subject) -> Dict:
    """History and metrics of the transforms applied so far (stored per stage in the sample info)."""
    return {"history": applied_transforms(subject), "metrics": subject.get("transforms_metrics", [])}


def save_hr_labels(subject_spatial: tio.Subject, full_history: Dict, sujname: str, label_file: str,
                   output_name: str, output_dir: str, label_name_to_value: Dict[str, int],
                   topology_in: Optional[Dict] = None, topology_groups: Sequence[str] = ()) -> Tuple[Dict, str]:
    """Save the native resolution labels (with / without anomalies); return the sample info and its path.
    ``topology_in``: components of the tissue groups of the input labels (before the anomalies and the
    spatial transforms), compared with those of the healthy output (``__label_without_lesion``)."""
    t_stage = time.time()
    value_to_name = {int(v): k for k, v in label_name_to_value.items()}
    spacing_hr = tuple(float(v) for v in subject_spatial.label.spacing)
    has_noles = "__label_without_lesion" in subject_spatial
    hr_lab = build_output_path(output_dir, output_name, "HRLab", subject_spatial["suffix"], "st")
    os.makedirs(output_dir, exist_ok=True)
    subject_spatial.label.save(hr_lab)
    if has_noles:
        subject_spatial["__label_without_lesion"].save(
            build_output_path(output_dir, output_name, "HRLabNoLes", subject_spatial["suffix"], "st"))
    logger.info("%s==> Save%s HR labels %s%s%s (%.0f s)", GREEN, RESET, BLUE, hr_lab, RESET, time.time() - t_stage)
    info = {
        "subject": sujname, "label_file": label_file, "output_name": output_name,
        "spacing_hr_mm": spacing_hr, "suffix": subject_spatial["suffix"],
        "transforms": {stage: transform_params(d.get("history")) for stage, d in full_history.items()},
        "anomaly_params": subject_spatial.get("anomaly_params", []),
        "anomaly_groups": subject_spatial.get("anomaly_groups", []),
        "volumes_hr_mm3": label_volumes(subject_spatial.label.data, spacing_hr, value_to_name),
        "volumes_hr_noles_mm3": (label_volumes(subject_spatial["__label_without_lesion"].data, spacing_hr,
                                               value_to_name) if has_noles else None),
        "pools": [],
    }
    if topology_groups:
        t_topo = time.time()
        out_lab = subject_spatial["__label_without_lesion"] if has_noles else subject_spatial.label
        info["topology"] = {"groups": list(topology_groups), "connectivity": 26, "input": topology_in or {},
                            "output_healthy" if has_noles else "output": group_components(
                                out_lab.data, spacing_hr, topology_groups, get_default_labels_csv())}
        info["topology"]["time_s"] = round(time.time() - t_topo, 1)
    if has_noles and info["anomaly_groups"]:  # anomaly volume per healthy tissue, components
        t_ov = time.time()
        info["anomaly_overlap"] = anomaly_overlap(subject_spatial.label.data,
                                                  subject_spatial["__label_without_lesion"].data,
                                                  info["anomaly_groups"], spacing_hr, get_default_labels_csv())
        info["anomaly_overlap"]["time_s"] = round(time.time() - t_ov, 1)
    info_path = build_output_path(output_dir, output_name, "Info", subject_spatial["suffix"], "st").replace(
        ".nii.gz", ".json")
    return info, info_path


def save_pooled_labels(subject_spatial: tio.Subject, nb_pool: int, spacing_hr: Tuple[float, ...], output_name: str,
                       output_dir: str, label_name_to_value: Dict[str, int], synth_map: Dict[int, int],
                       tissue_names: Dict[int, str],
                       topology_groups: Sequence[str] = (), pad_block: Optional[int] = None
                       ) -> Tuple[tio.Subject, Dict, str]:
    """
    Pool the labels by nb_pool and save them: full labels (majority vote, with / without anomalies), tissue labels
    (3D majority + 4D partial volumes). Return the pooled subject (input of the label-to-image transform), the pool
    info and the resolution tag.

    Padding: to a multiple of 2 * pad_block, the padding before each axis a multiple of pad_block (default nb_pool;
    generate gives the lcm of all pool sizes): pooled grids anchored on voxel 0 of the high resolution labels (same
    grid as mrgrid -voxel), nested across pool sizes and covering the same field of view.
    """
    t_pool = time.time()
    pad_block = pad_block or nb_pool
    pad_multiple = 2 * pad_block
    sfx = subject_spatial["suffix"]
    res_mm = tuple(round(sp * nb_pool, 4) for sp in spacing_hr)
    rs = res_tag(res_mm[0])  # e.g. 05mm, 1mm
    # full labels pooled (majority vote), with and without anomalies
    full_p = pool_mode(subject_spatial.label, nb_pool, pad_multiple, rescale_affine_corrected, pad_block=pad_block)
    full_p.save(build_output_path(output_dir, output_name, f"Lab{rs}", sfx, "st"))
    noles_p = None
    if "__label_without_lesion" in subject_spatial:
        noles_p = pool_mode(subject_spatial["__label_without_lesion"], nb_pool, pad_multiple,
                            rescale_affine_corrected, pad_block=pad_block)
        noles_p.save(build_output_path(output_dir, output_name, f"LabNoLes{rs}", sfx, "st"))
    # tissue labels (synth column, with anomalies): 3D majority + 4D partial volumes
    subject_down = reduce_resolution(synth_map, subject_spatial, nb_pool, noles_pooled=noles_p,
                                     ensure_multiple=pad_multiple, pad_block=pad_block)
    subject_down.label_bin.save(build_output_path(output_dir, output_name, f"Tis{rs}", sfx, "st"))
    save_partial_volumes(subject_down.label, nb_pool,
                         build_output_path(output_dir, output_name, f"Tis4D{rs}", sfx, "st"))
    if "lesion_label_values" in subject_spatial:
        subject_down["anomaly_synth_labels"] = sorted(
            {int(synth_map.get(int(v), int(v))) for v in subject_spatial["lesion_label_values"]})
    if "anomaly_groups" in subject_spatial:
        # one entry per lesion, labels in synth values with their name (role), used by
        # AnomalyContrastLabelsToImage (host tissue + same-lesion contrast)
        subject_down["anomaly_lesions"] = anomaly_lesions_synth(
            subject_spatial["anomaly_groups"], label_name_to_value, synth_map)
    logger.info("%s==> Save%s labels P%d (%.0f s)", GREEN, RESET, nb_pool, time.time() - t_pool)
    pool_info = {"pool": nb_pool, "res_mm": res_mm,
                 "volumes_tissue_mm3": label_volumes(subject_down.label_bin.data, res_mm, tissue_names),
                 "contrasts": []}
    if topology_groups:  # components of the pooled healthy labels (what LabNoLes shows)
        pooled = noles_p if noles_p is not None else full_p
        pool_info["topology"] = group_components(pooled.data, res_mm, topology_groups, get_default_labels_csv())
    return subject_down, pool_info, rs


def drawn_tissue_params(subject_img: tio.Subject) -> Optional[Dict[str, Dict[int, float]]]:
    """Exact means / stds of the last label-to-image transform (its history record), else the rounded
    ones of contrast_info (TorchIO 1)."""
    for rec in reversed(applied_transforms(subject_img)):
        params = getattr(rec, "params", None)
        if isinstance(params, dict) and isinstance(params.get("means"), dict):
            return {"means": {int(k): float(v) for k, v in params["means"].items()},
                    "stds": {int(k): float(v) for k, v in params["stds"].items()}}
    ci = subject_img.get("contrast_info") or {}
    if ci.get("means_all"):
        return {"means": {int(k): v for k, v in ci["means_all"].items()},
                "stds": {int(k): v for k, v in ci["stds_all"].items()}}
    return None


def generate_contrast(subject_down: tio.Subject, transforms: Dict[str, tio.Transform], num_contrast: int,
                      nb_out_contrast: int, nb_pool: int, rs: str, output_name: str, output_dir: str,
                      tissue_names: Dict[int, str], first_pool_means: Optional[Dict[int, Dict]] = None) -> Dict:
    """
    One synthetic image of the pooled subject (label-to-image + intensity + contrast QC), saved; return its metrics.

    first_pool_means: None, or (same_contrast_across_pools) contrast number -> tissue means / stds drawn at the
    first pool, imposed on the next pools and filled here at the first pool.
    """
    t_c = time.time()
    logger.info("%s==>%s Starting %sLabel2Image%s P%d contrast %s%d/%d%s", GREEN, RESET, BLUE, RESET,
                nb_pool, GREEN, num_contrast, nb_out_contrast, RESET)
    same_contrast = first_pool_means is not None
    subject_down["imposed_means"] = first_pool_means.get(num_contrast) if same_contrast else None
    subject_img = lab2img_postprocessed_qc(subject_down, transforms)
    if same_contrast and num_contrast not in first_pool_means:
        drawn = drawn_tissue_params(subject_img)
        if drawn is not None:
            first_pool_means[num_contrast] = drawn
    out_image = build_output_path(output_dir, output_name, f"Sim{rs}", subject_img["suffix"],
                                  "st").replace(".nii.gz", f"_Contrast{num_contrast}.nii.gz")
    save_image_int16(subject_img.synth_mri, out_image)
    logger.info("%s==> Save%s synth_mri %s%s%s", GREEN, RESET, BLUE, out_image, RESET)
    # metrics of this contrast
    cinfo = dict(subject_img.get("contrast_info") or {})
    if "contrast_qc" in subject_img:
        cinfo["qc_pairs"] = subject_img["contrast_qc"].get("pairs")
    measured = tissue_intensity_stats(subject_img.synth_mri.data, subject_down.label_bin.data)
    return {
        "contrast": num_contrast, "image": op.basename(out_image),
        # contrast_info is kept once, below (the history record of the contrast transform also holds it)
        "label_to_image": [{k: v for k, v in e.items() if k != "contrast_info"}
                           for e in transform_params(applied_transforms(subject_img))],
        "applied_params": subject_img.get("applied_params", []),
        "contrast_info": cinfo,
        "tissue_intensity": {tissue_names.get(v, str(v)): st for v, st in measured.items()},
        "time_s": round(time.time() - t_c, 1),
    }


def generate_one_subject(
    sujname: str,
    label_file: str,
    transforms: Dict[str, tio.Transform],
    label_name_to_value: Dict[str, int],
    synth_map: Dict[int, int],
    target_map: Dict[int, int],
    preprocessing_target_map: Dict[int, int],
    output_name: str,
    output_dir: str = ".",
    add_subregions: bool = True,
    directory_path_add_subregions: str = "",
    add_subregions_lab: List[str] = None,
    nb_pool: int = 3,
    pre_pool_after_preproc_dilate: int = 0,
    nb_out_contrast: int = 1,
    get_label_only: bool = False,
    label_name_few_to_label_name_all: Dict[str, str] = None,
    topology_groups: Sequence[str] = (),
) -> tio.Subject:
    """
    Generate one synthetic subject (image and labels), apply all transforms, and save outputs to disk.

    This function loads a subject's label image, applies preprocessing, anomaly, spatial, and label-to-image transforms,
    handles subregion label addition, and saves all relevant outputs (labels, images, metadata, anomaly maps).

    Parameters
    ----------
    sujname : str
        Name of the subject (used for logging and output naming).
    label_file : str
        Path to the input label map (.nii.gz).
    transforms : dict
        Dictionary of transforms (keys: 'anomalies', 'spatial', 'label_to_image', 'intensity', etc.).
    label_name_to_value : dict
        Mapping from anatomical structure names (e.g. 'GM', 'WM') to label values.

    synth_map : Dict[int, int]
        Mapping from label values to synthetic tissue classes (used for intensity generation).

    target_map : Dict[int, int]
        Mapping from label values to target label values (used for evaluation).
    preprocessing_target_map : dict or None
        Optional preprocessing target map for remapping.
    output_name : str
        Base name for the output files (without path).

    output_dir : str, optional
        Output directory where results are saved, by default=current directory.

    add_subregions : bool, optional
        Whether to add subregion labels, by default=True.

    directory_path_add_subregions : str, optional
        Directory path where subregion label files are located, by default="".

    add_subregions_lab : List[str], optional
        List of subregion labels to add, by default=None.

    nb_pool : int, optional
        Pooling kernel size for downsampling images and labels, by default=3.

    pre_pool_after_preproc_dilate : int, optional
        If 2, pool by 2 and resample to 0.25 mm after the preprocessing (BigBrain at 0.1 mm), by default=0.

    nb_out_contrast : int, optional
        Number of synthetic contrasts per pool size, by default=1.

    get_label_only : bool, optional
        Only save the native resolution labels and the sample info, by default=False.

    label_name_few_to_label_name_all : Dict[str, str], optional
        Mapping from short label names to full label names (used for remapping in subregions), by default=None.

    topology_groups : sequence of str, optional
        Tissue groups (label table) whose 26-connected components are counted before (input labels) and
        after (healthy output, HR and each pool): Info json ``topology`` and metrics.csv ``ncc_*``, by default none
        (option ``topology_groups = GM`` of the dataset config: ~5 s per group at 0.25 mm).

    Returns
    -------
    tio.Subject
        The transformed subject with anomalies included, for post-processing or tracking.
    """
    resolve_subject_transforms(transforms, label_name_to_value, label_name_few_to_label_name_all, synth_map)

    # Load and preprocess -> anomalies -> spatial transforms
    full_history = {}
    preprocessed_subject = load_and_preprocess_subject(
        label_file,
        transforms,
        label_name_few_to_label_name_all,
        pre_pool_after_preproc_dilate,
        add_subregions,
        directory_path_add_subregions,
        add_subregions_lab,
        label_name_to_value,
        preprocessing_target_map
    )
    full_history["preprocessing"] = stage_history(preprocessed_subject)
    topology_in = (group_components(preprocessed_subject.label.data, preprocessed_subject.label.spacing,
                                    topology_groups, get_default_labels_csv()) if topology_groups else None)

    subject_anomalies, label_name_to_value = anomalies_subject(
        preprocessed_subject,
        transforms,
        label_name_to_value,
        label_name_few_to_label_name_all
    )
    full_history["anomalies"] = stage_history(subject_anomalies)

    sym_original(output_dir, output_name, subject_anomalies, label_file)

    logger.info("%s==>%s Starting %sSpatial%s transforms", GREEN, RESET, BLUE, RESET)
    subject_spatial = transforms["spatial"](subject_anomalies)
    full_history["spatial"] = stage_history(subject_spatial)

    # High resolution labels (after the spatial transforms) + sample info
    info, info_path = save_hr_labels(subject_spatial, full_history, sujname, label_file, output_name, output_dir,
                                     label_name_to_value, topology_in, topology_groups)
    if get_label_only:
        write_info(info_path, info)
        return subject_anomalies

    # Pooled labels and synthetic contrasts, for each pool size
    logger.info("%s==>%s Starting %sDownsampling%s transforms", GREEN, RESET, BLUE, RESET)
    nb_pools = [nb_pool] if isinstance(nb_pool, int) else list(nb_pool)
    tissue_names = tissue_names_from(label_name_to_value, synth_map)
    lab2img_transform = transforms["label_to_image"].transforms[0]
    same_contrast = bool(getattr(lab2img_transform, "same_contrast_across_pools", False))
    first_pool_means: Dict[int, Dict] = {}  # contrast number -> tissue means / stds of the first pool
    pad_block = math.lcm(*nb_pools)  # same padding for all pools: nested grids, same field of view
    for nb_pool in nb_pools:
        t_pool = time.time()
        subject_down, pool_info, rs = save_pooled_labels(subject_spatial, nb_pool, info["spacing_hr_mm"], output_name,
                                                         output_dir, label_name_to_value, synth_map, tissue_names,
                                                         topology_groups, pad_block)
        for num_contrast in range(1, nb_out_contrast + 1):
            c_entry = generate_contrast(subject_down, transforms, num_contrast, nb_out_contrast, nb_pool, rs,
                                        output_name, output_dir, tissue_names,
                                        first_pool_means if same_contrast else None)
            pool_info["contrasts"].append(c_entry)
            append_metrics_row(op.join(output_dir, "metrics.csv"), metrics_row(info, pool_info, c_entry, tissue_names))
        pool_info["time_s"] = round(time.time() - t_pool, 1)
        info["pools"].append(pool_info)
        write_info(info_path, info)
    return subject_anomalies


def log_subject_example(subject_idx, subject_number, total_files, example_num, total_examples):
    """
    Log the subject/example progress message in a consistent format.
    """
    if subject_idx is None:
        logger.info(
            "Subject %s%s/%s%s example : %s%s/%s%s",
            GREEN,
            subject_number,
            total_files,
            RESET,
            GREEN,
            example_num,
            total_examples,
            RESET,
        )
    else:
        logger.info(
            "Subject %s%s%s example : %s%s/%s%s",
            GREEN,
            subject_number,
            RESET,
            GREEN,
            example_num,
            total_examples,
            RESET,
        )

def main(args: argparse.Namespace):
    """
    Run the main entry point for the script.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.

    """
    from torchio_transform.common.fields import default_device, set_device
    set_device(getattr(args, "device", None))
    logger.info("device %s", default_device())
    if getattr(args, "seed", None) is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    # Get configuration
    config = load_config(args.outputdir, args.dataset, args.anomaly_type, args.config_filename)
    nb_example_per_subject = args.nb_gen

    (
        label_set_name,
        files,
        label_name_to_value,
        synth_label_to_tissue,
        synth_label_to_target,
        label_name_few_to_label_name_all,
        preprocessing_target_map
    ) = get_label_set_config(args.dataset, config.dataset)
    
    if args.get_nb_subjects:
        logger.info("Number of subjects found: %d", len(files))
        return

    # Create temporary output_dir name
    tmp_name = op.basename(tempfile.TemporaryDirectory().name)
    output_dir = op.join(args.outputdir, f"generate_{label_set_name}_{tmp_name}")

    if args.subject_idx is not None:
        files = [files[args.subject_idx - 1]]

    if len(files) == 0:
        raise ValueError("No valid subject found.")
    logger.info("Running on %s%d%s subject files", BLUE, len(files), RESET)
    
    # Loop over subjects and generate examples
    first_iteration = True
    for ngen in range(nb_example_per_subject):
        for subject_number, label_file in enumerate(files, start=args.subject_idx or 1):
            if not first_iteration:
                # Reload the config at each generation (new subject or new example of the same subject):
                # generate_one_subject resolves the anatomical names of the transforms in place (synth_map
                # int -> int must be applied once only), and some transforms keep state between calls
                config = load_config(args.outputdir, args.dataset, args.anomaly_type, args.config_filename)
                (
                    label_set_name,
                    files,
                    label_name_to_value,
                    synth_label_to_tissue,
                    synth_label_to_target,
                    label_name_few_to_label_name_all,
                    preprocessing_target_map
                ) = get_label_set_config(args.dataset, config.dataset)
            first_iteration = False

            sujname = f"{label_set_name}_Suj_{subject_number:02}"
            fout = f"gen{ngen + 1:03}_{sujname}.nii.gz"

            logger.info("%s=== Start generation ===%s", GREEN, RESET)
            log_subject_example(args.subject_idx, subject_number, len(files), ngen + 1, nb_example_per_subject)

            logger.info("Label file: %s%s%s", BLUE, label_file, RESET)
            logger.info("Computing base name %s%s%s", BLUE, fout, RESET)

            generate_one_subject(
                sujname,
                label_file,
                config.transforms,
                label_name_to_value,
                synth_label_to_tissue,
                synth_label_to_target,
                preprocessing_target_map,
                fout,
                output_dir=output_dir,
                add_subregions=config.dataset["add_subregions"],
                directory_path_add_subregions=config.dataset[
                    "directory_path_add_subregions"
                ],
                add_subregions_lab=config.dataset["add_subregions_lab"],
                nb_pool=config.dataset["nb_pool"],
                pre_pool_after_preproc_dilate=config.dataset["pre_pool_after_preproc_dilate"],
                nb_out_contrast=args.nb_contrast,
                get_label_only=args.get_label_only,
                label_name_few_to_label_name_all=label_name_few_to_label_name_all,
                topology_groups=config.dataset.get("topology_groups", []),
            )

if __name__ == "__main__":
    main(parse_args())
