import argparse
import ast
import configparser
import re
from distutils.util import strtobool
import csv
import json
import logging
import os
import os.path as op
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union
import commentjson
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torchio as tio
from filelock import FileLock, Timeout
import fnmatch

# Local imports
import transforms_class as tf
from transforms_class import (
    OneHotTransform,
)
from transforms_class import RandomMorphologyTransform, RandomLabelsToImageConstraint, LabelTransform
from transforms_class.RandomPerlinIntensity import RandomPerlinIntensity
from transforms_class.GraphContrastLabelsToImage import GraphContrastLabelsToImage
from transforms_class.AnomalyContrastLabelsToImage import AnomalyContrastLabelsToImage
from transforms_class.contrast_graph import contrast_qc, to_discrete
from transforms_class.transformPipeline import TransformPipeline
from torchio_transform.common.anomaly import AnomalyTransform
from torchio_transform.synthmri import ANOMALY_TRANSFORMS
from utils.json import ArrayTensorJSONEncoder
from utils.logger import BLUE, GREEN, RESET, RED, configure_logging
from utils.file import get_parent_path, get_directories, get_files

# Configure logging
logger = logging.getLogger(__name__)
configure_logging(dev_mode=True, module_name=__name__)

# -----------------------------------------------------------------------------
# Data types
# -----------------------------------------------------------------------------
@dataclass
class Args:
    """
    Command line arguments for synthetic subject generation.
    """

    dataset: int
    nb_gen: int
    outputdir: str
    config_filename: str


@dataclass
class DatasetCfg:
    """
    Configuration for a specific dataset/label set.
    """

    subjdir: List[str]


@dataclass
class Config:
    """
    Configuration for the synthetic subject generation.
    """

    transforms: Dict[str, str]
    dataset: Dict[int, DatasetCfg]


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
    return parser.parse_args()

def parse_bool(val, default='False'):

        """
        Parse a value into a boolean using distutils.util.strtobool.

        Parameters
        ----------
        val : Any
            The value to parse as a boolean. Can be a string, int, bool, etc.
        default : str or bool, optional
            The default value to use if val is None, default='False'.

        Returns
        -------
        bool
            The parsed boolean value.
        """
        return bool(strtobool(str(val if val is not None else default)))

# -----------------------------------------------------------------------------
# Configs
# -----------------------------------------------------------------------------

_DEFAULT_LABELS_CSV: Optional[str] = None  # labels_csv of the dataset being loaded (for the anomaly transforms)


def resolve_repo_path(path: str) -> str:
    """Absolute paths are kept; relative ones are relative to the code base (directory of generate.py)."""
    path = path.strip()
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), path)


def parse_config_list(raw: str) -> List[str]:
    """
    Parse a configuration string into a list of strings.

    This utility handles various config file formats:
    - Python list-like strings (e.g. '["a", "b"]')
    - Multi-line strings (one item per line)
    - Comma-separated values (single line)

    Parameters
    ----------
    raw : str
        The raw string from the config file to parse.

    Returns
    -------
    List[str]
        The parsed list of strings, with whitespace stripped.

    """
    if raw.strip().startswith("["):
        res_list = list(ast.literal_eval(raw))
    else:
        res_list = [p.strip() for p in raw.replace("\r", "").splitlines() if p.strip()]
        if len(res_list) == 1 and "," in raw:
            res_list = [p.strip() for p in raw.split(",") if p.strip()]
    return res_list


def load_config(
    config_dir: str, label_set_num: int, anomalies_num: int, filename: str = "configs.ini"
) -> Config:
    """
    Load the configuration for a given label set and transforms from a config file.

    This function reads a config file (INI format) and loads:
    - The transforms section (JSON definitions for each transform pipeline)
    - The dataset section for the specified label set (paths, regex, options)

    Parameters
    ----------
    config_dir : str
        Directory containing the config file and referenced transform files.

    label_set_num : int
        The label set/dataset number to load.

    anomalies_num : int
        The number of anomalies to load.

    filename : str, optional
        Name of the config file, default="configs.ini".

    Returns
    -------
    Config
        A Config dataclass with:
        - transforms: dict of transform pipelines (TorchIO Compose objects)
        - dataset: dict of dataset configuration parameters for the label set

    Raises
    ------
    ValueError
        If the specified dataset section does not exist in the config file.

    """
    cfgp = configparser.ConfigParser()
    
    # Use absolute path directly, otherwise prepend config directory
    if op.isabs(filename):
        config_file = filename
    else:
        config_file = op.join(config_dir, filename)

    if not op.isfile(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    logger.info("Loading configuration from %s%s%s", BLUE, config_file, RESET)
    cfgp.read(config_file)
    global _DEFAULT_LABELS_CSV
    if cfgp.has_section(f"label_set.dataset{label_set_num}"):
        _DEFAULT_LABELS_CSV = resolve_repo_path(cfgp[f"label_set.dataset{label_set_num}"]["labels_csv"])

    # Transforms config
    transforms = {}
    if "transforms" in cfgp:
        for key, path in cfgp["transforms"].items():
            transforms[key] = get_transform_from_json(path)

        if anomalies_num is not None and anomalies_num != 0:
            if cfgp.has_section("anomalies"):
                json_file = cfgp["anomalies"][str(anomalies_num)]
                transforms["anomalies"] = get_transform_from_json(json_file)
                logger.info("%s[Anomalies]%s Loaded anomaly %s from %s%s%s", BLUE, RESET, anomalies_num, BLUE, json_file, RESET)
            else:
                raise ValueError(f"Config file must have an [anomalies] section with keys for each anomaly type, but got {cfgp.sections()}")

            if transforms["anomalies"] is None or (isinstance(transforms["anomalies"], list) and len(transforms["anomalies"]) == 0) or (hasattr(transforms["anomalies"], "transforms") and len(transforms["anomalies"].transforms) == 0):
                raise ValueError(f"Anomalies transform for anomaly type {anomalies_num} is empty or not found in config.")

    # Dataset config
    section = f"label_set.dataset{label_set_num}"
    if not cfgp.has_section(section):
        raise ValueError(
            f"Config for the dataset {label_set_num} must exists (section: {section}), but got {cfgp.sections()}"
        )

    model_config = cfgp[section]
    transforms["preprocessing"] = get_transform_from_json(model_config["preprocessing"])
    
    res_model_config = {
        # relative paths (e.g. labels/RL_All_label_remap.csv) are taken from the code base
        "labels_csv": resolve_repo_path(model_config["labels_csv"]),
        "subject_dir": model_config["subject_dir"],
        "do_erode": model_config["do_erode"],
        "label_set_name": model_config["label_set_name"],
        "synth_col": model_config["synth_col"],
        "add_subregions": parse_bool(model_config.get("add_subregions", 'False')),
        "nb_pool": parse_config_list(model_config.get("nb_pool", 3)), #can be int or a list of int
        "pre_pool_after_preproc_dilate": int(model_config.get("pre_pool_after_preproc_dilate", "0")),
        "directory_path_add_subregions": model_config.get("directory_path_add_subregions", ""),
        "add_subregions_lab": parse_config_list(model_config.get("add_subregions_lab", "")),
        "stratified_column": model_config.get("stratified_column", "Stratified_Tissue_Region"),
    }

    return Config(transforms=transforms, dataset=res_model_config)


def get_label_set_config(label_set_num: int, dataset: Dict) -> Tuple[
    str,  # label_set_name
    List[str],  # subject_files
    Dict[str, int],  # label_name_to_value
    Dict[int, int],  # synth_label_to_tissue
    Dict[int, int],  # synth_label_to_target
]:
    """
    Return the configuration for a given label set.

    Loads label mapping, file lists, and label dictionaries for the specified label set/dataset,
    based on the config/dataset dict.

    Parameters
    ----------
    label_set_num : int
        The number identifying the label set (e.g. 1, 2, 3, 4).
    dataset : Dict
        The dataset configuration dictionary (from config.dataset).

    Returns
    -------
    Tuple[str, List[str], Dict[str, int], Dict[int, int], Dict[int, int], Dict[str, List[str]]]
        label_set_name : str
            Name of the label set/dataset
        subject_files : List[str]
            List of subject file paths
        label_name_to_value : Dict[str, int]
            Mapping from label names to label values
        synth_label_to_tissue : Dict[int, int]
            Mapping from synthetic label to tissue class
        synth_label_to_target : Dict[int, int]
            Mapping from synthetic label to target label

    """
    # ---- Extract dataset parameters ----
    #remove nan, due to empty element, for allen and bigbrain, where we add in the
    #NametargetRegV4 missing labels (skull head vasc dura), so we need to skep them
    # when reading other mapping
    label_set_name = dataset["label_set_name"]
    synth_col = dataset["synth_col"]

    logger.info("Loading label set %s%s%s from %s%s%s", BLUE, label_set_name, RESET, BLUE, dataset["labels_csv"], RESET)
    label_name_column = "Name"
    preprocessing_target_map = None
    df = pd.read_csv(dataset["labels_csv"], comment="#")

    label_name_to_value = {ll["Name"]: int(ll[synth_col]) for _, ll in df.iterrows() if not pd.isna(ll[synth_col])}

    #TODO make it specific in the config not in the code
    if synth_col=='label' : #quick bad hack to know we have new csv AllenLabel

        synth_label_to_tissue = {int(ll[synth_col]): ll["tissueSynth"] for _, ll in df.iterrows() if not pd.isna(ll[synth_col])}
        synth_label_to_target = None # was previously identity, -> meaning no remap
        preprocessing_target_map_name = {ll['tissueRegion_Name']: int(ll['tissueRegion']) for _, ll in df.iterrows() if not pd.isna(ll['tissueRegion'])}  # if not nan in synth_targetRegion
        preprocessing_target_map_name = dict(sorted(preprocessing_target_map_name.items(), key=lambda item: item[1]))
        preprocessing_target_map_to_synth = {int(ll[synth_col]): int(ll['tissueRegion']) for _, ll in  df.iterrows() if not pd.isna(ll['tissueRegion'])}
        preprocessing_target_map = (preprocessing_target_map_name, preprocessing_target_map_to_synth)
    else:
        synth_label_to_tissue = {int(ll[synth_col]): ll["synth_tissu"] for _, ll in df.iterrows() if not pd.isna(ll[synth_col])}

        if label_set_num in [1, 3, 4]: # Case MIDA, Skull and BigBrain datasets
            synth_label_to_target = {int(ll[synth_col]): int(ll[synth_col]) for _, ll in df.iterrows()if not pd.isna(ll[synth_col])}
        elif label_set_num in [2, 5, 6]: # Case Vascular and Allen Brain datasets
            synth_label_to_target = {int(ll[synth_col]): int(ll['synth_target']) for _, ll in df.iterrows() if not pd.isna(ll['synth_target'])}
            preprocessing_target_map_name = {ll['NameTargetRegion']: int(ll['synth_targetRegion']) for _, ll in df.iterrows() if not pd.isna(ll['synth_targetRegion'])} # if not nan in synth_targetRegion
            preprocessing_target_map_name = dict(sorted(preprocessing_target_map_name.items(), key=lambda item: item[1]))
            preprocessing_target_map_to_synth = {int(ll[synth_col]): int(ll['synth_targetRegion']) for _, ll in df.iterrows() if not pd.isna(ll['synth_targetRegion'])}
            preprocessing_target_map = (preprocessing_target_map_name, preprocessing_target_map_to_synth)
        else:
            raise ValueError(f"Label set {label_set_num} not implemented")

    # Link the names of tissue groups to the names of the regions that compose these tissue groups
    label_name_few_to_label_name_all = (
        df.groupby(dataset["stratified_column"])[label_name_column]
        .apply(set)
        .apply(list)
        .dropna()
        .to_dict()
    )

    # --- Get files ---
    logger.info("Getting subject files from %s%s%s", BLUE, dataset["subject_dir"], RESET)
    subject_files = get_files(dataset["subject_dir"],'nii.gz$')

    if len(subject_files) == 0:
        raise ValueError(f"No subject files found in {dataset['subject_dir']}")


    # --- Return all args ---
    args_files_maps = (
        label_set_name,
        subject_files,
        label_name_to_value,
        synth_label_to_tissue,
        synth_label_to_target,
        label_name_few_to_label_name_all,
        preprocessing_target_map
    )
    return args_files_maps


# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------


def get_transfo_short_name(info_dict: dict, order_str: str) -> str:
    """Generate a short code from a transform order string."""
    order = info_dict.get(order_str, "")
    parts = order.split("_")
    return "".join(p[:3] for p in parts)


def add_prefix_to_filenames(
    file_names: Union[str, Sequence[str]], prefix: str
) -> List[str]:
    """
    Prepend a prefix to the basename of each file path.
    """
    paths = [file_names] if isinstance(file_names, str) else list(file_names)
    return [op.join(op.dirname(p), f"{prefix}{op.basename(p)}") for p in paths]


def rescale_affine_corrected(
    affine: np.ndarray,
    shape: Sequence[int],
    zooms: Sequence[float],
    new_shape: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Compute a new affine for resampled image to preserve centering.
    """
    shape = np.array(shape)
    new_shape = np.array(new_shape)

    # Compute the original voxel spacing from the affine
    old_spacing = nib.affines.voxel_sizes(affine)
    # Compute the new scaling matrix for the affine
    scale = affine[:3, :3] * (zooms / old_spacing)

    # Compute the center of the old image in world coordinates
    center_old = nib.affines.apply_affine(affine, (shape - 1) / 2)
    # Compute the center of the new image in world coordinates (using new scale)
    center_new = scale @ ((new_shape - 1) / 2)
    # Compute the translation needed to keep the image centered
    trans = center_old - center_new

    # Return the new affine matrix with updated scale and translation
    return nib.affines.from_matvec(scale, trans)


# -----------------------------------------------------------------------------
# Pool and Resample
# -----------------------------------------------------------------------------


def pool_remap(
    image: Union[tio.LabelMap, tio.ScalarImage],
    pooling_size: int = 2,
    ensure_multiple: Optional[int] = None,
    transform_map: Optional[tio.Transform] = None,
    keep_missing_label: bool = True,
    is_label: bool = True,
) -> Union[Tuple[tio.LabelMap, tio.LabelMap], tio.ScalarImage]:
    """
    Downsample (pool) a label map or scalar image, with optional one-hot remapping for labels.

    For label maps, returns both a pooled binary label map and a multi-channel label map.
    For scalar images, returns the pooled image.

    Parameters
    ----------
    image : tio.LabelMap or tio.ScalarImage
        The input image to downsample (label or scalar).

    pooling_size : int, optional
        The size of the pooling kernel, by default=2.

    ensure_multiple : int, optional
        If set, pad the image to ensure its shape is a multiple of this value, by default=None.

    transform_map : tio.Transform, optional
        An optional transform to apply before pooling, by default=None.

    keep_missing_label : bool, optional
        If True, keep all possible label channels up to the max label, by default=True.

    is_label : bool, optional
        If True, treat the input as a label map; otherwise as a scalar image, by default=True.

    Returns
    -------
    tuple of (tio.LabelMap, tio.LabelMap)
        If is_label is True: (binary_labels, multi_channel_labels)

    tio.ScalarImage
        If is_label is False: the pooled scalar image.

    """
    thot_inv = OneHotTransform(invert_transform=True)
    pool = torch.nn.AvgPool3d(kernel_size=pooling_size, ceil_mode=True)
    tpad = tio.EnsureShapeMultiple(ensure_multiple or pooling_size)

    # Apply optional pre-transform
    image = tpad(transform_map(image)) if transform_map else tpad(image)

    # Get the new affine
    original_shape = np.array(image.shape[1:])
    new_shape = original_shape // pooling_size
    new_voxel_size = nib.affines.voxel_sizes(image.affine) * pooling_size
    new_affine = rescale_affine_corrected(
        image.affine, original_shape, new_voxel_size, new_shape
    )

    if is_label:

        labels = image.data.squeeze(0).int()
        label_values = labels.unique()
        nb_channel = (
            int(label_values.max()) + 1 if keep_missing_label else len(label_values)
        )
        binary_map = torch.zeros([nb_channel, *new_shape])

        # For each label/channel, create a binary mask and pool it
        for channel in range(nb_channel):
            mask = labels == (channel if keep_missing_label else label_values[channel])
            binary_map[channel] = pool(mask.float().unsqueeze(0))[0]

        label_image = tio.LabelMap(tensor=binary_map, affine=new_affine)
        binary = thot_inv(label_image)

        return binary, label_image
    else:
        img = image.data.float().unsqueeze(0)
        down = pool(img)[0]
        return tio.ScalarImage(tensor=down, affine=new_affine)


# -----------------------------------------------------------------------------
# History Recording
# -----------------------------------------------------------------------------


def _serialize_history_entry(entry) -> dict:
    """Convert a history entry (dict or transform object) to a plain serializable dict."""
    if isinstance(entry, dict):
        return {k: str(v) if callable(v) else v for k, v in entry.items()}
    # TorchIO transform object
    name = entry.name
    params = {"name": name}
    for arg in entry.args_names:
        v = getattr(entry, arg, None)
        params[arg] = str(v) if callable(v) else v
    return params


def record_history(
    sample: tio.Subject, idx: Optional[int] = None
) -> Dict[str, Union[List, str]]:
    """
    Extract TorchIO transform history and metrics into a dict.
    Also includes per-stage history from full_history (preprocessing, anomalies,
    spatial, downsampling, label_to_image_intensity) when available.
    """
    infos: Dict[str, Union[List, str]] = {}

    # Get history
    is_batch = not isinstance(sample, tio.Subject)
    history = sample.get("history", []) if is_batch else sample.history
    if not history:
        return {}

    metrics = (
        sample.transforms_metrics if is_batch else sample.get("transforms_metrics", [])
    )

    # Select single entry if batch
    relevant_history = history[idx] if is_batch else history
    relevant_metrics = metrics[idx] if is_batch else metrics

    # Flatten nested metric lists
    if len(relevant_metrics) == 1 and isinstance(relevant_metrics[0], list):
        relevant_metrics = relevant_metrics[0]

    infos["history"] = relevant_history
    infos["metrics"] = relevant_metrics

    # Build a reproducible dict of each transform's parameters
    order = []
    counts: Dict[str, int] = {}
    for entry in relevant_history:
        name = entry["name"] if isinstance(entry, dict) else entry.name
        params = {}
        items = (
            entry.items()
            if isinstance(entry, dict)
            else [(arg, getattr(entry, arg, None)) for arg in entry.args_names]
        )
        for k, v in items:
            params[k] = str(v) if callable(v) else v
        key = f"T_{name}"
        counts[key] = counts.get(key, 0) + 1
        suffix = f"_{counts[key]}" if counts[key] > 1 else ""
        infos[f"{key}{suffix}"] = commentjson.dumps(params, cls=ArrayTensorJSONEncoder)
        order.append(name)

    infos["order"] = "_".join(order)

    if "anomaly_type" in sample:
        infos["order"] += f'_Ano{sample["anomaly_type"]}'

    # -----------------------------------------------------------------------
    # Per-stage full_history (preprocessing, anomalies, spatial, …)
    # -----------------------------------------------------------------------
    full_history = getattr(sample, "full_history", None)
    if full_history:
        for stage_name, stage_data in full_history.items():
            stage_history = stage_data.get("history", [])
            stage_metrics = stage_data.get("metrics", [])
            # Flatten nested metric lists
            if len(stage_metrics) == 1 and isinstance(stage_metrics[0], list):
                stage_metrics = stage_metrics[0]

            # Serialize history entries to plain dicts before JSON-dumping
            serializable_history = [_serialize_history_entry(e) for e in stage_history]
            infos[f"stage_{stage_name}_history"] = commentjson.dumps(
                serializable_history, cls=ArrayTensorJSONEncoder
            )
            infos[f"stage_{stage_name}_metrics"] = commentjson.dumps(
                stage_metrics, cls=ArrayTensorJSONEncoder
            )
            # Per-transform details for this stage
            stage_counts: Dict[str, int] = {}
            for entry in stage_history:
                name = entry["name"] if isinstance(entry, dict) else entry.name
                params = {}
                items = (
                    entry.items()
                    if isinstance(entry, dict)
                    else [(arg, getattr(entry, arg, None)) for arg in entry.args_names]
                )
                for k, v in items:
                    params[k] = str(v) if callable(v) else v
                key = f"stage_{stage_name}_T_{name}"
                stage_counts[key] = stage_counts.get(key, 0) + 1
                sfx = f"_{stage_counts[key]}" if stage_counts[key] > 1 else ""
                infos[f"{key}{sfx}"] = commentjson.dumps(params, cls=ArrayTensorJSONEncoder)

    # Add image path in csv
    for image_key in sample.keys():
        if isinstance(sample[image_key], tio.data.image.LabelMap):
            # Needed because label CombinedLesionTransform
            # Add a str attribute to torchio subject
            infos[f"input_path_{image_key}"] = str(sample[image_key].path)
    return infos


# -----------------------------------------------------------------------------
# Transform Parsing
# -----------------------------------------------------------------------------
def get_transform_from_json(json_file: str) -> tio.Transform:
    """
    Load TorchIO Compose pipeline from a JSON definition.
    
    Parameters
    ----------
    json_file : str
        Path to the JSON file containing the transform definition.

    Returns
    -------
    tio.Transform
        The parsed TorchIO transform pipeline corresponding to the definition.
    """
    logger.info("Loading transform from %s%s%s", BLUE, json_file, RESET)
    with open(json_file, encoding="utf-8") as f:
        data = commentjson.load(f)
    return parse_transform(data["train_transforms"])


def parse_transform(defn: Union[Dict, List]) -> tio.Transform:
    """
    Recursively parse a transform definition (dict or list) into a TorchIO Compose pipeline.
    
    Parameters
    ----------
    defn : dict or list
        The transform definition, which can be:
        - A list of transform definitions (for TransformPipeline)
        - A dict with keys "name", "attributes", and optionally "transforms" for nested transforms.
    
    Returns
    -------
    tio.Transform
        The parsed TorchIO transform pipeline corresponding to the definition.
    """
    # Convert List to TransformPipeline
    if isinstance(defn, list):
        return TransformPipeline([parse_transform(d) for d in defn])

    # Resolve class: torchio, then the new anomaly transforms (torchio_transform), then transforms_class
    if hasattr(tio.transforms, defn["name"]):
        cls = getattr(tio.transforms, defn["name"])
    elif defn["name"] in ANOMALY_TRANSFORMS:
        cls = ANOMALY_TRANSFORMS[defn["name"]]
    else:
        cls = getattr(tf, defn["name"])

    name = defn["name"]
    attrs = defn.get("attributes", {}).copy()
    # anomaly transforms need the label table: default = the labels_csv of the dataset
    if isinstance(cls, type) and issubclass(cls, AnomalyTransform):
        if "labels_csv" in attrs:
            attrs["labels_csv"] = resolve_repo_path(attrs["labels_csv"])
        elif _DEFAULT_LABELS_CSV is not None:
            attrs["labels_csv"] = _DEFAULT_LABELS_CSV

    # Extract transforms
    children = None
    if "transforms" in defn:
        children = defn["transforms"]
    elif "transforms" in attrs:
        children = attrs.pop("transforms")

    # Case : Compose
    if name == "Compose":
        raise ValueError("Compose should be defined as a list of transforms, not as a dict with 'transforms' key.")
        transforms = [parse_transform(t) for t in (children or [])]
        return cls(transforms, **attrs)

    # Case : Oneof
    if name == "OneOf":
        if children is None:
            raise ValueError("OneOf requires 'transforms'")

        # Weighted case
        if isinstance(children, list) and all("prob" in t for t in children):
            transform_dict = {
                parse_transform(t): t["prob"] for t in children
            }
            return cls(transform_dict, **attrs)

        # Uniform case
        transforms = [parse_transform(t) for t in children]
        return cls(transforms, **attrs)

    # Generic transform
    return cls(**attrs)

# -----------------------------------------------------------------------------
# CSV Mapping Utilities
# ----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Main Subject Generation
# add_subregions_labels new version for old one compatibility take add_subregions_labels_v4
# -----------------------------------------------------------------------------
def add_subregions_labels(
        directory_path: str,
        add_subregions_lab: List[str],
        label_image: tio.LabelMap,
        name_map_current: Dict[str, int],
        preprocessing_target_map: Dict[str, int],
        name_col: str = "Name",
        label_col: str = "label",
):

    out_put_label_image = torch.zeros_like(label_image.data)
    target_not_in_subregion = list(preprocessing_target_map.keys())
    if len(directory_path)==0:
        dir_suj, sujname = get_parent_path(str(label_image.path))
        sujname = sujname[:sujname.find('_r025s05_remap')]
        directory_path = get_directories(dir_suj,f"^{sujname}.*region")
        logger.info(f"Processing subregion {BLUE}{directory_path}{RESET}")

    for lab in add_subregions_lab:
        logger.info(f"Processing subregion {BLUE}{lab}{RESET}")
        # File matching between parcel nii and parcel csv
        nii_matches = get_files(directory_path, f"{lab}*.nii.gz")
        csv_matches = get_files(directory_path, f"{lab}*.csv")

        if len(nii_matches) != 1 or len(csv_matches) != 1:
            raise RuntimeError(
                f"{lab}: expected 1 nii + 1 csv, got {nii_matches}, {csv_matches}"
            )

        # Load the label map and CSV for the subregion
        nii_path = nii_matches[0]
        csv_path = csv_matches[0]

        label_to_add_image = tio.LabelMap(nii_path)
        if not (label_to_add_image.shape==label_image.shape):
            tr = tio.Resample(target=label_image)
            label_to_add_image = tr(label_to_add_image)
        df_add = pd.read_csv(csv_path)
        region_to_all_map = {L : name_map_current[N]  for L,N in zip(df_add.label, df_add.Name) }
        source_ids = [ preprocessing_target_map[L]  for L in region_to_all_map.values() ]
        source_ids = list(np.unique(source_ids))
        target_ids = list(region_to_all_map.values())

        # Resolve target IDs and source IDs
        for target_key in target_ids:
            target_not_in_subregion.remove(target_key)

        mask_add = torch.isin(label_image.data, torch.tensor(list(source_ids), device=label_image.data.device))

        # Check if the mask is empty
        if not torch.any(mask_add):
            raise ValueError(f"{lab}: mask is empty")

        label_to_add_image.data[~mask_add] = 0  # Set to zero outside the mask

        # Remap the label map to target IDs
        label_map_image = tio.RemapLabels(region_to_all_map)(label_to_add_image)

        if torch.any(label_map_image.data[mask_add] == 0):
            raise ValueError(f"No assigned value in dilation mask for {lab}")

        # Add the subregion labels to the output label image
        out_put_label_image[mask_add] = label_map_image.data[mask_add]

        # Check for missing target IDs in the output label image
        # but not sure now if missing label is an issue since we map to the exact value (
        #unique_labels_in_image = torch.unique(out_put_label_image)
        #missing_ids = [target_id for target_id in target_ids if target_id not in unique_labels_in_image]

        #if missing_ids:
            # Name of the missing ids
        #    names_missing = [name for name, target_id in name_map_current.items() if target_id in missing_ids]
        #    logger.warning(
        #        f"{RED}{lab}: missing target IDs {missing_ids} Corresponding names {names_missing}{RESET}"
        #    )  # TODO must be a raise error, because it means that the subregion is not added at all, which is a problem for the generation

    # Add remaining target IDs that are not in subregions, and check for overlaps
    if len(target_not_in_subregion)==1 & target_not_in_subregion[0]==0:
        logger.info('all subregion done')

    # Check for continuous labels
    all_values = torch.unique(out_put_label_image.data)
    if not torch.all(torch.diff(all_values) == 1):
        missing_val = []
        for i in range(max(all_values)):
            if i not in all_values:
                missing_val.append(i)
        logger.warning(f"warning : missing labels after adding subregions : {missing_val}")

    label_image.set_data(out_put_label_image)
    return label_image


def resolve_transform_anatomies(
    transform: tio.Transform,
    label_name_to_value: Dict[str, int],
    label_name_few_to_label_name_all: Dict[str, List[str]],
    synth_map: Optional[Dict[int, int]] = None
):
    """
    Recursively resolve anatomical names in transforms to label values using the provided name map and label groupings.

    Parameters
    ----------
    transform : tio.Transform
        The transform to resolve.
    label_name_to_value : Dict[str, int]
        Mapping from anatomical names to label values.
    label_name_few_to_label_name_all : Dict[str, List[str]]
        Mapping from few-shot label names to all corresponding label names.
    synth_map : Optional[Dict[int, int]]
        Optional mapping from label values to synthetic label values (used for remapping in synthesis).

    Returns
    -------
    tio.Transform
        The transform with resolved anatomical names.

    Raises
    ------
    ValueError
        If the transform is not a LabelTransform.
    """
    # ---- Case Compose ----
    if hasattr(transform, "transforms"):
        for t in transform.transforms:
            resolve_transform_anatomies(t, label_name_to_value, label_name_few_to_label_name_all, synth_map)
        return transform

    # ---- Case OneOf ----
    if hasattr(transform, "transforms_dict"):
        for t in transform.transforms_dict.keys():
            resolve_transform_anatomies(t, label_name_to_value, label_name_few_to_label_name_all, synth_map)
        return transform
    # ---- Case LabelToImageConstraint ----
    elif isinstance(transform, (RandomLabelsToImageConstraint, RandomPerlinIntensity, GraphContrastLabelsToImage)):
        transform.resolve_anatomy(label_name_few_to_label_name_all)
        
        transform.resolve_anatomy(label_name_to_value)
        transform.resolve_anatomy(synth_map)

    # ---- Case Transform ----
    elif isinstance(transform, LabelTransform):
        if not isinstance(transform, (RandomMorphologyTransform)):
            # Remapping on the final tissue directly
            transform.resolve_anatomy(label_name_few_to_label_name_all)

        transform.resolve_anatomy(label_name_to_value)

    return transform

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


def reduce_resolution(
    target_map: Dict[int, int],
    subject_spatial: tio.Subject,
    nb_pool: int
) -> Tuple[tio.Subject, tio.LabelMap]:
    """
    Downsample (pool) a subject's label map and remap labels if needed.

    - Remap les labels selon target_map si besoin
    - Pool la carte de labels (binaire et multi-classes)
    - Gère aussi le label sans lésion si présent
    - Copie les attributs utiles (anomalies_labels, suffix)

    Args:
        target_map: dict de remapping label->label
        subject_spatial: subject torchio avec .label
        nb_pool: facteur de pooling

    Returns:
        subject_down: subject torchio avec labels poolés
    """
    # Remap target, only if needed
    if target_map is None:
        target_image = subject_spatial.label
    else:
        if list(target_map.keys()) == list(target_map.values()): #identity stil nothing to do
            target_image = subject_spatial.label
        else:
            target_image = tio.RemapLabels(target_map)(subject_spatial.label)

    # Pool labels and remap
    # ---------------------
    label_bin, label_4d = pool_remap(target_image, pooling_size=nb_pool, ensure_multiple=nb_pool*2)
    subject_down = tio.Subject(label=label_4d, label_bin=label_bin)

    # Down sample the label without lesion too
    if "__label_without_lesion" in subject_spatial:
        if target_map is None:
            target_image = subject_spatial.__label_without_lesion
        else:

            if list(target_map.keys()) == list(target_map.values()):
                target_image = subject_spatial.__label_without_lesion
            else:
                target_image = tio.RemapLabels(target_map)(subject_spatial.__label_without_lesion)
        label_bin_noles, _ = pool_remap(target_image, pooling_size=nb_pool, ensure_multiple=nb_pool*2)
        subject_down.add_image(label_bin_noles, "__label_without_lesionLowRes")


    # herite from extra attribute (used after in label_2_image
    if "anomalies_labels" in subject_spatial:
        subject_down["anomalies_labels"] = subject_spatial["anomalies_labels"]

    if "contrasted_lesion_labels" in subject_spatial:
        subject_down["contrasted_lesion_labels"] = subject_spatial["contrasted_lesion_labels"]
    if "suffix" in subject_spatial:
        subject_down["suffix"] = subject_spatial["suffix"]


    return subject_down


def setup_name_map_current(
    label_name_to_value: Dict[str, int],
    preprocessing_target_map: Optional[Dict[int, int]],
    label_img: tio.LabelMap
) -> Tuple[Dict[str, int], tio.LabelMap]:
    """
    Prepare the current name map for label processing, handling special cases for vascular datasets.

    This function creates a mapping from region names to label values, optionally using a preprocessing target map.
    For vascular datasets, it remaps left and right GM (gray matter) to a single GM label if needed.

    Parameters
    ----------
    label_name_to_value : dict
        Mapping from region names to label values.
    preprocessing_target_map : dict or None
        Optional preprocessing target map (tuple of dicts) for remapping.
    label_img : tio.LabelMap
        The label image object (may be modified).

    Returns
    -------
    Tuple[dict, tio.LabelMap]
        name_map_current : dict
            The prepared mapping from region names to label values.
        label_img : tio.LabelMap
            The (possibly updated) label image.
    """
    name_map_current = label_name_to_value.copy() if preprocessing_target_map is None else preprocessing_target_map[0].copy()
    if preprocessing_target_map is not None:
        # Special case vascular, remap left and right GM
        if "GM" not in name_map_current:
            tmap = tio.RemapLabels({name_map_current["lGM"]: 1, name_map_current["rGM"]: 1})
            label_img = tmap(label_img)  # Concatenate left and right GM
            name_map_current["GM"] = 1
    name_map_current = dict(sorted(name_map_current.items(), key=lambda item: item[1]))
    return name_map_current, label_img
    
def load_subject(
        label_file: str,
        label_name_to_value: Dict[str, int],
        preprocessing_target_map: Optional[Dict[int, int]] = None
    ) -> Tuple[tio.Subject, Dict[str, int]]:
    """
    Load a subject's label image and prepare the name map for label processing.

    Parameters
    ----------
    label_file : str
        Path to the label image file (.nii.gz).
    label_name_to_value : dict
        Mapping from region names to label values.
    preprocessing_target_map : dict or None
        Optional preprocessing target map for remapping.

    Returns
    -------
    Tuple[tio.Subject, dict]
            subject : tio.Subject
                The loaded subject with label image.
            name_map_current : dict
                The prepared mapping from region names to label values.
    """
    label_img = tio.LabelMap(label_file)
    name_map_current, label_img = setup_name_map_current(label_name_to_value, preprocessing_target_map, label_img)
    
    subject = tio.Subject(label=label_img)
    subject["suffix"] = ""
    
    return subject, name_map_current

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

    preprocessing_transform = resolve_transform_anatomies(
        transforms["preprocessing"], name_map_current, label_name_few_to_label_name_all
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

def anomalies_subject(
    preprocessed_subject: tio.Subject,
    transforms: Dict[str, tio.Transform],
    label_name_to_value: Dict[str, int],
    label_name_few_to_label_name_all: Dict[str, str],
) -> Tuple[tio.Subject, Dict[str, int], Dict[str, str], Dict[int, int]]:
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
    Tuple[tio.Subject, dict, dict, dict]
        subject_anomalies : tio.Subject
            The subject after anomaly transforms.
        label_name_to_value : dict
            Updated mapping from region names to label values.
        label_name_few_to_label_name_all : dict
            Updated mapping from short label names to full label names.
        synth_map : dict
            Updated mapping from label values to synthetic tissue classes.
    """
    # -------------------
    # Anomalies transform (optional)
    # -------------------
    if "anomalies" in transforms:
        preprocessed_subject["suffix"] += "Ano"
        logger.info("%s==>%s Starting %sAnomalies%s transforms", GREEN, RESET, BLUE, RESET)
        
        transforms_anomalies = resolve_transform_anatomies(
            transforms["anomalies"], label_name_to_value, label_name_few_to_label_name_all
        )

        subject_anomalies = transforms_anomalies(preprocessed_subject)

        if "anomaly_type" in subject_anomalies:
            logger.info("Anomalies transforms type: %s%s%s", BLUE, subject_anomalies["anomaly_type"], RESET)

    else:
        logger.info("%s==>%s No %sAnomalies%s transforms specified", GREEN, RESET, BLUE, RESET)
        subject_anomalies = preprocessed_subject

    return subject_anomalies, label_name_to_value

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
            output_dir, output_name, "Original", subject_anomalies["suffix"], "test"
        )
    if not os.path.isfile(original_file):
        os.symlink(label_file, original_file)

def write_subject(out_image: str, info1: Dict[str, Union[List, str]]):
    """
    Write the transform history and metadata for a subject to a CSV file.

    Parameters
    ----------
    out_image : str
        Path to the output image file (used to derive CSV path).
    transforms : dict
        Dictionary of transforms (not used directly, but included for compatibility).
    info1 : dict
        Dictionary of transform history and metadata to write.
    """
    # -----------------
    # Write history CSV
    # -----------------
    csv_path = out_image.replace(".nii.gz", ".csv").replace("Sim", "CSV")

    with open(csv_path, "w", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(info1.items())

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
    labels = to_discrete(subject_img["label"].data)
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
    if not isinstance(t, (GraphContrastLabelsToImage, AnomalyContrastLabelsToImage)) or not t.qc:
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


def generation_output_infos(
    subject_img: tio.Subject,
    output_dir: str,
    output_name: str,
    subject_spatial: tio.Subject,
    add_subregions: bool,
    label_name_to_value: Dict[str, int],
    subject_anomalies: tio.Subject,
    label_file: str,
    sujname: str,
    nb_pool: int,
    subject_down: tio.Subject
):
    """
    Save output files and metadata for a generated synthetic subject.

    This function saves label maps, 4D label maps, high-resolution labels, anomaly maps, and metadata CSVs as needed.

    Parameters
    ----------
    subject_img : tio.Subject
        The subject with synthetic image.
    output_dir : str
        Output directory for saving files.
    output_name : str
        Base name for output files.
    subject_spatial : tio.Subject
        Subject after spatial transforms.
    add_subregions : bool
        Whether subregion labels were added.
    label_name_to_value : dict
        Mapping from region names to label values.
    subject_anomalies : tio.Subject
        Subject after anomaly transforms.
    label_file : str
        Path to the original label image file.
    sujname : str
        Subject name (used for anomaly map naming).
    subject_down : tio.Subject
        Subject after downsampling (used for low-resolution label saving).
    """
    # ------------------------
    # Record transform history
    # ------------------------
    info1 = record_history(subject_img)

    short_name = "st"
    # info1.pop("history", None)

    # ---------------
    # Prepare outputs
    # ---------------
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    out_label = build_output_path(
        output_dir, output_name, f"Lab-P{nb_pool}", subject_img["suffix"], short_name
    )
    out_lab4d = build_output_path(
        output_dir, output_name, f"4DLab-P{nb_pool}", subject_img["suffix"], short_name
    )

    out_labHighRes = build_output_path(
        output_dir, output_name, "HRLab", subject_img["suffix"], short_name
    )

    subject_down.label_bin.save(out_label)
    if "__label_without_lesionLowRes" in subject_down:
        out_label_nolesLR = build_output_path(
            output_dir, output_name, f"LowResNoLes_lab-P{nb_pool}", subject_img["suffix"], short_name
        )
        subject_down.__label_without_lesionLowRes.save(out_label_nolesLR)
        
    subject_img.label.save(out_lab4d)

    if not os.path.isfile(out_labHighRes):
        subject_spatial["label"].save(out_labHighRes)
    logger.info("%s==> Save%s label_bin %s%s%s", GREEN, RESET, BLUE, out_label, RESET)
    #logger.info("%s==> Save%s label_4d  %s%s%s", GREEN, RESET, BLUE, out_lab4d, RESET)
    #logger.info("%s==> Save%s label     %s%s%s", GREEN, RESET, BLUE, out_labHighRes, RESET)

    if add_subregions:
        output_csv_label = build_output_path(
            output_dir, output_name, "Names", subject_img["suffix"], short_name)
        if not os.path.isfile(output_csv_label):
            output_csv_label = output_csv_label.replace(".nii.gz", ".csv")
            dff = pd.DataFrame(label_name_to_value.items(), columns=['Name', 'Label'])
            dff.to_csv(output_csv_label, index=False)

    if "lesion_label_values" in subject_anomalies:
        ano_path = build_output_path(
            output_dir, output_name, f"Ano-P{nb_pool}", subject_img["suffix"], short_name
        )
        subject_anomalies["label"].save(ano_path)
        logger.info("%s==> Save%s anomalies label %s%s%s", GREEN, RESET, BLUE, ano_path, RESET)
        add_anomalies_map(sujname, subject_anomalies, output_dir, label_file)

    # Case where we want to save the label without lesion
    if "__label_without_lesion" in subject_spatial:
        out_label_noles = build_output_path(
            output_dir, output_name, "NoLes_lab", subject_img["suffix"], short_name
        )
        if not os.path.isfile(out_label_noles):
            subject_spatial["__label_without_lesion"].save(out_label_noles)
            logger.info("%s==> Saved%s label without lesion %s%s%s", GREEN, RESET, BLUE, out_label_noles, RESET)

    out_image = build_output_path(
        output_dir, output_name, f"Sim-P{nb_pool}", subject_img["suffix"], short_name
    )
    write_subject(out_image, info1)
    return out_image
        
        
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
    label_name_few_to_label_name_all: Dict[str, str] = None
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
        label_img = tio.LabelMap(label_file) 
        name_map_current, label_img = setup_name_map_current(label_name_to_value, preprocessing_target_map, label_img) 
        
    label_name_few_to_label_name_all : Dict[str, str], optional
        Mapping from short label names to full label names (used for remapping in subregions), by default=None.

    Returns
    -------
    tio.Subject
        The transformed subject with anomalies included, for post-processing or tracking.
    """
    full_history = {}

    # ---------------------------
    # Load and preprocess subject
    # ---------------------------
    #transforms["preprocessing"] = resolve_transform_anatomies(
    #    transforms["preprocessing"], label_name_to_value, label_name_few_to_label_name_all
    #)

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
    
    full_history["preprocessing"] = {
        "history": preprocessed_subject.history,
        "metrics": preprocessed_subject.get("transforms_metrics", [])
    }
    
    # ------------------------------
    # Anomalies transform (optional)
    # ------------------------------
    subject_anomalies, label_name_to_value = anomalies_subject(
        preprocessed_subject,
        transforms,
        label_name_to_value,
        label_name_few_to_label_name_all
    )
    
    full_history["anomalies"] = {
        "history": subject_anomalies.history,
        "metrics": subject_anomalies.get("transforms_metrics", [])
    }

    # ----------------------
    # Symlink original label
    # ----------------------
    sym_original(output_dir, output_name, subject_anomalies, label_file)

    # -----------------
    # Spatial transform
    # -----------------
    logger.info("%s==>%s Starting %sSpatial%s transforms", GREEN, RESET, BLUE, RESET)
    subject_spatial = transforms["spatial"](subject_anomalies)
    
    full_history["spatial"] = {
        "history": subject_spatial.history,
        "metrics": subject_spatial.get("transforms_metrics", [])
    }

    # If only label output is requested
    if get_label_only:
        out_label = build_output_path(
            output_dir, output_name, "Lab", subject_spatial["suffix"], "test"
        )
        subject_spatial.label.save(out_label)
        logger.info(
            "%s==> Save%s label only output %s%s%s",
            GREEN,
            RESET,
            BLUE,
            out_label,
            RESET,
        )
        if "__label_without_lesion" in subject_spatial:  # healthy tissue in the same (deformed) geometry
            out_noles = build_output_path(output_dir, output_name, "LabNoLes", subject_spatial["suffix"], "test")
            subject_spatial["__label_without_lesion"].save(out_noles)
            logger.info("%s==> Save%s healthy label %s%s%s", GREEN, RESET, BLUE, out_noles, RESET)
        if "anomaly_params" in subject_anomalies:
            logger.info("Anomaly params: %s", subject_anomalies["anomaly_params"])
        return subject_anomalies

    logger.info("%s==>%s Starting %sDownsampling%s transforms", GREEN, RESET, BLUE, RESET)
    if isinstance(nb_pool,int):
        nb_pools = [nb_pool]
    elif isinstance(nb_pool,list):
        nb_pools = nb_pool
    else:
        qsdf_bad_type_will_not_happen

    lab2img_transform = transforms['label_to_image'].transforms[0]
    if isinstance(lab2img_transform, RandomLabelsToImageConstraint):
        # reset: do not keep the constraints of the previous subject
        lab2img_transform.contrasted_labels = None
    if "contrasted_lesion_labels" in subject_spatial and isinstance(lab2img_transform, RandomLabelsToImageConstraint):
        ccc = {}
        for k,v in subject_spatial.contrasted_lesion_labels.items():
            if isinstance(v,list):
                newv = [synth_map[vv] for vv in v]
            else:
                newv = synth_map[v]
            ccc[synth_map[k]]=newv
        transforms['label_to_image'].transforms[0].contrasted_labels = ccc
        print(f'previous was {subject_spatial.contrasted_lesion_labels} ')
        print(f'After synth map  constrasted set to label_to_image {ccc}')



    for nb_pool in nb_pools:
        #subject_down = reduce_resolution(target_map, subject_spatial, nb_pool)
        subject_down = reduce_resolution(synth_map, subject_spatial, nb_pool)
        if "lesion_label_values" in subject_spatial:
            # anomaly labels in synth values, used by GraphContrastLabelsToImage
            subject_down["anomaly_synth_labels"] = sorted(
                {int(synth_map.get(int(v), int(v))) for v in subject_spatial["lesion_label_values"]})
        if "anomaly_groups" in subject_spatial:
            # one entry per lesion, labels in synth values with their name (role), used by
            # AnomalyContrastLabelsToImage (host tissue + same-lesion contrast)
            subject_down["anomaly_lesions"] = anomaly_lesions_synth(
                subject_spatial["anomaly_groups"], label_name_to_value, synth_map)

        full_history["downsampling"] = {
            "history": subject_down.history,
            "metrics": subject_down.get("transforms_metrics", [])
        }

        # -----------------------
        # Label 2 image transform
        # -----------------------
        logger.info(
            "%s==>%s Starting %sLabel2Image%s transforms contrast %s%s/%s%s", GREEN, RESET, BLUE, RESET, GREEN, 1, nb_out_contrast, RESET
        )

        # synth_map convertion contrasted_lesion_labels


        for num_contrast in range(1, nb_out_contrast + 1):
            #subject_img = lab2img_postprocessed(subject_down, transforms, synth_map)
            subject_img = lab2img_postprocessed_qc(subject_down, transforms)
            if "contrast_qc" in subject_img:
                # written in the generation json as stage_contrast_qc_metrics
                full_history["contrast_qc"] = {"history": [], "metrics": [subject_img["contrast_qc"]]}
            full_history["label_to_image_intensity"] = {
                "history": subject_img.history,
                "metrics": subject_img.get("transforms_metrics", [])
            }
            subject_img.full_history = full_history

            if num_contrast == 1:
                out_image = generation_output_infos(
                    subject_img,
                    output_dir,
                    output_name,
                    subject_spatial,
                    add_subregions,
                    label_name_to_value,
                    subject_anomalies,
                    label_file,
                    sujname,
                    nb_pool,
                    subject_down
                )

            # Replace "_ContrastN.nii.gz" or ".nii.gz" with the new contrast suffix
            out_image = re.sub(r'_Contrast\d+\.nii\.gz|\.nii\.gz', f'_Contrast{num_contrast}.nii.gz', out_image)

            subject_img.synth_mri.save(out_image)
            logger.info("%s==> Save%s synth_mri %s%s%s", GREEN, RESET, BLUE, out_image, RESET)
            if subject_img.get("contrast_info") is not None:
                # intensities drawn per class, hosts, contrasted pairs and gaps (QC / planches)
                info_path = out_image.replace("Sim-P", "ContrastInfo-P").replace(".nii.gz", ".json")
                info = dict(subject_img["contrast_info"])
                if "contrast_qc" in subject_img:
                    info["qc_pairs"] = subject_img["contrast_qc"].get("pairs")
                with open(info_path, "w") as f:
                    json.dump(info, f, indent=1, cls=ArrayTensorJSONEncoder)

def _is_empty_or_missing(path: str) -> bool:
    return (not os.path.exists(path)) or os.path.getsize(path) == 0


def _load_labelmap_with_retries(
    path: str, retries: int = 20, delay: float = 0.25
) -> tio.LabelMap:
    """
    Attempt to load a label map from disk, with retries in case of read failure or missing file.

    Parameters
    ----------
    path : str
        Path to the .nii.gz file to load as a label map.
    retries : int, optional
        Maximum number of retry attempts (default is 20).
    delay : float, optional
        Delay in seconds between retries (default is 0.25).

    Returns
    -------
    tio.LabelMap
        The loaded label map.

    Raises
    ------
    Exception
        Re-raises the last exception encountered during loading, if all retries fail.

    RuntimeError
        If no exception occurred but the file could not be loaded after all retries.

    """
    last_err = None
    for _ in range(retries):
        try:
            if _is_empty_or_missing(path):
                # Still empty or missing -> wait and retry
                time.sleep(delay)
                continue
            return tio.LabelMap(path)

        except Exception as e:  # catch all exceptions during loading
            last_err = e
            time.sleep(delay)

    if last_err is not None:
        raise last_err

    raise RuntimeError(f"Failed to load label map at {path} after retries")


def _atomic_save_labelmap(tensor: torch.Tensor, affine, final_path: str) -> None:
    """
    Save a labelmap atomically by writing to a temporary file and replacing the target.

    Parameters
    ----------
    tensor : torch.Tensor
        Labelmap tensor to save. Can be 3D or 4D; a channel dimension is added if missing.

    affine : array-like
        Affine transformation matrix associated with the image.

    final_path : str
        Destination path for the final .nii.gz file. A temporary file is created
        and atomically renamed to this path.

    Notes
    -----
    Uses a temporary file with process ID and UUID to avoid collisions.
    Ensures atomic replacement on the same filesystem.

    """
    tmp_path = f"{final_path}.tmp-{os.getpid()}-{uuid.uuid4().hex}.nii.gz"

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    tio.LabelMap(tensor=tensor, affine=affine).save(tmp_path)
    logger.info("%s==> Save%s temporary file %s%s%s", GREEN, RESET, BLUE, tmp_path, RESET)

    # Replace atomic in the file system
    os.replace(tmp_path, final_path)


# --- Parallel safe block ---
def add_mask_safely(subject_anomalies: dict, anomalies_path: str, mask: torch.Tensor):
    """
    Safely add an anomaly mask to the anomaly map on disk, with file locking.

    Parameters
    ----------
    subject_anomalies : dict
        Dictionary containing the subject's data. Must include
        ``subject_anomalies['label']`` as a ``tio.LabelMap``.

    anomalies_path : str
        Path to the final anomaly map (.nii.gz).

    mask : torch.Tensor
        Anomaly mask to add. Shape must match the label map
        (3D or 4D with leading channel dimension).
        Converted internally to ``torch.int16``.

    Raises
    ------
    ValueError
        If the mask shape does not match the base anomaly map.

    RuntimeError
        If the file lock cannot be acquired within the timeout.

    """
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)
    mask = mask.to(dtype=torch.int16)

    # Lock file (only one process at a time on this path)
    lock = FileLock(anomalies_path + ".lock")
    try:
        # Increase timeout if necessary when many jobs are writing to the same file
        with lock.acquire(timeout=600):
            # Current effect
            # zero if the file does not exist (or is empty), otherwise load with retries
            if _is_empty_or_missing(anomalies_path):
                base = torch.zeros_like(
                    subject_anomalies["label"].data, dtype=torch.int16
                )
                affine = subject_anomalies["label"].affine

            else:
                lm = _load_labelmap_with_retries(anomalies_path)
                base = lm.data.to(dtype=torch.int16)
                affine = lm.affine

            # Safety: aligning the shapes
            if base.shape != mask.shape:
                raise ValueError(
                    f"Shape mismatch: base {tuple(base.shape)} vs mask {tuple(mask.shape)}"
                )

            # Atomic save
            _atomic_save_labelmap(base + mask, affine, anomalies_path)

    except Timeout as e:
        raise RuntimeError(f"Lock timeout on {anomalies_path}") from e


def add_anomalies_map(
    subject_name: str, subject_anomalies: tio.Subject, output_dir, label_file
):
    """
    Add an anomaly mask to the anomaly map for a given subject, and save label file if needed.

    Parameters
    ----------
    subject_name : str
        Unique identifier for the subject (used in filenames).

    subject_anomalies : tio.Subject
        Subject containing data related to anomaly for the subject.
        Must include:
        - 'label' : a `tio.LabelMap`
        - 'lesion_label_values' : list of label values corresponding to lesions/anomalies
        - 'anomaly_type' : str, used in the output filename

    output_dir : str
        Output directory path where anomaly maps and label maps are saved.

    label_file : str
        Path to the original label map (.nii.gz) to be saved if not already present.

    Notes
    -----
    This function:
    - Builds anomaly and label map paths.
    - Computes the anomaly mask using ``torch.isin``.
    - Saves the label file if not already saved.
    - Calls `add_mask_safely` to add the anomaly mask to the existing map.

    """
    # ---- paths ----
    amaps_dir = op.join(output_dir, "anomaly_maps")
    os.makedirs(amaps_dir, exist_ok=True)

    anomalies_path = op.join(amaps_dir, f"Amap_{subject_name}.nii.gz")
    subject_path = op.join(amaps_dir, f"Lab_{subject_name}.nii.gz")

    # ---- mask of anomalies ----
    if subject_anomalies["lesion_label_values"] is None or len(subject_anomalies["lesion_label_values"]) == 0:
        logger.warning(
            "No lesion label values found for subject %s. No anomalies will be added.", subject_name
        )
        return

    mask = torch.isin(
        subject_anomalies["label"].data,
        torch.tensor(subject_anomalies["lesion_label_values"])
    )

    # ---- save subjects and ano map ----
    if not op.exists(subject_path):
        tio.LabelMap(label_file).save(subject_path)
        logger.info("%s==> Save%s subject %s%s%s", GREEN, RESET, BLUE, subject_path, RESET)

    add_mask_safely(subject_anomalies, anomalies_path, mask)

    logger.info("Subject anomalies map updated %s%s%s", BLUE, anomalies_path, RESET)

        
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
    for ngen in range(nb_example_per_subject):
        for subject_number, label_file in enumerate(files, start=args.subject_idx or 1):
            if subject_number > 1 and len(files) > 1:
                # Reload config for each subject
                # to avoid issues with transforms containing random elements that are not re-instantiated at each generation loop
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
                label_name_few_to_label_name_all=label_name_few_to_label_name_all
            )

if __name__ == "__main__":
    main(parse_args())
