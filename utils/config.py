"""Configuration of generate.py: INI config file (transforms, anomalies, label sets) and label tables (CSV)."""
import ast
import configparser
import logging
import os.path as op
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torchio as tio

from utils.file import get_files, resolve_repo_path
from utils.logger import BLUE, RESET, configure_logging
from utils.transform_parsing import get_transform_from_json, set_default_labels_csv

logger = logging.getLogger(__name__)
configure_logging(dev_mode=True, module_name=__name__)

# -----------------------------------------------------------------------------
# Data types
# -----------------------------------------------------------------------------
@dataclass
class Config:
    """
    Configuration for the synthetic subject generation.

    transforms: stage name ('spatial', 'label_to_image', 'intensity', 'anomalies', 'preprocessing') -> transform
    dataset: parameters of the label set section (see load_config)
    """

    transforms: Dict[str, tio.Transform]
    dataset: Dict[str, object]


_TRUE = {"y", "yes", "t", "true", "on", "1"}
_FALSE = {"n", "no", "f", "false", "off", "0"}


def parse_bool(val, default='False'):
    """
    Parse a value into a boolean (same rules as the former distutils.util.strtobool).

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
    text = str(val if val is not None else default).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"invalid truth value {text!r}")


# -----------------------------------------------------------------------------
# Config file
# -----------------------------------------------------------------------------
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
    if cfgp.has_section(f"label_set.dataset{label_set_num}"):
        set_default_labels_csv(resolve_repo_path(cfgp[f"label_set.dataset{label_set_num}"]["labels_csv"]))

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
        "label_table_format": model_config.get("label_table_format", None),
        # tissue groups whose connected components are counted (Info json / metrics.csv), e.g. GM; default none
        "topology_groups": [g for g in parse_config_list(model_config.get("topology_groups", "")) if g],
    }

    return Config(transforms=transforms, dataset=res_model_config)


# -----------------------------------------------------------------------------
# Label tables
# -----------------------------------------------------------------------------
LABEL_TABLE_FORMATS = ("tissue_region", "identity", "target_region")
# former hard-coded choice by dataset number (configs without label_table_format)
_LEGACY_FORMAT_BY_DATASET = {1: "identity", 3: "identity", 4: "identity",
                             2: "target_region", 5: "target_region", 6: "target_region"}


def _label_table_format(dataset: Dict, label_set_num: int) -> str:
    """
    Format of the labels CSV, from the label_table_format option of the label set section:

    - tissue_region : AllenLabel csv (synth_col = label; tissueSynth, tissueRegion, tissueRegion_Name), no target remap
    - identity      : synth_tissu column, target = the synth_col label itself (MIDA, Skull, BigBrain)
    - target_region : synth_tissu, synth_target, NameTargetRegion / synth_targetRegion columns (Vascular, Allen)

    Without the option: tissue_region if synth_col == 'label', else the former choice by dataset number.
    """
    fmt = dataset.get("label_table_format")
    if fmt:
        fmt = fmt.strip()
        if fmt not in LABEL_TABLE_FORMATS:
            raise ValueError(f"label_table_format = {fmt!r}, expected one of {LABEL_TABLE_FORMATS}")
        return fmt
    if dataset["synth_col"] == "label":
        return "tissue_region"
    if label_set_num not in _LEGACY_FORMAT_BY_DATASET:
        raise ValueError(f"Label set {label_set_num}: set label_table_format ({', '.join(LABEL_TABLE_FORMATS)}) "
                         f"in its config section")
    fmt = _LEGACY_FORMAT_BY_DATASET[label_set_num]
    logger.warning("label_table_format not set for dataset %d: using %r (former choice by dataset number), "
                   "add it to the config", label_set_num, fmt)
    return fmt


# synth (tissue) value -> readable name (tissueSynth_Name column), filled by get_label_set_config
SYNTH_TISSUE_NAMES: Dict[int, str] = {}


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
    if "tissueSynth_Name" in df.columns:  # readable names of the tissue values (metrics)
        SYNTH_TISSUE_NAMES.clear()
        SYNTH_TISSUE_NAMES.update({int(r["tissueSynth"]): str(r["tissueSynth_Name"]) for _, r in df.iterrows()
                                   if not pd.isna(r["tissueSynth"])})

    table_format = _label_table_format(dataset, label_set_num)
    if table_format == "tissue_region":  # AllenLabel csv: columns tissueSynth, tissueRegion(_Name)
        synth_label_to_tissue = {int(ll[synth_col]): ll["tissueSynth"] for _, ll in df.iterrows() if not pd.isna(ll[synth_col])}
        synth_label_to_target = None # was previously identity, -> meaning no remap
        preprocessing_target_map_name = {ll['tissueRegion_Name']: int(ll['tissueRegion']) for _, ll in df.iterrows() if not pd.isna(ll['tissueRegion'])}  # if not nan in synth_targetRegion
        preprocessing_target_map_name = dict(sorted(preprocessing_target_map_name.items(), key=lambda item: item[1]))
        preprocessing_target_map_to_synth = {int(ll[synth_col]): int(ll['tissueRegion']) for _, ll in  df.iterrows() if not pd.isna(ll['tissueRegion'])}
        preprocessing_target_map = (preprocessing_target_map_name, preprocessing_target_map_to_synth)
    else:
        synth_label_to_tissue = {int(ll[synth_col]): ll["synth_tissu"] for _, ll in df.iterrows() if not pd.isna(ll[synth_col])}

        if table_format == "identity":  # MIDA, Skull and BigBrain datasets
            synth_label_to_target = {int(ll[synth_col]): int(ll[synth_col]) for _, ll in df.iterrows()if not pd.isna(ll[synth_col])}
        else:  # "target_region": Vascular and Allen Brain datasets (columns synth_target, synth_targetRegion)
            synth_label_to_target = {int(ll[synth_col]): int(ll['synth_target']) for _, ll in df.iterrows() if not pd.isna(ll['synth_target'])}
            preprocessing_target_map_name = {ll['NameTargetRegion']: int(ll['synth_targetRegion']) for _, ll in df.iterrows() if not pd.isna(ll['synth_targetRegion'])} # if not nan in synth_targetRegion
            preprocessing_target_map_name = dict(sorted(preprocessing_target_map_name.items(), key=lambda item: item[1]))
            preprocessing_target_map_to_synth = {int(ll[synth_col]): int(ll['synth_targetRegion']) for _, ll in df.iterrows() if not pd.isna(ll['synth_targetRegion'])}
            preprocessing_target_map = (preprocessing_target_map_name, preprocessing_target_map_to_synth)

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


def tissue_names_from(label_name_to_value: Dict[str, int], synth_map: Optional[Dict[int, int]]) -> Dict[int, str]:
    """Synth (tissue) value -> a readable name (first label name of that tissue, or tissueSynth name)."""
    names = SYNTH_TISSUE_NAMES
    out = {}
    for name, v in label_name_to_value.items():
        t = int(synth_map.get(int(v), int(v))) if synth_map else int(v)
        out.setdefault(t, names.get(t, name))
    return out
