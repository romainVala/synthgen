"""Transform JSON definitions -> torchio transforms, and resolution of the anatomical names they use."""
import logging
from typing import Dict, List, Optional, Union

import commentjson
import torchio as tio

import transforms_class as tf
from transforms_class import RandomMorphologyTransform, RandomLabelsToImageConstraint, LabelTransform
from transforms_class.RandomPerlinIntensity import RandomPerlinIntensity
from transforms_class.GraphContrastLabelsToImage import GraphContrastLabelsToImage
from transforms_class.transformPipeline import TransformPipeline
from torchio_transform.common.anomaly import AnomalyTransform
from torchio_transform.synthmri import ANOMALY_TRANSFORMS
from torchio_transform.artifacts import ARTIFACT_TRANSFORMS
from torchio_transform.registration import REGISTRATION_TRANSFORMS
from utils.file import resolve_repo_path
from utils.logger import BLUE, RESET, configure_logging

logger = logging.getLogger(__name__)
configure_logging(dev_mode=True, module_name=__name__)

# labels_csv of the dataset being loaded (default of the anomaly transforms), set by utils.config.load_config
_DEFAULT_LABELS_CSV: Optional[str] = None


def get_default_labels_csv() -> Optional[str]:
    return _DEFAULT_LABELS_CSV


def set_default_labels_csv(path: Optional[str]) -> None:
    """Default labels_csv given to the anomaly transforms that do not set one."""
    global _DEFAULT_LABELS_CSV
    _DEFAULT_LABELS_CSV = path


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

    # Resolve class: the artefact and registration transforms (torchio_transform.artifacts / .registration),
    # torchio, then the new anomaly transforms (torchio_transform), then transforms_class
    if defn["name"] in ARTIFACT_TRANSFORMS:
        cls = ARTIFACT_TRANSFORMS[defn["name"]]
    elif defn["name"] in REGISTRATION_TRANSFORMS:
        cls = REGISTRATION_TRANSFORMS[defn["name"]]
    elif hasattr(tio.transforms, defn["name"]):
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


def resolve_transform_anatomies(
    transform: tio.Transform,
    label_name_to_value: Dict[str, int],
    label_name_few_to_label_name_all: Dict[str, List[str]],
    synth_map: Optional[Dict[int, int]] = None,
    label_table=None,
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
            resolve_transform_anatomies(t, label_name_to_value, label_name_few_to_label_name_all, synth_map, label_table)
        return transform

    # ---- Case OneOf ----
    if hasattr(transform, "transforms_dict"):
        for t in transform.transforms_dict.keys():
            resolve_transform_anatomies(t, label_name_to_value, label_name_few_to_label_name_all, synth_map, label_table)
        return transform
    # ---- Case LabelToImageConstraint ----
    elif isinstance(transform, (RandomLabelsToImageConstraint, RandomPerlinIntensity, GraphContrastLabelsToImage)):
        transform.resolve_anatomy(label_name_few_to_label_name_all)
        
        transform.resolve_anatomy(label_name_to_value)
        transform.resolve_anatomy(synth_map)

    # ---- Case morphology on a full label volume: names -> groups of labels ----
    elif label_table is not None and isinstance(transform, RandomMorphologyTransform):
        transform.resolve_groups(label_table)

    # ---- Case Transform ----
    elif isinstance(transform, LabelTransform):
        if not isinstance(transform, (RandomMorphologyTransform)):
            # Remapping on the final tissue directly
            transform.resolve_anatomy(label_name_few_to_label_name_all)

        transform.resolve_anatomy(label_name_to_value)

    return transform
