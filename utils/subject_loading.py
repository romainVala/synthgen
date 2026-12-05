"""Loading of a subject label map (name map of the current labels) and addition of subregion labels."""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchio as tio

from utils.file import get_directories, get_files, get_parent_path
from utils.logger import BLUE, RESET, configure_logging

logger = logging.getLogger(__name__)
configure_logging(dev_mode=True, module_name=__name__)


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
