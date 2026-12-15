"""Resolution changes of the label maps: pooling (partial volumes / majority label), affine of the pooled grid."""
import logging
from typing import Dict, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from utils.sample_outputs import pad_for_pooling, pool_counts
from utils.tio_compat import affine_array, label_map, scalar_image

logger = logging.getLogger(__name__)


def rescale_affine_corrected(
    affine: np.ndarray,
    shape: Sequence[int],
    zooms: Sequence[float],
    new_shape: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Compute a new affine for resampled image to preserve centering.
    """
    affine = np.asarray(affine, dtype=np.float64)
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


def pool_remap(
    image: Union[tio.LabelMap, tio.ScalarImage],
    pooling_size: int = 2,
    ensure_multiple: Optional[int] = None,
    transform_map: Optional[tio.Transform] = None,
    keep_missing_label: bool = True,
    is_label: bool = True,
    pad_block: Optional[int] = None,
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
        The padding before each axis is a multiple of ``pad_block`` (default ``pooling_size``): the pooled grid
        stays anchored on voxel 0 of the input (see ``pad_for_pooling``).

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
    pool = torch.nn.AvgPool3d(kernel_size=pooling_size, ceil_mode=True)
    # Apply optional pre-transform, then pad (grid anchored on voxel 0)
    image = transform_map(image) if transform_map else image
    image = pad_for_pooling(image, ensure_multiple or pooling_size, pad_block or pooling_size)

    # Get the new affine
    original_shape = np.array(image.shape[1:])
    new_shape = original_shape // pooling_size
    affine = affine_array(image)
    new_voxel_size = nib.affines.voxel_sizes(affine) * pooling_size
    new_affine = rescale_affine_corrected(
        affine, original_shape, new_voxel_size, new_shape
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

        label_image = label_map(binary_map, new_affine)
        # inverse one-hot: majority channel, mapped back to the label value when channels are compacted
        channel = binary_map.argmax(dim=0, keepdim=True)
        if not keep_missing_label:
            channel = label_values.cpu()[channel]
        binary = label_map(channel, new_affine)

        return binary, label_image
    else:
        img = image.data.float().unsqueeze(0)
        down = pool(img)[0]
        return scalar_image(down, new_affine)


def remap_values(data: torch.Tensor, mapping: Dict[int, int]) -> torch.Tensor:
    """Label values remapped through a lookup table (values absent from the map kept)."""
    d = data.long()
    lut = torch.arange(int(max(int(d.max()), max(mapping))) + 1)
    for k, v in mapping.items():
        lut[int(k)] = int(v)
    return lut[d].to(data.dtype)


def reduce_resolution(
    target_map: Dict[int, int],
    subject_spatial: tio.Subject,
    nb_pool: int,
    noles_pooled: Optional[tio.LabelMap] = None,
    ensure_multiple: Optional[int] = None,
    pad_block: Optional[int] = None,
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
    # Remap to the tissue values (lookup table: fast at 0.25 mm) and pool: uint8 voxel counts per
    # tissue (partial volumes = counts / p^3, no float one-hot at full resolution), majority label
    ensure_multiple = ensure_multiple or nb_pool * 2
    pad_block = pad_block or nb_pool
    img = pad_for_pooling(subject_spatial.label, ensure_multiple, pad_block)
    lab = img.data[0]
    if target_map is not None and list(target_map.keys()) != list(target_map.values()):
        lab = remap_values(lab, target_map)
    n_channels = int(lab.max()) + 1
    counts = pool_counts(lab, nb_pool, n_channels)
    shape = np.array(lab.shape)
    affine = affine_array(img)
    new_affine = rescale_affine_corrected(affine, shape, nib.affines.voxel_sizes(affine) * nb_pool,
                                          shape // nb_pool)
    label_4d = label_map(counts, new_affine)
    label_bin = label_map(counts.argmax(dim=0, keepdim=True).to(torch.int16), new_affine)
    subject_down = tio.Subject(label=label_4d, label_bin=label_bin)
    subject_down["pv_scale"] = nb_pool ** 3  # label = uint8 counts, fractions = label / pv_scale

    # Down sample the label without lesion too (tissue values, for the anomaly contrast)
    if noles_pooled is not None:
        lut = noles_pooled.data.clone()
        if target_map is not None:
            lut = remap_values(noles_pooled.data, target_map)
        subject_down.add_image(label_map(lut, affine_array(label_bin)), "__label_without_lesionLowRes")
    elif "__label_without_lesion" in subject_spatial:
        if target_map is None:
            target_image = subject_spatial["__label_without_lesion"]
        else:

            if list(target_map.keys()) == list(target_map.values()):
                target_image = subject_spatial["__label_without_lesion"]
            else:
                target_image = tio.RemapLabels(target_map)(subject_spatial["__label_without_lesion"])
        label_bin_noles, _ = pool_remap(target_image, pooling_size=nb_pool, ensure_multiple=ensure_multiple,
                                        pad_block=pad_block)
        subject_down.add_image(label_bin_noles, "__label_without_lesionLowRes")


    # herite from extra attribute (used after in label_2_image
    if "anomalies_labels" in subject_spatial:
        subject_down["anomalies_labels"] = subject_spatial["anomalies_labels"]

    if "suffix" in subject_spatial:
        subject_down["suffix"] = subject_spatial["suffix"]


    return subject_down
