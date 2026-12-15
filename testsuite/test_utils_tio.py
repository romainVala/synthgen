"""utils/ (resample, sample_outputs, subject_loading, tio_compat) on the phantom, TorchIO 1.x and 2.x."""
import json

import nibabel as nib
import numpy as np
import pytest
import torch
import torchio as tio

from testsuite.phantom import WM, phantom_subject
from utils.resample import pool_remap, reduce_resolution, rescale_affine_corrected
from utils.sample_outputs import (pad_for_pooling, pool_mode, save_image_int16, save_partial_volumes, transform_params,
                                  write_info)
from utils.subject_loading import load_subject
from utils.tio_compat import TIO2, affine_array, applied_transforms, label_map, scalar_image

P = 2


@pytest.fixture()
def subject():
    return phantom_subject(shape=(40, 44, 40))


def _tissue_map(subject):
    """Every phantom label -> a small tissue value (pairs merged), as the synth column does."""
    values = sorted(int(v) for v in subject["label"].data.unique())
    return {v: (v + 1) // 2 if v else 0 for v in values}


def test_compat_images():
    t = torch.zeros(1, 4, 4, 4)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    lab = label_map(t.to(torch.int16), aff)
    img = scalar_image(t, aff)
    assert isinstance(lab, tio.LabelMap) and isinstance(img, tio.ScalarImage)
    assert lab.data.shape == (1, 4, 4, 4)
    np.testing.assert_allclose(affine_array(lab), aff)
    assert affine_array(img).dtype == np.float64


def test_subject_metadata_access(subject):
    subject["suffix"] = ""
    subject["suffix"] += "Ano"
    assert subject["suffix"] == "Ano"
    assert "suffix" in subject
    assert subject.get("missing", 1) == 1
    assert subject.get("label") is subject.label


def test_reduce_resolution(subject):
    tmap = _tissue_map(subject)
    subject["suffix"] = "Ano"
    subject["anomalies_labels"] = [1, 2]
    down = reduce_resolution(tmap, subject, P)
    counts, lab_bin = down["label"].data, down["label_bin"].data
    assert counts.dtype == torch.uint8
    assert counts.shape[1:] == tuple(s // P for s in subject["label"].data.shape[1:])
    assert torch.all(counts.sum(0) == P ** 3)
    assert torch.equal(lab_bin[0].long(), counts.argmax(0))
    assert int(lab_bin.max()) == max(tmap.values())
    assert down["pv_scale"] == P ** 3
    assert down["suffix"] == "Ano" and down["anomalies_labels"] == [1, 2]
    np.testing.assert_allclose(nib.affines.voxel_sizes(affine_array(down["label"])), [P] * 3)


def test_reduce_resolution_noles(subject):
    tmap = _tissue_map(subject)
    subject["__label_without_lesion"] = label_map(subject["label"].data.clone(), affine_array(subject["label"]))
    down = reduce_resolution(tmap, subject, P)
    noles = down["__label_without_lesionLowRes"].data
    assert noles.shape == down["label_bin"].data.shape
    # no lesion: the healthy pooled tissue agrees with the majority label almost everywhere
    assert (noles.long() == down["label_bin"].data.long()).float().mean() > 0.95

    noles_p = pool_mode(subject["__label_without_lesion"], P, P * 2, rescale_affine_corrected)
    down2 = reduce_resolution(tmap, subject, P, noles_pooled=noles_p)
    assert down2["__label_without_lesionLowRes"].data.shape == down2["label_bin"].data.shape


def test_pool_remap_and_pool_mode_agree(subject):
    binary, multi = pool_remap(subject["label"], pooling_size=P, ensure_multiple=P * 2)
    mode = pool_mode(subject["label"], P, P * 2, rescale_affine_corrected)
    assert binary.data.shape == mode.data.shape
    np.testing.assert_allclose(affine_array(binary), affine_array(mode))
    assert torch.equal(binary.data[0].long(), multi.data.argmax(0))
    assert (binary.data.long() == mode.data.long()).float().mean() > 0.95


def _oblique_label(shape):
    rot = nib.eulerangles.euler2mat(0.3, -0.2, 0.1)
    aff = np.eye(4)
    aff[:3, :3] = rot * 0.25
    aff[:3, 3] = [-30.1, 20.3, 5.7]
    return label_map(torch.randint(0, 5, (1,) + shape, dtype=torch.int16), aff), aff


@pytest.mark.parametrize("p", [2, 4])
def test_pooled_grid_anchored_on_voxel0(p):
    """Whatever the shape, the pooled voxel k covers input voxels [p*k, p*k+p-1] (up to whole blocks of padding),
    i.e. the grid of mrgrid -voxel / tio.Resample / sitk.BinShrink when the size is a multiple of p."""
    shape = (4 * p + 0, 4 * p + 1, 5 * p + p // 2)
    lab, aff = _oblique_label(shape)
    out = pool_mode(lab, p, 2 * p, rescale_affine_corrected, pad_block=p)
    first = (np.linalg.inv(aff) @ affine_array(out) @ [0, 0, 0, 1])[:3]  # in input voxels
    blocks = (first - (p - 1) / 2) / p
    np.testing.assert_allclose(blocks, np.round(blocks), atol=1e-6)
    assert all(s % 2 == 0 for s in out.data.shape[1:])
    # the input sits unchanged in the padded volume, after whole blocks of background
    before = (-np.round(blocks) * p).astype(int)
    padded = pad_for_pooling(lab, 2 * p, p).data
    assert torch.equal(padded[:, before[0]:before[0] + shape[0], before[1]:before[1] + shape[1],
                              before[2]:before[2] + shape[2]], lab.data)


def test_pools_nested():
    """Pools 2 and 4 with the same padding (generate: pad_block = lcm of the pool sizes): same field of view,
    each 4-voxel equals 2x2x2 2-voxels, and its counts are the sum of theirs."""
    lab, aff = _oblique_label((37, 42, 44))
    subject = tio.Subject(label=lab)
    tmap = {v: v for v in range(5)}
    d2 = reduce_resolution(tmap, subject, 2, ensure_multiple=8, pad_block=4)
    d4 = reduce_resolution(tmap, subject, 4, ensure_multiple=8, pad_block=4)
    s2, s4 = np.array(d2["label"].data.shape[1:]), np.array(d4["label"].data.shape[1:])
    np.testing.assert_array_equal(s2, 2 * s4)
    a2, a4 = affine_array(d2["label"]), affine_array(d4["label"])
    np.testing.assert_allclose(a4 @ [0, 0, 0, 1], (a2 @ [0.5, 0.5, 0.5, 1]), atol=1e-9)
    np.testing.assert_allclose(a4[:3, :3], 2 * a2[:3, :3], atol=1e-12)
    c2 = d2["label"].data.long()
    summed = c2.reshape(c2.shape[0], s4[0], 2, s4[1], 2, s4[2], 2).sum((2, 4, 6))
    assert torch.equal(summed, d4["label"].data.long())


@pytest.mark.skipif(TIO2, reason="reference: the TorchIO 1 OneHotTransform inversion")
def test_pool_remap_matches_onehot_inverse(subject):
    from transforms_class import OneHotTransform

    binary, multi = pool_remap(subject["label"], pooling_size=P, ensure_multiple=P * 2)
    ref = OneHotTransform(invert_transform=True)(label_map(multi.data.clone(), affine_array(multi)))
    assert torch.equal(binary.data.long(), ref.data.long())


def test_saved_files(subject, tmp_path):
    down = reduce_resolution(_tissue_map(subject), subject, P)
    pv = tmp_path / "Tis4D.nii.gz"
    save_partial_volumes(down["label"], P, str(pv))
    nii = nib.load(pv)
    np.testing.assert_allclose(nii.affine, affine_array(down["label"]))
    frac = np.moveaxis(nii.get_fdata(), -1, 0)
    np.testing.assert_allclose(frac, down["label"].data.numpy() / P ** 3, atol=1e-6)

    img = scalar_image(torch.rand(1, 8, 8, 8) * 3 - 1, np.diag([0.5, 0.5, 0.5, 1.0]))
    out = tmp_path / "Sim.nii.gz"
    save_image_int16(img, str(out))
    back = nib.load(out)
    np.testing.assert_allclose(back.affine, affine_array(img))
    np.testing.assert_allclose(back.get_fdata(), img.data[0].numpy(), atol=3 / 32767)


def test_transform_params_from_history(subject, tmp_path):
    out = tio.RemapLabels({int(WM[0]): 1})(subject)
    params = transform_params(applied_transforms(out))
    assert params[-1]["name"] == "RemapLabels"
    write_info(str(tmp_path / "info.json"), {"transforms": params})  # json-serializable
    assert json.load(open(tmp_path / "info.json"))["transforms"][-1]["name"] == "RemapLabels"


def test_load_subject(subject, tmp_path):
    path = tmp_path / "lab.nii.gz"
    subject["label"].save(str(path))
    loaded, name_map = load_subject(str(path), {"WM": int(WM[0])})
    assert loaded["suffix"] == ""
    assert name_map == {"WM": int(WM[0])}
    assert torch.equal(loaded["label"].data.long(), subject["label"].data.long())
