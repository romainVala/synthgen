"""Group mode of RandomMorphologyTransform (full label volumes)."""
import torch

from transforms_class.morphology_groups import dilate_groups, erode_groups, propagate


def _vol():
    v = torch.zeros(20, 20, 20, dtype=torch.int16)
    v[:, :, :] = 3            # "WM"
    v[5:15, 5:15, 5:10] = 1   # "GM" sub-region a
    v[5:15, 5:15, 10:15] = 2  # "GM" sub-region b
    return v


def test_dilate_group_keeps_subregions():
    v = _vol()
    out = dilate_groups(v.clone(), [[1, 2]], iterations=2, within=[3])
    gm = (out == 1) | (out == 2)
    assert gm.sum() > ((v == 1) | (v == 2)).sum()
    # voxels grown next to sub-region a get label a, next to b get b
    assert out[4, 7, 6] == 1 and out[4, 7, 13] == 2
    assert set(out.unique().tolist()) <= {1, 2, 3}


def test_dilate_within_restricts():
    v = _vol()
    out = dilate_groups(v.clone(), [[1, 2]], iterations=3, within=[9])  # no voxel of label 9
    assert torch.equal(out, v)


def test_erode_group_fills_with_within():
    v = _vol()
    out = erode_groups(v.clone(), [[1, 2]], iterations=1, within=[3])
    assert ((out == 1) | (out == 2)).sum() < ((v == 1) | (v == 2)).sum()
    assert out[5, 7, 7] == 3  # border of the group now WM
    assert out[9, 9, 9] == 1  # inside kept


def test_propagate_nearest():
    lab = torch.zeros(1, 1, 7, dtype=torch.int16)
    lab[0, 0, 0], lab[0, 0, 6] = 4, 5
    out = propagate(lab, torch.ones_like(lab, dtype=torch.bool))
    assert out[0, 0, 1] == 4 and out[0, 0, 5] == 5
