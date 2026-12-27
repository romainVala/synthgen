"""Anomaly / deformation transforms on TorchIO v2 (synthetic phantom).

Runs on $SYNTHGEN_DEVICE, else on the GPU when there is one (the transforms and helpers of
torchio_transform/common follow this one setting, see fields.set_device).
"""
import os

import pytest
import torch

tio = pytest.importorskip("torchio")
if not hasattr(tio, "SubjectsBatch"):
    pytest.skip("needs TorchIO v2", allow_module_level=True)

from testsuite.phantom import LABELS_CSV, phantom_subject  # noqa: E402
from torchio_transform.synthmri import (  # noqa: E402
    DeformTissue, MSLesions, PeriventricularLesions, PushingAnomaly, StrokeLesion, WMHyperintensities,
)

DEVICE = os.environ.get("SYNTHGEN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CPU = {"labels_csv": LABELS_CSV}


@pytest.fixture(scope="module")
def subject():
    return phantom_subject()


def _check_outputs(out, subject):
    assert isinstance(out, tio.Subject)
    assert out["label"].data.shape == subject["label"].data.shape
    assert "__label_without_lesion" in out
    assert out["__label_without_lesion"].data.shape == subject["label"].data.shape
    assert out.metadata["anomaly_params"]
    hist = out.applied_transforms[-1]
    assert set(hist.params) == {"seed"}
    return hist.params["seed"]


@pytest.mark.parametrize("make", [
    lambda: PushingAnomaly(type="metastasis", **CPU),
    lambda: PushingAnomaly(type="all", **CPU),
    lambda: MSLesions(type="classic", **CPU),
    lambda: PeriventricularLesions(**CPU),
    lambda: WMHyperintensities(type="fazekas2", **CPU),
    lambda: StrokeLesion(type="lacunar", **CPU),
    lambda: DeformTissue(type="ventricles_push", **CPU),
], ids=["metastasis", "tumor_all", "ms", "periventricular", "wmh", "stroke_lacunar", "deform"])
def test_runs_and_records_seed(make, subject):
    t = make()
    # fixed stream: some draws leave the small phantom unchanged (e.g. ~1/4 of the periventricular ones)
    torch.manual_seed(1)
    out = t(subject)
    _check_outputs(out, subject)
    assert not torch.equal(out["label"].data, subject["label"].data)  # something was inserted / moved
    assert "__label_without_lesion" not in subject  # input untouched (copy=True)


def test_replay_with_params_is_exact(subject):
    t = PushingAnomaly(type="metastasis", **CPU)
    out = t(subject)
    seed = out.applied_transforms[-1].params["seed"]
    again = t.apply_with_params(subject, {"seed": seed})
    assert torch.equal(out["label"].data, again["label"].data)
    assert again.metadata["anomaly_params"][-1]["seed"] == seed


def test_global_torch_seed_reproducible(subject):
    t = MSLesions(type="classic", **CPU)
    torch.manual_seed(3)
    a = t(subject)
    torch.manual_seed(3)
    b = t(subject)
    assert torch.equal(a["label"].data, b["label"].data)


def test_chain_keeps_previous_anomalies(subject):
    chain = tio.Compose([PushingAnomaly(type="metastasis", **CPU), MSLesions(type="classic", **CPU)])
    out = chain(subject)
    names = [p["transform"] for p in out.metadata["anomaly_params"]]
    assert names == ["PushingAnomaly", "MSLesions"]
    assert len(out.applied_transforms) == 2


def test_work_grid_at_half_mm():
    """Labels finer than work_spacing_mm: anomaly computed at 1 mm, painted at 0.5 mm."""
    from testsuite.phantom import make_phantom

    lab, affine = make_phantom(shape=(120, 132, 120), spacing=0.5)
    sub = tio.Subject(label=tio.LabelMap(lab, affine=affine.numpy()))
    out = PushingAnomaly(type="metastasis", **CPU)(sub)
    params = out.metadata["anomaly_params"][-1]
    assert params["work_factor"] == 2
    assert not torch.equal(out["label"].data, lab)


#: SujAllen at 1 mm (majority-vote pooling of the 0.25 mm full map, head bounding box), table label_AllenB
ALLEN_1MM = os.path.join(os.path.dirname(__file__), "data", "SujAllen_1mm_label.nii.gz")
ALLEN_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "labels", "label_AllenB.csv")


@pytest.mark.parametrize("infiltrating", [True, False])
def test_healthy_is_the_deformed_input(infiltrating):
    """Real labels (SujAllen 1 mm) with a 2 mm work grid, as 0.25 mm labels with the 1 mm one.
    The tumour only adds labels (and a deformation): the healthy volume is the input, deformed by the
    mass effect, with no anomaly label and nothing changed under the tumour (identical to the input
    when infiltrating). The jacobian statistics of the mass effect are in anomaly_params."""
    inp = tio.LabelMap(ALLEN_1MM).data[0]
    t = PushingAnomaly(type="glioblastoma", edema_proba=1.0, edema_extra_proba=1.0, work_spacing_mm=2.0,
                       labels_csv=ALLEN_CSV, infiltrating_proba=1.0 if infiltrating else 0.0)
    out = t.apply_to_subject(tio.Subject(label=tio.LabelMap(ALLEN_1MM)), 1)
    healthy, labels = out["__label_without_lesion"].data[0], out["label"].data[0]
    p = out["anomaly_params"][-1]
    added = sorted(set(labels.unique().tolist()) - set(inp.unique().tolist()))
    assert added and not torch.isin(healthy, torch.tensor(added)).any()
    assert set(healthy.unique().tolist()) <= set(inp.unique().tolist())
    lesion = torch.isin(labels, torch.tensor(added))
    assert torch.equal(labels[~lesion], healthy[~lesion])  # outside the lesion: labels = healthy
    if infiltrating:
        assert p["mass_effect_A_mm"] == 0 and torch.equal(healthy, inp)
    else:
        assert p["mass_effect_A_mm"] > 0 and not torch.equal(healthy, inp)
        assert 0 < p["min_jacobian"] < 1 < p["max_jacobian"]
        assert p["frac_jacobian_le0"] == 0.0 and p["max_displacement_mm"] > 0


def test_one_device_setting(subject):
    """The device is one run setting (set_device / --device / $SYNTHGEN_DEVICE), not a transform argument:
    on CPU, nothing is allocated on the GPU (the helpers used to fall back to cuda)."""
    from torchio_transform.common.fields import default_device, set_device
    with pytest.raises(TypeError, match="device"):
        PushingAnomaly(type="metastasis", device="cpu", **CPU)
    t = PushingAnomaly(type="metastasis", **CPU)
    try:
        set_device("cpu")
        assert t.device == torch.device("cpu") == default_device()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        torch.manual_seed(1)
        out = t(subject)
        assert out["label"].data.device.type == "cpu"
        if torch.cuda.is_available():
            assert torch.cuda.max_memory_allocated() == before
    finally:
        set_device(None)


@pytest.mark.parametrize("anomaly", [True, False])
def test_cyst_healthy_is_csf(anomaly):
    """A cyst is a CSF pocket: the healthy volume under it is CSF, whether it looks like a tumour or not."""
    from torchio_transform.common.labels import LabelTable
    tab = LabelTable(ALLEN_CSV)
    inp = tio.LabelMap(ALLEN_1MM).data[0]
    t = PushingAnomaly(type="cyst", n_anomalies=1, cyst_anomaly_proba=1.0 if anomaly else 0.0,
                       work_spacing_mm=2.0, labels_csv=ALLEN_CSV)
    out = t.apply_to_subject(tio.Subject(label=tio.LabelMap(ALLEN_1MM)), 3)
    healthy, labels = out["__label_without_lesion"].data[0], out["label"].data[0]
    p = out["anomaly_params"][-1]
    assert p["cyst_anomaly"] == anomaly and "pocket_label" in p
    pocket = torch.isin(labels, torch.tensor(sorted(set(labels.unique().tolist()) - set(inp.unique().tolist()))))
    if anomaly:
        assert pocket.any()
        assert torch.isin(healthy[pocket], torch.tensor(tab.ids(["CSF", "Ventricles"]))).all()
    else:
        assert not pocket.any() and torch.equal(labels, healthy)


def test_anomaly_overlap_metrics():
    """Volumetry of the anomaly against the healthy tissues: shares of the anomaly per tissue sum to 1,
    share of each tissue hit = overlap / tissue volume, components of all the anomaly labels together."""
    import numpy as np
    from scipy import ndimage as ndi
    from torchio_transform.common.labels import LabelTable, mask_of
    from utils.topology import anomaly_overlap
    t = PushingAnomaly(type="metastasis", n_anomalies=2, work_spacing_mm=2.0, labels_csv=ALLEN_CSV)
    out = t.apply_to_subject(tio.Subject(label=tio.LabelMap(ALLEN_1MM)), 2)
    lab, hl = out["label"].data, out["__label_without_lesion"].data
    ov = anomaly_overlap(lab, hl, out["anomaly_groups"], (1.0,) * 3, ALLEN_CSV)
    tot = ov["total"]
    ids = sorted({int(v) for g in out["anomaly_groups"] for v in g["labels"]})
    m = mask_of(lab[0], ids)
    assert tot["volume_mm3"] == int(m.sum())
    assert abs(sum(tot["in_tissue"].values()) - 1) < 1e-3
    tab = LabelTable(ALLEN_CSV)
    wm = mask_of(hl[0], tab.ids({"region": ["WM"]}))
    assert abs(tot["tissue_hit"]["WM"] - int((m & wm).sum()) / int(wm.sum())) < 1e-4
    cc, n = ndi.label(m.numpy(), np.ones((3, 3, 3)))
    sizes = np.bincount(cc.ravel())[1:]
    assert tot["n_components"] + tot["n_small_components"] == n >= 1
    assert tot["n_components"] == int((sizes >= 1).sum())
    # same volumes read at 0.25 mm: components under 64 voxels (1 mm3) are counted apart
    fine = anomaly_overlap(lab, hl, out["anomaly_groups"], (0.25,) * 3, ALLEN_CSV)["total"]
    assert fine["n_components"] == int((sizes >= 64).sum())
    assert fine["n_small_components"] == int((sizes < 64).sum())
    assert abs(fine["small_mm3"] - sizes[sizes < 64].sum() / 64) < 1e-3


@pytest.mark.parametrize("make", [lambda: PushingAnomaly(type="glioblastoma", work_spacing_mm=2.0, paint_level=True,
                                                         labels_csv=ALLEN_CSV),
                                  lambda: PushingAnomaly(type="glioblastoma", work_spacing_mm=2.0, paint_level=False,
                                                         labels_csv=ALLEN_CSV),
                                  lambda: PushingAnomaly(type="cystic_nodule", work_spacing_mm=2.0, paint_level=True,
                                                         labels_csv=ALLEN_CSV),
                                  lambda: MSLesions(type="classic", work_spacing_mm=2.0, paint_level=True,
                                                    labels_csv=ALLEN_CSV),
                                  lambda: StrokeLesion(type="lacunar", work_spacing_mm=2.0, paint_level=True,
                                                       labels_csv=ALLEN_CSV),
                                  lambda: StrokeLesion(type="territorial", work_spacing_mm=2.0, paint_level=True,
                                                       chronic_proba=1.0, labels_csv=ALLEN_CSV),
                                  lambda: StrokeLesion(type="watershed", work_spacing_mm=2.0, paint_level=True,
                                                       labels_csv=ALLEN_CSV),
                                  lambda: PeriventricularLesions(work_spacing_mm=2.0, paint_level=True, n_patterns=4,
                                                                 labels_csv=ALLEN_CSV),
                                  lambda: WMHyperintensities(type="fazekas3", work_spacing_mm=2.0, paint_level=True,
                                                             labels_csv=ALLEN_CSV)])
def test_paint_level_keeps_the_rules(make):
    """Painting from the exact level: same draws (same anomaly labels), healthy volume unchanged by
    the painting, lesion only on the allowed tissues, replay exact."""
    from torchio_transform.common.labels import mask_of
    t = make()
    subject = tio.Subject(label=tio.LabelMap(ALLEN_1MM))
    out = t.apply_to_subject(subject, 5)
    lab, hl = out["label"].data, out["__label_without_lesion"].data
    ids = sorted({int(v) for g in out["anomaly_groups"] for v in g["labels"]})
    m = mask_of(lab[0], ids)
    assert m.any()
    assert torch.equal(lab[0][~m], hl[0][~m])                 # outside the lesion: the healthy volume
    assert not mask_of(hl[0], ids).any()
    again = make().apply_to_subject(tio.Subject(label=tio.LabelMap(ALLEN_1MM)), 5)
    assert torch.equal(again["label"].data, lab)
    if isinstance(t, MSLesions):  # no lesion on the CSF / outside the brain tissues
        assert not mask_of(hl[0], t.table.ids(["CSF", "Ventricles"]))[m].any()
    allowed = {StrokeLesion: ["Cerebrum", "Perforator"], PeriventricularLesions: "WM_cerebral",
               WMHyperintensities: "WM"}.get(type(t))
    if allowed is not None:  # tissues restricted at full resolution
        assert mask_of(hl[0], t.table.ids(allowed))[m].all()
