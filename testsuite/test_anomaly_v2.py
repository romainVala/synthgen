"""Anomaly / deformation transforms on TorchIO v2 (synthetic phantom).

Runs on $SYNTHGEN_DEVICE, else on the GPU when there is one (the helpers of
torchio_transform/common follow the same default).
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
CPU = {"labels_csv": LABELS_CSV, "device": DEVICE}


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
