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


def _gm_dots_in_wm(healthy):
    """Number of GM components (26-conn) whose neighbours are >= 95 % WM."""
    import numpy as np
    from scipy import ndimage as ndi
    from torchio_transform.common.labels import LabelTable, mask_of
    tab = LabelTable(LABELS_CSV)
    gm = mask_of(healthy, tab.ids("GM")).cpu().numpy()
    wm = mask_of(healthy, tab.ids("WM")).cpu().numpy()
    cc, _ = ndi.label(gm, structure=np.ones((3, 3, 3)))
    n = 0
    for i, sl in enumerate(ndi.find_objects(cc), 1):
        sl = tuple(slice(max(0, s_.start - 1), s_.stop + 1) for s_ in sl)
        comp = cc[sl] == i
        ring = ndi.binary_dilation(comp, np.ones((3, 3, 3))) & ~comp
        n += int(wm[sl][ring].mean() >= 0.95)
    return n


def test_gm_eaten_islands_removed_and_field_stats():
    """The "GM eaten" edit (work grid 1 mm, labels 0.5 mm) cut GM dots off the cortex,
    inside the WM; postprocess removes them. The jacobian statistics of the mass
    effect are recorded in anomaly_params."""
    kw = dict(type="glioblastoma", p_eat_gm=1.0, edema_extra_proba=1.0, **CPU)
    dots = {}
    for rm in (False, True):  # seed 3: infiltrating (no mass effect), GM dots left in the WM
        t = PushingAnomaly(eat_gm_remove_islands=rm, **kw)
        out = t.apply_to_subject(phantom_subject(shape=(160, 176, 160), spacing=0.5), 3)
        assert out["anomaly_params"][-1]["gm_eaten"]
        dots[rm] = _gm_dots_in_wm(out["__label_without_lesion"].data[0])
    assert t.last_params["gm_islands_removed"] > 0
    assert dots[False] > 0 and dots[True] == 0
    # seed 4: mass effect (diffeomorphic, no folding)
    out = PushingAnomaly(**kw).apply_to_subject(phantom_subject(shape=(160, 176, 160), spacing=0.5), 4)
    p = out["anomaly_params"][-1]
    assert p["mass_effect_A_mm"] > 0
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
