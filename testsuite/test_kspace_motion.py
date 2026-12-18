"""KSpaceMotion (torchio_transform.artifacts): k-space motion artefact, TorchIO 2 (and 1) contract.

The device is the synthgen run setting (set_device / $SYNTHGEN_DEVICE), not a transform argument.
"""
import numpy as np
import pytest
import torch
import torchio as tio

pytest.importorskip("pytorch_finufft")

from testsuite.phantom import phantom_subject  # noqa: E402
from torchio_transform.artifacts import ARTIFACT_TRANSFORMS, KSpaceMotion  # noqa: E402
from torchio_transform.common.fields import set_device  # noqa: E402
from utils.tio_compat import TIO2, label_map, scalar_image  # noqa: E402

ATOL = 1e-4
ORDERS = [(0, 2, 1), (0, 1, 2), (1, 2, 0), (2, 0, 1)]
needs_tio2 = pytest.mark.skipif(not TIO2, reason="TorchIO 2 history")

# the user's RandomMotionFromTimeCourse configuration (JSON of the TorchIO 1 runs)
USER_V1 = {
    "p": 1, "maxGlobalDisp": [2, 4], "maxGlobalRot": [2, 4], "displacement_shift_strategy": "1D_wFT",
    "maxDisp": [1, 4], "maxRot": [1, 4], "noiseBasePars": [5, 20, 0.8], "swallowFrequency": [2, 6, 0.5],
    "swallowMagnitude": [2, 3], "suddenFrequency": [2, 6, 0.5], "suddenMagnitude": [2, 3],
    "phase_encoding_choice": [0, 1, 2], "oversampling_pct": 0.0, "coregistration_to_orig": False,
    "exclude": "label", "metrics": [],
}


@pytest.fixture(autouse=True)
def cpu_device():
    set_device("cpu")
    yield
    set_device(None)


def _phantom(shape=(24, 32, 40)):
    """Smooth non-symmetric blob (non-cubic: mixed-up axes are detected)."""
    g = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    v = torch.exp(-((g[0] - 0.2) ** 2 / 0.15 + (g[1] + 0.1) ** 2 / 0.25 + g[2] ** 2 / 0.3))
    v = v + 0.5 * ((g[0] + 0.3) ** 2 + (g[1] - 0.3) ** 2 + (g[2] - 0.2) ** 2 < 0.05)
    return v.float()


def _subject(volume):
    return tio.Subject(img=scalar_image(volume[None].clone(), np.eye(4)),
                       label=label_map((volume[None] > 0.5).to(torch.int16), np.eye(4)))


def _head(shape=(48, 56, 48)):
    """Phantom head (testsuite.phantom): labels + an image with one intensity per tissue."""
    s = phantom_subject(shape=shape)
    lab = s["label"].data
    gen = torch.Generator().manual_seed(0)
    lut = torch.rand(int(lab.max()) + 1, generator=gen)
    lut[0] = 0
    img = lut[lab.long()].float()
    return tio.Subject(image=scalar_image(img, np.asarray(s["label"].affine, dtype=np.float64)),
                       label=label_map(lab.clone(), np.asarray(s["label"].affine, dtype=np.float64)))


def _run(volume, params, order=(0, 2, 1), **kw):
    t = KSpaceMotion(euler_motion_params=params, kspace_order=order, **kw)
    return t(_subject(volume))


def _constant(axis, value, n):
    p = np.zeros((6, n))
    p[axis] = value
    return p


@pytest.fixture(scope="module")
def volume():
    return _phantom()


@pytest.mark.parametrize("order", ORDERS)
def test_no_motion_is_identity(order, volume):
    out = _run(volume, np.zeros((6, 10)), order)["img"].data[0]
    torch.testing.assert_close(out, volume, atol=ATOL, rtol=0)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_constant_translation_shifts_the_object(order, axis, volume):
    out = _run(volume, _constant(axis, 2.0, 7), order)["img"].data[0].double()
    torch.testing.assert_close(out, torch.roll(volume.double(), 2, axis), atol=ATOL, rtol=0)


@pytest.mark.parametrize("unit, shift", [("mm", 4), ("vox", 2)])
def test_translations_in_mm_or_voxels(unit, shift, volume):
    """0.5 mm voxels: a 2 mm translation moves 4 voxels; translation_unit="vox" keeps the 1.x meaning."""
    s = tio.Subject(img=scalar_image(volume[None].clone(), np.diag([0.5, 0.5, 0.5, 1.0])))
    t = KSpaceMotion(euler_motion_params=_constant(1, 2.0, 7), kspace_order=(0, 2, 1), translation_unit=unit)
    out = t(s)["img"].data[0].double()
    torch.testing.assert_close(out, torch.roll(volume.double(), shift, 1), atol=ATOL, rtol=0)
    assert f"max_pose_distance_{unit}" in t.last_params


@pytest.mark.parametrize("strategy", ["center_zero", "1D_wFT", "1D_wFT2"])
def test_shift_strategies_remove_a_constant_pose(strategy, volume):
    """A constant pose is the reference of every strategy: no motion left."""
    p = _constant(0, 2.0, 7)
    p[4] = 3.0
    out = _run(volume, p, displacement_shift_strategy=strategy)["img"].data[0]
    torch.testing.assert_close(out, volume, atol=ATOL, rtol=0)


def test_1d_wft_reference_is_near_the_kspace_centre(volume):
    """Step in the second half of the planes: the energy weighted reference is the pose of the centre."""
    n = volume.shape[1]
    p = np.zeros((6, n))
    p[0, n // 2 - 2:] = 2.0
    s = _run(volume, p, displacement_shift_strategy="1D_wFT")
    ref = s["applied_params"][-1]["images"]["img"]["shift_reference"]
    assert 1.0 < ref[0] < 2.0 and ref[1] == 0


def test_motion_in_half_of_the_planes_gives_an_artefact(volume):
    n = volume.shape[1]
    p = np.zeros((6, n))
    p[0, n // 2:] = 2.0
    p[3, n // 2:] = 3.0
    s = _run(volume, p)
    out = s["img"].data[0]
    assert (out - volume).abs().max() > 0.05
    # label maps untouched
    torch.testing.assert_close(s["label"].data[0], (volume > 0.5).to(torch.int16))


def test_oversampling_keeps_the_shape_and_identity(volume):
    out = _run(volume, np.zeros((6, 5)), oversampling_pct=0.3)["img"].data[0]
    torch.testing.assert_close(out, volume, atol=ATOL, rtol=0)
    p = np.zeros((6, volume.shape[1]))
    p[3, volume.shape[1] // 2:] = 3.0
    out = _run(volume, p, oversampling_pct=0.3)["img"].data[0]
    assert out.shape == volume.shape and (out - volume).abs().max() > 0.01


def test_coregistration_to_orig_removes_a_global_shift():
    """Constant 2-voxel translation (an exact shift): realigned on the still image."""
    s = _head()
    still = s["image"].data[0].clone()
    p = _constant(1, 2.0, 7)
    moved = KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1))(s)["image"].data[0]
    back = KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1), coregistration_to_orig=True,
                        coregistration_options={"num_resolutions": 2, "max_iterations": 150})(s)
    info = back["applied_params"][-1]["images"]["image"]
    assert abs(abs(info["coreg_translation_mm"][1]) - 2.0) < 0.2
    err_moved = (moved - still).abs().mean()
    err_back = (back["image"].data[0] - still).abs().mean()
    assert err_back < 0.3 * err_moved


@needs_tio2
def test_seed_in_history_and_exact_replay():
    s = _head()
    t = KSpaceMotion(**{k: v for k, v in _user_v2().items() if k != "p"})
    out = t(s)
    hist = out.applied_transforms[-1]
    assert hist.name == "KSpaceMotion" and set(hist.params) == {"seed"}
    seed = hist.params["seed"]
    assert out.metadata["applied_params"][-1]["seed"] == seed
    again = t.apply_with_params(s, {"seed": seed})
    assert torch.equal(out["image"].data, again["image"].data)
    assert not torch.equal(out["image"].data, s["image"].data)
    assert torch.equal(out["label"].data, s["label"].data)  # exclude label / label maps untouched


def test_global_torch_seed_reproducible_and_seeds_differ():
    s = _head()
    t = KSpaceMotion(n_t=50, phase_encoding_choice=[0, 1, 2])
    torch.manual_seed(3)
    a = t(s)["image"].data
    torch.manual_seed(3)
    b = t(s)["image"].data
    torch.manual_seed(4)
    c = t(s)["image"].data
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_random_trajectory_seeded_and_recorded(volume):
    t = KSpaceMotion(n_t=50, seed=3, phase_encoding_choice=[0, 1, 2])
    a, b = t(_subject(volume)), t(_subject(volume))
    torch.testing.assert_close(a["img"].data, b["img"].data)
    p = a["applied_params"][-1]
    assert p["name"] == "KSpaceMotion" and sorted(p["kspace_order"]) == [0, 1, 2] and p["seed"] == 3
    assert t.last_euler_motion_params.shape == (6, 50)
    # global rescaling: largest pose distance = drawn amplitude
    assert p["max_pose_distance_mm"] == pytest.approx(p["max_global_disp"], abs=1e-3)
    assert p["max_pose_distance_deg"] == pytest.approx(p["max_global_rot"], abs=1e-3)
    assert (a["img"].data[0] - volume).abs().max() > 0.01


def test_movement_probabilities_are_applied():
    t = KSpaceMotion(n_t=50, noise_base=(5, 15, 0.0), swallow_frequency=(2, 4, 1.0), sudden_frequency=(2, 4, 0.0))
    for seed in range(5):
        p = t.random_params(torch.Generator().manual_seed(seed))
        assert p["noise_base"] == 0 and p["sudden_frequency"] == 0 and p["swallow_frequency"] in (2, 3)


def test_no_device_argument():
    with pytest.raises(TypeError, match="device"):
        KSpaceMotion(device="cpu")


def test_exclude_string_is_a_name_not_a_substring():
    t = KSpaceMotion(exclude="image_still")
    assert t.exclude == ["image_still"]


def _user_v2():
    from utils.tio_v1_names import translate
    name, attrs = translate("RandomMotionFromTimeCourse", USER_V1)
    assert name == "KSpaceMotion"
    return attrs


def test_v1_names_translated():
    a = _user_v2()
    assert a["max_global_disp"] == [2, 4] and a["noise_base"] == [5, 20, 0.8] and a["sudden_magnitude"] == [2, 3]
    assert a["exclude"] == "label" and "metrics" not in a and a["oversampling_pct"] == 0.0
    assert a["n_t"] == 200  # 1.x default kept


@needs_tio2
def test_registered_by_name():
    assert ARTIFACT_TRANSFORMS["KSpaceMotion"] is KSpaceMotion
    pytest.importorskip("commentjson")
    from utils.transform_parsing import parse_transform
    t = parse_transform([{"name": "KSpaceMotion", "attributes": {"n_t": 20}},
                         {"name": "RandomMotionFromTimeCourse", "attributes": USER_V1}])
    assert isinstance(t.transforms[0], KSpaceMotion) and isinstance(t.transforms[1], KSpaceMotion)
    assert t.transforms[1].displacement_shift_strategy == "1D_wFT" and t.transforms[1].exclude == ["label"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_matches_cpu(volume):
    p = np.zeros((6, volume.shape[1]))
    p[0, 10:] = 2.0
    p[4, 5:] = 3.0
    cpu = _run(volume, p)
    set_device("cuda")
    gpu = _run(volume, p)
    assert gpu["applied_params"][-1]["images"]["img"]["nufft"] in ("cufinufft", "finufft")
    torch.testing.assert_close(gpu["img"].data, cpu["img"].data, atol=ATOL, rtol=0)


@needs_tio2
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_replay_with_coregistration_is_exact():
    """The joint histogram of the coregistration (index_add) runs in deterministic mode on CUDA."""
    s = _head()
    set_device("cuda")
    kw = {**{k: v for k, v in _user_v2().items() if k != "p"}, "coregistration_to_orig": True}
    t = KSpaceMotion(**kw, coregistration_options={"num_resolutions": 2, "max_iterations": 100})
    torch.manual_seed(0)
    out = t(s)
    again = t.apply_with_params(s, {"seed": out.applied_transforms[-1].params["seed"]})
    assert torch.equal(out["image"].data, again["image"].data)
    assert not torch.are_deterministic_algorithms_enabled()  # global setting restored
