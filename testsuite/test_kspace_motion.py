import numpy as np
import pytest
import torch
import torchio as tio

pytest.importorskip("pytorch_finufft")

from torchio_transform.artifacts import ARTIFACT_TRANSFORMS, KSpaceMotion

ATOL = 1e-4
ORDERS = [(0, 2, 1), (0, 1, 2), (1, 2, 0), (2, 0, 1)]


def _phantom(shape=(24, 32, 40)):
    """Smooth non-symmetric blob (non-cubic: mixed-up axes are detected)."""
    g = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    v = torch.exp(-((g[0] - 0.2) ** 2 / 0.15 + (g[1] + 0.1) ** 2 / 0.25 + g[2] ** 2 / 0.3))
    v = v + 0.5 * ((g[0] + 0.3) ** 2 + (g[1] - 0.3) ** 2 + (g[2] - 0.2) ** 2 < 0.05)
    return v.float()


def _subject(volume):
    return tio.Subject(img=tio.ScalarImage(tensor=volume[None].clone()),
                       label=tio.LabelMap(tensor=(volume[None] > 0.5).to(torch.int16)))


def _run(volume, params, order=(0, 2, 1), **kw):
    t = KSpaceMotion(euler_motion_params=params, kspace_order=order, device="cpu", **kw)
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


def test_random_trajectory_seeded_and_recorded(volume):
    t = KSpaceMotion(n_t=50, seed=3, device="cpu", phase_encoding_choice=[0, 1, 2])
    a, b = t(_subject(volume)), t(_subject(volume))
    torch.testing.assert_close(a["img"].data, b["img"].data)
    p = a["applied_params"][-1]
    assert p["name"] == "KSpaceMotion" and sorted(p["kspace_order"]) == [0, 1, 2]
    assert t.last_euler_motion_params.shape == (6, 50)
    # global rescaling: largest pose distance = drawn amplitude
    assert p["max_pose_distance_vox"] == pytest.approx(p["max_global_disp"], abs=1e-3)
    assert p["max_pose_distance_deg"] == pytest.approx(p["max_global_rot"], abs=1e-3)
    assert (a["img"].data[0] - volume).abs().max() > 0.01


def test_registered_by_name():
    assert ARTIFACT_TRANSFORMS["KSpaceMotion"] is KSpaceMotion
    pytest.importorskip("commentjson")
    from utils.transform_parsing import parse_transform
    t = parse_transform([{"name": "KSpaceMotion", "attributes": {"n_t": 20, "device": "cpu"}}])
    assert isinstance(t.transforms[0], KSpaceMotion)


def test_agrees_with_kspace_motion_reference(volume):
    """Same corrupted image as MotionGPU of kspace_motion (if installed)."""
    ref = pytest.importorskip("kspace_motion.kspace_motion")
    n = volume.shape[1]
    p = np.zeros((6, n))
    p[0, n // 2:] = 2.0
    p[1, n // 4:] = -1.5
    p[3, n // 2:] = 4.0
    p[5, : n // 3] = -2.5
    for order in ORDERS:
        expected = ref.MotionGPU(euler_motion_params=p.copy(), kspace_order=order)(_subject(volume))["img"].data
        out = _run(volume, p, order)["img"].data
        torch.testing.assert_close(out.double(), expected.double(), atol=ATOL, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_matches_cpu(volume):
    p = np.zeros((6, volume.shape[1]))
    p[0, 10:] = 2.0
    p[4, 5:] = 3.0
    cpu = KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1), device="cpu")(_subject(volume))
    gpu = KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1), device="cuda")(_subject(volume))
    torch.testing.assert_close(gpu["img"].data, cpu["img"].data, atol=ATOL, rtol=0)
