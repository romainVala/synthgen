import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchio as tio

from torchio_transform.common.fields import set_device
from torchio_transform.registration import REGISTRATION_TRANSFORMS, ElastixCoregister
from utils.tio_compat import label_map, scalar_image

SHAPE = (40, 40, 40)
FAST = dict(num_resolutions=3, max_iterations=150)


@pytest.fixture(autouse=True)
def cpu_device():
    """One device setting for the run (no device argument in the transforms)."""
    set_device("cpu")
    yield
    set_device(None)


def _img(t, affine=None):
    return scalar_image(t, np.eye(4) if affine is None else affine)


def _phantom(shape=SHAPE, seed=0):
    """Smooth asymmetric volume (Gaussian blobs + ellipsoid)."""
    gen = torch.Generator().manual_seed(seed)
    axes = [torch.arange(n) - (n - 1) / 2 for n in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    ext = torch.tensor(shape, dtype=torch.float32)
    img = torch.zeros(shape)
    for _ in range(12):
        c = (torch.rand(3, generator=gen) - 0.5) * ext * 0.5
        w = (0.05 + 0.08 * torch.rand(3, generator=gen)) * ext
        img += (0.5 + torch.rand(1, generator=gen)) * torch.exp(
            -0.5 * (((grid - c[:, None, None, None]) / w[:, None, None, None]) ** 2).sum(0))
    return img + 0.8 * (((grid / (0.32 * ext)[:, None, None, None]) ** 2).sum(0) < 1).float()


def _rigid(angles_deg, translation):
    """4x4, rotation Rz Rx Ry about the centre of the volume (voxel = mm, origin 0)."""
    rx, ry, rz = (math.radians(a) for a in angles_deg)
    Rx = torch.tensor([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = torch.tensor([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = torch.tensor([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Rx @ Ry
    c = (torch.tensor(SHAPE, dtype=torch.float32) - 1) / 2
    m = torch.eye(4)
    m[:3, :3], m[:3, 3] = R, c - R @ c + torch.tensor(translation)
    return m


def _warp(fixed, matrix):
    """moving(q) = fixed(matrix^-1 q), with grid_sample (independent of the library)."""
    q = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in fixed.shape], indexing="ij"), -1)
    inv = torch.linalg.inv(matrix)
    p = q @ inv[:3, :3].T + inv[:3, 3]
    norm = (2 * p / (torch.tensor(fixed.shape) - 1) - 1).flip(-1)
    return F.grid_sample(fixed[None, None], norm[None], align_corners=True, padding_mode="zeros")[0, 0]


def _rms_error(estimated, truth):
    pts = torch.cartesian_prod(*[torch.tensor([6.0, 19.5, 33.0])] * 3)
    m = lambda M: pts @ M[:3, :3].T + M[:3, 3]
    return float((m(estimated) - m(truth)).pow(2).sum(1).mean().sqrt())


@pytest.fixture(scope="module")
def fixed():
    return _phantom()


def test_rigid_motion_is_recovered_and_corrected(fixed):
    truth = _rigid((4.0, -5.0, 6.0), (3.0, -2.0, 1.5))
    moving = _warp(fixed, truth)
    subject = tio.Subject(ref=_img(fixed[None]), img=_img(moving[None]))
    t = ElastixCoregister(target="ref", **FAST)
    out = t(subject)
    assert _rms_error(t.results["img"].matrix.cpu(), truth) < 0.7
    inner = (slice(8, -8),) * 3
    before = float(((moving - fixed)[inner] ** 2).mean())
    after = float(((out["img"].data[0] - fixed)[inner] ** 2).mean())
    assert after < 0.05 * before
    p = out["applied_params"][-1]
    assert p["name"] == "ElastixCoregister" and p["estimated_on"] == "img"
    assert p["rotation_deg"] == pytest.approx([4.0, -5.0, 6.0], abs=0.6)
    torch.testing.assert_close(out["ref"].data[0], fixed)                 # the target is not moved


def test_mapping_applies_the_registration_to_label_maps(fixed):
    truth = _rigid((0, 0, 0), (3.0, 0, 0))
    moving = _warp(fixed, truth)
    lab = (moving > 0.9).to(torch.int16)
    subject = tio.Subject(ref=_img(fixed[None]), img=_img(moving[None]),
                          label=label_map(lab[None], np.eye(4)))
    out = ElastixCoregister(target="ref", estimation_mapping="img", transform="translation", **FAST)(subject)
    moved = out["label"].data[0]
    assert moved.dtype == torch.int16 and set(moved.unique().tolist()) <= {0, 1}
    expected = (fixed > 0.9)
    inner = (slice(6, -6),) * 3
    assert float((moved.bool() != expected)[inner].float().mean()) < 0.01


def test_default_mapping_leaves_label_maps(fixed):
    lab = (fixed > 0.9).to(torch.int16)[None]
    subject = tio.Subject(ref=_img(fixed[None]), img=_img(fixed[None]),
                          label=label_map(lab.clone(), np.eye(4)))
    out = ElastixCoregister(target="ref", num_resolutions=1, max_iterations=20)(subject)
    torch.testing.assert_close(out["label"].data, lab)


def test_origins_are_handled_in_millimetres(fixed):
    """Data shifted by -5 voxels, origin 5 mm further along x: the content is at the same world positions as
    the target, the registration must find the identity (in world coordinates)."""
    aff = np.eye(4)
    aff[0, 3] = 5.0
    subject = tio.Subject(ref=_img(fixed[None]),
                          img=_img(_warp(fixed, _rigid((0, 0, 0), (-5.0, 0, 0)))[None], aff))
    out = ElastixCoregister(target="ref", transform="translation", **FAST)(subject)
    assert out["applied_params"][-1]["parameters"] == pytest.approx([0.0, 0.0, 0.0], abs=0.4)
    np.testing.assert_allclose(out["img"].affine, np.eye(4))


def test_different_orientations_raise(fixed):
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    subject = tio.Subject(ref=_img(fixed[None]), img=_img(fixed[None], aff))
    with pytest.raises(ValueError, match="orientation"):
        ElastixCoregister(target="ref")(subject)


def test_invalid_options_raise_at_construction():
    with pytest.raises(ValueError, match="transform"):
        ElastixCoregister(target="ref", transform="bspline")


def test_corrects_the_global_shift_of_kspace_motion(fixed):
    pytest.importorskip("pytorch_finufft")
    from torchio_transform.artifacts import KSpaceMotion
    p = np.zeros((6, 10))
    p[0], p[4] = 3.0, 4.0                                  # constant pose: a global rigid shift, no artefact
    # the still copy is an image of the subject (TorchIO 2 has no ``keep``); KSpaceMotion(coregistration_to_orig)
    # does the same inside one transform
    pipeline = tio.Compose([
        KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1), include=["img"]),
        ElastixCoregister(target="img_still", estimation_mapping="img", **FAST),
    ])
    out = pipeline(tio.Subject(img=_img(fixed[None]), img_still=_img(fixed[None].clone())))
    moved = KSpaceMotion(euler_motion_params=p, kspace_order=(0, 2, 1))(
        tio.Subject(img=_img(fixed[None])))["img"].data[0]
    inner = (slice(8, -8),) * 3
    before = float(((moved - fixed)[inner] ** 2).mean())
    after = float(((out["img"].data[0] - fixed)[inner] ** 2).mean())
    assert after < 0.05 * before


def test_registered_by_name():
    assert REGISTRATION_TRANSFORMS["ElastixCoregister"] is ElastixCoregister
    pytest.importorskip("commentjson")
    from utils.transform_parsing import parse_transform
    t = parse_transform([{"name": "ElastixCoregister", "attributes": {"target": "ref"}}])
    assert isinstance(t.transforms[0], ElastixCoregister)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_matches_the_truth(fixed):
    truth = _rigid((3.0, 2.0, -4.0), (2.0, 2.5, -1.0))
    subject = tio.Subject(ref=_img(fixed[None]),
                          img=_img(_warp(fixed, truth)[None]))
    set_device("cuda")
    t = ElastixCoregister(target="ref", num_resolutions=3, max_iterations=150)
    out = t(subject)
    assert t.results["img"].matrix.device.type == "cuda"
    assert out["img"].data.device.type == "cpu"
    assert _rms_error(t.results["img"].matrix.cpu(), truth) < 0.7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_is_deterministic(fixed):
    """Same pair twice on CUDA: the same matrix bit for bit (no parameter in the history, so this is needed for
    the replay); the global deterministic setting is restored."""
    truth = _rigid((3.0, 2.0, -4.0), (2.0, 2.5, -1.0))
    subject = tio.Subject(ref=_img(fixed[None]), img=_img(_warp(fixed, truth)[None]))
    set_device("cuda")
    t = ElastixCoregister(target="ref", num_resolutions=2, max_iterations=100)
    a = t(subject)["img"].data
    b = t(subject)["img"].data
    assert torch.equal(a, b)
    assert not torch.are_deterministic_algorithms_enabled()
