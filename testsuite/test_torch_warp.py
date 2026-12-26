"""Tests of the pure-torch spatial building blocks (torchio_transform.common)."""
import numpy as np
import pytest
import torch

from torchio_transform.common import (
    DeferredState, Layer, WarpGrid, anchored_velocity, apply_to_image, apply_to_labels, bspline_evaluate,
    compose, control_point_velocity, exp_velocity, finalize, fixed_region_weight, gaussian_random_field,
    jacobian_determinant, mass_effect_velocity, surface_velocity,
)

DEV = "cpu"  # tests run on CPU (fast enough, deterministic); the code is device agnostic


def _grid(shape=(32, 32, 32), spacing=(1.0, 1.0, 1.0), field_mm=1.0):
    return WarpGrid(shape, spacing, field_spacing_mm=field_mm, device=DEV)


def _sphere(shape, center, radius):
    z, y, x = np.indices(shape)
    return ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) <= radius ** 2


# --------------------------------------------------------------------------- axes / convention
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_constant_translation_follows_pull_back_convention(axis):
    g = _grid((20, 22, 24))
    lab = torch.zeros(g.full_shape, dtype=torch.int16)
    lab[8:12, 9:13, 10:14] = 5
    d = g.zeros()
    d[0, axis] = 3.0  # out(x) = in(x + 3 e_axis)  => content moves by -3 along axis
    out = apply_to_labels(lab, d, g)
    expected = torch.roll(lab, shifts=-3, dims=axis)
    assert torch.equal(out[2:-4, 2:-4, 2:-4], expected[2:-4, 2:-4, 2:-4])


def test_coarse_field_on_fine_labels():
    """A field on a 2 mm grid applied to 0.5 mm labels: translation of 2 mm = 4 voxels."""
    g = WarpGrid((40, 40, 40), (0.5, 0.5, 0.5), field_spacing_mm=2.0, device=DEV)
    assert g.shape == (11, 11, 11)
    lab = torch.zeros(g.full_shape, dtype=torch.int16)
    lab[15:25, 15:25, 15:25] = 1
    d = g.zeros()
    d[0, 1] = float(g.mm_to_full_vox(2.0)[0, 1])  # 4 voxels
    out = apply_to_labels(lab, d, g)
    assert torch.equal(out, torch.roll(lab, -4, dims=1))


def test_bspline_matches_sitk():
    sitk = pytest.importorskip("SimpleITK")
    S, mesh = (12, 14, 16), (2, 3, 4)
    img = sitk.Image(S[::-1], sitk.sitkFloat32)
    tx = sitk.BSplineTransformInitializer(img, list(mesh[::-1]), order=3)
    rng = np.random.default_rng(0)
    p = rng.standard_normal(len(tx.GetParameters()))
    tx.SetParameters(p.tolist())
    gsz = [m + 3 for m in mesh]
    cp = torch.tensor(p.reshape(3, *gsz)[::-1].copy(), dtype=torch.float32)[None]
    o = np.array(tx.GetTransformDomainOrigin())[::-1]
    L = np.array(tx.GetTransformDomainPhysicalDimensions())[::-1]
    ours = bspline_evaluate(cp, S, domain=[(o[a], o[a] + L[a]) for a in range(3)])[0].numpy()
    for _ in range(100):
        i, j, k = [int(rng.integers(s)) for s in S]
        pt = img.TransformIndexToPhysicalPoint((k, j, i))
        q = (np.array(tx.TransformPoint(pt)) - np.array(pt))[::-1]
        np.testing.assert_allclose(ours[:, i, j, k], q, atol=1e-4)


# --------------------------------------------------------------------------- primitives
def test_anchored_push_grows_and_pull_shrinks():
    g = _grid((40, 40, 40))
    lab = torch.from_numpy(_sphere(g.full_shape, (20, 20, 20), 6).astype(np.int16))
    n0 = int(lab.sum())
    push = exp_velocity(anchored_velocity(g, (20, 20, 20), radius_mm=6, amplitude_mm=3, push=True), g)
    pull = exp_velocity(anchored_velocity(g, (20, 20, 20), radius_mm=6, amplitude_mm=3, push=False), g)
    assert int(apply_to_labels(lab, push, g).sum()) > 1.3 * n0
    assert int(apply_to_labels(lab, pull, g).sum()) < 0.75 * n0
    # far from the anchor nothing moves
    assert float(push[..., 0, 0, 0].abs().max()) < 1e-3


def test_surface_push_dilates_pull_erodes():
    g = _grid((40, 40, 40))
    m = _sphere(g.full_shape, (20, 20, 20), 8)
    lab = torch.from_numpy(m.astype(np.int16))
    mc = g.to_coarse(lab)
    n0 = int(lab.sum())
    dil = exp_velocity(surface_velocity(g, mc, amplitude_mm=2, band_mm=3, push=True), g)
    ero = exp_velocity(surface_velocity(g, mc, amplitude_mm=2, band_mm=3, push=False), g)
    n_dil = int(apply_to_labels(lab, dil, g).sum())
    n_ero = int(apply_to_labels(lab, ero, g).sum())
    # radius 8 -> ~10 and ~6
    assert n_dil > 1.4 * n0 and n_ero < 0.7 * n0  # radius 8 -> ~9.2 and ~6.8 (velocity regularised)


def test_mass_effect_pushes_away_from_potential():
    g = _grid((40, 40, 40))
    lab = torch.from_numpy(_sphere(g.full_shape, (20, 20, 20), 5).astype(np.int16))
    v = mass_effect_velocity(g, g.to_coarse(lab), amplitude_mm=3, blur_mm=4, push=True)
    assert int(apply_to_labels(lab, exp_velocity(v, g), g).sum()) > int(lab.sum())


# --------------------------------------------------------------------------- constraints
def test_fixed_region_does_not_move_at_all():
    g = _grid((40, 40, 40))
    fixed = torch.zeros(g.full_shape)
    fixed[:, :, :10] = 1  # a slab of fixed tissue
    w = fixed_region_weight(g, g.to_coarse(fixed), ramp_mm=4)
    v = control_point_velocity(g, cp_spacing_mm=8, amplitude_mm=4, generator=torch.Generator().manual_seed(0))
    d = finalize(v, g, weight=w, diffeomorphic=True)
    assert float(d[..., :, :, :10].abs().max()) == 0.0
    assert float(d[..., :, :, 20:].abs().max()) > 1.0
    lab = torch.randint(1, 5, g.full_shape, dtype=torch.int16)
    out = apply_to_labels(lab, d, g)
    assert torch.equal(out[:, :, :10], lab[:, :, :10])


def test_velocity_integration_avoids_folding():
    g = _grid((48, 48, 48))
    v = anchored_velocity(g, (24, 24, 24), radius_mm=6, amplitude_mm=12, push=True)
    assert float(jacobian_determinant(v, g).min()) < 0  # direct field folds
    d = exp_velocity(v, g, steps=8)
    assert float(jacobian_determinant(d, g).min()) > 0


# --------------------------------------------------------------------------- composition
def test_compose_translations_adds_them():
    g = _grid((20, 20, 20))
    a, b = g.zeros(), g.zeros()
    a[0, 0], b[0, 2] = 2.0, -3.0
    c = compose(a, b, g)
    assert torch.allclose(c[0, 0], torch.full_like(c[0, 0], 2.0)) and torch.allclose(c[0, 2], torch.full_like(c[0, 2], -3.0))


def test_composed_warp_matches_sequential_on_smooth_image():
    g = _grid((40, 40, 40))
    gen = torch.Generator().manual_seed(1)
    d1 = exp_velocity(control_point_velocity(g, 10, 2, generator=gen), g)
    d2 = exp_velocity(control_point_velocity(g, 10, 2, generator=gen), g)
    img = gaussian_random_field(g.full_shape, 4.0, device=DEV, generator=torch.Generator().manual_seed(2))[0, 0]
    seq = apply_to_image(apply_to_image(img, d1, g), d2, g)
    one = apply_to_image(img, compose(d1, d2, g), g)
    inner = (slice(6, -6),) * 3
    diff = (seq - one)[inner].abs()
    # the residual is the extra smoothing of the double interpolation, not a geometric error
    assert float(diff.mean()) < 0.01 and float(diff.max()) < 0.1


def test_onehot_linear_keeps_label_set():
    g = _grid((30, 30, 30))
    lab = torch.from_numpy(_sphere(g.full_shape, (15, 15, 15), 8).astype(np.int16) * 3 + 1)
    d = exp_velocity(control_point_velocity(g, 8, 2, generator=torch.Generator().manual_seed(3)), g)
    near = apply_to_labels(lab, d, g, mode="nearest")
    lin = apply_to_labels(lab, d, g, mode="onehot_linear")
    assert set(torch.unique(lin).tolist()) <= {1, 4}
    assert float((near != lin).float().mean()) < 0.05


# --------------------------------------------------------------------------- deferred state
def test_deferred_two_lesions_single_flush():
    g = _grid((48, 48, 48))
    base = torch.ones(g.full_shape, dtype=torch.int16)  # healthy tissue = 1
    base[:, :, :6] = 9  # fixed "skull"
    st = DeferredState(base=base, grid=g)
    fixed_w = fixed_region_weight(g, g.to_coarse(base == 9), ramp_mm=3)

    # lesion 1 at (16,24,24): push then insert
    st.add_deformation(finalize(anchored_velocity(g, (16, 24, 24), 4, 3), g, fixed_w))
    st.add_layer(Layer(values=torch.from_numpy(_sphere((9, 9, 9), (4, 4, 4), 4)).float(),
                       offset=(12, 20, 20), soft=True, label=50, name="tumor1"))
    # lesion 2 at (32,24,24): its push also moves lesion 1 (towards lower z)
    st.add_deformation(finalize(anchored_velocity(g, (32, 24, 24), 6, 4), g, fixed_w))
    st.add_layer(Layer(values=torch.from_numpy(_sphere((9, 9, 9), (4, 4, 4), 4)).float(),
                       offset=(28, 20, 20), soft=True, label=60, name="tumor2"))
    labels, healthy = st.flush()
    assert set(torch.unique(healthy).tolist()) == {1, 9}  # healthy volume has no lesion
    z1 = torch.nonzero(labels == 50)[:, 0].float().mean()
    assert z1 < 16  # lesion 1 was pushed away from lesion 2
    assert int((labels == 60).sum()) > 0
    assert torch.equal(labels[:, :, :6], base[:, :, :6])  # fixed region untouched
    # a view gives the same answer as the flush on its region
    region = (slice(10, 40), slice(15, 35), slice(15, 35))
    v_lab, v_h = st.view(region)
    assert torch.equal(v_lab, labels[region]) and torch.equal(v_h, healthy[region])


def test_healthy_edit_layer_does_not_overwrite_lesion():
    g = _grid((24, 24, 24))
    base = torch.full(g.full_shape, 2, dtype=torch.int16)  # "GM"
    st = DeferredState(base=base, grid=g)
    lesion = torch.zeros((8, 8, 8), dtype=torch.int16)
    lesion[2:6, 2:6, 2:6] = 70  # edema GM
    st.add_layer(Layer(values=lesion, offset=(8, 8, 8), name="edema"))
    eat = (lesion > 0).to(torch.int16) * 1  # GM -> WM (1) under the edema
    st.add_layer(Layer(values=eat, offset=(8, 8, 8), target="healthy", name="gm_eaten"))
    labels, healthy = st.flush()
    assert int((labels == 70).sum()) == 64 and int((healthy == 1).sum()) == 64
    assert int((labels == 1).sum()) == 0


@pytest.mark.parametrize("radius", [0.5, 1.0, 2.0])
def test_exact_level_paints_the_true_volume(radius):
    """A sphere computed on a 1 mm work grid and painted at 0.25 mm from its exact level has the
    volume of the sphere (the up-sampled binary mask loses ~40 % at R = 1 mm on average)."""
    import math
    from torchio_transform.common.anomaly import WorkState
    from torchio_transform.common.shapes import ellipsoid_level, warped_ellipsoid_fn
    n = 12
    c = (5.3, 5.6, 5.45)
    vols = {}
    for mode in ("exact",):
        lev = ellipsoid_level((n,) * 3, c, (radius,) * 3, (1.0,) * 3, device=DEV)
        vals = (lev > 0).to(torch.int16) * 5
        vals[5, 6, 5] = 5
        g = _grid((4 * n,) * 3, (0.25,) * 3, field_mm=2.0)
        state = DeferredState(base=torch.ones(g.full_shape, dtype=torch.int16), grid=g)
        fn = warped_ellipsoid_fn(c, (radius,) * 3, (1.0,) * 3, None)
        WorkState(state, 4).add_layer(Layer(values=vals, offset=(0, 0, 0), level=fn))
        out, _ = state.flush()
        vols[mode] = float((out == 5).sum()) / 64
    ref = 4 / 3 * math.pi * radius ** 3
    assert abs(vols["exact"] - ref) / ref < 0.05


def test_sample_at_capped_distance():
    """Capped distances are inf beyond the cap: interpolated, they must neither give NaN nor large
    values from the rounding weights at the voxel centres."""
    from torchio_transform.common.fields import distance_to_capped
    from torchio_transform.common.shapes import grid_points, sample_at
    m = torch.zeros(20, 20, 20, dtype=torch.bool)
    m[10, 10, 10] = True
    d = distance_to_capped(m, (1.0, 1.0, 1.0), 4.0)
    assert torch.isinf(d).any()
    on_grid = sample_at(d, grid_points(d.shape))
    fin = torch.isfinite(d)
    assert torch.allclose(on_grid[fin], d[fin], atol=1e-3)
    assert (on_grid[~fin] > 4.0).all()
    mid = sample_at(d, grid_points(d.shape) + 0.5)
    assert torch.isfinite(mid).all()
