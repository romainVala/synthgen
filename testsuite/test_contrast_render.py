"""ContrastLabelsToImage rendering delegated to tio.LabelsToImage: same law as the former synthgen renderer.

The former renderer (kept below as ``_legacy_render``) drew its noise with ``seeded_rng(seed ^ 0x5BD1E995)``
on the global torch RNG; the TorchIO generation uses a CPU generator with the same seed, but slab by slab and
in increasing label order. Images are thus identical bit for bit only on a volume of one slab (2^24 voxels)
with sorted labels: the means (std = 0) must be identical, the noise must have the same law.
"""
import pytest
import torch
import torchio as tio
from scipy import stats

from testsuite.phantom import phantom_subject
from transforms_class.contrast_labels_to_image import ContrastLabelsToImage
from transforms_class.tio_base import seeded_rng
from utils.sample_outputs import pool_counts
from utils.tio_compat import TIO2, label_map

pytestmark = pytest.mark.skipif(not TIO2, reason="label-to-image built on the TorchIO 2 LabelsToImage")

SHAPE = (48, 52, 48)
P = 2  # pooling factor of the partial volumes


def _legacy_render(label_data, means, stds, seed=1234, pv_scale=None, ignore_background=False):
    """Former ContrastLabelsToImage.render (before the delegation to tio.LabelsToImage)."""
    image = torch.zeros(label_data.shape[1:], dtype=torch.float32)
    with seeded_rng(int(seed) ^ 0x5BD1E995):
        if label_data.shape[0] == 1:
            lab = label_data[0]
            for label, mu in means.items():
                if ignore_background and label == 0:
                    continue
                m = lab == label
                k = int(m.sum())
                if k:
                    image[m] = torch.randn(k) * stds[label] + mu
        else:
            scale = float(pv_scale or 1.0)
            for c, mu in means.items():
                if ignore_background and c == 0:
                    continue
                w = label_data[c]
                m = w > 0
                if not bool(m.any()):
                    continue
                wv = w[m].float() / scale
                image[m] += wv * (torch.randn(wv.shape) * stds[c] + mu)
    return image


def _tissues(labels, std=True):
    g = torch.Generator().manual_seed(0)
    means = {int(l): float(torch.rand((), generator=g)) for l in labels}
    stds = {int(l): (0.02 + 0.08 * float(torch.rand((), generator=g))) if std else 0.0 for l in labels}
    return means, stds


def _params(means, stds, seed=1234):
    return {"means": means, "stds": stds, "seed": seed, "contrast_info": {"method": "free"}}


def _render(label_data, means, stds, subject_extra=None, **kwargs):
    s = tio.Subject(label=label_map(label_data))
    for k, v in (subject_extra or {}).items():
        s[k] = v
    t = ContrastLabelsToImage(label_key="label", image_key="img", **kwargs)
    return t.apply_with_params(s, _params(means, stds))["img"].data[0]


def _discrete():
    return phantom_subject(shape=SHAPE)["label"].data


def _counts():
    lab = _discrete()[0]
    return pool_counts(lab, P, int(lab.max()) + 1)


def _pv_moments(counts, means, stds, n=None):
    """Voxel-wise expectation and variance of sum_c w_c (mu_c + sigma_c eps_c) (sigma_c sqrt(w_c / n) eps_c)."""
    w = counts.float() / counts.sum(dim=0, dtype=torch.float32)
    mean = torch.zeros(w.shape[1:])
    var = torch.zeros(w.shape[1:])
    for c in means:
        mean += w[c] * means[c]
        var += (w[c] ** 2 if n is None else w[c] / n) * stds[c] ** 2
    return mean, var


def _assert_standard_normal(z, other=None):
    n = z.numel()  # 5 standard errors of the mean and of the std
    assert abs(float(z.mean())) < 5 / n ** 0.5
    assert abs(float(z.std()) - 1) < 5 / (2 * n) ** 0.5
    if other is not None:  # two samples of the same law
        assert stats.ks_2samp(z.numpy(), other.numpy()).pvalue > 1e-3


def test_discrete_means_identical():
    lab = _discrete()
    means, stds = _tissues(lab.unique().tolist(), std=False)
    torch.testing.assert_close(_render(lab, means, stds), _legacy_render(lab, means, stds), rtol=0, atol=0)


def test_discrete_noise_same_law():
    lab = _discrete()
    labels = lab.unique().tolist()
    means, stds = _tissues(labels)
    new, old = _render(lab, means, stds), _legacy_render(lab, means, stds)
    # one slab (small volume) and labels in increasing order: the same stream as before, in general not
    for l in labels:
        m = lab[0] == l
        z_new, z_old = (new[m] - means[l]) / stds[l], (old[m] - means[l]) / stds[l]
        if m.sum() > 2000:
            _assert_standard_normal(z_new, z_old)


def test_partial_volumes_means_identical():
    counts = _counts()
    means, stds = _tissues(range(counts.shape[0]), std=False)
    new = _render(counts, means, stds, {"pv_scale": P ** 3})  # counts / their sum = counts / pv_scale
    old = _legacy_render(counts, means, stds, pv_scale=P ** 3)
    torch.testing.assert_close(new, old, rtol=0, atol=1e-6)
    # ignore_background: channel 0 left out, still divided by the sum over all the channels
    del means[0]
    torch.testing.assert_close(_render(counts, means, stds, ignore_background=True),
                               _legacy_render(counts, means, stds, pv_scale=P ** 3), rtol=0, atol=1e-6)


def test_partial_volumes_noise_same_law():
    counts = _counts()
    means, stds = _tissues(range(counts.shape[0]))
    mean, var = _pv_moments(counts, means, stds)
    m = var > 0
    new = _render(counts, means, stds)
    old = _legacy_render(counts, means, stds, pv_scale=P ** 3)
    z_new, z_old = (new - mean)[m] / var[m].sqrt(), (old - mean)[m] / var[m].sqrt()
    _assert_standard_normal(z_new, z_old)


@pytest.mark.parametrize("subvoxels", [P ** 3, "auto"])
def test_subvoxels_is_the_law_of_the_averaged_fine_image(subvoxels):
    """subvoxels = p^3 (or "auto" = pv_scale): noise of the fine image (sigma per 0.25 mm voxel) pooled by p."""
    lab = _discrete()
    counts = _counts()
    means, stds = _tissues(range(counts.shape[0]))
    mean, var = _pv_moments(counts, means, stds, n=P ** 3)
    m = var > 0
    new = _render(counts, means, stds, {"pv_scale": P ** 3}, subvoxels=subvoxels)
    fine = _render(lab, means, stds)
    pooled = torch.nn.functional.avg_pool3d(fine[None, None], P)[0, 0]
    torch.testing.assert_close(new.mean(), pooled.mean(), rtol=0, atol=1e-3)
    _assert_standard_normal((new - mean)[m] / var[m].sqrt(), (pooled - mean)[m] / var[m].sqrt())


def test_subvoxels_auto_without_pv_scale_is_off():
    counts = _counts()
    means, stds = _tissues(range(counts.shape[0]))
    torch.testing.assert_close(_render(counts, means, stds, subvoxels="auto"), _render(counts, means, stds),
                               rtol=0, atol=0)


@pytest.mark.parametrize("noise_resolution, expected", [("lr", None), ("hr", P ** 3)])
def test_noise_resolution_recorded_and_replayed(noise_resolution, expected):
    """noise_resolution "hr" -> subvoxels = pv_scale = p^3 in the history; the params alone replay the image."""
    counts = _counts()
    s = tio.Subject(label=label_map(counts))
    s["pv_scale"] = P ** 3
    t = ContrastLabelsToImage(label_key="label", image_key="img", default_std=(0.02, 0.1),
                              noise_resolution=noise_resolution)
    out = t(s)
    rec = out.applied_transforms[-1]
    assert rec.params["subvoxels"] == expected
    means, stds = rec.params["means"], rec.params["stds"]
    # replay by a transform set the other way: the recorded subvoxels decide
    other = ContrastLabelsToImage(label_key="label", image_key="img",
                                  noise_resolution="lr" if noise_resolution == "hr" else "hr")
    assert torch.equal(other.apply_with_params(s, rec.params)["img"].data, out["img"].data)
    # noise law: sigma sqrt(w / n) ("hr") or sigma w ("lr")
    mean, var = _pv_moments(counts, means, stds, n=expected)
    m = var > 0
    _assert_standard_normal((out["img"].data[0] - mean)[m] / var[m].sqrt())


def test_noise_resolution_hr_without_pooling_is_lr():
    lab = _discrete()
    t = ContrastLabelsToImage(label_key="label", image_key="img", noise_resolution="hr")
    assert t(tio.Subject(label=label_map(lab))).applied_transforms[-1].params["subvoxels"] is None
    with pytest.raises(ValueError):
        ContrastLabelsToImage(label_key="label", noise_resolution="0.25mm")
