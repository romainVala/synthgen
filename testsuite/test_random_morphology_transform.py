# test_random_morphology_transform.py
import pytest
import torch
import torchio as tio

from utils.tio_compat import label_map
from transforms_class.RandomMorphologyTransform import RandomMorphologyTransform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_subject(wm_label: int = 1, gm_label: int = 2, size: int = 12) -> tio.Subject:
    """Subject with a WM cube surrounded by GM."""
    tensor = torch.zeros(1, size, size, size, dtype=torch.long)
    mid = size // 2
    # Inner cube = WM
    tensor[0, mid - 2:mid + 2, mid - 2:mid + 2, mid - 2:mid + 2] = wm_label
    # Surrounding shell = GM
    tensor[0, mid - 3:mid + 3, mid - 3:mid + 3, mid - 3:mid + 3] = torch.where(
        tensor[0, mid - 3:mid + 3, mid - 3:mid + 3, mid - 3:mid + 3] == 0,
        torch.tensor(gm_label),
        tensor[0, mid - 3:mid + 3, mid - 3:mid + 3, mid - 3:mid + 3],
    )
    s = tio.Subject(label=label_map(tensor, torch.eye(4).numpy()))
    s["suffix"] = ""
    return s


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRandomMorphologyTransform:

    def test_output_shape_unchanged(self):
        subject = _make_subject()
        t = RandomMorphologyTransform(
            label_to_dilate=[1], label_within=[2], nb_iter_min=1, nb_iter_max=2
        )
        out = t(subject)
        assert out.label.data.shape == subject.label.data.shape

    def test_dilation_increases_target_label_count(self):
        subject = _make_subject(wm_label=1, gm_label=2)
        n_before = (subject.label.data == 1).sum().item()
        t = RandomMorphologyTransform(
            label_to_dilate=[1], label_within=[2], nb_iter_min=2, nb_iter_max=3
        )
        out = t(subject)
        n_after = (out.label.data == 1).sum().item()
        assert n_after >= n_before

    def test_suffix_updated(self):
        subject = _make_subject()
        t = RandomMorphologyTransform(
            label_to_dilate=[1], label_within=[2],
            nb_iter_min=1, nb_iter_max=2, transform_suffix="dil"
        )
        out = t(subject)
        assert "dil" in out["suffix"]

    def test_raises_on_multiple_labelmaps(self):
        tensor = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        subject = tio.Subject(
            label1=label_map(tensor, torch.eye(4).numpy()),
            label2=label_map(tensor, torch.eye(4).numpy()),
        )
        t = RandomMorphologyTransform(
            label_to_dilate=[1], label_within=[2], nb_iter_min=1, nb_iter_max=2
        )
        with pytest.raises(NotImplementedError):
            t(subject)

    def test_morphology_dilate_static_method(self):
        """_morphology_dilate must dilate target label into within label."""
        import numpy as np
        data = np.zeros((1, 10, 10, 10), dtype=np.int64)
        data[0, 4:6, 4:6, 4:6] = 1  # target
        data[0, 3:7, 3:7, 3:7] = np.where(data[0, 3:7, 3:7, 3:7] == 0, 2, data[0, 3:7, 3:7, 3:7])
        n_before = (data == 1).sum()
        result = RandomMorphologyTransform._morphology_dilate(
            data.copy(), target_labels=[1], iterations=1, within_labels=[2]
        )
        assert (result == 1).sum() > n_before
        assert ((result == 1) & (data == 0)).sum() == 0  # never outside within

    @pytest.mark.parametrize("ndim", [3, 4])
    def test_morphology_erode_static_method(self, ndim):
        """_morphology_erode must shrink target label, replaced by within_labels."""
        import numpy as np
        data = np.zeros((10, 10, 10), dtype=np.int64)
        data[2:8, 2:8, 2:8] = 1
        if ndim == 4:
            data = data[None]
        n_before = (data == 1).sum()
        result = RandomMorphologyTransform._morphology_erode(
            data.copy(), target_labels=[1], iterations=1, within_labels=2
        )
        assert result.ndim == ndim
        assert 0 < (result == 1).sum() < n_before
        assert (result == 2).sum() == n_before - (result == 1).sum()

    def test_morphology_erode_removing_label_raises(self):
        """An erosion that would remove a label entirely must raise explicitly."""
        import numpy as np
        data = np.zeros((10, 10, 10), dtype=np.int64)
        data[4:6, 4:6, 4:6] = 1
        with pytest.raises(ValueError, match="removes label 1 entirely"):
            RandomMorphologyTransform._morphology_erode(
                data, target_labels=[1], iterations=2, within_labels=2
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
