"""transforms_class base (tio_base), v1 -> v2 name table and generate.py end to end, TorchIO 1.x and 2.x."""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torchio as tio

from testsuite.phantom import phantom_subject
from transforms_class import OneHotTransform, RandomMorphologyTransform
from transforms_class.tio_base import LabelsToImage, RandomLabelsToImage, SynthTransform, seeded_rng
from utils.tio_compat import TIO2, label_map
from utils.tio_v1_names import translate

REPO = Path(__file__).resolve().parents[1]


def _pv_subject():
    """Two-channel partial-volume map: channel 1 fraction ramps from 0 to 1 along x."""
    w = torch.linspace(0, 1, 8)[:, None, None].expand(8, 4, 4)
    return tio.Subject(label=label_map(torch.stack([1 - w, w]).float()))


def test_labels_to_image_partial_volumes():
    s = _pv_subject()
    out = LabelsToImage(label_key="label", mean=[0.2, 1.0], std=[0.0, 0.0], image_key="img")(s)
    w = s["label"].data[1]
    torch.testing.assert_close(out["img"].data[0], 0.2 * (1 - w) + 1.0 * w)
    assert out["label"].data.shape[0] == 2  # label map untouched


def test_labels_to_image_discrete_used_labels():
    lab = torch.zeros(1, 6, 6, 6, dtype=torch.int16)
    lab[0, 3:] = 2
    s = tio.Subject(label=label_map(lab))
    out = LabelsToImage(label_key="label", mean=[0.5, 0.9], std=[0, 0], image_key="img", used_labels=[2])(s)
    img = out["img"].data[0]
    assert torch.all(img[3:] == 0.9) and torch.all(img[:3] == 0)
    assert torch.equal(out["label"].data, lab)  # unused labels not erased from the label map


def test_random_labels_to_image_ranges():
    s = _pv_subject()
    out = RandomLabelsToImage(label_key="label", image_key="img", mean=[(0.1, 0.1), (0.8, 0.8)],
                              std=[0, 0])(s)
    w = s["label"].data[1]
    torch.testing.assert_close(out["img"].data[0], 0.1 * (1 - w) + 0.8 * w)


def test_onehot_roundtrip():
    s = phantom_subject(shape=(20, 22, 20))
    lab = s["label"].data.clone()
    oh = OneHotTransform()(s)
    assert oh["label"].data.shape[0] == int(lab.max()) + 1
    back = OneHotTransform(invert_transform=True)(oh)
    assert torch.equal(back["label"].data.long(), lab.long())


def test_seeded_rng_restores_state():
    torch.manual_seed(0)
    ref = torch.rand(3)
    torch.manual_seed(0)
    with seeded_rng(123):
        a = torch.rand(2), np.random.rand(), __import__("random").random()
    with seeded_rng(123):
        b = torch.rand(2), np.random.rand(), __import__("random").random()
    assert torch.equal(a[0], b[0]) and a[1:] == b[1:]
    assert torch.equal(torch.rand(3), ref)  # global stream unchanged by the seeded blocks


@pytest.mark.skipif(not TIO2, reason="seed / replay: TorchIO 2 history")
def test_v2_seed_history_and_replay():
    s = _pv_subject()
    t = RandomLabelsToImage(label_key="label", image_key="img")
    out = t(s)
    rec = [r for r in out.applied_transforms if r.name == "RandomLabelsToImage"][-1]
    assert set(rec.params) == {"seed"}
    again = t.apply_with_params(s, rec.params)
    assert torch.equal(again["img"].data, out["img"].data)
    other = t(s)
    assert not torch.equal(other["img"].data, out["img"].data)


@pytest.mark.skipif(not TIO2, reason="TorchIO 2 batch path")
def test_v2_morphology_seed_replay():
    s = phantom_subject(shape=(20, 22, 20))
    s["suffix"] = ""
    t = RandomMorphologyTransform(label_to_dilate=[[153]], label_within=[47], nb_iter_min=1, nb_iter_max=4)
    out = t(s)
    rec = out.applied_transforms[-1]
    replay = t.apply_with_params(s, rec.params)
    assert torch.equal(replay["label"].data, out["label"].data)
    assert out["suffix"].startswith("dil_It")


def test_synth_transform_subclass_on_subject():
    class AddOne(SynthTransform):
        image_types = (tio.ScalarImage,)

        def transform_subject(self, subject):
            for im in self.get_images(subject):
                im.set_data(im.data + 1)
            return subject

    s = tio.Subject(t1=tio.ScalarImage(torch.zeros(1, 2, 2, 2)) if TIO2
                    else tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 2)), label=label_map(torch.zeros(1, 2, 2, 2)))
    out = AddOne()(s)
    assert torch.all(out["t1"].data == 1) and torch.all(out["label"].data == 0)
    assert torch.all(s["t1"].data == 0)  # copy=True by default


@pytest.mark.parametrize("name,attrs,new_name,expected", [
    ("RandomAffine", {"degrees": 20, "scales": 0.3, "translation": 10, "p": 0},
     "Affine", {"degrees": (-20.0, 20.0), "scales": (0.7, 1.3), "translation": (-10.0, 10.0), "p": 0}),
    ("RandomNoise", {"mean": 0, "std": [0.01, 0.1]}, "Noise", {"mean": 0.0, "std": (0.01, 0.1)}),
    ("RandomNoise", {"std": 0.1}, "Noise", {"std": (0.0, 0.1)}),
    ("RescaleIntensity", {"out_min_max": [0, 1], "percentiles": [0, 100]}, "Normalize",
     {"out_min": 0.0, "out_max": 1.0, "percentile_low": 0.0, "percentile_high": 100.0}),
    ("RandomElasticDeformation", {"num_control_points": 30, "max_displacement": 4}, "ElasticDeformation",
     {"num_control_points": 30, "max_displacement": 4}),
    ("PushingAnomaly", {"type": "metastasis"}, "PushingAnomaly", {"type": "metastasis"}),
])
def test_translate_v1_names(name, attrs, new_name, expected):
    got_name, got = translate(name, attrs)
    assert got_name == new_name and got == expected


@pytest.mark.skipif(not TIO2, reason="the translated transforms are TorchIO 2 classes")
def test_translated_transforms_build():
    for name, attrs in [("RandomAffine", {"degrees": 20, "scales": 0.3, "translation": 10}),
                        ("RandomNoise", {"std": [0.01, 0.1]}), ("RandomBiasField", {"coefficients": 0.5}),
                        ("RescaleIntensity", {"out_min_max": [0, 1]}),
                        ("RandomElasticDeformation", {"num_control_points": 7, "max_displacement": 4})]:
        n, a = translate(name, attrs)
        getattr(tio, n)(**a)


def test_generate_end_to_end(tmp_path):
    """generate.py on the phantom: one metastasis, pools 1 and 2 mm, one contrast."""
    data = tmp_path / "data"
    data.mkdir()
    phantom_subject()["label"].save(str(data / "phantom_1mm.nii.gz"))
    ini = (REPO / "run_jobs_with_config/configs/anomaly_contrast/configs_anomaly_contrast.ini").read_text()
    lines = []
    for line in ini.splitlines():
        if line.startswith("subject_dir"):
            line = f"subject_dir = {data}"
        elif line.startswith("nb_pool"):
            line = "nb_pool = [1, 2]"
        lines.append(line)
    cfg = tmp_path / "cfg.ini"
    cfg.write_text("\n".join(lines))
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "generate.py", "-c", str(cfg), "-d", "1", "-a", "3", "-n", "1",
                        "--seed", "1", "-o", str(out)], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    (run,) = glob.glob(str(out / "generate_*"))
    names = sorted(os.listdir(run))
    for prefix in ("HRLab_", "HRLabNoLes_", "Lab1mm_", "Lab2mm_", "Tis4D1mm_", "Tis4D2mm_", "Sim1mm_", "Sim2mm_",
                   "Info_", "metrics.csv"):
        assert any(n.startswith(prefix) for n in names), (prefix, names)
    (info,) = glob.glob(os.path.join(run, "Info_*.json"))
    d = json.load(open(info))
    assert [p["transform"] for p in d["anomaly_params"]] == ["PushingAnomaly"]
    assert [p["pool"] for p in d["pools"]] == [1, 2]
    assert d["pools"][0]["contrasts"][0]["label_to_image"][0]["name"] == "AnomalyContrastLabelsToImage"
