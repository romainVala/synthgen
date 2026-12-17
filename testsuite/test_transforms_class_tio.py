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
from transforms_class.contrast_labels_to_image import ContrastLabelsToImage
from transforms_class.tio_base import SynthTransform, seeded_rng
from utils.tio_compat import TIO2, label_map
from utils.tio_v1_names import translate

REPO = Path(__file__).resolve().parents[1]


def _pv_subject():
    """Two-channel partial-volume map: channel 1 fraction ramps from 0 to 1 along x."""
    w = torch.linspace(0, 1, 8)[:, None, None].expand(8, 4, 4)
    return tio.Subject(label=label_map(torch.stack([1 - w, w]).float()))


needs_tio2 = pytest.mark.skipif(not TIO2, reason="label-to-image built on the TorchIO 2 LabelsToImage")


@needs_tio2
def test_contrast_partial_volumes():
    s = _pv_subject()
    t = ContrastLabelsToImage(label_key="label", image_key="img", default_mean=(0.2, 0.2), default_std=0)
    out = t(s)
    w = s["label"].data[1]
    torch.testing.assert_close(out["img"].data[0], torch.full_like(w, 0.2))  # both channels at 0.2
    s["label"].set_data((s["label"].data * 4).round().to(torch.uint8))  # counts: fractions = counts / their sum
    out = t(s)
    torch.testing.assert_close(out["img"].data[0], torch.full_like(w, 0.2))


@needs_tio2
def test_contrast_discrete_params_and_replay():
    lab = torch.zeros(1, 6, 6, 6, dtype=torch.int16)
    lab[0, 3:] = 2
    s = tio.Subject(label=label_map(lab))
    t = ContrastLabelsToImage(label_key="label", image_key="img", default_mean=(0, 1), default_std=(0.01, 0.1),
                              ignore_background=True)
    out = t(s)
    rec = out.applied_transforms[-1]
    assert rec.name == "ContrastLabelsToImage"
    assert set(rec.params) == {"means", "stds", "seed", "subvoxels", "contrast_info"}
    assert rec.params["subvoxels"] is None  # noise_resolution "lr"
    assert set(rec.params["means"]) == {2}  # background ignored
    img = out["img"].data[0]
    assert torch.all(img[:3] == 0)
    assert abs(float(img[3:].mean()) - rec.params["means"][2]) < 0.1
    assert out["contrast_info"]["means_all"] == {2: round(rec.params["means"][2], 4)}
    again = t.apply_with_params(s, rec.params)
    assert torch.equal(again["img"].data, out["img"].data)
    assert "img" not in s  # copy=True


@needs_tio2
def test_contrast_imposed_means():
    s = _pv_subject()
    s["imposed_means"] = {"means": {0: 0.3, 1: 0.7}, "stds": {0: 0.0, 1: 0.0}}
    out = ContrastLabelsToImage(label_key="label", image_key="img")(s)
    w = s["label"].data[1]
    torch.testing.assert_close(out["img"].data[0], 0.3 * (1 - w) + 0.7 * w)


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
    ("RandomBiasField", {"p": 1, "coefficients": 0.5, "order": 3}, "BiasField",
     {"p": 1, "std": pytest.approx(0.4), "scale": 0.01}),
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


def _run_generate_phantom(tmp_path, lab2img_edit=None):
    """generate.py on the phantom (one metastasis, pools 1 and 2 mm, one contrast) -> (process, run folder).

    lab2img_edit: optional function of the label_to_image JSON text (edited copy used by the run)."""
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
        elif line.startswith("label_to_image") and lab2img_edit is not None:
            src = REPO / line.split("=", 1)[1].strip()
            edited = tmp_path / src.name
            edited.write_text(lab2img_edit(src.read_text()))
            line = f"label_to_image = {edited}"
        lines.append(line)
    cfg = tmp_path / "cfg.ini"
    cfg.write_text("\n".join(lines))
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "generate.py", "-c", str(cfg), "-d", "1", "-a", "3", "-n", "1",
                        "--seed", "1", "-o", str(out)], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    (run,) = glob.glob(str(out / "generate_*"))
    return r, run


def test_generate_end_to_end(tmp_path):
    """generate.py on the phantom: one metastasis, pools 1 and 2 mm, one contrast (TorchIO 1: the constrained
    contrast becomes a plain RandomLabelsToImage)."""
    r, run = _run_generate_phantom(tmp_path)
    names = sorted(os.listdir(run))
    for prefix in ("HRLab_", "HRLabNoLes_", "Lab1mm_", "Lab2mm_", "Tis4D1mm_", "Tis4D2mm_", "Sim1mm_", "Sim2mm_",
                   "Info_", "metrics.csv"):
        assert any(n.startswith(prefix) for n in names), (prefix, names)
    (info,) = glob.glob(os.path.join(run, "Info_*.json"))
    d = json.load(open(info))
    assert [p["transform"] for p in d["anomaly_params"]] == ["PushingAnomaly"]
    assert [p["pool"] for p in d["pools"]] == [1, 2]
    if not TIO2:
        assert "RandomLabelsToImage" in r.stderr + r.stdout
        return
    l2i = [p["contrasts"][0]["label_to_image"][0] for p in d["pools"]]
    assert l2i[0]["name"] == "AnomalyContrastLabelsToImage"
    # contrast_info written once per contrast, not again in the history entry
    assert "contrast_info" not in l2i[0] and "edges" in d["pools"][0]["contrasts"][0]["contrast_info"]
    # tissue intensities drawn at the first pool, imposed exactly on the second (same_contrast_across_pools)
    assert all(l2i[1]["means"][k] == l2i[0]["means"][k] for k in l2i[1]["means"])
    assert [e["subvoxels"] for e in l2i] == [None, None]  # default noise_resolution "lr"


@needs_tio2
def test_generate_noise_resolution_hr(tmp_path):
    """noise_resolution "hr": stds at the resolution before pooling, subvoxels = p^3 recorded per pool in Info json."""
    _, run = _run_generate_phantom(tmp_path, lambda text: text.replace('"noise_resolution": "lr"',
                                                                       '"noise_resolution": "hr"'))
    (info,) = glob.glob(os.path.join(run, "Info_*.json"))
    d = json.load(open(info))
    l2i = [p["contrasts"][0]["label_to_image"][0] for p in d["pools"]]
    assert [e["subvoxels"] for e in l2i] == [1, 8]
