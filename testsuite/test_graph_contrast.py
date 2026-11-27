import random

import numpy as np
import torch
import torchio as tio

from transforms_class.contrast_graph import (
    anomaly_edges, check_allocation, contrast_qc, label_adjacency,
    max_feasible_delta, sample_contrasted_means,
)
from transforms_class.GraphContrastLabelsToImage import GraphContrastLabelsToImage

# tumour scene: WM=1 GM=2 Cereb=3 CSF=4 core=10 nec=11 ring=12 edWM=13 edGM=14 edCer=15
LABELS = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15]
ADJ = [(1, 13), (2, 14), (3, 15), (13, 14), (13, 15), (14, 15), (12, 13), (12, 14), (12, 15),
       (10, 12), (11, 12), (10, 11), (2, 4), (1, 2), (3, 4), (4, 14), (4, 15), (10, 13)]
ANO = [10, 11, 12, 13, 14, 15]


def test_adjacency_simple():
    lab = torch.zeros(6, 6, 6, dtype=torch.long)
    lab[:3] = 1
    lab[3:] = 2
    lab[1, 2, 2] = 5
    adj = label_adjacency(lab)
    assert set(adj) == {(1, 2), (1, 5)}
    assert adj[(1, 5)] == 6


def test_edges_only_anomaly():
    adj = {e: 10 for e in ADJ}
    edges = anomaly_edges(adj, ANO)
    assert (1, 2) not in edges and (2, 4) not in edges
    assert (1, 13) in edges and (12, 14) in edges


def test_sampler_never_violates():
    rng = random.Random(0)
    edges = anomaly_edges({e: 1 for e in ADJ}, ANO)
    cap = max_feasible_delta(sorted({l for e in edges for l in e}), edges)
    assert cap >= 1 / 3 - 1e-9  # largest clique ring + 3 edemas -> 4 colours
    for delta in [0.1, 0.2, 0.25, 0.3, cap * 0.999]:
        for _ in range(200):
            mu, _m = sample_contrasted_means(LABELS, edges, delta, rng=rng)
            assert not check_allocation(mu, edges, delta)
            assert all(0 <= v <= 1 for v in mu.values())


def test_transform_and_qc():
    lab = torch.ones(1, 30, 30, 30, dtype=torch.long)       # WM
    lab[:, :, :, 15:] = 2                                    # GM
    lab[:, 8:22, 8:22, 8:22] = 13                            # edema
    lab[:, 11:19, 11:19, 11:19] = 10                         # core
    subject = tio.Subject(label=tio.LabelMap(tensor=lab))
    subject["anomaly_synth_labels"] = [10, 13]
    t = GraphContrastLabelsToImage(label_key="label", image_key="synth_mri", default_mean=[0, 1],
                                   default_std=[0.001, 0.01], rose_k=[2, 2], rose_sigma=0.1)
    out = t(subject)
    info = out["contrast_info"]
    assert {tuple(e) for e in info["edges"]} == {(1, 13), (2, 13), (10, 13)}
    assert not info["violations"] and abs(info["delta"] - 0.2) < 1e-9
    qc = contrast_qc(out["synth_mri"].data, lab, [tuple(e) for e in info["edges"]])
    assert all(q["cnr"] > 5 for q in qc)   # tiny std, no noise: very high CNR


def _tumor_for_eat(eat):
    from transforms_class.TumorTransform import TumorTransform
    t = TumorTransform(labels_to_target=[2], lesion_labels=[292, 293, 294],
                       labels_for_edema=None, p_edema_eat_host=1.0 if eat else 0.0,
                       edema_eat_from=[296], edema_eat_to=[295], edema_proba=1)
    t.original_edema_labels = {295: [2], 296: [4]}
    t.eat_host = eat
    t.edema_proba = True
    return t


def _scene():
    lab = torch.full((1, 20, 20, 20), 2, dtype=torch.long)   # WM
    lab[:, :, :, 14:] = 4                                     # GM
    full = torch.zeros_like(lab)
    full[:, 4:16, 4:16, 4:18] = 4                             # edema (3 + 1)
    full[:, 8:12, 8:12, 8:12] = 1                             # core
    return lab, full


def test_edema_two_hosts_distinct():
    lab, full = _scene()
    t = _tumor_for_eat(False)
    t.eaten_mask = None
    res, lesions, _ = t.add_lesion_labels(lab, full)
    assert 296 in res.unique() and 295 in res.unique()
    assert t.eaten_mask is None


def test_edema_eats_gm():
    lab, full = _scene()
    t = _tumor_for_eat(True)
    t.eaten_mask = None
    res, lesions, _ = t.add_lesion_labels(lab, full)
    assert 296 not in res.unique() and 295 in res.unique()
    subject = tio.Subject(label=tio.LabelMap(tensor=res), __label_without_lesion=tio.LabelMap(tensor=lab.clone()))
    t._eat_host_in_label_without_lesion(subject)
    noles = subject["__label_without_lesion"].data
    eaten = t.eaten_mask.reshape(noles.shape)
    assert (noles[eaten] == 2).all()                          # GM under edema -> WM
    assert (noles[:, :, :, 18:] == 4).all()                   # GM outside edema unchanged
    assert subject["edema_host_eaten"]
