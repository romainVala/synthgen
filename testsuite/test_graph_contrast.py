import random

import numpy as np
import pytest
import torch
import torchio as tio

from utils.tio_compat import label_map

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


@pytest.mark.skipif(not hasattr(tio, "SubjectsBatch"), reason="needs TorchIO 2")
def test_transform_and_qc():
    lab = torch.ones(1, 30, 30, 30, dtype=torch.long)       # WM
    lab[:, :, :, 15:] = 2                                    # GM
    lab[:, 8:22, 8:22, 8:22] = 13                            # edema
    lab[:, 11:19, 11:19, 11:19] = 10                         # core
    subject = tio.Subject(label=label_map(lab))
    subject["anomaly_synth_labels"] = [10, 13]
    t = GraphContrastLabelsToImage(label_key="label", image_key="synth_mri", default_mean=[0, 1],
                                   default_std=[0.001, 0.01], rose_k=[2, 2], rose_sigma=0.1)
    out = t(subject)
    info = out["contrast_info"]
    assert {tuple(e) for e in info["edges"]} == {(1, 13), (2, 13), (10, 13)}
    assert not info["violations"] and abs(info["delta"] - 0.2) < 1e-9
    qc = contrast_qc(out["synth_mri"].data, lab, [tuple(e) for e in info["edges"]])
    assert all(q["cnr"] > 5 for q in qc)   # tiny std, no noise: very high CNR

