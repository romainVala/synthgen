import random

import torch

from transforms_class.anomaly_contrast import (DEFAULT_ROLES, compute_hosts, constrain_means, feasible_delta_cap,
                                               lesion_pairs)
from transforms_class.contrast_graph import check_allocation


def _maps():
    healthy = torch.full((10, 10, 10), 9)
    healthy[:, :, 5:] = 12           # WM | GM
    lab = healthy.clone()
    lab[2:6, 2:6, 3:7] = 30          # edema over WM and GM
    lab[3:5, 3:5, 4:6] = 29          # enhancing
    lab[3, 3, 4] = 27                # core
    return lab, healthy


def test_hosts_fractions():
    lab, healthy = _maps()
    hosts = compute_hosts(lab, healthy, [27, 29, 30])
    assert set(hosts[30]) == {9, 12} and abs(sum(hosts[30].values()) - 1) < 1e-6
    assert compute_hosts(lab, healthy, [30], host_min_fraction=0.9)[30] == {}


def test_pairs_and_constraint():
    lab, healthy = _maps()
    hosts = compute_hosts(lab, healthy, [27, 29, 30])
    lesions = [{"subtype": "glioblastoma", "labels": {27: "Tumor_core", 29: "Tumor_enhancing", 30: "edema_WM"}}]
    cfg = {"default": [["*", "host"], ["*", "*"]], "glioblastoma": [["enhancing", "core"], ["edema", "host"]]}
    edges, info = lesion_pairs(lesions, hosts, cfg, DEFAULT_ROLES)
    assert edges == [(9, 30), (12, 30), (27, 29)]
    edges_d, _ = lesion_pairs([{**lesions[0], "subtype": "other"}], hosts, cfg, DEFAULT_ROLES)
    assert (27, 30) in edges_d and (9, 27) in edges_d
    for seed in range(50):
        rng = random.Random(seed)
        mu0 = {l: rng.random() for l in (0, 9, 12, 27, 29, 30)}
        delta = min(0.3, feasible_delta_cap(edges_d, 0, 1) * 0.999)
        mu, method = constrain_means(mu0, [27, 29, 30], edges_d, delta, 0, 1, rng)
        assert not check_allocation(mu, edges_d, delta), method
        assert mu[0] == mu0[0]           # labels outside the pairs untouched
        if method in ("already_ok", "anomaly_only"):
            assert mu[9] == mu0[9] and mu[12] == mu0[12]   # healthy kept
