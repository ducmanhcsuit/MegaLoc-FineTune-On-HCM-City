"""Unit tests for the HCM-VPR benchmark helpers (scripts/hcm_benchmark): no GPU, no dataset needed."""

import sys

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "hcm_benchmark"))
common = pytest.importorskip("common")
finetune = pytest.importorskip("finetune")


def frame(rows):
    return pd.DataFrame(rows, columns=["sequence_id", "utm_e", "utm_n"])


def test_gps_recall_ignores_same_sequence_reference():
    q = frame([("s1", 0.0, 0.0)])
    db = frame([("s1", 1.0, 0.0), ("s2", 10.0, 0.0), ("s3", 500.0, 0.0)])
    q_desc = np.array([[1.0, 0.0]])
    # The same-sequence image is the most similar one; it must not count as a hit or a candidate.
    db_desc = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    r = common.gps_recall(q_desc, db_desc / np.linalg.norm(db_desc, axis=1, keepdims=True), q, db, ks=(1, 2))
    assert r == {"R@1": 0.0, "R@2": 100.0}


def train_frame():
    # 6 places; place 0 and 1 are 5 m apart, all others are far away from everything.
    rows = []
    centres = {0: (0, 0), 1: (5, 0), 2: (1000, 0), 3: (2000, 0), 4: (3000, 0), 5: (4000, 0)}
    for code, (e, n) in centres.items():
        for k in range(3):
            rows.append({"image_path": f"{code}_{k}.jpg", "place_code": code, "utm_e": e + k, "utm_n": n})
    return pd.DataFrame(rows)


def test_clique_sampler_keeps_places_geographically_apart():
    df = train_frame()
    sampler = finetune.CliqueBatchSampler(df, places_per_branch=4, imgs_per_place=2, steps=30, geo_sep=25.0, seed=0)
    sampler.place_desc = torch.nn.functional.normalize(torch.randn(6, 16), dim=1)
    n = len(df)
    for batch in sampler:
        clique = [i - n for i in batch if i >= n]
        places = df.place_code.to_numpy()[clique]
        assert len(set(places)) == 4
        assert not {0, 1} <= set(places), "places 5 m apart must not share a clique batch"
        for p in set(places):
            assert (places == p).sum() == 2
        random_part = [i for i in batch if i < n]
        assert len(set(df.place_code.to_numpy()[random_part])) == 4


def test_branch_loss_drops_negatives_closer_than_geo_sep():
    pytest.importorskip("pytorch_metric_learning")
    loss = finetune.BranchLoss(geo_sep=25.0)
    desc = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1], [1.0, 0.05], [0.95, 0.0]]), dim=1)
    labels = torch.tensor([0, 0, 1, 1])
    near = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])  # every pair < 25 m
    far = near * 1000
    value_near, _ = loss(desc, labels, near)
    value_far, _ = loss(desc, labels, far)
    assert value_far > value_near  # hard negatives only count when they are really elsewhere
