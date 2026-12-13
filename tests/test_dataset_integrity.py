"""Data tests on the frozen Mapillary HCM pilot (data/mapillary_hcm_vpr_v1).

These guard the properties the evaluation relies on: no leakage between splits, a real
geographic buffer, labels consistent with the documented grid/heading rule, and every
query having a reachable reference. Skipped automatically when the pilot is absent.
"""

import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
import pytest
from PIL import Image

from conftest import PILOT, PILOT_DESCRIPTORS

pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not (PILOT / "summary.json").is_file(), reason="không có bộ pilot")]

SPLITS = ("train_split", "val_queries", "val_database", "test_queries", "test_database")
REQUIRED = {"image_id", "sequence_id", "latitude", "longitude", "heading", "captured_at", "image_path",
            "utm_e", "utm_n", "grid_e", "grid_n", "heading_bin", "place_id", "creator"}


def load(name):
    with (PILOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def splits():
    return {name: load(name) for name in SPLITS}


@pytest.fixture(scope="module")
def summary():
    return json.loads((PILOT / "summary.json").read_text(encoding="utf-8"))


def xy(rows):
    return np.asarray([[float(r["utm_e"]), float(r["utm_n"])] for r in rows])


def min_distance(a, b):
    diff = xy(a)[:, None, :] - xy(b)[None, :, :]
    return float(np.sqrt((diff ** 2).sum(-1)).min())


def test_ds01_required_columns(splits):
    """TC-DS-01: mọi manifest split có đủ cột mà demo, evaluator và notebook cần."""
    for name, rows in splits.items():
        assert rows, name
        assert REQUIRED <= set(rows[0]), (name, REQUIRED - set(rows[0]))


def test_ds02_counts_match_summary(splits, summary):
    """TC-DS-02: số dòng/số place khớp summary.json."""
    assert len(splits["train_split"]) == summary["train_images"]
    assert len({r["place_id"] for r in splits["train_split"]}) == summary["train_places"]
    for key in ("val_database", "val_queries", "test_database", "test_queries"):
        assert len(splits[key]) == summary[key], key
    assert len(load("metadata")) == summary["downloaded_images"]


def test_ds03_unique_ids_within_split(splits):
    """TC-DS-03: image_id không trùng trong từng split."""
    for name, rows in splits.items():
        ids = [r["image_id"] for r in rows]
        assert len(ids) == len(set(ids)), name


def test_ds04_no_image_overlap_between_splits(splits):
    """TC-DS-04: không có ảnh nào nằm ở hai split (kể cả query/database cùng split)."""
    for a, b in combinations(SPLITS, 2):
        overlap = {r["image_id"] for r in splits[a]} & {r["image_id"] for r in splits[b]}
        assert not overlap, (a, b, sorted(overlap)[:5])


def test_ds05_no_place_overlap_between_train_val_test(splits):
    """TC-DS-05: place_id của train, val, test rời nhau."""
    places = {
        "train": {r["place_id"] for r in splits["train_split"]},
        "val": {r["place_id"] for r in splits["val_queries"] + splits["val_database"]},
        "test": {r["place_id"] for r in splits["test_queries"] + splits["test_database"]},
    }
    for a, b in combinations(places, 2):
        assert not places[a] & places[b], (a, b)


def test_ds06_geographic_buffer(splits, summary):
    """TC-DS-06: khoảng cách nhỏ nhất giữa hai split bất kỳ >= split_buffer_m (100 m)."""
    groups = {
        "train": splits["train_split"],
        "val": splits["val_queries"] + splits["val_database"],
        "test": splits["test_queries"] + splits["test_database"],
    }
    for a, b in combinations(groups, 2):
        assert min_distance(groups[a], groups[b]) >= summary["split_buffer_m"], (a, b)


def test_ds07_utm_n_strips_disjoint(splits, summary):
    """TC-DS-07: chia theo trục utm_n -> khoảng utm_n của các split không chồng nhau."""
    assert summary["split_axis"] == "utm_n"
    ranges = []
    for rows in (splits["train_split"], splits["val_queries"] + splits["val_database"],
                 splits["test_queries"] + splits["test_database"]):
        n = xy(rows)[:, 1]
        ranges.append((n.min(), n.max()))
    ranges.sort()
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert lo - hi >= summary["split_buffer_m"]


def test_ds08_place_id_follows_grid_rule(splits, summary):
    """TC-DS-08: place_id = hcm_{floor(E/20)}_{floor(N/20)}_h{((heading+45) mod 360) // 90}."""
    cell, hbin = summary["pseudo_label_grid_m"], summary["heading_bin_deg"]
    for name, rows in splits.items():
        for r in rows:
            assert int(r["grid_e"]) == int(float(r["utm_e"]) // cell), (name, r["image_id"])
            assert int(r["grid_n"]) == int(float(r["utm_n"]) // cell), (name, r["image_id"])
            assert int(r["heading_bin"]) == int((float(r["heading"]) + 45) % 360 // hbin), (name, r["image_id"])
            assert r["place_id"] == f"hcm_{r['grid_e']}_{r['grid_n']}_h{r['heading_bin']}"


def test_ds09_coordinates_inside_roi(splits, summary):
    """TC-DS-09: lat/lon nằm trong ROI W,S,E,N của summary.json; captured_at là epoch ms hợp lệ."""
    w, s, e, n = summary["roi_bbox_wsen"]
    for name, rows in splits.items():
        for r in rows:
            assert w <= float(r["longitude"]) <= e and s <= float(r["latitude"]) <= n, (name, r["image_id"])
            assert 1.2e12 < int(r["captured_at"]) < 2.0e12, (name, r["image_id"])
            assert 0 <= float(r["heading"]) <= 360


def test_ds10_filters_applied(splits):
    """TC-DS-10: không có panorama, không có ảnh tải lỗi trong manifest."""
    for name, rows in splits.items():
        assert {r["is_pano"] for r in rows} == {"False"}, name
        assert {r["download_error"] for r in rows} == {""}, name


def test_ds11_image_files_valid(splits):
    """TC-DS-11: mỗi image_path = images/{image_id}.jpg, tồn tại, là JPEG đọc được."""
    for name, rows in splits.items():
        for r in rows:
            assert r["image_path"] == f"images/{r['image_id']}.jpg"
            path = PILOT / r["image_path"]
            assert path.is_file(), path
            with Image.open(path) as image:
                assert image.format == "JPEG"
                image.verify()


def test_ds12_train_places_have_two_sequences(splits):
    """TC-DS-12: mỗi place train có >= 2 ảnh từ >= 2 sequence khác nhau (điều kiện gán nhãn)."""
    sequences = defaultdict(set)
    for r in splits["train_split"]:
        sequences[r["place_id"]].add(r["sequence_id"])
    assert min(len(s) for s in sequences.values()) >= 2


@pytest.mark.parametrize("split", ["val", "test"])
def test_ds13_every_query_has_reference(splits, split):
    """TC-DS-13: mọi query có ít nhất một ảnh database khác sequence trong 25 m và cùng place_id."""
    gallery = splits[f"{split}_database"]
    db_places = {r["place_id"] for r in gallery}
    g_xy, g_seq = xy(gallery), np.asarray([r["sequence_id"] for r in gallery])
    for q in splits[f"{split}_queries"]:
        assert q["place_id"] in db_places, q["image_id"]
        d = np.hypot(*(g_xy - [float(q["utm_e"]), float(q["utm_n"])]).T)
        assert np.any((d <= 25) & (g_seq != q["sequence_id"])), q["image_id"]


def test_ds14_unlabeled_and_metadata(splits):
    """TC-DS-14: ảnh trong split đều có trong metadata.csv; unlabeled.csv không chứa ảnh có nhãn."""
    metadata = {r["image_id"] for r in load("metadata")}
    labeled = {r["image_id"] for rows in splits.values() for r in rows}
    assert labeled <= metadata
    assert not labeled & {r["image_id"] for r in load("unlabeled")}


def test_ds15_attribution_present(splits):
    """TC-DS-15: mỗi ảnh có creator và mapillary_url khớp image_id (yêu cầu CC BY-SA)."""
    for rows in splits.values():
        for r in rows:
            assert r["creator"].strip()
            assert r["mapillary_url"] == f"https://www.mapillary.com/app/?pKey={r['image_id']}"


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("role", ["queries", "database"])
def test_ds16_demo_loader_accepts_manifests(split, role):
    """TC-DS-16: demo_retrieval.read_manifest đọc được 4 manifest mà app dùng."""
    import demo_retrieval

    images = demo_retrieval.read_manifest(split, role)
    assert len(images) == len(load(f"{split}_{role}"))


@pytest.mark.parametrize("split", ["val", "test"])
def test_ds17_evaluator_full_coverage(split):
    """TC-DS-17: evaluator chế độ metadata-only cho coverage 25 m = 100% trên val và test."""
    import evaluate_vpr as ev

    queries = ev.read_manifest(PILOT / f"{split}_queries.csv")
    gallery = ev.read_manifest(PILOT / f"{split}_database.csv")
    rows, _ = ev.evaluate(queries, gallery, gallery, None, 64, {})
    assert ev.summarize(rows, scored=False)[0]["coverage_25m_pct"] == 100


# ------------------------------------------------- regression on frozen descriptors

needs_descriptors = pytest.mark.skipif(not PILOT_DESCRIPTORS.is_file(), reason="không có descriptor pilot")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@needs_descriptors
def test_ds18_frozen_descriptor_provenance():
    """TC-DS-18: SHA-256 của manifest val và tệp descriptor khớp provenance đã lưu (dữ liệu chưa bị đổi)."""
    meta = json.loads(PILOT_DESCRIPTORS.with_suffix(".json").read_text(encoding="utf-8"))
    assert sha256(PILOT_DESCRIPTORS) == meta["descriptor_sha256"]
    for role in ("queries", "database"):
        path = PILOT / f"val_{role}.csv"
        recorded = next(v for k, v in meta["manifests"].items() if k.endswith(path.name))
        assert sha256(path) == recorded, path.name
    with np.load(PILOT_DESCRIPTORS) as archive:
        assert list(archive["descriptors"].shape) == meta["descriptor_shape"]


@needs_descriptors
def test_ds19_pretrained_recall_regression():
    """TC-DS-19: chấm lại descriptor MegaLoc pretrained đã đóng băng -> R@1@25m = 19/22, R@5@25m = 22/22."""
    import evaluate_vpr as ev

    queries = ev.read_manifest(PILOT / "val_queries.csv")
    gallery = ev.read_manifest(PILOT / "val_database.csv")
    descriptors = (ev.load_descriptors(PILOT_DESCRIPTORS, queries.image_ids),
                   ev.load_descriptors(PILOT_DESCRIPTORS, gallery.image_ids))
    rows, rankings = ev.evaluate(queries, gallery, gallery, descriptors, 64, {})
    result = ev.summarize(rows, scored=True)[0]
    assert sum(r["hit_at_1_25m"] for r in rows) == 19
    assert result["recall_at_5_25m_pct"] == 100
    assert (result["n_ranking_error_25m"], result["n_retrieval_miss_25m"]) == (3, 0)
    assert result["top1_error_median_m"] == pytest.approx(10.009, abs=1e-3)
    assert len(rankings) == 22 * 10


@needs_descriptors
def test_ds20_demo_ranking_agrees_with_evaluator():
    """TC-DS-20: rank_matches của demo và evaluator cho cùng ảnh hạng 1 trên mọi query val."""
    import demo_retrieval as dr
    import evaluate_vpr as ev

    q_images, g_images = dr.read_manifest("val", "queries"), dr.read_manifest("val", "database")
    q_vec = ev.load_descriptors(PILOT_DESCRIPTORS, [i.image_id for i in q_images])
    g_vec = ev.load_descriptors(PILOT_DESCRIPTORS, [i.image_id for i in g_images])
    queries, gallery = ev.read_manifest(PILOT / "val_queries.csv"), ev.read_manifest(PILOT / "val_database.csv")
    _, rankings = ev.evaluate(queries, gallery, gallery, (q_vec, g_vec), 64, {})
    evaluator_top1 = {r["query_id"]: r["reference_id"] for r in rankings if r["rank"] == 1}
    for image, vector in zip(q_images, q_vec):
        best, _ = dr.rank_matches(vector, g_vec, g_images, 1, image)[0]
        assert best.image_id == evaluator_top1[image.image_id]
