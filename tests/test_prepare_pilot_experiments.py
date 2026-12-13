"""Tests for scripts/prepare_pilot_experiments.py (direction galleries and checkpoint-clean manifests)."""

import csv
import zipfile

import pytest

import prepare_pilot_experiments as pp
from conftest import write_csv

DAY_MS = 86_400_000


def grow(image_id, seq, e=0.0, n=0.0, heading=0.0, day=0.0):
    return {"image_id": image_id, "sequence_id": seq, "utm_e": str(e), "utm_n": str(n),
            "heading": str(heading), "captured_at": str(int(day * DAY_MS))}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "OUTPUT", tmp_path / "outputs")
    return tmp_path / "outputs"


# ---------------------------------------------------------------- helpers

class TestGeometryHelpers:
    def test_pp01_distance(self):
        """TC-PP-01: khoảng cách UTM giữa hai dòng CSV (chuỗi số)."""
        assert pp.distance(grow("a", "s", 0, 0), grow("b", "s", 6, 8)) == pytest.approx(10)

    @pytest.mark.parametrize("h1,h2,gap", [(350, 10, 20), (10, 350, 20), (0, 180, 180), (90, 90, 0), (0, 359, 1)])
    def test_pp02_heading_gap_wraps(self, h1, h2, gap):
        """TC-PP-02: chênh hướng vòng tròn nằm trong [0, 180]."""
        assert pp.heading_gap(grow("a", "s", heading=h1), grow("b", "s", heading=h2)) == pytest.approx(gap)

    def test_pp03_capture_gap_days(self):
        """TC-PP-03: captured_at (ms) -> chênh lệch theo ngày, đối xứng."""
        a, b = grow("a", "s", day=0), grow("b", "s", day=36.5)
        assert pp.capture_gap(a, b) == pytest.approx(36.5) == pp.capture_gap(b, a)


# ---------------------------------------------------------------- direction_galleries

def triplet(prefix="", e=0.0, heading=0.0, spacing=2.0):
    return [grow(f"{prefix}2", f"{prefix}S1", e, 0, heading),
            grow(f"{prefix}1", f"{prefix}S2", e + spacing, 0, heading + 10),
            grow(f"{prefix}3", f"{prefix}S3", e, spacing, heading + 180)]


FILLER = [grow("f1", "F1", 5000, 0, 0), grow("f2", "F2", 9000, 0, 90)]


class TestDirectionGalleries:
    def test_pp04_selects_triplet_and_writes_galleries(self, output):
        """TC-PP-04: một bộ ba hợp lệ -> anchor/similar xếp theo image_id, opposite đúng; 2 gallery loại đúng ảnh."""
        design = pp.direction_galleries(triplet() + FILLER)
        assert design["matched_triplets"] == 1 and design["references_per_gallery"] == 4
        (t,) = read(output / "pilot_direction" / "matched_triplets.csv")
        assert (t["anchor_id"], t["similar_id"], t["opposite_id"]) == ("1", "2", "3")
        assert float(t["max_pair_distance_m"]) == pytest.approx(round(8 ** 0.5, 3))
        same = {r["image_id"] for r in read(output / "pilot_direction" / "gallery_same_direction.csv")}
        mixed = {r["image_id"] for r in read(output / "pilot_direction" / "gallery_mixed_direction.csv")}
        assert same == {"1", "2", "f1", "f2"} and mixed == {"1", "3", "f1", "f2"}

    def test_pp05_gallery_rows_keep_all_columns(self, output):
        """TC-PP-05: gallery xuất ra giữ nguyên các cột gốc."""
        pp.direction_galleries(triplet() + FILLER)
        rows = read(output / "pilot_direction" / "gallery_same_direction.csv")
        assert set(rows[0]) == set(grow("x", "y"))

    @pytest.mark.parametrize("mutate", [
        pytest.param(lambda g: g[2].update(utm_n="15.1"), id="span>15m"),
        pytest.param(lambda g: g[2].update(captured_at=str(366 * DAY_MS)), id="gap>365d"),
        pytest.param(lambda g: g[1].update(heading="31"), id="similar>30deg"),
        pytest.param(lambda g: g[2].update(heading="134"), id="opposite<135deg"),
        pytest.param(lambda g: g[1].update(sequence_id="S1"), id="duplicate-sequence"),
    ])
    def test_pp06_rejection_rules(self, output, mutate):
        """TC-PP-06: vi phạm một điều kiện (khoảng cách, thời gian, hướng, sequence) -> không có bộ ba -> ValueError."""
        gallery = triplet() + FILLER
        mutate(gallery)
        with pytest.raises(ValueError, match="no matching reference triplets"):
            pp.direction_galleries(gallery)

    @pytest.mark.parametrize("field,value", [("utm_n", "15"), ("captured_at", str(365 * DAY_MS)),
                                             ("heading", "135")])
    def test_pp07_inclusive_boundaries(self, output, field, value):
        """TC-PP-07: đúng biên (15 m, 365 ngày, 135°) vẫn được chấp nhận."""
        gallery = triplet() + FILLER
        gallery[2][field] = value
        if field == "utm_n":  # đặt ảnh 1 trùng ảnh 2 để khoảng cách lớn nhất đúng 15 m
            gallery[1]["utm_e"] = "0"
        if field == "heading":
            gallery[0]["heading"], gallery[1]["heading"] = "0", "0"
        assert pp.direction_galleries(gallery)["matched_triplets"] == 1

    def test_pp08_images_never_reused(self, output):
        """TC-PP-08: các bộ ba chồng ảnh -> chọn tham lam theo span nhỏ nhất, mỗi ảnh dùng tối đa một lần."""
        gallery = triplet(spacing=1.0) + [grow("4", "S4", 0, 3, 5)] + triplet("b", e=2000) + FILLER
        pp.direction_galleries(gallery)
        rows = read(output / "pilot_direction" / "matched_triplets.csv")
        ids = [r[k] for r in rows for k in ("anchor_id", "similar_id", "opposite_id")]
        assert len(ids) == len(set(ids))
        assert len(rows) == 2
        assert rows[0]["max_pair_distance_m"] == str(round(2 ** 0.5, 3))


# ---------------------------------------------------------------- checkpoint_manifests

class TestCheckpointManifests:
    @pytest.fixture
    def pilot(self, tmp_path, monkeypatch, output):
        root = tmp_path / "pilot"
        monkeypatch.setattr(pp, "PILOT", root)
        monkeypatch.setattr(pp, "ARCHIVE", tmp_path / "ckpt.zip")
        train = [grow("t1", "SA"), grow("t2", "SB"), grow("t3", "SC")]
        write_csv(root / "train_split.csv", train)

        def archive(train_ids, query_ids=(), db_ids=()):
            with zipfile.ZipFile(pp.ARCHIVE, "w") as z:
                for role, ids in (("train_split", train_ids), ("val_queries", query_ids), ("val_database", db_ids)):
                    body = "image_path\n" + "".join(f"/kaggle/input/images/{i}.jpg\n" for i in ids)
                    z.writestr(f"megaloc_vietnam/{role}.csv", "﻿" + body)
        return archive

    def test_pp09_removes_sequences_used_by_checkpoint(self, pilot, output):
        """TC-PP-09: ảnh val cùng sequence với ảnh đã dùng để train/chọn checkpoint bị loại khỏi manifest sạch."""
        pilot(["t1"], query_ids=["t2"])
        queries = [grow("q1", "SA"), grow("q2", "SX"), grow("q3", "SB")]
        gallery = [grow("g1", "SC"), grow("g2", "SB"), grow("g3", "SY")]
        design = pp.checkpoint_manifests(queries, gallery)
        assert design == {
            "archived_train_and_checkpoint_selection_images": 2,
            "archived_train_and_checkpoint_selection_sequences": 2,
            "queries_before": 3, "queries_after": 1, "references_before": 3, "references_after": 2,
        }
        assert [r["image_id"] for r in read(output / "pilot_checkpoint" / "queries.csv")] == ["q2"]
        assert [r["image_id"] for r in read(output / "pilot_checkpoint" / "gallery.csv")] == ["g1", "g3"]

    def test_pp10_archive_id_unknown_to_pilot(self, pilot):
        """TC-PP-10: ID trong archive không có trong train_split pilot -> ValueError (không join được)."""
        pilot(["t1", "ghost"])
        with pytest.raises(ValueError, match="cannot be joined"):
            pp.checkpoint_manifests([grow("q", "SX")], [grow("g", "SY")])

    def test_pp11_archive_intersects_validation(self, pilot):
        """TC-PP-11: ảnh đã dùng cho checkpoint xuất hiện trong val -> ValueError (rò rỉ)."""
        pilot(["t1"], db_ids=["t3"])
        with pytest.raises(ValueError, match="intersect pilot validation"):
            pp.checkpoint_manifests([grow("q", "SX")], [grow("t3", "SC")])

    def test_pp12_missing_archive_member(self, pilot):
        """TC-PP-12: archive thiếu val_database.csv -> KeyError."""
        with zipfile.ZipFile(pp.ARCHIVE, "w") as z:
            z.writestr("megaloc_vietnam/train_split.csv", "image_path\nimages/t1.jpg\n")
        with pytest.raises(KeyError):
            pp.checkpoint_manifests([grow("q", "SX")], [grow("g", "SY")])
