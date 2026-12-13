"""Unit and CLI tests for scripts/evaluate_vpr.py (GPS-based Recall@K evaluator)."""

import csv
import json
import sys

import numpy as np
import pytest

import evaluate_vpr as ev
from conftest import write_csv


def mrow(image_id, seq, e, n, heading="", route_block=""):
    return {"image_id": image_id, "sequence_id": seq, "utm_e": e, "utm_n": n,
            "heading": heading, "route_block": route_block}


def manifest(rows):
    return ev.Manifest(
        [r["image_id"] for r in rows],
        np.asarray([r["sequence_id"] for r in rows]),
        np.asarray([[float(r["utm_e"]), float(r["utm_n"])] for r in rows]),
        np.asarray([float(r["heading"]) if r["heading"] != "" else np.nan for r in rows]),
        [r["route_block"] for r in rows],
    )


def unit(*angles_deg):
    return np.asarray([[np.cos(np.radians(a)), np.sin(np.radians(a))] for a in angles_deg], dtype=np.float32)


def write_npz(path, ids, vectors):
    np.savez(path, image_ids=np.asarray(ids, dtype=str), descriptors=np.asarray(vectors, dtype=np.float32))
    return path


# ---------------------------------------------------------------- read_manifest

class TestReadManifest:
    def test_ev01_valid(self, tmp_path):
        """TC-EV-01: manifest hợp lệ -> Manifest với mảng tọa độ, sequence, heading, route_block."""
        path = write_csv(tmp_path / "q.csv", [mrow("a", "s1", 1, 2, 45, "rb1"), mrow("b", "s2", 3, 4)])
        m = ev.read_manifest(path)
        assert m.image_ids == ["a", "b"]
        assert m.sequences.tolist() == ["s1", "s2"]
        np.testing.assert_array_equal(m.coordinates, [[1, 2], [3, 4]])
        assert m.headings[0] == 45 and np.isnan(m.headings[1])
        assert m.route_blocks == ["rb1", ""]

    def test_ev02_missing_required_columns(self, tmp_path):
        """TC-EV-02: thiếu cột bắt buộc -> ValueError liệt kê cột thiếu theo thứ tự chữ cái."""
        path = write_csv(tmp_path / "q.csv", [{"image_id": "a", "utm_n": 1}])
        with pytest.raises(ValueError, match="sequence_id, utm_e"):
            ev.read_manifest(path)

    @pytest.mark.parametrize("field", ["image_id", "sequence_id"])
    def test_ev03_blank_ids(self, tmp_path, field):
        """TC-EV-03: image_id/sequence_id rỗng hoặc toàn khoảng trắng -> ValueError có số dòng."""
        path = write_csv(tmp_path / "q.csv", [mrow("a", "s", 0, 0), mrow("b", "s", 0, 0) | {field: "  "}])
        with pytest.raises(ValueError, match=r"q\.csv:3"):
            ev.read_manifest(path)

    def test_ev04_duplicate_image_id(self, tmp_path):
        """TC-EV-04: image_id trùng (kể cả khác khoảng trắng) -> ValueError."""
        path = write_csv(tmp_path / "q.csv", [mrow("a", "s1", 0, 0), mrow(" a ", "s2", 0, 0)])
        with pytest.raises(ValueError, match="duplicate image_id a"):
            ev.read_manifest(path)

    @pytest.mark.parametrize("value,message", [("abc", "numeric"), ("", "numeric"),
                                               ("nan", "nonfinite"), ("inf", "nonfinite")])
    def test_ev05_bad_coordinates(self, tmp_path, value, message):
        """TC-EV-05: UTM không phải số hoặc không hữu hạn -> ValueError tương ứng."""
        path = write_csv(tmp_path / "q.csv", [mrow("a", "s", value, 0)])
        with pytest.raises(ValueError, match=message):
            ev.read_manifest(path)

    def test_ev06_heading_deg_preferred(self, tmp_path):
        """TC-EV-06: có cả heading_deg và heading -> dùng heading_deg; heading_deg rỗng -> fallback heading."""
        rows = [mrow("a", "s", 0, 0, 10) | {"heading_deg": 200}, mrow("b", "s", 0, 0, 30) | {"heading_deg": ""}]
        m = ev.read_manifest(write_csv(tmp_path / "q.csv", rows))
        assert m.headings.tolist() == [200, 30]

    @pytest.mark.parametrize("value,expected", [("0", 0.0), ("360", 360.0), ("-0.1", None),
                                                ("360.1", None), ("north", None), ("", None)])
    def test_ev07_heading_range(self, tmp_path, value, expected):
        """TC-EV-07: heading ngoài [0, 360] hoặc không đọc được -> NaN (không làm hỏng cả file)."""
        m = ev.read_manifest(write_csv(tmp_path / "q.csv", [mrow("a", "s", 0, 0, value)]))
        assert (np.isnan(m.headings[0]) if expected is None else m.headings[0] == expected)

    def test_ev08_empty_manifest(self, tmp_path):
        """TC-EV-08: CSV chỉ có header -> ValueError 'has no images'."""
        path = tmp_path / "q.csv"
        path.write_text("image_id,sequence_id,utm_e,utm_n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="has no images"):
            ev.read_manifest(path)

    def test_ev09_optional_columns_absent(self, tmp_path):
        """TC-EV-09: không có cột heading/route_block -> heading NaN, route_block rỗng."""
        path = write_csv(tmp_path / "q.csv", [{"image_id": "a", "sequence_id": "s", "utm_e": 1, "utm_n": 2}])
        m = ev.read_manifest(path)
        assert np.isnan(m.headings[0]) and m.route_blocks == [""]


# ---------------------------------------------------------------- load_descriptors

class TestLoadDescriptors:
    def test_ev10_reorders_and_normalizes(self, tmp_path):
        """TC-EV-10: descriptor được sắp theo thứ tự manifest và chuẩn hóa L2; ID thừa được bỏ qua."""
        path = write_npz(tmp_path / "d.npz", ["x", "b", "a"], [[9, 9], [0, 2], [3, 4]])
        out = ev.load_descriptors(path, ["a", "b"])
        np.testing.assert_allclose(out, [[0.6, 0.8], [0, 1]], atol=1e-6)
        assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]

    def test_ev11_bytes_ids_accepted(self, tmp_path):
        """TC-EV-11: image_ids kiểu bytes (dtype S) vẫn khớp với ID chuỗi."""
        path = tmp_path / "d.npz"
        np.savez(path, image_ids=np.asarray([b"a"]), descriptors=np.ones((1, 3), np.float32))
        assert ev.load_descriptors(path, ["a"]).shape == (1, 3)

    def test_ev12_missing_arrays(self, tmp_path):
        """TC-EV-12: NPZ thiếu mảng image_ids/descriptors -> ValueError."""
        path = tmp_path / "d.npz"
        np.savez(path, ids=np.asarray(["a"]), descriptors=np.ones((1, 2)))
        with pytest.raises(ValueError, match="requires arrays"):
            ev.load_descriptors(path, ["a"])

    @pytest.mark.parametrize("ids,vectors,message", [
        (np.asarray([["a"]]), np.ones((1, 2)), "one-dimensional string"),
        (np.asarray([1, 2]), np.ones((2, 2)), "one-dimensional string"),
        (np.asarray(["a"]), np.ones(2), "floating-point row"),
        (np.asarray(["a", "b"]), np.ones((1, 2)), "floating-point row"),
        (np.asarray(["a"]), np.ones((1, 0)), "floating-point row"),
        (np.asarray(["a"]), np.ones((1, 2), dtype=np.int64), "floating-point row"),
        (np.asarray(["a", "a"]), np.ones((2, 2)), "unique"),
    ])
    def test_ev13_malformed_arrays(self, tmp_path, ids, vectors, message):
        """TC-EV-13: sai số chiều, sai dtype, lệch số dòng, ID trùng -> ValueError."""
        path = tmp_path / "d.npz"
        np.savez(path, image_ids=ids, descriptors=vectors)
        with pytest.raises(ValueError, match=message):
            ev.load_descriptors(path, ["a"])

    def test_ev14_missing_requested_ids(self, tmp_path):
        """TC-EV-14: thiếu descriptor cho ảnh trong manifest -> ValueError nêu số lượng và ví dụ."""
        path = write_npz(tmp_path / "d.npz", ["a"], [[1, 0]])
        with pytest.raises(ValueError, match="missing 2 image IDs, e.g. b"):
            ev.load_descriptors(path, ["a", "c", "b"])

    @pytest.mark.parametrize("bad", [[0, 0], [np.nan, 1], [np.inf, 0]])
    def test_ev15_zero_or_nonfinite_norm(self, tmp_path, bad):
        """TC-EV-15: descriptor norm 0 hoặc NaN/Inf -> ValueError."""
        path = write_npz(tmp_path / "d.npz", ["a"], [bad])
        with pytest.raises(ValueError, match="zero or nonfinite"):
            ev.load_descriptors(path, ["a"])

    def test_ev16_bad_descriptor_not_requested_is_ignored(self, tmp_path):
        """TC-EV-16: descriptor lỗi của ảnh không được yêu cầu không gây lỗi."""
        path = write_npz(tmp_path / "d.npz", ["a", "junk"], [[1, 0], [0, 0]])
        assert ev.load_descriptors(path, ["a"]).shape == (1, 2)

    def test_ev17_pickled_object_array_refused(self, tmp_path):
        """TC-EV-17: NPZ chứa mảng object (cần pickle) bị từ chối vì allow_pickle=False."""
        path = tmp_path / "d.npz"
        np.savez(path, image_ids=np.asarray(["a", None], dtype=object), descriptors=np.ones((2, 2)))
        with pytest.raises(ValueError):
            ev.load_descriptors(path, ["a"])


# ---------------------------------------------------------------- heading groups

class TestHeadingGroup:
    def group(self, query_heading, refs):
        queries = manifest([mrow("q", "Q", 0, 0, query_heading)])
        gallery = manifest([mrow(f"g{i}", seq, e, 0, h) for i, (seq, e, h) in enumerate(refs)])
        return ev.heading_group(*ev.candidates(queries, gallery, 0))

    def test_ev18_no_reference_within_25m(self):
        """TC-EV-18: không có ảnh tham chiếu khác sequence trong 25 m -> no_reference."""
        assert self.group(0, [("A", 25.01, 0)])[0] == "no_reference"

    def test_ev19_same_sequence_not_counted(self):
        """TC-EV-19: ảnh cùng sequence với query ở ngay cạnh không được tính là tham chiếu."""
        assert self.group(0, [("Q", 1, 0)])[0] == "no_reference"

    def test_ev20_unknown_heading(self):
        """TC-EV-20: có tham chiếu gần nhưng heading thiếu -> unknown_heading."""
        assert self.group("", [("A", 5, 10)])[0] == "unknown_heading"
        assert self.group(10, [("A", 5, "")])[0] == "unknown_heading"

    @pytest.mark.parametrize("ref_heading,group", [(29.9, "lt30"), (30, "30_to_lt90"),
                                                   (89.9, "30_to_lt90"), (90, "ge90"), (180, "ge90")])
    def test_ev21_boundaries(self, ref_heading, group):
        """TC-EV-21: biên nhóm góc 30° và 90° (trái đóng, phải mở)."""
        assert self.group(0, [("A", 25, ref_heading)])[0] == group

    def test_ev22_wraparound_and_minimum(self):
        """TC-EV-22: góc vòng 350° vs 10° = 20°; nhóm lấy góc nhỏ nhất, đếm số tham chiếu có heading."""
        group, minimum, count = self.group(350, [("A", 5, 10), ("B", 6, 170), ("C", 7, "")])
        assert (group, count) == ("lt30", 2)
        assert minimum == pytest.approx(20)


# ---------------------------------------------------------------- evaluate

class TestEvaluate:
    run = {"run_id": "r", "gallery_id": "g", "model": "m"}

    def evaluate(self, query_rows, gallery_rows, q_vecs, g_vecs, chunk=64, heading_rows=None):
        q, g = manifest(query_rows), manifest(gallery_rows)
        h = manifest(heading_rows) if heading_rows else g
        descriptors = None if q_vecs is None else (np.asarray(q_vecs, np.float32), np.asarray(g_vecs, np.float32))
        return ev.evaluate(q, g, h, descriptors, chunk, self.run)

    def test_ev23_top1_hit(self):
        """TC-EV-23: ảnh đúng (5 m) giống nhất -> top1_hit, sai số top-1 = 5 m."""
        rows, ranks = self.evaluate([mrow("q", "Q", 0, 0)], [mrow("near", "A", 5, 0), mrow("far", "B", 500, 0)],
                                    unit(0), unit(0, 90))
        r = rows[0]
        assert r["stage_25m"] == "top1_hit" and r["top1_error_m"] == 5
        assert r["hit_at_1_10m"] == r["hit_at_1_25m"] == 1
        assert [x["reference_id"] for x in ranks] == ["near", "far"]
        assert ranks[0]["rank"] == 1 and ranks[0]["cosine_similarity"] == pytest.approx(1)

    def test_ev24_ranking_error(self):
        """TC-EV-24: ảnh sai xếp hạng 1, ảnh đúng trong top-10 -> ranking_error."""
        rows, _ = self.evaluate([mrow("q", "Q", 0, 0)], [mrow("near", "A", 5, 0), mrow("far", "B", 500, 0)],
                                unit(0), unit(30, 0))
        r = rows[0]
        assert r["stage_25m"] == "ranking_error"
        assert (r["hit_at_1_25m"], r["hit_at_5_25m"], r["top1_error_m"]) == (0, 1, 500)

    def test_ev25_retrieval_miss(self):
        """TC-EV-25: ảnh đúng nằm ngoài top-10 -> retrieval_miss; rankings chỉ giữ 10 dòng."""
        gallery = [mrow(f"far{i}", f"F{i}", 1000 + i, 0) for i in range(10)] + [mrow("near", "A", 5, 0)]
        rows, ranks = self.evaluate([mrow("q", "Q", 0, 0)], gallery, unit(0),
                                    unit(*([1] * 10), 60))
        assert rows[0]["stage_25m"] == "retrieval_miss" and rows[0]["hit_at_10_25m"] == 0
        assert len(ranks) == 10 and "near" not in {x["reference_id"] for x in ranks}

    def test_ev26_missing_reference(self):
        """TC-EV-26: không có tham chiếu trong 25 m -> missing_reference, hit = 0 dù hạng 1 gần nhất."""
        rows, _ = self.evaluate([mrow("q", "Q", 0, 0)], [mrow("g", "A", 40, 0)], unit(0), unit(0))
        r = rows[0]
        assert r["stage_25m"] == "missing_reference" and r["references_25m"] == 0
        assert r["hit_at_1_50m"] == 1 and r["hit_at_1_25m"] == 0

    def test_ev27_same_sequence_excluded_from_ranking(self):
        """TC-EV-27: ảnh cùng sequence giống hệt query không được xếp hạng hay tính coverage."""
        rows, ranks = self.evaluate([mrow("q", "Q", 0, 0)], [mrow("twin", "Q", 0, 0), mrow("other", "A", 10, 0)],
                                    unit(0), unit(0, 45))
        assert [x["reference_id"] for x in ranks] == ["other"]
        assert rows[0]["eligible_references"] == 1 and rows[0]["references_10m"] == 1

    def test_ev28_no_eligible_references(self):
        """TC-EV-28: mọi tham chiếu cùng sequence -> top1_error None, không có dòng ranking."""
        rows, ranks = self.evaluate([mrow("q", "Q", 0, 0)], [mrow("g", "Q", 1, 0)], unit(0), unit(0))
        assert rows[0]["top1_error_m"] is None and rows[0]["stage_25m"] == "missing_reference"
        assert ranks == []

    def test_ev29_deterministic_ties(self):
        """TC-EV-29: điểm bằng nhau -> giữ thứ tự manifest gallery."""
        gallery = [mrow("g2", "B", 100, 0), mrow("g1", "A", 5, 0)]
        _, ranks = self.evaluate([mrow("q", "Q", 0, 0)], gallery, unit(0), unit(0, 0))
        assert [x["reference_id"] for x in ranks] == ["g2", "g1"]

    def test_ev30_chunk_size_invariance(self):
        """TC-EV-30: kết quả không phụ thuộc chunk_size."""
        rng = np.random.default_rng(0)
        queries = [mrow(f"q{i}", f"Q{i}", *rng.uniform(0, 60, 2), rng.uniform(0, 360)) for i in range(7)]
        gallery = [mrow(f"g{i}", f"G{i % 4}", *rng.uniform(0, 60, 2), rng.uniform(0, 360)) for i in range(15)]
        qv, gv = rng.normal(size=(7, 5)), rng.normal(size=(15, 5))

        def rounded(result):  # BLAS có thể lệch bit cuối khi đổi kích thước khối
            return [[{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
                    for rows in result]

        assert rounded(self.evaluate(queries, gallery, qv, gv, chunk=1)) == \
            rounded(self.evaluate(queries, gallery, qv, gv, chunk=64))

    def test_ev31_metadata_only(self):
        """TC-EV-31: không có descriptor -> chỉ tính coverage/nhóm heading, không có hit/stage/ranking."""
        rows, ranks = self.evaluate([mrow("q", "Q", 0, 0, 0)], [mrow("g", "A", 5, 0, 10)], None, None)
        assert ranks == [] and rows[0]["heading_group"] == "lt30"
        assert not any(k.startswith("hit_at") or k == "stage_25m" for k in rows[0])

    def test_ev32_fixed_heading_gallery(self):
        """TC-EV-32: --heading-gallery cố định -> nhóm heading tính trên gallery cố định, không trên gallery đang chấm."""
        rows, _ = self.evaluate([mrow("q", "Q", 0, 0, 0)], [mrow("g", "A", 5, 0, 180)], unit(0), unit(0),
                                heading_rows=[mrow("h", "H", 5, 0, 5)])
        assert rows[0]["heading_group"] == "lt30"
        assert rows[0]["references_25m"] == 1


# ---------------------------------------------------------------- summarize

class TestSummarize:
    def rows(self):
        base = {"route_block": "", "heading_group": "lt30"}
        out = []
        for hit1, hit10, cov, err, rb in [(1, 1, 1, 3.0, "A"), (0, 1, 1, 40.0, "A"), (0, 0, 0, 90.0, "B"), (0, 0, 1, None, "")]:
            r = dict(base, route_block=rb)
            for radius in ev.RADII_M:
                r[f"references_{radius}m"] = cov
                for k in ev.RECALL_K:
                    r[f"hit_at_{k}_{radius}m"] = hit1 if k == 1 else hit10
            r["top1_error_m"] = err
            r["stage_25m"] = ("top1_hit" if hit1 else "ranking_error" if hit10 else
                              "missing_reference" if not cov else "retrieval_miss")
            out.append(r)
        return out

    def test_ev33_recall_and_conditional_recall(self):
        """TC-EV-33: Recall = hit/n_queries; conditional = hit/n_covered; đếm route_block khác rỗng."""
        all_group = ev.summarize(self.rows(), scored=True)[0]
        assert all_group["heading_group"] == "all" and all_group["n_queries"] == 4
        assert all_group["n_route_blocks"] == 2
        assert all_group["coverage_25m_pct"] == 75
        assert all_group["recall_at_1_25m_pct"] == 25
        assert all_group["recall_at_10_25m_pct"] == 50
        assert all_group["conditional_recall_at_10_25m_pct"] == pytest.approx(200 / 3)
        assert [all_group[f"n_{s}_25m"] for s in ("missing_reference", "retrieval_miss", "ranking_error", "top1_hit")] == [1, 1, 1, 1]

    def test_ev34_top1_error_statistics(self):
        """TC-EV-34: median/p90 sai số top-1 bỏ qua query không có top-1."""
        all_group = ev.summarize(self.rows(), scored=True)[0]
        assert all_group["n_without_top1"] == 1
        assert all_group["top1_error_median_m"] == 40
        assert all_group["top1_error_p90_m"] == pytest.approx(np.percentile([3, 40, 90], 90))

    def test_ev35_empty_group_is_none(self):
        """TC-EV-35: nhóm heading không có query -> các tỉ lệ là None (không chia cho 0, không NaN)."""
        groups = {g["heading_group"]: g for g in ev.summarize(self.rows(), scored=True)}
        assert list(groups) == ["all", *ev.HEADING_GROUPS]
        empty = groups["ge90"]
        assert empty["n_queries"] == 0 and empty["recall_at_1_25m_pct"] is None
        assert empty["coverage_10m_pct"] is None and empty["top1_error_median_m"] is None

    def test_ev36_metadata_only_has_no_recall(self):
        """TC-EV-36: scored=False -> không có khóa recall/stage/top1."""
        keys = ev.summarize(self.rows(), scored=False)[0].keys()
        assert not any(word in k for k in keys for word in ("recall", "top1", "retrieval_miss", "ranking_error"))


# ---------------------------------------------------------------- CLI

class TestCli:
    @pytest.fixture
    def files(self, tmp_path):
        q = write_csv(tmp_path / "queries.csv", [mrow("q1", "Q", 0, 0, 0), mrow("q2", "Q2", 1000, 0, 90)])
        g = write_csv(tmp_path / "gallery.csv", [mrow("g1", "A", 5, 0, 10), mrow("g2", "B", 1010, 0, 270)])
        qd = write_npz(tmp_path / "qd.npz", ["q1", "q2"], unit(0, 90))
        gd = write_npz(tmp_path / "gd.npz", ["g1", "g2"], unit(0, 80))
        return tmp_path, q, g, qd, gd

    def run(self, monkeypatch, *args):
        monkeypatch.setattr(sys, "argv", ["evaluate_vpr.py", *map(str, args)])
        ev.main()

    def test_ev37_ranking_mode_outputs(self, files, monkeypatch, capsys):
        """TC-EV-37: chạy đủ tham số -> ghi query_metrics/summary/rankings CSV + summary.json có SHA-256."""
        tmp, q, g, qd, gd = files
        out = tmp / "run1"
        self.run(monkeypatch, "--queries", q, "--gallery", g, "--query-descriptors", qd,
                 "--gallery-descriptors", gd, "--output-dir", out, "--model", "megaloc")
        assert {p.name for p in out.iterdir()} == {"query_metrics.csv", "summary.csv", "rankings.csv", "summary.json"}
        meta = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert meta["mode"] == "ranking" and meta["run_id"] == "run1" and meta["gallery_id"] == "gallery"
        assert meta["n_references"] == 2 and len(meta["inputs"]["queries"]["sha256"]) == 64
        assert "heading_gallery" not in meta["inputs"]
        printed = json.loads(capsys.readouterr().out)
        assert printed["heading_group"] == "all" and printed["recall_at_1_25m_pct"] == 100
        with (out / "rankings.csv").open(encoding="utf-8") as f:
            ranks = list(csv.DictReader(f))
        assert len(ranks) == 4 and ranks[0]["model"] == "megaloc"

    def test_ev38_metadata_only_mode(self, files, monkeypatch):
        """TC-EV-38: không truyền descriptor -> mode metadata_only, không có rankings.csv."""
        tmp, q, g, *_ = files
        out = tmp / "meta"
        self.run(monkeypatch, "--queries", q, "--gallery", g, "--output-dir", out, "--run-id", "E0")
        meta = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert meta["mode"] == "metadata_only" and meta["run_id"] == "E0"
        assert not (out / "rankings.csv").exists()

    def test_ev39_summary_json_strict(self, files, monkeypatch):
        """TC-EV-39: summary.json là JSON chuẩn (không NaN/Infinity) kể cả khi có nhóm rỗng."""
        tmp, q, g, qd, gd = files
        out = tmp / "strict"
        self.run(monkeypatch, "--queries", q, "--gallery", g, "--query-descriptors", qd,
                 "--gallery-descriptors", gd, "--output-dir", out)
        text = (out / "summary.json").read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text, parse_constant=lambda c: pytest.fail(f"hằng số không hợp lệ {c}"))

    @pytest.mark.parametrize("case", ["one_descriptor", "chunk_zero", "shared_ids", "dim_mismatch",
                                      "missing_file", "heading_gallery_shared"])
    def test_ev40_invalid_invocations(self, files, monkeypatch, capsys, case):
        """TC-EV-40: tham số sai -> thoát mã 2 với thông báo, không ghi đầu ra."""
        tmp, q, g, qd, gd = files
        out = tmp / "bad"
        args = ["--queries", q, "--gallery", g, "--output-dir", out]
        if case == "one_descriptor":
            args += ["--query-descriptors", qd]
        elif case == "chunk_zero":
            args += ["--chunk-size", 0]
        elif case == "shared_ids":
            args[3] = q
        elif case == "dim_mismatch":
            args += ["--query-descriptors", qd, "--gallery-descriptors",
                     write_npz(tmp / "g3.npz", ["g1", "g2"], np.ones((2, 3)))]
        elif case == "missing_file":
            args[1] = tmp / "nope.csv"
        elif case == "heading_gallery_shared":
            args += ["--heading-gallery", q]
        with pytest.raises(SystemExit) as exit_info:
            self.run(monkeypatch, *args)
        assert exit_info.value.code == 2
        assert "error" in capsys.readouterr().err
        assert not out.exists()
