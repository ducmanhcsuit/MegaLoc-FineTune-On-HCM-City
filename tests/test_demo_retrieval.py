"""Unit tests for demo_retrieval.py (manifest, image I/O, ranking, checkpoint, encoding)."""

import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

import demo_retrieval as dr

FIELDS = ["image_id", "image_path", "latitude", "longitude", "utm_e", "utm_n", "sequence_id", "creator"]


def row(image_id="101", path=None, lat="10.78", lon="106.69", e="684000.5", n="1192000.25",
        seq="seqA", creator="user1"):
    return {"image_id": image_id, "image_path": path or f"images/{image_id}.jpg", "latitude": lat,
            "longitude": lon, "utm_e": e, "utm_n": n, "sequence_id": seq, "creator": creator}


@pytest.fixture
def dataset(tmp_path, monkeypatch, image_maker):
    root = (tmp_path / "ds").resolve()
    (root / "images").mkdir(parents=True)
    monkeypatch.setattr(dr, "DATASET", root)

    def build(rows, split="val", role="queries", make_images=True, fieldnames=FIELDS):
        if make_images:
            for r in rows:
                target = (root / r["image_path"]).resolve()
                if target.is_relative_to(root):
                    image_maker(target)
        from conftest import write_csv
        write_csv(root / f"{split}_{role}.csv", rows, fieldnames)
        return root

    return build


def scene(image_id, seq, e=0.0, n=0.0, path=Path("x.jpg")):
    return dr.SceneImage(image_id, path, seq, 10.0, 106.0, e, n, "")


# ---------------------------------------------------------------- read_manifest

class TestReadManifest:
    def test_dr01_valid_manifest(self, dataset):
        """TC-DR-01: manifest hợp lệ -> danh sách SceneImage đúng kiểu và giá trị."""
        root = dataset([row("101"), row("202", seq="seqB", creator="")])
        images = dr.read_manifest("val", "queries")
        assert [i.image_id for i in images] == ["101", "202"]
        first = images[0]
        assert first.path == (root / "images/101.jpg").resolve()
        assert (first.latitude, first.longitude, first.utm_e, first.utm_n) == (10.78, 106.69, 684000.5, 1192000.25)
        assert first.sequence_id == "seqA" and first.creator == "user1"
        assert images[1].creator == ""
        assert first.source_url == "https://www.mapillary.com/app/?pKey=101"

    def test_dr02_path_traversal_rejected(self, dataset, tmp_path, image_maker):
        """TC-DR-02: image_path trỏ ra ngoài thư mục dataset bị từ chối dù tệp tồn tại."""
        image_maker(tmp_path / "outside.jpg")
        dataset([row("101", path="../outside.jpg")], make_images=False)
        with pytest.raises(FileNotFoundError, match="outside.jpg"):
            dr.read_manifest("val", "queries")

    def test_dr03_missing_image_file(self, dataset):
        """TC-DR-03: ảnh trong CSV không có trên đĩa -> FileNotFoundError nêu tên tệp."""
        dataset([row("101")], make_images=False)
        with pytest.raises(FileNotFoundError, match="images/101.jpg"):
            dr.read_manifest("val", "queries")

    @pytest.mark.parametrize("bad_id", ["abc", "12a", "", "-5", "1.0", "١٢"])
    def test_dr04_invalid_image_id(self, dataset, bad_id):
        """TC-DR-04: image_id không phải chuỗi chữ số ASCII -> ValueError."""
        r = row("101")
        dataset([r])
        r["image_id"] = bad_id
        dataset([r], make_images=False)
        with pytest.raises(ValueError, match="không hợp lệ"):
            dr.read_manifest("val", "queries")

    @pytest.mark.parametrize("field", ["latitude", "longitude", "utm_e", "utm_n"])
    @pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
    def test_dr05_nonfinite_coordinates(self, dataset, field, value):
        """TC-DR-05: tọa độ NaN/Inf -> ValueError."""
        dataset([row("101") | {field: value}])
        with pytest.raises(ValueError):
            dr.read_manifest("val", "queries")

    def test_dr06_non_numeric_coordinate(self, dataset):
        """TC-DR-06: tọa độ không phải số -> ValueError."""
        dataset([row("101", e="abc")])
        with pytest.raises(ValueError):
            dr.read_manifest("val", "queries")

    def test_dr07_empty_manifest(self, dataset):
        """TC-DR-07: CSV chỉ có header -> ValueError 'Danh sách ảnh trống'."""
        root = dataset([row("101")])
        (root / "val_queries.csv").write_text(",".join(FIELDS) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="trống"):
            dr.read_manifest("val", "queries")

    def test_dr08_missing_column(self, dataset):
        """TC-DR-08: thiếu cột bắt buộc (creator) -> KeyError (app bắt được và báo lỗi)."""
        fields = [f for f in FIELDS if f != "creator"]
        dataset([{k: v for k, v in row("101").items() if k != "creator"}], fieldnames=fields)
        with pytest.raises(KeyError):
            dr.read_manifest("val", "queries")

    def test_dr09_missing_manifest_file(self, dataset):
        """TC-DR-09: không có tệp manifest -> OSError."""
        dataset([row("101")])
        with pytest.raises(OSError):
            dr.read_manifest("test", "database")

    def test_dr10_utf8_bom_header(self, dataset):
        """TC-DR-10: CSV có BOM UTF-8 vẫn đọc được cột image_id."""
        root = dataset([row("101")])
        assert (root / "val_queries.csv").read_bytes().startswith(b"\xef\xbb\xbf")
        assert dr.read_manifest("val", "queries")[0].image_id == "101"


# ---------------------------------------------------------------- read_image

class TestReadImage:
    def _png_bytes(self, mode, color):
        buffer = io.BytesIO()
        Image.new(mode, (8, 6), color).save(buffer, format="PNG")
        return buffer.getvalue()

    @pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
    def test_dr11_bytes_like_inputs(self, wrap):
        """TC-DR-11: bytes/bytearray/memoryview đều đọc được và trả về RGB."""
        image = dr.read_image(wrap(self._png_bytes("RGB", (1, 2, 3))))
        assert image.mode == "RGB" and image.size == (8, 6)
        assert image.getpixel((0, 0)) == (1, 2, 3)

    def test_dr12_path_input_and_file_released(self, tmp_path, image_maker):
        """TC-DR-12: đọc từ đường dẫn; tệp được đóng ngay (xóa được trên Windows)."""
        path = image_maker(tmp_path / "a.jpg")
        image = dr.read_image(path)
        assert image.mode == "RGB"
        os.remove(path)
        assert image.size == (32, 24)

    @pytest.mark.parametrize("mode,color", [("RGBA", (10, 20, 30, 0)), ("L", 128), ("P", 3), ("I;16", 300)])
    def test_dr13_modes_converted_to_rgb(self, mode, color):
        """TC-DR-13: ảnh RGBA/xám/palette/16-bit đều chuyển về RGB."""
        assert dr.read_image(self._png_bytes(mode, color)).mode == "RGB"

    def test_dr14_exif_orientation_applied(self, tmp_path, image_maker):
        """TC-DR-14: EXIF Orientation=6 (xoay 90°) được áp dụng -> kích thước hoán đổi."""
        exif = Image.Exif()
        exif[0x0112] = 6
        path = image_maker(tmp_path / "rot.jpg", size=(40, 20), exif=exif.tobytes())
        assert dr.read_image(path).size == (20, 40)

    @pytest.mark.parametrize("payload", [b"", b"not an image", b"\xff\xd8\xff\xe0garbage"])
    def test_dr15_invalid_bytes(self, payload):
        """TC-DR-15: dữ liệu không phải ảnh -> UnidentifiedImageError (lớp con OSError)."""
        with pytest.raises(OSError):
            dr.read_image(payload)
        assert issubclass(UnidentifiedImageError, OSError)

    def test_dr16_webp_supported(self):
        """TC-DR-16: định dạng WebP (app cho phép tải lên) đọc được."""
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (5, 5, 5)).save(buffer, format="WEBP")
        assert dr.read_image(buffer.getvalue()).size == (8, 8)


# ---------------------------------------------------------------- distance_m

class TestDistance:
    def test_dr17_euclidean_utm(self):
        """TC-DR-17: khoảng cách UTM 3-4-5, đối xứng, bằng 0 với chính nó."""
        a, b = scene("1", "s", 0, 0), scene("2", "s", 3, 4)
        assert dr.distance_m(a, b) == pytest.approx(5.0)
        assert dr.distance_m(b, a) == dr.distance_m(a, b)
        assert dr.distance_m(a, a) == 0.0


# ---------------------------------------------------------------- rank_matches

class TestRankMatches:
    gallery = [scene("1", "A"), scene("2", "B"), scene("3", "C"), scene("4", "B")]
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)

    def test_dr18_sorted_descending_with_top_k(self):
        """TC-DR-18: kết quả xếp giảm dần theo cosine, cắt đúng top_k."""
        ranked = dr.rank_matches(np.array([1.0, 0.0]), self.vectors, self.gallery, 3)
        assert [c.image_id for c, _ in ranked] == ["1", "4", "2"]
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)
        assert all(type(s) is float for s in scores)

    def test_dr19_excludes_self_and_same_sequence(self):
        """TC-DR-19: với ảnh mẫu, loại chính nó và mọi ảnh cùng sequence."""
        query = scene("2", "B")
        ranked = dr.rank_matches(np.array([0.6, 0.8]), self.vectors, self.gallery, 10, query)
        assert [c.image_id for c, _ in ranked] == ["3", "1"]

    def test_dr20_excludes_same_id_even_other_sequence(self):
        """TC-DR-20: ảnh trùng image_id bị loại kể cả khi khác sequence."""
        query = scene("1", "Z")
        ids = [c.image_id for c, _ in dr.rank_matches(np.array([1.0, 0.0]), self.vectors, self.gallery, 10, query)]
        assert "1" not in ids and len(ids) == 3

    def test_dr21_empty_query_sequence_does_not_filter(self):
        """TC-DR-21: query có sequence_id rỗng chỉ loại theo image_id, không loại ảnh sequence rỗng."""
        gallery = [scene("1", ""), scene("2", "")]
        vectors = np.eye(2, dtype=np.float32)
        ranked = dr.rank_matches(np.array([1.0, 0.0]), vectors, gallery, 5, scene("9", ""))
        assert [c.image_id for c, _ in ranked] == ["1", "2"]

    def test_dr22_upload_has_no_filter(self):
        """TC-DR-22: ảnh tải lên (query=None) không loại ứng viên nào."""
        ranked = dr.rank_matches(np.array([1.0, 0.0]), self.vectors, self.gallery, 10)
        assert len(ranked) == 4

    def test_dr23_scores_clipped(self):
        """TC-DR-23: descriptor chưa chuẩn hóa -> điểm bị kẹp trong [-1, 1]."""
        ranked = dr.rank_matches(np.array([3.0, 0.0]), self.vectors, self.gallery, 4)
        assert max(s for _, s in ranked) == 1.0
        ranked = dr.rank_matches(np.array([-3.0, 0.0]), self.vectors, self.gallery, 4)
        assert min(s for _, s in ranked) == -1.0

    def test_dr24_stable_tie_order(self):
        """TC-DR-24: điểm bằng nhau giữ thứ tự gallery (sort ổn định, kết quả tất định)."""
        gallery = [scene(str(i), f"s{i}") for i in range(5)]
        ranked = dr.rank_matches(np.ones(2), np.ones((5, 2), dtype=np.float32), gallery, 5)
        assert [c.image_id for c, _ in ranked] == ["0", "1", "2", "3", "4"]

    def test_dr25_all_candidates_excluded(self):
        """TC-DR-25: mọi ứng viên cùng sequence với query -> danh sách rỗng."""
        gallery = [scene("1", "A"), scene("2", "A")]
        assert dr.rank_matches(np.ones(2), np.ones((2, 2)), gallery, 5, scene("3", "A")) == []

    def test_dr26_top_k_larger_than_gallery(self):
        """TC-DR-26: top_k lớn hơn số ứng viên hợp lệ -> trả về toàn bộ ứng viên hợp lệ."""
        assert len(dr.rank_matches(np.ones(2), self.vectors, self.gallery, 100, scene("1", "A"))) == 3


# ---------------------------------------------------------------- checkpoints

class TestCheckpoint:
    @pytest.fixture
    def outputs(self, tmp_path, monkeypatch):
        out = tmp_path / "outputs"
        paths = {
            "CHECKPOINT_V2": out / "megaloc-fine-tune-v2" / dr.CHECKPOINT_MEMBER,
            "CHECKPOINT_V19": out / "megaloc-fine-tune-v19" / dr.CHECKPOINT_MEMBER,
            "CHECKPOINT_V2_ZIP": out / "megaloc-fine-tune-v2.zip",
            "CHECKPOINT_ZIP": out / "megaloc-fine-tune.zip",
        }
        monkeypatch.setattr(dr, "OUTPUTS", out)
        for name, path in paths.items():
            monkeypatch.setattr(dr, name, path)
        paths["LEGACY_PT"] = out / dr.CHECKPOINT_MEMBER
        monkeypatch.setattr(dr, "CACHE", tmp_path / "cache")
        return paths

    @staticmethod
    def touch(path, data=b"x"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_dr27_priority_order(self, outputs):
        """TC-DR-27: ưu tiên v19 .pt > v2 .pt > v2 .zip > legacy .pt > legacy .zip; không có gì -> None."""
        order = ["CHECKPOINT_V19", "CHECKPOINT_V2", "CHECKPOINT_V2_ZIP", "LEGACY_PT", "CHECKPOINT_ZIP"]
        assert dr.checkpoint_input() is None
        for name in reversed(order):
            self.touch(outputs[name])
            assert dr.checkpoint_input() == outputs[name]

    def test_dr28_directory_is_not_checkpoint(self, outputs):
        """TC-DR-28: thư mục trùng tên checkpoint không được coi là checkpoint."""
        outputs["CHECKPOINT_V2"].mkdir(parents=True)
        assert dr.checkpoint_input() is None

    def test_dr29_pt_passthrough(self, tmp_path):
        """TC-DR-29: tệp .pt được dùng trực tiếp, không giải nén."""
        path = tmp_path / "m.pt"
        assert dr.checkpoint_file(path) == path

    def _zip(self, path, payload=b"weights-123", member=dr.CHECKPOINT_MEMBER):
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(member, payload)
        return path

    def test_dr30_zip_extracted_to_cache_once(self, outputs, monkeypatch):
        """TC-DR-30: .zip được giải nén vào cache theo CRC; lần sau dùng lại, không ghi lại."""
        archive = self._zip(outputs["CHECKPOINT_V2_ZIP"])
        target = dr.checkpoint_file(archive)
        crc = zipfile.ZipFile(archive).getinfo(dr.CHECKPOINT_MEMBER).CRC
        assert target == dr.CACHE / f"megaloc-hcm-{crc:08x}.pt"
        assert target.read_bytes() == b"weights-123"
        monkeypatch.setattr(dr, "cache_file", lambda *a: pytest.fail("không được giải nén lại"))
        assert dr.checkpoint_file(archive) == target

    def test_dr31_truncated_cache_reextracted(self, outputs):
        """TC-DR-31: tệp cache sai kích thước (giải nén dở) được giải nén lại."""
        archive = self._zip(outputs["CHECKPOINT_V2_ZIP"])
        target = dr.checkpoint_file(archive)
        target.write_bytes(b"short")
        assert dr.checkpoint_file(archive).read_bytes() == b"weights-123"

    def test_dr32_zip_without_member(self, outputs):
        """TC-DR-32: zip thiếu megaloc_vietnam/megaloc_hcm_best.pt -> KeyError."""
        archive = self._zip(outputs["CHECKPOINT_ZIP"], member="other/file.pt")
        with pytest.raises(KeyError):
            dr.checkpoint_file(archive)

    def test_dr33_corrupt_zip(self, outputs):
        """TC-DR-33: tệp .zip hỏng -> BadZipFile (app bắt và báo 'Định vị thất bại')."""
        self.touch(outputs["CHECKPOINT_ZIP"], b"not a zip")
        with pytest.raises(zipfile.BadZipFile):
            dr.checkpoint_file(outputs["CHECKPOINT_ZIP"])


# ---------------------------------------------------------------- cache_file

class TestCacheFile:
    def test_dr34_atomic_write_creates_parents(self, tmp_path):
        """TC-DR-34: ghi tệp cache, tự tạo thư mục cha, không để lại tệp tạm."""
        target = tmp_path / "a" / "b" / "file.bin"
        dr.cache_file(target, io.BytesIO(b"abc" * 1000))
        assert target.read_bytes() == b"abc" * 1000
        assert sorted(p.name for p in target.parent.iterdir()) == ["file.bin"]

    def test_dr35_overwrites_existing(self, tmp_path):
        """TC-DR-35: ghi đè tệp cache cũ."""
        target = tmp_path / "file.bin"
        target.write_bytes(b"old")
        dr.cache_file(target, io.BytesIO(b"new"))
        assert target.read_bytes() == b"new"

    def test_dr36_failure_leaves_no_partial_file(self, tmp_path):
        """TC-DR-36: lỗi khi đọc nguồn -> không tạo đích, không sót tệp tạm."""
        class Broken(io.RawIOBase):
            def readinto(self, b):
                raise OSError("network dropped")

        target = tmp_path / "c" / "file.bin"
        with pytest.raises(OSError, match="network dropped"):
            dr.cache_file(target, Broken())
        assert list(target.parent.iterdir()) == []


# ---------------------------------------------------------------- model_class

class TestModelClass:
    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr(dr, "CACHE", tmp_path)
        monkeypatch.setattr(dr, "urlopen", lambda *a, **k: pytest.fail("không được truy cập mạng"))
        return tmp_path / f"megaloc-{dr.MODEL_COMMIT}.py"

    def test_dr37_tampered_cache_rejected(self, cache):
        """TC-DR-37: mã MegaLoc trong cache bị sửa -> ValueError SHA-256, không exec."""
        cache.write_text("raise SystemExit('executed')\nclass MegaLoc: pass\n")
        with pytest.raises(ValueError, match="SHA-256"):
            dr.model_class()

    def test_dr38_download_with_wrong_hash_not_cached(self, cache, monkeypatch):
        """TC-DR-38: mã tải về sai hash -> ValueError và không ghi vào cache."""
        class Response(io.BytesIO):
            def __enter__(self):
                return self

        monkeypatch.setattr(dr, "urlopen", lambda url, timeout: Response(b"class MegaLoc: pass"))
        with pytest.raises(ValueError, match="SHA-256"):
            dr.model_class()
        assert not cache.exists()

    def test_dr39_valid_download_is_cached(self, cache, monkeypatch):
        """TC-DR-39: mã tải về đúng hash -> được cache và trả về lớp MegaLoc."""
        real = dr.ROOT / ".demo-cache" / cache.name
        if not real.is_file():
            pytest.skip("chưa có mã MegaLoc trong .demo-cache")
        source = real.read_bytes()
        assert hashlib.sha256(source).hexdigest() == dr.MODEL_SOURCE_SHA256

        class Response(io.BytesIO):
            def __enter__(self):
                return self

        monkeypatch.setattr(dr, "urlopen", lambda url, timeout: Response(source))
        pytest.importorskip("torch")
        model_type = dr.model_class()
        assert model_type.__name__ == "MegaLoc"
        assert cache.read_bytes() == source


# ---------------------------------------------------------------- encode_images

class TestEncodeImages:
    @pytest.fixture
    def runtime(self):
        torch = pytest.importorskip("torch")
        from torchvision import transforms

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.batch_sizes = []

            def forward(self, batch):
                self.batch_sizes.append(batch.shape[0])
                return batch.mean(dim=(2, 3)) * 10 + 1

        preprocess = transforms.Compose([transforms.Resize((8, 8)), transforms.ToTensor()])
        return FakeModel(), preprocess, torch.device("cpu"), None

    def test_dr40_shape_norm_and_batching(self, runtime, tmp_path, image_maker):
        """TC-DR-40: 9 ảnh -> ma trận (9, d) chuẩn L2 = 1, mô hình gọi theo lô 4-4-1."""
        paths = [image_maker(tmp_path / f"{i}.jpg", color=(i * 20, 50, 200 - i * 10)) for i in range(9)]
        vectors = dr.encode_images(runtime, paths)
        assert vectors.shape == (9, 3) and vectors.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
        assert runtime[0].batch_sizes == [4, 4, 1]

    def test_dr41_bytes_and_path_give_same_descriptor(self, runtime, tmp_path, image_maker):
        """TC-DR-41: cùng ảnh truyền dạng bytes và đường dẫn cho descriptor giống nhau."""
        path = image_maker(tmp_path / "a.png", fmt="PNG")
        vectors = dr.encode_images(runtime, [path, path.read_bytes()])
        np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-6)

    def test_dr42_nonfinite_descriptor_rejected(self, runtime, tmp_path, image_maker):
        """TC-DR-42: mô hình trả NaN -> ValueError 'không hữu hạn'."""
        import torch
        model, preprocess, device, epoch = runtime
        model.forward = lambda batch: torch.full((batch.shape[0], 3), float("nan"))
        with pytest.raises(ValueError, match="không hữu hạn"):
            dr.encode_images((model, preprocess, device, epoch), [image_maker(tmp_path / "a.jpg")])

    def test_dr43_empty_input(self, runtime):
        """TC-DR-43: danh sách ảnh rỗng -> ValueError (không trả mảng rỗng âm thầm)."""
        with pytest.raises(ValueError):
            dr.encode_images(runtime, [])

    def test_dr44_gallery_index_cached_on_disk(self, runtime, tmp_path, image_maker, monkeypatch):
        """TC-DR-44: kho ảnh mã hóa một lần; lần sau đọc từ đĩa, đổi checkpoint thì mã hóa lại."""
        monkeypatch.setattr(dr, "CACHE", tmp_path / "cache")
        paths = tuple(image_maker(tmp_path / f"{i}.jpg", color=(i * 40, 60, 90)) for i in range(5))
        first = dr.encode_gallery(runtime, None, None, paths)
        assert runtime[0].batch_sizes == [4, 1]
        again = dr.encode_gallery(runtime, None, None, paths)
        np.testing.assert_array_equal(first, again)
        assert runtime[0].batch_sizes == [4, 1]
        dr.encode_gallery(runtime, tmp_path / "other.pt", 1, paths)
        assert runtime[0].batch_sizes == [4, 1, 4, 1]
