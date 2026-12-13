"""Integration tests that run the real MegaLoc on CPU. Opt-in: pytest --run-model.

Requires the cached upstream source (.demo-cache/megaloc-<commit>.py), the cached
Hugging Face weights and, for the fine-tuned test, the local checkpoint. Runs offline.
"""

import os

import numpy as np
import pytest

from conftest import PILOT, PILOT_DESCRIPTORS, ROOT

pytestmark = pytest.mark.model
torch = pytest.importorskip("torch")
import demo_retrieval as dr  # noqa: E402

DIM = 8448


@pytest.fixture(scope="module")
def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import constants, try_to_load_from_cache

    constants.HF_HUB_OFFLINE = True
    if not (dr.CACHE / f"megaloc-{dr.MODEL_COMMIT}.py").is_file():
        pytest.skip("thiếu mã MegaLoc trong .demo-cache")
    cached = try_to_load_from_cache("gberton/MegaLoc", "model.safetensors",
                                    revision=dr.WEIGHTS_REVISION, cache_dir=dr.CACHE / "huggingface")
    if not isinstance(cached, str):
        pytest.skip("thiếu trọng số MegaLoc trong cache")


@pytest.fixture(scope="module")
def pretrained(offline):
    return dr.load_model(None)


@pytest.fixture(scope="module")
def val_images():
    return dr.read_manifest("val", "queries")[:3]


def test_md01_pretrained_descriptor_contract(pretrained, val_images):
    """TC-MD-01: MegaLoc pretrained -> descriptor (n, 8448) float32, chuẩn L2 = 1, epoch None."""
    _, preprocess, device, epoch = pretrained
    vectors = dr.encode_images(pretrained, [i.path for i in val_images])
    assert vectors.shape == (3, DIM) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert epoch is None and device.type in {"cpu", "cuda"}


def test_md02_deterministic_and_input_agnostic(pretrained, val_images):
    """TC-MD-02: cùng ảnh mã hóa hai lần (đường dẫn và bytes) cho cùng descriptor."""
    path = val_images[0].path
    a = dr.encode_images(pretrained, [path])[0]
    b = dr.encode_images(pretrained, [path.read_bytes()])[0]
    assert float(a @ b) > 0.99999


@pytest.mark.skipif(not PILOT_DESCRIPTORS.is_file(), reason="không có descriptor đóng băng")
def test_md03_matches_frozen_descriptors(pretrained, val_images):
    """TC-MD-03: descriptor mới khớp descriptor đã lưu trong outputs/pilot_run (cosine > 0.999)."""
    with np.load(PILOT_DESCRIPTORS) as archive:
        lookup = dict(zip(archive["image_ids"].astype(str), archive["descriptors"]))
    vectors = dr.encode_images(pretrained, [i.path for i in val_images])
    for image, vector in zip(val_images, vectors):
        assert float(vector @ lookup[image.image_id]) > 0.999, image.image_id


def test_md04_finetuned_checkpoint_loads(offline, pretrained, val_images):
    """TC-MD-04: checkpoint fine-tune nạp được (có epoch), descriptor 8448 chiều và khác pretrained."""
    checkpoint = dr.checkpoint_input()
    if checkpoint is None:
        pytest.skip("không có checkpoint fine-tune")
    runtime = dr.load_model(checkpoint)
    assert runtime[3] is not None
    tuned = dr.encode_images(runtime, [val_images[0].path])[0]
    base = dr.encode_images(pretrained, [val_images[0].path])[0]
    assert tuned.shape == (DIM,)
    assert float(tuned @ base) < 0.9999


def test_md05_external_image_end_to_end(pretrained):
    """TC-MD-05: ảnh ngoài bộ dữ liệu (test-image/images.jpg) chạy trọn luồng tải lên -> top-10 hợp lệ."""
    image = ROOT / "test-image" / "images.jpg"
    if not image.is_file():
        pytest.skip("không có test-image/images.jpg")
    gallery = dr.read_manifest("val", "database")
    g_vec = dr.encode_images(pretrained, [g.path for g in gallery])
    q_vec = dr.encode_images(pretrained, [image.read_bytes()])[0]
    ranked = dr.rank_matches(q_vec, g_vec, gallery, 10)
    assert len(ranked) == 10
    assert all(-1 <= s <= 1 for _, s in ranked)
    assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)


def test_md06_val_recall_reproduced(pretrained):
    """TC-MD-06: mã hóa lại toàn bộ val pilot -> R@1@25m = 19/22 như kết quả đã lưu."""
    import evaluate_vpr as ev

    queries, gallery = dr.read_manifest("val", "queries"), dr.read_manifest("val", "database")
    q_vec = dr.encode_images(pretrained, [i.path for i in queries])
    g_vec = dr.encode_images(pretrained, [i.path for i in gallery])
    q_m, g_m = ev.read_manifest(PILOT / "val_queries.csv"), ev.read_manifest(PILOT / "val_database.csv")
    rows, _ = ev.evaluate(q_m, g_m, g_m, (q_vec, g_vec), 64, {})
    assert sum(r["hit_at_1_25m"] for r in rows) == 19
