"""UI tests for streamlit_app.py using Streamlit's AppTest, with MegaLoc replaced by a fake.

The fake returns fixed descriptors so each scenario has a known best match:
gallery g1/g2/g3 = unit vectors; query 101 points at g1, query 202 shares g1's sequence.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
torch = pytest.importorskip("torch")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import demo_retrieval as dr  # noqa: E402

pytestmark = pytest.mark.ui
APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class FakeBackend:
    def __init__(self, root, image_maker):
        def img(name, seq, lat, lon, e):
            return dr.SceneImage(name, image_maker(root / f"{name}.jpg"), seq, lat, lon, e, 0.0, f"user_{name}")

        self.gallery = [img("1", "G1", 10.781, 106.691, 5.0),
                        img("2", "G2", 10.782, 106.692, 500.0),
                        img("3", "G3", 10.783, 106.693, 900.0)]
        self.queries = [img("101", "Q1", 10.7805, 106.6905, 0.0), img("202", "G1", 10.7809, 106.6909, 4.0)]
        self.vectors = {self.gallery[0].path: [1, 0, 0], self.gallery[1].path: [0, 1, 0],
                        self.gallery[2].path: [0, 0, 1],
                        self.queries[0].path: [0.9, 0.1, 0], self.queries[1].path: [1, 0, 0]}
        self.manifest_error = None
        self.encode_error = None
        self.checkpoint = None
        self.load_calls, self.encode_calls = [], []

    def read_manifest(self, split, role):
        if self.manifest_error:
            raise self.manifest_error
        return self.gallery if role == "database" else self.queries

    def load_model(self, checkpoint):
        self.load_calls.append(checkpoint)
        return object(), None, torch.device("cpu"), 7 if checkpoint else None

    def encode_images(self, runtime, sources):
        self.encode_calls.append(len(sources))
        if self.encode_error:
            raise self.encode_error
        vectors = np.asarray([self.vectors[Path(s)] for s in sources], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def backend(tmp_path, monkeypatch, image_maker):
    fake = FakeBackend(tmp_path, image_maker)
    for name in ("read_manifest", "load_model", "encode_images"):
        monkeypatch.setattr(dr, name, getattr(fake, name))
    monkeypatch.setattr(dr, "checkpoint_input", lambda: fake.checkpoint)
    monkeypatch.setattr(dr, "CACHE", tmp_path / "cache")  # chỉ mục kho ảnh lưu đĩa không lẫn giữa các test
    st.cache_data.clear()
    st.cache_resource.clear()
    yield fake
    st.cache_data.clear()
    st.cache_resource.clear()


def start(backend):
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def pick_sample(at, image_id):
    at.radio(key="source").set_value("Dùng ảnh mẫu").run()
    at.selectbox(key="sample").set_value(image_id).run()
    assert not at.exception, at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def texts(elements):
    return " ".join(e.value for e in elements)


def test_ui01_initial_state(backend):
    """TC-UI-01: mở app -> không lỗi, hiện thẻ trống, caption đếm ảnh, chưa nạp mô hình."""
    at = start(backend)
    assert "Vị trí sẽ hiện ở đây" in texts(at.markdown)
    assert "Test · 2 ảnh mẫu · 3 ảnh tham chiếu" in texts(at.caption)
    assert backend.load_calls == [] and backend.encode_calls == []


def test_ui02_model_options_without_checkpoint(backend):
    """TC-UI-02: không có checkpoint fine-tune -> chỉ có lựa chọn 'MegaLoc pretrained'."""
    at = start(backend)
    assert at.selectbox(key="model").options == ["MegaLoc pretrained"]
    assert at.selectbox(key="split").options == ["Test", "Validation"]


@pytest.mark.parametrize("folder,label", [("megaloc-fine-tune-v2", "MegaLoc fine-tuned · HCM v2"),
                                          ("megaloc-fine-tune", "MegaLoc fine-tuned · HCM")])
def test_ui03_checkpoint_label(backend, tmp_path, folder, label):
    """TC-UI-03: nhãn mô hình theo checkpoint (v2 hay legacy) và mặc định chọn fine-tuned."""
    backend.checkpoint = tmp_path / folder / "megaloc_hcm_best.pt"
    backend.checkpoint.parent.mkdir()
    backend.checkpoint.write_bytes(b"x")
    at = start(backend)
    assert at.selectbox(key="model").options == [label, "MegaLoc pretrained"]
    pick_sample(at, "101")
    assert backend.load_calls == [backend.checkpoint]
    assert "Thiết bị: CPU · checkpoint epoch 7" in texts(at.caption)


def test_ui04_manifest_error(backend):
    """TC-UI-04: không đọc được manifest -> st.error 'Không đọc được bộ ảnh Mapillary', app không crash."""
    backend.manifest_error = FileNotFoundError("Thiếu ảnh trong val_queries.csv: images/9.jpg")
    at = start(backend)
    assert "Không đọc được bộ ảnh Mapillary" in at.error[0].value
    assert "images/9.jpg" in at.error[0].value


def test_ui05_sample_query_located(backend):
    """TC-UI-05: chọn ảnh mẫu 101 -> ghim GPS của ảnh hạng 1 (g1) với cosine hiển thị 3 chữ số."""
    at = pick_sample(start(backend), "101")
    m = metrics(at)
    assert m["Vĩ độ"] == "10.781000" and m["Kinh độ"] == "106.691000"
    assert m["Cosine"] == f"{0.9 / np.hypot(0.9, 0.1):.3f}"
    assert "GPS ảnh mẫu: 10.780500, 106.690500" in texts(at.caption)
    assert not at.warning


def test_ui06_below_threshold_hides_location(backend):
    """TC-UI-06: cosine hạng 1 thấp hơn ngưỡng -> cảnh báo, ẩn tọa độ/bản đồ."""
    at = start(backend)
    at.sidebar.slider[0].set_value(0.999).run()
    pick_sample(at, "101")
    assert "Không tìm được vị trí phù hợp" in at.warning[0].value
    assert "Vĩ độ" not in metrics(at) and "Cosine cao nhất" in metrics(at)


def test_ui07_threshold_change_does_not_reencode(backend):
    """TC-UI-07: đổi ngưỡng sau khi có kết quả chỉ ẩn/hiện kết quả, không mã hóa lại ảnh."""
    at = pick_sample(start(backend), "101")
    calls = list(backend.encode_calls)
    at.sidebar.slider[0].set_value(0.999).run()
    assert at.warning and backend.encode_calls == calls
    at.sidebar.slider[0].set_value(0.0).run()
    assert "Vĩ độ" in metrics(at) and backend.encode_calls == calls


def test_ui08_same_sequence_excluded(backend):
    """TC-UI-08: ảnh mẫu 202 cùng sequence với g1 -> g1 bị loại; hạng 1 còn lại cosine 0 < 0.20 -> cảnh báo."""
    at = pick_sample(start(backend), "202")
    assert "Không tìm được vị trí phù hợp" in at.warning[0].value
    assert metrics(at)["Cosine cao nhất"] == "0.000"


def test_ui09_no_valid_reference(backend):
    """TC-UI-09: mọi ảnh tham chiếu cùng sequence với ảnh mẫu -> cảnh báo không có ảnh tham chiếu hợp lệ."""
    backend.gallery = [dr.SceneImage(g.image_id, g.path, "G1", g.latitude, g.longitude, g.utm_e, g.utm_n, "")
                       for g in backend.gallery]
    at = pick_sample(start(backend), "202")
    assert "không có ảnh tham chiếu hợp lệ" in at.warning[0].value


@pytest.mark.parametrize("error,message", [(RuntimeError("Không tải được trọng số"), "Định vị thất bại"),
                                           (ValueError("descriptor có giá trị không hữu hạn"), "Định vị thất bại"),
                                           (ModuleNotFoundError("x", name="torch"), "Thiếu gói torch")])
def test_ui10_inference_errors(backend, error, message):
    """TC-UI-10: lỗi khi nạp/mã hóa -> thông báo lỗi thân thiện (và nút 'Thử lại' với lỗi runtime)."""
    backend.encode_error = error
    at = pick_sample(start(backend), "101")
    assert message in at.error[0].value
    has_retry = any(b.label == "Thử lại" for b in at.button)
    assert has_retry == (not isinstance(error, ModuleNotFoundError))
    assert "result" not in at.session_state


def test_ui11_result_cached_across_reruns(backend):
    """TC-UI-11: rerun / đổi top_k không mã hóa lại; đổi ảnh mẫu chỉ mã hóa query, chỉ mục gallery dùng lại."""
    at = pick_sample(start(backend), "101")
    assert backend.encode_calls == [3, 1]
    at.run()
    at.slider(key="top_k").set_value(3).run()
    assert backend.encode_calls == [3, 1]
    at.selectbox(key="sample").set_value("202").run()
    assert backend.encode_calls == [3, 1, 1]
    assert len(backend.load_calls) == 1


def test_ui12_switch_split_reindexes(backend):
    """TC-UI-12: đổi kho Test -> Validation tạo khóa tìm kiếm mới và chạy lại so khớp."""
    at = pick_sample(start(backend), "101")
    at.selectbox(key="split").set_value("Validation").run()
    assert "Validation · 2 ảnh mẫu" in texts(at.caption)
    at.selectbox(key="sample").set_value("101").run()
    assert backend.encode_calls.count(1) == 2


def test_ui13_top_k_matches_listing(backend):
    """TC-UI-13: expander hiển thị đúng top_k thẻ kết quả với khoảng cách tới ảnh mẫu."""
    at = pick_sample(start(backend), "101")
    at.slider(key="top_k").set_value(2).run()
    ranks = [m.value for m in at.markdown if m.value.startswith("**Hạng")]
    assert ranks == ["**Hạng 1**", "**Hạng 2**"]
    assert "cách query 5.0 m" in texts(at.caption)
