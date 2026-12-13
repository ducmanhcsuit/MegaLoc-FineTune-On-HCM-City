"""MegaLoc image-to-location demo for the Ho Chi Minh City Mapillary pilot."""

import hashlib
from zipfile import BadZipFile

import pydeck as pdk
import streamlit as st
from PIL import Image

from demo_retrieval import (
    checkpoint_input,
    distance_m,
    encode_gallery,
    encode_images,
    load_model,
    rank_matches,
    read_image,
    read_manifest,
)

FINE_TUNED_V19 = "MegaLoc fine-tuned · Kaggle v19"
FINE_TUNED_V2 = "MegaLoc fine-tuned · HCM v2"
FINE_TUNED_LEGACY = "MegaLoc fine-tuned · HCM"
PRETRAINED = "MegaLoc pretrained"


@st.cache_resource(max_entries=2)
def model_runtime(checkpoint, checkpoint_version):
    return load_model(checkpoint)


@st.cache_data(max_entries=4, show_spinner=False)
def gallery_index(checkpoint, checkpoint_version, paths):
    runtime = model_runtime(checkpoint, checkpoint_version)
    return encode_gallery(runtime, checkpoint, checkpoint_version, paths)


def add_styles():
    st.markdown(
        """
        <style>
          :root { --ink:#18323b; --muted:#61767b; --green:#14745f; --line:#dce9e5; }
          [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at 92% 4%, #dff2ed 0, transparent 24rem),
                        linear-gradient(180deg, #f5faf8 0%, #f8fafc 100%);
            color:var(--ink);
          }
          [data-testid="stHeader"] { background:transparent; }
          .block-container { max-width:1420px; padding-top:1.5rem; padding-bottom:3rem; }
          [data-testid="stSidebar"] { background:linear-gradient(180deg,#e8f3f0,#f4f8f7); }
          [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#51676c; }
          .hero {
            position:relative; overflow:hidden; margin:0 0 1.5rem; padding:1.8rem 2rem;
            border-radius:24px; color:white;
            background:linear-gradient(115deg,#123d47 0%,#176b5a 72%,#29856d 100%);
            box-shadow:0 16px 38px rgba(21,74,66,.15);
          }
          .hero:after {
            content:""; position:absolute; width:290px; height:290px; right:-65px; top:-150px;
            border:1px solid rgba(255,255,255,.22); border-radius:50%;
            box-shadow:0 0 0 30px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.025);
          }
          .hero-kicker { color:#bde8d9; font-size:.76rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
          .hero h1 { margin:.45rem 0 .35rem; color:white; font-size:2.15rem; letter-spacing:-.035em; line-height:1.15; }
          .hero p { max-width:780px; margin:0; color:#e0efeb; font-size:1.02rem; }
          .section-label { color:#71858a; font-size:.76rem; font-weight:750; letter-spacing:.11em; text-transform:uppercase; }
          [data-testid="stVerticalBlockBorderWrapper"] {
            background:rgba(255,255,255,.88); border-color:#e0ebe8; border-radius:20px;
            box-shadow:0 7px 22px rgba(34,69,69,.045);
          }
          [data-testid="stFileUploaderDropzone"] {
            border:1.5px dashed #9cbdb3; border-radius:16px; background:#f8fcfa;
          }
          [data-testid="stMetric"] {
            padding:.8rem 1rem; border:1px solid #e2ece9; border-radius:15px;
            background:#fff; box-shadow:0 3px 10px rgba(25,73,68,.035);
          }
          [data-testid="stMetricLabel"] { color:#61767b; }
          [data-testid="stMetricValue"] { color:#174e45; }
          div.stButton > button[kind="primary"], div.stLinkButton > a {
            border-radius:12px; font-weight:650;
          }
          .map-caption { margin:.5rem 0 0; color:#667b80; font-size:.84rem; }
          .empty-card {
            min-height:390px; display:flex; flex-direction:column; justify-content:center;
            padding:2rem; border:1px solid #e0ebe8; border-radius:20px;
            background:linear-gradient(145deg,#ffffff,#f4faf8); color:#71858a;
          }
          .empty-pin { font-size:2.6rem; margin-bottom:.5rem; }
          .empty-card h3 { margin:.2rem 0; color:#31535a; }
          .empty-card p { max-width:380px; }
          @media (max-width: 800px) {
            .block-container { padding-top:1rem; }
            .hero { padding:1.35rem; border-radius:18px; }
            .hero h1 { font-size:1.65rem; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_matches(matches, query, device, epoch):
    st.caption(
        f"Thiết bị: {device.upper()}"
        + (f" · checkpoint epoch {epoch}" if epoch is not None else "")
    )
    for start in range(0, len(matches), 3):
        columns = st.columns(3)
        for rank, (column, (image, similarity)) in enumerate(
            zip(columns, matches[start : start + 3]), start + 1
        ):
            with column.container(border=True):
                st.markdown(f"**Hạng {rank}**")
                st.image(str(image.path), width="stretch")
                caption = f"Cosine {similarity:.3f}"
                if query:
                    caption += f" · cách query {distance_m(query, image):.1f} m"
                st.caption(caption)
                if image.creator:
                    st.caption(f"Ảnh: {image.creator}")
                st.link_button("Mở ảnh trên Mapillary", image.source_url)


def show_location(best, score):
    st.markdown('<div class="section-label">VỊ TRÍ THAM CHIẾU HẠNG 1</div>', unsafe_allow_html=True)
    lat_col, lon_col, score_col = st.columns([1, 1, .85])
    lat_col.metric("Vĩ độ", f"{best.latitude:.6f}")
    lon_col.metric("Kinh độ", f"{best.longitude:.6f}")
    score_col.metric("Cosine", f"{score:.3f}")

    point = [{"latitude": best.latitude, "longitude": best.longitude}]
    layers = [
        pdk.Layer(
            "ScatterplotLayer",
            data=point,
            get_position="[longitude, latitude]",
            get_radius=100,
            radius_min_pixels=26,
            radius_max_pixels=52,
            get_fill_color=[20, 116, 95, 35],
            stroked=False,
            pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=point,
            get_position="[longitude, latitude]",
            get_radius=24,
            radius_min_pixels=9,
            radius_max_pixels=18,
            get_fill_color=[20, 116, 95, 235],
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=3,
            stroked=True,
            pickable=True,
        ),
    ]
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=best.latitude,
            longitude=best.longitude,
            zoom=16,
            pitch=0,
            bearing=0,
        ),
        map_style=pdk.map_styles.CARTO_LIGHT,
        tooltip={"text": "GPS ảnh tham chiếu khớp nhất"},
    )
    st.pydeck_chart(deck, width="stretch", height=410, key="location_map")
    st.markdown(
        '<p class="map-caption">Tọa độ lấy từ ảnh tham chiếu có descriptor gần nhất; '
        "đây là ước lượng theo ảnh, không phải GPS đọc trực tiếp từ ảnh tải lên.</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("**Ảnh tham chiếu khớp nhất**")
        st.image(str(best.path), width="stretch")
        if best.creator:
            st.caption(f"Người đóng góp: {best.creator}")
        link_col, map_col = st.columns(2)
        link_col.link_button("Xem trên Mapillary", best.source_url, width="stretch")
        map_col.link_button(
            "Mở Google Maps",
            f"https://www.google.com/maps?q={best.latitude:.6f},{best.longitude:.6f}",
            width="stretch",
        )


def main():
    st.set_page_config(
        page_title="MegaLoc · Định vị ảnh TP.HCM",
        page_icon="📍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    add_styles()
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Visual place recognition · Ho Chi Minh City</div>
          <h1>Một bức ảnh. Một vị trí trên bản đồ.</h1>
          <p>Tải ảnh đường phố lên để MegaLoc tìm khung cảnh gần nhất trong kho ảnh TP.HCM
          và ước tính tọa độ GPS từ ảnh tham chiếu đó.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fine_tuned_path = checkpoint_input()
    fine_tuned_label = None
    if fine_tuned_path:
        path_text = str(fine_tuned_path).lower()
        fine_tuned_label = (
            FINE_TUNED_V19
            if "fine-tune-v19" in path_text
            else FINE_TUNED_V2
            if "fine-tune-v2" in path_text
            else FINE_TUNED_LEGACY
        )
    with st.sidebar:
        st.markdown("## Cấu hình demo")
        model_options = [fine_tuned_label, PRETRAINED] if fine_tuned_label else [PRETRAINED]
        model_name = st.selectbox("Mô hình", model_options, key="model")
        split_label = st.selectbox("Kho ảnh tham chiếu", ["Test", "Validation"], key="split")
        min_cosine = st.slider(
            "Ngưỡng cosine tối thiểu",
            min_value=-1.0,
            max_value=1.0,
            value=0.20,
            step=0.01,
            format="%.2f",
            help="Nếu ảnh hạng 1 có cosine thấp hơn ngưỡng, demo sẽ báo không tìm thấy và không ghim GPS.",
        )
        st.caption("Ngưỡng cao hơn sẽ từ chối nhiều ảnh hơn. Cosine là điểm tương đồng, không phải xác suất; cảnh giống nhau vẫn có thể ghép nhầm.")
        st.divider()
        st.markdown("**Kho ảnh Mapillary · TP.HCM**")
        st.caption("Mỗi vị trí trên bản đồ được lấy từ ảnh tham chiếu đứng đầu.")
        st.link_button("Nguồn ảnh Mapillary", "https://www.mapillary.com/", width="stretch")

    split = {"Validation": "val", "Test": "test"}[split_label]
    try:
        gallery = read_manifest(split, "database")
        queries = read_manifest(split, "queries")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Không đọc được bộ ảnh Mapillary. {error}")
        return

    checkpoint = fine_tuned_path if model_name == fine_tuned_label else None
    checkpoint_version = checkpoint.stat().st_mtime_ns if checkpoint else None
    st.caption(f"{split_label} · {len(queries)} ảnh mẫu · {len(gallery)} ảnh tham chiếu")
    query_column, result_column = st.columns([.88, 1.12], gap="large")

    query = None
    image_source = None
    input_id = None
    source = None
    with query_column:
        with st.container(border=True):
            st.markdown('<div class="section-label">01 · ẢNH TRUY VẤN</div>', unsafe_allow_html=True)
            source = st.radio(
                "Nguồn ảnh",
                ["Tải ảnh lên", "Dùng ảnh mẫu"],
                horizontal=True,
                label_visibility="collapsed",
                key="source",
            )
            if source == "Dùng ảnh mẫu":
                samples = {image.image_id: image for image in queries}
                selected = st.selectbox("Chọn ảnh mẫu", list(samples), index=None, key="sample")
                if selected is not None:
                    query = samples[selected]
                    input_id, image_source = query.image_id, query.path
            else:
                uploaded = st.file_uploader(
                    "Thả ảnh vào đây hoặc bấm để chọn",
                    type=["jpg", "jpeg", "png", "webp"],
                    help="Ảnh JPG, PNG hoặc WebP. Ảnh đường phố nhìn rõ mặt tiền sẽ giúp đối chiếu tốt hơn.",
                    key="upload",
                )
                if uploaded is not None:
                    image_source = uploaded.getvalue()
                    input_id = hashlib.sha256(image_source).hexdigest()
                    st.caption(f"{uploaded.name} · {len(image_source) / 1024:.0f} KB")

            if image_source is not None:
                try:
                    preview = read_image(image_source)
                    preview.thumbnail((1000, 1000))
                    st.image(preview, width="stretch")
                except (OSError, Image.DecompressionBombError, ValueError):
                    st.error("Không đọc được ảnh. Hãy chọn tệp JPEG, PNG hoặc WebP hợp lệ.")
                    image_source = None
                if query:
                    st.caption(f"GPS ảnh mẫu: {query.latitude:.6f}, {query.longitude:.6f}")
                    st.link_button("Xem ảnh mẫu trên Mapillary", query.source_url)
                else:
                    st.caption("Ảnh tải lên được dùng làm truy vấn; GPS đầu ra lấy từ ảnh tham chiếu khớp nhất.")

    search_key = (split, model_name, checkpoint_version, source, input_id)
    with result_column:
        st.markdown('<div class="section-label">02 · KẾT QUẢ ĐỊNH VỊ</div>', unsafe_allow_html=True)
        if image_source is None:
            st.markdown(
                """
                <div class="empty-card">
                  <div class="empty-pin">⌖</div>
                  <h3>Vị trí sẽ hiện ở đây</h3>
                  <p>Tải một ảnh đường phố lên. MegaLoc sẽ xếp hạng ảnh tham chiếu, rồi ghim GPS của kết quả đầu tiên lên bản đồ.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        result = st.session_state.get("result")
        if not result or result[0] != search_key:
            st.session_state.pop("result", None)
            try:
                with st.spinner(
                    "MegaLoc đang so khớp ảnh… Lần đầu, hệ thống cần tạo chỉ mục cho kho tham chiếu.",
                    show_time=True,
                ):
                    runtime = model_runtime(checkpoint, checkpoint_version)
                    descriptors = gallery_index(
                        checkpoint,
                        checkpoint_version,
                        tuple(image.path for image in gallery),
                    )
                    query_descriptor = encode_images(runtime, [image_source])[0]
                    matches = rank_matches(query_descriptor, descriptors, gallery, 10, query)
            except ModuleNotFoundError as error:
                st.error(f"Thiếu gói {error.name}. Cài các gói trong requirements-demo.txt rồi chạy lại.")
                return
            except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as error:
                st.error(f"Định vị thất bại. {error}")
                st.button("Thử lại", type="primary")
                return
            result = (search_key, matches, runtime[2].type, runtime[3])
            st.session_state.result = result

        _, matches, device, epoch = result
        if not matches:
            st.warning("Kho ảnh hiện tại không có ảnh tham chiếu hợp lệ để định vị.")
            return

        best, score = matches[0]
        if score < min_cosine:
            with st.container(border=True):
                st.warning("Không tìm được vị trí phù hợp trong kho ảnh tham chiếu.")
                st.metric("Cosine cao nhất", f"{score:.3f}")
                st.caption(
                    f"Điểm hạng 1 thấp hơn ngưỡng {min_cosine:.2f}; bản đồ và GPS bị ẩn. "
                    "Thử ảnh đường phố rõ hơn hoặc giảm nhẹ ngưỡng."
                )
            return
        show_location(best, score)

    with st.expander("Xem các ảnh tham chiếu tiếp theo"):
        top_k = st.slider("Số kết quả", 1, 10, 5, key="top_k")
        show_matches(matches[:top_k], query, device, epoch)


if __name__ == "__main__":
    main()
