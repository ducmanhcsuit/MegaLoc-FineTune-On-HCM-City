# Bộ test case: MegaLoc trên HCM Street View

Ngày 11/12/2026. Bộ test nằm trong `tests/` và chạy bằng `pytest`. Mỗi test case có một mã `TC-…`. Mã này ghi ở đầu docstring của hàm test tương ứng nên có thể tra hai chiều giữa tài liệu và code.

## 1. Cách chạy

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-test.txt --torch-backend=cpu

# Mặc định: unit + script + dữ liệu + giao diện (~15 giây, không cần mạng)
.\.venv\Scripts\python.exe -m pytest

# Chạy thêm MegaLoc thật trên CPU (~1,5 phút, cần cache trọng số trong .demo-cache)
.\.venv\Scripts\python.exe -m pytest --run-model

# Chạy theo nhóm
.\.venv\Scripts\python.exe -m pytest -m "not data"      # bỏ test cần bộ pilot
.\.venv\Scripts\python.exe -m pytest -m ui              # chỉ giao diện Streamlit
.\.venv\Scripts\python.exe -m pytest -k TC-EV           # lọc theo tên, ví dụ test_ev*
```

Kết quả lần chạy ngày 11/12/2026: 195 test đạt, 6 bỏ qua ở chế độ mặc định. Với `--run-model`, cả 201 test đều đạt. Các test `data` tự bỏ qua khi máy không có `data/mapillary_hcm_vpr_v1`, còn các test `model` tự bỏ qua khi thiếu cache.

## 2. Phạm vi và cấu trúc

| Nhóm | Tệp | Đối tượng kiểm thử | Số case | Marker |
|---|---|---|---|---|
| DR | `tests/test_demo_retrieval.py` | `demo_retrieval.py`: đọc manifest, đọc ảnh, xếp hạng, checkpoint, cache, kiểm tra SHA mã MegaLoc, mã hóa | 43 | — |
| EV | `tests/test_evaluate_vpr.py` | `scripts/evaluate_vpr.py`: đọc manifest/NPZ, nhóm heading, Recall@K theo GPS, phân loại lỗi, CLI | 40 | — |
| PP | `tests/test_prepare_pilot_experiments.py` | `scripts/prepare_pilot_experiments.py`: gallery theo hướng, manifest sạch cho checkpoint | 12 | — |
| DS | `tests/test_dataset_integrity.py` | Bộ pilot đã đóng băng: rò rỉ, buffer địa lý, quy tắc nhãn, ảnh, hồi quy kết quả | 20 | `data` |
| UI | `tests/test_streamlit_app.py` | `streamlit_app.py` qua Streamlit AppTest, mô hình được thay bằng bản giả | 13 | `ui` |
| MD | `tests/test_model_integration.py` | MegaLoc thật: hợp đồng descriptor, tái lập kết quả, checkpoint fine-tune | 6 | `model` |
| MAN | (thủ công) | Các luồng AppTest không giả lập được | 8 | — |

Ngoài phạm vi: các notebook Kaggle/Colab (`notebooks/`) và script dựng slide (`.slide-build/`). `outputs/pilot_run/encode_megaloc.py` chỉ được kiểm gián tiếp qua bộ nạp dùng chung trong `demo_retrieval.py` và qua TC-DS-18 (provenance).

Số case trong bảng là số hàm test. Nhiều hàm được tham số hóa nên pytest báo nhiều lượt chạy hơn.

## 3. Danh mục test case

### DR: `demo_retrieval.py`

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-DR-01 | Manifest hợp lệ → danh sách `SceneImage` đúng kiểu, đúng giá trị, `source_url` đúng |
| TC-DR-02 | `image_path` trỏ ra ngoài thư mục dataset (`../x.jpg`) → bị từ chối dù tệp tồn tại |
| TC-DR-03 | Ảnh trong CSV không có trên đĩa → `FileNotFoundError` nêu tên tệp |
| TC-DR-04 | `image_id` không phải chữ số ASCII (`abc`, `12a`, rỗng, `-5`, `1.0`, chữ số Ả Rập) → `ValueError` |
| TC-DR-05 | Tọa độ NaN/±Inf ở bất kỳ cột nào trong 4 cột → `ValueError` |
| TC-DR-06 | Tọa độ không phải số → `ValueError` |
| TC-DR-07 | CSV chỉ có header → `ValueError` "Danh sách ảnh trống" |
| TC-DR-08 | Thiếu cột `creator` → `KeyError` (app bắt được) |
| TC-DR-09 | Không có tệp manifest → `OSError` |
| TC-DR-10 | CSV có BOM UTF-8 vẫn đọc đúng cột đầu |
| TC-DR-11 | Ảnh dạng `bytes`/`bytearray`/`memoryview` → RGB |
| TC-DR-12 | Đọc từ đường dẫn, tệp được đóng ngay (xóa được trên Windows) |
| TC-DR-13 | Ảnh RGBA, xám, palette, 16-bit → RGB |
| TC-DR-14 | EXIF Orientation = 6 → ảnh được xoay, kích thước hoán đổi |
| TC-DR-15 | Dữ liệu không phải ảnh → lỗi thuộc `OSError` (app bắt được) |
| TC-DR-16 | Ảnh WebP đọc được |
| TC-DR-17 | `distance_m`: tam giác 3-4-5, đối xứng, bằng 0 với chính nó |
| TC-DR-18 | `rank_matches` xếp giảm dần, cắt đúng `top_k`, trả `float` |
| TC-DR-19 | Ảnh mẫu: loại chính nó và mọi ảnh cùng sequence |
| TC-DR-20 | Ảnh trùng `image_id` bị loại dù khác sequence |
| TC-DR-21 | Query có `sequence_id` rỗng không loại nhầm ảnh có sequence rỗng |
| TC-DR-22 | Ảnh tải lên (`query=None`) không bị lọc |
| TC-DR-23 | Descriptor chưa chuẩn hóa → điểm bị kẹp trong [-1, 1] |
| TC-DR-24 | Điểm bằng nhau → giữ thứ tự gallery (tất định) |
| TC-DR-25 | Mọi ứng viên cùng sequence → danh sách rỗng |
| TC-DR-26 | `top_k` lớn hơn số ứng viên → trả toàn bộ ứng viên hợp lệ |
| TC-DR-27 | Thứ tự ưu tiên checkpoint: v2 `.pt` > v2 `.zip` > legacy `.pt` > legacy `.zip` > `None` |
| TC-DR-28 | Thư mục trùng tên checkpoint không được tính là checkpoint |
| TC-DR-29 | Tệp `.pt` được dùng trực tiếp |
| TC-DR-30 | `.zip` được giải nén vào `.demo-cache` theo CRC một lần, các lần sau dùng lại |
| TC-DR-31 | Tệp cache bị cắt cụt → giải nén lại |
| TC-DR-32 | Zip thiếu `megaloc_vietnam/megaloc_hcm_best.pt` → `KeyError` |
| TC-DR-33 | Zip hỏng → `BadZipFile` |
| TC-DR-34 | `cache_file` tạo thư mục cha, ghi trọn tệp, không sót tệp tạm |
| TC-DR-35 | `cache_file` ghi đè tệp cũ |
| TC-DR-36 | Lỗi giữa chừng khi đọc nguồn → không tạo tệp đích, không sót tệp tạm |
| TC-DR-37 | Mã MegaLoc trong cache bị sửa → `ValueError` SHA-256, mã không được thực thi |
| TC-DR-38 | Mã tải về sai hash → `ValueError`, không ghi vào cache |
| TC-DR-39 | Mã tải về đúng hash → được cache, trả về lớp `MegaLoc` |
| TC-DR-40 | 9 ảnh → ma trận (9, d), chuẩn L2 = 1, mô hình chạy theo lô 4-4-1 |
| TC-DR-41 | Cùng một ảnh, truyền dạng bytes hay đường dẫn → cùng descriptor |
| TC-DR-42 | Mô hình trả NaN → `ValueError` "không hữu hạn" |
| TC-DR-43 | Danh sách ảnh rỗng → `ValueError` |

### EV: `scripts/evaluate_vpr.py`

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-EV-01 | Manifest hợp lệ → mảng tọa độ, sequence, heading, route_block đúng |
| TC-EV-02 | Thiếu cột bắt buộc → `ValueError` liệt kê cột thiếu |
| TC-EV-03 | `image_id`/`sequence_id` rỗng hoặc chỉ có khoảng trắng → `ValueError` kèm số dòng |
| TC-EV-04 | `image_id` trùng (sau khi bỏ khoảng trắng) → `ValueError` |
| TC-EV-05 | UTM không phải số, rỗng, NaN, Inf → `ValueError` |
| TC-EV-06 | Ưu tiên `heading_deg`; nếu cột này rỗng thì dùng `heading` |
| TC-EV-07 | Heading ngoài [0, 360] hoặc không đọc được → NaN, không làm hỏng cả tệp |
| TC-EV-08 | CSV chỉ có header → `ValueError` |
| TC-EV-09 | Thiếu cột tùy chọn → heading NaN, route_block rỗng |
| TC-EV-10 | NPZ: sắp lại theo thứ tự manifest, chuẩn hóa L2, bỏ qua ID thừa |
| TC-EV-11 | `image_ids` kiểu bytes vẫn khớp |
| TC-EV-12 | NPZ thiếu mảng bắt buộc → `ValueError` |
| TC-EV-13 | Sai số chiều, sai dtype, lệch số dòng, 0 cột, ID trùng → `ValueError` |
| TC-EV-14 | Thiếu descriptor cho ảnh trong manifest → `ValueError` nêu số lượng và ví dụ |
| TC-EV-15 | Descriptor có norm 0 hoặc NaN/Inf → `ValueError` |
| TC-EV-16 | Descriptor lỗi của ảnh không được dùng → bỏ qua, không báo lỗi |
| TC-EV-17 | NPZ chứa mảng object (cần pickle) → bị từ chối |
| TC-EV-18 | Không có tham chiếu khác sequence trong 25 m → `no_reference` |
| TC-EV-19 | Ảnh cùng sequence ngay cạnh không được tính là tham chiếu |
| TC-EV-20 | Có tham chiếu gần nhưng thiếu heading → `unknown_heading` |
| TC-EV-21 | Biên nhóm góc: 29,9° → `lt30`; 30° → `30_to_lt90`; 90° → `ge90` |
| TC-EV-22 | Góc vòng 350° so với 10° = 20°; lấy góc nhỏ nhất, đếm đúng số tham chiếu |
| TC-EV-23 | Ảnh đúng (5 m) giống nhất → `top1_hit`, sai số 5 m |
| TC-EV-24 | Ảnh đúng ở hạng 2 → `ranking_error` |
| TC-EV-25 | Ảnh đúng ở hạng 11 → `retrieval_miss`, rankings chỉ giữ 10 dòng |
| TC-EV-26 | Không có tham chiếu trong 25 m → `missing_reference` |
| TC-EV-27 | Ảnh cùng sequence giống hệt query bị loại khỏi xếp hạng và khỏi coverage |
| TC-EV-28 | Không còn tham chiếu hợp lệ → `top1_error` = None, không có dòng ranking |
| TC-EV-29 | Điểm bằng nhau → giữ thứ tự manifest gallery |
| TC-EV-30 | Kết quả không đổi theo `--chunk-size` |
| TC-EV-31 | Chế độ metadata-only không sinh hit/stage/ranking |
| TC-EV-32 | `--heading-gallery` → nhóm heading tính trên gallery cố định |
| TC-EV-33 | Recall = hit / n_queries; conditional recall = hit / n_covered |
| TC-EV-34 | Median/p90 sai số top-1 bỏ qua query không có top-1 |
| TC-EV-35 | Nhóm rỗng → các tỉ lệ là None, không chia cho 0, không NaN |
| TC-EV-36 | `scored=False` → không có khóa recall/top1 |
| TC-EV-37 | CLI đủ tham số → ghi 3 tệp CSV và `summary.json` có SHA-256; stdout là JSON của nhóm `all` |
| TC-EV-38 | CLI không có descriptor → `metadata_only`, không có `rankings.csv` |
| TC-EV-39 | `summary.json` là JSON chuẩn, không chứa NaN hay Infinity |
| TC-EV-40 | Tham số sai (một NPZ, chunk 0, trùng ID, lệch số chiều, thiếu tệp, heading-gallery trùng ID) → thoát mã 2, không ghi đầu ra |

### PP: `scripts/prepare_pilot_experiments.py`

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-PP-01 | Khoảng cách UTM giữa hai dòng CSV |
| TC-PP-02 | Chênh hướng vòng tròn nằm trong [0, 180] |
| TC-PP-03 | `captured_at` (ms) → số ngày, đối xứng |
| TC-PP-04 | Một bộ ba hợp lệ → anchor/similar/opposite đúng; hai gallery loại đúng ảnh |
| TC-PP-05 | Gallery xuất ra giữ nguyên các cột gốc |
| TC-PP-06 | Vi phạm một điều kiện (> 15 m, > 365 ngày, similar > 30°, opposite < 135°, trùng sequence) → `ValueError` |
| TC-PP-07 | Đúng biên 15 m / 365 ngày / 135° vẫn được chấp nhận |
| TC-PP-08 | Các bộ ba chồng nhau → chọn tham lam theo span nhỏ nhất, không ảnh nào dùng hai lần |
| TC-PP-09 | Ảnh val cùng sequence với ảnh đã dùng để train hoặc chọn checkpoint bị loại |
| TC-PP-10 | ID trong archive không có trong train pilot → `ValueError` |
| TC-PP-11 | Ảnh của checkpoint xuất hiện trong val → `ValueError` (rò rỉ) |
| TC-PP-12 | Archive thiếu tệp manifest → `KeyError` |

### DS: dữ liệu pilot `data/mapillary_hcm_vpr_v1`

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-DS-01 | Mọi manifest có đủ cột mà demo, evaluator và notebook cần |
| TC-DS-02 | Số dòng và số place khớp `summary.json` (626 / 124 / 45 / 22 / 94 / 28 / 1.200) |
| TC-DS-03 | `image_id` không trùng trong từng split |
| TC-DS-04 | Không ảnh nào nằm ở hai split |
| TC-DS-05 | `place_id` của train, val, test rời nhau |
| TC-DS-06 | Khoảng cách nhỏ nhất giữa hai split ≥ 100 m (thực tế: 278–1.089 m) |
| TC-DS-07 | Các dải `utm_n` của split không chồng nhau, cách nhau ≥ 100 m |
| TC-DS-08 | `place_id` đúng quy tắc ô 20 m và bin hướng `((heading + 45) mod 360) // 90` |
| TC-DS-09 | Tọa độ nằm trong ROI; `captured_at` là epoch ms hợp lý; heading nằm trong [0, 360] |
| TC-DS-10 | Không có panorama, không có ảnh tải lỗi |
| TC-DS-11 | Mỗi ảnh tồn tại, đúng tên `images/{id}.jpg`, là JPEG hợp lệ |
| TC-DS-12 | Mỗi place train có ≥ 2 sequence |
| TC-DS-13 | Mọi query val/test có tham chiếu khác sequence trong 25 m và cùng `place_id` |
| TC-DS-14 | Ảnh trong split đều có trong `metadata.csv`; `unlabeled.csv` không chứa ảnh có nhãn |
| TC-DS-15 | Mỗi ảnh có `creator` và `mapillary_url` để ghi attribution CC BY-SA |
| TC-DS-16 | `demo_retrieval.read_manifest` đọc được 4 manifest app dùng |
| TC-DS-17 | Evaluator metadata-only: coverage 25 m = 100% trên val và test |
| TC-DS-18 | SHA-256 manifest val và tệp descriptor khớp provenance trong `outputs/pilot_run` |
| TC-DS-19 | Hồi quy: chấm descriptor pretrained đã lưu → R@1@25m = 19/22 (86,4%), R@5@25m = 100%, 3 lỗi xếp hạng, median sai số 10,0 m |
| TC-DS-20 | Demo và evaluator chọn cùng ảnh hạng 1 cho mọi query val |

### UI: `streamlit_app.py` (AppTest, mô hình giả)

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-UI-01 | Mở app → không lỗi, hiện thẻ trống, caption đếm ảnh, chưa nạp mô hình |
| TC-UI-02 | Không có checkpoint → chỉ có "MegaLoc pretrained" |
| TC-UI-03 | Checkpoint v2 hoặc legacy → nhãn đúng, mặc định chọn fine-tuned, caption hiện epoch |
| TC-UI-04 | Lỗi đọc manifest → `st.error` có nội dung lỗi, app không crash |
| TC-UI-05 | Chọn ảnh mẫu → hiện vĩ độ/kinh độ của ảnh hạng 1 và cosine |
| TC-UI-06 | Cosine hạng 1 dưới ngưỡng → cảnh báo, ẩn tọa độ và bản đồ |
| TC-UI-07 | Đổi ngưỡng sau khi có kết quả → không mã hóa lại |
| TC-UI-08 | Ảnh mẫu cùng sequence với ảnh khớp nhất → ảnh đó bị loại |
| TC-UI-09 | Mọi tham chiếu cùng sequence → cảnh báo "không có ảnh tham chiếu hợp lệ" |
| TC-UI-10 | `RuntimeError`/`ValueError` → "Định vị thất bại" và nút "Thử lại"; thiếu gói → "Thiếu gói …" |
| TC-UI-11 | Rerun hoặc đổi top_k không mã hóa lại; đổi ảnh mẫu chỉ mã hóa query, chỉ mục gallery được dùng lại |
| TC-UI-12 | Đổi Test → Validation → chạy lại so khớp |
| TC-UI-13 | Expander hiện đúng top_k thẻ kết quả kèm khoảng cách tới ảnh mẫu |

### MD: MegaLoc thật (`--run-model`)

| Mã | Kịch bản → kết quả mong đợi |
|---|---|
| TC-MD-01 | Descriptor (n, 8448) float32, chuẩn L2 = 1 |
| TC-MD-02 | Cùng ảnh, truyền dạng đường dẫn hay bytes → cosine > 0,99999 |
| TC-MD-03 | Descriptor mới khớp descriptor đã lưu (cosine > 0,999) |
| TC-MD-04 | Checkpoint fine-tune nạp được, có epoch, descriptor khác pretrained |
| TC-MD-05 | Ảnh ngoài bộ dữ liệu (`test-image/images.jpg`) → top-10 hợp lệ |
| TC-MD-06 | Mã hóa lại toàn bộ val → R@1@25m = 19/22, đúng như kết quả đã lưu |

### MAN: kiểm thử thủ công

AppTest của Streamlit không giả lập được thao tác tải tệp, bản đồ pydeck và nút mở liên kết. Các luồng sau cần kiểm bằng tay sau mỗi thay đổi giao diện:

| Mã | Bước | Kết quả mong đợi |
|---|---|---|
| TC-MAN-01 | Tải lên `test-image/images.jpg` | Ảnh xem trước hiện ra, có tên tệp và dung lượng KB; ghim GPS hoặc báo dưới ngưỡng |
| TC-MAN-02 | Tải lên một ảnh PNG và một ảnh WebP | Đọc được, cho kết quả như ảnh JPG |
| TC-MAN-03 | Đổi đuôi một tệp `.txt` thành `.jpg` rồi tải lên | "Không đọc được ảnh…", không có traceback |
| TC-MAN-04 | Tải lên ảnh rất lớn (> 179 MP, decompression bomb) | Báo lỗi đọc ảnh, app không treo |
| TC-MAN-05 | Bản đồ sau khi có kết quả | Điểm ghim đúng tọa độ, zoom 16, tooltip "GPS ảnh tham chiếu khớp nhất" |
| TC-MAN-06 | Bấm "Xem trên Mapillary" và "Mở Google Maps" | Mở đúng `pKey` và đúng tọa độ 6 chữ số thập phân |
| TC-MAN-07 | Ngắt mạng, xóa `.demo-cache/megaloc-*.py`, chọn ảnh | "Định vị thất bại…" kèm lý do, có nút "Thử lại" |
| TC-MAN-08 | Thu hẹp cửa sổ còn < 800 px | Banner và cột co lại, không vỡ bố cục |

## 4. Quan sát từ dữ liệu khi dựng bộ test

Đây không phải lỗi, nhưng cần biết khi đọc kết quả:

- Query và database trong cùng split có dùng chung sequence: 2 sequence ở val, 9 ở test. Demo và evaluator đều loại ảnh cùng sequence khi xếp hạng (TC-DR-19, TC-EV-27), nên điều này không làm kết quả cao giả tạo.
- Train có chung 3–5 sequence với val/test, vì split cắt theo dải địa lý chứ không theo sequence. `prepare_pilot_experiments.py` đã loại các sequence này khi so sánh checkpoint (TC-PP-09).
- `encode_images([])` báo lỗi bằng thông báo mặc định của numpy, không phải thông báo tiếng Việt. App không bao giờ gọi hàm với danh sách rỗng, nên không ảnh hưởng người dùng.

## 5. Độ nhạy của bộ test

Để chắc bộ test bắt được lỗi thật, đã cài thử 5 lỗi vào một bản sao của code. Lần nào cũng có test thất bại:

| Lỗi cài vào | Bị bắt |
|---|---|
| Bỏ lọc ảnh cùng sequence trong `rank_matches` | Có |
| Đổi biên 25 m từ `<=` thành `<` trong evaluator | Có |
| Bỏ kẹp cosine về [-1, 1] | Có |
| Đổi ngưỡng hướng ngược từ 135° xuống 120° | Có |
| Đảo điều kiện so ngưỡng cosine trong app | Có |

## 6. Khi nào cần cập nhật

- Phát hành lại bộ pilot: TC-DS-02, TC-DS-18 và TC-DS-19 sẽ báo lỗi có chủ đích. Kiểm lại dữ liệu, sinh lại descriptor bằng `outputs/pilot_run/encode_megaloc.py`, rồi cập nhật các số kỳ vọng.
- Đổi commit MegaLoc hoặc revision trọng số: cập nhật `MODEL_SOURCE_SHA256` và chạy `pytest --run-model`.
- Thêm cột hoặc đổi tên thông báo lỗi trong app: cập nhật test UI tương ứng.
