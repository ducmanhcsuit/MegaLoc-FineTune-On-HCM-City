# Đánh giá notebook HCM VPR Dataset và kế hoạch chuyển sang mode build

Ngày 10/12/2026. Nguồn: `kaggle kernels pull manhtruong921/hcm-vpr-dataset`, log lần chạy cuối, dataset `manhtruong921/hcm-vpr-dts` (crawl_state.json, collection_status.json, mapillary_api_records.json 3,77 GB đã tải về và parse toàn bộ), notebook `manhtruong921/megaloc-fine-tune`, kết quả pilot trong `outputs/`.

## 1. Hiện trạng

### Thu thập metadata (COLLECT_ONLY=True, bbox HCM v1 106.60–106.82 E, 10.70–10.89 N)

| Chỉ số | Giá trị |
|---|---|
| API request đã dùng | 111.900 |
| Bản ghi ảnh duy nhất | 4.054.257 |
| Ô gốc (0,006°) đã xong | 813 / 1.184 (69%) |
| Ô còn trong queue | 376 (371 ô gốc), toàn bộ là dải phía đông lon ≥ 106,75 (Thủ Đức) |
| Ô partial (chạm 100 ảnh ở độ sâu tối đa ~41 m) | 18.142 |
| Ảnh đã tải về | 0 trong dataset checkpoint (chỉ có JSON metadata) |

"2,3 triệu ảnh" là số metadata, chưa phải ảnh trên đĩa. Checkpoint mới nhất có 4,05 triệu bản ghi, còn 376 ô chứ không phải 600–700.

### Phân tích 4,05 triệu bản ghi theo luật của mode build

| Chỉ số | Giá trị |
|---|---|
| Panorama (bị loại do SKIP_PANO) | 2.136.127 (52,7%) |
| Ảnh perspective có sequence + heading | 1.917.773 |
| Số sequence / creator | 12.991 / 74 |
| Năm chụp | 96% trong 2023–2025 |
| Nhóm 20 m × 90° | 327.961 |
| Nhóm có ≥ 2 sequence (đủ điều kiện nhãn) | 170.839, chứa 1,59 triệu ảnh |
| …trong đó ≥ 2 ngày chụp khác nhau | 169.009 |
| …khoảng cách thời gian ≥ 6 tháng / ≥ 1 năm | 108.427 / 48.007 |
| …có ≥ 2 creator | 123.101 |
| Giới hạn 4 ảnh/nhóm, ≤ 2 ảnh/sequence | 619.245 ảnh |
| Ô 1 km có nhóm hợp lệ | 344 (10 ô đông nhất chỉ chiếm 14,9%) |

Phần lớn là lần chụp lặp thật, trải rộng theo thời gian và không gian, không phải cùng một hành trình bị tách sequence. Như vậy dữ liệu đủ lớn hơn nhiều lần mức cần cho fine-tune. Điểm yếu là dữ liệu tập trung vào ít nguồn: `sg_front_1` chiếm 50% ảnh perspective, `bemaps1` chiếm 17,5%. Đây chủ yếu là ảnh camera đội xe mapping.

### Pilot đã làm

- Tái lập MegaLoc và CliqueMining trên benchmark của paper, khớp số liệu đến 0,1 điểm.
- Pilot Mapillary 1.200 ảnh, bbox 3,5 × 3,7 km. Test có 45 query. Pretrained MegaLoc đạt R@1@25m = 97,8%. Không biến thể fine-tune nào (v0 SupCon, triplet, adapter v3 với 3 seed) vượt pretrained. v0 còn tụt 2,2 điểm.
- Kết luận: tập test pilot đã bão hòa, mỗi query bằng 2,2 điểm %, nên không đo được cải thiện. Đây là lý do thật sự cần dataset lớn.

## 2. Lần chạy gần nhất đã thất bại

Status `ERROR`. Phiên bản notebook hiện có COLLECT_ONLY=False. Khi đó `BBOX = PILOT_BBOX`, nên cell 2 dừng ở `assert list(state["bbox"]) == list(BBOX)`.

Nếu bỏ assert, notebook vẫn không cho ra dataset dùng được:

1. Cell 3 báo lỗi `BBOX/TILE_DEG khác lần thu trước`.
2. Nếu vượt qua được, `MAX_IMAGES=1800` nhỏ hơn 4 triệu nên vòng crawl bỏ qua. Cell 4 lọc về PILOT_BBOX, còn `MAX_DOWNLOAD=1200`. Kết quả chỉ là dựng lại đúng bộ pilot cũ.
3. Cell 2 `copytree` chép 3,77 GB JSON vào `/kaggle/working`, ăn vào giới hạn output 20 GB.

Mode build hiện tại là mode pilot, chưa phải mode build ở quy mô thành phố.

## 3. Cần sửa gì để build ở quy mô thành phố

| # | Vấn đề | Sửa |
|---|---|---|
| 1 | BBOX gắn với COLLECT_ONLY | Tách `CRAWL_BBOX` (giữ HCM v1 để khớp checkpoint) và `BUILD_BBOX`. Thêm cờ `SKIP_CRAWL=True` để bỏ cell 3. |
| 2 | Copy 3,77 GB vào working | Đọc `mapillary_api_records.json` thẳng từ `/kaggle/input`. Chỉ chuyển sang DataFrame các trường cần dùng, rồi lưu parquet. |
| 3 | `select_downloads` lặp `tmp.loc[tmp._group==gn]` cho từng nhóm | Độ phức tạp O(nhóm × N) ≈ 170k × 1,9M, không bao giờ chạy xong. Viết lại bằng `groupby` và lấy mẫu theo nhóm: K ảnh/nhóm, ≤ 2 ảnh/sequence, ưu tiên các sequence khác ngày. |
| 4 | Ngân sách ảnh | Không tải 1,59 triệu ảnh. Bắt đầu với khoảng 20–40k nhóm × 4 ảnh (80–160k ảnh) cho train, cộng tập val/test riêng. |
| 5 | Dung lượng | Thumbnail 1024 px lưu JPEG q93 tốn khoảng 150–250 KB/ảnh. MegaLoc train ở 322 × 322, nên resize cạnh dài về 640 px, q90 (khoảng 50 KB). 160k ảnh khi đó chiếm khoảng 8 GB và vừa output 20 GB. |
| 6 | Tải tuần tự 1 luồng | Dùng `ThreadPoolExecutor` 16–32 luồng cho CDN. Lưu checkpoint progress mỗi N ảnh. |
| 7 | Cell 6 sinh cặp O(n²) bằng `iloc` | Sau khi giới hạn ≤ 8 ảnh/nhóm thì chấp nhận được. Nên vector hóa bằng merge theo `place_id` để tránh chậm. |
| 8 | Cell 7 chia theo dải 1 trục | Ở quy mô thành phố, test sẽ dồn về một dải quận, làm lẫn hiệu ứng quận với hiệu ứng model. Nên chia theo khối 1–2 km gán ngẫu nhiên có seed vào train/val/test, buffer 100 m (ALLOW_PILOT_BUFFER_FALLBACK=False). |
| 9 | Positive/query trong cùng ngày | Với val/test, bắt buộc query và database khác ngày chụp. Thêm tập con khó: chênh ≥ 1 năm, khác creator. Có 48k nhóm chênh ≥ 1 năm cho việc này. |

## 4. Notebook fine-tune cũng phải sửa

- Cell 8 của `megaloc-fine-tune` đọc `train_split.csv` rồi chia lại ngẫu nhiên theo place_id, bỏ qua `val_database.csv`/`val_queries.csv`. Các ô 20 m liền kề trên cùng con phố rơi vào cả train lẫn val, gây leakage. Phải đọc trực tiếp các file split không gian (bản v3 local đã làm việc này).
- Batch 2 place × 2 ảnh = 4, 300 bước: quá nhỏ cho contrastive learning. Backbone đóng băng chạy `no_grad` nên trên T4 có thể dùng 32 place × 4 ảnh. Nên dùng Multi-Similarity loss với miner, giống GSV-Cities/MegaLoc.
- Đánh giá theo GPS 25 m (đã có trong `scripts/evaluate_vpr.py`/v3), có bootstrap CI. Thêm Pitts30k/Tokyo 24/7 để kiểm tra fine-tune không làm quên kiến thức cũ.

## 5. Có nên dừng crawl không

Nên chuyển sang build ngay trên snapshot hiện tại, vì metadata đã thừa cho fine-tune. Nút thắt là tải ảnh và train, không phải số bản ghi.

376 ô còn lại thưa hơn hẳn khu trung tâm. Mật độ partial giảm từ khoảng 1.000/cột xuống 40–390/cột ở lon ≥ 106,738. Ước tính còn khoảng 15–25k request, tức dưới một lượt chạy (giới hạn 50k). Nếu muốn ROI trọn vẹn, chạy lượt crawl cuối song song như một version khác của notebook. Build vẫn dùng snapshot cố định. Nếu không chạy, ghi rõ ROI thực tế là lon < 106,75 và coi Thủ Đức là vùng chưa có dữ liệu.

## 6. Đánh giá mức độ dự án

| Tiêu chí | Hiện tại | Nếu build quy mô thành phố đúng cách |
|---|---|---|
| Tái lập | Rất tốt (khớp paper) | Như cũ |
| Dữ liệu | Pilot 1.200 ảnh, test 45 query | Benchmark HCM khoảng 100k+ ảnh, nhãn từ lần chụp lặp khác ngày, split không gian. Đây là đóng góp mới. |
| Thực nghiệm | Bão hòa, không kết luận được | Có thể đo khác biệt khoảng 1 điểm % với CI, phân tích theo thời gian/quận/creator |
| Rủi ro | Nhỏ | Fine-tune có thể không thắng pretrained. MegaLoc đã học MSLS (Mapillary). Nhãn là pseudo-label, cần audit 30–50 cặp. |

Hiện tại dự án ở mức đồ án môn học khá đến tốt: tái lập chuẩn và pipeline cẩn thận chống leakage, nhưng phần HCM chưa ra kết luận.

Nếu build quy mô thành phố và đánh giá đúng, dự án lên mức đồ án tốt đến xuất sắc. Có thể viết thành bài hội nghị trong nước hoặc workshop sinh viên (ví dụ RIVF, SoICT, KSE). Kể cả khi fine-tune không giúp, kết quả "MegaLoc pretrained đã tổng quát tốt cho đô thị Việt Nam; khoảng cách chỉ xuất hiện ở tập con chênh thời gian X năm" vẫn là kết quả có giá trị nhờ benchmark mới.

Yếu tố quyết định là tập test lớn, khó và đa dạng, quan trọng hơn kích thước tập train.

## 6b. Cập nhật 11/12: notebook đã sửa

Bản mới nằm tại `notebooks/01_dataset_building/mapillary/kaggle_hcm_vpr_dataset/hcm-vpr-dataset.ipynb`, kèm `kernel-metadata.json` để push và bản gốc `.ORIGINAL.ipynb.bak`. Notebook đã chạy thử end-to-end trên máy với toàn bộ 4,05 triệu bản ghi và ngân sách nhỏ (770 ảnh), QA PASS.

- Đọc 4,05M bản ghi và lọc còn 1,92M ảnh hợp lệ. Có 168.683 place đạt ≥ 2 sequence và ≥ 2 ngày. Sau vùng đệm còn train 114.545, val 13.192, test 19.221 place, bị loại 21.725.
- Ảnh lưu ở 640 px có kích thước trung bình khoảng 60 KB. Kế hoạch mặc định khoảng 136k ảnh, tức khoảng 8 GB.
- Khoảng 20% query test là ảnh ban đêm (`mean_luma < 50`). Đây là nguồn domain gap rõ nhất, nên báo cáo riêng.
- Với giao thức temporal (ngày cắt khoảng tháng 2/2025), rất ít query có mọi positive cách ≥ 1 năm. Phân tích qua thời gian nên dùng `max_day_gap >= 365`.

## 6c. Notebook fine-tune mới

Bản mới nằm tại `notebooks/04_finetuning/kaggle_megaloc_fine_tune/megaloc-fine-tune.ipynb`. `kernel-metadata.json` lấy input là output của `hcm-vpr-dataset`. Bản cũ lưu ở `megaloc-fine-tune.ORIGINAL.ipynb.bak`.

- Đọc thẳng split v2 và không chia lại. Notebook kiểm tra rò rỉ trước khi dùng GPU.
- Loss Multi-Similarity + miner, batch 32 place × 4 ảnh (tự giảm nếu OOM). Mở khóa 2 block cuối DINOv2 cùng aggregator, có warmup và cosine.
- Đánh giá theo GPS 10/25/50 m và same-place, có tập con night và gap ≥ 365 ngày. Checkpoint chọn theo val R@1@25m; pretrained được tính là epoch 0. Test chạy một lần ở cuối, kèm CI95 paired bootstrap.
- Smoke test CPU trên bộ build nhỏ (60 query test) chạy hết toàn bộ notebook. Ở mẫu nhỏ này pretrained đạt R@1@25m khoảng 83%, thấp hơn nhiều so với 97,8% ở pilot. Mẫu quá nhỏ để kết luận, nhưng gợi ý benchmark mới khó hơn đủ để đo được cải thiện.

## 7. Thứ tự việc tiếp theo

1. Sửa mode build theo mục 3: tách bbox, bỏ crawl, đọc input trực tiếp, chọn mẫu bằng groupby, tải đa luồng, resize 640 px.
2. Chạy build ở quy mô nhỏ trước (khoảng 5k nhóm) để kiểm thời gian, dung lượng và audit 30–50 cặp positive bằng mắt.
3. Dựng test cố định: khối địa lý held-out, khoảng 2–3k query khác ngày với database, kèm tập con ≥ 1 năm.
4. Đánh giá pretrained MegaLoc trên test mới trước khi train. Nếu R@1 ≥ 97% thì cần tập con khó hơn, chưa cần train.
5. Mở rộng train lên 80–160k ảnh, sửa notebook fine-tune theo mục 4 và chạy 3 seed.
6. (Song song, tùy chọn) Chạy lượt crawl cuối cho dải Thủ Đức.
7. Ghi attribution CC BY-SA 4.0 (creator, image_id) khi công bố dataset.
