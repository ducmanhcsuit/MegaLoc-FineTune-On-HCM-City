# Benchmark AnyLoc, CliqueMining và MegaLoc trên HCM-VPR

Tài liệu này so sánh ba phương pháp VPR trên bộ HCM-VPR v2, ở hai chế độ: dùng nguyên trọng số công bố (zero-shot) và sau khi thích nghi trên phần train của TP.HCM. Mọi số liệu do cùng một mã chấm tạo ra, trên cùng ảnh, cùng tiền xử lý và cùng quy tắc nhãn.

## Bảng benchmark

Test: 2.999 query, 6.146 ảnh database. Ảnh đúng nếu cách query ≤ 25 m và thuộc lượt chụp khác. Đơn vị %, trừ cột sai số. Val R@1 là chỉ số dùng để chọn checkpoint và vocabulary.

| Phương pháp | Thích nghi trên HCM | Dim | Val R@1 | Test R@1 | Test R@5 | Test R@10 | Sai số trung vị top-1 (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| AnyLoc | Zero-shot, vocab `urban` công bố | 49.152 | 25,4 | 26,5 | 39,2 | 44,4 | 730 |
| AnyLoc | Vocab VLAD từ ảnh train HCM | 49.152 | 20,9 | 22,9 | 33,3 | 38,4 | 2.045 |
| AnyLoc | Vocab VLAD từ ảnh database của bản đồ (không nhãn) | 49.152 | 21,9 | 21,7 | 32,1 | 36,6 | 2.260 |
| CliqueMining | Zero-shot, checkpoint công bố | 8.448 | 58,0 | 62,2 | 73,4 | 77,5 | 13,3 |
| CliqueMining | Fine-tune HCM, công thức CliqueMining | 8.448 | 64,9 | **69,1** | **82,7** | **86,6** | 11,6 |
| MegaLoc | Zero-shot, trọng số công bố | 8.448 | 55,6 | 60,1 | 71,6 | 75,7 | 13,8 |
| MegaLoc | Fine-tune HCM v19 (Kaggle) | 8.448 | 55,8 | 59,9 | 71,5 | 75,5 | 14,0 |
| MegaLoc | Fine-tune HCM, công thức CliqueMining | 8.448 | **65,1** | 68,4 | 82,5 | 86,5 | **11,5** |

R@1 test theo từng nhóm query:

| Phương pháp | Thích nghi | Lệch hướng < 30° (n = 2.627) | Lệch hướng 30–90° (n = 372) | Ban ngày (n = 2.395) | Ban đêm (n = 604) | Cách DB ≥ 1 năm (n = 326) |
|---|---|---:|---:|---:|---:|---:|
| AnyLoc | Zero-shot `urban` | 28,9 | 9,9 | 28,5 | 18,9 | 20,2 |
| CliqueMining | Zero-shot | 66,4 | 32,3 | 66,3 | 45,5 | 52,1 |
| CliqueMining | Fine-tune HCM | 72,9 | 41,9 | 71,5 | 59,3 | 60,4 |
| MegaLoc | Zero-shot | 64,2 | 31,5 | 64,4 | 43,2 | 52,5 |
| MegaLoc | Fine-tune HCM | 72,1 | 42,2 | 71,0 | 58,1 | 62,9 |

Nhóm lệch hướng tính theo góc nhỏ nhất giữa query và các ảnh đúng trong 25 m. Test không có query nào chỉ có ảnh đúng lệch ≥ 90° hoặc không có ảnh đúng trong 25 m, do cách dựng bộ dữ liệu. Ban đêm là query có độ sáng trung bình `mean_luma` < 50. Các dòng AnyLoc còn lại, R@1 ở 10 m và 50 m có trong [outputs/hcm_benchmark/benchmark_tables.md](../outputs/hcm_benchmark/benchmark_tables.md).

Chênh lệch ghép cặp trên cùng 2.999 query test, khoảng tin cậy 95% bootstrap theo 25 khối địa lý:

| So sánh | Δ R@1 (điểm %) | KTC 95% | Query đúng thêm / sai thêm |
|---|---:|---:|---:|
| CliqueMining fine-tune − CliqueMining zero-shot | +6,9 | [+5,0; +8,8] | 326 / 119 |
| MegaLoc fine-tune − MegaLoc zero-shot | +8,3 | [+6,5; +10,3] | 358 / 110 |
| MegaLoc v19 (Kaggle) − MegaLoc zero-shot | −0,2 | [−0,8; +0,3] | 38 / 45 |
| AnyLoc vocab train HCM − AnyLoc `urban` | −3,7 | [−5,0; −2,3] | 112 / 222 |
| AnyLoc vocab database − AnyLoc `urban` | −4,8 | [−6,2; −3,5] | 102 / 247 |
| CliqueMining zero-shot − MegaLoc zero-shot | +2,0 | [+0,8; +3,3] | 221 / 160 |
| CliqueMining fine-tune − MegaLoc fine-tune | +0,7 | [−0,5; +1,6] | 152 / 132 |

## Nhận xét

**Fine-tune theo công thức CliqueMining cải thiện rõ cả hai mô hình DINOv2-B + SALAD.** R@1 test tăng 6,9 điểm với CliqueMining và 8,3 điểm với MegaLoc, cả hai khoảng tin cậy đều nằm trên 0. R@10 tăng khoảng 9–11 điểm, lên 86,5–86,6%. Sai số trung vị top-1 giảm từ khoảng 13,5 m xuống 11,5 m.

**Lợi ích lớn nhất nằm ở các query khó.** Với query ban đêm, R@1 tăng 13,8 điểm (CliqueMining) và 14,9 điểm (MegaLoc). Với query lệch hướng 30–90° so với ảnh đúng, R@1 tăng 9,6 và 10,7 điểm. Ở nhóm ban ngày và nhóm lệch dưới 30°, mức tăng khoảng 5–8 điểm.

**Sau fine-tune, CliqueMining và MegaLoc ngang nhau trên HCM.** Chênh lệch 0,7 điểm R@1 có khoảng tin cậy chứa 0. Ở chế độ zero-shot, CliqueMining hơn MegaLoc 2,0 điểm [+0,8; +3,3], dù MegaLoc dẫn trước trên phần lớn benchmark công khai (ví dụ Baidu: 87,7 so với 72,9 R@1). Bộ HCM là ảnh Mapillary góc nhìn phía trước, gần miền MSLS mà CliqueMining dùng để khai thác clique. Đây là giả thuyết, chưa được kiểm chứng riêng.

**Checkpoint MegaLoc v19 trên Kaggle gần như không đổi so với bản gốc** (−0,2 điểm). Bản v19 chỉ train aggregator với lr 1e-6 và phạt lệch khỏi descriptor gốc, nên mô hình gần như giữ nguyên. Công thức mới train thêm 4 block cuối của backbone với lr 1e-5 và dùng batch khai thác clique.

**AnyLoc kém xa hai phương pháp có huấn luyện VPR.** R@1 test chỉ 26,5%, thấp hơn MegaLoc 33,6 điểm [31,0; 36,1]. Sai số trung vị top-1 lên tới 730 m, tức hơn một nửa số query có ảnh hạng 1 nằm sai khu vực. Cả hai cách thích nghi bằng vocabulary HCM đều làm kết quả giảm 3,7–4,8 điểm. Trên val, vocabulary `urban` vẫn tốt nhất, nên theo quy tắc chọn bằng val, AnyLoc thích nghi trên HCM vẫn dùng vocabulary `urban`. Nguyên nhân chưa được phân tích. Hai khả năng cần kiểm tra là ảnh bị resize vuông 322 × 322 (demo AnyLoc giữ tỉ lệ ảnh gốc) và vocabulary HCM được dựng từ ít ảnh, lấy mẫu patch.

## Giới hạn

- Mỗi cấu hình fine-tune chỉ chạy một seed (42) với một learning rate (1e-5). Chưa ước lượng được độ dao động giữa các lần chạy. Lần chạy CliqueMining đầu tiên (bị dừng do lỗi bộ nhớ ở epoch 2) cho val R@1 epoch 1 là 62,7%, lần chạy chính cho 62,9%.
- Ngân sách là 3 epoch. Val R@1 của CliqueMining vẫn tăng ở epoch 3 (62,9 → 63,9 → 64,9), nên mô hình có thể chưa hội tụ. MegaLoc đạt 65,1% ở cả epoch 2 và 3; quy tắc chọn lấy epoch đầu tiên đạt giá trị cao nhất (epoch 2).
- Nhãn đúng dựa trên GPS của Mapillary, chưa được kiểm tra bằng mắt.
- Tập test thiếu nhóm query lệch hướng ≥ 90°, nên bảng này chưa trả lời được câu hỏi về góc nhìn ngược chiều.
- AnyLoc chạy ViT-G ở fp16 và lưu descriptor ở fp16 do giới hạn 8 GB VRAM và 15 GB RAM.

## Thiết lập

### Dữ liệu và cách chấm

| Thành phần | Giá trị |
|---|---|
| Bộ dữ liệu | `mapillary_hcm_vpr_v2` (Kaggle `manhtruong921/hcm-vpr-dts`). Train 108.539 ảnh / 29.996 place; val 1.000 query / 2.141 DB; test 2.999 query / 6.146 DB |
| Tách tập | Khối địa lý 1,5 km, các tập cách nhau ≥ 240 m. Query val/test không chụp cùng ngày với DB |
| Ảnh đúng | Ảnh DB cách query ≤ 25 m theo UTM (thêm 10 m và 50 m để phân tích độ nhạy) |
| Ứng viên | Loại ảnh DB cùng `sequence_id` với query trước khi xếp hạng |
| Chỉ số | Recall@1/5/10, sai số vị trí top-1, R@1 theo nhóm lệch hướng, ngày/đêm (`mean_luma` < 50) và khoảng cách thời gian ≥ 1 năm |
| Mã chấm | [scripts/evaluate_vpr.py](../scripts/evaluate_vpr.py), dùng chung cho mọi mô hình |
| Tiền xử lý | Resize 322 × 322 (bicubic), chuẩn hóa ImageNet, giống giao thức bài báo MegaLoc |
| Chọn checkpoint | Chỉ dựa trên R@1 (25 m) của val. Tập test chỉ chạy một lần với checkpoint đã chọn |
| Khoảng tin cậy | Bootstrap ghép cặp theo khối địa lý 1,5 km (5.000 lần), vì các query trong cùng khối không độc lập |

### Ba phương pháp và cách tái lập

| Phương pháp | Mô hình | Nguồn mã và trọng số |
|---|---|---|
| **MegaLoc** | DINOv2-B/14 + aggregator kiểu SALAD, descriptor 8.448 chiều | `gmberton/MegaLoc` commit `5fe0dd6`, trọng số Hugging Face `gberton/MegaLoc` revision `a0f3472` (giống demo) |
| **CliqueMining** | Kiến trúc SALAD (DINOv2-B/14, 64 cụm × 128 + token 256 = 8.448 chiều), trọng số CliqueMining | `serizba/salad` commit `6aede13` + `cliquemining.ckpt` (Google Drive của tác giả), nạp giống `VPR-methods-evaluation` |
| **AnyLoc** | AnyLoc-VLAD-DINOv2: ViT-G/14, lớp 31, facet value, VLAD cứng 32 cụm, 49.152 chiều | `AnyLoc/DINO` commit `eea7d4c`, vocabulary `urban` công bố. Chạy ViT-G ở fp16, VLAD ở fp32 |

Kết quả tái lập trên benchmark công khai đã có trong [ket_qua_thuc_nghiem.md](ket_qua_thuc_nghiem.md) (MegaLoc và CliqueMining khớp 19/20 chỉ số Bảng 1 của bài báo MegaLoc) và trong gói CS431 (AnyLoc vocabulary `structured` trên Baidu, Eynsham, Pitts250k, Tokyo 24/7, lệch tối đa 0,8 điểm R@1 so với bài báo). Benchmark này dùng lại đúng cách nạp mô hình đó.

### Thích nghi trên HCM

**CliqueMining và MegaLoc: fine-tune theo công thức CliqueMining.** Hai mô hình cùng kiến trúc DINOv2-B + SALAD nên dùng chung một công thức, lấy từ mã huấn luyện chính thức `serizba/cliquemining`:

| Thành phần | Mã chính thức | Bản HCM |
|---|---|---|
| Khởi tạo | DINOv2 | Trọng số công bố của từng mô hình |
| Phần được train | 4 block cuối DINOv2, norm, aggregator | Giữ nguyên |
| Loss | MultiSimilarity (α = 1, β = 50, base = 0) + miner ε = 0,1, tính riêng mỗi nhánh rồi cộng | Giữ nguyên. Thêm: bỏ cặp âm cách nhau < 25 m, vì các place kề nhau ở HCM có thể cùng cảnh |
| Batch | 30 place GSV-Cities + 30 clique MSLS, 4 ảnh/place | 16 place ngẫu nhiên + 16 place khai thác clique, tối đa 4 ảnh/place (place HCM có 2–4 ảnh) |
| Khai thác clique | Chọn place hạt giống, rút place khác với trọng số max(d) − d theo khoảng cách descriptor, bỏ ảnh trong 25 m | Giống vậy. Descriptor đại diện của 29.996 place được tính lại ở 322 px trước mỗi epoch |
| Tăng cường | RandAugment(3), ảnh 224 px | Giữ nguyên |
| Tối ưu | AdamW, lr 6e-5, wd 9,5e-9, giảm tuyến tính về 0,2×, fp16 | lr 1e-5 vì xuất phát từ mô hình đã huấn luyện; còn lại giữ nguyên |
| Ngân sách | 4 epoch | 3 epoch × 500 bước (khoảng 1,5 lượt qua tập train); checkpointing 4 block để vừa 8 GB VRAM |

Hàng **MegaLoc v19** là checkpoint fine-tune trước đó trên Kaggle (chỉ train aggregator, SupCon + distillation, lr 1e-6), được chấm lại bằng cùng mã chấm để so sánh.

**AnyLoc: vocabulary VLAD của HCM.** AnyLoc không có trọng số huấn luyện. Cách thích nghi miền mà bài báo AnyLoc dùng là dựng vocabulary (tâm cụm VLAD) từ ảnh của miền đó. Bản HCM chạy đúng pipeline đó (ViT-G/14 lớp 31 facet value, k-means cosine 32 cụm bằng `fast_pytorch_kmeans`) trên 3.000 ảnh train, mỗi ảnh lấy từ một place ngẫu nhiên, 128 patch ngẫu nhiên mỗi ảnh (384.000 descriptor). Mã gốc dùng mọi patch của toàn bộ database; bản này lấy mẫu để vừa VRAM.

Biến thể thứ hai là vocabulary theo bản đồ, giống các vocabulary riêng cho từng bộ dữ liệu trong mã AnyLoc: k-means trên mọi ảnh database của chính tập đang chấm (2.141 ảnh cho val, 6.146 ảnh cho test), 64 patch ngẫu nhiên mỗi ảnh. Cách này không dùng nhãn hay ảnh query.

## Tái lập

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-benchmark.txt --torch-backend=auto
bash scripts/hcm_benchmark/run_all.sh     # Git Bash, từ thư mục gốc repo
```

Script cần `data/_kaggle_download/hcm-vpr-dts.zip` (ảnh train được đọc thẳng từ zip, không cần giải nén), ảnh val/test trong `data/mapillary_hcm_vpr_v2/images` và `outputs/cliqueminine_checkpoint.zip`. Bước nào đã có đầu ra sẽ được bỏ qua, nên có thể chạy lại sau khi bị ngắt.

| Tệp | Nội dung |
|---|---|
| [scripts/hcm_benchmark/common.py](../scripts/hcm_benchmark/common.py) | Đọc ảnh, nạp ba mô hình, trích descriptor |
| [scripts/hcm_benchmark/extract.py](../scripts/hcm_benchmark/extract.py) | Trích descriptor val/test của một mô hình rồi gọi mã chấm |
| [scripts/hcm_benchmark/finetune.py](../scripts/hcm_benchmark/finetune.py) | Fine-tune theo công thức CliqueMining |
| [scripts/hcm_benchmark/anyloc_vocab.py](../scripts/hcm_benchmark/anyloc_vocab.py) | Dựng vocabulary VLAD từ ảnh train HCM |
| [scripts/hcm_benchmark/make_table.py](../scripts/hcm_benchmark/make_table.py) | Gộp kết quả thành bảng, tính bootstrap |
| `outputs/hcm_benchmark/` | Descriptor, kết quả từng query (`eval/<run>/test/query_metrics.csv`), lịch sử huấn luyện, checkpoint, `benchmark_table.csv` |

Máy chạy: RTX 5050 Laptop 8 GB, 15 GB RAM, PyTorch 2.14.1 + CUDA 13.0.
