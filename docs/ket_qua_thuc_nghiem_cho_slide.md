# Kết quả benchmark MegaLoc cho slide báo cáo

Số liệu thực nghiệm do thành viên nhóm cung cấp. Các giá trị trong ngoặc lấy từ bài báo MegaLoc của Berton và Masone, bản arXiv v3. [Bản ghi của nhóm](ket_qua_thuc_nghiem.md) · [Bài báo MegaLoc](https://arxiv.org/html/2502.17237v3)

## Nội dung đề xuất cho báo cáo

### MegaLoc và CliqueMining tái lập sát số công bố trên năm bộ VPR

**Nội dung trên slide.** Kết quả của nhóm trùng **19/20** chỉ số đối chiếu. Trên Tokyo 24/7, R@10 của MegaLoc đạt **99,7%**, cao hơn bài báo 0,3 điểm phần trăm. Chênh lệch R@1 lớn nhất nằm ở Baidu, nơi MegaLoc đạt **87,7%** và CliqueMining đạt **72,9%**.

**Bố trí.** Đặt bảng VPR sau slide 6 «Kết quả tái lập», vốn trình bày AnyLoc và SALAD, rồi chuyển sang phần fine-tune HCM ở slide 7 hiện tại. Chú thích bảng ghi rõ R@1/R@10, ảnh 322 × 322 và ngưỡng GPS 25 m. [Báo cáo 15 slide](../Bao_cao_MegaLoc_HCM_15_slides.pptx) · [Bảng 1 của bài báo](https://arxiv.org/html/2502.17237v3#S3.T1)

### MegaLoc đạt mAP cao nhất trên Oxford và Paris trong các mô hình đã chạy

**Nội dung trên slide phụ lục.** MegaLoc dẫn đầu cả sáu cột mAP trong kết quả của nhóm. Ở giao thức Hard, mô hình đạt **62,0%** trên R-Oxford5k và **77,1%** trên R-Paris6k. Cả sáu chỉ số của MegaLoc lệch tối đa 0,1 điểm phần trăm so với bài báo. [Bảng 3 của bài báo](https://arxiv.org/html/2502.17237v3#S3.T3)

## Bảng số liệu VPR

Nhóm resize ảnh về **322 × 322** và chấm đúng trong **25 m**. Đơn vị là %. Mỗi ô ghi giá trị nhóm chạy, sau đó là giá trị arXiv v3 trong ngoặc. [Số liệu nhóm](ket_qua_thuc_nghiem.md) · [Bảng 1 của bài báo](https://arxiv.org/html/2502.17237v3#S3.T1)

| Bộ dữ liệu | MegaLoc R@1 | MegaLoc R@10 | CliqueMining R@1 | CliqueMining R@10 |
|---|---:|---:|---:|---:|
| Pitts30k | 94.1 (94.1) | 98.2 (98.2) | 92.6 (92.6) | 97.8 (97.8) |
| Tokyo 24/7 | 96.5 (96.5) | 99.7 (99.4) | 96.8 (96.8) | 97.8 (97.8) |
| Pitts250k | 96.4 (96.4) | 99.3 (99.3) | 95.3 (95.3) | 99.2 (99.2) |
| Baidu | 87.7 (87.7) | 98.0 (98.0) | 72.9 (72.9) | 92.7 (92.7) |
| Eynsham | 92.6 (92.6) | 96.8 (96.8) | 91.9 (91.9) | 96.2 (96.2) |

**Đối chiếu phiên bản bài báo.** Ô CliqueMining R@10 trên Baidu là **92,7% trong arXiv v3** và **94,7% trong bản CVPRW**. Con số 19/20 ở trên dùng arXiv v3 theo bản ghi nhóm. [arXiv v3](https://arxiv.org/html/2502.17237v3#S3.T1) · [CVPRW, Bảng 1](https://openaccess.thecvf.com/content/CVPR2025W/IMW/papers/Berton_MegaLoc_One_Retrieval_to_Place_Them_All_CVPRW_2025_paper.pdf#page=4)

## Bảng số liệu truy xuất địa danh

Đơn vị mAP (%), theo thứ tự Easy / Medium / Hard. Mỗi ô ghi giá trị nhóm chạy, sau đó là giá trị arXiv v3 trong ngoặc. [Số liệu nhóm](ket_qua_thuc_nghiem.md) · [Bảng 3 của bài báo](https://arxiv.org/html/2502.17237v3#S3.T3)

| Phương pháp | R-Oxford E | R-Oxford M | R-Oxford H | R-Paris E | R-Paris M | R-Paris H |
|---|---:|---:|---:|---:|---:|---:|
| MegaLoc | 91.0 (91.0) | 78.9 (79.0) | 62.0 (62.1) | 95.3 (95.3) | 89.7 (89.6) | 77.1 (77.1) |
| CliqueMining | 55.4 (52.2) | 42.5 (41.0) | 22.1 (22.1) | 70.9 (71.8) | 59.9 (60.5) | 40.8 (41.2) |
| SALAD | 55.2 (55.2) | 43.6 (42.3) | 23.1 (21.4) | 75.9 (76.6) | 66.7 (66.2) | 45.3 (44.8) |
| AnyLoc | 69.3 (64.2) | 49.9 (45.5) | 23.2 (18.9) | 83.5 (82.8)¹ | 69.5 (68.5)¹ | 48.9 (48.8)¹ |
| CricaVPR | 48.3 (57.0) | 35.2 (39.2) | 13.8 (15.3) | 81.5 (80.0) | 69.8 (68.9) | 49.0 (48.9) |
| MixVPR | 41.3 (38.2) | 30.5 (28.4) | 14.3 (10.8) | 66.5 (61.9) | 50.4 (48.3) | 26.9 (25.0) |
| EigenPlaces | 44.7 (29.4) | 32.1 (22.9) | 16.2 (11.8) | 65.7 (60.9) | 50.9 (47.3) | 27.6 (23.6) |
| CosPlace | 42.9 (32.1) | 30.5 (23.4) | 12.8 (10.3) | 60.3 (57.6) | 48.0 (45.0) | 25.3 (22.3) |
| NetVLAD | 22.2 (24.1) | 16.1 (16.1) | 4.7 (4.7) | 64.9 (61.2) | 49.1 (46.3) | 24.8 (22.0) |
| AP-GeM | — | — | — | — | — | — |

¹ Nhóm chạy AnyLoc R-Paris ở FP16 vì ViT-G vượt 4 GB VRAM khi dùng FP32. AnyLoc R-Oxford và các lượt chạy còn lại trong bảng dùng FP32. Với AP-GeM, nhóm báo hai link trọng số gốc bị lỗi nên chưa có mAP thực nghiệm. [Ghi chú lượt chạy của nhóm](ket_qua_thuc_nghiem.md)

Mức lệch của các đối chứng có thể lớn hơn MegaLoc. Ví dụ, EigenPlaces trên R-Oxford Easy đạt 44,7% trong lượt chạy nhóm và 29,4% trong bài báo, chênh 15,3 điểm phần trăm. Nguyên nhân chênh lệch chưa được xác định từ tài liệu hiện có. [Bản ghi của nhóm](ket_qua_thuc_nghiem.md) · [Bảng 3 của bài báo](https://arxiv.org/html/2502.17237v3#S3.T3)

## Hồ sơ đối chiếu

- **MegaLoc và CliqueMining.** Bản ghi của nhóm là nguồn cho các số thực nghiệm trong hai bảng. Các CSV `cliquemining_results/results.csv` và `megaloc_results/results.csv` được dẫn cho SPED, AmsterTime, St Lucia, Nordland và SVOX hiện chưa có trong workspace. [Bản ghi của nhóm](ket_qua_thuc_nghiem.md)
- **AnyLoc và SALAD trên VPR.** Slide 6 dùng lượt chạy có bảng đối chiếu `RESULTS_TABLE1.md` và log `reproduced_logs/` trong gói CS431. Các log này ghi Recall của AnyLoc và SALAD. [Gói CS431 VPR](../CS431_VPR_Vietnam_Package.zip)
- **Fine-tune HCM.** Slide 7 ghi kết quả validation theo `place_id`, slide 11 ghi test pilot theo GPS 25 m. Hai slide này cung cấp bối cảnh cho phần HCM sau khi trình bày benchmark công khai. [Báo cáo 15 slide](../Bao_cao_MegaLoc_HCM_15_slides.pptx)
