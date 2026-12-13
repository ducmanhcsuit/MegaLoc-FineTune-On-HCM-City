# Kết quả thực nghiệm VPR

Written for: chủ dự án.

## Bảng 1: Recall@N trên các bộ của paper (%)

Cấu hình: resize 322×322, ngưỡng đúng 25 m. Số trong ngoặc là giá trị paper.

| Dataset | MegaLoc R@1 | MegaLoc R@10 | CliqueMining R@1 | CliqueMining R@10 |
|---|---|---|---|---|
| Pitts30k | 94.1 (94.1) | 98.2 (98.2) | 92.6 (92.6) | 97.8 (97.8) |
| Tokyo 24/7 | 96.5 (96.5) | 99.7 (99.4) | 96.8 (96.8) | 97.8 (97.8) |
| Pitts250k | 96.4 (96.4) | 99.3 (99.3) | 95.3 (95.3) | 99.2 (99.2) |
| Baidu | 87.7 (87.7) | 98.0 (98.0) | 72.9 (72.9) | 92.7 (92.7) |
| Eynsham | 92.6 (92.6) | 96.8 (96.8) | 91.9 (91.9) | 96.2 (96.2) |

Các bộ khác (SPED, AmsterTime, St Lucia, Nordland, SVOX) không có trong paper. Số liệu nằm trong [cliquemining_results/results.csv](cliquemining_results/results.csv) và [megaloc_results/results.csv](megaloc_results/results.csv).

## Bảng 2: Revisited Oxford 5k và Paris 6k, mAP (%)

Mỗi cell là kết quả của chúng tôi, số trong ngoặc là giá trị paper (Table 3, arXiv 2502.17237). Thứ tự E / M / H.

| Phương pháp | R-Oxford E | M | H | R-Paris E | M | H |
|---|---|---|---|---|---|---|
| MegaLoc | 91.0 (91.0) | 78.9 (79.0) | 62.0 (62.1) | 95.3 (95.3) | 89.7 (89.6) | 77.1 (77.1) |
| CliqueMining | 55.4 (52.2) | 42.5 (41.0) | 22.1 (22.1) | 70.9 (71.8) | 59.9 (60.5) | 40.8 (41.2) |
| Salad | 55.2 (55.2) | 43.6 (42.3) | 23.1 (21.4) | 75.9 (76.6) | 66.7 (66.2) | 45.3 (44.8) |
| AnyLoc | 69.3 (64.2) | 49.9 (45.5) | 23.2 (18.9) | 83.5 (82.8)¹ | 69.5 (68.5)¹ | 48.9 (48.8)¹ |
| CricaVPR | 48.3 (57.0) | 35.2 (39.2) | 13.8 (15.3) | 81.5 (80.0) | 69.8 (68.9) | 49.0 (48.9) |
| MixVPR | 41.3 (38.2) | 30.5 (28.4) | 14.3 (10.8) | 66.5 (61.9) | 50.4 (48.3) | 26.9 (25.0) |
| EigenPlaces | 44.7 (29.4) | 32.1 (22.9) | 16.2 (11.8) | 65.7 (60.9) | 50.9 (47.3) | 27.6 (23.6) |
| CosPlace | 42.9 (32.1) | 30.5 (23.4) | 12.8 (10.3) | 60.3 (57.6) | 48.0 (45.0) | 25.3 (22.3) |
| NetVLAD | 22.2 (24.1) | 16.1 (16.1) | 4.7 (4.7) | 64.9 (61.2) | 49.1 (46.3) | 24.8 (22.0) |
| AP-GeM | không chạy được | | | không chạy được | | |

¹ AnyLoc R-Paris chạy ở fp16 vì mô hình ViT-G không vừa 4 GB VRAM ở fp32. Các phương pháp khác và AnyLoc R-Oxford chạy ở fp32.

AP-GeM không chạy được vì cả hai link trọng số trong repo gốc đều hỏng.
