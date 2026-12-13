# Quy trình tái lập

## Dữ liệu

Các notebook hiện đọc dataset HCM Street View từ Kaggle (`manhtruong921/hcm-streetviewdata`, version 1) hoặc từ thư mục Kaggle/Colab đã gắn vào runtime. Xem [data/README.md](../data/README.md) để biết cách bố trí dữ liệu. Không có ảnh gốc trong workspace này.

## Các notebook

| Mục đích | Notebook | Ghi chú |
|---|---|---|
| Kiểm tra dataset | `notebooks/00_data_audit/check_hcm_dataset.ipynb` | Đọc CSV, ảnh, nhãn place và tách train/test; có bước kiểm tra nhãn bằng MegaLoc. |
| Dựng dữ liệu Mapillary | `notebooks/01_dataset_building/mapillary/mapillary_hcm_vpr_dataset_builder.ipynb` | Bộ dựng Mapillary riêng, có lưu trạng thái crawl và audit nhãn/split. |
| Dựng dữ liệu đa nguồn | `notebooks/01_dataset_building/multi_source/hcm_streetview_megaloc_kaggle.ipynb` | Phiên bản Kaggle; gồm Mapillary, KartaView, video tùy chọn, xuất GSV-Cities/test và baseline. |
| Dựng dữ liệu đa nguồn | `notebooks/01_dataset_building/multi_source/hcm_streetview_megaloc_colab.ipynb` | Phiên bản Colab của pipeline đa nguồn. |
| Tái lập benchmark | `notebooks/02_baselines/paper_reproduction/kaggle_megaloc_cliquemining.ipynb` | Chạy MegaLoc và CliqueMining, ghi kết quả Recall để so với bảng trong bài báo. |
| Đánh giá HCM | `notebooks/03_hcm_evaluation/megaloc-baseline.ipynb` | Chạy baseline trên dataset HCM đã phát hành. |
| Fine-tune | `notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb` | Fine-tune có giám sát theo `place_id`, đánh giá pretrained và checkpoint tốt nhất. |

## Kết quả và log

Các notebook ghi tệp vào đường dẫn của runtime, chẳng hạn `/kaggle/working`, `/content/data_hcm` hoặc Google Drive. Tải kết quả cần lưu lâu dài về `outputs/`; không đưa ảnh dataset/cache lớn vào đây. Log hiện có trong `logs/dataset_audit/log_check.txt` là bản ghi kiểm tra trước đó, không tự cập nhật khi chạy notebook mới.
