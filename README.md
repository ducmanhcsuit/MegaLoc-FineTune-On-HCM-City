# MegaLoc trên HCM Street View

Dự án tập hợp notebook để đánh giá MegaLoc trên HCM Street View. Workspace có bản Mapillary pilot và checkpoint fine-tuned HCM để chạy demo Streamlit cục bộ.

## Demo Streamlit

Chạy từ thư mục gốc bằng PowerShell với `uv` và Python 3.12.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-demo.txt --torch-backend=cpu
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```
Mở [demo cục bộ](http://127.0.0.1:8501) rồi tải ảnh đường phố lên hoặc chọn **Ảnh mẫu**. MegaLoc tự chạy và hiển thị **vĩ độ, kinh độ và một điểm định vị trên bản đồ**. Tọa độ ước tính được lấy từ ảnh khớp nhất trong bộ Mapillary pilot TP.HCM.

Thanh bên cho phép chọn MegaLoc fine-tuned HCM hoặc pretrained và tập Validation hoặc Test. Mở **Xem ảnh tham chiếu và điểm khớp** để đối chiếu kết quả và xem sai số GPS khi dùng ảnh mẫu. Ảnh mẫu được so với các ảnh khác lượt chụp.

Demo đọc ảnh từ `data/mapillary_hcm_vpr_v1/` và ưu tiên checkpoint v2 tại `outputs/megaloc-fine-tune-v2/megaloc_vietnam/megaloc_hcm_best.pt`. Có thể dùng gói `outputs/megaloc-fine-tune-v2.zip` hoặc checkpoint fine-tune v1 để dự phòng. Lần đầu cần Internet để lấy mã MegaLoc chính thức. Chế độ pretrained tải thêm khoảng 915 MB trọng số. Demo lưu tệp tải về và checkpoint đã giải nén trong `.demo-cache/`. Mỗi kho ảnh được mã hóa một lần cho mỗi mô hình trong phiên chạy máy chủ. [Mã nguồn MegaLoc](https://github.com/gmberton/MegaLoc)

## Kiểm thử

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-test.txt --torch-backend=cpu
.\.venv\Scripts\python.exe -m pytest              # unit, dữ liệu pilot, giao diện (~15 giây)
.\.venv\Scripts\python.exe -m pytest --run-model  # thêm MegaLoc thật trên CPU (~1,5 phút)
```

Danh mục test case và cách đọc kết quả nằm trong [docs/test_cases.md](docs/test_cases.md).

## Cấu trúc

```text
.
├── data/                         # Dữ liệu Mapillary pilot và hướng dẫn dữ liệu
├── streamlit_app.py              # Demo truy xuất ảnh
├── docs/                         # Quy trình chạy
├── logs/dataset_audit/           # Log kiểm tra dataset đã có
├── notebooks/
│   ├── 00_data_audit/            # Kiểm tra chất lượng và rò rỉ train/test
│   ├── 01_dataset_building/
│   │   ├── mapillary/            # Dựng dataset từ Mapillary
│   │   └── multi_source/         # Mapillary + KartaView + video; Kaggle/Colab
│   ├── 02_baselines/             # Tái lập MegaLoc/CliqueMining
│   ├── 03_hcm_evaluation/        # Đánh giá baseline trên HCM
│   └── 04_finetuning/            # Fine-tune MegaLoc cho HCM/Vietnam
└── outputs/                      # Nơi đặt kết quả tải về từ Kaggle/Colab
```

## Luồng chạy gợi ý

1. Nếu dùng bộ dữ liệu HCM đã phát hành, chạy `notebooks/00_data_audit/check_hcm_dataset.ipynb` để kiểm tra cấu trúc, ảnh, nhãn và khoảng cách giữa train/test.
2. Chạy `notebooks/03_hcm_evaluation/megaloc-baseline.ipynb` để đánh giá MegaLoc và CliqueMining trên HCM.
3. Chạy `notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb` để tạo split theo địa điểm, đo baseline trước train và fine-tune.
4. Để tái lập benchmark của bài báo, dùng `notebooks/02_baselines/paper_reproduction/kaggle_megaloc_cliquemining.ipynb`.
5. Nếu cần tự dựng dữ liệu, chọn notebook Mapillary-only hoặc một trong hai bản Kaggle/Colab ở `notebooks/01_dataset_building/`. Hai notebook đa nguồn dùng cùng pipeline trên hai môi trường.

Chi tiết về dữ liệu và từng bước nằm trong [docs/workflow.md](docs/workflow.md). Không chạy đồng thời notebook tạo dataset trên cùng thư mục đầu ra.
