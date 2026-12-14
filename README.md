# MegaLoc trên HCM Street View

Dự án fine-tune [MegaLoc](https://github.com/gmberton/MegaLoc) cho bài toán **nhận dạng địa điểm từ ảnh** (Visual Place Recognition) ở TP.HCM. Repo có một **demo Streamlit**: bạn tải một ảnh đường phố lên, MegaLoc tìm ảnh giống nhất trong kho ảnh Mapillary TP.HCM rồi ghim tọa độ GPS của ảnh đó lên bản đồ.

Phần dưới hướng dẫn chạy demo trên máy của bạn, từ lúc clone repo đến lúc mở được giao diện. Nếu làm lần đầu, bạn sẽ mất khoảng 30–60 phút, phần lớn thời gian là chờ tải dữ liệu.

---

## Chạy demo trên máy cá nhân

### 0. Chuẩn bị

| Cần có | Ghi chú |
|---|---|
| [Git](https://git-scm.com/downloads) | Để clone repo |
| [uv](https://docs.astral.sh/uv/) | Quản lý Python và thư viện; uv tự tải Python 3.12 nếu máy chưa có |
| Tài khoản [Kaggle](https://www.kaggle.com/) | Dữ liệu và checkpoint nằm trên Kaggle |
| Ổ đĩa trống ≈ 16 GB | Bộ dữ liệu nén 7,5 GB; cần thêm chỗ trong lúc giải nén. Sau khi giải nén, tổng dung lượng khoảng 10 GB |
| Internet | Lần chạy đầu tiên tải mã MegaLoc từ GitHub; chế độ pretrained tải thêm khoảng 915 MB |

Không cần GPU. Demo chạy được trên CPU và tự dùng GPU NVIDIA nếu có.

Cài uv (chỉ cần làm một lần, sau đó **mở lại terminal**):

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

> Các lệnh bên dưới viết cho **PowerShell trên Windows**. Trên macOS/Linux, thay `.venv\Scripts\python.exe` bằng `.venv/bin/python` và bỏ qua các dòng `$env:...`.

### 1. Clone repo

```powershell
git clone https://github.com/ducmanhcsuit/MegaLoc-FineTune-On-HCM-City.git
cd MegaLoc-FineTune-On-HCM-City
```

Mọi lệnh tiếp theo đều chạy từ thư mục này.

### 2. Tạo môi trường Python và cài thư viện

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-demo.txt --torch-backend=cpu
```

Nếu máy có GPU NVIDIA, đổi `--torch-backend=cpu` thành `--torch-backend=auto` để uv chọn bản PyTorch hỗ trợ CUDA.

### 3. Đăng nhập Kaggle

```powershell
$env:PYTHONUTF8 = "1"    # tránh lỗi 'charmap' codec khi Kaggle CLI in tiếng Việt trên Windows
uvx kaggle auth login
```

Lệnh này mở trình duyệt để bạn đăng nhập. `uvx` chạy Kaggle CLI mà không cần cài vào môi trường của dự án. Nếu mở terminal mới, bạn cần đặt lại `$env:PYTHONUTF8`.

### 4. Tải bộ ảnh tham chiếu (bắt buộc)

```powershell
uvx kaggle datasets download manhtruong921/hcm-vpr-dts -p data --unzip
```

Bộ dữ liệu có khoảng 120.000 ảnh (7,5 GB) nên lệnh này có thể chạy khá lâu. Khi xong, bạn sẽ có thư mục `data\mapillary_hcm_vpr_v2\` chứa `images\` và các file `test_database.csv`, `val_queries.csv`, …

<details>
<summary>Không dùng được Kaggle CLI? Tải bằng trình duyệt</summary>

1. Mở <https://www.kaggle.com/datasets/manhtruong921/hcm-vpr-dts> và bấm **Download**.
2. Giải nén file zip vào thư mục `data\` của repo, sao cho có đường dẫn `data\mapillary_hcm_vpr_v2\test_database.csv`. Trên Windows, `tar` giải nén 120.000 file nhanh hơn nhiều so với Explorer:

   ```powershell
   tar -xf "$HOME\Downloads\archive.zip" -C data
   ```

   Thay `archive.zip` bằng tên file bạn vừa tải.
</details>

### 5. Tải checkpoint fine-tuned (tùy chọn, khuyên dùng)

Nếu bỏ qua bước này, demo vẫn chạy với **MegaLoc pretrained**. Để so sánh với mô hình đã fine-tune trên TP.HCM, tải checkpoint (~900 MB) từ output của notebook Kaggle:

```powershell
uvx kaggle kernels output manhtruong921/megaloc-fine-tune -p outputs\megaloc-fine-tune-v19 --file-pattern "megaloc_hcm_best\.pt$"
```

File phải nằm đúng ở `outputs\megaloc-fine-tune-v19\megaloc_vietnam\megaloc_hcm_best.pt`. Nếu tải bằng trình duyệt (trang notebook → tab **Output**), hãy tự đặt file vào đường dẫn này.

### 6. Kiểm tra trước khi chạy

```powershell
.\.venv\Scripts\python.exe -c "import demo_retrieval as d; print('Du lieu:', d.DATASET, d.DATASET.joinpath('test_database.csv').is_file()); print('Checkpoint:', d.checkpoint_input())"
```

Kết quả đúng sẽ có dạng:

```text
Du lieu: ...\data\mapillary_hcm_vpr_v2 True
Checkpoint: ...\outputs\megaloc-fine-tune-v19\megaloc_vietnam\megaloc_hcm_best.pt
```

Nếu dòng `Du lieu` in `False`, xem lại bước 4. Nếu `Checkpoint: None`, demo chỉ có chế độ pretrained (xem lại bước 5 nếu bạn muốn dùng bản fine-tuned).

### 7. Chạy demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Mở <http://127.0.0.1:8501> trên trình duyệt. Muốn tắt demo, nhấn `Ctrl + C` trong terminal.

### 8. Dùng thử

1. Ở **thanh bên trái**, chọn **Mô hình** (fine-tuned hoặc pretrained) và **Kho ảnh tham chiếu**. Lần đầu nên chọn **Validation** (~2.100 ảnh) vì nhỏ hơn **Test** (~6.100 ảnh).
2. Ở mục **01 · Ảnh truy vấn**, chọn một trong hai cách:
   - **Tải ảnh lên**: dùng ảnh đường phố TP.HCM của bạn, hoặc ảnh có sẵn `test-image/images.jpg`.
   - **Dùng ảnh mẫu**: chọn một ảnh query có sẵn GPS thật. Demo chỉ so ảnh này với ảnh thuộc lượt chụp khác, nên bạn có thể đối chiếu sai số.
3. Mục **02 · Kết quả định vị** hiện vĩ độ, kinh độ, điểm cosine và bản đồ. Mở **Xem các ảnh tham chiếu tiếp theo** để xem top‑k ảnh khớp.

> **Lần định vị đầu tiên sẽ chậm.** Demo phải mã hóa toàn bộ kho ảnh tham chiếu bằng MegaLoc. Trên CPU, bước này có thể mất từ vài phút đến vài chục phút. Kết quả được lưu ở `.demo-cache/gallery-index/` nên từ lần sau, kể cả khi khởi động lại, demo chỉ mã hóa ảnh truy vấn.

Tọa độ hiển thị là GPS của **ảnh tham chiếu khớp nhất**, không đọc từ metadata của ảnh bạn tải lên. Ảnh chụp ngoài vùng có dữ liệu sẽ cho kết quả sai hoặc cosine thấp. Khi cosine dưới ngưỡng (chỉnh ở thanh bên), demo báo không tìm thấy và không ghim vị trí.

### Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `uv` / `uvx` không được nhận dạng | Mở lại terminal sau khi cài uv |
| `UnicodeEncodeError: 'charmap' codec ...` khi chạy `kaggle` | Chạy `$env:PYTHONUTF8 = "1"` rồi chạy lại lệnh |
| Kaggle báo `401` / `403` | Chạy lại `uvx kaggle auth login` |
| Demo báo **Không đọc được bộ ảnh Mapillary** | Thiếu hoặc giải nén sai thư mục `data\mapillary_hcm_vpr_v2\` (xem bước 4 và 6) |
| Thanh bên chỉ có **MegaLoc pretrained** | Chưa có checkpoint đúng đường dẫn ở bước 5 |
| **Định vị thất bại** kèm lỗi mạng | Lần đầu cần Internet để tải mã MegaLoc (GitHub) và, nếu dùng pretrained, trọng số (Hugging Face) |
| **Mã nguồn MegaLoc không khớp SHA-256** | Xóa thư mục `.demo-cache\` rồi chạy lại |
| Cổng 8501 đang bị dùng | Thêm `--server.port 8502` vào lệnh chạy |

### Demo lưu những gì trên máy

- `data/`, `outputs/`: dữ liệu và checkpoint bạn đã tải. Hai thư mục này nằm trong `.gitignore` và không được commit.
- `.demo-cache/`: mã MegaLoc tải từ GitHub (cố định commit, có kiểm tra SHA-256), trọng số pretrained, checkpoint giải nén từ zip và chỉ mục kho ảnh. Xóa thư mục này nếu muốn demo tạo lại từ đầu.

Demo nhận các checkpoint sau, theo thứ tự ưu tiên: `outputs/megaloc-fine-tune-v19/…`, `outputs/megaloc-fine-tune-v2/…`, `outputs/megaloc-fine-tune-v2.zip`, `outputs/megaloc_vietnam/…`, `outputs/megaloc-fine-tune.zip`. Về dữ liệu, demo ưu tiên `data/mapillary_hcm_vpr_v2/` và chỉ dùng bộ pilot `data/mapillary_hcm_vpr_v1/` khi chưa có v2.

---

## Kiểm thử

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-test.txt --torch-backend=cpu
.\.venv\Scripts\python.exe -m pytest              # unit, dữ liệu pilot, giao diện (~15 giây)
.\.venv\Scripts\python.exe -m pytest --run-model  # thêm MegaLoc thật trên CPU (~1,5 phút)
```

Các test đánh dấu `data` cần bộ pilot `data/mapillary_hcm_vpr_v1/` và tự bỏ qua nếu máy không có. Danh mục test case và cách đọc kết quả nằm trong [docs/test_cases.md](docs/test_cases.md).

## Cấu trúc repo

```text
.
├── streamlit_app.py              # Giao diện demo
├── demo_retrieval.py             # Đọc dữ liệu, nạp MegaLoc, mã hóa và xếp hạng ảnh
├── requirements-demo.txt         # Thư viện cho demo
├── requirements-test.txt         # Thư viện cho kiểm thử
├── test-image/                   # Ảnh mẫu để tải lên demo
├── tests/                        # Kiểm thử pytest
├── scripts/                      # Đánh giá VPR, chuẩn bị thí nghiệm pilot
├── docs/                         # Quy trình, kết quả thực nghiệm, test case
├── notebooks/
│   ├── 00_data_audit/            # Kiểm tra chất lượng và rò rỉ train/test
│   ├── 01_dataset_building/      # Dựng dataset (Mapillary; đa nguồn trên Kaggle/Colab)
│   ├── 02_baselines/             # Tái lập MegaLoc/CliqueMining
│   ├── 03_hcm_evaluation/        # Đánh giá baseline trên HCM
│   └── 04_finetuning/            # Fine-tune MegaLoc cho HCM/Vietnam
├── data/                         # (tự tải, không commit) bộ ảnh Mapillary
└── outputs/                      # (tự tải, không commit) checkpoint, kết quả
```

## Tái lập thí nghiệm

Các notebook được viết để chạy trên Kaggle/Colab có GPU. Bạn không cần chúng để chạy demo.

1. Chạy `notebooks/00_data_audit/check_hcm_dataset.ipynb` để kiểm tra cấu trúc, ảnh, nhãn và khoảng cách giữa train/test.
2. Chạy `notebooks/03_hcm_evaluation/megaloc-baseline.ipynb` để đánh giá MegaLoc và CliqueMining trên HCM.
3. Chạy `notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb` để tạo split theo địa điểm, đo baseline trước khi train và fine-tune.
4. Để tái lập benchmark của bài báo, dùng `notebooks/02_baselines/paper_reproduction/kaggle_megaloc_cliquemining.ipynb`.
5. Nếu cần tự dựng dữ liệu, chọn notebook trong `notebooks/01_dataset_building/`. Không chạy đồng thời hai notebook tạo dataset trên cùng thư mục đầu ra.

Chi tiết từng bước nằm trong [docs/workflow.md](docs/workflow.md), kết quả nằm trong [docs/ket_qua_thuc_nghiem.md](docs/ket_qua_thuc_nghiem.md).

## Nguồn và giấy phép dữ liệu

Ảnh lấy từ [Mapillary](https://www.mapillary.com/) theo giấy phép CC BY-SA 4.0. Thông tin tác giả của từng ảnh nằm trong `metadata.csv` (`creator`, `mapillary_url`). Hãy ghi nguồn khi chia sẻ lại ảnh. Nhãn địa điểm là **nhãn giả** (sinh tự động từ GPS, hướng camera, lượt chụp và ngày chụp), chưa được người kiểm duyệt.
