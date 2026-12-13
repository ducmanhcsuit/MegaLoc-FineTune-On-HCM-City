# Quy trình nghiên cứu MegaLoc trên HCM Street View

**Câu hỏi nghiên cứu.** Khi ảnh truy vấn ở TP.HCM khác hướng so với ảnh trong kho tham chiếu, MegaLoc truy xuất sai vì kho thiếu ảnh phù hợp hay vì mô hình không đưa ảnh đúng lên đầu? Sau khi giữ cố định kho ảnh, fine-tune trên dữ liệu địa phương cải thiện bao nhiêu?

**Thiết kế.** Chạy các điều kiện trên cùng truy vấn để so sánh ghép cặp. Dùng MegaLoc pretrained và CliqueMining làm đối chứng. Thay đổi kho ảnh để đo tác động của độ phủ hướng, sau đó giữ nguyên kho ảnh để đo tác động của fine-tune. VPR trong đề tài trả về ảnh tham chiếu gắn tọa độ, với Recall và sai số vị trí thô là đầu ra. [Phân tích khoảng trống](megaloc-research-gaps.md) · [MegaLoc, §§2–4](https://arxiv.org/html/2502.17237v3) · [CliqueMining](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9275_ECCV_2024_paper.php)

```mermaid
flowchart LR
    A["Kiểm định Kaggle v1 và thử trên pilot"] --> B["Tách tuyến, tách lượt chụp và kiểm tra nhãn"]
    B --> C["Khóa giao thức bằng validation"]
    C --> D["So sánh MegaLoc và CliqueMining"]
    C --> E["So kho thiên một hướng với kho đa hướng"]
    C --> F["Fine-tune trên train và chọn checkpoint bằng validation"]
    D --> G["Chạy cấu hình đã khóa trên test"]
    E --> G
    F --> G
    G --> H["Báo cáo Recall, độ phủ và nguồn lỗi"]
```

## 1. Chuẩn bị đầu vào và khóa cách chia

| Bước | Cách thực hiện | Đầu ra cần giữ |
|---|---|---|
| **Kiểm định dữ liệu** | Gắn `manhtruong921/hcm-streetviewdata/versions/1` trên Kaggle và chạy notebook audit. Đối chiếu từng ảnh test với metadata bằng ID để lấy `sequence_id`, tọa độ, góc hướng camera và thời gian. Notebook dựng đa nguồn có xuất `test_queries.csv` và `test_database.csv`. Kiểm tra các CSV này có đi kèm bản v1 và khớp ID. Nếu thiếu sequence, khôi phục từ metadata nguồn rồi kiểm tra lại. | Manifest có `image_id`, `image_path`, `source`, `sequence_id`, `route_block`, `utm_e`, `utm_n`, `heading_deg`, `captured_at`, `split` và vai trò query/database. Dùng cùng một CRS mét cho mọi khoảng cách. Ghi số ảnh thiếu từng trường. [Notebook audit](../notebooks/00_data_audit/check_hcm_dataset.ipynb) · [Notebook xuất dữ liệu](../notebooks/01_dataset_building/multi_source/hcm_streetview_megaloc_kaggle.ipynb) |
| **Tách train, validation và test** | Dùng các vùng hoặc cụm tuyến không giao nhau. Giữ test v1 nếu xác minh được nguồn và các ràng buộc. Tạo validation từ các cụm của phần train trước khi tinh chỉnh. Đặt vùng đệm 100 m làm giá trị khởi đầu theo quy trình dự án. Kiểm tra khoảng cách thực giữa các phần và loại các lượt chụp bắc qua ranh giới khi cần. Nếu phải dựng lại test, quyết định chỉ dựa trên metadata trước khi xem kết quả mô hình. | Ba manifest và biên bản kiểm tra khoảng cách, giao ID, giao sequence, ảnh trùng file hoặc trùng nguồn. Mọi dòng cùng lượt chụp thuộc một phần. Trong test, loại ảnh tham chiếu cùng sequence với query khỏi tập ứng viên hợp lệ trước khi xếp hạng. [Workflow dự án](workflow.md) · [Log audit v1](../logs/dataset_audit/log_check.txt) |
| **Thử trên pilot** | Chạy MegaLoc trên validation pilot để kiểm tra đường dẫn, thứ tự descriptor, top-k và tính khoảng cách. Dùng các CSV pilot để kiểm thử ca GPS gần nhưng khác `place_id`, heading qua mốc 0° và query thiếu ảnh phù hợp. Pilot hiện có 28 query test và 3 sequence dùng chung giữa train và test. | Kết quả chạy thử có thể đối chiếu thủ công. Dùng số liệu pilot cho quyết định kỹ thuật, không gộp với kết quả chính. [Mô tả pilot](../data/mapillary_hcm_vpr_v1/README.md) · [Notebook baseline](../notebooks/03_hcm_evaluation/megaloc-baseline.ipynb) |

**Kiểm tra điều kiện phân tích trước khi chạy GPU.** Đếm số cụm tuyến, số lượt chụp và số query có ảnh khác lượt chụp trong 10/25/50 m. Đếm theo nhóm chênh hướng dưới 30°, 30° đến dưới 90° và từ 90° trở lên. Tính theo góc lệch nhỏ nhất trên vòng tròn. Chẳng hạn, hai hướng 350° và 10° lệch 20°. Nếu phần test thiếu sequence hoặc hướng đáng tin, vẫn có thể chạy baseline theo giao thức GPS của v1 và ghi rõ mức tách lượt chụp đã xác minh được. Phân tích theo hướng khi đó cần khôi phục metadata hoặc dùng một tập con có xác minh, với phạm vi kết luận theo đúng tập con.

## 2. Định nghĩa ảnh đúng và xác minh nhãn

| Nhãn | Quy tắc sử dụng |
|---|---|
| **Đúng theo GPS ở bán kính r** | Tọa độ UTM cách query tối đa r mét và ảnh tham chiếu thuộc lượt chụp khác. Dùng r = 25 m cho chỉ số chính, 10 m và 50 m cho phân tích độ nhạy. |
| **Cùng cảnh đã kiểm tra** | Hai ảnh khác lượt chụp có vùng cảnh tĩnh chung nhận diện được, ví dụ cùng mặt tiền hoặc cấu trúc giao lộ. Hai người đọc ảnh độc lập, không xem điểm mô hình. Ghi `có`, `không` hoặc `chưa đủ bằng chứng`, cùng dấu hiệu nhận biết và cờ nghi GPS/hướng sai. Thống nhất các ca bất đồng sau khi gán độc lập. Dùng nhãn này để phân tích lỗi theo góc nhìn bên cạnh nhãn GPS. |
| **Cùng `place_id`** | Nhãn sẵn dùng để tái lập pilot và làm đối chứng lấy mẫu trong fine-tune. Bin hướng của pilot tạo thiếu hụt cặp dương góc lớn, nên chỉ số này phản ánh chất lượng theo cách gán nhãn hiện tại. |

Để đếm query test có ảnh phù hợp về thị giác, lấy mẫu **theo cụm tuyến và mức chênh góc trên metadata**, độc lập với điểm truy xuất. Với mỗi query được chọn, xem toàn bộ ứng viên khác lượt chụp trong 25 m thuộc hợp của hai kho dùng ở thí nghiệm đổi hướng. Chỉ kết luận “chưa có ảnh cùng cảnh hợp lệ trong 25 m” nếu đã xem hết và không có cặp còn mơ hồ. Với các cặp quanh ngưỡng 25 m hoặc cặp có dấu hiệu GPS sai, mở rộng kiểm tra đến 50 m và báo riêng. Các ảnh top-k nằm ngoài vùng đó có thể được xem trong phân tích lỗi sau khi chấm điểm. [VPR-Bench](https://link.springer.com/article/10.1007/s11263-021-01469-5) · [Phân tích GPS và lỗi xếp hạng](https://arxiv.org/html/2504.06116)

## 3. Ma trận thí nghiệm

| Mã | So sánh | Giữ cố định | Kết quả dùng để kết luận |
|---|---|---|---|
| **E0 · Chạy thử** | MegaLoc pretrained trên validation pilot. Tùy tài nguyên, tái lập thêm một benchmark trong Bảng 1 bằng notebook có sẵn. | Checkpoint, danh sách ảnh, xử lý ảnh và cách tính Recall. Notebook baseline HCM dùng ảnh 322 × 322. | Xác minh pipeline chạy được và ghép đúng ID query/reference. [Notebook tái lập paper](../notebooks/02_baselines/paper_reproduction/kaggle_megaloc_cliquemining.ipynb) |
| **E1 · Baseline TP.HCM** | MegaLoc pretrained và CliqueMining trên kho tham chiếu test gốc đã kiểm định. | Cùng query, candidate mask, quy tắc nhãn, ngưỡng, cách xếp hạng và cấu hình đầu vào đã khóa. | R@1, R@5, R@10 theo GPS 25 m, chênh lệch ghép cặp và R@1 theo nhóm chênh hướng. Bóc tách các ca thiếu ảnh, trượt top-10 và xếp hạng sai. |
| **E2 · Thay độ phủ theo hướng** | Cùng MegaLoc pretrained chạy với kho thiên một hướng và kho đa hướng. Nếu đủ thời gian, lặp lại phép đối chiếu với CliqueMining trên đúng hai kho đó. | Cùng query, checkpoint, tổng số ảnh và ngân sách ảnh theo tuyến. Ghép theo mật độ, nguồn, thời gian chụp và khoảng cách vị trí trong mức dữ liệu cho phép. | Hai chỉ số chính gồm thay đổi tỷ lệ query có ảnh cùng cảnh trong 25 m trên tập đã kiểm tra và thay đổi R@1 GPS 25 m trên cùng tập query. Báo thêm R@1 trên nhóm query có ảnh hợp lệ trong cả hai kho. |
| **E3 · Thích nghi địa phương** | MegaLoc pretrained, fine-tune bằng cặp cùng `place_id`, và fine-tune bằng cặp khác lượt chụp, ưu tiên khác hướng, có cảnh chung đã xác minh. | Cùng checkpoint khởi tạo, dữ liệu train thuộc các vùng cho phép, nguồn ảnh, loss, số update và kho test gốc của E1. Chọn checkpoint cho từng cấu hình bằng cùng validation. | Chênh lệch R@1 GPS 25 m trên nhóm góc lớn đã định sẵn. Báo thêm R@1 toàn tập và R@1 theo nhãn cảnh chung. Chạy nhánh cặp đã xác minh khi đủ dữ liệu huấn luyện. |

**Cách dựng hai kho cho E2.** Mỗi cụm tuyến dùng chung một phần kho ảnh. Với ngân sách còn lại, kho thiên một hướng bổ sung ảnh theo hướng đã chọn cho tuyến. Kho đa hướng dùng số ảnh tương đương từ cả hai chiều. Chọn hướng cho mỗi tuyến theo quy tắc hình học hoặc seed đã ghi, độc lập với heading của query và điểm mô hình. Trên validation, chốt độ dài đoạn ghép và khoảng chênh ngày chụp cho phép. Bốc chọn ảnh tham chiếu bằng seed trong nhóm thỏa tiêu chí ghép, sau đó khóa hai manifest. Lưu số ảnh theo tuyến, phân bố heading, tỷ lệ ghép được và lý do loại tuyến. Giữ toàn bộ query đã định cho E2, kể cả query thiếu ảnh đúng trong một kho. Bộ v1 từng được báo cáo có ảnh trong 25 m cho 100% query test, nên kết quả E2 trên các kho dựng lại phản ánh thí nghiệm có kiểm soát. Muốn ước lượng mức thiếu ảnh trong bộ gốc trước khi lọc cần có danh sách query trước bước lọc. [Log audit v1](../logs/dataset_audit/log_check.txt)

**Cách cố định nhóm góc.** Với E1 và E3, gán nhóm từ độ chênh heading nhỏ nhất giữa query và các ảnh tham chiếu khác lượt chụp trong 25 m ở kho E1. Tạo nhóm riêng cho query thiếu ứng viên hoặc thiếu heading hợp lệ. Với E2, dùng nhóm đã gán từ kho E1 để thành phần nhóm không đổi khi thay kho. Phân tích nhãn cảnh chung có thể dùng tiêu chí tương tự trên cặp đã xác minh và ghi rõ mẫu số. Hướng camera là biến đại diện, vì hai ảnh cùng góc có thể vẫn thiếu phần cảnh chung.

**Cấu hình bắt đầu cho E3.** Dùng supervised contrastive loss và cấu hình đang có trong notebook. Đóng băng backbone, train head, thử learning rate `3e-5` với ngân sách 3 epoch × 100 bước lấy batch, và kiểm tra bộ nhớ trên validation. Ghi số optimizer update thực tế sau tích lũy gradient. Giữ cùng cấu hình giữa hai nhánh fine-tune. Cặp góc lớn cần mask dương theo từng cặp đã kiểm tra, vì nối hai cặp qua một ảnh trung gian có thể sinh nhãn dương sai. Dùng seeds 42/43/44 nếu ngân sách cho phép và báo từng lần chạy. Có thể giữ epoch 0 như một phương án nếu validation không cải thiện. [Notebook fine-tune](../notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb)

## 4. Chấm điểm và phân tích

Chốt các chỉ số và cách gán nhóm trên validation trước khi chạy test. `Q` là tập query đã khóa của từng phép so sánh. `P(q)` là tập ảnh đúng trong kho đang dùng theo quy tắc nhãn đã công bố.

| Chỉ số | Cách tính |
|---|---|
| **Độ phủ tham chiếu** | Số query có ít nhất một ảnh trong `P(q)` chia cho tổng số query đủ thông tin để xác định độ phủ. Báo riêng độ phủ theo GPS và theo cảnh chung. |
| **Recall@k trên toàn tập** | Số query có ít nhất một ảnh đúng trong top-k chia cho tổng số query có nhãn dùng được. Query thiếu ảnh đúng trong kho là một ca trượt. Báo `k = 1, 5, 10` cho kết quả chính. |
| **Recall@k khi có ảnh đúng** | Cùng số ca trúng, chia cho số query có `P(q)` khác rỗng. Khi so hai kho, báo thêm Recall trên cùng nhóm query có ảnh đúng ở cả hai kho để giữ nguyên mẫu số. |
| **Sai số vị trí top-1** | Khoảng cách mét giữa tọa độ query và ảnh hạng 1. Báo trung vị và phân vị 90 trên mọi query có tọa độ và kết quả hợp lệ. Ghi số query không có kết quả. |

Gán lỗi theo thứ tự trên từng query có nhãn đầy đủ. **Thiếu ảnh đúng trong kho** nếu `P(q)` rỗng. **Trượt truy xuất** nếu kho có ảnh đúng nhưng top-10 không chứa ảnh đúng. **Sai thứ hạng** nếu top-10 có ảnh đúng nhưng hạng 1 sai. **Trúng hạng 1** nếu ảnh đầu đúng. Báo các cờ GPS/hướng mơ hồ riêng để người đọc thấy các ca chưa thể quy nguyên nhân. [Tiền lệ phân tích theo từng bước của VPR](https://www.mdpi.com/2624-6511/9/10/163)

Tính chênh lệch theo điểm phần trăm trên cùng query. Một query có nhiều ảnh tham chiếu vẫn chỉ đóng góp một quan sát. Dùng bootstrap ghép cặp theo **cụm tuyến** cho khoảng tin cậy 95% khi có đủ cụm độc lập. Nếu có nhiều lượt chụp nối các tuyến, gộp tuyến phụ thuộc vào cùng cụm trước khi lấy mẫu. Báo cả kết quả theo từng cụm và số cụm đóng góp trong nhóm góc lớn. Nhiều seed đo độ nhạy của việc huấn luyện hoặc chọn ảnh và dùng chung tập tuyến. Khi số cụm thưa, báo theo từng tuyến và coi chênh lệch là kết quả thăm dò. Chọn cỡ đánh giá bằng độ rộng khoảng tin cậy dự kiến từ validation và số tuyến thực có. Số ảnh trong log và pilot 28 query chưa đủ để suy ra độ chính xác thống kê.

## 5. Tích hợp vào notebook và bàn giao kết quả

1. **Chạy được với notebook hiện tại.** Chạy audit HCM v1 và baseline pilot. Trên Kaggle, đặt `DATASET_ROOT_OVERRIDE` trỏ đúng bộ pilot, chọn `RUN_ONLY = ["mapillary_hcm_vpr_v1_val"]` và `RUN_MODELS = ["megaloc"]` để chạy thử. Khi chạy E1 ở bộ v1, chọn cả `megaloc` và `cliquemining`, kiểm tra log đã nhận đúng tập dữ liệu. [Notebook baseline](../notebooks/03_hcm_evaluation/megaloc-baseline.ipynb)
2. **Bổ sung cho E1/E2.** Lưu descriptor cùng danh sách ID đúng thứ tự. Tính top-k trên các ứng viên được phép sau khi chặn cùng sequence. Một lần trích xuất cho mỗi checkpoint trên hợp các ảnh là đủ để chấm cả hai kho E2. Xuất từng truy vấn với `run_id`, `query_id`, `route_block`, `gallery_id`, danh sách `reference_id` theo hạng, điểm tương đồng, khoảng cách, góc, cờ đủ tham chiếu và kết quả chấm. Dùng cùng mã chấm cho mọi mô hình.
3. **Bổ sung cho E3.** Cho notebook fine-tune đọc manifest train và validation cố định thay cho chia ngẫu nhiên theo `place_id`. Chọn checkpoint trên Recall@1 GPS 25 m của validation, theo cùng quy tắc cho các cấu hình, rồi đưa checkpoint sang mã chấm chung trên test. Nhánh cặp xác minh cần bổ sung manifest cặp và mask loss theo từng cặp. [Notebook fine-tune](../notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb)
4. **Lưu đầu ra.** Mỗi lần chạy lưu phiên bản dataset, manifest và SHA-256, commit và checksum checkpoint, seed, GPU, kích thước ảnh và cấu hình tìm kiếm. Dùng `outputs/` cho bảng tổng hợp, số query theo nhóm, biên bản chấm nhãn và ví dụ lỗi. Ghi một hàng cho mỗi tổ hợp mô hình × kho × nhóm góc, gồm số query, số cụm, độ phủ, R@1/5/10, R@1 khi có tham chiếu và sai số top-1. Đưa kết quả thử pipeline, đối chiếu kho ảnh và fine-tune vào các bảng tương ứng. [Quy ước lưu kết quả](../outputs/README.md)

**Thứ tự triển khai.** Hoàn thành E0 và kiểm tra metadata v1 trước. Chạy E1 để lấy đối chứng trên TP.HCM. Làm E2 sau khi khóa hai kho và bộ nhãn kiểm tra. Chạy E3 sau khi chốt split và xác nhận có đủ cặp khác hướng để huấn luyện. Nếu cặp góc lớn còn ít, E1 và E2 vẫn trả lời được phần về khả năng tổng quát hóa và độ phủ, trong phạm vi dữ liệu quan sát.

*Thiết kế ghép cặp và xử lý lặp theo cụm có sử dụng skill `experimental-design`. Kassis, T., Agarwal, V., He, Y., Patel, D. và Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.* [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)
