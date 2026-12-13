# Hạn chế của MegaLoc và khoảng trống nghiên cứu trên HCM Street View

Rà soát ngày 06/12/2026. Phạm vi gồm bài MegaLoc tại CVPR Workshops 2025, bản arXiv v3, các nghiên cứu sát với câu hỏi và những dữ liệu, notebook, log hiện có trong dự án TP.HCM.

**Hướng ưu tiên** là đo xem MegaLoc thất bại ở bước nào khi ảnh truy vấn và ảnh tham chiếu khác hướng trên các tuyến đường TP.HCM. Một kết quả sai có thể đến từ việc kho ảnh thiếu ảnh phù hợp, nhãn GPS hoặc hướng nhìn chưa đáng tin, ảnh đúng vắng mặt trong top-k, hoặc ảnh đúng có trong top-k nhưng bị xếp dưới ảnh sai. Khi phân biệt được các trường hợp này, đề tài mới đo được lợi ích riêng của việc bổ sung hướng chụp và fine-tune MegaLoc.

## 1. Bài MegaLoc đã chứng minh điều gì?

Berton và Masone kết hợp DINOv2-Base, bộ tổng hợp SALAD và lớp chiếu ra descriptor 8.448 chiều. Họ huấn luyện trên năm nguồn ảnh gồm SF-XL, GSV-Cities, MSLS, MegaScenes và ScanNet, với cách lấy mẫu phù hợp từng nguồn. Đóng góp là kết hợp dữ liệu và kỹ thuật huấn luyện để dùng chung một mô hình retrieval cho Visual Place Recognition (VPR), Landmark Retrieval và bước truy xuất ảnh tham chiếu trong Visual Localization. Bảng 2 đánh giá đóng góp vào ước lượng pose bên trong pipeline LaMAR, trên tập validation. [Bài CVPR Workshops 2025](https://openaccess.thecvf.com/content/CVPR2025W/IMW/papers/Berton_MegaLoc_One_Retrieval_to_Place_Them_All_CVPRW_2025_paper.pdf) · [Bản arXiv v3, §§2–3](https://arxiv.org/html/2502.17237v3#S2)

| Benchmark trong Bảng 1 | MegaLoc R@1 | MegaLoc R@10 | Kết quả đối chiếu |
|---|---:|---:|---|
| Baidu | 87,7% | 98,0% | AnyLoc đạt 75,6% R@1 |
| SF-XL v1 | 95,3% | 98,0% | SALAD đạt 88,7% R@1 |
| MSLS val | 91,0% | 95,8% | CliqueMining đạt 91,6% R@1 và 95,9% R@10 |
| SF-XL Night | 52,8% | 73,8% | CliqueMining và SALAD cùng đạt 46,1% R@1 |
| SF-XL Occlusion | 51,3% | 75,0% | SALAD đạt 50,0% R@1 |

R@k là tỷ lệ truy vấn có ít nhất một ảnh được gán đúng trong k kết quả đầu. Các hàng trên là kết quả do tác giả công bố. Chênh lệch 0,6 điểm phần trăm trên MSLS val là quan sát tổng hợp và bài báo chưa định lượng mức chênh theo nhóm hướng nhìn. [MegaLoc, Bảng 1](https://arxiv.org/html/2502.17237v3#S3.T1)

## 2. Hạn chế và khoảng trống có thể kiểm chứng

| Vấn đề | Bằng chứng từ bài báo và nghiên cứu liên quan | Câu hỏi còn mở cho TP.HCM |
|---|---|---|
| **Thay đổi hướng nhìn và độ phủ ảnh tham chiếu** | MegaLoc §3.2.4 mô tả trường hợp các ảnh tham chiếu chỉ nhìn theo một chiều, còn query nhìn chiều ngược lại. §4 ghi nhận MegaLoc thấp hơn CliqueMining trên MSLS val. VPR-Bench và NYU-VPR đã đánh giá biến thiên góc nhìn. Danh sách thành phố mặc định của MSLS có Bangkok và Manila trong train, còn validation gồm Copenhagen và San Francisco. Bảng 1 của MegaLoc không có tập test TP.HCM. | Với cùng query và số ảnh tham chiếu tương đương, điểm số thay đổi bao nhiêu khi điều chỉnh mức đa dạng hướng của kho ảnh? Khi đã có ảnh phù hợp, MegaLoc và CliqueMining còn sai bao nhiêu ở góc lớn? [MegaLoc, §§3.2.4–4](https://arxiv.org/html/2502.17237v3#S3.SS2.SSS4) · [MSLS, mã chia thành phố](https://github.com/mapillary/mapillary_sls/blob/main/mapillary_sls/datasets/msls.py) · [NYU-VPR](https://arxiv.org/abs/2110.09004) · [VPR-Bench](https://doi.org/10.1007/s11263-021-01469-5) |
| **Nhãn GPS và ranh giới 25 m** | Hình 3 của MegaLoc cho ví dụ GPS sai và ảnh có ích nằm ngay ngoài 25 m. Sferrazza và cộng sự cũng ghi nhận các trường hợp ảnh có nhiều điểm khớp nhưng tọa độ cho thấy cách xa, có thể do GPS nhiễu hoặc các địa điểm trông giống nhau. | Kết luận về MegaLoc thay đổi thế nào giữa tiêu chí khoảng cách GPS và tiêu chí có phần cảnh tĩnh chung đã được kiểm tra? Có bao nhiêu trường hợp đổi nhãn giữa các bán kính 10, 25 và 50 m? [MegaLoc, Hình 3 và §3.2.4](https://arxiv.org/html/2502.17237v3#S3.SS2.SSS4) · [To Match or Not to Match, §4.3.1](https://arxiv.org/html/2504.06116#S4.SS3.SSS1) |
| **Che khuất, ban đêm và ảnh khác thời điểm** | MegaLoc đã đánh giá đêm và che khuất, với R@1 lần lượt là 52,8% và 51,3% trên hai bộ SF-XL tương ứng. Re-ranking trên MegaLoc đã được nghiên cứu và có thể giúp ở nhóm khó, đồng thời làm giảm điểm ở một số bộ vốn có R@1 cao. | Nếu đủ ảnh có nhãn điều kiện, đo xem xe cộ che khuất hoặc thay đổi thời điểm chụp ảnh hưởng đến nhóm góc lớn ra sao. Điều kiện chụp là biến phân tích phụ vì metadata hiện chưa xác nhận số lượng ảnh mưa, đêm hoặc ảnh bị che khuất. [MegaLoc, Bảng 1](https://arxiv.org/html/2502.17237v3#S3.T1) · [To Match or Not to Match, §§4–5](https://arxiv.org/html/2504.06116#S4) |
| **Lợi ích thực của fine-tune địa phương** | Bài MegaLoc không báo cáo thí nghiệm giữ nguyên dữ liệu để so sánh tinh chỉnh trên TP.HCM, cũng không có ablation bỏ từng nguồn huấn luyện để quy mức cải thiện cho mỗi nguồn. EigenPlaces, CliqueMining và MscaVPR đã nghiên cứu lấy mẫu theo góc nhìn, cặp khó hoặc độ nhạy khoảng cách. | Khi giữ cố định kho ảnh và tập kiểm tra, fine-tune có giúp ở các tuyến thu độc lập, nhất là khi đã có ảnh tham chiếu phù hợp nhưng khác hướng mạnh? Phép so sánh lấy mẫu theo `place_id` với lấy mẫu cặp khác hướng đã xác minh sẽ cho biết lợi ích đến từ thích nghi dữ liệu địa phương hay từ cách chọn cặp. [MegaLoc, §§2–3](https://arxiv.org/html/2502.17237v3#S2) · [EigenPlaces](https://arxiv.org/abs/2308.10832) · [CliqueMining](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9275_ECCV_2024_paper.php) · [MscaVPR](https://pmc.ncbi.nlm.nih.gov/articles/PMC13211274/) |
| **Chi phí và độ tin cậy khi triển khai** | Bài báo nêu MegaLoc có 228 triệu tham số, còn CosPlace ResNet-18 khoảng 11 triệu. Bài về re-ranking và nghiên cứu kiểm định VPR năm 2026 đã đề cập độ tin cậy và trường hợp thiếu ảnh tham chiếu. | Nếu phạm vi đồ án có triển khai, đo thời gian trích xuất và tìm kiếm, dung lượng kho descriptor, cùng tỷ lệ trả kết quả sai khi cho phép từ chối. Đây là nhánh mở rộng. [MegaLoc, §4](https://arxiv.org/html/2502.17237v3#S4) · [To Match or Not to Match](https://arxiv.org/html/2504.06116) · [From Retrieval Benchmarks to Positioning-Service Claims for Smart Cities](https://www.mdpi.com/2624-6511/9/10/163) |

Khoảng trống nên phát biểu ở phạm vi **đánh giá TP.HCM có kiểm soát độ phủ tham chiếu theo hướng và kiểm định nhãn**. Đánh giá góc nhìn, xử lý GPS nhiễu, re-ranking và tinh chỉnh theo miền đều đã có tiền lệ. Rà soát theo chủ đề này xác lập được chỗ bài MegaLoc chưa báo cáo, còn tuyên bố đây là benchmark VPR đầu tiên cho Việt Nam cần bằng chứng thư mục rộng hơn.

## 3. Dữ liệu hiện tại đo được gì?

| Nguồn | Bằng chứng hiện có | Hàm ý cho thiết kế |
|---|---|---|
| **HCM Street View Kaggle v1** | Log lưu tại dự án ghi 124.431 ảnh trong CSV huấn luyện, 14.586 `place`, 3.731 query test và 14.012 ảnh database. 100% query có ảnh trong 25 m theo lần audit đó. Khoảng cách train–test nhỏ nhất được báo cáo là 219 m và không có ảnh chung. Toàn bộ 124.431 ảnh trong thống kê nguồn là Mapillary. | Ứng viên cho thí nghiệm chính. Cần đọc lại metadata của đúng bản v1 để đếm ảnh theo hướng và điều kiện, kiểm tra giao sequence giữa các phần, kiểm tra truy vấn và tham chiếu khác lượt chụp, và kiểm tra nhãn bằng mẫu ảnh độc lập. [Log audit Kaggle](../logs/dataset_audit/log_check.txt) |
| **Pilot Mapillary trong workspace** | Kiểm tra tại chỗ xác nhận có 1.200 ảnh và 1.200 dòng metadata trỏ tới tệp hiện diện. Val có 22 query / 45 ảnh database. Test có 28 query / 94 ảnh database. Nhãn `place_id` là nhãn giả từ lưới 20 m và bin hướng 90°. | Phù hợp để thử cách đo và hiệu chỉnh quy trình gán nhãn. Nếu đo bằng cùng `place_id`, benchmark hiện tại loại các cặp lệch hướng từ 90° trở lên khỏi nhóm dương. [Mô tả pilot](../data/mapillary_hcm_vpr_v1/README.md) · [Tóm tắt pilot](../data/mapillary_hcm_vpr_v1/summary.json) |

Tính trực tiếp từ CSV pilot bằng khoảng cách Euclid trên UTM EPSG:32648, góc lệch tròn nhỏ nhất và cặp khác `sequence_id` cho thấy:

- **28/28** query test có ít nhất một ảnh khác sequence trong 25 m. **18/28** có ít nhất một ảnh như vậy lệch từ 90° trở lên và **12/28** có ảnh lệch từ 150° trở lên. **17/28** có cả ứng viên lệch dưới 30° lẫn ứng viên lệch từ 90° trở lên. Các con số này đếm ứng viên GPS, chưa xác nhận có vùng ảnh chồng lấp. [Query test](../data/mapillary_hcm_vpr_v1/test_queries.csv) · [Database test](../data/mapillary_hcm_vpr_v1/test_database.csv)
- Có **3 sequence ID** xuất hiện ở cả train và test nếu tính cả query lẫn database, dù không có ID ảnh trùng giữa hai phần. Query và database test dùng chung **9 sequence ID**. Kết quả này cho thấy tách địa lý chưa đồng thời tách hết lượt chụp, và nếu đánh giá theo lượt chụp độc lập thì cần chặn ảnh tham chiếu cùng sequence khi tính top-k. [Train split](../data/mapillary_hcm_vpr_v1/train_split.csv) · [Query test](../data/mapillary_hcm_vpr_v1/test_queries.csv) · [Database test](../data/mapillary_hcm_vpr_v1/test_database.csv)
- Notebook baseline đã có hai cách chấm pilot theo `place_id` và theo UTM ≤25 m. Notebook fine-tune hiện chia ngẫu nhiên theo `place_id` trong manifest đầu vào, chọn checkpoint trên validation tự tạo và báo cáo theo `place_id`. Các notebook được kiểm tra không lưu output Recall. Dùng tập test cố định theo tuyến hoặc khu vực và lượt chụp để đánh giá checkpoint trước khi kết luận mức cải thiện. [Notebook baseline](../notebooks/03_hcm_evaluation/megaloc-baseline.ipynb) · [Notebook fine-tune](../notebooks/04_finetuning/megaloc-vietnam-finetune.ipynb)

Chỉ báo 1,8% trong log Kaggle được tính từ độ tương đồng embedding của MegaLoc trên các cặp lấy mẫu. Con số đó phản ánh phép kiểm tra nhất quán nội bộ theo mô hình và chưa phải tỷ lệ lỗi nhãn được xác nhận độc lập. [Log audit Kaggle](../logs/dataset_audit/log_check.txt)

## 4. Đề cương thí nghiệm đề xuất

**Tên đề tài**  
Đánh giá độ bền của MegaLoc trước thay đổi hướng nhìn và thiếu ảnh tham chiếu trên dữ liệu đường phố TP.HCM.

**Câu hỏi chính**  
Khi MegaLoc trả sai trên ảnh đường phố TP.HCM khác hướng, bao nhiêu truy vấn thiếu ảnh tham chiếu phù hợp và bao nhiêu truy vấn có ảnh đúng mà mô hình không đưa lên đầu? Với kho tham chiếu cố định, fine-tune cải thiện Recall@1 trên các tuyến và lượt chụp giữ riêng bao nhiêu?

**Giả thuyết kiểm chứng được**  
Bổ sung ảnh có hướng nhìn phù hợp sẽ tăng tỷ lệ query có tham chiếu hợp lệ. Trong nhóm đã có tham chiếu hợp lệ và chênh góc lớn, fine-tune với cặp khác hướng đã xác minh sẽ cải thiện Recall@1 so với MegaLoc pretrained trên cùng query và database. Nếu chênh lệch nhỏ hoặc không nhất quán giữa tuyến, kết quả vẫn cho biết nên ưu tiên dữ liệu tham chiếu hay thay đổi mô hình.

1. **Khóa giao thức và kiểm tra nhãn.** Chia train, validation và test theo cụm tuyến hoặc khu vực, đồng thời loại giao sequence giữa các phần. Trong test, query và ảnh tham chiếu của cùng vị trí đến từ lượt chụp khác nhau. Với một mẫu phân tầng, nhờ hai người xác minh độc lập theo phần cảnh tĩnh chung, cùng đoạn đường và dấu hiệu GPS bất thường, rồi ghi rõ ca mơ hồ. Dùng `heading` để tạo nhóm phân tích. Hướng la bàn chỉ là biến đại diện, vì độ chồng lấp còn phụ thuộc vị trí máy ảnh, trường nhìn và vật che khuất.
2. **Đo mô hình và tác động của kho ảnh.** Chạy MegaLoc pretrained và CliqueMining trên cùng bộ query. Thêm EigenPlaces hoặc SALAD nếu cần một đối chứng thứ ba. Trên tập query cố định, so sánh kho tham chiếu thiên một hướng và kho đa hướng, khớp số ảnh theo tuyến, mật độ lấy mẫu và thời gian chụp trong phạm vi có thể. Báo cáo riêng tỷ lệ query có ít nhất một tham chiếu hợp lệ và Recall@1 có điều kiện trên nhóm có tham chiếu hợp lệ. Để so mức thay đổi xếp hạng giữa hai kho, dùng thêm nhóm query có ảnh hợp lệ trong cả hai kho, giữ số ảnh âm tương đương. Phân tích top-10 để phân biệt thiếu ứng viên với xếp hạng sai.
3. **Đo fine-tune nếu có đủ dữ liệu độc lập.** Với cùng checkpoint khởi tạo, ngân sách train và kho tham chiếu test, so sánh pretrained, fine-tune theo `place_id` hiện tại và fine-tune theo cặp khác lượt chụp có thay đổi hướng đã được xác minh. Chọn checkpoint trên validation. Giữ test cố định cho lần đánh giá cuối. Khi chưa đủ ảnh có phần cảnh chung ở góc lớn, ưu tiên kết quả đánh giá và tránh gán tự động mọi cặp GPS gần nhau thành cặp dương cho train.

**Đầu ra đo lường.** Dùng R@1 theo GPS ≤25 m cho so sánh chính ở mức truy xuất vị trí thô, kèm R@5, R@10, phân bố sai số khoảng cách của top-1, và phân tích độ nhạy ở 10 m và 50 m. Với tập con có nhãn kiểm định, báo cáo thêm R@1 cho cặp có cảnh chung và số query đủ điều kiện. Xác định nhóm góc trên cặp tham chiếu hợp lệ theo giao thức đã khóa trước khi chạy mô hình, ví dụ dưới 30°, 30° đến dưới 90°, và từ 90° trở lên. Công bố mẫu số mỗi nhóm và chênh lệch R@1 theo điểm phần trăm. Với test đủ tuyến, lấy khoảng tin cậy 95% cho chênh lệch ghép cặp bằng bootstrap theo cụm tuyến hoặc lượt chụp để giữ tương quan giữa các ảnh gần nhau.

**Đóng góp dự kiến.** Một phép đánh giá tại TP.HCM có đối chứng về độ phủ hướng và kiểm định nhãn, kèm số liệu cho biết bổ sung ảnh tham chiếu và fine-tune giúp ở bước nào. Kết luận trước hết áp dụng cho các tuyến, lượt chụp và nguồn ảnh đã đánh giá. Đánh giá chéo Mapillary–KartaView hoặc chéo thành phố cần các tập giữ riêng tương ứng.

## Cách rà soát

Tra bài gốc và các nguồn sơ cấp theo các nhóm từ khóa MegaLoc, Ho Chi Minh City, Vietnam, Mapillary, viewpoint, GPS labels, re-ranking và VPR benchmark. Đã đọc các mục phương pháp, kết quả và hạn chế liên quan của MegaLoc, đối chiếu các nghiên cứu sát câu hỏi, rồi kiểm tra CSV, log và notebook tại workspace. Parallel CLI chưa có phiên xác thực nên nguồn được tra và đọc trực tiếp qua web. Đây là rà soát có trọng tâm và kiểm tra metadata, chưa chạy suy luận hay fine-tune trong lần nghiên cứu này.

Quy trình lập câu hỏi và đối chiếu nguồn sử dụng `research-grants` và `research-lookup`. Kassis, T., Agarwal, V., He, Y., Patel, D. và Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)
