# Báo cáo tiến độ: cải tiến adapter tensor trong khung QKD cho học tăng dần theo lớp

Ngày báo cáo: 23/12/2026. Mọi số liệu dưới đây dùng backbone ViT-B/16 (IN21K), seed 1993 nếu không ghi khác. Kết quả có nhiều seed được ghi rõ.

## 1. Tóm tắt trong 5 dòng

1. Chưa có phương pháp mới nào của nhóm làm tăng độ chính xác so với đường cơ sở.
2. Đã chứng minh được: QuanTA (adapter tensor) đạt độ chính xác ngang adapter bottleneck chỉ với 22.7% số tham số (CUB, 3 seed).
3. Đã xác định được nguồn lỗi chính: các block của các task khác nhau không được cân chỉnh logit với nhau. Alignment sửa được (tăng khoảng 10 điểm ở task cuối trên ImageNet-A) nhưng đó là kỹ thuật có sẵn.
4. Router lượng tử (QGTM) trong cấu hình của ta không phân hóa task: trọng số luôn bằng 1/t, kết quả giống hệt trộn đều.
5. Gộp T adapter thành một lượt suy luận giữ nguyên độ chính xác (lệch tối đa 0.55 điểm), chi phí suy luận giảm T lần. Đây là kết quả về chi phí, không phải về độ chính xác.

## 2. Bối cảnh và mục tiêu

Bài toán: học tăng dần theo lớp, không lưu lại mẫu cũ. QKD dùng mỗi task một adapter riêng, trộn các adapter bằng bộ định tuyến lượng tử mô phỏng (QGTM) và chưng cất tri thức giữa các adapter. QuanTA là adapter có cấu trúc tensor: vector ẩn được chia thành các trục, rồi áp dụng các cổng hai trục, có thể gộp vào trọng số. Mục tiêu: dùng QuanTA thay adapter bottleneck trong QKD, và tìm hướng cải tiến đủ mạnh cho một bài báo.

Hai bài liên quan tìm thấy khi khảo sát:
- NoTA (2026): adapter tensor dạng MPO cho học tăng dần không cần lưu mẫu, gộp mọi cập nhật thành một đường suy luận, có chuẩn hóa tổng (GlobalNorm) và cận lý thuyết về quên. Trùng một phần với hướng của ta.
- MoTE: adapter theo task kết hợp bộ phân loại prototype, đạt kết quả tốt trên ImageNet-A.

## 3. Đã làm

- Sửa lỗi cấu hình khiến nhiều lần chạy trước được gắn nhãn QuanTA nhưng thực chất chạy adapter bottleneck. Các kết quả cũ đã được gắn cảnh báo.
- Chạy các thí nghiệm hợp lệ có kiểm tra tự động (đúng loại adapter, smoke test): 3 task trên CUB (3 seed) và ImageNet-A (3 và 5 task).
- Viết các công cụ chẩn đoán: tách lỗi thành "chọn sai block" và "đoán sai lớp trong block", đo thang logit từng block, lưu logit để so sánh các cách hiệu chỉnh ngoại tuyến, và so các luật trộn adapter trên cùng một bộ adapter.
- Đọc và kiểm tra bằng số các mệnh đề lý thuyết quanh NoTA (tổng hợp ở LY_THUYET.md).

## 4. Kết quả

### 4.1 QuanTA so với bottleneck (CUB, 3 task, 3 seed)

| Adapter | Số tham số | Độ chính xác, không align | Độ chính xác, có align |
|---|---|---|---|
| QuanTA | 270,336 | 92.79 | 96.43 |
| Bottleneck | 1,189,632 | 91.77 | 96.46 |

QuanTA ổn định hơn giữa các seed khi không align. Khi có align, hai adapter ngang nhau (chênh theo cặp seed nhỏ hơn 0.25 điểm, nhỏ hơn nhiều so với độ lệch giữa các seed khoảng 1.7 điểm). Các biến thể gate, gelu, warm-start không tốt hơn: gate hơn ở seed 1993 nhưng mất ở hai seed sau (trung bình 3 seed 92.43 so với 92.79).

### 4.2 Nguồn lỗi chính nằm ở cân chỉnh giữa các block

Trên CUB, khi chọn đúng block thì độ chính xác trong block đạt khoảng 97% ở mọi run. Phần mất điểm là chọn nhầm block (độ chính xác chọn task khoảng 90.7% với QuanTA, 87.6% với bottleneck, và 97.1% khi có alignment).

Trên ImageNet-A (3 task, task cuối):

| Run | Độ chính xác | Chọn đúng task | Đúng lớp trong block đúng |
|---|---|---|---|
| QuanTA, không align | 64.17 | 72.07 | 80.36 |
| Bottleneck, không align | 60.53 | 71.66 | 76.52 |
| QuanTA có align | 74.09 | 81.98 | 84.41 |
| Backbone đóng băng + prototype (đối chứng) | 65.39 | không áp dụng | không áp dụng |

- Alignment tăng cả chọn task (+9.9) lẫn độ chính xác trong block (+4.0).
- Khi không có alignment, adapter không hơn backbone đóng băng (64.2 so với 65.4). Có alignment thì hơn 8.7 điểm.
- Các mẫu của task sau bị kéo về block của task đầu (khoảng 17 đến 24%).
- Chỉnh co giãn và dịch tốt nhất theo từng block, khớp trực tiếp trên tập test (đây là mức trần dùng để chẩn đoán, không phải phương pháp dùng được), chỉ tăng thêm 1 đến 2.6 điểm so với alignment tăng 9.9. Vậy chỉnh thang theo từng block không đủ thay alignment.

### 4.3 Router lượng tử và gộp adapter (ImageNet-A, 5 task, task cuối, độ chính xác đầu phân loại)

| Run | Router T lượt | Trộn đều T lượt | Gộp trung bình 1 lượt | Gộp GlobalNorm 1 lượt | Gộp tổng 1 lượt |
|---|---|---|---|---|---|
| Router lượng tử, không align | 54.22 | 54.22 | 53.85 | 53.25 | 18.55 |
| Trộn đều, không align | 53.13 | 53.13 | 52.77 | 52.29 | 16.39 |
| Trộn đều, có align | 68.43 | 68.43 | 68.19 | 68.92 | 18.07 |

- Router không học được gì: trọng số trung bình luôn bằng 1/t (0.1997 đến 0.2002 khi t = 5) và độ chính xác định tuyến 17.7 đến 22%, ngang ngẫu nhiên.
- Gộp trung bình một lượt lệch tối đa 0.55 điểm so với chạy T lượt, giảm chi phí suy luận T lần.
- GlobalNorm không hơn phép trung bình một cách nhất quán (chênh từ -1.6 đến +0.7). Cộng thẳng không chuẩn hóa thì sụp đổ.

## 5. Điều cần nói thẳng

- Mọi số liệu ở mục 4.2 và 4.3 mới chỉ có 1 seed. Chênh dưới khoảng 1 đến 2 điểm chưa kết luận được.
- Mọi run adapter từ trước đến đêm 6 dùng trộn đều, QGTM chưa từng được huấn luyện. Trường độ chính xác định tuyến trong các summary cũ (34.74 và 36.23) không đo router lượng tử. Cấu hình huấn luyện router đúng bài gốc (`historical_only`) chưa được thử.
- ImageNet-A chia 80/20 ngẫu nhiên theo lớp, không phải split chính thức, nên số không so trực tiếp với bài báo khác được.
- Phần gộp một lượt không mới so với NoTA. Phần lý thuyết mới kiểm bằng số ở mức đại số, chưa có định lý riêng cho QuanTA.

## 6. Kết luận và hướng tiếp theo

Hiện chưa có cải tiến làm tăng độ chính xác. Có hai kết quả hữu ích: QuanTA tiết kiệm tham số mà không mất độ chính xác, và trong cấu hình hiện tại router lượng tử không đóng góp so với trộn đều, gộp một lượt cũng không mất độ chính xác.

Đề xuất bước tiếp:

1. Chạy thêm seed 1994 và 1995 cho cặp QuanTA và bottleneck trên ImageNet-A, và cho router so với trộn đều (khoảng 3 đến 4 giờ GPU), để biết các khác biệt có lặp lại không.
2. Thử router theo chế độ `historical_only` của bài gốc, để kết luận về QGTM được công bằng.
3. Tìm cơ chế dựng sẵn trong kiến trúc để thay alignment (nguồn tăng chính hiện nay), vì chỉnh thang theo từng block đã được chứng minh là không đủ. Đây là hướng duy nhất còn lại có khả năng tăng độ chính xác, cần ý tưởng mới.
4. Huấn luyện thẳng theo luật gộp (kiểu NoTA) thay vì gộp sau huấn luyện, và đo trên chuỗi dài hơn (10 đến 20 task) nơi chi phí T lượt bắt đầu đáng kể.

## 7. Tài liệu đi kèm trong repo

- LY_THUYET.md: các mệnh đề lý thuyết và mức độ chắc chắn của từng cái.
- results/night6_night7_comparison.md và results/night3_night4_comparison.md: bảng số liệu đầy đủ.
- results/night2_comparison_3task.md: các seed của CUB.
