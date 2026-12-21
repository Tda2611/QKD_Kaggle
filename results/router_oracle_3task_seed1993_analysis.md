# Phân tích router và oracle trên CUB, 3 task

Nguồn: `router_oracle_3task_seed1993.json`, seed 1993, 20 epoch/task, pretrained ViT, 20 lớp/task, huấn luyện fused quantum. Các router được đánh giá trên cùng adapter bank sau mỗi task. Đây là kết quả một lần chạy, chưa phải benchmark 10 task.

| Sau task | Uniform fusion | Quantum fusion | Quantum argmax | Mahalanobis fusion | Mahalanobis argmax | Oracle min CE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 97,13 | 97,13 | 97,13 | 97,13 | 97,13 | 97,13 |
| 1 | 92,41 | 92,41 | 92,32 | 92,41 | 92,32 | 92,67 |
| 2 | 87,40 | 87,40 | 87,46 | 87,40 | 87,64 | 88,28 |

Các giá trị là top-1 %. Ở task 2, Mahalanobis nhận diện task 65,79%, quantum 36,20%. Quantum có mean max alpha 0,3352 và entropy 1,098585 nats, sát uniform 1/3 và ln(3). Cả hai phương án fusion không thay đổi dự đoán nào so với uniform; argmax thay đổi lần lượt 0,293% và 0,703% dự đoán so với fusion. Đây là các quan sát của lần chạy này, không chứng minh nguyên nhân duy nhất.

Oracle min CE dùng nhãn test, không phải phương pháp suy luận hợp lệ. Ở task 2 oracle đạt 88,28%, hơn uniform 0,88 điểm phần trăm và hơn Mahalanobis argmax 0,64 điểm. `any_adapter_correct_top1` đạt 88,28% là trần theo khả năng chọn một adapter đơn cho từng mẫu bằng nhãn, không phải trần của mọi phương pháp fusion.

Kết quả gợi ý các adapter đơn có thể khác nhau về hiệu quả trên một số mẫu, song khoảng cách top-1 nhỏ trong lượt này. Chưa thể kết luận utility routing sẽ đạt oracle, cải thiện có ý nghĩa thống kê, hay nguyên nhân chỉ nằm ở routing. Cần nhiều seed, kiểm tra utility trên train và so sánh router cổ điển/quantum với cùng điều kiện. Các siêu tham số phải chọn bằng validation, không dùng test.
