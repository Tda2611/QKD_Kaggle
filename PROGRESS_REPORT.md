# Báo cáo tiến độ QKD–QuanTA trên CUB-200-2011

## 1. Mục tiêu

Xây dựng pipeline class-incremental learning trên CUB-200-2011 với ViT-B/16 IN21K, adapter riêng cho từng task và quantum task routing.

Cấu hình chính: 20 lớp ban đầu, mỗi task thêm 20 lớp, seed 1993, 20 epoch/task, batch size 32 và SGD.

## 2. Phương pháp

```text
ViT-B/16 IN21K → task-specific adapter bank → QKD (CE + KD)
→ SVD hoặc functional QuanTA signature → QGTM/uniform routing
→ adapter fusion → classifier alignment
```

Đã triển khai QKD với adapter theo task, knowledge distillation, QGTM khả vi, SVD task representation, weighted fusion, accuracy matrix và forgetting.

Đã thêm utility-aware routing: utility của adapter được tính bằng CE trên nhãn train, sau đó dùng `softmax(-CE / temperature)` làm target cho router. Có diagnostic theo mẫu, utility gradient và oracle upper-bound.

Đã port QuanTA adapter với tensor dimensions `(8, 8, 12)`, ba gates `(0,1), (1,2), (0,2)` và zero-update initialization. QuanTA bật bằng `adapter_type: quanta`.

Đã thêm functional task signature, được tạo từ phản ứng của QuanTA adapter trên probe cố định thay cho SVD task representation.

## 3. Classifier alignment

Sau mỗi task, code tính mean/covariance feature theo lớp, sinh feature Gaussian giả lập và huấn luyện lại classifier head. Mục tiêu là giảm classifier bias giữa lớp cũ và lớp mới.

## 4. Kết quả

| Phương pháp | Average Accuracy | Forgetting |
|---|---:|---:|
| QuanTA + uniform, không alignment | 91.127% | 5.17% |
| QuanTA + quantum, không alignment | 91.087% | 5.26% |
| QuanTA + uniform + alignment | 96.50% | 1.54% |
| QuanTA + quantum + alignment | 96.50% | 1.54% |

Classifier alignment tạo cải thiện khoảng **+5.37 điểm** so với QuanTA không alignment. Quantum routing hiện chưa vượt uniform vì alpha gần uniform và routing accuracy gần mức ngẫu nhiên.

## 5. Kết luận

- Thành phần đóng góp rõ nhất hiện tại là classifier alignment.
- QuanTA có accuracy tương đương hoặc nhỉnh hơn bottleneck trong cấu hình hiện tại.
- QGTM/SVD routing chưa chứng minh được lợi ích riêng.
- Utility routing có gradient nhưng chưa tạo gain accuracy.
- Functional signature đã tích hợp; cần chạy bản functional + quantum để đánh giá đúng.

## 6. Hướng cải tiến

Hướng phù hợp tiếp theo là Local Classifier Alignment (LCA):

```text
QuanTA/QKD + Gaussian alignment + local robustness loss quanh class prototype
```

Khác với alignment hiện tại chỉ dùng CE trên feature Gaussian, LCA thêm perturbation quanh prototype và phạt classifier nếu loss thay đổi quá mạnh.

Các ablation cần chạy:

1. QuanTA + alignment hiện tại.
2. QuanTA + LCA.
3. QuanTA + LCA + uniform routing.
4. QuanTA + LCA + quantum routing.

## 7. Định vị đóng góp

Classifier alignment hiện tại là thành phần hỗ trợ, không nên coi là novelty chính. Đóng góp có thể phát triển theo hướng **local-robust classifier alignment for QuanTA-based class-incremental learning** hoặc **functional utility-aware routing for task-specific QuanTA adapters**.

Mọi so sánh cuối cần dùng cùng seed, split, số task và epoch, đồng thời báo cáo accuracy, forgetting, trainable parameters, memory và inference time.
