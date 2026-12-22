# Báo cáo cập nhật QKD–QuanTA trên CUB-200-2011

> **Cảnh báo (cập nhật 2026-12):** mọi kết quả gắn nhãn "QuanTA" trong file này đến từ trước commit `40b0bf0`, khi `adapter_type` không được truyền vào backbone. Chúng nghi là **bottleneck adapter** và không dùng làm bằng chứng cho QuanTA. Số QuanTA đã xác nhận (có `[RUN_INFO]`): xem `results/night1_comparison_3task.md`.

## Mục tiêu

Xây dựng class-incremental learning với ViT-B/16-IN21K, QuanTA adapter riêng theo task và quantum task routing. Cấu hình chuẩn: 20 lớp ban đầu, tăng 20 lớp/task, seed 1993, 20 epoch/task, batch size 32, SGD.

## Kiến trúc hiện tại

```text
Image → ViT-B/16-IN21K (frozen)
      → QuanTA adapter bank (12 blocks, tensor dims 8×8×12)
      → SVD hoặc functional task representation
      → Quantum QGTM router (projection + RY/RZ + CNOT)
      → alpha-weighted adapter fusion
      → classifier head
      → classifier alignment sau mỗi task
```

Inference không dùng task label. Task label chỉ được dùng trong training của bản supervised routing mới.

## Loss hiện tại

```text
L = L_CE + λ_KD L_KD + λ_sparse L_sparse
    + λ_route L_supervised_route
```

`L_supervised_route` là cross-entropy giữa task score và task ID hiện tại, với `lambda_route = 0.2`. Mục đích là giúp QGTM thoát trạng thái uniform. Khi inference, loss này không được sử dụng.

## Thành phần đã triển khai

- ViT-B/16-IN21K pretrained checkpoint.
- Bottleneck adapter và QuanTA tensorized adapter.
- QKD: CE, KD và sparsity loss.
- SVD task representation và functional signature từ phản ứng của QuanTA operator.
- Quantum QGTM router, uniform baseline và weighted fusion.
- Utility-aware routing, diagnostics và oracle analysis.
- Classifier alignment bằng feature mean/covariance.
- Accuracy matrix, average accuracy, forgetting và checkpoint/log saving.
- Smoke test, gradient diagnostics và guard chống loader rỗng.

## Lỗi đã sửa

Vòng lặp train từng bị thụt lề sai, làm `Loss=0`, `Train_accy=nan`, `Throughput=0`. Đã sửa loss/backward/optimizer vào đúng vòng lặp `train_loader`, thêm kiểm tra loader rỗng, giảm DataLoader workers mặc định từ 8 xuống 4 và truyền đúng `QKD_DATA_ROOT`.

## Kết quả hiện tại

| Phương pháp | Average Accuracy | Forgetting |
|---|---:|---:|
| QuanTA + uniform, không alignment | 91.127% | 5.17% |
| QuanTA + quantum, không alignment | 91.087% | 5.26% |
| QuanTA + alignment | **96.50%** | **1.445–1.54%** |
| Functional + quantum routing + alignment | 96.403% | 2.05% |

Bản functional quantum mới nhất:

```text
Task 0: 97.13%
Task 1: 96.77%
Task 2: 95.31%
Average: 96.403%
Forgetting: 2.05%
```

## Phân tích

Classifier alignment hiện là thành phần đóng góp lớn nhất. Functional quantum routing chạy đúng nhưng chưa tạo gain riêng vì alpha gần uniform:

```text
Task 1: [0.5001, 0.4999]
Task 2: [0.3335, 0.3331, 0.3334]
```

Routing accuracy khoảng 48.5% ở Task 1 và 36.0% ở Task 2. Do đó QGTM hiện chưa phân biệt task tốt hơn uniform fusion.

## Hướng đang làm

```text
Task-Supervised Quantum Routing for QuanTA Adapters
```

Config mới:

```text
exps/cub/quanta_functional_quantum_supervised_route_3task.json
```

Commit mới nhất:

```text
f2b74ac Add supervised quantum task routing loss
```

Thí nghiệm cần so sánh cùng seed/split/epoch:

1. QuanTA + QKD + alignment.
2. QuanTA + quantum routing.
3. QuanTA + supervised quantum routing.
4. Bản 3 + utility loss.

## Kết luận

Pipeline đã chạy end-to-end trên Kaggle. Kết quả tốt nhất là `96.50%` accuracy với forgetting khoảng `1.45%`. Quantum routing hiện chưa chứng minh được cải thiện; bản supervised routing là thí nghiệm tiếp theo để kiểm tra khả năng học task-specific routing của QGTM.
