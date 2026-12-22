# QKD / QuanTA Experiment Results

> **CẢNH BÁO NHÃN ADAPTER (2026-12-21) — chưa xác nhận bằng log.**
> Trong mọi commit trước `Fix adapter_type propagation into QuanTA backbone`, `utils/inc_net.py`
> không chuyển `adapter_type`/`quanta_*` vào backbone. Với code đó, config `adapter_type: "quanta"`
> dựng adapter **bottleneck** (1.189.632 tham số/task), không phải QuanTA (270.336). Đã tái lập bằng cách
> dựng backbone từ config cũ trên code cũ.
> Bằng chứng gián tiếp: (a) Q0/Q1/Q4 trùng nhau đến 2 chữ số; (b) QuanTA uniform không alignment
> 91.127% gần trùng bottleneck uniform của repo tham chiếu (91.134%, 3 seed), khác xa QuanTA tham chiếu (92.687%).
> **Chưa có log Kaggle nào trong repo** để đọc `Trainable params`. Cho tới khi đối chiếu log, mọi kết quả
> gắn nhãn "QuanTA" của repo này (bảng bên dưới và mục "Historical / mislabeled results") phải được coi là
> **nghi là bottleneck** và **không dùng để chứng minh QuanTA**. Kết luận về classifier alignment và routing
> không phụ thuộc loại adapter nên giữ nguyên. Không xóa dữ liệu nào.

Dataset: CUB-200-2011, ViT-B/16 IN21K, seed 1993 unless noted otherwise.
The 3-task runs use 20 initial classes and increments of 20 classes.

## Main results collected

| ID | Adapter | Router | Classifier alignment | Avg. accuracy | Forgetting | Status |
|---|---|---|---:|---:|---:|---|
| B0 | Bottleneck | Uniform | No | 90.20% | 10.20% | completed |
| B1 | Bottleneck | Uniform | Yes | ~96.46% | not recorded consistently | completed |
| U0 | Bottleneck | Quantum + utility | No | 87.639% | not recorded | completed |
| U1 | Bottleneck | Utility sharp | No | 84.59% final-stage | not recorded | completed |
| U2 | Bottleneck | Utility + score scale | No | 84.65% final-stage | not recorded | completed |
| A0 | Bottleneck | Uniform/quantum | Yes | 96.50%–96.77% stage values | 1.54% | completed |
| Q0 | QuanTA | Uniform | Yes | 96.50% | 1.54% | completed — ⚠ nhãn QuanTA nghi sai (bottleneck), chưa xác nhận bằng log |
| Q1 | QuanTA | Quantum | Yes | 96.50% | 1.54% | completed — ⚠ nhãn QuanTA nghi sai (bottleneck), chưa xác nhận bằng log |
| Q4 | QuanTA + functional signature | Uniform | Yes | 96.50% | 1.54% | completed; representation not exercised by uniform router — ⚠ nhãn QuanTA nghi sai (bottleneck), chưa xác nhận bằng log |
| Q2 | QuanTA | Uniform | No | pending | pending | next run |
| Q3 | QuanTA | Quantum | No | pending | pending | next run |
| Q5 | QuanTA | Uniform | No | 91.127% | 5.17% | completed; Git-style reproduction — ⚠ nhãn QuanTA nghi sai (bottleneck), chưa xác nhận bằng log |
| Q6 | QuanTA | Quantum | No | 91.087% | 5.26% | completed; Git-style reproduction — ⚠ nhãn QuanTA nghi sai (bottleneck), chưa xác nhận bằng log |

## QuanTA reference repository results

These are results reported in `Q-KD-TA` and use a different pipeline, so they
must not be compared directly with the alignment-enabled runs above.

| Adapter | Router | Seeds | Average accuracy | Forgetting |
|---|---|---:|---:|---:|
| Bottleneck | Uniform | 1993/94/95 | 91.134% mean | 5.993% mean |
| QuanTA | Uniform | 1993/94/95 | 92.687% mean | 6.962% mean |
| QuanTA | Quantum | 1993 | 93.343% | 5.120% |

## Interpretation

- Classifier alignment is currently the largest measured source of accuracy gain.
- QuanTA is approximately tied with the bottleneck adapter when alignment is on.
- Quantum routing remains close to uniform in the current implementation.
- Utility routing has non-zero gradients but has not improved final accuracy.
- Oracle results use test labels and are diagnostics only, not deployable results.

## Output files

- `results/router_oracle_3task_seed1993.json`
- `results/router_utility_3task_seed1993.json`
- `results/qkd_utility_sharp_3task.json` (Kaggle output)
- `results/qkd_utility_sharp_scaled_3task.json` (Kaggle output)
- `results/qkd_classifier_alignment_3task.json` (Kaggle output)
- `results/qkd_alignment_utility_3task.json` (Kaggle output)

Kaggle outputs should be copied into `results/` after each run before making
the next comparison.

## Trạng thái kết quả sau phát hiện lỗi adapter_type


| Kết quả | Trạng thái |
|---|---|
| 96.4–96.5% trước commit `40b0bf0` | Nghi là bottleneck + classifier alignment. Giữ như kết quả lịch sử của pipeline có alignment, **chưa dùng làm bằng chứng cho QuanTA** |
| 92.1–92.35% không alignment (chạy trước bản sửa) | Chưa đủ để xác nhận là QuanTA |
| Q-KD-TA reference ≈ 92.687% | Đáng tin hơn: code của repo tham chiếu có forward `adapter_type` |
| Các lần chạy sau `40b0bf0` | Có thể dùng để xác nhận QuanTA, nhưng **bắt buộc có dòng `[RUN_INFO]`** trong log |

Câu dùng trong báo cáo: "Các kết quả 96.4–96.5% được giữ lại như kết quả lịch sử của pipeline có classifier
alignment, nhưng chưa được dùng làm bằng chứng cho QuanTA cho đến khi xác nhận `adapter_type` trong log. Do lỗi
truyền cấu hình, các kết quả này có khả năng thực chất sử dụng bottleneck adapter."

Cách xác nhận: dòng `[RUN_INFO]` là một dòng JSON (không phải nhiều dòng `key=value`), chứa `adapter_class`
(`QuanTAAdapter` hay `Adapter`) và `adapter_params_current` (270336 hay 1189632). Không dựa vào tổng
`trainable_params`, vì nó còn gồm head, QGTM và các thành phần khác.


**Bằng chứng mới (night-1, có `[RUN_INFO]`, seed 1993):** bottleneck + alignment = 96.57 / forgetting 2.06, QuanTA + alignment = 96.16–96.34 / 1.80–2.66. Số cũ "QuanTA" 96.50 / 1.54 gần bottleneck hơn, phù hợp giả thuyết nhãn sai. Riêng số không alignment cũ (91.1) không khớp cả bottleneck mới (91.8 trung bình 3 seed) lẫn QuanTA mới (92.8), nên vẫn chưa kết luận được. Số hợp lệ: `results/night1_comparison_3task.md`.
