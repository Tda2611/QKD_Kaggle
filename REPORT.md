# Báo cáo tiến độ tái hiện QKD

## 1. Mục tiêu

Dự án nhằm tái hiện phương pháp QKD cho bài toán Continual Learning trên CUB-200-2011 theo thiết lập B0-Inc20, sử dụng ViT-B/16 pretrained và adapter lượng tử theo từng task.

Repository hiện tại gồm code gốc, các thành phần bổ sung theo paper và pipeline QKD lấy làm tham chiếu từ QuantumCIL.

## 2. Trạng thái hiện tại

Đã tích hợp:

- ViT-B/16 IN21K.
- Adapter riêng cho từng task.
- Quantum task identifier.
- Anchor/fidelity routing làm fallback.
- SVD task embedding.
- SVD quantum task state cho train và inference.
- Weighted KL distillation.
- Sparsity loss theo công thức `||alpha||_1`.
- Classifier alignment.
- CUB B0-Inc20 loader.
- Lưu checkpoint từng task.
- Evaluation Accuracy và Forgetting.
- Smoke test CPU.

Chưa hoàn tất:

- Chạy full CUB bằng GPU Kaggle với bản QKD mới.

## 3. Các phiên bản đã chạy

## 3.0. Code gốc từ repository ban đầu

Repository ban đầu là code `quan_adapter` của tác giả. Luồng chính gồm:

- ViT-B/16 pretrained.
- Một adapter cho mỗi task.
- Train adapter ở stage 1.
- Train quantum identifier bằng anchor/fidelity ở stage 2.
- Classifier alignment sau mỗi task.
- Đánh giá CNN Accuracy và Forgetting.

Code gốc chưa có đầy đủ các thành phần QKD của paper:

- Chưa có SVD task embedding.
- Chưa có SVD quantum task state.
- Chưa có weighted KL distillation theo task relevance.
- Chưa có sparsity component theo paper.
- Chưa có weighted SVD-based routing.

Trong repo hiện tại, code gốc vẫn được giữ ở model `quan_adapter`. Bản QKD mới nằm riêng ở model `qkd`, không ghi đè baseline.

## 3.1. Hai lần chạy trước trên Kaggle

### Lần 1: Baseline v1

Mục đích: chạy pipeline gốc để có mốc so sánh.

- Config: `exps/cub/baseline.json`.
- `paper_mode = false`.
- Dataset: CUB-200-2011.
- Thiết lập: B0-Inc20.
- Seed: 1993.
- Epoch: 20/task.
- Batch size: 32.
- Optimizer: SGD.
- Scheduler: Cosine.

Kết quả:

- Average Accuracy: `92.557%`.
- Accuracy task cuối: khoảng `88.25%`.
- Forgetting: `3.8789`.

File kết quả: `results/baseline_v1.json`.

### Lần 2: Paper v1

Mục đích: bật các thành phần paper đã tích hợp vào model cũ để so sánh với baseline.

- Config: `exps/cub/paper_v1.json`.
- `paper_mode = true`.
- Weighted KL distillation: bật.
- Sparsity component: bật.
- Dataset và seed giữ nguyên baseline.

Kết quả:

- Average Accuracy: khoảng `92.553%`.
- Accuracy task cuối: khoảng `88.61%`.
- Forgetting: `3.4344`.

File kết quả: `results/paper_v1.json`.

So sánh nhanh:

- Average Accuracy gần như không đổi giữa baseline và paper_v1.
- Forgetting giảm từ `3.8789` xuống `3.4344`.
- Đây là kết quả tích cực về giữ kiến thức cũ, nhưng chưa đủ để kết luận paper được tái hiện vì SVD quantum task state chưa được dùng trong hai lần chạy này.

### 3.1. Baseline

File kết quả: `results/baseline_v1.json`

- `paper_mode = false`
- Dataset: CUB-200-2011, B0-Inc20
- Seed: 1993
- Average Accuracy: `92.557%`
- Accuracy task cuối: khoảng `88.25%`
- Forgetting: `3.8789`

### 3.2. Paper v1

File kết quả: `results/paper_v1.json`

- `paper_mode = true`
- Weighted KL và sparsity component đã bật
- Dataset: CUB-200-2011, B0-Inc20
- Seed: 1993
- Average Accuracy: khoảng `92.553%`
- Accuracy task cuối: khoảng `88.61%`
- Forgetting: `3.4344`

### 3.3. QKD SVD quantum routing

Config: `exps/cub/qkd.json`

Các thành phần mới:

```text
task feature
→ SVD task embedding
→ reconstruct feature 768 chiều
→ quantum task state
→ fidelity với quantum state của sample
→ alpha/routing
→ weighted KL distillation
```

Bản này mới được kiểm thử bằng smoke dataset. Chưa có kết quả CUB thật nên chưa được dùng để kết luận cải thiện so với baseline.

### 3.4. Paper v2 với learning rate 0.05

Đây là lần chạy CUB đầy đủ mới nhất, dùng `paper_v2_lr005.json`, `paper_mode = true` và `init_lr = 0.05`.

- Đã hoàn thành đủ 10 task.
- Average Accuracy: `92.502%`.
- Accuracy cuối trên toàn bộ CUB: `88.85%`.
- Accuracy task mới cuối: `86.96%`.
- Accuracy các task cũ cuối: `89.06%`.
- Top-5 cuối: `98.46%`.
- Task routing correct: `89.8171%`.
- Task routing accuracy: `97.8771%`.
- Forgetting: `3.18`.

Đường Accuracy top-1:

```text
[97.30, 96.60, 95.08, 93.83, 92.89,
 91.11, 90.01, 89.69, 89.66, 88.85]
```

So với `paper_v1`:

- Average Accuracy: giảm nhẹ từ khoảng `92.553%` xuống `92.502%`.
- Forgetting: giảm từ `3.4344` xuống `3.18`.
- Learning rate `0.05` giúp giảm forgetting nhưng chưa làm tăng Average Accuracy.

File kết quả: `results/paper_v2_lr005.json`.

### 3.5. QKD hybrid routing v2

Lần chạy này dùng model `qkd` với:

- `init_lr = 0.05`.
- `routing_mode = hybrid`.
- `infer_mode = fuse`.
- SVD quantum task-state fidelity kết hợp anchor fidelity.
- Đã hoàn thành đủ 10 task CUB.

Kết quả:

- Average Accuracy: `93.063%`.
- Forgetting: `4.3344`.
- Routing task 0: `100.00%`.
- Routing task 9: `9.20%`.

Routing theo task:

```text
[100.00, 46.77, 32.86, 25.04, 18.96,
 16.39, 13.55, 13.02, 10.84, 9.20]
```

Kết luận: hybrid routing chưa giải quyết được hiện tượng routing collapse. Accuracy vẫn cao hơn `paper_v2_lr005`, nhưng forgetting cao hơn và routing cuối gần mức đoán ngẫu nhiên. Bản này được lưu để phân tích, chưa phải kết quả cải tiến chính thức.

File kết quả: `results/qkd_hybrid_lr005_routing_failed_v2.json`.

## 4. Kết quả kiểm thử code

### 4.1. Compile và unit test

Đã kiểm tra thành công:

- Compile `main.py`, `trainer.py`, `backbone`, `models`, `utils`, `tools`.
- SVD embedding có kích thước đúng.
- Quantum SVD task-state fidelity chạy được.
- Không xuất hiện NaN/Inf trong unit test.

### 4.2. Smoke test

Smoke test dùng dữ liệu giả:

- 3 task.
- 5 class/task.
- 1 epoch/task.
- CPU.

Kết quả gần nhất:

```text
Average Accuracy: 40.00%
Accuracy task cuối: 46.67%
Forgetting: 0.00%
Routing accuracy: 64.44%
```

Đây chỉ là test pipeline, không phải kết quả benchmark. Dữ liệu giả ngẫu nhiên nên Accuracy thấp là bình thường.

Các kiểm tra quan trọng đã đạt:

- `A1` khớp chính xác với `train.log`.
- Hai lần chạy smoke cho cùng kết quả.
- Các checkpoint task được tạo.
- Các báo cáo evaluation A1–A11 được sinh.

Một số lần smoke test trước đó dừng ở bước in báo cáo do lỗi Unicode trên Windows CP1252. Các lỗi output này đã được sửa trong thư mục `tools/`; không phải lỗi của mô hình.

## 5. Những gì chưa hoàn tất

### 5.1. Chưa chạy full CUB cho bản mới

Cần chạy trên Kaggle với:

- CUB thật.
- ViT pretrained thật.
- GPU.
- 10 task theo B0-Inc20.
- 20 epoch/task.

### 5.2. Chưa xác nhận reproduction với paper

Chưa thể khẳng định kết quả khớp paper vì còn thiếu:

- Full CUB benchmark.
- Nhiều seed.
- Đối chiếu Accuracy và Forgetting với bảng paper.
- Xác nhận chính xác checkpoint và hyperparameter gốc.

### 5.3. Learning rate

Các lần chạy baseline/paper trước dùng `init_lr = 0.008`. Config QKD hiện tại cũng đang dùng giá trị này. Nếu paper yêu cầu `0.05`, cần chạy thêm một config riêng để so sánh công bằng.

## 6. Cách chạy bản QKD trên Kaggle

Sau khi clone repository và add dataset/checkpoint vào Kaggle:

```python
%cd /kaggle/working/QKD_Kaggle
!pip install -q -r requirements.txt
!python main.py --config exps/cub/qkd.json
```

Đảm bảo checkpoint được khai báo, ví dụ:

```python
import os
os.environ["QKD_WEIGHTS"] = "/kaggle/input/<vit-checkpoint>/model.safetensors"
```

Dataset CUB phải có đường dẫn phù hợp với loader, thường là:

```text
/kaggle/input/<dataset>/CUB_200_2011/
```

## 7. Các dòng kết quả cần lưu

Sau khi chạy xong, cần lưu các dòng sau:

```text
Average Accuracy (CNN): ...
Accuracy Matrix (CNN):
Forgetting (CNN): ...
Routing accuracy (task id): ...
```

Kết quả nên được lưu thành file JSON riêng, ví dụ:

```text
results/qkd_svd_v1.json
```

## 8. Kết luận hiện tại

Code đã chạy ổn ở mức compile, unit test và smoke pipeline. Các thành phần chính của QKD, gồm SVD task embedding, quantum task state, quantum fidelity routing và weighted KL distillation, đã được tích hợp.

Tuy nhiên, bản tái hiện chưa được xác nhận bằng full CUB benchmark. Bước quan trọng tiếp theo là chạy `exps/cub/qkd.json` trên Kaggle, lưu JSON kết quả và so sánh trực tiếp với `baseline_v1.json` và `paper_v1.json`.

**Đánh giá hiện tại:**

```text
Code status: chạy được
Smoke test: đạt các kiểm tra lõi
Full CUB QKD: chưa chạy
Paper reproduction: chưa xác nhận hoàn toàn
```
