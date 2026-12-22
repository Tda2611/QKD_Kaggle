# Báo cáo nghiên cứu: QKD + QuanTA Adapter + Quantum Task Routing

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

## 1. Tóm tắt dễ hiểu

Mục tiêu của dự án là huấn luyện một mô hình nhận dạng chim theo từng giai đoạn. Ban đầu mô hình học 20 loài chim, sau đó tiếp tục học thêm 20 loài mới ở mỗi task.

Vấn đề là khi học loài mới, mô hình thường quên các loài cũ. Hiện tượng này gọi là **catastrophic forgetting**.

Dự án sử dụng:

```text
ViT-B/16-IN21K
    + adapter riêng cho từng task
    + QKD để giữ kiến thức cũ
    + QuanTA để tạo adapter tensorized
    + quantum router để chọn/fuse adapter
    + classifier alignment để giảm bias của classifier
```

Hướng cải tiến hiện tại là dạy quantum router nhận biết task bằng `supervised routing loss`, nhưng khi đánh giá vẫn không cung cấp task label cho mô hình.

---

## 2. Bài toán class-incremental learning

Dataset CUB-200-2011 có 200 lớp chim. Thay vì cho mô hình học cả 200 lớp cùng lúc, dữ liệu được chia tuần tự:

```text
Task 0: lớp 0–19
Task 1: lớp 20–39
Task 2: lớp 40–59
...
Task 9: lớp 180–199
```

Sau khi học xong một task, mô hình chuyển sang task tiếp theo. Trong quá trình đó, mô hình phải:

1. Học tốt các lớp mới;
2. Giữ được kiến thức của các lớp cũ;
3. Không cần lưu lại toàn bộ dữ liệu cũ.

Hai chỉ số quan trọng:

### Average Accuracy

Độ chính xác trung bình trên tất cả các lớp đã học sau task cuối.

```text
Average Accuracy càng cao càng tốt.
```

### Forgetting

Đo mức độ accuracy của các task cũ bị giảm sau khi học task mới.

```text
Forgetting càng thấp càng tốt.
```

Ví dụ, forgetting `2%` nghĩa là accuracy cũ giảm trung bình khoảng 2 điểm phần trăm.

---

## 3. Backbone ViT

Backbone là ViT-B/16-IN21K pretrained.

```text
Ảnh 224×224
    ↓
Patch embedding
    ↓
12 transformer blocks
    ↓
Feature vector 768 chiều
```

Phần lớn backbone được đóng băng để giảm số lượng tham số cần train. Chỉ adapter, classifier và một số module routing được cập nhật.

Ưu điểm:

- giảm chi phí huấn luyện;
- giữ lại kiến thức pretrained;
- phù hợp với continual learning vì mỗi task chỉ cần học phần nhỏ.

---

## 4. Adapter là gì?

Adapter là một module nhỏ được chèn vào transformer block. Thay vì cập nhật toàn bộ ViT, mô hình chỉ cập nhật adapter.

Adapter bottleneck cơ bản có dạng:

```text
x → down projection → activation → up projection → x + update
```

Công thức đơn giản:

```text
h = x + W_up σ(W_down x)
```

Mỗi task có một adapter riêng:

```text
Adapter 0 → task 0
Adapter 1 → task 1
Adapter 2 → task 2
```

Khi học task mới, adapter cũ được giữ lại và adapter mới được train. Đây là cách giảm việc ghi đè kiến thức cũ.

---

## 5. QuanTA adapter

QuanTA là dạng adapter tensorized. Thay vì xem toàn bộ phép biến đổi như một ma trận lớn, phép biến đổi được phân rã thành các chiều tensor và các gate tương tác.

Cấu hình đang dùng:

```text
Tensor dimensions: (8, 8, 12)
Gate pairs: (0,1), (1,2), (0,2)
Dropout: 0.1
```

QuanTA tạo một operator trainable và một operator reference. Adapter update là:

```text
Δ(x) = QuanTA_trainable(x) - QuanTA_reference(x)
```

Output adapter:

```text
h = x + scale · dropout(Δ(x))
```

Điểm chính của QuanTA trong dự án:

- tạo adapter riêng cho mỗi task;
- có cấu trúc tensorized;
- số tham số nhỏ hơn so với fine-tune toàn bộ ViT;
- có thể tạo task representation dựa trên hành vi của operator.

---

## 6. QKD: giữ kiến thức cũ

QKD sử dụng knowledge distillation giữa adapter hiện tại và các adapter cũ.

Gọi:

- `z_new`: logits của adapter hiện tại;
- `z_old^i`: logits của adapter cũ thứ `i`;
- `α_i`: trọng số liên quan đến adapter cũ thứ `i`;
- `T`: temperature.

Xác suất teacher:

```text
p_old^i = softmax(z_old^i / T)
```

Log-probability của student:

```text
log p_new = log_softmax(z_new / T)
```

Distillation loss:

```text
L_KD = Σ_i α_i KL(p_old^i || p_new) · T²
```

Ý nghĩa:

```text
Adapter mới không chỉ học class mới,
mà còn cố gắng giữ output giống các adapter cũ trên kiến thức cũ.
```

---

## 7. Task representation

Để router biết adapter nào phù hợp, mỗi adapter cần được biến thành một task representation.

### 7.1 SVD representation

Từ trọng số adapter, tạo ma trận:

```text
S_i = [W_downᵀ, W_up]
```

Sau đó phân rã:

```text
S_i = UΣVᵀ
```

Các singular direction chính được tổng hợp thành task vector:

```text
r_i = normalize(Σ_j σ_j U_j)
```

### 7.2 Functional representation

Functional representation không chỉ nhìn vào trọng số. Nó đưa các probe cố định qua adapter:

```text
probe_j → QuanTA adapter → response_j
```

Sau đó tổng hợp response thành:

```text
r_i = normalize(Σ_j w_j response_j)
```

Ý tưởng là hai adapter được xem là giống nhau nếu chúng tạo ra hành vi tương tự trên feature, không chỉ vì trọng số có giá trị gần nhau.

---

## 8. Quantum QGTM router

QGTM là quantum-gated task modulation. Nó tính độ phù hợp giữa feature của ảnh và task representation.

### Bước 1: chiếu feature vào quantum angle

```text
a_x = π tanh(P_sample x)
a_i = π tanh(P_task r_i)
```

### Bước 2: tạo quantum state

Các angle được mã hóa vào trạng thái bằng RY, sau đó qua các lớp RY/RZ và CNOT.

### Bước 3: tính fidelity

```text
s_i = |⟨ψ_sample | ψ_task_i⟩|²
```

### Bước 4: chuyển score thành adapter weight

```text
α_i = softmax(score_scale · s_i / τ)
```

Trong đó:

- `α_i`: trọng số của adapter i;
- `τ`: temperature;
- `score_scale`: hệ số làm score sắc hơn.

### Bước 5: fusion adapter

```text
h_fused = Σ_i α_i h_i
```

Đây là output feature được đưa vào classifier.

---

## 9. Classifier alignment

Sau khi train adapter, classifier có thể bị bias về class/task mới. Classifier alignment được dùng để cân bằng lại classifier.

Quy trình:

```text
Feature của mỗi class
    ↓
Tính mean μ_c và covariance Σ_c
    ↓
Sinh feature giả lập từ N(μ_c, Σ_c)
    ↓
Train lại classifier head
```

Mục tiêu là làm classifier phân biệt tốt hơn giữa class cũ và class mới.

Lưu ý quan trọng:

```text
Classifier alignment cải thiện classifier,
không trực tiếp chứng minh quantum router tốt hơn.
```

Vì vậy mọi đóng góp của adapter/router cần được kiểm tra thêm với:

```text
classifier_alignment = false
```

---

## 10. Hướng cải tiến hiện tại

Tên hướng:

```text
Task-Supervised Quantum Routing for QuanTA Adapters
```

Trước đây router chỉ nhận gradient gián tiếp từ CE/KD nên alpha gần uniform. Bản mới thêm loss trực tiếp cho task routing.

Trong training, task hiện tại được dùng làm target:

```text
target = current_task
L_route = CrossEntropy(task_scores, target)
```

Tổng loss:

```text
L = L_CE
  + λ_KD L_KD
  + λ_sparse L_sparse
  + λ_route L_route
```

Các giá trị đang thử:

```text
λ_route = 0.2
λ_route = 0.5
λ_route = 1.0
```

Trong inference, không truyền task ID. Mô hình vẫn phải tự suy ra adapter phù hợp từ feature.

---

## 11. Các cấu hình thực nghiệm

### Có classifier alignment

```text
quanta_functional_quantum_supervised_route_3task.json
quanta_supervised_route_lambda05_3task.json
quanta_supervised_route_lambda10_3task.json
```

### Không classifier alignment

```text
supervised_route_lambda02_no_alignment_3task.json
supervised_route_lambda05_no_alignment_3task.json
supervised_route_lambda10_no_alignment_3task.json
```

Mục đích của nhóm không alignment là tách riêng đóng góp của QuanTA và quantum router khỏi tác động của classifier alignment.

---

## 12. Kết quả hiện tại

| Phương pháp | Average Accuracy | Forgetting |
|---|---:|---:|
| Baseline QKD gốc | 92.557% | 3.879% |
| QuanTA + uniform, không alignment | 91.127% | 5.17% |
| QuanTA + quantum, không alignment | 91.087% | 5.26% |
| QuanTA + alignment (⚠ nghi bottleneck) | **96.50%** | **1.445–1.54%** |
| Functional quantum + alignment (⚠ nghi bottleneck) | 96.403% | 2.05% |

Bản functional quantum có alignment:

```text
Task 0: 97.13%
Task 1: 96.77%
Task 2: 95.31%
Average: 96.403%
Forgetting: 2.05%
```

Routing của bản này vẫn gần uniform:

```text
Task 1: alpha ≈ [0.50, 0.50]
Task 2: alpha ≈ [0.33, 0.33, 0.33]
```

Bản không alignment với `lambda_route=0.2` đang được chạy để đo đóng góp thật của adapter/router. Sau Task 1, log tạm thời cho thấy:

```text
Accuracy sau Task 0: 97.13%
Accuracy sau Task 1: 94.77%
Task cũ: 94.77%
Task mới: 89.87%
Routing accuracy Task 1: 52.62%
```

Đây chưa phải kết quả cuối vì còn Task 2.

---

## 13. Vấn đề hiện tại

### 13.1 Router gần uniform

Alpha gần bằng nhau giữa các adapter. Vì vậy quantum routing chưa thực sự chọn adapter, mà chủ yếu thực hiện average fusion.

### 13.2 Supervised routing chưa tạo gain rõ

`lambda_route=0.2` làm routing accuracy tăng nhẹ ở Task 1, nhưng chưa làm Average Accuracy vượt bản alignment tốt nhất.

### 13.3 Classifier alignment đóng góp quá lớn

Phần lớn cải thiện từ khoảng 91% lên 96.5% đến từ classifier alignment. Nếu không tách ablation, không thể kết luận adapter/router là nguyên nhân chính.

### 13.4 Chưa đủ nhiều seed

Hiện chủ yếu dùng seed 1993. Cần chạy thêm seed để xác định kết quả có ổn định hay không.

### 13.5 Chi phí chạy cao

Một lần chạy 3 task mất nhiều phút đến hàng chục phút trên Kaggle T4. Full 10 task sẽ tốn thời gian đáng kể.

---

## 14. Thí nghiệm cần hoàn thành

Chạy cùng dataset, split, seed và số epoch:

```text
A. QuanTA + QKD + alignment
B. QuanTA + quantum routing + alignment
C. Supervised routing λ=0.2 + alignment
D. Supervised routing λ=0.5 + alignment
E. Supervised routing λ=1.0 + alignment
F. Supervised routing λ=0.2, không alignment
G. Supervised routing λ=0.5, không alignment
H. Supervised routing λ=1.0, không alignment
```

Mỗi lần cần lưu:

- config JSON;
- log;
- Average Accuracy;
- Forgetting;
- accuracy theo task;
- routing accuracy;
- routing confusion matrix;
- mean alpha và entropy alpha;
- trainable parameters;
- thời gian train.

---

## 15. Tiêu chí để xác nhận đóng góp

Hướng nghiên cứu chỉ nên được xem là có đóng góp rõ nếu bản mới đạt ít nhất một điều kiện:

```text
Average Accuracy cao hơn baseline;
hoặc Forgetting thấp hơn baseline;
hoặc routing accuracy tăng rõ ràng;
hoặc giữ accuracy tương đương nhưng giảm tham số/thời gian.
```

Đặc biệt cần có kết quả khi:

```text
classifier_alignment = false
```

Nếu chỉ tăng khi alignment bật, đóng góp chính vẫn là classifier alignment chứ chưa phải quantum adapter routing.

---

## 16. Kết luận

Pipeline hiện đã chạy end-to-end:

```text
ViT
→ QuanTA task adapters
→ QKD
→ task representation
→ quantum QGTM router
→ adapter fusion
→ classifier alignment (tùy chọn)
→ prediction
```

Kết quả tốt nhất hiện tại là:

```text
Average Accuracy ≈ 96.50%
Forgetting ≈ 1.45%
```

Tuy nhiên quantum router chưa vượt uniform routing. Hướng đang được kiểm chứng là supervised quantum routing với các mức `lambda_route` tăng dần. Các thí nghiệm tắt classifier alignment là bắt buộc để xác định liệu cải tiến thực sự đến từ QuanTA adapter và quantum router hay chỉ đến từ classifier alignment.

## 17. Kết quả ablation supervised routing đầy đủ

Sáu cấu hình đã được chạy trên 3 task CUB với cùng seed 1993:

| Lambda route | Classifier alignment | Average Accuracy (%) | Forgetting (%) | Routing accuracy cuối (%) |
|---:|:---:|---:|---:|---:|
| 0.2 | Có | 96.403 | 2.050 | 33.98 |
| 0.5 | Có | **96.473** | **1.880** | 35.09 |
| 1.0 | Có | 96.433 | 1.965 | 33.68 |
| 0.2 | Không | 92.353 | 7.065 | 33.45 |
| 0.5 | Không | 92.297 | 7.340 | 33.16 |
| 1.0 | Không | 92.080 | 8.195 | 32.98 |

Cấu hình tốt nhất trong nhóm là:

```text
QuanTA + QKD + functional representation
+ supervised quantum routing, lambda_route = 0.5
+ classifier alignment

Average Accuracy: 96.473%
Forgetting: 1.880%
```

So với `lambda_route=0.2` có alignment, mức cải thiện là nhỏ:

```text
Accuracy: +0.070 điểm phần trăm
Forgetting: giảm 0.170 điểm phần trăm
```

Khi tắt classifier alignment, accuracy giảm xuống khoảng 92% và forgetting tăng lên 7–8% ở cả ba mức lambda. Điều này cho thấy classifier alignment vẫn là nguồn đóng góp chính của kết quả hiện tại.

Routing accuracy cuối vẫn gần mức ngẫu nhiên của 3 task là 33.33%. Vì vậy supervised routing có tác động đến quá trình train nhưng chưa chứng minh được một quantum routing gain độc lập. Kết quả tốt nhất nên được báo cáo là kết quả của toàn bộ framework, không nên quy toàn bộ cải thiện cho quantum router.


## 18. Historical / mislabeled results (nghi là bottleneck, chưa xác nhận bằng log)

Các kết quả sau được chạy từ code chưa forward `adapter_type`. Giữ nguyên số liệu, chỉ đổi cách diễn giải:

| Kết quả | Nhãn cũ | Nhãn đúng cho tới khi có log |
|---|---|---|
| Q0/Q1/Q4, 96.50% / 1.54% | QuanTA + alignment | Nghi: bottleneck + alignment |
| Q5/Q6, 91.127% và 91.087% | QuanTA, không alignment | Nghi: bottleneck, không alignment |
| Sáu lần chạy λ_route (96.403–96.473 có alignment; 92.080–92.353 không) | QuanTA + functional + supervised routing | Nghi: bottleneck + supervised routing (lưu ý: `TaskRepresentationBank.encode_adapters` âm thầm rơi về SVD khi adapter không có `task_signature`, nên chế độ `functional` trên bottleneck thực chất là SVD) |
| Functional quantum + alignment 96.403% | QuanTA | Nghi: bottleneck |

Không bị ảnh hưởng: kết quả bottleneck gốc (92.557% trên 10 task), oracle/utility diagnostics (đã dùng bottleneck),
và các số của repo tham chiếu `_qkd_ta_reference/` (code của repo đó có forward `adapter_type`).

Log Kaggle cũ (nếu còn) chỉ có tổng số tham số, nên chỉ là bằng chứng phụ; xem bảng bên dưới.
Từ bản sửa, mỗi task ghi dòng `[RUN_INFO]` gồm adapter_class, số tham số, config, git commit, seed, và run sẽ dừng nếu config và model không khớp.

### Phân loại trạng thái kết quả (cập nhật theo đánh giá của nhóm)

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

**Bằng chứng mới (night-1, có `[RUN_INFO]`):** bottleneck + alignment 96.57 / 2.06; QuanTA + alignment 96.16–96.34 / 1.80–2.66 (seed 1993). Số cũ 96.50 / 1.54 gần bottleneck hơn, phù hợp giả thuyết gán nhãn sai nhưng chưa phải bằng chứng trực tiếp. Số không alignment cũ 91.1 không khớp cả hai adapter hiện tại. Số hợp lệ: `results/night1_comparison_3task.md`.
