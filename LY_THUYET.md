# Ghi chú lý thuyết: cộng dồn cập nhật adapter qua các task

Cập nhật: 2026-12-22. File này chỉ có chữ, bảng và khối mã, không dùng LaTeX nên hiển thị đúng trên mọi trình xem markdown.

Nguồn đã đọc: bài NoTA (bản đầy đủ), bài QuanTA, bài Quantum-PEFT.
Các mệnh đề đánh dấu "đã kiểm số" nghĩa là tôi chạy thử bằng số ngẫu nhiên, chỉ kiểm tra phần đại số. Chúng KHÔNG chứng minh gì về mạng thật.

---

## 1. Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| `Δs` | cập nhật trọng số của task thứ s (ma trận) |
| `St` | cập nhật tích lũy sau t task |
| `τ` | độ lớn mục tiêu (ngân sách chuẩn) |
| `‖X‖` | chuẩn Frobenius của X |
| `Lq` | hàm loss của task cũ q |
| `Hq` | Hessian của Lq theo trọng số |
| `C` | ma trận hiệp phương sai của đầu vào lớp, `C = E[x xᵀ]` |
| `m` | số module (lớp) có gắn adapter |

---

## 2. Mức độ chắc chắn của từng mệnh đề

| Mã | Mệnh đề | Trạng thái |
|---|---|---|
| NoTA-1 | Chặn forgetting của TaskNorm tăng theo t, của GlobalNorm không tăng | Định lý của bài NoTA (đã đọc phát biểu, chưa đọc kỹ chứng minh) |
| A | Trung bình các cập nhật có độ lệch tích lũy không quá 2τ | Chứng minh ngắn, đã kiểm số |
| B | Phần đóng góp của task mới: trung bình giảm 1/t, tổng chuẩn hóa giảm từ 1/căn(t) đến 1/t | Chứng minh ngắn, đã kiểm số |
| C | Forgetting của lớp tuyến tính bằng một nửa kỳ vọng bình phương thay đổi đầu ra trên đầu vào cũ | Đã kiểm số (chính xác với loss bình phương) |
| D | Tổng hai MPO có hạng bond bằng tổng hai hạng | Đại số chuẩn, đã kiểm số |
| E | Tổng hai toán tử QuanTA không thuộc lớp QuanTA | Giả thuyết, chưa chứng minh |
| F | Trộn đều ngang router vì trung bình đóng vai trò chuẩn hóa | Giả thuyết, chưa kiểm chứng |
| G1 | CE trên lớp của một block bảo toàn tổng trọng số và bias theo lớp, nên logit trung bình của block không bị huấn luyện điều khiển | Chứng minh ngắn, đã kiểm số và khớp số liệu đêm 3 |
| G2 | Tỉ lệ chọn nhầm block giảm khi khoảng cách logit tối đa (block đúng trừ block sai) tăng | Tương quan trên 24 điểm, 1 seed, chưa phải nhân quả |
| H | Chuẩn hóa thang logit mỗi block chỉ bằng dữ liệu của chính task đó không sửa được chọn nhầm do rò rỉ | Giả thuyết, chưa kiểm chứng |

---

## 3. Định nghĩa trong bài NoTA

Toán tử chuẩn hóa (công thức 3 của bài):

```
N(rho, eps)(X) = rho * X / max( ‖X‖ , eps )
```

Nghĩa là đưa X về đúng độ lớn rho (trừ khi X rất nhỏ). Hai cách dùng:

| Tên | Công thức | Ý nghĩa |
|---|---|---|
| TaskNorm | `Δt = N(1, eps)( MPO(Gt) )` rồi `St = Δ1 + ... + Δt` | chuẩn hóa từng task, tổng vẫn tăng |
| GlobalNorm | `S_hat_t = N(tau, eps)( St )` | chuẩn hóa chính tổng tích lũy |

Định lý 1 của bài (phát biểu rút gọn, giả thiết loss trơn cục bộ với hằng số Lq):

```
TaskNorm  : forgetting <= (t-q) * sqrt(m) * ‖grad Lq‖ + (Lq/2) * m * (t-q)^2
GlobalNorm: forgetting <= 2*tau * sqrt(m) * ‖grad Lq‖ + 2 * Lq * m * tau^2
```

Nếu các trọng số là điểm dừng của Lq thì số hạng gradient bằng 0. Chặn của GlobalNorm không phụ thuộc t. Khoảng cách giữa hai trạng thái so sánh không quá `2 * tau * sqrt(m)`.

---

## 4. Mệnh đề A: trung bình có chặn độc lập với t

Giả thiết: mỗi `‖Δs‖ <= τ`, và trạng thái hợp nhất là trung bình `St = (Δ1 + ... + Δt) / t`.

```
St là tổ hợp lồi của các Δs  =>  ‖St‖ <= τ
=> ‖St - Sq‖ <= ‖St‖ + ‖Sq‖ <= 2τ     với mọi t > q
```

Đã kiểm số: với 300 chuỗi ngẫu nhiên (gồm cả trường hợp cùng hướng), độ lệch lớn nhất đo được 1.119, nhỏ hơn 2.0. Với tổng chưa chuẩn hóa, độ lệch chia (t-q) đạt đúng 1.0, tức độ lệch tăng tuyến tính theo (t-q).

Hệ quả: nếu cách suy luận của QKD với trộn đều đúng là trung bình các adapter, thì nó thừa hưởng một chặn dạng 2τ mà không cần cơ chế nào thêm. Điều kiện: giả thiết loss trơn như ở NoTA-1 và độ lớn của từng Δs bị chặn.

---

## 5. Mệnh đề B: cái giá về tính dẻo

Đặt `‖Δs‖ = 1` và τ = 1. Phần đóng góp tuyệt đối của task mới t vào trạng thái hợp nhất:

| Cách hợp nhất | Công thức phần task mới | Độ lớn |
|---|---|---|
| Trung bình | `Δt / t` | 1/t |
| Tổng chuẩn hóa về τ | `τ * Δt / ‖St‖` | từ τ/căn(t) (cập nhật trực giao) đến τ/t (cùng hướng) |

Lý do: `‖St‖^2 = tổng ‖Δs‖^2 + 2 * tổng tích vô hướng`. Trực giao thì `‖St‖ = căn(t)`, cùng hướng thì `‖St‖ = t`.

Kết quả đo (cập nhật đơn vị):

| Trường hợp | t | Tổng chuẩn hóa | Trung bình | Độ lớn tổng của trung bình |
|---|---|---|---|---|
| Trực giao | 4 | 0.5000 | 0.2500 | 0.5000 |
| Trực giao | 16 | 0.2500 | 0.0625 | 0.2500 |
| Trực giao | 64 | 0.1250 | 0.0156 | 0.1250 |
| Cùng hướng | 4 | 0.2500 | 0.2500 | 1.0000 |
| Cùng hướng | 16 | 0.0625 | 0.0625 | 1.0000 |
| Cùng hướng | 64 | 0.0156 | 0.0156 | 1.0000 |

Đọc bảng: khi các cập nhật trực giao nhau, tổng chuẩn hóa giữ phần task mới lớn hơn trung bình đúng căn(t) lần. Khi chúng cùng hướng thì hai cách bằng nhau. Cũng vì vậy trung bình các cập nhật trực giao làm co cả tổng thể về 1/căn(t).

Điều chưa biết: độ lớn tuyệt đối trong không gian trọng số có phải thước đo đúng của tính dẻo hay không. Hiệu ứng thật lên đầu ra còn phụ thuộc vào đầu vào.

---

## 6. Mệnh đề C: forgetting đo theo hiệp phương sai đầu vào

Với một lớp tuyến tính và loss bình phương `Lq(W) = 0.5 * E ‖W x - y‖^2`, tại nghiệm tối ưu `Wq`, thêm độ lệch `D`:

```
Lq(Wq + D) - Lq(Wq) = 0.5 * E_q ‖ D x ‖^2 = 0.5 * trace( D C Dᵀ )
```

Đã kiểm số: 26.51676 bằng 26.51676 (khớp đến 5 chữ số).

Nếu độ lệch gồm hai phần D1 và D2:

```
E ‖(D1 + D2) x‖^2 = E‖D1 x‖^2 + E‖D2 x‖^2 + 2 * trace( D1 C D2ᵀ )
```

Đã kiểm số: 652.3549 bằng 652.3549.

Hệ quả: hai cập nhật trực giao theo tích vô hướng Frobenius vẫn có thể giao thoa. Ví dụ đo: sau khi chiếu để tích vô hướng Frobenius bằng 0, tích vô hướng có trọng số C vẫn bằng -22.9. Điều kiện đúng cho "không giao thoa" là trực giao theo C của task cũ, hoặc D triệt tiêu không gian đầu vào của task cũ.

Giới hạn: kết quả này chính xác cho lớp tuyến tính với loss bình phương. Với mạng sâu chỉ là xấp xỉ bậc hai và C đổi theo lớp.

---

## 7. Cấu trúc tensor và phép cộng

### 7.1. MPO (NoTA)

Mệnh đề D: nếu A có hạng bond r1 và B có hạng bond r2, thì A + B là một MPO có hạng bond r1 + r2. Cách dựng: lõi đầu nối ngang, lõi cuối nối dọc, lõi giữa ghép chéo khối.

Đã kiểm số: sai số lớn nhất 3.6e-15, hạng bond của tổng là 5 khi hai thành phần là 2 và 3.

Ý nghĩa: cập nhật tích lũy của NoTA nằm trong cùng họ MPO với hạng bond tăng tối đa tuyến tính theo số task.

### 7.2. QuanTA

Ba định lý của bài QuanTA (phát biểu lại):

| Định lý | Nội dung |
|---|---|
| 6.1 Vạn năng | Mọi ma trận 2^M x 2^M phân rã được thành dãy hữu hạn tensor hai trục (với kích thước cục bộ là lũy thừa của 2) |
| 6.2 Hạng | `Σ d*R(α)/d(α) - d*(N_T - 1) <= R <= min d*R(α)/d(α)`; nếu mọi cổng đầy hạng thì toán tử đầy hạng |
| 6.3 Hợp không đóng | Tồn tại hai toán tử cùng cấu trúc mà tích của chúng không cùng cấu trúc |

Mệnh đề E (giả thuyết): tổng hai toán tử QuanTA cùng cấu trúc cũng không thuộc lớp đó. Tôi chưa chứng minh. Nếu đúng thì cộng dồn kiểu NoTA đưa QuanTA ra ngoài lớp cấu trúc của nó, còn phép cộng dồn tự nhiên của QuanTA là phép hợp. Chưa có phân tích forgetting cho cộng dồn bằng hợp.

Lưu ý: cập nhật của adapter QuanTA trong repo là `T - S` (hiệu của hai toán tử), không phải `T`. Định lý 6.2 áp dụng cho T, không áp dụng trực tiếp cho `T - S`.

### 7.3. Số tham số (đã tính lại)

| Adapter | Công thức | Kết quả |
|---|---|---|
| QuanTA kích thước (8,8,12), 3 cổng | `(8*8)^2 + (8*12)^2 + (8*12)^2` | 22,528 mỗi block |
| QuanTA 12 block | 22,528 * 12 | 270,336 (khớp với số đo trong log) |
| MPO 3 lõi, hạng 4, kích thước (8,8,12) | `1*8*8*4 + 4*8*8*4 + 4*12*12*1` | 1,856 mỗi ma trận (cấu hình giả định của tôi) |
| NoTA báo cáo | không rõ phân tách | 68K mỗi task |

Con số 1,856 là phép tính của tôi với phân tách giả định, không phải số trong bài. Bài NoTA báo 68K mỗi task.

---

## 8. Giả thuyết F: vì sao trộn đều ngang router

Chuỗi suy luận (chưa kiểm chứng):

1. Mệnh đề A cho thấy trung bình có chặn độc lập với t.
2. Kết quả 3 task: trộn đều ngang router lượng tử, độ chính xác routing gần ngẫu nhiên.
3. Suy ra: router có thể không đóng góp, và phần lợi đến từ chính việc lấy trung bình.

Điểm yếu: kết quả 3 task, ít task, nhiễu giữa các seed lớn hơn khác biệt. Cần chuỗi dài (T = 10 đến 20) để thấy khác biệt giữa trung bình và tổng chuẩn hóa theo mệnh đề B.

---

## 9. Các giả thiết chung và hạn chế

| Hạn chế | Ảnh hưởng |
|---|---|
| Xấp xỉ bậc hai quanh điểm tối ưu | Mạng thật phi tuyến, chặn chỉ là xấp xỉ |
| Chuẩn Frobenius | Không phản ánh tác động chức năng nếu đầu vào lệch hướng (xem mục 6) |
| Nhiều adapter ở nhiều lớp | Mệnh đề A, B áp dụng theo từng module, chặn có thêm hệ số căn(m) |
| Tôi chưa đọc phụ lục chứng minh của NoTA | Có thể mệnh đề A đã nằm trong bài hoặc có điều kiện thêm |
| Kiểm số chỉ xác nhận đại số | Không xác nhận hành vi trên ViT thật |

---

## 10. Việc còn lại để thành kết quả lý thuyết

| Mã | Việc | Độ khó |
|---|---|---|
| T1 | Đọc phụ lục NoTA để biết mệnh đề A đã có chưa | thấp |
| T2 | Chứng minh hoặc bác bỏ mệnh đề E (cộng toán tử QuanTA) | trung bình |
| T3 | Phát biểu chặn forgetting theo hiệp phương sai (mệnh đề C) cho mạng nhiều lớp, nêu rõ giả thiết | cao |
| T4 | Xác định thước đo đúng cho tính dẻo (thay cho độ lớn trong không gian trọng số) | cao |
| T5 | Phân tích cộng dồn bằng phép hợp các cổng QuanTA | cao |
| T6 | Chạy lại với lưu logit test, so ngoại tuyến không chỉnh, chuẩn hóa thang block và alignment (mục 11.4) | thấp, cần 1 lần chạy GPU |

---

## 11. Hiệu chỉnh logit giữa các block (nối lý thuyết với kết quả đêm 3 và 4)

Bối cảnh đo được (đêm 3, CUB, 1 seed): khi chọn đúng block thì độ chính xác trong block khoảng 97%, phần mất điểm là chọn nhầm block. Mục này đưa ra mô hình giải thích và nêu rõ cái nào đã kiểm, cái nào chưa.

### 11.1 Thiết lập

Block t có đầu tuyến tính z_t(x) = W_t f(x) + b_t, huấn luyện bằng CE chỉ trên các lớp của task t, chỉ thấy dữ liệu task t. Suy luận ghép logit của mọi block rồi lấy argmax. Đặt m_s(x) = max_j z_s(x)_j. Một mẫu thuộc task t bị chọn nhầm khi m_s(x) lớn hơn m_t(x) với một s khác t.

### 11.2 Mệnh đề G1 (bất biến cộng hằng)

CE trên softmax không đổi khi cộng cùng một hằng vào mọi logit của block. Hệ quả: gradient theo logit có tổng bằng 0 qua các lớp, nên gradient của tổng các hàng W_j và tổng các b_j theo lớp bằng 0. Với SGD không weight decay, hai tổng này không đổi trong cả quá trình huấn luyện (với weight decay chúng chỉ co đều, vẫn không được huấn luyện đẩy đi).

Kiểm số: đầu Linear(32, 20), 300 bước SGD momentum 0.9, độ lệch của tổng W theo lớp tối đa 9.5e-7, của tổng b là 2.9e-7 (sai số làm tròn).

Khớp với đêm 3: logit trung bình trên các lớp của mỗi block nằm trong khoảng -0.3 đến 0.36, trong khi logit tối đa là 14 đến 17. Nghĩa là toàn bộ "độ lớn" của block nằm ở độ trải (spread) của logit, và độ trải đó do CE đẩy lên trên dữ liệu của chính task, còn trên dữ liệu task khác không có ràng buộc nào.

### 11.3 Mô hình chọn nhầm (G2)

Đặt khoảng cách g(t, s) = trung bình m_t(x) trên mẫu task t trừ trung bình m_s(x) trên cùng mẫu đó. Chọn nhầm xảy ra khi hiệu m_t(x) - m_s(x) âm trên một mẫu cụ thể, nên khoảng cách trung bình nhỏ thì tỉ lệ chọn nhầm cao. Đây là hệ quả định tính, không phải định lý định lượng, vì tôi không có độ lệch chuẩn theo mẫu.

Kiểm trên số liệu đêm 3 (mỗi run 8 cặp (task thật t, block s khác t) qua các bước, các bước chồng lên nhau nên các điểm không độc lập):

| Run | Số điểm | Spearman (khoảng cách, tỉ lệ nhầm) | p |
|---|---|---|---|
| QuanTA, không align | 8 | -0.69 | 0.058 |
| Bottleneck, không align | 8 | -0.81 | 0.014 |
| QuanTA + align + castats | 8 | 0.02 | 0.955 |
| Gộp 3 run | 24 | -0.52 | 0.009 |

Đọc đúng: khi không align, khoảng cách càng nhỏ thì nhầm càng nhiều, đúng chiều dự đoán. Khi có align, hầu như không còn nhầm nên không còn biến thiên để tương quan. Hai ô đáng chú ý nhất của bottleneck: block 0 trên mẫu task 1 chỉ cách 4.5 đến 4.9 logit và bị chọn nhầm 17.2% và 13.7%.

### 11.4 Giả thuyết H và hàm ý cho thiết kế

Nếu chuẩn hóa mỗi block bằng thống kê của chính dữ liệu task đó (ví dụ chia cho trung bình m_t trên dữ liệu task t), thì ta chỉ cân bằng được thang của các block, không đổi được độ rò rỉ: block 0 phản ứng mạnh (11 đến 12) với mẫu ngoài task, và phản ứng đó không nằm trong thống kê của chính nó. Vì vậy dự đoán là chuẩn hóa chỉ bằng dữ liệu task mình sẽ sửa được một phần nhỏ, còn alignment sửa được nhiều vì nó dùng thông tin về các lớp khác (thống kê Gaussian của lớp cũ). Đây là dự đoán, chưa chạy.

Kiểm chứng rẻ: lưu logit từng block của tập test ở lần chạy sau, rồi so ngoại tuyến ba cách trên cùng một bộ logit: không chỉnh, chia theo thang của chính block, và alignment. Không cần huấn luyện lại.

### 11.5 Quan hệ với NoTA

GlobalNorm của NoTA giới hạn độ lớn tổng cập nhật trong không gian trọng số, tức xử lý quên trọng số. Mục này nói về một hiện tượng khác ở đầu ra: các block không được huấn luyện để so sánh được với nhau. Hai vấn đề độc lập, và kết quả đêm 3 cho thấy vấn đề sau mới là nguồn lỗi chính trong cấu hình đang chạy (adapter riêng cho từng task). Chưa có cơ sở nói NoTA gặp vấn đề này, vì tôi chưa đọc cách nó xử lý đầu phân loại.

### 11.6 Giới hạn

| Hạn chế | Ảnh hưởng |
|---|---|
| 1 seed, 3 task, CUB | Tương quan G2 có thể đổi dấu hoặc yếu đi ở seed khác |
| Dùng trung bình của logit tối đa | Chọn nhầm phụ thuộc phân phối theo mẫu, không chỉ trung bình |
| Chưa có số liệu logit cho ImageNet-A | Chỉ kiểm được trên CUB (đêm 4 không bật chẩn đoán logit) |
| G1 giả định đầu tuyến tính và CE | Không áp dụng cho đầu cosine hay chuẩn hóa |

### 11.7 Lưu ý về bộ định tuyến

Mọi run adapter từ đêm 1 đến đêm 6 dùng `routing_controller: uniform`, nên QGTM chưa từng được huấn luyện và trường `routing_accuracy` (34.74, 36.23) trong summary không đo bộ định tuyến lượng tử (trọng số đều luôn chọn task 0). Các phát biểu về router trong mục này và mục 8 (giả thuyết F) chưa có bằng chứng từ các run đó; run `ina_base_quantum_modeeval_5task` của đêm 7 là phép đo đầu tiên với router được huấn luyện thật.

### 11.8 Kết quả đêm 6 (ImageNet-A, 3 task, 1 seed)

| Run | Acc cuối | Chọn đúng task | Đúng lớp trong block đúng | Chỉnh affine tốt nhất theo block (khớp trên test, là trần) | own_scale |
|---|---|---|---|---|---|
| QuanTA, không align | 64.17 | 72.07 | 80.36 | 66.80 | 65.39 |
| Bottleneck, không align | 60.53 | 71.66 | 76.52 | 61.54 | 60.73 |
| QuanTA + align + castats | 74.09 | 81.98 | 84.41 | 75.10 | 73.48 |

- Giả thuyết H được ủng hộ trên ImageNet-A: ngay cả phép chỉnh co giãn và dịch tốt nhất theo từng block (dùng cả tập test để khớp) chỉ tăng +2.6, +1.0, +1.0 điểm, trong khi alignment tăng +9.9. Chuẩn hóa theo thang của chính block (own_scale) tăng +1.2 ở QuanTA, +0.2 ở bottleneck. Hạn chế: tìm kiếm affine là dò tọa độ thô, và chỉ 1 seed.
- Điều chỉnh nhận định cũ: trên ImageNet-A độ chính xác trong block đúng chỉ khoảng 80% (CUB là 97%), và alignment cải thiện cả việc chọn task (+9.9) lẫn độ chính xác trong block (+4.0). Nên lỗi không chỉ là chọn nhầm block.
- G1 xác nhận: logit trung bình của mọi block có trị tuyệt đối tối đa 0.394 trên toàn bộ các run.
- G2 xác nhận lại: Spearman giữa khoảng cách logit và tỉ lệ nhầm là -0.78 (24 điểm, các bước chồng lên nhau), từng run từ -0.64 đến -0.93.
- Chiều chọn nhầm: các mẫu của task sau bị kéo về block 0 (QuanTA 16.9% và 17.5%, bottleneck 23.8% và 23.8%).

## 12. Kết quả đêm 7: gộp adapter một lượt (ImageNet-A, 5 task, 1 seed)

Cùng bộ adapter đã huấn luyện, đánh giá bằng các luật khác nhau ở task cuối (độ chính xác đầu phân loại / NCM):

| Run | router T lượt | trộn đều T lượt | gộp trung bình 1 lượt | gộp GlobalNorm 1 lượt | gộp tổng 1 lượt |
|---|---|---|---|---|---|
| router lượng tử, không align | 54.22 / 67.11 | 54.22 / 67.11 | 53.85 / 67.47 | 53.25 / 66.75 | 18.55 / 20.96 |
| trộn đều, không align | 53.13 / 67.35 | 53.13 / 67.35 | 52.77 / 66.99 | 52.29 / 66.51 | 16.39 / 21.45 |
| trộn đều + align | 68.43 / 66.75 | 68.43 / 66.75 | 68.19 / 66.87 | 68.92 / 66.51 | 18.07 / 20.84 |

- QGTM không phân hóa task: alpha trung bình luôn là 1/t (ví dụ 0.1997 đến 0.2002 khi t = 5) và độ chính xác định tuyến 17.7 đến 22% (ngẫu nhiên là 20 đến 25%). Vì vậy router bằng trộn đều đến hai chữ số thập phân. Cấu hình huấn luyện là `include_current_fused`; chế độ đúng bài gốc `historical_only` chưa được thử.
- Gộp trung bình một lượt chỉ lệch tối đa 0.55 điểm (đầu phân loại) và 0.81 điểm (NCM) so với T lượt trên mọi task và mọi run, với chi phí suy luận giảm T lần.
- GlobalNorm không hơn trung bình một cách nhất quán (chênh từ -1.6 đến +0.7). Mệnh đề B (tổng chuẩn hóa giữ phần task mới tốt hơn) chưa được ủng hộ ở đây. Phép tổng không chuẩn hóa sụp đổ (16 đến 19%), nên cần có chuẩn hóa hoặc chia theo t.
- Hạn chế: 1 seed, 5 task, một tập dữ liệu; đầu phân loại được huấn luyện trên đặc trưng trộn T lượt, nên gộp một lượt không bị thiệt hơn trong cách đánh giá này chưa có nghĩa là huấn luyện thẳng theo luật gộp sẽ không tốt hơn.

---

## 13. Kết quả đêm 9: alignment gốc so với ca_stats_consistent (ImageNet-A, 3 task, 2 seed)

Giả thuyết trước đó: thống kê lớp của QKD gốc tính bằng pipeline lúc train (test=False) lệch so với lúc test, nên bật ca_stats_consistent sẽ tốt hơn.

| seed | alignment gốc (final) | ca_stats_consistent (final) | chênh |
|---|---|---|---|
| 1993 | 75.30 | 74.09 | +1.21 cho bản gốc |
| 1994 | 68.64 | 67.95 | +0.69 cho bản gốc |

Kết luận: không có bằng chứng bản sửa giúp ích; bản gốc bằng hoặc nhỉnh hơn ở cả hai seed, nhưng chênh lệch nằm trong nhiễu (sai số khoảng 2 điểm, nhiễu giữa hai lần chạy cùng seed khoảng 0.5). Giả thuyết ở mục 6.7 của báo cáo (bản gốc làm lệch phân phối đặc trưng giả) không được ủng hộ. Chi tiết: results/night9_comparison.md.

---

## 14. Kết quả đêm 8: router huấn luyện đúng như paper (historical_only), ImageNet-A, 5 task, 1 seed

- router_T bằng uniform_T đến chữ số cuối ở mọi task (task 4: head 50.12, NCM 67.11). Độ chính xác chọn task của QGTM: 52.17, 32.59, 26.58, 22.17 (ngẫu nhiên 50, 33, 25, 20), α trung bình giữ ở 1/t dù gradient QGTM khác 0. Vậy router chưa học ngay cả khi huấn luyện đúng cách paper (một seed).
- Chọn đúng adapter (oracle, dùng nhãn test, chỉ là cận trên chẩn đoán) tăng dần theo số task: head +1.6, +1.4, +3.9, +3.7; NCM +2.2, +5.1, +5.9, +7.8. Router hoàn hảo đáng khoảng 4 điểm (head) hoặc 8 điểm (NCM) ở 5 task, nhỏ hơn mức +10 của alignment.
- Adapter có ích trên ImageNet-A: NCM 67.11 so với 57.35 khi không dùng adapter.
- Gộp một lượt (trung bình) sát chạy 5 lượt trong khoảng 0.25 điểm (head); GlobalNorm không tốt hơn; cộng thẳng sập (20.24).
- So với đêm 7 (cùng seed): head cuối 54.22 ở đêm 7 so với 50.12 ở đây, NCM bằng nhau (67.11). Mục tiêu đúng paper cho head thấp hơn; mỗi bên một seed.

Chi tiết: results/night8_comparison.md.


---

## 15. Kết quả đêm 10: control headonly / firstonly (ImageNet-A, 3 task, 2 seed)

- Trung bình avg/final hai seed: full 76.55/71.97; firstonly (chỉ adapter task 0) 75.25/70.59; headonly (không adapter) 71.13/65.85.
- Adapter có ích (headonly thấp hơn khoảng 4 đến 5 điểm), nhưng adapter riêng cho các task sau chỉ thêm khoảng 1.3 đến 1.4 điểm, trong khoảng nhiễu (SE khoảng 2 điểm, task 0 chạy lại cùng cấu hình đã lệch tới 5 điểm).
- Hệ quả cho router: nếu adapter task sau gần như không thêm, router có rất ít thứ để chọn. Khớp với khoảng cách oracle nhỏ ở đêm 8.

Chi tiết: results/night10_comparison.md.

---

## 16. Kết quả đêm 11: control headonly / firstonly trên ImageNet-R (10 task, seed 1993)

- firstonly: avg 84.32, final 79.36; headonly: avg 72.38, final 65.94; NCM đóng băng không alignment: avg 60.86, final 53.4.
- Adapter task 0 cho +13.4 điểm final; alignment trên backbone đóng băng cho +11.5 điểm avg so với NCM.
- Cùng mức với báo cáo QOrth (firstonly 77.52, headonly 65.74) nhưng khác tập đánh giá (test 5,998 ảnh so với validation 4,805 ảnh). Chưa chạy nhánh full trên ImageNet-R.

Chi tiết: results/night11_comparison.md.
