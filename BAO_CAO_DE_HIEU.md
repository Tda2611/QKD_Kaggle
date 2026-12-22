# Báo cáo dễ hiểu: dự án QKD + QuanTA adapter

Cập nhật: 2026-12-22. Số liệu lấy từ các lần chạy đã xác nhận (có dòng `[RUN_INFO]` trong log), nằm trong thư mục `results/`.

---

## 1. Dự án này làm gì (nói đơn giản)

**Bài toán.** Dạy một AI nhận ra 200 loài chim (bộ ảnh CUB-200-2011). Nhưng không dạy một lần cả 200 loài. Dạy từng đợt, mỗi đợt 20 loài mới (đợt 1: 20 loài, đợt 2: 20 loài tiếp, ...). Đây gọi là **học tăng dần (class-incremental learning)**.

**Khó khăn.** Học đợt mới thì AI hay **quên** các loài đã học (giống học bài mới xong quên bài cũ). Phần "quên" này đo bằng chỉ số **forgetting** (càng thấp càng tốt).

**Cách làm chung.** Lấy một mô hình ảnh đã được huấn luyện sẵn rất lớn (ViT-B/16) và **đóng băng**, không sửa nó. Chỉ gắn thêm các module nhỏ gọi là **adapter** để "dạy thêm" cho mỗi đợt. Mỗi đợt có adapter riêng, nên đợt mới không ghi đè đợt cũ.

**Hai loại adapter đang so sánh:**
| | Bottleneck (loại thông thường) | QuanTA (loại của dự án) |
|---|---|---|
| Ý tưởng | Nén rồi giãn, một cặp ma trận lớn | Chia thành nhiều phép nhỏ dạng tensor |
| Số tham số mỗi đợt | 1,189,632 | **270,336 (chỉ 22.7%)** |

**Mục tiêu hiện tại:** đang thăm dò xem có cải tiến adapter QuanTA nào đủ tốt để làm đề tài hay không (ít tham số hơn mà vẫn tốt). Dự án **chưa ở giai đoạn viết bài**, chưa chốt hướng đóng góp.

---

## 2. Một lần chạy diễn ra như thế nào

Giả sử chạy bản rút gọn 3 đợt (60 loài):

1. **Đợt 1**: dạy adapter nhận 20 loài đầu.
2. **Đợt 2**: tạo adapter mới, dạy 20 loài tiếp, rồi kiểm tra xem AI còn nhận ra 20 loài đợt 1 không.
3. **Đợt 3**: lặp lại.
4. **Sau mỗi đợt**: đo độ chính xác trên tất cả loài đã học.
5. **Cuối cùng**: tính **độ chính xác trung bình** và **forgetting**.

Có một bước phụ gọi là **classifier alignment**: chỉnh lại phần "ra quyết định cuối" (classifier) để nó công bằng giữa loài cũ và loài mới. Bước này không phải cải tiến của dự án, nhưng cho +3 điểm độ chính xác.

Ngoài ra còn có **NCM**: một phép đo phụ, đánh giá riêng chất lượng "mắt nhìn" của AI mà không phụ thuộc vào bước ra quyết định. Nhờ nó biết điểm thấp là do nhìn kém hay do ra quyết định kém.

---

## 3. Đã làm được gì

### 3.1. Sửa lỗi quan trọng (giá trị lớn nhất cho đến giờ)
- **Lỗi cấu hình**: mã nguồn không truyền loại adapter vào mô hình, nên các thí nghiệm gọi là "QuanTA" thực ra chạy bottleneck. Đã sửa (commit `40b0bf0`) và thêm test để không tái phát.
  - Hệ quả: các số cũ gắn nhãn "QuanTA" (96.4–96.5%) bị nghi gán nhãn sai. Đã đánh dấu cảnh báo trong mọi báo cáo.
- **Lỗi huấn luyện sập**: loss thành `nan`. Nguyên nhân là hệ số `quanta_scale` đặt 1.0 thay vì 0.1. Đã sửa.
- **Cơ chế tự kiểm tra**: mỗi lần chạy giờ tự ghi lại loại adapter, số tham số, phiên bản mã nguồn và seed. Có thêm smoke test (chạy thử nhanh) trước khi chạy thật.

### 3.2. Có kết quả hợp lệ (3 đợt, đã xác nhận đúng adapter)

**Không dùng alignment, trung bình 3 seed** (seed = lần chạy với số ngẫu nhiên khác nhau):
| | độ chính xác TB | forgetting TB | chất lượng "mắt nhìn" (NCM) |
|---|---|---|---|
| QuanTA (22.7% tham số) | **92.79** | 7.93 | 94.40 |
| Bottleneck | 91.77 | 5.76 | 94.21 |

**Có alignment (chỉ 1 seed):**
| | độ chính xác | forgetting |
|---|---|---|
| QuanTA | 96.16 | 2.66 |
| QuanTA + `ca_stats_consistent` | 96.34 | 1.80 |
| Bottleneck | 96.57 | 2.06 |

**Ba biến thể cải tiến QuanTA (chỉ 1 seed, base = 93.19):**
| biến thể | ý tưởng | độ chính xác | forgetting |
|---|---|---|---|
| gelu | thêm phi tuyến | 93.84 | 5.98 |
| gate | thêm "cổng" điều chỉnh đầu vào | 94.04 | **4.11** |
| warm | khởi tạo từ adapter đợt trước | 94.03 | 8.42 |

### 3.3. Kết luận hiện có thể nói
- QuanTA đạt chất lượng **ngang bottleneck** nhưng chỉ dùng **22.7% tham số**, và **ổn định hơn** giữa các seed (chênh khoảng 0.9 điểm, trong khi bottleneck chênh khoảng 4 điểm).
- "Mắt nhìn" (NCM) của hai loại ngang nhau. Chênh lệch độ chính xác nằm ở bước ra quyết định.
- QuanTA chạy chậm hơn khoảng 40% (40 phút so với 29 phút mỗi lần).
- Routing lượng tử (phần chọn adapter) **không giúp được gì**: độ chính xác routing gần ngẫu nhiên, và dư địa tối đa chỉ khoảng 0.9 điểm.

---

## 4. Chưa làm được / chưa chắc chắn

| Việc | Tình trạng |
|---|---|
| QuanTA **chính xác hơn** bottleneck | **Chưa chứng minh được.** Hiện chỉ ngang. |
| Các biến thể gelu/gate/warm thật sự tốt hơn | **Chưa chắc.** Mới 1 seed, mức tăng nằm trong nhiễu. |
| Kết quả đầy đủ 10 đợt (200 loài) | **Chưa chạy.** Số 3 đợt không so được với mốc 92.557% của bản gốc (đó là 10 đợt). |
| Các số cũ "QuanTA" 96.4–96.5% | **Không dùng được** làm bằng chứng cho QuanTA (nghi là bottleneck). |
| Số cũ không alignment 91.1% | Không khớp cả hai adapter hiện tại, chưa giải thích được. |
| Gộp (merge) adapter để suy luận nhanh | **Chưa làm.** Đây là hướng có thể mạnh về mặt hiệu quả. |
| Bảng so sánh tốc độ, bộ nhớ | **Chưa làm.** |
| Sửa vấn đề QuanTA quên nhiều ở bước ra quyết định | **Chưa làm.** |

---

## 5. Định làm gì tiếp

**Bước 1 — đêm 2 (đã chuẩn bị xong, chờ bạn bấm chạy trên Kaggle):**
- `night2_gate_seeds`: chạy gate thêm seed 1994, 1995, và gate + alignment (khoảng 2 giờ).
- `night2_align_seeds`: chạy QuanTA và bottleneck có alignment thêm seed 1994, 1995 (khoảng 2.2 giờ).
- Mục đích: kiểm tra mức tăng của gate có thật không, và khoảng cách 0.2–0.4 điểm giữa QuanTA và bottleneck khi có alignment là thật hay nhiễu.

**Bước 2 — chọn cấu hình (không tốn GPU):**
- Chọn tối đa 2 cấu hình để chạy bản đầy đủ.
- Nếu gate giữ được lợi thế qua 3 seed thì chọn gate + alignment. Nếu không thì chọn QuanTA + alignment, và bottleneck + alignment để so.

**Bước 3 — bản đầy đủ 10 đợt × 3 seed (6 lần chạy, khoảng 12 giờ GPU, chia nhiều đêm):**
- Chỉ làm khi bước 1 và 2 cho thấy hướng này đáng đầu tư. Nếu không, dừng lại và đổi hướng, không tốn 12 giờ GPU vô ích.

**Bước 4 — bằng chứng hiệu quả:**
- Bảng tham số, tốc độ, bộ nhớ. Thử gộp trọng số adapter.

**Kịch bản xấu nhất:** nếu QuanTA chỉ ngang bottleneck, hướng còn lại là **"ít tham số hơn nhiều mà chất lượng giữ nguyên, ổn định hơn"**, không phải "chính xác hơn". Hướng đó có đủ sức làm đề tài hay không là việc cần cân nhắc sau khi có kết quả đêm 2, chưa quyết định bây giờ.

---

## 6. Cách chạy trên Kaggle (từng bước)

Cần: tài khoản Kaggle, dataset CUB-200-2011, file checkpoint ViT.

1. Vào Kaggle, tạo **New Notebook**.
2. Chọn **File → Import Notebook**, tải lên file `.ipynb` trong `tools/notebooks/` (đêm 2 dùng `kaggle_night2_gate_seeds.ipynb` và `kaggle_night2_align_seeds.ipynb`, mỗi file một notebook).
3. Ở **Input**, thêm: dataset CUB-200-2011 và checkpoint ViT-B/16 (`vit-base-patch16-224-in21k`).
4. Ở **Settings**: Accelerator chọn **GPU T4**, **Internet: On**.
5. Bấm **Save Version → Save & Run All (Commit)**. Chế độ này chạy không cần bạn ngồi canh, có thể tắt máy.
6. Sáng hôm sau, vào tab **Output** của notebook, tải file `*_results.zip`.
7. Gửi file zip cho tôi. Tôi đọc kết quả, lưu vào `results/` và đẩy lên GitHub.

**Bên trong mỗi notebook** (tự động):
tải mã nguồn sạch từ GitHub → cài thư viện → tìm dataset và checkpoint → chạy thử nhanh (smoke test) cho từng cấu hình → chạy thật lần lượt → lưu kết quả từng lần chạy → gom thành file zip.

Nếu một lần chạy lỗi, các lần sau vẫn chạy tiếp, lỗi được ghi lại thay vì dừng cả đêm.

**Lưu ý:** không chạy lại notebook đêm 1. Quota GPU Kaggle khoảng 30 giờ mỗi tuần; đêm 2 tốn khoảng 4.2 giờ.

---

## 7. Bảng từ khó (giải thích ngắn)

| Từ | Nghĩa dễ hiểu |
|---|---|
| Adapter | Module nhỏ gắn thêm vào mô hình lớn để dạy kiến thức mới mà không sửa mô hình gốc |
| QuanTA | Loại adapter dùng phép tensor, ít tham số hơn adapter thường |
| Forgetting | Mức độ quên các loài đã học (thấp là tốt) |
| NCM | Phép đo phụ cho biết "mắt nhìn" tốt đến đâu, tách khỏi bước ra quyết định |
| Classifier alignment | Bước chỉnh lại bộ ra quyết định cho công bằng giữa loài cũ và mới |
| Seed | Số ngẫu nhiên; đổi seed để biết kết quả có ổn định không |
| Smoke test | Chạy thử rất ngắn để bắt lỗi trước khi chạy thật |
| Routing | Cơ chế chọn/trộn adapter nào cho một ảnh (hiện không có tác dụng) |
| Tham số | Con số mô hình phải học; càng ít thì càng nhẹ, rẻ |

---

## 8. Tóm tắt một câu

Đã sửa lỗi lớn, có kết quả đáng tin cho thấy QuanTA ngang bottleneck với chưa tới một phần tư số tham số; **chưa** chứng minh được nó chính xác hơn, và đang kiểm tra thêm bằng nhiều seed trước khi chạy bản đầy đủ 10 đợt.
