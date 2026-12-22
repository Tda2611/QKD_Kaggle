# Các hướng có thể làm (cập nhật 2026-12-22)

Mọi hướng dưới đây **là giả thuyết**, chưa được xác nhận bằng thí nghiệm, trừ khi ghi "đã đo". Số liệu đã đo nằm ở `results/night1_comparison_3task.md`.

## Hiện trạng (đã đo, 3 task, CUB)
- QuanTA (270k tham số) ngang bottleneck (1.19M) về chất lượng feature (NCM ≈ 94.4 so với 94.2). Độ chính xác không alignment: 92.79 so với 91.77 (3 seed), nhưng QuanTA forgetting cao hơn (7.93 so với 5.76).
- Alignment cho +3 điểm ở cả hai adapter. Có alignment: QuanTA 96.16–96.34, bottleneck 96.57 (1 seed).
- Trộn đều (uniform) gần ngang router lượng tử. Dư địa routing khoảng 0.9 điểm (đã đo ở 3 task).
- Chưa có kết quả 10 task. Mốc bài QKD trên CUB B0-Inc20: 93.54 (trung bình). Baseline tái hiện của repo: 92.557 (chưa rõ cùng định nghĩa trung bình).

## Hướng 1 — Hiệu chỉnh logit giữa các task (ưu tiên cao nhất)
**Giả thuyết.** QKD huấn luyện CE chỉ trên lớp của task hiện tại (công thức 14 của bài). Lúc suy luận phải so logit giữa các task, nhưng chúng không cùng thang đo, nên head lệch về task mới. Khoảng cách NCM (≈ 94.85) so với classifier không alignment (≈ 89 ở task cuối) khớp với giả thuyết này. QuanTA dẻo hơn nên lệch nặng hơn.
**Cách kiểm tra (không tốn GPU huấn luyện mới):** từ checkpoint hoặc log, đo trung bình và độ lớn logit của lớp thuộc task i trên mẫu của task j. Nếu logit task mới lớn hơn hệ thống, giả thuyết đúng.
**Cách sửa có thể thử:** chuẩn hóa logit theo task, head cosine, nhiệt độ hoặc bias học được theo task, đưa thống kê lớp cũ vào lúc huấn luyện (alignment trong vòng lặp thay vì sau cùng).
**Chi phí:** thấp (đo), trung bình (sửa). **Rủi ro:** alignment đã sửa phần lớn vấn đề này, nên dư địa có thể chỉ còn nhỏ. **Tiềm năng:** cao nếu sửa được mà không cần alignment, hoặc nếu cải thiện cả QKD gốc.

## Hướng 2 — Alignment có nguyên tắc
**Ý tưởng.** Alignment là nguồn tăng chính (+3) nhưng đang là bước hậu xử lý có sẵn. Hai chỗ có thể làm: thống kê Gauss lấy đúng từ pipeline lúc test (`ca_stats_consistent`, đã thêm, mới 1 seed: +0.18), và thay Gauss bằng ước lượng tốt hơn.
**Kiểm tra:** đêm 2 chạy `ca_stats_consistent` thêm seed. **Rủi ro:** mức tăng nhỏ, khó thành đóng góp một mình.

## Hướng 3 — Đối chứng "trộn đều" cho router của QKD (phân tích)
**Quan sát.** Bảng 3 của QKD chỉ so router với "chọn ngẫu nhiên một adapter". Chưa có đối chứng trộn đều.
**Ý tưởng:** chạy trộn đều và router trên nhiều benchmark, 10 task. Nếu trộn đều ngang router thì lợi ích đến từ "trộn" chứ không từ "lượng tử".
**Chi phí:** trung bình đến cao (10 task, nhiều benchmark). **Rủi ro:** là kết quả phủ định, tùy vào cách trình bày và kiểm chứng ở nơi khác.

## Hướng 4 — Adapter gộp được, chi phí suy luận không tăng theo số task
**Ý tưởng.** Adapter QuanTA tuyến tính (khi không bật gelu/gate) gộp được thành một ma trận cho mỗi block. Với trộn đều, tổng t adapter cũng là một ma trận, nên suy luận không tăng theo t. Bottleneck có ReLU nên không gộp được.
**Cần đo:** độ lệch số học sau khi gộp, độ trễ và bộ nhớ so với t adapter riêng.
**Mâu thuẫn:** gelu và gate phá tính gộp được. Nếu theo hướng này thì không dùng hai biến thể đó.
**Chi phí:** thấp (không huấn luyện lại). **Tiềm năng:** là điểm mạnh về hiệu quả, nhưng khó đứng một mình ở hội nghị lớn.

## Hướng 5 — Đường cong tham số – độ chính xác
**Ý tưởng.** Hiện mỗi loại adapter chỉ có 1 điểm. Chạy nhiều mức tham số (đổi `quanta_tensor_dims`, `quanta_gate_pairs`, và hạng của bottleneck) để vẽ đường cong, như hình 4 của bài QuanTA (đo trên LLaMA, không phải bài toán này).
**Chi phí:** khoảng 5 đến 6 run 3 task, khoảng 3.5 giờ GPU. **Rủi ro:** phần lớn các cấu hình cần kiểm tra trước là chạy được, vì tích kích thước phải bằng 768.

## Hướng 6 — Chia sẻ hoặc đóng băng một phần cổng tensor giữa các task
**Ý tưởng.** Mỗi task hiện có đủ 3 cổng riêng. Cho một cổng dùng chung (đóng băng sau task 1), chỉ huấn luyện các cổng còn lại. Cổng đóng băng không quên, và số tham số mỗi task giảm.
**Chi phí:** cần thêm tùy chọn trong code, rồi vài run 3 task. **Rủi ro:** chưa rõ độ chính xác có giảm không.

## Hướng 7 — Cổng đầu vào (gate) làm cơ chế nhẹ thay router
**Quan sát (1 seed).** Gate có forgetting thấp nhất (4.11 so với 7.93), chỉ thêm 9k tham số. Có thể coi là một cơ chế chọn theo từng token, rẻ hơn router lượng tử.
**Kiểm tra:** đêm 2 chạy thêm 2 seed. Nếu giữ được lợi thế mới đáng đào sâu. **Mâu thuẫn:** phá tính gộp được (hướng 4).

## Hướng nên dừng
- **Router lượng tử và router có giám sát:** độ chính xác routing gần ngẫu nhiên, dư địa tối đa khoảng 0.9 điểm, không tăng khi thêm giám sát. Đừng đầu tư tiếp trừ khi có ý tưởng mới.
- **Warm start:** forgetting cao hơn (8.42).

## Thứ tự đề xuất
1. Chạy đêm 2 (đã sẵn sàng): gate và alignment thêm seed.
2. Hướng 1: đo logit theo task.
3. Tùy kết quả:
   - Hướng 1 đúng: thử cách sửa, rồi lên 10 task.
   - Hướng 1 sai và gate vững: hướng 7 cộng 5 cộng 6.
   - Cả hai không vững: hướng 4 cộng 5, chấp nhận câu chuyện hiệu quả.
4. Chỉ chạy 10 task × 3 seed (khoảng 12 giờ GPU) khi đã có một hướng vững.

## Điều kiện tối thiểu để nghĩ đến một bài ở hội nghị hạng cao
- Tái hiện được mốc của bài QKD (93.54 trên CUB B0-Inc20) trước khi so sánh.
- Kết quả 10 task nhiều seed.
- Nhiều benchmark (bài QKD báo cáo CIFAR, CUB, IN-R, IN-A, ObjectNet).
- Một insight có kiểm chứng bằng đo đạc, không chỉ tăng số.
