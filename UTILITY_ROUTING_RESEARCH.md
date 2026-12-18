# Đề xuất nghiên cứu: Utility-Aware Routing và Router Distillation cho QKD

## 1. Mục tiêu

Nghiên cứu cách lựa chọn và kết hợp các adapter trong học liên tục theo lớp. Với mỗi mẫu, router cần ước lượng adapter nào giúp phân loại tốt. Khi học task mới, router cũng cần giữ được hành vi hữu ích đã học trên các task trước.

Đề xuất này được thiết kế để thử trước trên QKD hiện tại. Sau đó có thể thay adapter bằng QuanTA để kiểm tra khả năng kết hợp. Đây là giả thuyết nghiên cứu, chưa có kết quả chứng minh hiệu quả hoặc tính mới.

## 2. Động lực

Theo `QUANTA_QKD_HANDOFF.md`, thí nghiệm ba task có Average Accuracy trung bình khoảng 91,454% với fused quantum và 91,134% với fused uniform. Routing accuracy khoảng 32–33%, gần mức ngẫu nhiên với ba task. Các kết quả này gợi ý cần kiểm tra router có thực sự phân biệt được mẫu và có giúp dự đoán hay không. Chênh lệch nhỏ qua ba seed chưa đủ để kết luận quantum routing có lợi.

Câu hỏi chính là adapter thuộc task thật có luôn hữu ích nhất cho phân loại không. Một adapter từ task khác có thể cung cấp đặc trưng hữu ích hơn cho một mẫu cụ thể. Mức hữu ích cần được đo bằng ảnh hưởng lên dự đoán, thay vì chỉ nhìn routing accuracy.

## 3. Utility-Aware Routing

Giả sử tại thời điểm học task t có các adapter ứng viên A₁,…,Aₜ và classifier chung h. Với mẫu huấn luyện (x, y), lần lượt đánh giá từng adapter theo cùng một quy trình inference và cùng tập lớp hợp lệ:

```text
Lᵢ(x,y) = CE(h(Aᵢ(x)), y)
qᵢ(x,y) = exp(-Lᵢ/τᵤ) / Σⱼ exp(-Lⱼ/τᵤ)
Lᵤ = KL(stopgrad(q) || α(x))
```

Ở đây α là trọng số router, τᵤ là nhiệt độ. Phân phối q dùng nhãn trong huấn luyện để tạo mục tiêu mềm. Khi suy luận chỉ dùng α(x), không cần nhãn. Tính mục tiêu với gradient bị chặn và kiểm tra adapter nào thật sự được đưa vào danh sách ứng viên ở từng giai đoạn.

Loss tổng ban đầu:

```text
L = L_CE + λ_KD L_KD + λ_u L_u
```

Giữ nguyên định nghĩa L_CE và L_KD của cấu hình đối chứng để phần thay đổi có thể đo được. Chỉ tính thêm Lᵤ khi có ít nhất hai adapter. Nếu chỉ có một adapter, phân phối router có một phần tử và loss không cung cấp tín hiệu phân biệt.

### Các điểm cần kiểm tra

- Adapter hiện tại có thể luôn thắng trên dữ liệu task mới. Ghi tần suất adapter được chọn và chênh lệch CE giữa các adapter.
- Mục tiêu đơn adapter có thể khác mục tiêu tối ưu fusion. Đo cả accuracy của adapter đơn và fusion sau khi huấn luyện.
- CE phụ thuộc classifier và cách xử lý các lớp. Dùng cùng classifier, mask và tiền xử lý trong mọi đối chứng.
- Chi phí tăng theo số adapter. Đo thời gian train, inference và bộ nhớ, thử lấy mẫu adapter nếu cần.
- Task ID accuracy thấp không tự nó chứng minh router thất bại. So sánh trực tiếp với uniform, oracle và ảnh hưởng lên accuracy.

## 4. Router Distillation

Trước khi học task t, lưu snapshot router cũ cùng các thành phần cần thiết để tạo đầu vào và tính điểm cho các adapter cũ. Với đặc trưng z có thể lấy từ dữ liệu hiện tại hoặc prototype đặc trưng cũ, so sánh phân phối cũ và phân phối router mới được chuẩn hóa trên cùng tập adapter cũ:

```text
p_old = router_cũ(z; adapters_cũ)
p_new_old = normalize(router_mới(z)[adapters_cũ])
L_router_KD = KL(stopgrad(p_old) || p_new_old)
L = L_CE + λ_KD L_KD + λ_u L_u + λ_r L_router_KD
```

Nếu lưu prototype, ghi rõ số lượng, kích thước, cách tạo và ngân sách bộ nhớ. Prototype phải được tính từ dữ liệu huấn luyện khi task cũ còn khả dụng, không dùng ảnh test. Nếu không dùng prototype, mô tả rõ distillation trên dữ liệu task hiện tại không đảm bảo bảo tồn router trên phân phối cũ.

Router cũ gần uniform có thể truyền lại hành vi kém hữu ích. Cần so sánh với tắt distillation và theo dõi entropy, độ lệch phân phối, forgetting và accuracy qua task.

## 5. Kế hoạch thực nghiệm

Trước tiên chạy CUB B0-Inc20 trong ba task với cùng seed, checkpoint ViT, split, epochs và classifier. Lưu commit, config, đường dẫn checkpoint và log. Sau khi kiểm tra ba task, mở rộng lên toàn bộ task và ít nhất ba seed khi ngân sách cho phép.

| Nhóm | Cấu hình | Mục đích |
|---|---|---|
| E0 | Uniform fusion | Đối chứng không học router |
| E1 | QKD router hiện tại | Đối chứng phương pháp hiện có |
| E2 | Oracle task ID | Chọn adapter theo task thật |
| E3 | Oracle adapter theo CE | Chọn adapter có CE thấp nhất theo nhãn thật |
| E4 | Utility routing | Đo đóng góp của loss utility |
| E5 | Utility routing + router KD | Đo đóng góp của distillation |
| E6 | Classical router + utility | Kiểm tra vai trò của mạch quantum |

E2 và E3 là đối chứng phân tích, dùng thông tin nhãn hoặc task thật tại test nên không phải kết quả suy luận task-agnostic hợp lệ. Oracle CE thấp nhất không nhất thiết cho top-1 cao nhất. Báo cáo cả CE và top-1, dùng cùng nhãn và classifier cho các adapter. Nếu E3 vượt E2, đây là bằng chứng theo giao thức đã chọn về tiềm năng lựa chọn adapter theo mẫu, chưa đủ để chứng minh khả năng tổng quát.

Các nhóm phải dùng cùng adapter bank và cùng cách fusion khi so sánh router. Khi so sánh quantum với classical, nêu số tham số và chi phí của từng router. Đối chiếu `historical_only` và `include_current_fused` riêng vì tập ứng viên khác nhau.

## 6. Chỉ số và tiêu chí đánh giá

- Average Accuracy, final accuracy, forgetting và accuracy matrix theo cùng định nghĩa baseline.
- Routing accuracy, confusion matrix, entropy và phân phối α theo task. Báo cáo sự khác biệt về hiệu quả phân loại khi thay router.
- Oracle gap giữa router và oracle theo CE, cùng tần suất chọn adapter hiện tại.
- Thời gian huấn luyện và inference, bộ nhớ GPU, số tham số và kích thước dữ liệu phụ trợ.
- Trung bình và độ lệch chuẩn qua seed. Ghi rõ số seed và mọi lần chạy lỗi.

Tín hiệu khả quan ban đầu là E4 cải thiện so với E1 và E0 trong cùng giao thức, sau đó E5 giúp giảm forgetting mà không làm suy giảm đáng kể accuracy cuối. Cần kiểm tra kết quả trên toàn bộ task và nhiều seed trước khi đưa ra kết luận.

## 7. Quan hệ với QuanTA và giới hạn

QuanTA trong bài báo gốc nghiên cứu fine-tuning LLM với tensor adaptation. Áp dụng nó vào ViT và CIL cần thực nghiệm riêng. Có thể giữ router và thay adapter bottleneck bằng QuanTA để so sánh, đồng thời báo cáo số tham số, thời gian, bộ nhớ và độ chính xác.

Utility routing, distillation router, prototype và các phiên bản kết hợp có thể đã xuất hiện ở những dạng liên quan. Cần khảo sát tài liệu chuyên sâu trước khi tuyên bố tính mới. Mạch quantum trong code hiện tại là mô phỏng cổ điển, chưa chứng minh lợi thế lượng tử hoặc hiệu quả trên phần cứng thật.

## 8. Lộ trình triển khai

1. Xác minh checkpoint pretrained thực sự được nạp và smoke test dừng đúng ba task.
2. Bổ sung đánh giá E0–E3 trên cùng checkpoint và cùng classifier.
3. Cài Lᵤ và chạy E4, ghi CE từng adapter cùng phân phối α.
4. Lưu snapshot router, thử E5 với và không có prototype.
5. Thêm classical router, chạy nhiều seed và toàn bộ task.
6. Tích hợp QuanTA khi có baseline và adapter đã kiểm thử.
