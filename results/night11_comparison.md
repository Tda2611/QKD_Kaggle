# Night 11: control headonly / firstonly + alignment (ImageNet-R, 10 task, QuanTA, seed 1993)

Dữ liệu: 24,002 ảnh train / 5,998 ảnh test (đúng bằng số ảnh của nhóm), 200 lớp, 20 lớp/task. Đánh giá trên tập **test** 5,998 ảnh;
báo cáo QOrth của nhóm đánh giá trên **validation** 4,805 ảnh lấy từ train, nên số tuyệt đối không so trực tiếp được.
Không chạy mode `full` trên ImageNet-R (quá dài), nên chỉ có hai nhánh control.

| mode | đường cong head (10 task) | avg | final | forgetting | thời gian |
|---|---|---|---|---|---|
| firstonly | 92.26, 89.90, 87.29, 85.25, 84.18, 82.32, 81.48, 81.15, 80.03, 79.36 | 84.32 | 79.36 | 4.47 | 12,839 s |
| headonly | 85.53, 79.57, 76.70, 72.70, 70.86, 68.92, 68.46, 68.25, 66.90, 65.94 | 72.38 | 65.94 | 6.42 | 10,350 s |
| (tham chiếu) backbone đóng băng + NCM cosine, không alignment | 75.1 ... 53.4 | 60.86 | 53.4 | | |

Cuối cùng so với báo cáo QOrth (validation, 1 seed): firstonly 77.52 và headonly 65.74 trong báo cáo, so với 79.36 và 65.94 ở đây. Cùng chiều và cùng mức, nhưng khác tập đánh giá.

## Kết luận
- Adapter của task 0 cho +13.4 điểm final so với không adapter (79.36 vs 65.94), đồng nhất với ImageNet-A (+4.7).
- Alignment trên backbone đóng băng đã cho 72.38 avg so với 60.86 của NCM đóng băng (+11.5), nên phần lớn tăng đến từ việc huấn luyện head với alignment.
- Chưa có nhánh `full` trên ImageNet-R trong repo này, nên chưa thể tự kiểm câu "adapter sau task 0 không thêm gì" trên ImageNet-R; chỉ so được với con số `full` của nhóm (khác tập đánh giá).
- Hạn chế: 1 seed, khác tập đánh giá với nhóm.
