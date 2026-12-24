# Night 10: control headonly / firstonly + alignment (ImageNet-A, 3 task, QuanTA, 2 seed)

Mode: `full` = adapter mới cho mỗi task (night 9, alignment gốc `ca_stats_consistent=False`);
`firstonly` = chỉ giữ adapter task 0, các task sau chỉ huấn luyện head + alignment;
`headonly` = backbone đóng băng không adapter, chỉ head + alignment. Test 494 ảnh (SE ~2 điểm); test task 0 chỉ 179 ảnh (SE ~3 điểm).

| seed | mode | đường cong head | avg | final | forgetting |
|---|---|---|---|---|---|
| 1993 | full | 81.56, 74.73, 75.30 | 77.20 | 75.30 | 5.31 |
| 1993 | firstonly | 83.24, 74.18, 73.68 | 77.03 | 73.68 | 6.10 |
| 1993 | headonly | 77.09, 69.02, 67.61 | 71.24 | 67.61 | 6.34 |
| 1994 | full | 86.33, 72.69, 68.64 | 75.89 | 68.64 | 17.55 |
| 1994 | firstonly | 81.29, 71.59, 67.50 | 73.46 | 67.50 | 13.94 |
| 1994 | headonly | 76.98, 71.96, 64.09 | 71.01 | 64.09 | 13.24 |

Trung bình 2 seed (avg / final): full 76.55 / 71.97; firstonly 75.25 / 70.59; headonly 71.13 / 65.85.

## Kết luận
- Adapter có ích: headonly thấp hơn firstonly khoảng 4 điểm avg và 4.7 điểm final (cả hai seed cùng chiều).
- Adapter riêng cho task 1, 2 gần như không thêm: full hơn firstonly +1.3 avg / +1.4 final (seed 1993 +0.17/+1.62; seed 1994 +2.43/+1.14), trong khoảng nhiễu. Đây là cùng kết luận với báo cáo QOrth trên ImageNet-R (firstonly ≈ protect).
- Điểm nhiễu: task 0 huấn luyện giống hệt giữa full và firstonly nhưng đo ra 81.56 vs 83.24 (seed 1993) và 86.33 vs 81.29 (seed 1994), tức chạy lại cùng cấu hình danh nghĩa đã lệch tới 5 điểm. Chênh vài điểm ở bảng này chưa đủ kết luận.
- Hạn chế: 2 seed, 494 ảnh test, split ngẫu nhiên của nhóm, chưa có seed 1995. `Trainable params: 428768` giống nhau ở mọi mode vì là đếm lúc tạo mô hình, không phải đếm sau khi chọn mode.
- Thời gian mỗi lần chạy: 609 đến 972 giây.
