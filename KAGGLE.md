# Chạy trên Kaggle

1. Tạo Notebook, bật `GPU T4 x2` hoặc `GPU P100`, rồi clone repo:

```python
%cd /kaggle/working
!git clone https://github.com/Frank-lilinjie/CVPR26-QKD.git
%cd /kaggle/working/CVPR26-QKD
!pip install -q -r requirements.txt
```

2. Dataset dạng thư mục cần đặt trong Kaggle Dataset và mount dưới `/kaggle/input`.
Đặt biến môi trường trỏ tới thư mục chứa các thư mục `cub`, `imagenet-r`,...:

```python
import os
os.environ["QKD_DATA_ROOT"] = "/kaggle/input/<ten-dataset-root>"
os.environ["QKD_PRETRAIN_ROOT"] = "/kaggle/input/<ten-pretrain-root>"
```

Các file checkpoint ViT phải nằm trong `QKD_PRETRAIN_ROOT`. Với CUB, cấu trúc cần là:
`cub/train/<class>/*.jpg` và `cub/test/<class>/*.jpg`.

3. Chạy thí nghiệm. Kaggle chỉ có GPU `cuda:0`, nên dùng config đã đổi device về `0`:

```python
!python main.py --config exps/cub/quan_adapter.json
```

Kết quả và log được ghi vào `/kaggle/working/CVPR26-QKD/logs`.
