# Adapter comparison, 3 tasks, seed 1993 (valid runs only)

Same protocol: CUB B0-Inc20, 3 tasks, 20 epochs/task, uniform router, no classifier alignment, ViT-B/16 IN21K.
Source: `results/adp_base_3task_confirm_v2/summary.json`, `results/adp_bottleneck_3task_v1/summary.json`
(both verified from logs via `[RUN_INFO]`). Single seed: differences below ~1 point are not conclusions.

| | Bottleneck | QuanTA (base, scale 0.1) |
|---|---:|---:|
| Adapter params / task | 1,189,632 | **270,336** (22.7%) |
| Average accuracy | 92.51 | **93.19** |
| Final accuracy (task 3) | 88.34 | **89.05** |
| Forgetting | **5.89** | 9.03 |
| Accuracy curve | 97.13, 92.06, 88.34 | 96.46, 94.07, 89.05 |
| NCM after task 3 (feature quality, diagnostic) | 94.845 | 94.845 |
| Train time (3 tasks, Kaggle T4) | **1874 s** | 2214 s |

Reading: feature quality (NCM) is identical; accuracy differences come from classifier calibration
(QuanTA is more plastic on new tasks and forgets more at the classifier level). The supported claim is
parameter efficiency at equal feature quality, not an accuracy gain. QuanTA is ~18% slower to train.
