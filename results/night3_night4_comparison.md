# Night 3 (CUB logit diagnostic) and night 4 (ImageNet-A), 3 tasks, seed 1993 only

All runs valid (correct adapter class). Single seed: differences below ~2 points are not conclusive (CUB seed spread was ~1.7).
ImageNet-A split is a random per-class 80/20 split (prepare_imagefolder_split.py), NOT the official split.

## Night 3: CUB, where does the error come from
| Run | Final acc | Final task-selection acc | Final within-task acc (oracle block) |
|---|---|---|---|
| QuanTA, no alignment | 88.81 | 90.69 | 97.42 |
| Bottleneck, no alignment | 85.71 | 87.64 | 97.19 |
| QuanTA + align + castats | 95.55 | 97.13 | 97.95 |

Within-task accuracy is ~97% in every run; the loss is almost entirely choosing the wrong task block.
Direction of the wrong choice differs (final step, true task -> predicted task):
- QuanTA no align: old task 0 -> new task 2 = 11.1% (recency).
- Bottleneck no align: task 1 -> task 0 = 17.2%, task 2 -> task 0 = 8.0% (primacy).

## Night 4: ImageNet-A, 20 classes/task
| Run | Acc curve | Avg | Forgetting | Final NCM |
|---|---|---|---|---|
| Frozen backbone + prototypes (cosine) | 77.10, 67.66, 65.39 | 70.05 | - | - |
| QuanTA, no align | 81.56, 70.92, 63.77 | 72.08 | 15.30 | 72.07 |
| Bottleneck, no align | 79.89, 65.76, 60.53 | 68.73 | 10.18 | 69.84 |
| QuanTA + align + castats | 81.56, 74.18, 74.09 | 76.61 | 6.64 | 72.87 |
| Bottleneck + align | 79.89, 74.18, 71.66 | 75.24 | 7.94 | 69.64 |

Frozen control over 10 tasks: avg 58.97 (cosine) / 59.05 (L2), final 48.5.
