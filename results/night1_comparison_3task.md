# Night-1 (3-task CUB, ViT-B/16 IN21K) — 10 runs, all valid (RUN_INFO adapter class checked)

Average accuracy (CNN) / forgetting / final NCM. Seed 1993 unless noted. Single seed per variant = indicative only.

## No alignment, 3 seeds
| adapter | params | s1993 | s1994 | s1995 | mean | mean forgetting | mean final NCM |
|---|---|---|---|---|---|---|---|
| QuanTA base | 270,336 | 93.19 | 92.26 | 92.91 | 92.79 | 7.93 | 94.40 |
| bottleneck | 1,189,632 | 92.51 | 93.40 | 89.39 | 91.77 | 5.76 | 94.21 |

## QuanTA variants (seed 1993, no alignment; base = 93.19 / NCM 94.85)
| variant | avg acc | forgetting | final NCM |
|---|---|---|---|
| gelu | 93.84 | 5.98 | 94.49 |
| gate (279,564 params) | 94.04 | 4.11 | 94.44 |
| warm start | 94.03 | 8.42 | 94.73 |

## Classifier alignment (seed 1993)
| run | avg acc | forgetting |
|---|---|---|
| QuanTA + CA | 96.16 | 2.66 |
| QuanTA + CA (ca_stats_consistent) | 96.34 | 1.80 |
| bottleneck + CA | 96.57 | 2.06 |
