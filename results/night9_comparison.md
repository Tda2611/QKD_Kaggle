# Night 9: classifier alignment, original CA statistics (legacy, test=False) vs ca_stats_consistent (castats)

ImageNet-A, 3 tasks (60 of 200 classes), QuanTA, uniform router, 1 run per cell. Test set about 494 images, so the
binomial SE of one accuracy is about 2 points. Run-to-run noise on the same seed is visible: night 4 and night 6
gave the same castats seed-1993 run with task-1 accuracy 74.18 vs 74.73 (final 74.09 both times).

| seed | variant | curve | avg acc | final | forgetting | final NCM |
|---|---|---|---|---|---|---|
| 1993 | legacy (original) | 81.56, 74.73, 75.30 | 77.20 | 75.30 | 5.31 | 73.28 |
| 1993 | castats (night 6) | 81.56, 74.73, 74.09 | 76.79 | 74.09 | 6.64 | 72.87 |
| 1994 | legacy (original) | 86.33, 72.69, 68.64 | 75.89 | 68.64 | 17.55 | 71.59 |
| 1994 | castats | 86.33, 74.17, 67.95 | 76.15 | 67.95 | 19.75 | 71.59 |

Paired differences (legacy - castats), final accuracy: +1.21 (seed 1993), +0.69 (seed 1994).
Average accuracy: +0.41, -0.26. Forgetting: -1.33, -2.20 (lower is better for legacy).

Reading: the "fix" (ca_stats_consistent) does NOT show an improvement on ImageNet-A. The original alignment is equal or
slightly better in both seeds, but both gaps are inside the noise (SE about 2 points, run-to-run about 0.5), so the honest
statement is "no evidence that the fix helps; no evidence that it hurts". The earlier hypothesis that the original
statistics (train-time pipeline, test=False) are a bug that costs accuracy is not supported here.
NCM is identical across variants within a seed (computed before alignment).
Each run took 31-33 minutes. Only 2 seeds, QuanTA only.
