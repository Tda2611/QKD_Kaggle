# Night-2 (3-task CUB) — 7 valid runs; combined with night-1 for 3 seeds (1993/1994/1995)

## Gate vs base, no alignment
| | s1993 | s1994 | s1995 | mean acc | mean forgetting |
|---|---|---|---|---|---|
| QuanTA base | 93.19 | 92.26 | 92.91 | 92.79 | 7.93 |
| QuanTA gate | 94.04 | 92.01 | 91.24 | 92.43 | 6.04 |
Gate's seed-1993 advantage did not replicate (acc -0.36 vs base on the 3-seed mean).

## With alignment (QuanTA uses ca_stats_consistent)
| | s1993 | s1994 | s1995 | mean acc | mean forgetting |
|---|---|---|---|---|---|
| QuanTA 270k | 96.34 | 97.32 | 95.64 | 96.43 | 3.09 |
| bottleneck 1.19M | 96.57 | 97.24 | 95.58 | 96.46 | 2.66 |
Paired differences (QuanTA - bottleneck): -0.23, +0.08, +0.06. Seed effect dominates.

## Gate + alignment + castats (s1993 only): 96.29 / forgetting 2.06 (QuanTA castats s1993: 96.34 / 1.80).
