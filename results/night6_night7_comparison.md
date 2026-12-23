# Night 6 (ImageNet-A logit calibration, 3 tasks) and night 7 (fusion rules, 5 tasks), seed 1993 only

All 6 runs valid (correct adapter class, smoke passed). Random per-class 80/20 split of ImageNet-A, not the official split.
Every run used `routing_controller=uniform` except `ina_base_quantum_modeeval_5task` (`quantum`). Single seed: differences below ~1 point are not conclusive.

## Night 6: accuracy and offline per-block calibration (task 2 = last of 3 tasks)

| Run | Final acc | Task selection | Oracle-block within-task | Best per-block affine (fit on TEST, upper bound) | own_scale | own_zscore |
|---|---|---|---|---|---|---|
| QuanTA, no align | 64.17 | 72.07 | 80.36 | 66.80 | 65.39 | 63.16 |
| Bottleneck, no align | 60.53 | 71.66 | 76.52 | 61.54 | 60.73 | 61.13 |
| QuanTA + align + castats | 74.09 | 81.98 | 84.41 | 75.10 | 73.48 | 71.46 |

- Best per-block affine calibration gains +2.6 / +1.0 / +1.0 points; alignment gains +9.9 (QuanTA). Per-block scale/shift does not reproduce alignment.
- Alignment improves BOTH task selection (+9.9) and within-task accuracy (+4.0); on ImageNet-A within-task accuracy is ~80%, not ~97% as on CUB.
- Misassignment (no align, final step): QuanTA true task 1 -> block 0 16.9%, true task 2 -> block 0 17.5%; bottleneck 23.8% and 23.8%. Primacy bias toward block 0.
- G1: max |mean block logit| = 0.394 over all runs (block logits are zero-centred, as the class-sum invariance predicts).
- G2: Spearman(gap, misassignment share) = -0.78 pooled (24 points, steps overlap), -0.74 / -0.93 / -0.64 per run.

## Night 7: same trained adapters, different fusion rules (final task 4 of 5), head accuracy / NCM accuracy

| Run | router_T | uniform_T | merged_uniform (1 pass) | merged_gn (1 pass) | merged_sum (1 pass) |
|---|---|---|---|---|---|
| quantum router, no align | 54.22 / 67.11 | 54.22 / 67.11 | 53.85 / 67.47 | 53.25 / 66.75 | 18.55 / 20.96 |
| uniform, no align | 53.13 / 67.35 | 53.13 / 67.35 | 52.77 / 66.99 | 52.29 / 66.51 | 16.39 / 21.45 |
| uniform + align + castats | 68.43 / 66.75 | 68.43 / 66.75 | 68.19 / 66.87 | 68.92 / 66.51 | 18.07 / 20.84 |

- The trained QGTM did not specialise: mean alpha stays at 1/t (e.g. 0.1997 to 0.2002 for t=5), routing accuracy 17.7-22% (chance 20-25%). So router_T equals uniform_T to two decimals.
- One-pass merged_uniform differs from the T-pass fusion by at most 0.55 points (head) and 0.81 points (NCM) over all tasks and runs (T times fewer ViT passes).
- merged_gn is not consistently better or worse than merged_uniform (head difference ranges from -1.6 to +0.7 over tasks and runs). The unnormalised merged_sum collapses (16-19%).
- Training routing used `include_current_fused`; the paper-exact `historical_only` router was not tested.
