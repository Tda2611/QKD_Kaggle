# QKD / QuanTA Experiment Results

Dataset: CUB-200-2011, ViT-B/16 IN21K, seed 1993 unless noted otherwise.
The 3-task runs use 20 initial classes and increments of 20 classes.

## Main results collected

| ID | Adapter | Router | Classifier alignment | Avg. accuracy | Forgetting | Status |
|---|---|---|---:|---:|---:|---|
| B0 | Bottleneck | Uniform | No | 90.20% | 10.20% | completed |
| B1 | Bottleneck | Uniform | Yes | ~96.46% | not recorded consistently | completed |
| U0 | Bottleneck | Quantum + utility | No | 87.639% | not recorded | completed |
| U1 | Bottleneck | Utility sharp | No | 84.59% final-stage | not recorded | completed |
| U2 | Bottleneck | Utility + score scale | No | 84.65% final-stage | not recorded | completed |
| A0 | Bottleneck | Uniform/quantum | Yes | 96.50%–96.77% stage values | 1.54% | completed |
| Q0 | QuanTA | Uniform | Yes | 96.50% | 1.54% | completed |
| Q1 | QuanTA | Quantum | Yes | 96.50% | 1.54% | completed |
| Q4 | QuanTA + functional signature | Uniform | Yes | 96.50% | 1.54% | completed; representation not exercised by uniform router |
| Q2 | QuanTA | Uniform | No | pending | pending | next run |
| Q3 | QuanTA | Quantum | No | pending | pending | next run |
| Q5 | QuanTA | Uniform | No | 91.127% | 5.17% | completed; Git-style reproduction |
| Q6 | QuanTA | Quantum | No | 91.087% | 5.26% | completed; Git-style reproduction |

## QuanTA reference repository results

These are results reported in `Q-KD-TA` and use a different pipeline, so they
must not be compared directly with the alignment-enabled runs above.

| Adapter | Router | Seeds | Average accuracy | Forgetting |
|---|---|---:|---:|---:|
| Bottleneck | Uniform | 1993/94/95 | 91.134% mean | 5.993% mean |
| QuanTA | Uniform | 1993/94/95 | 92.687% mean | 6.962% mean |
| QuanTA | Quantum | 1993 | 93.343% | 5.120% |

## Interpretation

- Classifier alignment is currently the largest measured source of accuracy gain.
- QuanTA is approximately tied with the bottleneck adapter when alignment is on.
- Quantum routing remains close to uniform in the current implementation.
- Utility routing has non-zero gradients but has not improved final accuracy.
- Oracle results use test labels and are diagnostics only, not deployable results.

## Output files

- `results/router_oracle_3task_seed1993.json`
- `results/router_utility_3task_seed1993.json`
- `results/qkd_utility_sharp_3task.json` (Kaggle output)
- `results/qkd_utility_sharp_scaled_3task.json` (Kaggle output)
- `results/qkd_classifier_alignment_3task.json` (Kaggle output)
- `results/qkd_alignment_utility_3task.json` (Kaggle output)

Kaggle outputs should be copied into `results/` after each run before making
the next comparison.
