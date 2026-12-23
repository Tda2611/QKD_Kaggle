# Night 8: paper-exact router training (training_routing=historical_only, routing_controller=quantum), ImageNet-A, 5 tasks, seed 1993

One run, valid (status ok, 9934 s on the Kaggle GPU). No classifier alignment. Test set about 100 classes x ~8 images; single run, noise about 2 points.
Head accuracy / NCM accuracy (%), task 4 (all 100 classes seen):

| mode | head | NCM |
|---|---|---|
| router_T (learned QGTM) | 50.12 | 67.11 |
| uniform_T | 50.12 | 67.11 |
| merged_uniform (1 pass) | 50.36 | 67.23 |
| merged_gn (1 pass) | 49.64 | 67.11 |
| merged_sum (1 pass) | 20.24 | 26.99 |
| oracle (true task's adapter) | 53.86 | 74.94 |
| backbone_only (no adapter) | 45.18 | 57.35 |

Curve: 81.56, 69.57, 66.19, 54.60, 50.12; average 64.41; forgetting 18.80; final NCM 67.11.
QGTM routing accuracy per task: 100 (1 task), 52.17, 32.59, 26.58, 22.17 (chance 50, 33, 25, 20). Mean alpha stays at 1/t.

Findings:
- router_T equals uniform_T to the last digit at every task: the QGTM trained the paper way (historical_only) also does not leave uniform weights, although its gradient is non-zero (3e-3 to 8e-3).
- Oracle gap grows with the number of tasks: head +0.0, +1.6, +1.4, +3.9, +3.7; NCM +0.0, +2.2, +5.1, +5.9, +7.8. A perfect router would be worth about 4 points (head) / 8 points (NCM) at 5 tasks, not nothing, and still far below the +10 of alignment.
- Adapters help on ImageNet-A: backbone_only NCM 57.35 vs 67.11 (+9.8). (The head column of backbone_only is not meaningful: the head was trained on adapted features.)
- One-pass merged_uniform stays within 0.25 points of the T-pass result (head) and 0.12 (NCM); GlobalNorm is not better; plain sum collapses.
- Compared with night 7 (include_current_fused, same seed): final head 54.22 there vs 50.12 here, NCM 67.11 in both. The paper-exact objective gives a lower head accuracy; one seed each.
Caveat: oracle uses test labels (diagnostic upper bound for choosing the adapter, the head still ranks all classes).
