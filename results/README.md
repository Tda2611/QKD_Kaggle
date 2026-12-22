# Recorded results

These JSON files record the completed CUB B0-Inc20 runs performed on Kaggle.

- `baseline_v1.json`: `paper_mode=false`
- `paper_v1.json`: `paper_mode=true`, learning rate `0.008`

The baseline uses the Kaggle-compatible loader and `timm` pretrained fallback, not the untouched original repository checkpoint setup.

## Label warning

Files `quanta_*`, `supervised_routing_*`, `router_*` and the 96.4-96.5% figures predate commit `40b0bf0` (adapter_type was not forwarded), so their "QuanTA" label is suspected to be bottleneck. Valid QuanTA/bottleneck runs (with `[RUN_INFO]`) are in `adp_*`, `night1_*` and `night1_comparison_3task.md`.

## Routing-controller warning (nights 1-6)

Every adapter run from night 1 to night 6 used `routing_controller: uniform`: the quantum router (QGTM) was never trained
(`QGTM_grad 0`, `Alpha_mean` exactly 1/t). So these runs are "uniform fusion + adapter", not full QKD.
The `routing_accuracy` field (34.74 / 36.23) in their summaries is NOT a measurement of the quantum router: uniform weights always
argmax to task 0, so it only equals the share of task-0 samples. Night 7 adds a run with `routing_controller: quantum`
(`ina_base_quantum_modeeval_5task`) so that the router can be evaluated for real.

