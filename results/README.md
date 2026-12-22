# Recorded results

These JSON files record the completed CUB B0-Inc20 runs performed on Kaggle.

- `baseline_v1.json`: `paper_mode=false`
- `paper_v1.json`: `paper_mode=true`, learning rate `0.008`

The baseline uses the Kaggle-compatible loader and `timm` pretrained fallback, not the untouched original repository checkpoint setup.

## Label warning

Files `quanta_*`, `supervised_routing_*`, `router_*` and the 96.4-96.5% figures predate commit `40b0bf0` (adapter_type was not forwarded), so their "QuanTA" label is suspected to be bottleneck. Valid QuanTA/bottleneck runs (with `[RUN_INFO]`) are in `adp_*`, `night1_*` and `night1_comparison_3task.md`.
