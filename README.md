# CVPR26-QKD
[CVPR 2026] The code repository for "Quantum-Gated Task-interaction Knowledge Distillation for Pre-trained Model-based Class-Incremental Learning" in PyTorch.


## Repository notes (QuanTA / routing extension)

- `_qkd_ta_reference/` is a snapshot of the separate **Q-KD-TA** research repository (QuanTA adapters + QKD on CUB). It is kept as a **reference only**: its numbers use a different pipeline and must not be compared directly with results in `results/`. It is not imported by the main code.
- `exps/cub/` holds experiment configs. `tools/gen_screen_configs.py` generates the stage-1 (3-task) screening matrix and the stage-2 (10-task, seeds 1993/1994/1995) configs.
- `tools/log_to_json.py` converts a trainer log into the result-JSON schema in `results/`. `results/supervised_routing_lambda_ablation_3task.json` was transcribed manually from a summary table (`data_source` and `verified_from_log` mark this).
- `ca_stats_consistent` (default `false`): when `true`, classifier-alignment statistics use the test-time pipeline instead of the legacy training forward that includes a freshly created identity adapter. Default keeps earlier results reproducible.
- Do not commit datasets, checkpoints or large logs (see `.gitignore`).
