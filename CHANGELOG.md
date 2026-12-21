# Changelog

## 2026-12-21
- **Fixed** `adapter_type` / `quanta_*` options were never forwarded by `utils/inc_net.get_backbone`, so
  "QuanTA" configs trained the bottleneck adapter. Earlier QuanTA-labelled results of this repo are
  suspected mislabeled (not yet confirmed by logs); see `FULL_RESEARCH_REPORT.md` section 18. Data kept.
- **Added** `[RUN_INFO]` log line per task (adapter class, parameter counts, config path, git commit, seed)
  and a hard failure when `adapter_type` disagrees with the instantiated adapter (`utils/run_info.py`).
- **Added** (default off) `quanta_nonlinearity`, `quanta_input_gate`, `adapter_warm_start`, `log_ncm`,
  `ca_stats_consistent`.
- **Fixed** utility diagnostics were never accumulated in `models/quan_adapter.py`.
- **Added** result JSON for the six lambda ablations (manually transcribed, marked unverified), config generator,
  log-to-JSON tool, `.gitignore` entries.
- **Known hazard** `TaskRepresentationBank` silently falls back to SVD when adapters lack `task_signature`
  (e.g. functional mode with bottleneck).

## 2026-12-21 (Kaggle confirmation run at d733614)
- `adp_base_3task` confirmed the QuanTA adapter is now instantiated (`QuanTAAdapter`, 270,336 params/task,
  RUN_INFO ok) but **training diverged**: task-0 train accuracy at chance (3.2%, CE = ln 20), NCM at chance,
  loss `nan` from task 1. The smoke test passed anyway because it did not check loss/accuracy.
  This run is **invalid for any accuracy conclusion**; its log is kept as a negative result.
- Probable cause: `quanta_scale` defaulted to 1.0, while the reference Q-KD-TA pipeline uses
  `scale = ffn_adapter_scalar = 0.1` (same lr 0.05). Default changed to 0.1; hypothesis, to be confirmed by rerun.
- Added a hard stop on non-finite loss and a loss-sanity check (finite, < 5) to the Kaggle smoke test.
