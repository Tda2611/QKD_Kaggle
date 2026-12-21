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
