# Changelog

## 2026-12-21
- Removed outdated markdown files (REPORT.md, PROGRESS_REPORT.md, KAGGLE.md); history stays in git. Added LY_THUYET.md (theory notes, no LaTeX) and RESEARCH_DIRECTIONS.md.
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

## 2026-12-21 (adp_base_3task_confirm_v2 — first valid QuanTA run)
- Commit d209d37, seed 1993, 3 tasks x 20 epochs, QuanTA (270,336 params/task), uniform router, no classifier
  alignment. `[RUN_INFO]` confirms `QuanTAAdapter`. Training is stable after the scale fix (scale 0.1).
- Average accuracy 93.19%, forgetting 9.03%, curve [96.46, 94.07, 89.05], 36.9 min on Kaggle T4.
- NCM diagnostic (feature quality, uses old-class train images): 96.80 / 96.77 / 94.85 vs classifier 96.46 / 94.07 / 89.05.
  The ~5.8 point gap at task 3 is classifier calibration, not feature quality. Routing accuracy 34.74% is meaningless
  here (uniform router; ties resolve to task 0).
- Not yet comparable: needs the same-protocol bottleneck run (`adp_bottleneck_3task_v1`) and more seeds.
- Saved: results/adp_base_3task_confirm_v2/ (summary.json + log).

## 2026-12-21 (adp_bottleneck_3task_v1 — same-protocol bottleneck baseline)
- Bottleneck (`Adapter`, 1,189,632 params/task, commit 88597a0): avg 92.51%, forgetting 5.89%,
  curve [97.13, 92.06, 88.34], NCM 96.63 / 96.60 / 94.85, 31.2 min.
- Versus QuanTA base: +0.68 avg accuracy for QuanTA, +3.1 forgetting (worse), identical final NCM, 22.7% of the
  parameters, ~18% slower. Single seed. See results/adp_comparison_3task_seed1993.md.
- The earlier "QuanTA" no-alignment numbers (91.13% / 91.09%) match neither this bottleneck run nor the new QuanTA
  run, so the "mislabeled as bottleneck" suspicion stays unverified (those runs used older code).
