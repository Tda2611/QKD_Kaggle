# Kaggle run cells (stage 1: 3 tasks, seed 1993)

Same dataset, split, backbone, epochs, batch size and checkpoint for every run.
Setup cell (once per session):

```python
%cd /kaggle/working
!git clone <YOUR_REPO_URL> CVPR26-QKD || true
%cd /kaggle/working/CVPR26-QKD
!pip install -q -r requirements.txt easydict
import os
os.environ["QKD_DATA_ROOT"] = "/kaggle/input/<ten-dataset-root>"
os.environ["QKD_PRETRAIN_ROOT"] = "/kaggle/input/<ten-pretrain-root>"
```

Run cell (edit `RUNS`; one T4 session fits a few 3-task runs):

```python
import subprocess, glob, os
RUNS = [
  "quanta_functional_quantum_lambda0_noalign_3task",   # lambda_route=0 control, same code
  "quanta_functional_uniform_noalign_3task",
  "supervised_route_lambda02_no_alignment_3task",
  "supervised_route_lambda05_no_alignment_3task",
  "supervised_route_lambda10_no_alignment_3task",
  "bottleneck_uniform_noalign_3task",
  "bottleneck_uniform_align_3task",
  "quanta_uniform_align_castats_3task",
  "quanta_quantum_lambda05_align_castats_3task",
]
os.makedirs("results/new", exist_ok=True)
for name in RUNS:
    subprocess.run(["python", "main.py", "--config", f"exps/cub/{name}.json"], check=True)
    log = sorted(glob.glob(f"logs/**/{name}_*.log", recursive=True), key=os.path.getmtime)[-1]
    subprocess.run(["python", "tools/log_to_json.py", log,
                    "--config", f"exps/cub/{name}.json", "--out", f"results/new/{name}.json"], check=True)
```

Results go to `results/new/` (never overwrites old results). Download `results/new/*.json`
and the logs, then copy into the repo `results/` folder.

## Stage 2 (only after stage-1 selection, max 2 configs)

```python
!python tools/gen_screen_configs.py --stage2 CONFIG_A_3task CONFIG_B_3task --seeds 1993 1994 1995
```
Then run the generated `*_10task_s<seed>.json` files with the same run cell.

## Adapter-design screening (stage A: 5 configs, 3 tasks, seed 1993)

Uniform router, no classifier alignment, `log_ncm` on (NCM = diagnostic only, uses old-class training images).
Regenerate with `python tools/gen_screen_configs.py --adapter`.

```python
RUNS = ["adp_bottleneck_3task", "adp_base_3task", "adp_gelu_3task", "adp_gate_3task", "adp_warm_3task"]
# same run cell as above. results/new/<name>.json now holds run_info_per_task and ncm_diagnostic_per_task.
```
Check the first `[RUN_INFO]` line of each log: `adapter_class` must be `QuanTAAdapter` with
`adapter_params_current` = 270336 (gelu/warm), 279564-ish for gate, and `Adapter` / 1189632 for bottleneck.
The run aborts by itself if config and instantiated adapter disagree.

After stage A pick at most 2 configs for more seeds or 10 tasks (`--stage2`).
