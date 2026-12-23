"""Generate a complete, ordered Kaggle notebook (13 cells) for one experiment.

python tools/make_kaggle_notebook.py --config adp_base_3task --smoke adp_base_smoke \
       --name adp_base_3task_confirm --expect-adapter quanta

Writes tools/notebooks/kaggle_<name>.ipynb and prints the cells as Markdown.
Folder name, config, smoke config and output name are baked into every cell
(no placeholders), so the notebook is self-consistent.
"""
import argparse
import json
import os

REPO_URL = "https://github.com/Tda2611/QKD_Kaggle.git"
ADAPTER_CLASS = {"quanta": "QuanTAAdapter", "bottleneck": "Adapter"}


def build_cells(folder, config, smoke, name, adapter):
    cls = ADAPTER_CLASS[adapter]
    out = "/kaggle/working"
    cells = []

    def add(title, code):
        cells.append((title, code.strip("\n") + "\n"))

    add("CELL 1 — Clone repository sạch", f'''
%cd {out}
!rm -rf {folder}
!git clone {REPO_URL} {folder}
%cd {out}/{folder}
!git log --oneline -3
''')

    add("CELL 2 — Cài dependencies (không đụng torch/torchvision)", f'''
%cd {out}/{folder}
!pip install -q -r requirements.txt
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cuda", torch.cuda.is_available())
''')

    add("CELL 3 — Tìm và xác nhận dataset CUB", f'''
import os

REQUIRED = ["images.txt", "image_class_labels.txt", "train_test_split.txt"]
candidates = []
for root, dirs, files in os.walk("/kaggle/input"):
    if "images.txt" in files or "train_test_split.txt" in files:
        print("CUB candidate:", root)
        if all(f in files for f in REQUIRED) and "images" in dirs:
            candidates.append(root)

assert candidates, "Khong tim thay CUB_200_2011 hop le (can images.txt, image_class_labels.txt, train_test_split.txt, images/). Hay Add Input dataset."
CUB_DIR = sorted(candidates, key=len)[0]
print("CHON CUB_DIR =", CUB_DIR)
print("so anh:", sum(1 for _ in open(os.path.join(CUB_DIR, "images.txt"))), "(ky vong 11788)")
''')

    add("CELL 4 — Xác nhận pretrained checkpoint ViT-B/16 IN21K", f'''
import os

ckpts = []
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith((".safetensors", ".pth", ".pt", ".npz")):
            p = os.path.join(root, f)
            ckpts.append(p)
            print(p)

def score(p):
    n = p.lower()
    return sum(k in n for k in ["vit", "b_16", "b16", "base", "21k", "in21k"])

assert ckpts, "Khong thay checkpoint nao. Hay Add Input checkpoint ViT-B/16 IN21K."
ranked = sorted(ckpts, key=score, reverse=True)
best = [p for p in ranked if score(p) == score(ranked[0])]
assert score(ranked[0]) > 0 and len(best) == 1, f"Khong chon duoc checkpoint duy nhat, cac ung vien: {{best}}"
QKD_WEIGHTS = best[0]
assert os.path.exists(QKD_WEIGHTS)
print("Weights:", QKD_WEIGHTS)

# Thuc su doc checkpoint bang loader cua repo va kiem tra key ViT
%cd {out}/{folder}
import sys
sys.path.insert(0, ".")
from backbone.vit_quan_adapter import _load_checkpoint_state
state = _load_checkpoint_state(QKD_WEIGHTS)
need = ["patch_embed.proj.weight", "blocks.0.attn.qkv.weight", "blocks.11.attn.qkv.weight"]
missing = [k for k in need if k not in state]
if missing:
    print("Thieu key:", missing)
    print("10 key dau cua checkpoint:", list(state)[:10])
assert not missing, "checkpoint khong co key kieu timm (patch_embed.proj..., blocks.N.attn.qkv...); gui 10 key o tren cho nguoi phu trach"
CKPT_KEYS_OK = True
print("Checkpoint doc duoc, so tensor:", len(state))
''')

    add("CELL 5 — Set environment variables", f'''
import os

# Code doc: <QKD_DATA_ROOT>/CUB_200_2011/{{images.txt,image_class_labels.txt,train_test_split.txt,images/}}
DATA_ROOT = "/tmp/qkd_data_root"   # ngoai /kaggle/working de output khong gom dataset
os.makedirs(DATA_ROOT, exist_ok=True)
link = os.path.join(DATA_ROOT, "CUB_200_2011")
if os.path.islink(link) or os.path.exists(link):
    os.remove(link)
os.symlink(CUB_DIR, link)

os.environ["QKD_DATA_ROOT"] = DATA_ROOT
os.environ["QKD_WEIGHTS"] = QKD_WEIGHTS
print("DATA:", os.environ["QKD_DATA_ROOT"], "->", CUB_DIR)
print("WEIGHTS:", os.environ["QKD_WEIGHTS"])
print("Weights exists:", os.path.exists(os.environ["QKD_WEIGHTS"]))
''')

    add("CELL 6 — Kiểm tra cấu trúc dữ liệu và config", f'''
%cd {out}/{folder}
import os, json

root = os.environ["QKD_DATA_ROOT"]
cub = os.path.join(root, "CUB_200_2011")
for name in ["images.txt", "image_class_labels.txt", "train_test_split.txt", "images"]:
    ok = os.path.exists(os.path.join(cub, name))
    print(name, ok)
    assert ok, name
split = [l.split()[1] for l in open(os.path.join(cub, "train_test_split.txt"))]
print("train/test:", split.count("1"), split.count("0"), "(ky vong 5994 / 5794)")

CONFIG = "exps/cub/{config}.json"
SMOKE = "exps/cub/{smoke}.json"
for path in (CONFIG, SMOKE):
    assert os.path.exists(path), f"thieu {{path}}: repo tren GitHub chua co config nay (chua push?)"
    cfg = json.load(open(path))
    print("==", path)
    for key in ["adapter_type", "quanta_tensor_dims", "classifier_alignment", "routing_controller",
                "task_representation_mode", "lambda_route", "seed", "epochs", "max_tasks_to_run", "prefix"]:
        print("  ", key, cfg.get(key))
    assert cfg.get("adapter_type") == "{adapter}", "adapter_type trong config khong phai {adapter}"
''')

    add("CELL 7 — Kiểm tra adapter trước khi training (dừng nếu thiếu)", f'''
%cd {out}/{folder}
import subprocess

def read(p):
    return open(p, encoding="utf-8").read()

problems = []
if "adapter_type=args.get" not in read("utils/inc_net.py"):
    problems.append("utils/inc_net.py khong truyen adapter_type vao backbone")
if "[RUN_INFO]" not in read("utils/run_info.py"):
    problems.append("utils/run_info.py khong co [RUN_INFO]")
if "log_run_info(" not in read("models/quan_adapter.py"):
    problems.append("models/quan_adapter.py khong goi log_run_info")
log = subprocess.check_output(["git", "log", "--oneline", "-500"]).decode()
if "Fix adapter_type propagation" not in log:
    problems.append("repo chua co commit 'Fix adapter_type propagation into QuanTA backbone' (chua push?)")
print(subprocess.check_output(["grep", "-n", "adapter_type=args.get", "utils/inc_net.py"]).decode() if not problems else "")
print(subprocess.run("grep -R -n '\\\\[RUN_INFO\\\\]' --include=*.py .", shell=True, capture_output=True, text=True).stdout)
assert not problems, "DUNG, KHONG CHAY TRAINING: " + "; ".join(problems)
print("Code kiem tra OK")
''')

    add("CELL 8 — Smoke test (2 task × 1 epoch)", f'''
%cd {out}/{folder}
!python main.py --config {{SMOKE}}
''')

    add("CELL 8B — Xác nhận smoke test", f'''
%cd {out}/{folder}
import glob, json, math, os, re, torch

SMOKE_PREFIX = json.load(open(SMOKE))["prefix"]
logs = sorted(glob.glob(f"logs/**/{{SMOKE_PREFIX}}_*.log", recursive=True), key=os.path.getmtime)
assert logs, "khong co log smoke"
text = open(logs[-1], encoding="utf-8", errors="replace").read()
infos = [json.loads(m) for m in re.findall(r"\\[RUN_INFO\\] (\\{{.*\\}})", text)]
ce0 = [float(v) for v in re.findall(r"Task 0, Epoch \d+/\d+ => Loss ([\d\.naif+-]+)", text)]
print("Task 0 loss:", ce0, "(ln20 = 3.0 la muc doan ngau nhien; phai < 5 va huu han)")
checks = {{
    "cuda": torch.cuda.is_available(),
    "dataset_loaded": "Learning on 0-20" in text,
    "weights_loaded": globals().get("CKPT_KEYS_OK", False),
    "run_info": bool(infos),
    "adapter_type_config": bool(infos) and infos[-1]["adapter_type_config"] == "{adapter}",
    "adapter_class": bool(infos) and infos[-1]["adapter_class"] == "{cls}",
    "trainable_params_logged": bool(infos) and infos[-1]["trainable_params"] > 0,
    "one_epoch_done": "Epoch 1/1" in text,
    "loss_finite_and_sane": bool(ce0) and all(math.isfinite(v) and v < 5.0 for v in ce0),
}}
for k, v in checks.items():
    print(("OK   " if v else "FAIL ") + k)
if infos:
    print(json.dumps(infos[-1], indent=2))
status = {{"passed": all(checks.values()), "checks": checks, "log": logs[-1]}}
os.makedirs("{out}/status", exist_ok=True)
json.dump(status, open("{out}/status/{name}_smoke.json", "w"), indent=2)
assert status["passed"], "SMOKE TEST FAIL - khong chay full"
''')

    add("CELL 9 — Chạy thí nghiệm chính (chỉ khi smoke pass)", f'''
%cd {out}/{folder}
import json, os, time

smoke = json.load(open("{out}/status/{name}_smoke.json"))
assert smoke["passed"], "smoke test chua pass"
assert json.load(open(CONFIG))["prefix"] == "{config}", "prefix config khong khop ten output"
os.makedirs("{out}/stdout", exist_ok=True)
STDOUT = "{out}/stdout/{name}.txt"
assert not os.path.exists(STDOUT), "da co output cu cung ten; doi ten thi nghiem, khong ghi de"
T0 = time.time()
!python main.py --config {{CONFIG}} 2>&1 | tee {{STDOUT}}
ELAPSED = time.time() - T0
print("Elapsed (s):", round(ELAPSED, 1))
''')

    add("CELL 10 — Kiểm tra kết quả", f'''
%cd {out}/{folder}
!grep -R -h -E "\\[RUN_INFO\\]|Average Accuracy \\(CNN\\)|Forgetting|[Rr]outing accuracy|NCM_DIAG" logs | tail -40
''')

    add("CELL 11 — Lưu kết quả vào thư mục có tên rõ ràng (ngoài repo, không ghi đè)", f'''
%cd {out}/{folder}
from pathlib import Path
import shutil

dst = Path("{out}/results_archive/{name}")
assert not dst.exists(), f"{{dst}} da ton tai; khong ghi de"
(dst / "logs").mkdir(parents=True)
for p in Path("logs").rglob("*{config}_*.log"):
    shutil.copy2(p, dst / "logs" / p.name)
shutil.copy2(CONFIG, dst / Path(CONFIG).name)
shutil.copy2(STDOUT, dst / Path(STDOUT).name)
if Path("results").exists():
    for p in Path("results").glob("*"):
        if p.is_file():
            shutil.copy2(p, dst / p.name)
print("Saved to:", dst)
''')

    add("CELL 12 — Tạo summary JSON và kiểm tra adapter hợp lệ", f'''
%cd {out}/{folder}
import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, "tools")
from log_to_json import parse

log = sorted(Path("{out}/results_archive/{name}/logs").glob("*.log"), key=lambda p: p.stat().st_mtime)[-1]
res = parse(str(log))
infos = res["run_info_per_task"]
stdout = open(STDOUT, encoding="utf-8", errors="replace").read()
m = re.search(r"Accuracy Matrix \\(CNN\\):\\s*\\n((?:[ \\t]*\\[[\\[\\]\\d\\. ]+\\n)+)", stdout)
cfg = json.load(open(CONFIG))
valid = bool(infos) and all(i["adapter_type_config"] == "{adapter}" and i["adapter_class"] == "{cls}" for i in infos)
summary = {{
    "experiment": "{name}",
    "config": CONFIG,
    "config_contents": cfg,
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
    "seed": cfg["seed"],
    "adapter_type": infos[-1]["adapter_type_config"] if infos else None,
    "adapter_class": infos[-1]["adapter_class"] if infos else None,
    "adapter_params_current": infos[-1]["adapter_params_current"] if infos else None,
    "trainable_params": infos[-1]["trainable_params"] if infos else None,
    "average_accuracy": res["average_accuracy"],
    "forgetting": res["forgetting"],
    "accuracy_curve": res["accuracy_curve"],
    "accuracy_matrix_text": m.group(1).strip() if m else None,
    "routing_accuracy": res["routing_accuracy"],
    "ncm_diagnostic_per_task": res["ncm_diagnostic_per_task"],
    "run_info_per_task": infos,
    "elapsed_seconds": ELAPSED,
    "log": str(log),
    "smoke_test": json.load(open("{out}/status/{name}_smoke.json")),
    "valid_{adapter}_run": valid,
}}
Path("{out}/results_archive/{name}/summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({{k: summary[k] for k in ["adapter_type", "adapter_class", "adapter_params_current", "average_accuracy", "forgetting", "routing_accuracy", "valid_{adapter}_run"]}}, indent=2))
assert valid, "adapter_type/adapter_class KHONG dung ({adapter}/{cls}): KHONG duoc xem la lan chay hop le"
''')

    add("CELL 13 — Xuất kết quả Kaggle", f'''
%cd {out}/{folder}
import shutil
!find {out}/results_archive/{name} -type f | sort
!find logs -type f | sort
shutil.make_archive("{out}/{name}_results", "zip", "{out}/results_archive/{name}")
print("Tai ve:", "{out}/{name}_results.zip")
''')
    return cells


def to_notebook(cells):
    nb_cells = []
    for title, code in cells:
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"### {title}"]})
        nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                         "source": code.splitlines(keepends=True)})
    return {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--expect-adapter", choices=list(ADAPTER_CLASS), default="quanta")
    ap.add_argument("--folder", default="QKD_adapter_confirm")
    ap.add_argument("--print", action="store_true", help="print cells as Markdown")
    a = ap.parse_args()
    cells = build_cells(a.folder, a.config, a.smoke, a.name, a.expect_adapter)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tools", "notebooks", f"kaggle_{a.name}.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_notebook(cells), f, indent=1)
    if a.print:
        for title, code in cells:
            print(f"**{title}**\n```python\n{code}```\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
