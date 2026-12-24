"""Generate a complete overnight Kaggle notebook that runs several experiments back to back.

python tools/make_kaggle_multirun_notebook.py --name night1_quanta_variants \
    --runs adp_gelu_3task:adp_gelu_smoke adp_gate_3task:adp_gate_smoke adp_base_3task_s1994

Each --runs item is  <config>[:<smoke_config>].  Smoke configs are run once each (fail-fast per run,
not for the whole notebook): a run whose smoke test fails is skipped, a run that crashes is recorded and
the next one still starts.  Cells 1-5 and 7 are shared with make_kaggle_notebook.py.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_kaggle_notebook import build_cells, to_notebook  # noqa: E402

OUT = "/kaggle/working"

CELL6 = '''
%cd @@OUT@@/@@FOLDER@@
import os, json

root = os.environ["QKD_DATA_ROOT"]
cub = os.path.join(root, "CUB_200_2011")
for name in ["images.txt", "image_class_labels.txt", "train_test_split.txt", "images"]:
    assert os.path.exists(os.path.join(cub, name)), name
split = [l.split()[1] for l in open(os.path.join(cub, "train_test_split.txt"))]
print("train/test:", split.count("1"), split.count("0"), "(ky vong 5994 / 5794)")

NB = "@@NB@@"
RUN_SMOKE = @@RUN_SMOKE@@          # run -> smoke config (or None)
RUNS = list(RUN_SMOKE)
SMOKES = sorted({s for s in RUN_SMOKE.values() if s})
CLASS_OF = {"quanta": "QuanTAAdapter", "bottleneck": "Adapter"}
CFG = {}
for name in RUNS + SMOKES:
    path = f"exps/@@EXPS@@/{name}.json"
    assert os.path.exists(path), f"thieu {path}: repo tren GitHub chua co config nay (chua push?)"
    cfg = json.load(open(path))
    CFG[name] = cfg
    assert cfg["prefix"] == name, f"prefix {cfg['prefix']} != {name}"
    assert cfg["adapter_type"] in CLASS_OF, cfg["adapter_type"]
    print(f"{name:34} adapter={cfg['adapter_type']:10} align={cfg['classifier_alignment']!s:5} "
          f"castats={cfg.get('ca_stats_consistent', False)!s:5} gelu={cfg.get('quanta_nonlinearity', 'none'):5} "
          f"gate={cfg.get('quanta_input_gate', False)!s:5} warm={cfg.get('adapter_warm_start', 'none'):8} "
          f"seed={cfg['seed']} epochs={cfg['epochs']} tasks={cfg.get('max_tasks_to_run')}")
print("RUNS:", RUNS)
print("SMOKES:", SMOKES)
'''

CELL8 = '''
%cd @@OUT@@/@@FOLDER@@
import os, subprocess, time

def run_cmd(config, stdout_path):
    """Run main.py streaming output to the console and to a file. Returns the exit code."""
    os.makedirs(os.path.dirname(stdout_path), exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(stdout_path, "w") as f:
        proc = subprocess.Popen(["python", "main.py", "--config", f"exps/@@EXPS@@/{config}.json"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            print(line, end="")
            f.write(line)
        return proc.wait()

SMOKE_RC = {}
for s in SMOKES:
    t0 = time.time()
    print("=" * 30, "SMOKE", s, "=" * 30)
    SMOKE_RC[s] = run_cmd(s, f"@@OUT@@/stdout/{NB}__{s}.txt")
    print(f"--- smoke {s}: exit code {SMOKE_RC[s]}, {time.time() - t0:.0f}s")
'''

CELL8B = '''
%cd @@OUT@@/@@FOLDER@@
import glob, json, math, os, re, torch

def newest_log(cfg):
    logs = sorted(glob.glob(f"logs/**/{cfg['prefix']}_{cfg['seed'][0]}_*.log", recursive=True), key=os.path.getmtime)
    return logs[-1] if logs else None

SMOKE_OK = {}
for s in SMOKES:
    cfg = CFG[s]
    log = newest_log(cfg)
    text = open(log, encoding="utf-8", errors="replace").read() if log else ""
    infos = [json.loads(m) for m in re.findall(r"\\[RUN_INFO\\] (\\{.*\\})", text)]
    ce0 = [float(v) for v in re.findall(r"Task 0, Epoch \\d+/\\d+ => Loss ([\\d\\.naif+-]+)", text)]
    checks = {
        "exit_code_0": SMOKE_RC.get(s) == 0,
        "cuda": torch.cuda.is_available(),
        "dataset_loaded": "Learning on 0-20" in text,
        "weights_loaded": globals().get("CKPT_KEYS_OK", False),
        "run_info": bool(infos),
        "adapter_class": bool(infos) and all(i["adapter_class"] == CLASS_OF[cfg["adapter_type"]] for i in infos),
        "one_epoch_done": "Epoch 1/1" in text,
        "task0_loss_sane": bool(ce0) and all(math.isfinite(v) and v < 5.0 for v in ce0),
        "alignment_ran": (not cfg["classifier_alignment"]) or ("CLASSIFIER ALIGNMENT" in text),
        "mode_eval_ran": (not cfg.get("log_mode_eval")) or (("MODE_EVAL task" in text) and ("MODE_EVAL_FAILED" not in text)
                                                          and ('"error"' not in text)),
        "logit_dump_saved": (not cfg.get("save_logits")) or (("LOGIT_DUMP task" in text) and ("LOGIT_DIAG_FAILED" not in text)),
    }
    SMOKE_OK[s] = all(checks.values())
    print("=" * 10, s, "->", "PASS" if SMOKE_OK[s] else "FAIL", "| task0 loss", ce0)
    for k, v in checks.items():
        print("  ", "OK  " if v else "FAIL", k)

os.makedirs("@@OUT@@/status", exist_ok=True)
json.dump({"smoke_ok": SMOKE_OK}, open(f"@@OUT@@/status/{NB}_smoke.json", "w"), indent=2)
print("RUNS co the chay:", [r for r in RUNS if not RUN_SMOKE[r] or SMOKE_OK.get(RUN_SMOKE[r])])
print("RUNS bi bo qua (smoke fail):", [r for r in RUNS if RUN_SMOKE[r] and not SMOKE_OK.get(RUN_SMOKE[r])])
'''

CELL9 = '''
%cd @@OUT@@/@@FOLDER@@
import json, os, shutil, time
from pathlib import Path

ARCH = Path("@@OUT@@/results_archive/@@NB@@")

def archive_run(r):
    """Copy one finished run (logs, config, stdout, logit dump) into ARCH and refresh the zip. Never overwrites."""
    dst = ARCH / r
    if dst.exists():
        return
    (dst / "logs").mkdir(parents=True)
    cfg = CFG[r]
    for p in Path("logs").rglob(f"{cfg['prefix']}_{cfg['seed'][0]}_*.log"):
        shutil.copy2(p, dst / "logs" / p.name)
    shutil.copy2(f"exps/@@EXPS@@/{r}.json", dst / f"{r}.json")
    out = Path(f"@@OUT@@/stdout/{NB}__{r}.txt")
    if out.exists():
        shutil.copy2(out, dst / out.name)
    if Path("logit_dump", cfg["prefix"]).exists():
        shutil.copytree(Path("logit_dump", cfg["prefix"]), dst / "logit_dump")
    for p in Path("@@OUT@@/status").glob(f"{NB}_*.json"):
        shutil.copy2(p, ARCH / p.name)
    shutil.make_archive("@@OUT@@/@@NB@@_results", "zip", str(ARCH))   # downloadable even if the session dies later

T_START = time.time()
DEADLINE_S = 10.5 * 3600            # khong khoi dong run moi sau moc nay (gioi han phien Kaggle)
STATUS = {}                         # run -> {status, elapsed, exit_code}
for r in RUNS:
    smoke = RUN_SMOKE[r]
    out = f"@@OUT@@/stdout/{NB}__{r}.txt"
    if smoke and not SMOKE_OK.get(smoke):
        STATUS[r] = {"status": "skipped", "reason": f"smoke {smoke} failed"}
    elif time.time() - T_START > DEADLINE_S:
        STATUS[r] = {"status": "skipped", "reason": "time budget exhausted"}
    elif os.path.exists(out):
        STATUS[r] = {"status": "skipped", "reason": f"{out} da ton tai; doi ten notebook, khong ghi de"}
    else:
        print("=" * 30, "RUN", r, "=" * 30)
        t0 = time.time()
        rc = run_cmd(r, out)
        STATUS[r] = {"status": "ok" if rc == 0 else "failed", "exit_code": rc, "elapsed": time.time() - t0}
        print(f"--- {r}: {STATUS[r]['status']} ({STATUS[r]['elapsed']:.0f}s)")
    json.dump(STATUS, open(f"@@OUT@@/status/{NB}_runs.json", "w"), indent=2)   # luu sau moi run
    if STATUS[r]["status"] in ("ok", "failed"):
        try:
            archive_run(r)                                                       # luu ngay, khong doi het ca bo
        except Exception as exc:
            print("archive_run loi (se thu lai o cell 11):", repr(exc))
print(json.dumps(STATUS, indent=2))
'''

CELL10 = '''
%cd @@OUT@@/@@FOLDER@@
import re
for r in RUNS:
    log = newest_log(CFG[r])
    print("=" * 10, r, STATUS[r]["status"], "|", log)
    if not log:
        continue
    text = open(log, encoding="utf-8", errors="replace").read()
    for pat in [r"Average Accuracy \\(CNN\\): \\S+ *$", r"Forgetting \\(CNN\\): \\S+", r"NCM_DIAG task \\d+: .*"]:
        for m in re.findall(pat, text, flags=re.M)[-3:]:
            print("   ", m if isinstance(m, str) else m)
'''

CELL11 = '''
%cd @@OUT@@/@@FOLDER@@
from pathlib import Path
import shutil

ARCH = Path("@@OUT@@/results_archive/@@NB@@")
for r in RUNS:
    if STATUS[r]["status"] in ("ok", "failed"):
        archive_run(r)          # no-op when cell 9 already archived it (never overwrites)
for p in Path("@@OUT@@/status").glob(f"{NB}_*.json"):
    shutil.copy2(p, ARCH / p.name)
print("Saved to:", ARCH)
'''

CELL12 = '''
%cd @@OUT@@/@@FOLDER@@
import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, "tools")
from log_to_json import parse

COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
ALL = {}
for r in RUNS:
    if STATUS[r]["status"] != "ok":
        ALL[r] = {"experiment": r, "status": STATUS[r]}
        continue
    cfg = CFG[r]
    dst = ARCH / r
    log = sorted((dst / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)[-1]
    res = parse(str(log))
    infos = res["run_info_per_task"]
    stdout = Path(f"@@OUT@@/stdout/{NB}__{r}.txt").read_text(errors="replace")
    m = re.search(r"Accuracy Matrix \\(CNN\\):\\s*\\n((?:[ \\t]*\\[[\\[\\]\\d\\. ]+\\n)+)", stdout)
    valid = bool(infos) and all(i["adapter_type_config"] == cfg["adapter_type"]
                                and i["adapter_class"] == CLASS_OF[cfg["adapter_type"]] for i in infos)
    ncm = res["ncm_diagnostic_per_task"]
    ALL[r] = {
        "experiment": r, "status": STATUS[r], "config": f"exps/@@EXPS@@/{r}.json", "config_contents": cfg,
        "git_commit": COMMIT, "seed": cfg["seed"],
        "adapter_type": infos[-1]["adapter_type_config"] if infos else None,
        "adapter_class": infos[-1]["adapter_class"] if infos else None,
        "adapter_params_current": infos[-1]["adapter_params_current"] if infos else None,
        "trainable_params": infos[-1]["trainable_params"] if infos else None,
        "average_accuracy": res["average_accuracy"], "forgetting": res["forgetting"],
        "accuracy_curve": res["accuracy_curve"], "accuracy_matrix_text": m.group(1).strip() if m else None,
        "ncm_final": ncm[-1]["ncm_acc"] if ncm else None, "ncm_diagnostic_per_task": ncm,
        "routing_accuracy": res["routing_accuracy"], "run_info_per_task": infos,
        "elapsed_seconds": STATUS[r]["elapsed"], "log": str(log),
        "smoke_test_passed": SMOKE_OK.get(RUN_SMOKE[r]) if RUN_SMOKE[r] else None,
        "valid_adapter_run": valid,
    }
    (dst / "summary.json").write_text(json.dumps(ALL[r], indent=2))
(ARCH / "all_summary.json").write_text(json.dumps(ALL, indent=2))

print(f"{'run':36} {'status':8} {'valid':5} {'avg':>7} {'forget':>7} {'final':>7} {'ncm':>7} {'min':>5}")
for r, d in ALL.items():
    if d["status"]["status"] != "ok":
        print(f"{r:36} {d['status']['status']:8} {d['status'].get('reason', '')}")
        continue
    final = d["accuracy_curve"][-1] if d["accuracy_curve"] else float("nan")
    print(f"{r:36} {'ok':8} {d['valid_adapter_run']!s:5} {d['average_accuracy']:7.2f} {d['forgetting']:7.2f} "
          f"{final:7.2f} {d['ncm_final']:7.2f} {d['elapsed_seconds'] / 60:5.1f}")
bad = [r for r, d in ALL.items() if d["status"]["status"] == "ok" and not d["valid_adapter_run"]]
if bad:
    print("!!! KHONG HOP LE (adapter_class khong khop config), KHONG dung cac run:", bad)
'''

CELL13 = '''
%cd @@OUT@@/@@FOLDER@@
import shutil
!find @@OUT@@/results_archive/@@NB@@ -type f | sort
shutil.make_archive("@@OUT@@/@@NB@@_results", "zip", "@@OUT@@/results_archive/@@NB@@")
print("Tai ve:", "@@OUT@@/@@NB@@_results.zip")
'''


EXPS_DIR = "cub"


DS_INFO = {
    "imageneta": dict(DS="imageneta", DIR="imagenet-a", KEY="imagenet-a", DSNAME="ImageNet-A (Natural Adversarial Examples)", DSIMGS="~7500 anh", MINTRAIN="4000", MINTEST="1000"),
    "imagenetr": dict(DS="imagenetr", DIR="imagenet-r", KEY="imagenet-r", DSNAME="ImageNet-R", DSIMGS="30000 anh", MINTRAIN="20000", MINTEST="5000"),
}
CUR_DS = "imageneta"


def fill(code, folder, nb, run_smoke):
    for k, v in DS_INFO[CUR_DS].items():
        code = code.replace("@@%s@@" % k, v)
    return (code.replace("@@EXPS@@", EXPS_DIR).replace("@@OUT@@", OUT).replace("@@FOLDER@@", folder).replace("@@NB@@", nb)
            .replace("@@RUN_SMOKE@@", repr(run_smoke)).strip("\n") + "\n")


CELL3_INA = '''
import os, sys
%cd @@OUT@@/@@FOLDER@@
sys.path.insert(0, "tools")
from prepare_imagefolder_split import find_class_roots

roots = find_class_roots("/kaggle/input")
for r in roots:
    print("ung vien:", r, "| so thu muc lop:", sum(1 for d in os.listdir(r) if d.startswith("n")))
assert roots, "Khong thay thu muc nao co >=190 thu muc lop n######## trong /kaggle/input. Hay Add Input dataset @@DSNAME@@."
KEY = "@@KEY@@"   # nhieu dataset co the cung duoc gan vao: chi giu ung vien co ten dataset dung
norm = lambda p: p.lower().replace("_", "-").replace(" ", "-")
cand = [r for r in roots if KEY in norm(r)]
print("Giu lai", len(cand), "/", len(roots), "ung vien khop '" + KEY + "'")
assert cand, f"khong ung vien nao co '{KEY}' trong duong dan: {roots}. Hay Add Input dataset @@DSNAME@@."
pre_split = {os.path.basename(r) for r in cand} >= {"train", "test"}
assert len(cand) == 1 or pre_split, f"van con nhieu ung vien khong ro rang: {cand}. Gui danh sach nay cho nguoi phu trach."
SRC = os.path.commonpath(cand)   # 1 ung vien -> chinh no; train/test -> thu muc cha
print("Se dung SRC =", SRC, "(prepare_imagefolder_split tu chon; neu co nhieu ung vien khong phai train/test thi se dung lai)")
'''

CELL5_INA = '''
import os, sys, json
%cd @@OUT@@/@@FOLDER@@
sys.path.insert(0, "tools")
from prepare_imagefolder_split import prepare

DATA_ROOT = "/tmp/qkd_data_root"
DST = os.path.join(DATA_ROOT, "@@DIR@@")
if os.path.exists(DST):
    import shutil; shutil.rmtree(DST)
info = prepare(SRC, DST)
print("Chuan bi du lieu:", info, "(@@DSNAME@@ that: 200 lop, @@DSIMGS@@)")
assert info["classes"] >= 190 and info["train"] > @@MINTRAIN@@ and info["test"] > @@MINTEST@@, info
os.environ["QKD_DATA_ROOT"] = DATA_ROOT
os.environ["QKD_WEIGHTS"] = QKD_WEIGHTS
print("DATA:", DATA_ROOT, "| WEIGHTS:", QKD_WEIGHTS, os.path.exists(QKD_WEIGHTS))
'''

CELL6_INA = '''
%cd @@OUT@@/@@FOLDER@@
import os, json

root = os.environ["QKD_DATA_ROOT"]
for split in ("train", "test"):
    d = os.path.join(root, "@@DIR@@", split)
    print(split, "so lop:", len(os.listdir(d)), "so anh:", sum(len(os.listdir(os.path.join(d, c))) for c in os.listdir(d)))
    assert os.path.isdir(d)

NB = "@@NB@@"
RUN_SMOKE = @@RUN_SMOKE@@
RUNS = list(RUN_SMOKE)
SMOKES = sorted({s for s in RUN_SMOKE.values() if s})
CLASS_OF = {"quanta": "QuanTAAdapter", "bottleneck": "Adapter"}
CFG = {}
for name in RUNS + SMOKES:
    path = f"exps/@@EXPS@@/{name}.json"
    assert os.path.exists(path), f"thieu {path}: repo tren GitHub chua co config nay (chua push?)"
    cfg = json.load(open(path))
    CFG[name] = cfg
    assert cfg["prefix"] == name, f"prefix {cfg['prefix']} != {name}"
    assert cfg["dataset"] == "@@DS@@", cfg["dataset"]
    assert cfg["adapter_type"] in CLASS_OF, cfg["adapter_type"]
    print(f"{name:30} adapter={cfg['adapter_type']:10} align={cfg['classifier_alignment']!s:5} "
          f"castats={cfg.get('ca_stats_consistent', False)!s:5} seed={cfg['seed']} epochs={cfg['epochs']} tasks={cfg.get('max_tasks_to_run')}")
print("RUNS:", RUNS)
print("SMOKES:", SMOKES)
'''

CELL6B_CONTROL = '''
%cd @@OUT@@/@@FOLDER@@
import os
os.makedirs("@@OUT@@/results_archive/@@NB@@", exist_ok=True)
!python tools/frozen_ncm_control.py --dataset @@DS@@ --init-cls 20 --inc 20 --seed 1993 --out @@OUT@@/results_archive/@@NB@@/frozen_control_@@DS@@.json
'''


def build(folder, nb, run_smoke, dataset="cub"):
    base = build_cells(folder, "x", "y", nb, "quanta")      # cells 1-5 and 7 do not depend on the config
    cells = [base[i] for i in range(5)]
    if dataset in ("imageneta", "imagenetr"):
        cells[2] = ("CELL 3 — Tìm dataset " + DS_INFO[dataset]["DSNAME"].split(" (")[0], fill(CELL3_INA, folder, nb, run_smoke))
        cells[4] = ("CELL 5 — Chia train/test và set environment variables", fill(CELL5_INA, folder, nb, run_smoke))
        cells.append(("CELL 6 — Kiểm tra dữ liệu và toàn bộ config của notebook", fill(CELL6_INA, folder, nb, run_smoke)))
        cells.append(("CELL 6B — Đối chứng backbone đóng băng (không huấn luyện adapter)", fill(CELL6B_CONTROL, folder, nb, run_smoke)))
    else:
        cells.append(("CELL 6 — Kiểm tra dữ liệu và toàn bộ config của notebook", fill(CELL6, folder, nb, run_smoke)))
    cells.append(base[6])
    cells.append(("CELL 8 — Smoke test cho từng cấu hình khác nhau", fill(CELL8, folder, nb, run_smoke)))
    cells.append(("CELL 8B — Xác nhận smoke test (run nào smoke fail sẽ bị bỏ qua)", fill(CELL8B, folder, nb, run_smoke)))
    cells.append(("CELL 9 — Chạy lần lượt các thí nghiệm chính (một run lỗi không dừng cả notebook)", fill(CELL9, folder, nb, run_smoke)))
    cells.append(("CELL 10 — Kiểm tra kết quả từng run", fill(CELL10, folder, nb, run_smoke)))
    cells.append(("CELL 11 — Lưu kết quả vào thư mục riêng (ngoài repo, không ghi đè)", fill(CELL11, folder, nb, run_smoke)))
    cells.append(("CELL 12 — Summary JSON, bảng tổng hợp và kiểm tra adapter hợp lệ", fill(CELL12, folder, nb, run_smoke)))
    cells.append(("CELL 13 — Xuất kết quả Kaggle", fill(CELL13, folder, nb, run_smoke)))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="<config>[:<smoke_config>] ...")
    ap.add_argument("--folder", default="QKD_overnight")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--dataset", default="cub", choices=["cub", "imageneta", "imagenetr"])
    a = ap.parse_args()
    global EXPS_DIR, CUR_DS
    EXPS_DIR = {"cub": "cub", "imageneta": "ina", "imagenetr": "inr"}[a.dataset]
    CUR_DS = a.dataset if a.dataset != "cub" else "imageneta"
    run_smoke = {}
    for item in a.runs:
        run, _, smoke = item.partition(":")
        run_smoke[run] = smoke or None
    cells = build(a.folder, a.name, run_smoke, a.dataset)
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
