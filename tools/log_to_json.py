"""Convert a trainer log into the result-JSON schema used in results/.

python tools/log_to_json.py logs/.../X.log --config exps/cub/X.json --out results/X.json
Everything is parsed from the log (data_source = "log").
"""
import argparse
import ast
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import parse_train_log  # noqa: E402


def parse(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    out = parse_train_log(path)
    f = re.findall(r"Forgetting \(CNN\): (\S+)", text)
    r = re.findall(r"QGTM routing accuracy: (\S+)", text)
    run_info = [json.loads(m) for m in re.findall(r"\[RUN_INFO\] (\{.*\})", text)]
    ncm = re.findall(r"NCM_DIAG task (\d+): (\{.*\})", text)
    return {
        "run_info_per_task": run_info,
        "ncm_diagnostic_per_task": [{"task": int(t), **ast.literal_eval(d)} for t, d in ncm],
        "accuracy_curve": out["curve"],
        "average_accuracy": out["avg"],
        "forgetting": float(f[-1]) if f else None,
        "routing_accuracy_per_stage": [float(v) for v in r],
        "routing_accuracy": float(r[-1]) if r else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    res = parse(a.log)
    res.update({
        "lambda_route": cfg.get("lambda_route", 0.0),
        "classifier_alignment": cfg.get("classifier_alignment"),
        "seed": cfg["seed"][0] if isinstance(cfg.get("seed"), list) else cfg.get("seed"),
        "config": a.config.replace("\\", "/"),
        "config_contents": cfg,
        "data_source": "log",
        "log": os.path.basename(a.log),
    })
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: res[k] for k in ("average_accuracy", "forgetting", "routing_accuracy")}))


if __name__ == "__main__":
    main()
