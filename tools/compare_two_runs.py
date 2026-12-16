"""So hai láº§n train cÃ¹ng seed (kiá»ƒm tra V4: cÃ³ tÃ¡i láº­p bit-by-bit khÃ´ng).

    python tools/compare_two_runs.py RUN_DIR_1 RUN_DIR_2 [--tol 1e-6] [--no_weights]

Äá»c <run_dir>/train.log (Ä‘Æ°á»ng cong top-1 CNN vÃ  Ä€) vÃ , náº¿u cÃ³, so luÃ´n trá»ng sá»‘ adapter / identifier / head
trong checkpoints/task*.pt. In Ä‘á»™ lá»‡ch lá»›n nháº¥t; thoÃ¡t mÃ£ 1 náº¿u lá»‡ch vÆ°á»£t --tol (máº·c Ä‘á»‹nh 1e-6); mÃ£ 2 náº¿u khÃ´ng so Ä‘Æ°á»£c (thiáº¿u/há»ng log).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from runlog import parse_train_log  # noqa: E402


def load_log(run_dir):
    p = os.path.join(run_dir, "train.log")
    if not os.path.exists(p):
        print(f"Lá»–I: khÃ´ng tháº¥y {p} (run cÅ© chÆ°a ghi train.log?)"); sys.exit(2)
    lg = parse_train_log(p)
    if not lg["curve"] or lg["avg"] is None:
        print(f"Lá»–I: {p} chÆ°a cÃ³ 'CNN top1 curve'/'Average Accuracy (CNN)' (run chÆ°a xong?)"); sys.exit(2)
    return lg


def _maxdiff(x, y):
    import torch
    if x.is_complex():
        x, y = torch.view_as_real(x), torch.view_as_real(y)
    return float((x.float() - y.float()).abs().max()) if x.numel() else 0.0


def weight_diffs(d1, d2):
    """max |Î”| trá»ng sá»‘ theo tá»«ng task (adapter, identifier, head_post). None náº¿u thiáº¿u snapshot."""
    import torch
    c1, c2 = os.path.join(d1, "checkpoints"), os.path.join(d2, "checkpoints")
    if not (os.path.isdir(c1) and os.path.isdir(c2)):
        return None
    out = []
    for f in sorted(x for x in os.listdir(c1) if x.startswith("task") and os.path.exists(os.path.join(c2, x))):
        a = torch.load(os.path.join(c1, f), map_location="cpu")
        b = torch.load(os.path.join(c2, f), map_location="cpu")
        row = {}
        for key in ("adapter", "identifier"):
            row[key] = max((_maxdiff(a[key][k], b[key][k]) for k in a[key]), default=0.0)
        row["head_post"] = float((a["head_post_W"] - b["head_post_W"]).abs().max())
        out.append((f, row))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir_1")
    ap.add_argument("run_dir_2")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--no_weights", action="store_true", help="chá»‰ so log, khÃ´ng so checkpoint")
    a = ap.parse_args()
    l1, l2 = load_log(a.run_dir_1), load_log(a.run_dir_2)
    print(f"run 1: {a.run_dir_1}\nrun 2: {a.run_dir_2}")
    if len(l1["curve"]) != len(l2["curve"]):
        print(f"Lá»–I: khÃ¡c sá»‘ giai Ä‘oáº¡n: {len(l1['curve'])} vs {len(l2['curve'])}"); sys.exit(2)
    d = np.abs(np.array(l1["curve"]) - np.array(l2["curve"]))
    dA = abs(l1["avg"] - l2["avg"])
    print(f"top1_curve run1: {l1['curve']}\ntop1_curve run2: {l2['curve']}")
    print(f"max diff top1_curve = {d.max():.6g}   (largest stage: {int(d.argmax())})")
    print(f"diff average        = {dA:.6g}   (avg1={l1['avg']:.4f}, avg2={l2['avg']:.4f})")
    ok = bool(d.max() <= a.tol and dA <= a.tol)
    if not a.no_weights:
        w = weight_diffs(a.run_dir_1, a.run_dir_2)
        if w is None:
            print("(khÃ´ng cÃ³ checkpoints/ á»Ÿ cáº£ hai run: bá» qua so trá»ng sá»‘)")
        else:
            worst = 0.0
            for f, row in w:
                print(f"  {f}: max_diff adapter={row['adapter']:.3g} identifier={row['identifier']:.3g} head_post={row['head_post']:.3g}")
                worst = max(worst, *row.values())
            print(f"max parameter diff = {worst:.3g}")
            print("parameter differences may exist even when top-1 metrics match")
    print("RESULT: " + ("REPRODUCIBLE" if ok else "NOT REPRODUCIBLE"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
