"""NhÃ³m A (spec má»¥c 3-4): train má»™t láº§n, Ä‘Ã¡nh giÃ¡ nhiá»u cháº¿ Ä‘á»™ routing / CA tá»« snapshot tá»«ng task.

BÆ°á»›c 1 (train, 1 láº§n / (dataset, seed)):
    python main.py --config exps/cub/qkd.json --seed 1993 --save_dir results/A/cub/train/seed1993
BÆ°á»›c 2 (Ä‘Ã¡nh giÃ¡ A1..A11 tá»« snapshot):
    python tools/eval_modes.py --run_dir results/A/cub/train/seed1993 --results_root results

Cáº§n trá»ng sá»‘ ViT (biáº¿n mÃ´i trÆ°á»ng QKD_WEIGHTS) vÃ  dataset nhÆ° lÃºc train. Backbone/adapter khÃ´ng bá»‹ train láº¡i.
Äáº·c trÆ°ng f(x;A_k) cá»§a má»i máº«u test Ä‘Æ°á»£c trÃ­ch Má»˜T láº§n, cÃ¡c cháº¿ Ä‘á»™ chá»‰ trá»™n láº¡i + cháº¡y head.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # gá»‘c repo: models/, backbone/, utils/
sys.path.insert(0, HERE)                       # tools/: qkd_modes

from qkd_modes import (EXPS, ROUTED, Metrics, alpha_stats, confusion, gate_diag, gate_fid,  # noqa: E402
                       mix_features, routing_weights, task_ids)
from runlog import parse_train_log  # noqa: E402

EXACT_TOL = 1e-6        # dÆ°á»›i ngÆ°á»¡ng nÃ y coi lÃ  khá»›p tuyá»‡t Ä‘á»‘i
DEFAULT_TOL = 0.1       # Ä‘iá»ƒm pháº§n trÄƒm: dung sai nhiá»…u GPU (batch 64 vs 128, TF32) khi Ä‘á»‘i chiáº¿u vá»›i train.log


def check_against_log(summ, log_path, tol=DEFAULT_TOL):
    """So top1_curve vÃ  Ä€ cá»§a Ä‘Ã¡nh giÃ¡ (A1) vá»›i log huáº¥n luyá»‡n cÃ¹ng run (Ä‘Æ¡n vá»‹: Ä‘iá»ƒm pháº§n trÄƒm).
    status: OK_exact (<=1e-6) | OK_within_tol (<=tol, kÃ¨m Ä‘á»™ lá»‡ch) | MISMATCH (>tol) | NOT_CHECKED (thiáº¿u/há»ng log).
    ok: True/False/None tÆ°Æ¡ng á»©ng (OK_*, MISMATCH, NOT_CHECKED)."""
    out = {"log_path": log_path, "tol": tol, "status": "NOT_CHECKED", "ok": None,
           "max_abs_diff_curve": None, "abs_diff_A": None}
    if not log_path or not os.path.exists(log_path):
        out["note"] = "khÃ´ng cÃ³ train.log trong run_dir (run cÅ© chÆ°a ghi log) -> khÃ´ng Ä‘á»‘i chiáº¿u Ä‘Æ°á»£c"
        return out
    lg = parse_train_log(log_path)
    out.update(curve_log=lg["curve"], A_log=lg["avg"], curve_eval=summ["top1_curve"], A_eval=summ["A_exact"])
    if not lg["curve"] or lg["avg"] is None or len(lg["curve"]) != len(summ["top1_curve"]):
        out["note"] = "log huáº¥n luyá»‡n chÆ°a Ä‘á»§ (thiáº¿u 'CNN top1 curve'/'Average Accuracy' hoáº·c sai Ä‘á»™ dÃ i)"
        return out
    d = np.abs(np.array(lg["curve"]) - np.array(summ["top1_curve"]))
    out["max_abs_diff_curve"] = float(d.max())
    out["max_diff_stage"] = int(d.argmax())
    out["abs_diff_A"] = abs(lg["avg"] - summ["A_exact"])
    worst = max(out["max_abs_diff_curve"], out["abs_diff_A"])
    out["status"] = "OK_exact" if worst <= EXACT_TOL else ("OK_within_tol" if worst <= tol else "MISMATCH")
    out["ok"] = out["status"] != "MISMATCH"
    return out


# ----------------------------------------------------------------------------- trÃ­ch Ä‘áº·c trÆ°ng
@torch.no_grad()
def extract(net, ds, adapter, bs, workers, device):
    """f(x; adapter) cho toÃ n bá»™ ds (adapter=None: backbone trÆ¡n). Tráº£ (feats [N,768] fp32 trÃªn device, y [N])."""
    net.eval()
    fs, ys = [], []
    for _, x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        fs.append(net.encode(x.to(device), adapter).float())
        ys.append(y.long())
    return torch.cat(fs), torch.cat(ys).to(device)


def class_stats(feats, y, classes, method, device):
    """mean / cov (hoáº·c diag) tá»«ng lá»›p nhÆ° Learner._collect_stats."""
    eye = torch.eye(feats.shape[1], device=device) * 1e-3
    mean, cov = {}, {}
    for c in classes:
        fc = feats[y == c]
        mean[c] = fc.mean(0)
        c_ = torch.cov(fc.T) + eye
        cov[c] = c_ if method == "covariance" else c_.diag()
    return mean, cov


# ----------------------------------------------------------------------------- manifest
def update_manifest(root, entry):
    path = os.path.join(root, "manifest.json")
    items = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    key = lambda e: (e["exp_id"], e["group"], e["dataset"], e["seed"])
    items = [e for e in items if key(e) != key(entry)] + [entry]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def setting_name(args):
    base = 0 if args["init_cls"] == args["increment"] else args["init_cls"]
    return f"B{base}-Inc{args['increment']}"


def _git_commit():
    import subprocess
    root = os.path.dirname(HERE)
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root).stdout.strip()
    except Exception:
        c = ""
    if not c and os.path.exists(os.path.join(root, "COMMIT")):
        c = open(os.path.join(root, "COMMIT"), encoding="utf-8").read().strip()
    return c


# ----------------------------------------------------------------------------- chÃ­nh
def run(a):
    from models.qkd import Learner, align_head
    from utils.data_manager import DataManager

    dev = torch.device(a.device)
    cfg_path = a.config or os.path.join(a.run_dir, "config.json")
    args = json.load(open(cfg_path, encoding="utf-8"))
    seed = a.seed if a.seed is not None else (args["seed"][0] if isinstance(args["seed"], list) else args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None)
    args.setdefault("exp", "eval")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, nb_cls = args["init_cls"], args["increment"], dm.nb_classes
    ck_files = sorted(f for f in os.listdir(os.path.join(a.run_dir, "checkpoints")) if f.startswith("task"))
    T_all = len(ck_files)
    assert T_all == dm.nb_tasks, f"Thiáº¿u snapshot: cÃ³ {T_all}/{dm.nb_tasks} task trong {a.run_dir}/checkpoints"
    cks = [torch.load(os.path.join(a.run_dir, "checkpoints", f"task{t}.pt"), map_location="cpu") for t in range(T_all)]

    exp_ids = a.exps.split(",") if a.exps else list(EXPS)
    q_ia = args.get("quantum_input_adapter", True)
    tau, ca_method = args.get("tau", 1.0), args.get("ca_storage_efficient_method", "covariance")
    need_bb = ("A10" in exp_ids) or not q_ia
    need_tr_a1 = any(e in exp_ids for e in ("A8", "A9"))

    learner = Learner(args)                         # náº¡p backbone + khung identifier (trá»ng sá»‘ ViT tá»« QKD_WEIGHTS)
    net = learner._network.eval()
    ident = net.quantum_identifier
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())

    # ---- trÃ­ch Ä‘áº·c trÆ°ng (cache náº¿u cÃ³)
    t0 = time.time()
    cache = os.path.join(a.run_dir, "features_cache.pt")
    test_ds = dm.get_dataset(np.arange(0, nb_cls), source="test", mode="test")
    if os.path.exists(cache) and not a.no_cache:
        C = torch.load(cache, map_location=dev)
    else:
        C = {}
    if "Fte" not in C:
        C["Fte"], C["yte"] = [], None
        for t, ad in enumerate(adapters):
            f, y = extract(net, test_ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
            C["yte"] = y
    if need_bb and "Fte_bb" not in C:
        C["Fte_bb"], _ = extract(net, test_ds, None, a.bs, a.workers, dev)
    train_ds = dm.get_dataset(np.arange(0, nb_cls), source="train", mode="test") if (need_bb or need_tr_a1) else None
    if need_tr_a1 and "Ftr_a1" not in C:
        C["Ftr_a1"], C["ytr"] = extract(net, train_ds, adapters[0], a.bs, a.workers, dev)
    if need_bb and "Ftr_bb" not in C:
        C["Ftr_bb"], C["ytr"] = extract(net, train_ds, None, a.bs, a.workers, dev)
    if not a.no_cache:
        torch.save(C, cache)
    Fte, yte = C["Fte"], C["yte"]
    ytask = task_ids(yte.cpu(), init_cls, inc).to(dev)
    print(f"[extract] {time.time() - t0:.0f}s, test N={len(yte)}, T={T_all}")

    hq_te = Fte[0] if q_ia else C["Fte_bb"]
    # prototype h_q cá»§a tá»«ng task (cho router cosine A8) â€” tá»« dá»¯ liá»‡u train cá»§a chÃ­nh task Ä‘Ã³ (exemplar-free há»£p lá»‡)
    protos = None
    if "A8" in exp_ids:
        hq_tr = C["Ftr_a1"] if q_ia else C["Ftr_bb"]
        ttr = task_ids(C["ytr"].cpu(), init_cls, inc).to(dev)
        protos = torch.stack([hq_tr[ttr == k].mean(0) for k in range(T_all)])

    a1_stats = None                                   # (mean, cov) trÃªn f(x;A_1) cho A9
    if "A9" in exp_ids:
        a1_stats = class_stats(C["Ftr_a1"], C["ytr"], range(nb_cls), ca_method, dev)
    if "A10" in exp_ids:
        mean_bb = torch.stack([C["Ftr_bb"][C["ytr"] == c].mean(0) for c in range(nb_cls)])

    metrics = {e: Metrics(init_cls, inc) for e in exp_ids}
    conf_store = {e: {} for e in exp_ids}
    alpha_store = {}

    # ---- vÃ²ng giai Ä‘oáº¡n
    pre_W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    pre_b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    for t in range(T_all):
        ck, T, hi, lo = cks[t], t + 1, cks[t]["hi"], cks[t]["lo"]
        ident.load_state_dict(ck["identifier"])
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        y, yt = yte[idx], ytask[idx]
        post_W, post_b = ck["head_post_W"].to(dev), ck["head_post_b"].to(dev)
        fid, sel_gate = gate_fid(ident, hq_te[idx], T)
        if t > 0:
            alpha_store[f"task{t}"] = {**alpha_stats(fid, yt, T, tau), "gate_diag": gate_diag(fid, yt, T)}

        h9 = None
        if "A9" in exp_ids:
            if t > 0:
                h9 = nn.Linear(net.dim, nb_cls).to(dev)
                with torch.no_grad():
                    h9.weight[:hi] = post_W
                    h9.bias[:hi] = post_b
                torch.manual_seed(seed * 1000 + t)
                align_head(h9, a1_stats[0], a1_stats[1], hi, dev, args.get("ca_lr", 0.005),
                           args.get("crct_epochs", 30), args["batch_size"] * 5, ca_method)
                h9 = (h9.weight.detach()[:hi], h9.bias.detach()[:hi])
            else:
                h9 = (post_W, post_b)

        for e in exp_ids:
            spec = EXPS[e]
            sel = None
            if spec["kind"] == "simplecil":
                sim = torch.nn.functional.normalize(C["Fte_bb"][idx], dim=-1) @ \
                    torch.nn.functional.normalize(mean_bb[:hi], dim=-1).t()
                pred = sim.argmax(-1)
            else:
                if spec["kind"] == "single_adapter":                    # A9: chá»‰ A_1 cho má»i task, head CA trÃªn stats A_1
                    W, sel = routing_weights("task0", T, yt)
                    Wh, bh = h9
                else:
                    W, sel = routing_weights(spec["routing"], T, yt, fid=fid, sel_gate=sel_gate,
                                             hq=hq_te[idx], protos=protos, tau=tau)
                    Wh, bh = (post_W, post_b) if spec["ca"] else (pre_W[:hi], pre_b[:hi])
                feats = mix_features(W, Fte, idx)
                pred = (feats @ Wh.t() + bh).argmax(-1)
            racc = None
            if sel is not None:
                racc = 100.0 * (sel == yt).float().mean().item()
                conf_store[e][t] = confusion(yt, sel, T)
            metrics[e].add(pred.cpu().numpy(), y.cpu().numpy(), lo, racc)
        print(f"[stage {t}] " + " ".join(f"{e}={metrics[e].top1[-1]:.2f}" for e in exp_ids))

    # ---- ghi káº¿t quáº£ (spec má»¥c 9)
    run_info_path = os.path.join(a.run_dir, "run_info.json")
    train_info = json.load(open(run_info_path)) if os.path.exists(run_info_path) else {}
    secs = round(time.time() - t0, 1)
    ref = "A1" if args.get("infer_mode", "select") == "select" else "A11"     # cháº¿ Ä‘á»™ trÃ¹ng vá»›i suy luáº­n lÃºc train
    check = None
    if ref in exp_ids:
        sm = metrics[ref].summary()
        sm["A_exact"] = float(np.mean(metrics[ref].top1))
        tol = getattr(a, "tol", DEFAULT_TOL)
        check = check_against_log(sm, os.path.join(a.run_dir, "train.log"), tol)
        check["reference_exp"] = ref
        if check["status"] == "MISMATCH":
            print(f"[warning] {ref} log mismatch: max_diff={check['max_abs_diff_curve']:.3g}, abs_diff_A={check['abs_diff_A']:.3g}, tol={tol}")
        elif check["status"] == "NOT_CHECKED":
            print(f"[warning] log check not available for {ref}: {check.get('note')}")
        else:
            print(f"[check] {ref} {check['status']}: max_diff={check['max_abs_diff_curve']:.3g}, abs_diff_A={check['abs_diff_A']:.3g}, tol={tol}")
    for e in exp_ids:
        out = os.path.join(a.results_root, "A", args["dataset"], e, f"seed{seed}")
        os.makedirs(os.path.join(out, "routing"), exist_ok=True)
        summ = metrics[e].summary()
        if e == ref and check is not None:
            summ["train_log_check"] = check
        json.dump(summ, open(os.path.join(out, "metrics.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        json.dump({**{k: v for k, v in args.items() if k != "device"}, "eval_exp": e, **EXPS[e],
                   "train_run_dir": a.run_dir}, open(os.path.join(out, "config.json"), "w", encoding="utf-8"),
                  indent=2, default=str, ensure_ascii=False)
        json.dump({**train_info, "eval_seconds": secs, "eval_torch": torch.__version__,
                   "eval_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "eval_commit": _git_commit()},
                  open(os.path.join(out, "run_info.json"), "w"), indent=2)
        with open(os.path.join(out, "per_task_acc.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stage", "top1", "routing_acc"] + summ["group_keys"])
            for s, row in enumerate(metrics[e].groups):
                w.writerow([s, summ["top1_curve"][s], summ["routing_acc_curve"][s]] + row)
        for t, m in conf_store[e].items():
            np.save(os.path.join(out, "routing", f"confusion_task{t}.npy"), m)
        if EXPS[e]["routing"] in ("gate-select", "gate-fuse"):
            json.dump(alpha_store, open(os.path.join(out, "routing", "alpha_stats.json"), "w"), indent=2)
        update_manifest(a.results_root, {
            "exp_id": e, "group": "A", "dataset": args["dataset"], "setting": setting_name(args), "seed": seed,
            "commit": train_info.get("commit", ""), "routing": EXPS[e]["routing"], "ca": EXPS[e]["ca"],
            "kind": EXPS[e]["kind"], "lambda_sep": None, "w_rule": None, "status": "done",
            "seconds": secs, "path": os.path.relpath(out, a.results_root),
            "A": summ["A"], "AB": summ["AB"], "forgetting": summ["forgetting"]})
    print("\n" + f"{'exp':<5}{'routing':<13}{'CA':<5}{'A':>7}{'AB':>7}{'forget':>8}{'route%':>8}")
    for e in exp_ids:
        s = metrics[e].summary()
        print(f"{e:<5}{str(EXPS[e]['routing']):<13}{str(EXPS[e]['ca']):<5}{s['A']:>7.2f}{s['AB']:>7.2f}"
              f"{s['forgetting']:>8.2f}{(s['routing_acc_mean'] if s['routing_acc_mean'] is not None else float('nan')):>8.2f}")
    try:                                                      # results_summary.md (Ä‘á»§ A1..A11 + A7b; exp chÆ°a cháº¡y ghi 'â€”')
        from summarize import write_summary
        print("[summary]", write_summary(a.results_root, args["dataset"]))
    except Exception as ex:                                   # khÃ´ng Ä‘á»ƒ lá»—i tÃ³m táº¯t lÃ m há»ng káº¿t quáº£ Ä‘Ã£ ghi
        print("[summary] skipped:", ex)
    if getattr(a, "strict", False) and (check is None or check["ok"] is not True):
        print("[strict] Ä‘á»‘i chiáº¿u vá»›i log huáº¥n luyá»‡n KHÃ”NG Ä‘áº¡t (lá»‡ch > tol, thiáº¿u log, hoáº·c khÃ´ng cÃ³ A1/A11) -> thoÃ¡t mÃ£ 1")
        sys.exit(1)
    return metrics


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="thÆ° má»¥c --save_dir cá»§a láº§n train (cÃ³ checkpoints/)")
    ap.add_argument("--config", default=None, help="máº·c Ä‘á»‹nh: <run_dir>/config.json")
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--exps", default=None, help="vd A1,A2,A5 (máº·c Ä‘á»‹nh: A1..A11)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--strict", action="store_true",
                    help="thoÃ¡t mÃ£ 1 náº¿u A1 (A11 khi infer_mode=fuse) lá»‡ch log huáº¥n luyá»‡n > --tol, hoáº·c khÃ´ng Ä‘á»‘i chiáº¿u Ä‘Æ°á»£c")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL,
                    help="dung sai Ä‘á»‘i chiáº¿u vá»›i train.log, Ä‘iá»ƒm pháº§n trÄƒm (máº·c Ä‘á»‹nh 0.1); trong tol -> OK_within_tol")
    ap.add_argument("--no_cache", action="store_true", help="khÃ´ng Ä‘á»c/ghi features_cache.pt")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())

