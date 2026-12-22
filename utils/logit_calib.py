"""Offline cross-block logit calibration comparison (no training).

Inputs: test logits [N, C], labels, task ranges, and for each block t the logits of its own train data.
Compares task-selection and overall accuracy for:
  raw          argmax of concatenated logits
  own_scale    each block divided by the mean of its max logit on its OWN train data
  own_zscore   each block shifted/scaled by mean/std of its max logit on its OWN train data
  best_affine  per-block scale+shift fit on the TEST set (upper bound for any per-block affine; leaks test, diagnostic only)
"""
from __future__ import annotations

import numpy as np


def _acc(logits, y, ranges):
    pred = logits.argmax(1)
    true_task = np.zeros_like(y)
    pred_task = np.zeros_like(pred)
    for t, (s, e) in enumerate(ranges):
        true_task[(y >= s) & (y < e)] = t
        pred_task[(pred >= s) & (pred < e)] = t
    return round(100.0 * float((pred == y).mean()), 3), round(100.0 * float((pred_task == true_task).mean()), 3)


def apply_affine(logits, ranges, scale, shift):
    out = logits.astype(np.float32).copy()
    for t, (s, e) in enumerate(ranges):
        out[:, s:e] = out[:, s:e] * scale[t] + shift[t]
    return out


def own_stats(own_train_logits_by_block, ranges):
    """own_train_logits_by_block[t] = [n_t, C_t] logits of block t's own columns on task-t train data."""
    mx = [l.max(1) for l in own_train_logits_by_block]
    return [float(m.mean()) for m in mx], [float(m.std() + 1e-6) for m in mx]


def best_affine(logits, y, ranges, iters=3):
    T = len(ranges)
    scale = [1.0] * T
    shift = [0.0] * T
    grid_s = np.linspace(0.6, 1.6, 21)
    grid_b = np.linspace(-6, 6, 25)
    best = _acc(apply_affine(logits, ranges, scale, shift), y, ranges)[0]
    for _ in range(iters):
        for t in range(1, T):  # block 0 fixed (global affine is irrelevant)
            for kind, grid in (("s", grid_s), ("b", grid_b)):
                for v in grid:
                    sc, sh = list(scale), list(shift)
                    (sc if kind == "s" else sh)[t] = float(v)
                    a = _acc(apply_affine(logits, ranges, sc, sh), y, ranges)[0]
                    if a > best:
                        best, scale, shift = a, sc, sh
    return scale, shift


def compare(test_logits, test_y, ranges, own_train_by_block):
    ranges = [tuple(int(v) for v in r) for r in ranges]
    test_logits = test_logits[:, :ranges[-1][1]]      # drop never-trained columns of classes not seen yet
    mean_max, std_max = own_stats(own_train_by_block, ranges)
    T = len(ranges)
    res = {"raw": _acc(test_logits.astype(np.float32), test_y, ranges)}
    res["own_scale"] = _acc(apply_affine(test_logits, ranges, [1.0 / max(m, 1e-3) for m in mean_max], [0.0] * T), test_y, ranges)
    sc = [1.0 / s for s in std_max]
    res["own_zscore"] = _acc(apply_affine(test_logits, ranges, sc, [-m / s for m, s in zip(mean_max, std_max)]), test_y, ranges)
    s_b, b_b = best_affine(test_logits.astype(np.float32), test_y, ranges)
    res["best_affine"] = _acc(apply_affine(test_logits, ranges, s_b, b_b), test_y, ranges)
    res["best_affine_params"] = {"scale": [round(v, 3) for v in s_b], "shift": [round(v, 3) for v in b_b]}
    return {k: ({"acc": v[0], "task_selection_acc": v[1]} if isinstance(v, tuple) else v) for k, v in res.items()}
