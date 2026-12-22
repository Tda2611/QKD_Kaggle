"""Cross-task logit diagnostic (is the classifier head miscalibrated across tasks?).

Given logits over all seen classes, labels and the class range of each task, split the
error into (a) choosing the wrong task block and (b) choosing the wrong class inside
the right block, and report how the logit scale differs between task blocks.
"""
from __future__ import annotations

import torch


def compute_logit_diag(logits: torch.Tensor, y: torch.Tensor, ranges: list[tuple[int, int]]) -> dict:
    """logits [N, C], y [N], ranges = [(start, end), ...] per task (end exclusive)."""
    logits = logits.float()
    n_task = len(ranges)
    C = logits.shape[1]
    ranges = [(s, min(e, C)) for s, e in ranges]
    true_task = torch.zeros_like(y)
    for t, (s, e) in enumerate(ranges):
        true_task[(y >= s) & (y < e)] = t
    pred = logits.argmax(1)
    pred_task = torch.zeros_like(pred)
    for t, (s, e) in enumerate(ranges):
        pred_task[(pred >= s) & (pred < e)] = t

    # oracle block: argmax restricted to the true task block
    oracle_pred = torch.zeros_like(pred)
    for t, (s, e) in enumerate(ranges):
        m = true_task == t
        if m.any():
            oracle_pred[m] = logits[m][:, s:e].argmax(1) + s

    block_max = torch.stack([logits[:, s:e].max(1).values for s, e in ranges], dim=1)  # [N, T]
    block_mean = torch.stack([logits[:, s:e].mean(1) for s, e in ranges], dim=1)
    conf, maxl, meanl, acc_t, sel_t, in_t = [], [], [], [], [], []
    for j in range(n_task):
        m = true_task == j
        if not m.any():
            conf.append([0.0] * n_task); maxl.append([0.0] * n_task); meanl.append([0.0] * n_task)
            acc_t.append(None); sel_t.append(None); in_t.append(None)
            continue
        conf.append([round(100.0 * (pred_task[m] == i).float().mean().item(), 2) for i in range(n_task)])
        maxl.append([round(block_max[m][:, i].mean().item(), 3) for i in range(n_task)])
        meanl.append([round(block_mean[m][:, i].mean().item(), 3) for i in range(n_task)])
        acc_t.append(round(100.0 * (pred[m] == y[m]).float().mean().item(), 2))
        sel_t.append(round(100.0 * (pred_task[m] == j).float().mean().item(), 2))
        in_t.append(round(100.0 * (oracle_pred[m] == y[m]).float().mean().item(), 2))
    return {
        "acc": round(100.0 * (pred == y).float().mean().item(), 3),
        "task_selection_acc": round(100.0 * (pred_task == true_task).float().mean().item(), 3),
        "within_task_acc_oracle_block": round(100.0 * (oracle_pred == y).float().mean().item(), 3),
        "per_true_task_acc": acc_t,
        "per_true_task_selection_acc": sel_t,
        "per_true_task_within_acc": in_t,
        "pred_task_share_pct[true][pred]": conf,
        "mean_block_max_logit[true][block]": maxl,
        "mean_block_mean_logit[true][block]": meanl,
    }
