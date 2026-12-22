"""Frozen-backbone prototype (NCM) control: what does NO adapter training give?"""
import numpy as np
import torch


def ncm_stages(train_x, train_y, test_x, test_y, init_cls, inc, max_tasks=None):
    """Per-stage accuracy of nearest-class-mean (L2 and cosine) over the classes seen so far.

    Labels must already be in incremental order (class c belongs to task 0 if c < init_cls, ...).
    """
    train_x, test_x = train_x.float(), test_x.float()
    n_cls = int(max(train_y.max().item(), test_y.max().item())) + 1
    means = torch.stack([train_x[train_y == c].mean(0) for c in range(n_cls)])
    n_tasks = 1 + max(0, (n_cls - init_cls + inc - 1) // inc)
    if max_tasks:
        n_tasks = min(n_tasks, max_tasks)
    out = {"l2": [], "cosine": [], "old_new_last": None}
    for t in range(n_tasks):
        seen = min(n_cls, init_cls + t * inc)
        m = test_y < seen
        x, y = test_x[m], test_y[m]
        p_l2 = torch.cdist(x, means[:seen]).argmin(1)
        xn = torch.nn.functional.normalize(x, dim=1)
        mn = torch.nn.functional.normalize(means[:seen], dim=1)
        p_cos = (xn @ mn.T).argmax(1)
        out["l2"].append(round(100.0 * (p_l2 == y).float().mean().item(), 3))
        out["cosine"].append(round(100.0 * (p_cos == y).float().mean().item(), 3))
        if t == n_tasks - 1:
            old = y < (seen - inc if t > 0 else 0)
            out["old_new_last"] = {
                "cosine_old": round(100.0 * (p_cos[old] == y[old]).float().mean().item(), 3) if old.any() else None,
                "cosine_new": round(100.0 * (p_cos[~old] == y[~old]).float().mean().item(), 3) if (~old).any() else None,
            }
    out["avg_l2"] = round(float(np.mean(out["l2"])), 3)
    out["avg_cosine"] = round(float(np.mean(out["cosine"])), 3)
    return out
