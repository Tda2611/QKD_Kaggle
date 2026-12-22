import torch
from utils.logit_diag import compute_logit_diag


def test_task_selection_vs_within():
    # 2 tasks x 2 classes. sample0: true class 0 predicted class 1 (right block, wrong class)
    # sample1: true class 1 predicted class 2 (wrong block). sample2: true class 3 predicted 3.
    logits = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.5, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0]])
    y = torch.tensor([0, 1, 3])
    r = compute_logit_diag(logits, y, [(0, 2), (2, 4)])
    assert abs(r["acc"] - 100 / 3) < 0.01
    assert abs(r["task_selection_acc"] - 200 / 3) < 0.01  # sample1 picked the wrong block
    assert abs(r["within_task_acc_oracle_block"] - 200 / 3) < 0.01  # sample0 wrong inside block
    assert r["pred_task_share_pct[true][pred]"][0] == [50.0, 50.0]


def test_scale_gap_visible():
    logits = torch.zeros(4, 4)
    logits[:, 2:] = 5.0  # new block always larger
    y = torch.tensor([0, 1, 2, 3])
    r = compute_logit_diag(logits, y, [(0, 2), (2, 4)])
    assert r["mean_block_max_logit[true][block]"][0] == [0.0, 5.0]
