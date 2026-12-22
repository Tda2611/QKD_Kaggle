import numpy as np
from utils.logit_calib import compare


def _make(scale1=0.5, n=400, seed=0):
    rng = np.random.default_rng(seed)
    ranges = [(0, 5), (5, 10)]
    y = rng.integers(0, 10, n)
    L = rng.normal(0, 1, (n, 10)).astype(np.float32)
    L[np.arange(n), y] += 8.0
    L[:, 5:] *= scale1          # block 1 has a smaller scale: raw argmax favours block 0
    own = [L[(y < 5)][:, 0:5], L[(y >= 5)][:, 5:10]]
    return L, y, ranges, own


def test_compare_keys_and_best_affine_not_worse_than_raw():
    L, y, ranges, own = _make()
    r = compare(L, y, ranges, own)
    assert set(r) >= {"raw", "own_scale", "own_zscore", "best_affine", "best_affine_params"}
    assert r["best_affine"]["acc"] >= r["raw"]["acc"]


def test_own_scale_fixes_pure_scale_mismatch():
    L, y, ranges, own = _make(scale1=0.4)
    r = compare(L, y, ranges, own)
    assert r["own_scale"]["acc"] > r["raw"]["acc"]
