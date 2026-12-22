import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from prepare_imagefolder_split import find_class_roots, prepare  # noqa: E402
from utils.ncm_control import ncm_stages  # noqa: E402


def test_ncm_stages_separable():
    torch.manual_seed(0)
    n_cls, d = 6, 8
    centers = torch.eye(n_cls, d) * 10
    y = torch.arange(n_cls).repeat_interleave(5)
    x = centers[y] + 0.01 * torch.randn(len(y), d)
    r = ncm_stages(x, y, x, y, init_cls=2, inc=2)
    assert r["l2"] == [100.0, 100.0, 100.0] and r["cosine"] == [100.0, 100.0, 100.0]
    assert r["old_new_last"]["cosine_new"] == 100.0


def _fake(root, n_cls=200, n_img=6):
    for c in range(n_cls):
        d = os.path.join(root, "imagenet-a", f"n{10000000 + c:08d}")
        os.makedirs(d)
        for i in range(n_img):
            open(os.path.join(d, f"{i}.jpg"), "wb").write(b"x")


def test_prepare_random_split_is_deterministic_and_disjoint():
    with tempfile.TemporaryDirectory() as t:
        _fake(os.path.join(t, "in"))
        assert len(find_class_roots(os.path.join(t, "in"))) == 1
        a = prepare(os.path.join(t, "in"), os.path.join(t, "o1"))
        b = prepare(os.path.join(t, "in"), os.path.join(t, "o2"))
        assert a == b and a["classes"] == 200 and a["train"] + a["test"] == 1200 and a["mode"] == "random_split"
        c = "n10000000"
        tr = set(os.listdir(os.path.join(t, "o1", "train", c)))
        te = set(os.listdir(os.path.join(t, "o1", "test", c)))
        assert not (tr & te) and te == set(os.listdir(os.path.join(t, "o2", "test", c)))


def test_prepare_reuses_existing_split():
    with tempfile.TemporaryDirectory() as t:
        for split in ("train", "test"):
            for c in range(200):
                d = os.path.join(t, "in", split, f"n{10000000 + c:08d}")
                os.makedirs(d)
                open(os.path.join(d, "0.jpg"), "wb").write(b"x")
        r = prepare(os.path.join(t, "in"), os.path.join(t, "o"))
        assert r["mode"] == "existing" and r["train"] == 200 and r["test"] == 200
