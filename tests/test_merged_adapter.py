import torch

from backbone.merged_adapter import MergedAdapterOp, build_merged_ops, dense_operator
from backbone.quanta_adapter import QuanTAAdapter


def _adapter(seed, std=0.3):
    torch.manual_seed(seed)
    a = QuanTAAdapter(768, (8, 8, 12), ((0, 1), (1, 2), (0, 2)), dropout=0.1, init_std=0.02)
    with torch.no_grad():
        for p in a.parameters():
            p.add_(torch.randn_like(p) * 0.05)   # make the update non-zero (init is exactly zero)
    return a.eval()


def _lists(T=3, L=2):
    return [[_adapter(10 * t + l) for l in range(L)] for t in range(T)]


def test_dense_operator_reproduces_the_adapter():
    a = _adapter(1)
    x = torch.randn(4, 5, 768)
    M = dense_operator(a, 768)
    assert M.shape == (768, 768) and M.abs().max() > 0
    assert torch.allclose(a(x, add_residual=False), x @ M, atol=1e-4)


def test_uniform_and_sum_equal_weighted_sum_of_adapters():
    L = _lists()
    x = torch.randn(3, 7, 768)
    for mode, w in (("uniform", 1 / 3), ("sum", 1.0)):
        ops = build_merged_ops(L, mode)
        want = sum(w * L[t][1](x, add_residual=False) for t in range(3))
        assert torch.allclose(ops[1](x, add_residual=False), want, atol=1e-4)


def test_globalnorm_has_mean_task_norm_and_equals_average_for_identical_updates():
    L = _lists()
    ops = build_merged_ops(L, "gn")
    for l in range(2):
        taus = torch.stack([dense_operator(L[t][l], 768).norm() for t in range(3)]).mean()
        assert torch.allclose(ops[l].dense.norm(), taus, rtol=1e-4)
    same = [[L[0][0]], [L[0][0]], [L[0][0]]]            # three identical updates
    gn = build_merged_ops(same, "gn")[0].dense
    uni = dense_operator(L[0][0], 768)
    assert torch.allclose(gn, uni, atol=1e-4)


def test_single_adapter_all_modes_coincide():
    L = _lists(T=1)
    x = torch.randn(2, 4, 768)
    ref = L[0][0](x, add_residual=False)
    for mode in ("uniform", "sum", "gn"):
        assert torch.allclose(build_merged_ops(L, mode)[0](x, add_residual=False), ref, atol=1e-4)


def test_nonlinear_adapter_rejected_for_dense():
    a = QuanTAAdapter(768, (8, 8, 12), nonlinearity="gelu")
    try:
        dense_operator(a, 768)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
