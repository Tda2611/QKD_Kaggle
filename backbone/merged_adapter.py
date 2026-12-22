"""One-pass merged adapters (NoTA-style accumulation inside the QKD backbone).

QKD gets its prediction from T separate ViT passes (one per task adapter) and fuses the final
features.  Here the T adapters are merged *inside each block* so that a single ViT pass is needed:

    out_l(x) = sum_t w_t * A_{t,l}(x)                      ('uniform': w_t = 1/T, 'sum': w_t = 1)
    out_l(x) = x @ ( tau_l * S_l / ||S_l||_F ),  S_l = sum_t M_{t,l}     ('gn': GlobalNorm of the sum)

where M_{t,l} = A_{t,l}(I) is the dense operator of a LINEAR adapter and
tau_l = mean_t ||M_{t,l}||_F.  This is NOT the same function as QKD's feature-level fusion (the
MLP/attention non-linearities sit between blocks); it coincides with it only for T = 1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MergedAdapterOp(nn.Module):
    """Drop-in replacement for one adapter inside Block.forward (parallel FFN option)."""

    def __init__(self, adapters=None, weights=None, dense=None):
        super().__init__()
        if (adapters is None) == (dense is None):
            raise ValueError("give either adapters+weights or a dense operator")
        self.adapters = nn.ModuleList(adapters) if adapters is not None else None
        self.weights = list(weights) if weights is not None else None
        if dense is not None:
            self.register_buffer("dense", dense)
        else:
            self.dense = None

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.dense is not None:
            update = x @ self.dense.to(x.dtype)
        else:
            update = None
            for w, adapter in zip(self.weights, self.adapters):
                term = w * adapter(x, add_residual=False)
                update = term if update is None else update + term
        return update + residual if add_residual else update


def _require_linear(adapter):
    if (getattr(adapter, "nonlinearity", "none") != "none" or getattr(adapter, "input_gate", None) is not None
            or getattr(adapter, "layernorm_option", "none") != "none"):
        raise ValueError("dense operator needs a linear adapter (no nonlinearity, input gate or LayerNorm)")


@torch.no_grad()
def dense_operator(adapter, dim: int) -> torch.Tensor:
    """M with adapter(x, add_residual=False) == x @ M for linear adapters (evaluated in eval mode)."""
    _require_linear(adapter)
    was_training = adapter.training
    adapter.eval()
    try:
        p = next(adapter.parameters())
        eye = torch.eye(dim, device=p.device, dtype=p.dtype)
        return adapter(eye, add_residual=False).detach()
    finally:
        adapter.train(was_training)


@torch.no_grad()
def build_merged_ops(adapter_list, mode: str, dim: int = 768) -> nn.ModuleList:
    """adapter_list[t][l] -> ModuleList of per-layer merged operators for mode in {uniform, sum, gn}."""
    T = len(adapter_list)
    n_layers = len(adapter_list[0])
    ops = []
    for l in range(n_layers):
        layer_adapters = [adapter_list[t][l] for t in range(T)]
        if mode == "uniform":
            ops.append(MergedAdapterOp(adapters=layer_adapters, weights=[1.0 / T] * T))
        elif mode == "sum":
            ops.append(MergedAdapterOp(adapters=layer_adapters, weights=[1.0] * T))
        elif mode == "gn":
            mats = [dense_operator(a, dim) for a in layer_adapters]
            total = torch.stack(mats).sum(0)
            tau = torch.stack([m.norm() for m in mats]).mean()
            ops.append(MergedAdapterOp(dense=total * (tau / total.norm().clamp_min(1e-8))))
        else:
            raise ValueError(f"unknown merge mode: {mode}")
    return nn.ModuleList(ops)
