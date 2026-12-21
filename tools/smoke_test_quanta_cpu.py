"""CPU smoke test for the QuanTA paper_qkd backbone (tiny random ViT, no dataset / GPU).

Checks (1) forward shapes in train/test mode, (2) QuanTA adapters start as identity,
(3) whether the features used for classifier-alignment statistics (test=False after
add_adapter_to_list, the legacy path) differ from the test-time pipeline (test=True,
the ca_stats_consistent path).  Prints the measured gap; it does not assert it is non-zero.
"""
import os
import sys

import torch
try:
    from easydict import EasyDict
except ImportError:  # minimal stand-in so the smoke test runs without the dependency
    class EasyDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from backbone.vit_quan_adapter import VisionTransformer  # noqa: E402


def build(routing="uniform"):
    cfg = EasyDict(
        ffn_adapt=True, ffn_option="parallel", ffn_adapter_layernorm_option="none",
        ffn_adapter_init_option="lora", ffn_adapter_scalar="0.1", ffn_num=16, d_model=768,
        vpt_on=False, vpt_num=0, method_variant="paper_qkd", n_qubits=3, quantum_layers=2,
        max_tasks=3, svd_dim=12, qgtm_temperature=1.0, qgtm_score_scale=1.0,
        task_representation_mode="functional", routing_controller=routing,
        training_routing="include_current_fused", inference_routing="weighted_fusion",
        utility_enabled=False, adapter_type="quanta", _device="cpu",
    )
    torch.manual_seed(0)
    return VisionTransformer(img_size=32, patch_size=16, num_classes=60, depth=2, tuning_config=cfg).eval()


def main():
    for routing in ("uniform", "quantum"):
        net = build(routing)
        x = torch.randn(4, 3, 32, 32)
        net.get_new_adapter()
        with torch.no_grad():
            plain = net._features_from_embedded(net._embed_input(x), None)
            ident = net._features_from_embedded(net._embed_input(x), net.cur_adapter)
        print(f"[{routing}] fresh QuanTA adapter == identity:", torch.allclose(plain, ident, atol=1e-5))
        for task in range(3):
            for p in net.cur_adapter.parameters():  # emulate training: perturb the operator
                p.data.add_(torch.randn_like(p) * 0.01)
            net.add_adapter_to_list()
            with torch.no_grad():
                legacy = net(x, test=False)["features"]
                consistent = net(x, test=True)["features"]
            gap = (legacy - consistent).norm(dim=-1).mean().item()
            rel = gap / consistent.norm(dim=-1).mean().item()
            print(f"[{routing}] after task {task}: legacy-vs-testtime CA-feature gap = {gap:.4f} (relative {rel:.3%})")
            assert legacy.shape == consistent.shape == (4, 768)
    print("smoke OK")


if __name__ == "__main__":
    main()
