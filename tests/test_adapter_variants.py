import json
import os
import unittest

import torch

from backbone.quanta_adapter import QuanTAAdapter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def perturb(adapter, scale=0.05):
    with torch.no_grad():
        for gate in adapter.gates:
            gate.weight.add_(torch.randn_like(gate.weight) * scale)


class AdapterVariantTests(unittest.TestCase):
    def test_all_variants_start_as_identity(self):
        x = torch.randn(2, 5, 768)
        for kw in [{}, {"nonlinearity": "gelu"}, {"nonlinearity": "tanh"}, {"input_gate": True},
                   {"nonlinearity": "gelu", "input_gate": True}]:
            adapter = QuanTAAdapter(768, dropout=0.0, **kw).eval()
            self.assertTrue(torch.allclose(adapter(x, add_residual=False), torch.zeros_like(x), atol=1e-6), kw)

    def test_nonlinearity_changes_function_after_training(self):
        torch.manual_seed(0)
        x = torch.randn(2, 5, 768)
        lin = QuanTAAdapter(768, dropout=0.0).eval()
        nonlin = QuanTAAdapter(768, dropout=0.0, nonlinearity="gelu").eval()
        nonlin.load_state_dict(lin.state_dict())
        perturb(lin)
        nonlin.load_state_dict(lin.state_dict())
        self.assertGreater((lin(x, add_residual=False) - nonlin(x, add_residual=False)).abs().max().item(), 1e-4)

    def test_input_gate_is_trainable_and_scales_update(self):
        torch.manual_seed(0)
        x = torch.randn(2, 5, 768)
        adapter = QuanTAAdapter(768, dropout=0.0, input_gate=True).eval()
        perturb(adapter)
        base = adapter(x, add_residual=False)
        with torch.no_grad():
            adapter.input_gate.bias.fill_(-100.0)  # gate -> 0
        self.assertLess(adapter(x, add_residual=False).abs().max().item(), 1e-4)
        self.assertGreater(base.abs().max().item(), 1e-4)

    def test_warm_start_copies_previous_adapter(self):
        from utils.inc_net import get_backbone
        cfg = json.load(open(os.path.join(ROOT, "exps", "cub", "adp_warm_3task.json")))
        cfg.update(device=["cpu"], nb_classes=60, nb_tasks=3)
        net = get_backbone(cfg, pretrained=False)
        net.get_new_adapter()
        for p in net.cur_adapter.parameters():
            p.data.add_(torch.randn_like(p) * 0.05)
        net.add_adapter_to_list()
        prev = net.adapter_list[-1].state_dict()
        for key, value in net.cur_adapter.state_dict().items():
            self.assertTrue(torch.equal(value, prev[key]), key)
        self.assertTrue(all(p.requires_grad for p in net.cur_adapter.parameters()))
        self.assertFalse(any(p.requires_grad for p in net.adapter_list[-1].parameters()))

    def test_adp_configs_are_single_factor_changes_from_base(self):
        load = lambda n: json.load(open(os.path.join(ROOT, "exps", "cub", f"adp_{n}_3task.json")))
        base = load("base")
        expected = {"gelu": {"quanta_nonlinearity"}, "gate": {"quanta_input_gate"},
                    "warm": {"adapter_warm_start"}, "bottleneck": {"adapter_type", "task_representation_mode"}}
        for name, keys in expected.items():
            cfg = load(name)
            diff = {k for k in set(cfg) | set(base) if cfg.get(k) != base.get(k)} - {"prefix"}
            self.assertEqual(diff, keys, name)
            self.assertEqual(cfg["prefix"], f"adp_{name}_3task")
            self.assertEqual(cfg["seed"], [1993])
            self.assertFalse(cfg["classifier_alignment"])
            self.assertTrue(cfg["log_ncm"])

    def test_run_info_reports_instantiated_adapter_and_blocks_mismatch(self):
        from utils.inc_net import get_backbone
        from utils.run_info import collect_run_info, log_run_info
        cfg = json.load(open(os.path.join(ROOT, "exps", "cub", "adp_base_3task.json")))
        cfg.update(device=["cpu"], nb_classes=60, nb_tasks=3, config="exps/cub/adp_base_3task.json")
        net = get_backbone(cfg, pretrained=False)
        net.get_new_adapter()
        info = collect_run_info(cfg, net)
        self.assertEqual(info["adapter_class"], "QuanTAAdapter")
        self.assertEqual(info["adapter_params_current"], 270336)
        for key in ["trainable_params", "all_params", "backbone_params", "config_path", "git_commit", "seed"]:
            self.assertIn(key, info)
        log_run_info(cfg, net, 0)
        cfg["adapter_type"] = "bottleneck"  # config now disagrees with the instantiated model
        with self.assertRaises(RuntimeError):
            log_run_info(cfg, net, 0)


if __name__ == "__main__":
    unittest.main()
