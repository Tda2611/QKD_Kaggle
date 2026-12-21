import json
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPS = os.path.join(ROOT, "exps", "cub")
FIXED = ["dataset", "init_cls", "increment", "epochs", "batch_size", "init_lr", "backbone_type",
         "pretrained", "optimizer", "scheduler", "crct_epochs", "ca_lr", "lambda_kd", "lambda_sparse",
         "max_tasks_to_run", "seed"]


def load(name):
    with open(os.path.join(EXPS, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


class ConfigMatrixTests(unittest.TestCase):
    def test_screening_configs_keep_protocol_fixed(self):
        base = load("quanta_supervised_route_lambda05_3task")
        names = [
            "quanta_functional_quantum_lambda0_noalign_3task", "quanta_functional_uniform_noalign_3task",
            "supervised_route_lambda02_no_alignment_3task", "supervised_route_lambda05_no_alignment_3task",
            "supervised_route_lambda10_no_alignment_3task", "bottleneck_uniform_align_3task",
            "bottleneck_uniform_noalign_3task", "quanta_uniform_align_castats_3task",
            "quanta_quantum_lambda05_align_castats_3task",
        ]
        for name in names:
            cfg = load(name)
            for key in FIXED:
                self.assertEqual(cfg[key], base[key], f"{name}:{key}")
            self.assertEqual(cfg["prefix"], name)

    def test_alignment_and_lambda_flags(self):
        self.assertFalse(load("supervised_route_lambda02_no_alignment_3task")["classifier_alignment"])
        self.assertEqual(load("supervised_route_lambda10_no_alignment_3task")["lambda_route"], 1.0)
        control = load("quanta_functional_quantum_lambda0_noalign_3task")
        self.assertEqual(control["lambda_route"], 0.0)
        self.assertEqual(control["routing_controller"], "quantum")
        self.assertEqual(load("bottleneck_uniform_align_3task")["adapter_type"], "bottleneck")

    def test_ca_stats_consistent_is_opt_in(self):
        for name in os.listdir(EXPS):
            cfg = load(name[:-5])
            if "castats" in name:
                self.assertTrue(cfg["ca_stats_consistent"])
            else:
                self.assertFalse(cfg.get("ca_stats_consistent", False), name)

    def test_legacy_results_json_marks_provenance(self):
        path = os.path.join(ROOT, "results", "supervised_routing_lambda_ablation_3task.json")
        with open(path, encoding="utf-8") as f:
            runs = json.load(f)["runs"]
        self.assertEqual(len(runs), 6)
        for run in runs:
            for key in ["lambda_route", "classifier_alignment", "average_accuracy", "forgetting",
                        "routing_accuracy", "seed", "config", "data_source"]:
                self.assertIn(key, run)
            self.assertFalse(run["verified_from_log"])

    def test_log_to_json_parser(self):
        import sys
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        from log_to_json import parse
        text = ("CNN top1 curve: [97.3, 90.49, 85.47]\nAverage Accuracy (CNN): 91.08\n"
                "QGTM routing accuracy: 34.33\nForgetting (CNN): 5.26\n")
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as f:
            f.write(text)
        try:
            out = parse(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(out["accuracy_curve"], [97.3, 90.49, 85.47])
        self.assertAlmostEqual(out["forgetting"], 5.26)
        self.assertAlmostEqual(out["routing_accuracy"], 34.33)

    def test_utility_diagnostics_are_wired(self):
        with open(os.path.join(ROOT, "models", "quan_adapter.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("utility_sample_diagnostics(", src.split("def _init_train")[1])
        self.assertIn("ca_stats_consistent", src)


if __name__ == "__main__":
    unittest.main()
