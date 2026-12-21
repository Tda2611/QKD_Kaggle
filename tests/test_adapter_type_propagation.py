import unittest

from backbone.quanta_adapter import QuanTAAdapter


def make_args(adapter_type):
    return {
        "backbone_type": "vit_base_patch16_224_in21k_quan_adapter", "model_name": "quan_adapter",
        "method_variant": "paper_qkd", "ffn_num": 64, "device": ["cpu"], "nb_classes": 60,
        "nb_tasks": 3, "n_qubits": 3, "quantum_layers": 3, "adapter_type": adapter_type,
    }


class AdapterTypePropagationTests(unittest.TestCase):
    """Regression: adapter_type used to be dropped by get_backbone, so every
    "quanta" config silently trained the bottleneck adapter."""

    def build(self, adapter_type):
        from utils.inc_net import get_backbone
        net = get_backbone(make_args(adapter_type), pretrained=False)
        net.get_new_adapter()
        return net

    def test_quanta_config_builds_quanta_adapter(self):
        net = self.build("quanta")
        self.assertIsInstance(net.cur_adapter[0], QuanTAAdapter)
        self.assertEqual(sum(p.numel() for p in net.cur_adapter.parameters()), 270336)

    def test_default_quanta_scale_matches_reference(self):
        net = self.build("quanta")
        self.assertEqual(net.cur_adapter[0].scale, 0.1)

    def test_bottleneck_config_still_builds_bottleneck(self):
        net = self.build("bottleneck")
        self.assertNotIsInstance(net.cur_adapter[0], QuanTAAdapter)
        self.assertEqual(sum(p.numel() for p in net.cur_adapter.parameters()), 1189632)


if __name__ == "__main__":
    unittest.main()
