import json
import torch

from utils.inc_net import QuanAdapterNet


def _net(mode):
    cfg = json.load(open("exps/ina/ina_base_align_legacy_smoke.json"))
    cfg.update(pretrained=False, nb_classes=200, device=[torch.device("cpu")])
    net = QuanAdapterNet(cfg, False).eval()
    bb = net.backbone
    torch.manual_seed(0)
    for _ in range(3):      # three non-trivial "trained" adapters
        with torch.no_grad():
            for p in bb.cur_adapter.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.05)
        bb.add_adapter_to_list()
    bb.adaptation_mode = mode
    return net, bb


def _feat(bb, x, adapters):
    return bb._features_from_embedded(bb._embed_input(x), adapters)


def test_headonly_ignores_all_adapters_in_train_and_test():
    net, bb = _net("headonly")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        base = _feat(bb, x, None)
        for test in (False, True):
            out = net(x, test=test)
            assert torch.allclose(out["features"], base, atol=1e-6)
            assert out["logits"].shape[0] == 2


def test_firstonly_uses_only_first_adapter():
    net, bb = _net("firstonly")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = _feat(bb, x, bb.adapter_list[0])
        other = _feat(bb, x, bb.adapter_list[1])
        assert (ref - other).abs().max() > 1e-4          # adapters really differ
        for test in (False, True):
            out = net(x, test=test)
            assert torch.allclose(out["features"], ref, atol=1e-6)


def test_full_mode_unchanged():
    net, bb = _net("full")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert bb._control_features(x) is None
        out = net(x, test=True)
    assert "task_alpha" in out


def test_firstonly_before_first_adapter_stored_trains_normally():
    cfg = json.load(open("exps/ina/ina_base_align_legacy_smoke.json"))
    cfg.update(pretrained=False, nb_classes=200, device=[torch.device("cpu")])
    net = QuanAdapterNet(cfg, False).eval()
    net.backbone.adaptation_mode = "firstonly"
    assert net.backbone._control_features(torch.randn(1, 3, 224, 224)) is None
