import types
import torch
from torch import nn
from models.quan_adapter import Learner


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.head = nn.Linear(4, 3)
        self.backbone.qgtm = nn.Linear(4, 2)
        self.backbone.cur_adapter = nn.Linear(4, 4)
        self.backbone.blocks = nn.Linear(4, 4)


def _names(learner, net):
    ids = {id(p): n for n, p in net.named_parameters()}
    return sorted(ids[id(p)] for p in Learner._ca_trainable_params(learner, net))


def test_head_only_selects_only_head():
    net = _Net()
    learner = types.SimpleNamespace(ca_head_only=True)
    assert _names(learner, net) == ["backbone.head.bias", "backbone.head.weight"]


def test_default_keeps_old_behaviour_including_router():
    net = _Net()
    learner = types.SimpleNamespace(ca_head_only=False)
    names = _names(learner, net)
    assert "backbone.qgtm.weight" in names and "backbone.head.weight" in names
    assert not any("adapter" in n for n in names)


def test_head_only_errors_without_head():
    net = nn.Linear(2, 2)
    learner = types.SimpleNamespace(ca_head_only=True)
    try:
        Learner._ca_trainable_params(learner, net)
        assert False
    except RuntimeError:
        pass
