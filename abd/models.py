"""Flattened-window MLPs. Same layer order and `network.` prefix as FP-05 ActionMLP."""
from torch import nn
from abd.base import cfg
from abd.features import FRAME_DIM

SPEC = cfg["models"]


class ActionMLP(nn.Module):
    def __init__(self, inputs, h1=128, h2=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(inputs, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 4),
        )

    def forward(self, x):
        return self.network(x)


def mode(name):
    return SPEC[name]["input"]


def build(name):
    s = SPEC[name]
    return ActionMLP(cfg["window"] * FRAME_DIM[s["input"]], *s["hidden"])


def params(m):
    return sum(t.numel() for t in m.parameters())
