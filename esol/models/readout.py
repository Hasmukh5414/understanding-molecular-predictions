"""Pooling (atom vectors -> molecule vector) and the regression head shared by all models."""

from torch import nn
from torch_geometric.nn import AttentionalAggregation, global_add_pool, global_max_pool, global_mean_pool

POOLINGS = ("mean", "sum", "max", "attention")


class Pooling(nn.Module):
    def __init__(self, kind: str, hidden: int):
        super().__init__()
        if kind not in POOLINGS:
            raise ValueError(f"Unknown pooling {kind!r}; choose from {POOLINGS}.")
        self.kind = kind
        if kind == "attention":
            self.attention = AttentionalAggregation(gate_nn=nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)))

    def forward(self, x, batch):
        if self.kind == "mean":
            return global_mean_pool(x, batch)
        if self.kind == "sum":
            return global_add_pool(x, batch)
        if self.kind == "max":
            return global_max_pool(x, batch)
        return self.attention(x, batch)


def regression_head(hidden: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
