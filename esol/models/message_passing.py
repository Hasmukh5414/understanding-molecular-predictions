"""GCN, GraphSAGE, GAT, GATv2 and GINE: standard PyTorch Geometric layers in one shared frame.

Only the message-passing layer differs, so their comparison isolates the layer type.
Each block: layer -> batch norm -> ReLU -> dropout, with a residual connection.
"""

from torch import nn
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GINEConv, SAGEConv

from esol.features import ATOM_DIM, BOND_DIM
from esol.models.readout import Pooling, regression_head

LAYERS = ("gcn", "graphsage", "gat", "gatv2", "gine")


def make_layer(layer: str, hidden: int, heads: int) -> nn.Module:
    if layer == "gcn":
        return GCNConv(hidden, hidden)
    if layer == "graphsage":
        return SAGEConv(hidden, hidden, aggr="mean")
    if layer in ("gat", "gatv2"):
        if hidden % heads:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads}).")
        conv = GATConv if layer == "gat" else GATv2Conv
        return conv(hidden, hidden // heads, heads=heads, concat=True, edge_dim=BOND_DIM)
    if layer == "gine":
        mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        return GINEConv(mlp, train_eps=True, edge_dim=BOND_DIM)
    raise ValueError(f"Unknown layer {layer!r}; choose from {LAYERS}.")


class MessagePassingModel(nn.Module):
    def __init__(self, layer: str, hidden: int = 128, num_layers: int = 3, dropout: float = 0.1,
                 pooling: str = "mean", heads: int = 4):
        super().__init__()
        self.reads_bonds = layer in ("gat", "gatv2", "gine")
        self.embed = nn.Linear(ATOM_DIM, hidden)
        self.layers = nn.ModuleList(make_layer(layer, hidden, heads) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.pool = Pooling(pooling, hidden)
        self.head = regression_head(hidden, dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.embed(x)
        for conv, norm in zip(self.layers, self.norms):
            out = conv(h, edge_index, edge_attr) if self.reads_bonds else conv(h, edge_index)
            h = h + self.dropout(norm(out).relu())
        return self.head(self.pool(h, batch)).squeeze(-1)
