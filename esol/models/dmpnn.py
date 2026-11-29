"""Directed message passing neural network (Yang et al., J. Chem. Inf. Model. 2019).

Messages live on directed bonds (v -> w) instead of atoms. A message from v to w
collects everything arriving at v except what came from w, so information never
bounces straight back. Our graphs store each bond as two consecutive directed
edges (2i: v->w, 2i+1: w->v), so the reverse of edge e is e XOR 1. PyG batching
keeps this pairing because every graph has an even number of edges.
"""

import torch
from torch import nn
from torch_geometric.utils import scatter

from esol.features import ATOM_DIM, BOND_DIM
from esol.models.readout import Pooling, regression_head


class DMPNN(nn.Module):
    def __init__(self, hidden: int = 128, num_layers: int = 3, dropout: float = 0.1, pooling: str = "mean"):
        super().__init__()
        self.num_layers = num_layers
        self.bond_input = nn.Linear(ATOM_DIM + BOND_DIM, hidden, bias=False)
        self.bond_update = nn.Linear(hidden, hidden, bias=False)
        self.atom_output = nn.Linear(ATOM_DIM + hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool = Pooling(pooling, hidden)
        self.head = regression_head(hidden, dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        source, target = edge_index
        reverse = torch.arange(edge_index.size(1), device=x.device) ^ 1
        initial = self.bond_input(torch.cat([x[source], edge_attr], dim=1))
        h = initial.relu()
        for _ in range(self.num_layers - 1):
            arriving = scatter(h, target, dim=0, dim_size=x.size(0), reduce="sum")  # all messages into each atom
            message = arriving[source] - h[reverse]  # into v, minus the one from w
            h = self.dropout((initial + self.bond_update(message)).relu())
        atom_messages = scatter(h, target, dim=0, dim_size=x.size(0), reduce="sum")
        atoms = self.dropout(self.atom_output(torch.cat([x, atom_messages], dim=1)).relu())
        return self.head(self.pool(atoms, batch)).squeeze(-1)
