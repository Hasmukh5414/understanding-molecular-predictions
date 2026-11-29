"""AttentiveFP (Xiong et al., J. Med. Chem. 2020) via PyTorch Geometric.

It has its own attention-based readout ("num_timesteps" rounds over the whole
molecule), so it takes no separate pooling choice.
"""

from torch import nn
from torch_geometric.nn.models import AttentiveFP

from esol.features import ATOM_DIM, BOND_DIM


class AttentiveFPModel(nn.Module):
    def __init__(self, hidden: int = 128, num_layers: int = 2, dropout: float = 0.1, num_timesteps: int = 2):
        super().__init__()
        self.net = AttentiveFP(in_channels=ATOM_DIM, hidden_channels=hidden, out_channels=1,
                               edge_dim=BOND_DIM, num_layers=num_layers,
                               num_timesteps=num_timesteps, dropout=dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        return self.net(x, edge_index, edge_attr, batch).squeeze(-1)
