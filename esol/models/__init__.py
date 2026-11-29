"""All models share one call signature: model(x, edge_index, edge_attr, batch) -> log S per molecule.

Every model has the same three stages:
  1. message passing over the molecular graph (this is what differs per model),
  2. readout: atom vectors -> one molecule vector (pooling),
  3. a small MLP head -> one number.
"""

from esol.models.attentivefp import AttentiveFPModel
from esol.models.dmpnn import DMPNN
from esol.models.message_passing import MessagePassingModel

MODELS = {
    "gcn": lambda **p: MessagePassingModel(layer="gcn", **p),
    "graphsage": lambda **p: MessagePassingModel(layer="graphsage", **p),
    "gat": lambda **p: MessagePassingModel(layer="gat", **p),
    "gatv2": lambda **p: MessagePassingModel(layer="gatv2", **p),
    "gine": lambda **p: MessagePassingModel(layer="gine", **p),
    "attentivefp": lambda **p: AttentiveFPModel(**p),
    "dmpnn": lambda **p: DMPNN(**p),
}
MODEL_NAMES = tuple(MODELS)

# Models whose layers read bond features. GCN and GraphSAGE cannot by design.
USES_BOND_FEATURES = {"gcn": False, "graphsage": False, "gat": True, "gatv2": True,
                      "gine": True, "attentivefp": True, "dmpnn": True}


def build_model(name: str, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}.")
    return MODELS[name](**params)
