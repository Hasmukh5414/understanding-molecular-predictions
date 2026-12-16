"""Load the shared Task 2 model, its graphs and its split, using the supplied code unchanged.

The supplied modules in shared_model/ are imported from their files (they are not a package), so the
preprocessing is exactly the one the checkpoint was trained with. Row numbers here are the shared
model's zero-based `row_index`; Task 1 uses `record_id = row_index + 1`.
"""

import hashlib
import importlib.util
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = ROOT / "shared_model"
CHECKPOINT = SHARED_DIR / "reference" / "best_model.pt"
CHECKPOINT_SHA256 = "702abd8943e45929ca5a4f4ea26935f75453d058e2f6a05757e20fa8635edb44"
PARTITIONS = ("train", "validation", "test")


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(f"shared_model_{name}", SHARED_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class SharedSetup:
    model: torch.nn.Module          # in eval mode, weights fixed
    graphs: tuple                   # one torch_geometric Data per CSV row, in row order
    rows: tuple                     # the CSV rows as dicts (compound name, SMILES, target, ...)
    partition: tuple                # partition name per row_index
    feature_names: tuple            # the 11 atom feature names
    checkpoint: dict


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def load_shared() -> SharedSetup:
    if file_sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("shared_model/reference/best_model.pt is not the supplied checkpoint.")
    dataset = _load_module("dataset")
    model_module = _load_module("model")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    rows, graphs, schema, digest = dataset.read_esol(
        SHARED_DIR / "data" / "delaney-processed.csv", checkpoint["feature_schema"]["atomic_numbers"])
    if schema != checkpoint["feature_schema"] or digest != checkpoint["split"]["dataset_digest"]:
        raise ValueError("Data or features do not match the shared checkpoint.")
    model = model_module.ResGatedGraphConvRegression(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    partition = [None] * len(graphs)
    for name in PARTITIONS:
        for i in checkpoint["split"]["indices"][name]:
            partition[i] = name
    return SharedSetup(model, tuple(graphs), tuple(rows), tuple(partition),
                       tuple(schema["node_features"]), checkpoint)


@torch.no_grad()
def predict(model: torch.nn.Module, graph, x: torch.Tensor | None = None) -> float:
    """Prediction in log S for one molecule, optionally with replaced atom features."""
    return model(graph.x if x is None else x, graph.edge_index, graph.edge_attr).item()
