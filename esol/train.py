"""Train one run: one model, one setting, one split type, one seed.

Seed rule: repeat k uses split file data/splits/<split_type>/seed-k.csv AND
training seed k (weights init, batch order, dropout). One number per run.

Selection uses validation only. This module never computes test predictions;
esol.evaluate does that once, for final models.

Every run folder holds:
  config.json       everything needed to reproduce the run
  history.csv       training curve, one row per epoch
  metrics.json      train and validation RMSE / MAE at the best epoch
  predictions.csv   train and validation predictions per record_id
  model.pt          weights at the best validation epoch
"""

import argparse
import copy
import hashlib
import json
import math
import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from esol.data import DATA_SHA256, ROOT, load_data
from esol.features import ATOM_DIM, BOND_DIM, molecule_graph
from esol.models import MODEL_NAMES, build_model
from esol.splits import SPLIT_TYPES, load_split, split_id

RUNS_DIR = ROOT / "runs"

# Shared training rules, identical for every model. Tunable settings come in `params`.
TRAINING = {"max_epochs": 300, "early_stopping_patience": 40, "lr_patience": 10,
            "lr_factor": 0.5, "min_lr": 1e-5, "optimizer": "Adam", "loss": "MSE on standardized log S"}
TRAINING_PARAMS = ("lr", "batch_size", "weight_decay")  # tunable, used by the trainer not the model
DEFAULT_TRAINING_PARAMS = {"lr": 1e-3, "batch_size": 32, "weight_decay": 1e-5}


def config_id(model: str, params: dict) -> str:
    text = json.dumps({"model": model, **params}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def run_dir(experiment: str, model: str, params: dict, split_type: str, seed: int) -> Path:
    return RUNS_DIR / experiment / model / config_id(model, params) / split_id(split_type, seed)


@cache
def all_graphs() -> tuple:
    data = load_data()
    return tuple(molecule_graph(s, t, r) for s, t, r in
                 zip(data["smiles"], data["measured_log_s"], data["record_id"]))


def partition_graphs(split_type: str, seed: int) -> dict[str, list]:
    labels = load_split(split_type, seed)["split"].to_numpy()
    graphs = all_graphs()
    return {name: [g for g, label in zip(graphs, labels) if label == name]
            for name in ("train", "validation", "test")}


def regression_metrics(measured: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - measured
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error))}


@torch.no_grad()
def predict(model, graphs: list, mean: float, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ids, measured, predicted = [], [], []
    for batch in DataLoader(graphs, batch_size=256):
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        ids.append(batch.record_id.numpy())
        measured.append(batch.y.numpy())
        predicted.append(out.numpy() * scale + mean)
    return np.concatenate(ids), np.concatenate(measured), np.concatenate(predicted)


def set_seed(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


def train(model_name: str, params: dict, split_type: str, seed: int, experiment: str,
          *, overwrite: bool = False, verbose: bool = True) -> dict:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; choose from {MODEL_NAMES}.")
    if split_type not in SPLIT_TYPES:
        raise ValueError(f"Unknown split type {split_type!r}; choose from {SPLIT_TYPES}.")
    params = {**DEFAULT_TRAINING_PARAMS, **params}
    output = run_dir(experiment, model_name, params, split_type, seed)
    if (output / "metrics.json").exists() and not overwrite:
        return json.loads((output / "metrics.json").read_text())
    output.mkdir(parents=True, exist_ok=True)

    parts = partition_graphs(split_type, seed)
    train_targets = torch.cat([g.y for g in parts["train"]])
    mean, scale = float(train_targets.mean()), float(train_targets.std())  # from training molecules only

    generator = set_seed(seed)
    model_params = {k: v for k, v in params.items() if k not in TRAINING_PARAMS}
    model = build_model(model_name, **model_params)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=TRAINING["lr_factor"], patience=TRAINING["lr_patience"], min_lr=TRAINING["min_lr"])
    loader = DataLoader(parts["train"], batch_size=params["batch_size"], shuffle=True, generator=generator)

    config = {"experiment": experiment, "model": model_name, "config_id": config_id(model_name, params),
              "params": params, "split_type": split_type, "seed": seed, "split_id": split_id(split_type, seed),
              "training": TRAINING, "atom_features": ATOM_DIM, "bond_features": BOND_DIM,
              "target_mean": mean, "target_scale": scale, "dataset_sha256": DATA_SHA256,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "torch": torch.__version__}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    started = time.perf_counter()
    best = {"rmse": math.inf, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, TRAINING["max_epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = torch.nn.functional.mse_loss(out, (batch.y - mean) / scale)
            loss.backward()
            optimizer.step()
            total += float(loss) * batch.num_graphs
        _, val_y, val_pred = predict(model, parts["validation"], mean, scale)
        val = regression_metrics(val_y, val_pred)
        scheduler.step(val["rmse"])
        history.append({"epoch": epoch, "train_loss": total / len(parts["train"]),
                        "validation_rmse": val["rmse"], "validation_mae": val["mae"],
                        "lr": optimizer.param_groups[0]["lr"]})
        if val["rmse"] < best["rmse"]:
            best = {"rmse": val["rmse"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= TRAINING["early_stopping_patience"]:
            break

    model.load_state_dict(best["state"])
    torch.save({"state_dict": best["state"], "config": config}, output / "model.pt")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)

    rows, metrics = [], {}
    for name in ("train", "validation"):
        ids, measured, predicted = predict(model, parts[name], mean, scale)
        metrics[name] = regression_metrics(measured, predicted)
        rows.append(pd.DataFrame({"record_id": ids, "split": name, "measured_log_s": measured,
                                  "predicted_log_s": predicted}))
    pd.concat(rows).sort_values("record_id").to_csv(output / "predictions.csv", index=False)
    result = {**{k: config[k] for k in ("experiment", "model", "config_id", "split_type", "seed", "split_id")},
              "params": params, "best_epoch": best["epoch"], "epochs_run": len(history),
              "training_seconds": time.perf_counter() - started, **metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if verbose:
        print(f"{model_name} {config['config_id']} {config['split_id']}: validation RMSE "
              f"{metrics['validation']['rmse']:.4f} (epoch {best['epoch']}/{len(history)})", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--split", required=True, choices=SPLIT_TYPES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--params", type=json.loads, default={}, help="JSON object, e.g. '{\"hidden\": 64}'")
    parser.add_argument("--experiment", default="manual")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.model, args.params, args.split, args.seed, args.experiment, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
