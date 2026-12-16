"""Run GNNExplainer on the shared model for every molecule and seed of a plan.

Usage:  python -m explain.gnnexplainer configs/gnnexplainer.json [--workers 6] [--limit N] [--overwrite]

Writes results/<experiment>/:
  molecules.csv        one row per molecule: partition, measured and predicted log S, error, atom count
  explanations.csv     one row per molecule and seed: how well the learned soft mask keeps the prediction
  atom_importance.csv  one row per molecule, seed and atom: the learned mask value (0 = not needed, 1 = needed)
  feature_importance.csv  only with node_mask_type "attributes": the mask of each atom feature, grouped into
                       element, hydrogens and charge (empty where the feature is 0 and the mask has no effect)
  bond_importance.csv  only with an edge mask: one row per molecule, seed and bond (mean of both directions)
  manifest.json        the plan, checkpoint fingerprint, library versions and run time

The importance of an atom is GNNExplainer's sigmoid mask value. It has no sign: it says how much the model
needs the atom to keep its prediction, not whether the atom raises or lowers log S.
"""

import argparse
import json
import platform
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch
import torch_geometric
from rdkit import Chem
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

from explain.shared import CHECKPOINT_SHA256, ROOT, load_shared, predict

RESULTS_DIR = ROOT / "results"
_PERIODIC = Chem.GetPeriodicTable()


def load_plan(path: str | Path) -> dict:
    plan = json.loads(Path(path).read_text())
    if Path(path).stem != plan["experiment"]:
        raise ValueError("A plan file must be named after its experiment.")
    return plan


def build_explainer(model, settings: dict) -> Explainer:
    algorithm = GNNExplainer(epochs=settings["epochs"], lr=settings["lr"], **settings["coeffs"])
    return Explainer(model, algorithm, explanation_type=settings["explanation_type"],
                     node_mask_type=settings["node_mask_type"], edge_mask_type=settings["edge_mask_type"],
                     model_config=settings["model_config"])


def atom_scores(node_mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """One importance value per atom. With one mask value per atom ('object') that value is the score. With one
    value per atom feature ('attributes') the score is the mean mask value over the atom's non-zero features:
    a mask on a zero feature changes nothing (zero times anything is zero), so it carries no information."""
    if node_mask.size(1) == 1:
        return node_mask.flatten()
    used = (x != 0).to(node_mask.dtype)
    return (node_mask * used).sum(1) / used.sum(1).clamp(min=1)


@torch.no_grad()
def soft_prediction(model, graph, node_mask: torch.Tensor, edge_mask: torch.Tensor | None) -> float:
    """Prediction with the learned soft masks applied exactly as GNNExplainer applies them during training:
    the atom features times the node mask, and every message times its bond's mask value."""
    if edge_mask is not None:
        set_masks(model, edge_mask, graph.edge_index, apply_sigmoid=False)
    try:
        return predict(model, graph, graph.x * node_mask)
    finally:
        if edge_mask is not None:
            clear_masks(model)


def explain_molecule(explainer: Explainer, model, graph, seed: int, raw: bool = False):
    """Atom importance (one value per atom) for one molecule and seed, plus diagnostics.
    With raw=True the full node mask and the edge mask (or None) are returned as well."""
    torch.manual_seed(seed)  # the mask starts from random values; the seed fixes them
    started = time.perf_counter()
    explanation = explainer(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    node_mask = explanation.node_mask.detach()
    edge_mask = explanation.get("edge_mask")
    edge_mask = None if edge_mask is None else edge_mask.detach()
    importance = atom_scores(node_mask, graph.x)
    original = predict(model, graph)
    soft = soft_prediction(model, graph, node_mask, edge_mask)
    info = {"prediction": original, "masked_prediction": soft,
            "mask_change": abs(soft - original), "mean_importance": float(importance.mean()),
            "seconds": time.perf_counter() - started}
    if raw:
        return importance, info, node_mask, edge_mask
    return importance, info


def element_symbols(graph, feature_names: tuple) -> list[str]:
    numbers = [int(name.split("=")[1]) for name in feature_names if name.startswith("AtomicNum=")]
    return [_PERIODIC.GetElementSymbol(numbers[int(row[:len(numbers)].argmax())]) for row in graph.x]


def feature_rows(row_index: int, seed: int, node_mask: torch.Tensor, x: torch.Tensor, symbols: list) -> list[dict]:
    """Feature masks grouped per atom. Element: the mask of the atom's own element flag (the other flags are 0).
    Hydrogens and charge: their mask, left empty when the feature is 0 (then the mask cannot change anything)."""
    elements = x.size(1) - 2
    rows = []
    for a in range(x.size(0)):
        element_flag = int(x[a, :elements].argmax())
        hs, charge = float(x[a, elements]), float(x[a, elements + 1])
        rows.append({"row_index": row_index, "seed": seed, "atom_index": a, "element": symbols[a],
                     "hydrogens": int(hs), "charge": int(charge),
                     "element_mask": float(node_mask[a, element_flag]),
                     "hydrogen_mask": float(node_mask[a, elements]) if hs else None,
                     "charge_mask": float(node_mask[a, elements + 1]) if charge else None})
    return rows


def bond_rows(row_index: int, seed: int, edge_mask: torch.Tensor, graph, symbols: list) -> list[dict]:
    """One row per bond: the mean mask of its two directed edges."""
    values = {}
    for e, (u, v) in enumerate(graph.edge_index.t().tolist()):
        values.setdefault((min(u, v), max(u, v)), []).append(float(edge_mask[e]))
    kinds = {1: "single", 2: "double", 3: "triple", 4: "aromatic"}
    types = {(min(u, v), max(u, v)): int(t) for (u, v), t in
             zip(graph.edge_index.t().tolist(), graph.edge_attr.flatten().tolist())}
    return [{"row_index": row_index, "seed": seed, "atom_a": u, "atom_b": v,
             "elements": f"{symbols[u]}-{symbols[v]}", "bond_type": kinds[types[(u, v)]],
             "importance": sum(m) / len(m)} for (u, v), m in sorted(values.items())]


def _work(task: tuple) -> dict:
    row_index, seeds, settings = task
    torch.set_num_threads(1)
    shared = load_shared()
    graph = shared.graphs[row_index]
    explainer = build_explainer(shared.model, settings)
    symbols = element_symbols(graph, shared.feature_names)
    out = {"runs": [], "atoms": [], "features": [], "bonds": []}
    for seed in seeds:
        importance, info, node_mask, edge_mask = explain_molecule(explainer, shared.model, graph, seed, raw=True)
        out["runs"].append({"row_index": row_index, "seed": seed, **info})
        out["atoms"].extend({"row_index": row_index, "seed": seed, "atom_index": a, "element": symbols[a],
                             "importance": float(v)} for a, v in enumerate(importance))
        if node_mask.size(1) > 1:
            out["features"].extend(feature_rows(row_index, seed, node_mask, graph.x, symbols))
        if edge_mask is not None:
            out["bonds"].extend(bond_rows(row_index, seed, edge_mask, graph, symbols))
    return out


def molecule_table(shared) -> pd.DataFrame:
    target = "measured log solubility in mols per litre"
    records = []
    for i, (row, graph, part) in enumerate(zip(shared.rows, shared.graphs, shared.partition)):
        predicted = predict(shared.model, graph)
        measured = float(row[target])
        records.append({"row_index": i, "record_id": i + 1, "compound_id": row["Compound ID"].strip(),
                        "smiles": row["smiles"], "partition": part, "measured_log_s": measured,
                        "predicted_log_s": predicted, "error": predicted - measured, "atoms": graph.num_nodes})
    return pd.DataFrame(records)


def run(plan_path: str | Path, workers: int = 6, limit: int | None = None, overwrite: bool = False) -> Path:
    plan = load_plan(plan_path)
    out = RESULTS_DIR / plan["experiment"]
    if limit is not None:
        out = out.with_name(out.name + f"-limit{limit}")
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists; an existing experiment is not changed (use --overwrite to redo it).")
    shared = load_shared()
    molecules = molecule_table(shared)
    molecules = molecules[molecules.partition.isin(plan["partitions"])]
    # Held-out molecules first, so a limited test run covers the main evaluation set.
    order = {"test": 0, "validation": 1, "train": 2}
    molecules = molecules.sort_values(["partition", "row_index"], key=lambda c: c.map(order) if c.name == "partition" else c)
    if limit is not None:
        molecules = molecules.head(limit)
    tasks = [(int(i), plan["seeds"], plan["explainer"]) for i in molecules.row_index]

    started = time.perf_counter()
    tables = {"runs": [], "atoms": [], "features": [], "bonds": []}
    with Pool(workers) as pool:
        for k, result in enumerate(pool.imap_unordered(_work, tasks, chunksize=4), 1):
            for name, rows in result.items():
                tables[name].extend(rows)
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} molecules ({time.perf_counter() - started:.0f} s)", flush=True)

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    molecules.sort_values("row_index").to_csv(tmp / "molecules.csv", index=False)
    pd.DataFrame(tables["runs"]).sort_values(["row_index", "seed"]).to_csv(tmp / "explanations.csv", index=False)
    pd.DataFrame(tables["atoms"]).sort_values(["row_index", "seed", "atom_index"]).to_csv(
        tmp / "atom_importance.csv", index=False, float_format="%.5f")
    if tables["features"]:
        pd.DataFrame(tables["features"]).sort_values(["row_index", "seed", "atom_index"]).to_csv(
            tmp / "feature_importance.csv", index=False, float_format="%.5f")
    if tables["bonds"]:
        pd.DataFrame(tables["bonds"]).sort_values(["row_index", "seed", "atom_a", "atom_b"]).to_csv(
            tmp / "bond_importance.csv", index=False, float_format="%.5f")
    manifest = {"plan": plan, "checkpoint_sha256": CHECKPOINT_SHA256, "molecules": len(tasks),
                "runtime_seconds": round(time.perf_counter() - started, 1), "workers": workers,
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "torch_geometric": torch_geometric.__version__}}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="explain only the first N molecules (test run, separate folder)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print("written:", run(args.plan, args.workers, args.limit, args.overwrite))


if __name__ == "__main__":
    main()
