"""Fidelity of GNNExplainer explanations for the shared regression model.

Usage:  python -m explain.fidelity gnnexplainer

Reads results/<experiment>/atom_importance.csv and writes next to it:
  fidelity.csv          one row per molecule, masking operation and fraction (the fidelity curve)
  fidelity_summary.csv  one row per molecule and masking operation: curve averages, flags, accuracy group
  fidelity_by_seed.csv  standard fidelity of each seed's own explanation (input to the stability check)

Protocol (all settings in configs/<experiment>.json under "fidelity"):
  * Explanation = mean atom importance over the seeds. For a fraction f the explanation is the
    k = max(min_atoms, round(f * atoms)) most important atoms (ties broken by atom order).
  * Two masking operations: "zero" sets a masked atom's 11 features to 0 (what GNNExplainer's own mask does);
    "delete" removes the atom and its bonds. Both create inputs unlike real molecules; using both shows how
    much the conclusions depend on that choice.
  * Fidelity+ = |f(G) - f(G without the k atoms)|  (larger: the atoms are needed)
    Fidelity- = |f(G) - f(only the k atoms)|       (smaller: the atoms are enough)
    Absolute change in predicted log S: the regression form of the probability-based definitions.
  * Random baseline: the same measures for `random_repeats` random sets of k atoms. Relative scores:
      plus_beats_random / minus_beats_random  share of random sets the explanation beats (ties count half)
      plus_gain = Fid+ - random Fid+,  minus_gain = random Fid- - Fid-   (positive: better than random)
    Relative scores remove most of the size effect (bigger molecules give bigger raw changes under sum pooling).
  * Robust fidelity (Zheng et al., ICLR 2024): removes each explanation atom with probability alpha_plus, or
    keeps the explanation and removes each other atom with probability 1 - alpha_minus, averaged over samples.
  * Curve averages (AOPC-style): each measure averaged over the fractions of the curve, so no single size decides.
  * Flat explanations: if max - min importance < flat_range, the top atoms are effectively arbitrary; such
    molecules are flagged (flat_explanation) and should be reported separately.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from explain.gnnexplainer import RESULTS_DIR, load_plan
from explain.shared import ROOT, load_shared

MEASURES = ["fid_plus", "fid_minus", "random_fid_plus", "random_fid_minus", "plus_gain", "minus_gain",
            "plus_beats_random", "minus_beats_random", "robust_fid_plus", "robust_fid_minus",
            "random_robust_fid_plus", "random_robust_fid_minus"]


@torch.no_grad()
def predict_masked(model, graph, keep: np.ndarray, masking: str = "zero") -> np.ndarray:
    """Predictions for V variants of one molecule; keep is a (V, atoms) boolean array, False = masked atom.

    zero:   masked atoms keep their place and bonds but all their features are 0.
    delete: masked atoms and their bonds are removed (equivalent to predicting the remaining subgraph).
    """
    variants, atoms = keep.shape
    flat_keep = torch.as_tensor(keep.reshape(-1))
    x = graph.x.repeat(variants, 1) * flat_keep.unsqueeze(1).to(graph.x.dtype)
    edges = graph.edge_index.size(1)
    edge_index = graph.edge_index.repeat(1, variants) + (torch.arange(variants) * atoms).repeat_interleave(edges)
    edge_attr = graph.edge_attr.repeat(variants, 1)
    batch = torch.arange(variants).repeat_interleave(atoms)
    if masking == "delete":
        alive = flat_keep[edge_index[0]] & flat_keep[edge_index[1]]
        edge_index, edge_attr = edge_index[:, alive], edge_attr[alive]
        batch = torch.where(flat_keep, batch, torch.full_like(batch, variants))  # deleted atoms: pooled nowhere
    elif masking != "zero":
        raise ValueError(f"Unknown masking {masking!r}")
    out = model(x, edge_index, edge_attr, batch).flatten()
    return out[:variants].numpy()


def top_k(importance: np.ndarray, k: int) -> np.ndarray:
    selected = np.zeros(len(importance), dtype=bool)
    selected[np.argsort(-importance, kind="stable")[:k]] = True
    return selected


def explanation_size(atoms: int, fraction: float, min_atoms: int) -> int:
    return min(atoms, max(min_atoms, int(round(fraction * atoms))))


def standard_masks(selected: np.ndarray) -> np.ndarray:
    """Row 0: explanation removed (Fidelity+). Row 1: only the explanation kept (Fidelity-)."""
    return np.stack([~selected, selected])


def robust_masks(selected: np.ndarray, rng, alpha_plus: float, alpha_minus: float, samples: int) -> np.ndarray:
    """Rows 0..M-1: some explanation atoms removed. Rows M..2M-1: explanation kept, some other atoms removed."""
    draws = rng.random((2 * samples, len(selected)))
    plus = ~(selected & (draws[:samples] < alpha_plus))
    minus = selected | (draws[samples:] < alpha_minus)
    return np.concatenate([plus, minus])


def molecule_fidelity(model, graph, importance: np.ndarray, fraction: float, settings: dict, rng,
                      masking: str = "zero") -> dict:
    atoms = len(importance)
    k = explanation_size(atoms, fraction, settings["min_atoms"])
    selected = top_k(importance, k)
    repeats = settings["random_repeats"]
    robust = settings["robust"]
    m, a_plus, a_minus = robust["samples"], robust["alpha_plus"], robust["alpha_minus"]
    random_sets = np.zeros((repeats, atoms), dtype=bool)
    for r in range(repeats):
        random_sets[r, rng.choice(atoms, size=k, replace=False)] = True
    masks = [np.ones((1, atoms), dtype=bool), standard_masks(selected)]
    masks += [standard_masks(s) for s in random_sets]
    masks.append(robust_masks(selected, rng, a_plus, a_minus, m))
    masks += [robust_masks(s, rng, a_plus, a_minus, 1) for s in random_sets]
    out = predict_masked(model, graph, np.concatenate(masks), masking)

    prediction, removed, kept = out[0], out[1], out[2]
    random_std = np.abs(out[3:3 + 2 * repeats].reshape(repeats, 2) - prediction)
    start = 3 + 2 * repeats
    rob = np.abs(out[start:start + 2 * m] - prediction)
    random_rob = np.abs(out[start + 2 * m:].reshape(repeats, 2) - prediction)
    fid_plus, fid_minus = abs(removed - prediction), abs(kept - prediction)
    return {"atoms": atoms, "k": k, "whole_molecule": k == atoms, "prediction": prediction,
            "prediction_removed": removed, "prediction_kept": kept,
            "fid_plus": fid_plus, "fid_minus": fid_minus,
            "random_fid_plus": random_std[:, 0].mean(), "random_fid_plus_sd": random_std[:, 0].std(),
            "random_fid_minus": random_std[:, 1].mean(), "random_fid_minus_sd": random_std[:, 1].std(),
            "plus_gain": fid_plus - random_std[:, 0].mean(), "minus_gain": random_std[:, 1].mean() - fid_minus,
            "plus_beats_random": ((random_std[:, 0] < fid_plus) + 0.5 * (random_std[:, 0] == fid_plus)).mean(),
            "minus_beats_random": ((random_std[:, 1] > fid_minus) + 0.5 * (random_std[:, 1] == fid_minus)).mean(),
            "robust_fid_plus": rob[:m].mean(), "robust_fid_minus": rob[m:].mean(),
            "random_robust_fid_plus": random_rob[:, 0].mean(), "random_robust_fid_minus": random_rob[:, 1].mean()}


def accuracy_group(abs_error: float, groups: dict) -> str:
    if abs_error <= groups["accurate"]:
        return "accurate"
    return "wrong" if abs_error > groups["wrong"] else "moderate"


def summarise(curve: pd.DataFrame, molecules: pd.DataFrame, ranges: pd.Series, settings: dict) -> pd.DataFrame:
    """One row per molecule and masking: each measure averaged over the curve (suffix _curve) and at the
    headline fraction (suffix _headline), plus explanation flags and the prediction's accuracy group."""
    averaged = curve.groupby(["row_index", "masking"])[MEASURES].mean().add_suffix("_curve")
    headline = curve[np.isclose(curve.fraction, settings["headline_fraction"])]
    headline = headline.set_index(["row_index", "masking"])[MEASURES].add_suffix("_headline")
    summary = averaged.join(headline).reset_index()
    info = molecules[["partition", "atoms", "error"]].assign(abs_error=molecules.error.abs())
    summary = summary.join(info, on="row_index")
    summary["importance_range"] = summary.row_index.map(ranges)
    summary["flat_explanation"] = summary.importance_range < settings["flat_range"]
    summary["accuracy_group"] = summary.abs_error.map(lambda e: accuracy_group(e, settings["accuracy_groups"]))
    return summary


def run(experiment: str) -> Path:
    plan = load_plan(ROOT / "configs" / f"{experiment}.json")
    settings = plan["fidelity"]
    folder = RESULTS_DIR / experiment
    atoms = pd.read_csv(folder / "atom_importance.csv")
    molecules = pd.read_csv(folder / "molecules.csv").set_index("row_index")
    shared = load_shared()
    torch.set_num_threads(1)

    rows, seed_rows, ranges = [], [], {}
    for row_index, group in atoms.groupby("row_index", sort=True):
        graph = shared.graphs[row_index]
        table = group.pivot(index="atom_index", columns="seed", values="importance").sort_index()
        importance = table.mean(axis=1).to_numpy()
        ranges[row_index] = float(importance.max() - importance.min())
        for m_index, masking in enumerate(settings["masking"]):
            for f_index, fraction in enumerate(settings["fraction_curve"]):
                rng = np.random.default_rng([row_index, f_index])  # same random sets for both maskings
                result = molecule_fidelity(shared.model, graph, importance, fraction, settings, rng, masking)
                rows.append({"row_index": row_index, "masking": masking, "fraction": fraction, **result})
                if masking != "zero":
                    continue
                for seed in table.columns:
                    selected = top_k(table[seed].to_numpy(), result["k"])
                    p, removed, kept = predict_masked(
                        shared.model, graph, np.concatenate([np.ones((1, len(selected)), bool),
                                                             standard_masks(selected)]))
                    seed_rows.append({"row_index": row_index, "fraction": fraction, "seed": int(seed),
                                      "k": result["k"], "fid_plus": abs(removed - p), "fid_minus": abs(kept - p),
                                      "selected_atoms": " ".join(map(str, np.flatnonzero(selected)))})
        if row_index % 200 == 0:
            print(f"row {row_index}", flush=True)

    curve = pd.DataFrame(rows)
    curve.insert(1, "partition", curve.row_index.map(molecules.partition))
    curve.to_csv(folder / "fidelity.csv", index=False, float_format="%.5f")
    summarise(curve, molecules, pd.Series(ranges), settings).to_csv(
        folder / "fidelity_summary.csv", index=False, float_format="%.5f")
    pd.DataFrame(seed_rows).to_csv(folder / "fidelity_by_seed.csv", index=False, float_format="%.5f")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["plan"]["fidelity"] = settings  # the explanation run's plan may hold an older fidelity block
    manifest.pop("fidelity_settings", None)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    print("written:", run(parser.parse_args().experiment))


if __name__ == "__main__":
    main()
