"""Repeated-run stability and sparsity of the GNNExplainer explanations.

Usage:  python -m explain.stability gnnexplainer

GNNExplainer starts from random mask values, so each seed can give a different explanation. For every molecule
this compares the explanations of all seed pairs and writes results/<experiment>/stability.csv:

  rank_agreement      mean Spearman correlation of the atom importances over all seed pairs (1 = same order);
                      empty for one-atom molecules and when a seed gives all atoms the same value
  top_overlap         mean Jaccard overlap of the selected atoms (top `headline_fraction` of atoms, as in fidelity)
                      over seed pairs (1 = the same atoms every time)
  random_top_overlap  expected Jaccard overlap of two random atom sets of the same size (the chance level)
  same_top_atom       whether all seeds rank the same atom first
  importance_sd_mean  mean over atoms of the standard deviation of the importance across seeds
  importance_sd_max   the largest such standard deviation (the least stable atom)
  fid_plus_sd         standard deviation across seeds of Fidelity+ at the headline fraction (atoms switched off):
                      does the evaluation score itself depend on the seed?
Sparsity of the mean explanation:
  needed_share        share of atoms with importance above 0.5
  top_mass_share      share of the total importance carried by the top `headline_fraction` of atoms
"""

import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from explain.fidelity import explanation_size, top_k
from explain.gnnexplainer import RESULTS_DIR, load_plan
from explain.shared import ROOT


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def random_jaccard(atoms: int, k: int) -> float:
    """Expected Jaccard overlap of two independent random k-subsets of `atoms` items (exact)."""
    if k == atoms:
        return 1.0
    total = comb(atoms, k)
    return sum(comb(k, i) * comb(atoms - k, k - i) / total * i / (2 * k - i) for i in range(0, k + 1))


def molecule_stability(table: pd.DataFrame, fraction: float, min_atoms: int) -> dict:
    """table: atoms x seeds importance matrix for one molecule."""
    values = table.to_numpy()
    atoms, seeds = values.shape
    k = explanation_size(atoms, fraction, min_atoms)
    tops = [top_k(values[:, s], k) for s in range(seeds)]
    pairs = list(combinations(range(seeds), 2))
    ranks = [spearman(values[:, i], values[:, j]) for i, j in pairs]
    mean = values.mean(axis=1)
    order = np.sort(mean)[::-1]
    return {"atoms": atoms, "k": k,
            "rank_agreement": float(np.nanmean(ranks)) if not np.all(np.isnan(ranks)) else np.nan,
            "top_overlap": float(np.mean([jaccard(tops[i], tops[j]) for i, j in pairs])),
            "random_top_overlap": random_jaccard(atoms, k),
            "same_top_atom": len({int(values[:, s].argmax()) for s in range(seeds)}) == 1,
            "importance_sd_mean": float(values.std(axis=1).mean()),
            "importance_sd_max": float(values.std(axis=1).max()),
            "needed_share": float((mean > 0.5).mean()),
            "top_mass_share": float(order[:k].sum() / order.sum()) if order.sum() > 0 else np.nan}


def run(experiment: str) -> Path:
    plan = load_plan(ROOT / "configs" / f"{experiment}.json")
    settings = plan["fidelity"]
    fraction = settings["headline_fraction"]
    folder = RESULTS_DIR / experiment
    atoms = pd.read_csv(folder / "atom_importance.csv")
    by_seed = pd.read_csv(folder / "fidelity_by_seed.csv")
    by_seed = by_seed[np.isclose(by_seed.fraction, fraction)]
    fid_sd = by_seed.groupby("row_index").fid_plus.std(ddof=0)
    summary = pd.read_csv(folder / "fidelity_summary.csv")
    summary = summary[summary.masking == "zero"].set_index("row_index")

    rows = []
    for row_index, group in atoms.groupby("row_index", sort=True):
        table = group.pivot(index="atom_index", columns="seed", values="importance").sort_index()
        rows.append({"row_index": row_index, "partition": summary.loc[row_index, "partition"],
                     **molecule_stability(table, fraction, settings["min_atoms"]),
                     "fid_plus_sd": fid_sd.get(row_index, np.nan),
                     "flat_explanation": summary.loc[row_index, "flat_explanation"],
                     "abs_error": summary.loc[row_index, "abs_error"],
                     "accuracy_group": summary.loc[row_index, "accuracy_group"]})
    pd.DataFrame(rows).to_csv(folder / "stability.csv", index=False, float_format="%.5f")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    print("written:", run(parser.parse_args().experiment))


if __name__ == "__main__":
    main()
