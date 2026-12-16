"""Sensitivity of the GNNExplainer results to its settings (the course's "sensitivity to choices").

Usage:  python -m explain.settings_check gnnexplainer [--molecules 100] [--workers 6]

Re-explains a random sample of held-out (validation + test) molecules with alternative settings, 5 seeds each,
and scores every variant with the same fidelity and stability measures as the main results. The variant "ours"
is the main setting, taken from results/<experiment>/ for the same molecules. Writes
results/<experiment>/settings_check.csv (one row per variant and molecule).
"""

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from explain.fidelity import molecule_fidelity
from explain.gnnexplainer import RESULTS_DIR, build_explainer, explain_molecule, load_plan
from explain.shared import ROOT, load_shared
from explain.stability import molecule_stability

VARIANTS = {
    "pyg_default_100": {"epochs": 100},
    "short_200": {"epochs": 200},
    "bond_mask_1000": {"edge_mask_type": "object"},
    "bond_mask_200": {"edge_mask_type": "object", "epochs": 200},
    "feature_mask_1000": {"node_mask_type": "attributes", "coeffs": {}},
}


def _explain(task):
    row_index, variant, settings, seeds = task
    torch.set_num_threads(1)
    shared = load_shared()
    graph = shared.graphs[row_index]
    explainer = build_explainer(shared.model, settings)
    scores, changes, started = {}, [], time.perf_counter()
    for seed in seeds:
        importance, info = explain_molecule(explainer, shared.model, graph, seed)
        scores[seed] = importance.numpy()
        changes.append(info["mask_change"])
    return row_index, variant, pd.DataFrame(scores), float(np.mean(changes)), (time.perf_counter() - started) / len(seeds)


def score(row_index, variant, table, mask_change, seconds, fid_settings, shared):
    graph = shared.graphs[row_index]
    importance = table.mean(axis=1).to_numpy()
    result = {"variant": variant, "row_index": row_index, "mask_change": mask_change, "seconds_per_seed": seconds,
              "importance_range": float(np.ptp(importance)),
              **molecule_stability(table, fid_settings["headline_fraction"], fid_settings["min_atoms"])}
    for masking in fid_settings["masking"]:
        curve = []
        for f_index, fraction in enumerate(fid_settings["fraction_curve"]):
            rng = np.random.default_rng([row_index, f_index])
            curve.append(molecule_fidelity(shared.model, graph, importance, fraction, fid_settings, rng, masking))
        curve = pd.DataFrame(curve)
        for measure in ("plus_beats_random", "minus_beats_random", "fid_plus", "fid_minus"):
            result[f"{measure}_{masking}"] = curve[measure].mean()
    return result


def run(experiment: str, molecules: int, workers: int):
    plan = load_plan(ROOT / "configs" / f"{experiment}.json")
    folder = RESULTS_DIR / experiment
    info = pd.read_csv(folder / "molecules.csv")
    held_out = info[info.partition != "train"].row_index
    sample = sorted(held_out.sample(n=molecules, random_state=0))
    shared = load_shared()
    fid_settings = plan["fidelity"]

    tasks = []
    for variant, change in VARIANTS.items():
        settings = {**plan["explainer"], **change}
        tasks += [(r, variant, settings, plan["seeds"]) for r in sample]
    with Pool(workers) as pool:
        explained = pool.map(_explain, tasks, chunksize=2)

    atoms = pd.read_csv(folder / "atom_importance.csv")
    runs = pd.read_csv(folder / "explanations.csv").groupby("row_index")
    for r in sample:  # the main setting, from the existing results
        table = atoms[atoms.row_index == r].pivot(index="atom_index", columns="seed", values="importance").sort_index()
        explained.append((r, "ours_1000", table.reset_index(drop=True), runs.get_group(r).mask_change.mean(),
                          runs.get_group(r).seconds.mean()))
    torch.set_num_threads(1)
    rows = [score(*item, fid_settings, shared) for item in explained]
    out = pd.DataFrame(rows).merge(info[["row_index", "partition", "error"]], on="row_index")
    out.to_csv(folder / "settings_check.csv", index=False, float_format="%.5f")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--molecules", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.experiment, args.molecules, args.workers)
    print("written:", RESULTS_DIR / args.experiment / "settings_check.csv")


if __name__ == "__main__":
    main()
