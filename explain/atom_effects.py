"""Direction of each atom's effect on the shared model's prediction (single-atom occlusion).

Usage:  python -m explain.atom_effects gnnexplainer

GNNExplainer's mask has no sign: it says how much the model needs an atom, not whether the atom pushes the
predicted log S up or down. The course asks to preserve signs where meaningful, so the sign is measured
separately, directly on the model: each atom is masked on its own and the prediction compared.

    contribution = f(G) - f(G without this atom)

Positive: with the atom the model predicts a higher log S (the atom makes the molecule look more soluble).
Negative: the atom makes it look less soluble. Both maskings of the fidelity protocol are used ("zero": all
features of the atom set to 0; "delete": atom and bonds removed). This is a property of the model, not of
GNNExplainer; it is combined with the GNNExplainer importance only to give the important atoms a direction.

Writes results/<experiment>/atom_effects.csv: one row per molecule and atom with the mean and SD of the
GNNExplainer importance over the seeds, its rank in the molecule, both contributions and
signed_importance = importance x sign(zero contribution).
"""

import argparse

import numpy as np
import pandas as pd

from explain.fidelity import predict_masked
from explain.gnnexplainer import RESULTS_DIR, load_plan
from explain.shared import ROOT, load_shared


def single_atom_contributions(model, graph, masking: str) -> np.ndarray:
    """f(G) - f(G without atom i) for every atom i, computed in one batch."""
    atoms = graph.num_nodes
    keep = ~np.eye(atoms, dtype=bool)
    full = predict_masked(model, graph, np.ones((1, atoms), dtype=bool), masking)[0]
    return full - predict_masked(model, graph, keep, masking)


def run(experiment: str):
    load_plan(ROOT / "configs" / f"{experiment}.json")
    folder = RESULTS_DIR / experiment
    shared = load_shared()
    molecules = pd.read_csv(folder / "molecules.csv").set_index("row_index")
    atoms = pd.read_csv(folder / "atom_importance.csv")
    summary = (atoms.groupby(["row_index", "atom_index", "element"]).importance
               .agg(importance="mean", importance_sd="std").reset_index())
    frames = []
    for row_index, table in summary.groupby("row_index", sort=True):
        graph = shared.graphs[row_index]
        table = table.sort_values("atom_index").copy()
        elements = graph.x.size(1) - 2
        table["hydrogens"] = graph.x[:, elements].int().numpy()
        table["charge"] = graph.x[:, elements + 1].int().numpy()
        table["importance_rank"] = table.importance.rank(ascending=False, method="first").astype(int)
        for masking in ("zero", "delete"):
            table[f"{masking}_contribution"] = single_atom_contributions(shared.model, graph, masking)
        frames.append(table)
    out = pd.concat(frames, ignore_index=True)
    out.insert(1, "partition", out.row_index.map(molecules.partition))
    out["signed_importance"] = out.importance * np.sign(out.zero_contribution)
    out.to_csv(folder / "atom_effects.csv", index=False, float_format="%.5f")
    return folder / "atom_effects.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    args = parser.parse_args()
    print("written:", run(args.experiment))


if __name__ == "__main__":
    main()
