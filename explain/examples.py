"""Choose test molecules with stronger and weaker explanation scores by a fixed rule (Task 2, milestone 3).

Usage:  python -m explain.examples gnnexplainer [--per-cell 2]

Evaluation scores per test molecule (zero masking, curve averages over 10-90 % of the atoms):
  * necessity   = plus_beats_random   (removing the explanation changes the prediction more than random atoms)
  * sufficiency = minus_beats_random  (keeping only the explanation preserves the prediction better than random)
  * quality     = harmonic mean of the two, the characterization-score idea of GraphFramEx (Amara et al., 2022):
                  high only if the explanation is both necessary and sufficient. 0.5 = random level.

Selection, fixed in advance so the examples are not picked by eye:
  * strong / weak x accurate / wrong: the `per_cell` test molecules with the highest (strong) or lowest (weak)
    quality among accurate (|error| <= 0.5) and wrong (|error| > 1.0) predictions;
  * special cases: the least stable explanation across seeds, the largest disagreement between zero and delete
    masking, and every flat explanation (importance range < 0.05).
Writes results/<experiment>/examples.csv (all test molecules with their scores; `example` names the selection).
"""

import argparse

import numpy as np
import pandas as pd

from explain.gnnexplainer import RESULTS_DIR

SCORES = ["necessity", "sufficiency", "quality"]


def harmonic(a: pd.Series, b: pd.Series) -> pd.Series:
    return (2 * a * b / (a + b)).where((a + b) > 0, 0.0)


def score_table(experiment: str, partition: str = "test") -> pd.DataFrame:
    folder = RESULTS_DIR / experiment
    fid = pd.read_csv(folder / "fidelity_summary.csv")
    fid = fid[fid.partition == partition]
    zero, delete = (fid[fid.masking == m].set_index("row_index") for m in ("zero", "delete"))
    table = pd.read_csv(folder / "molecules.csv").set_index("row_index").loc[zero.index]
    table["abs_error"] = zero.abs_error
    table["accuracy_group"] = zero.accuracy_group
    table["flat_explanation"] = zero.flat_explanation
    table["necessity"] = zero.plus_beats_random_curve
    table["sufficiency"] = zero.minus_beats_random_curve
    table["quality"] = harmonic(table.necessity, table.sufficiency)
    table["quality_delete"] = harmonic(delete.plus_beats_random_curve, delete.minus_beats_random_curve)
    table["robust_necessity"] = zero.robust_fid_plus_curve > zero.random_robust_fid_plus_curve
    table["robust_sufficiency"] = zero.robust_fid_minus_curve < zero.random_robust_fid_minus_curve
    stability = pd.read_csv(folder / "stability.csv").set_index("row_index")
    table["rank_agreement"] = stability.rank_agreement
    table["top_overlap"] = stability.top_overlap
    table["needed_share"] = stability.needed_share
    return table


def select(table: pd.DataFrame, per_cell: int) -> pd.Series:
    example = pd.Series("", index=table.index, dtype=object)
    informative = table[~table.flat_explanation]
    for accuracy in ("accurate", "wrong"):
        group = informative[informative.accuracy_group == accuracy].sort_values("quality", kind="stable")
        example[group.index[-per_cell:]] = f"strong, {accuracy}"
        example[group.index[:per_cell]] = f"weak, {accuracy}"
    free = informative[example[informative.index] == ""]
    example[free.rank_agreement.idxmin()] = "least stable"
    free = informative[example[informative.index] == ""]
    example[(free.quality - free.quality_delete).abs().idxmax()] = "zero vs delete disagree"
    example[table.index[table.flat_explanation]] = "flat explanation"
    return example


def run(experiment: str, per_cell: int = 2):
    table = score_table(experiment)
    table["example"] = select(table, per_cell)
    out = RESULTS_DIR / experiment / "examples.csv"
    table.reset_index().to_csv(out, index=False, float_format="%.5f")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--per-cell", type=int, default=2)
    args = parser.parse_args()
    print("written:", run(args.experiment, args.per_cell))


if __name__ == "__main__":
    main()
