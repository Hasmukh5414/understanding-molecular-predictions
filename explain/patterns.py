"""How errors and explanation scores vary with molecular characteristics (test set).

Usage:  python -m explain.patterns gnnexplainer

Uses the same characteristics and the same grouping as the Task 1 dashboard (dashboard/data.py: CHARACTERISTICS and
characteristic_bins: quartiles for continuous values, counts for small integers, one group per functional group),
plus measured log S, so Task 1 and Task 2 findings can be read side by side.

For every characteristic and group of the 113 test molecules (scores: informative explanations only):
  error:       molecules, RMSE, MAE, bias, share of wrong predictions (|error| > 1.0)
  explanation: median necessity, sufficiency and quality (zero masking), quality under delete masking, and median
               rank agreement between seeds (definitions in explain/examples.py and explain/stability.py)
Plus one row per ordered characteristic with the Spearman correlation of each score with the characteristic itself
(group = "all"), so a trend does not depend on where the group edges fall.
Writes results/<experiment>/characteristics.csv.
"""

import argparse

import numpy as np
import pandas as pd

from dashboard.data import CHARACTERISTICS, characteristic_bins
from explain.gnnexplainer import RESULTS_DIR

SCORES = ["necessity", "sufficiency", "quality", "quality_delete", "rank_agreement"]
ORDERED = {"measured_log_s": ("Measured log S", "quantile")}
ORDERED.update({k: (v[0], v[1]) for k, v in CHARACTERISTICS.items() if v[1] != "groups"})


def group_row(characteristic: str, group: str, part: pd.DataFrame) -> dict:
    error = part.predicted_log_s - part.measured_log_s
    return {"characteristic": characteristic, "group": group, "molecules": len(part),
            "rmse": float(np.sqrt((error ** 2).mean())), "mae": error.abs().mean(), "bias": error.mean(),
            "wrong_share": (error.abs() > 1.0).mean(),
            **{s: part.loc[~part.flat_explanation, s].median() for s in SCORES}}


def spearman(a: pd.Series, b: pd.Series) -> float:
    return a.rank().corr(b.rank())


def run(experiment: str):
    folder = RESULTS_DIR / experiment
    scores = pd.read_csv(folder / "examples.csv")
    molecules = pd.read_csv(RESULTS_DIR / "shared_model" / "molecules.csv")
    traits = [c for c in ORDERED] + [c for c in molecules if c.startswith("fg_")]
    test = scores.merge(molecules[["row_index"] + [c for c in traits if c != "measured_log_s"]], on="row_index")
    test = test.reset_index(drop=True)  # all test molecules for errors; scores skip flat explanations
    informative = ~test.flat_explanation

    rows = []
    for column, (label, kind) in ORDERED.items():
        groups = pd.Series(characteristic_bins(test[column], kind), index=test.index)
        for group in groups.cat.categories:
            part = test[groups == group]
            if len(part):
                rows.append(group_row(column, str(group), part))
        trend = {"characteristic": column, "group": "all", "molecules": len(test)}
        trend.update({f"spearman_{s}": spearman(test.loc[informative, column], test.loc[informative, s])
                      for s in SCORES})
        trend["spearman_abs_error"] = spearman(test[column], test.abs_error)
        rows.append(trend)
    for column in [c for c in test if c.startswith("fg_")]:
        part = test[test[column].astype(bool)]
        if len(part):
            rows.append(group_row("functional_groups", column[3:], part))
    out = folder / "characteristics.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    args = parser.parse_args()
    print("written:", run(args.experiment))


if __name__ == "__main__":
    main()
