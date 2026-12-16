"""Where does the shared model predict well, and where does it fail? (investigation only, weights fixed)

Usage:  python -m explain.performance

Writes results/shared_model/:
  molecules.csv  one row per molecule: shared-model prediction and error, accuracy group, the Task 1 molecular
                 characteristics and functional groups, Tanimoto similarity to the closest training molecule of the
                 shared split, and for test molecules the mean prediction of our 7 models (3 seeds each)
  metrics.csv    RMSE, MAE, bias and R^2 per partition for the shared model, and on the test set for each of our
                 models (mean over seeds) and their ensemble
Errors by molecular characteristic (with the Task 1 grouping) are in results/gnnexplainer/characteristics.csv
(python -m explain.patterns gnnexplainer), next to the explanation scores.

Accuracy groups follow the fidelity protocol (configs/gnnexplainer.json): accurate <= 0.5 log S absolute error,
wrong > 1.0, moderate in between; ESOL's measurement noise is about 0.6 log S.
"""

import argparse
import json

import numpy as np
import pandas as pd

from esol.export import molecule_table, nearest_training_neighbours
from explain.gnnexplainer import molecule_table as shared_predictions
from explain.shared import ROOT, load_shared

OUT = ROOT / "results" / "shared_model"


def accuracy_group(abs_error: pd.Series, limits: dict) -> pd.Series:
    return pd.Series(np.select([abs_error <= limits["accurate"], abs_error > limits["wrong"]],
                               ["accurate", "wrong"], "moderate"), index=abs_error.index)


def metrics(measured: pd.Series, predicted: pd.Series) -> dict:
    error = predicted - measured
    return {"molecules": len(error), "rmse": float(np.sqrt((error ** 2).mean())), "mae": float(error.abs().mean()),
            "bias": float(error.mean()),
            "r2": float(1 - (error ** 2).sum() / ((measured - measured.mean()) ** 2).sum())}


def run() -> None:
    limits = json.loads((ROOT / "configs" / "gnnexplainer.json").read_text())["fidelity"]["accuracy_groups"]
    shared = load_shared()
    table = shared_predictions(shared)
    table["abs_error"] = table.error.abs()
    table["accuracy_group"] = accuracy_group(table.abs_error, limits)
    characteristics = molecule_table().drop(columns=["compound_id", "smiles", "measured_log_s"])
    table = table.merge(characteristics, on="record_id", how="left", validate="one_to_one")
    table = table.merge(nearest_training_neighbours(characteristics, table.partition), on="record_id")
    table["nearest_train_row_index"] = table.pop("nearest_train_record_id") - 1

    ours = pd.read_csv(OUT / "our_models_test.csv")
    per_model = ours.groupby(["model", "record_id"]).predicted_log_s.mean().unstack(0)
    table = table.merge(per_model.mean(axis=1).rename("ours_mean"), left_on="record_id", right_index=True, how="left")
    table = table.merge(per_model.add_prefix("pred_"), left_on="record_id", right_index=True, how="left")

    rows = [{"model": "shared", "partition": p, **metrics(t.measured_log_s, t.predicted_log_s)}
            for p, t in table.groupby("partition")]
    test = table[table.partition == "test"]
    for model in per_model.columns:
        rows.append({"model": model, "partition": "test",
                     **metrics(test.measured_log_s, test[f"pred_{model}"]), "note": "mean prediction over 3 seeds"})
    rows.append({"model": "ours_ensemble", "partition": "test", **metrics(test.measured_log_s, test.ours_mean),
                 "note": "mean of our 7 models"})

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "molecules.csv", index=False, float_format="%.5f")
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False, float_format="%.5f")
    print("written:", OUT)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run()


if __name__ == "__main__":
    main()
