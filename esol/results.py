"""Collect runs into tables.

  runs.csv     one row per run (model, settings, split, seed, all scores)
  summary.csv  one row per model setting: mean and sd over the 3 seeds, for every
               split type and partition. Same columns for every row, baselines included.

Baselines need no training and are scored on exactly the same partitions:
  train_mean  predicts the training-set average for every molecule
  esol_equation  Delaney's ESOL equation values from the source CSV

Usage:  python -m esol.results <experiment> [--with-test]
--with-test adds test columns; it requires every run to have been scored by esol.evaluate.
"""

import argparse
import json

import numpy as np
import pandas as pd

from esol.data import ROOT, load_data
from esol.splits import SEEDS, SPLIT_TYPES, load_split, split_id
from esol.train import RUNS_DIR, regression_metrics

PARTITIONS = ("train", "validation", "test")
RESULTS_DIR = ROOT / "results"


def baseline_rows(partitions: tuple) -> list[dict]:
    data = load_data()
    rows = []
    for split_type in SPLIT_TYPES:
        for seed in SEEDS:
            labels = load_split(split_type, seed, data)["split"]
            train_mean = data.loc[labels == "train", "measured_log_s"].mean()
            for name, predicted in (("train_mean", np.full(len(data), train_mean)),
                                    ("esol_equation", data["esol_prediction"].to_numpy())):
                row = {"model": name, "config_id": "-", "split_type": split_type, "seed": seed,
                       "split_id": split_id(split_type, seed)}
                for partition in partitions:
                    mask = (labels == partition).to_numpy()
                    scores = regression_metrics(data["measured_log_s"].to_numpy()[mask], predicted[mask])
                    row |= {f"{partition}_rmse": scores["rmse"], f"{partition}_mae": scores["mae"]}
                rows.append(row)
    return rows


def run_rows(experiment: str, with_test: bool) -> list[dict]:
    rows = []
    for path in sorted((RUNS_DIR / experiment).glob("*/*/*/metrics.json")):
        result = json.loads(path.read_text())
        row = {k: result[k] for k in ("model", "config_id", "split_type", "seed", "split_id")}
        row |= {"params": json.dumps(result["params"], sort_keys=True), "best_epoch": result["best_epoch"],
                "epochs_run": result["epochs_run"], "training_seconds": round(result["training_seconds"], 1)}
        for partition in ("train", "validation"):
            row |= {f"{partition}_rmse": result[partition]["rmse"], f"{partition}_mae": result[partition]["mae"]}
        if with_test:
            test_file = path.parent / "test_metrics.json"
            if not test_file.exists():
                raise ValueError(f"{path.parent} has no test score; run esol.evaluate first.")
            test = json.loads(test_file.read_text())["test"]
            row |= {"test_rmse": test["rmse"], "test_mae": test["mae"]}
        rows.append(row)
    if not rows:
        raise ValueError(f"No finished runs under {RUNS_DIR / experiment}.")
    return rows


def summarize(runs: pd.DataFrame, partitions: tuple) -> pd.DataFrame:
    """One row per (model, config_id); columns <split_type>_<partition>_<metric>_<mean|sd>."""
    scores = [f"{p}_{m}" for p in partitions for m in ("rmse", "mae")]
    counts = runs.groupby(["model", "config_id", "split_type"]).size()
    if not (counts == len(SEEDS)).all():
        raise ValueError(f"Every model setting needs all {len(SEEDS)} seeds on every split type:\n{counts}")
    stats = runs.groupby(["model", "config_id", "split_type"])[scores].agg(["mean", "std"])
    table = stats.unstack("split_type")
    table.columns = [f"{split}_{score}_{'sd' if stat == 'std' else 'mean'}" for score, stat, split in table.columns]
    ordered = [f"{s}_{p}_{m}_{stat}" for s in SPLIT_TYPES for p in partitions
               for m in ("rmse", "mae") for stat in ("mean", "sd")]
    table = table[ordered].reset_index()
    params = runs.drop_duplicates(["model", "config_id"]).set_index(["model", "config_id"])["params"]
    table.insert(2, "params", [params.get((m, c), "-") for m, c in zip(table.model, table.config_id)])
    return table.sort_values(f"{SPLIT_TYPES[0]}_validation_rmse_mean").reset_index(drop=True)


def collect(experiment: str, with_test: bool = False) -> pd.DataFrame:
    partitions = PARTITIONS if with_test else PARTITIONS[:2]
    runs = pd.DataFrame(run_rows(experiment, with_test) + baseline_rows(partitions))
    summary = summarize(runs, partitions)
    frozen_plan = RUNS_DIR / experiment / "plan.json"
    if frozen_plan.is_file():
        plan = json.loads(frozen_plan.read_text())
        if plan.get("selection_metric") == "mean_validation_rmse":
            if len(summary.loc[summary["config_id"] != "-"]) != len(plan["runs"]):
                raise ValueError(f"Experiment {experiment!r} is missing planned configurations.")
            columns = [f"{split}_validation_rmse_mean" for split in SPLIT_TYPES]
            if summary[columns].isna().any().any():
                raise ValueError(f"Experiment {experiment!r} is missing validation scores.")
            summary.insert(3, "mean_validation_rmse", summary[columns].mean(axis=1))
            summary = summary.sort_values(
                ["mean_validation_rmse", "model", "config_id"]
            ).reset_index(drop=True)
    output = RESULTS_DIR / experiment
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--with-test", action="store_true")
    args = parser.parse_args()
    print(collect(args.experiment, args.with_test).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
