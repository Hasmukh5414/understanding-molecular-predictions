"""Score a finished run on its test partition. Use only for final, already-selected models.

Writes test_metrics.json and test_predictions.csv next to the run's other files.
Usage:  python -m esol.evaluate runs/<experiment>/<model>/<config_id>/<split_id> [...]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from esol.models import build_model
from esol.train import TRAINING_PARAMS, partition_graphs, predict, regression_metrics


def evaluate_test(run: str | Path) -> dict:
    run = Path(run)
    saved = torch.load(run / "model.pt", weights_only=False)
    config = saved["config"]
    model = build_model(config["model"], **{k: v for k, v in config["params"].items() if k not in TRAINING_PARAMS})
    model.load_state_dict(saved["state_dict"])
    test = partition_graphs(config["split_type"], config["seed"])["test"]
    ids, measured, predicted = predict(model, test, config["target_mean"], config["target_scale"])
    metrics = regression_metrics(measured, predicted)
    pd.DataFrame({"record_id": ids, "split": "test", "measured_log_s": measured,
                  "predicted_log_s": predicted}).sort_values("record_id").to_csv(run / "test_predictions.csv", index=False)
    (run / "test_metrics.json").write_text(json.dumps({"records": len(ids), "test": metrics}, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    for run in parser.parse_args().runs:
        print(run, evaluate_test(run))


if __name__ == "__main__":
    main()
