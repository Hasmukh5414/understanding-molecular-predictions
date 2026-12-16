"""Context for the shared model: our tuned Task 1 models retrained on the shared model's split.

Usage:  python -m explain.our_models [--workers 6]
        python -m explain.our_models --from-json <results.json>   (rewrite the CSV from an earlier run)

Each of our 7 models is trained with its chosen Task 1 setting (results/tuning/dashboard-data/manifest.json)
and 3 seeds on exactly the shared train/validation/test partitions (shared_model/reference/split.json), so the
comparison with the shared model differs only in the model. The shared model itself is never retrained.
Checkpoints go to runs/sharedsplit/ (not versioned). Writes results/shared_model/our_models_test.csv: one
row per model, seed and test molecule (record_id = row_index + 1), with validation and test RMSE of the run.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from explain.shared import ROOT, SHARED_DIR

OUT = ROOT / "results" / "shared_model"


def _shared_split_trainer():
    import torch
    torch.set_num_threads(1)
    import esol.train as trainer
    split = json.loads((SHARED_DIR / "reference" / "split.json").read_text())["indices"]

    def partition_graphs(split_type, seed):
        graphs = trainer.all_graphs()  # record_id i + 1 sits at position i, as row_index i in the shared data
        return {name: [graphs[i] for i in split[name]] for name in ("train", "validation", "test")}

    trainer.partition_graphs = partition_graphs
    return trainer


def _job(args):
    import torch
    from esol.models import build_model
    model_name, params, seed = args
    trainer = _shared_split_trainer()
    result = trainer.train(model_name, params, "scaffold", seed, "sharedsplit", verbose=False)
    run = trainer.run_dir("sharedsplit", model_name, {**trainer.DEFAULT_TRAINING_PARAMS, **params}, "scaffold", seed)
    saved = torch.load(run / "model.pt", weights_only=False)
    config = saved["config"]
    model = build_model(model_name, **{k: v for k, v in config["params"].items() if k not in trainer.TRAINING_PARAMS})
    model.load_state_dict(saved["state_dict"])
    test = trainer.partition_graphs("scaffold", seed)["test"]
    ids, measured, predicted = trainer.predict(model, test, config["target_mean"], config["target_scale"])
    return {"model": model_name, "seed": seed, "validation_rmse": result["validation"]["rmse"],
            **{"test_" + k: v for k, v in trainer.regression_metrics(measured, predicted).items()},
            "test_ids": ids.tolist(), "test_pred": predicted.tolist()}


def to_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows += [{"model": r["model"], "seed": r["seed"], "record_id": int(i), "predicted_log_s": float(p),
                  "validation_rmse": r["validation_rmse"], "test_rmse": r["test_rmse"]}
                 for i, p in zip(r["test_ids"], r["test_pred"])]
    return pd.DataFrame(rows).sort_values(["model", "seed", "record_id"])


def run(workers: int = 6, from_json: str | None = None) -> Path:
    if from_json:
        results = json.loads(Path(from_json).read_text())
    else:
        manifest = json.loads((ROOT / "results/tuning/dashboard-data/manifest.json").read_text())["models"]
        jobs = [(m, v["params"], s) for m, v in manifest.items() for s in (0, 1, 2)]
        with Pool(workers) as pool:
            results = pool.map(_job, jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    to_table(results).to_csv(OUT / "our_models_test.csv", index=False, float_format="%.5f")
    return OUT / "our_models_test.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--from-json", help="results.json of an earlier run of this script")
    args = parser.parse_args()
    print("written:", run(args.workers, args.from_json))


if __name__ == "__main__":
    main()
