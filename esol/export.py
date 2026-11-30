"""Export one experiment as a small, self-contained data bundle for the dashboard.

For each model, the setting with the lowest mean validation RMSE over all six
runs (3 random + 3 scaffold) is exported. Choosing on validation keeps test untouched.

results/<experiment>/dashboard-data/
  molecules.csv    one row per molecule: identity, measured log S, ESOL equation, characteristics,
                   functional groups (fg_<name> true/false)
  runs.csv         one row per (model, split type, seed, partition): RMSE, MAE, settings,
                   best epoch, epochs run, parameter count
  predictions.csv  one row per (model, split type, seed, molecule): partition, prediction, error,
                   similarity to the closest training molecule of that split
  history.csv      one row per (model, split type, seed, epoch): training curve. train_rmse is the
                   training loss converted to log S (sqrt(MSE) x target scale); it is measured with
                   dropout on, during the epoch, so it reads slightly higher than a clean training RMSE
  manifest.json    source experiment, chosen settings, available partitions

Test partitions are left out unless --with-test is given (and every exported run has been scored by
esol.evaluate): the shared model is selected on validation data, and the bundle is public with the dashboard.
Usage:  python -m esol.export <experiment>
"""

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, rdFingerprintGenerator

from esol.data import DATA_SHA256, load_data
from esol.results import RESULTS_DIR
from esol.splits import SEEDS, SPLIT_TYPES, load_split, scaffold_key, split_id
from esol.train import RUNS_DIR, regression_metrics

HALOGENS = {9, 17, 35, 53}
# Common functional groups (SMARTS). A molecule can have several; each becomes a fg_<name> column.
FUNCTIONAL_GROUPS = {
    "hydroxyl": "[OX2H][#6;!$(C=O)]",
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "ketone or aldehyde": "[#6][#6X3;!$([#6](=O)[#7,#8,#16])]=O",
    "ether": "[OD2;!$(OC=O)]([#6])[#6]",
    "amine": "[NX3;!$(N-[#6]=[O,S]);!$(N-S(=O)=O);!$(N=*);!$([N+])]",
    "amide": "[#7X3][#6X3]=O",  # includes ring amides (lactams), e.g. caffeine
    "nitro": "[N+](=O)[O-]",
    "nitrile": "[NX1]#[CX2]",
    "halogen": "[F,Cl,Br,I]",
    "sulfur": "[#16]",
    "phosphorus": "[#15]",
    "aromatic ring": "a",
}
FG_PATTERNS = {name: Chem.MolFromSmarts(smarts) for name, smarts in FUNCTIONAL_GROUPS.items()}


def molecule_table() -> pd.DataFrame:
    data = load_data()
    rows = []
    with rdBase.BlockLogs():
        for smiles in data["canonical_smiles"]:
            mol = Chem.MolFromSmiles(smiles)
            heavy = mol.GetNumHeavyAtoms()
            rows.append({
                "logp": Crippen.MolLogP(mol),
                "heavy_atoms": heavy,
                "aromatic_fraction": sum(a.GetIsAromatic() for a in mol.GetAtoms()) / max(heavy, 1),
                "halogens": sum(a.GetAtomicNum() in HALOGENS for a in mol.GetAtoms()),
                "scaffold": scaffold_key(smiles),
                **{f"fg_{name}": mol.HasSubstructMatch(pattern) for name, pattern in FG_PATTERNS.items()},
            })
    table = pd.concat([data.drop(columns=["repeated_structure"]), pd.DataFrame(rows)], axis=1)
    table["ring_free"] = table["rings"].eq(0)
    return table


def nearest_training_neighbours(data: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Tanimoto similarity (Morgan radius 2) of every molecule to its most similar training molecule."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in data["canonical_smiles"]]
    train_index = np.flatnonzero(labels.to_numpy() == "train")
    train_fps = [fingerprints[i] for i in train_index]
    similarity, neighbour = [], []
    for i, fp in enumerate(fingerprints):
        scores = np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
        if labels.iloc[i] == "train":
            scores[train_index == i] = -1  # a training molecule is not its own neighbour
        best = int(scores.argmax())
        similarity.append(float(scores[best]))
        neighbour.append(int(data["record_id"].iloc[train_index[best]]))
    return pd.DataFrame({"record_id": data["record_id"], "nearest_train_similarity": similarity,
                         "nearest_train_record_id": neighbour})


def chosen_configs(experiment: str) -> pd.DataFrame:
    summary = pd.read_csv(RESULTS_DIR / experiment / "summary.csv")
    summary = summary[summary["config_id"] != "-"].copy()
    summary["mean_validation_rmse"] = summary[[f"{s}_validation_rmse_mean" for s in SPLIT_TYPES]].mean(axis=1)
    return summary.sort_values("mean_validation_rmse").groupby("model", sort=False).head(1)


def export(experiment: str, include_test: bool = False) -> dict:
    chosen = chosen_configs(experiment)
    data = load_data()
    run_dirs = {(m, s, k): RUNS_DIR / experiment / m / c / split_id(s, k)
                for m, c in zip(chosen["model"], chosen["config_id"]) for s in SPLIT_TYPES for k in SEEDS}
    scored = all((d / "test_predictions.csv").exists() for d in run_dirs.values())
    if include_test and not scored:
        raise ValueError("--with-test needs every exported run scored by esol.evaluate first.")
    with_test = include_test and scored

    neighbours = {(s, k): nearest_training_neighbours(data, load_split(s, k, data)["split"])
                  for s in SPLIT_TYPES for k in SEEDS}
    predictions, runs, histories = [], [], []
    params = dict(zip(chosen["model"], chosen["params"]))
    for (model, split_type, seed), folder in run_dirs.items():
        frames = [pd.read_csv(folder / "predictions.csv")]
        if with_test:
            frames.append(pd.read_csv(folder / "test_predictions.csv"))
        frame = pd.concat(frames).merge(neighbours[(split_type, seed)], on="record_id")
        frame.insert(0, "model", model)
        frame.insert(1, "split_type", split_type)
        frame.insert(2, "seed", seed)
        frame = frame.rename(columns={"split": "partition"})
        frame["error"] = frame["predicted_log_s"] - frame["measured_log_s"]
        predictions.append(frame)
        trained = json.loads((folder / "metrics.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        parameters = config["parameter_count"]
        history = pd.read_csv(folder / "history.csv")
        histories.append(pd.DataFrame({
            "model": model, "split_type": split_type, "seed": seed, "epoch": history["epoch"],
            "train_rmse": history["train_loss"].pow(0.5) * config["target_scale"],
            "validation_rmse": history["validation_rmse"]}))
        for partition, part in frame.groupby("partition"):
            scores = regression_metrics(part["measured_log_s"].to_numpy(), part["predicted_log_s"].to_numpy())
            runs.append({"model": model, "split_type": split_type, "seed": seed, "partition": partition,
                         "rmse": scores["rmse"], "mae": scores["mae"], "molecules": len(part),
                         "best_epoch": trained["best_epoch"], "epochs_run": trained["epochs_run"],
                         "parameter_count": parameters, "params": params[model]})

    output = RESULTS_DIR / experiment / "dashboard-data"
    output.mkdir(parents=True, exist_ok=True)
    molecule_table().to_csv(output / "molecules.csv", index=False)
    pd.DataFrame(runs).to_csv(output / "runs.csv", index=False)
    pd.concat(histories).to_csv(output / "history.csv", index=False, float_format="%.5f")
    pd.concat(predictions).sort_values(["model", "split_type", "seed", "record_id"]).to_csv(
        output / "predictions.csv", index=False, float_format="%.5f")
    manifest = {"experiment": experiment, "dataset_sha256": DATA_SHA256,
                "selection": "lowest mean validation RMSE over 3 random + 3 scaffold runs",
                "partitions": ["train", "validation", "test"] if with_test else ["train", "validation"],
                "models": {m: {"config_id": c, "params": json.loads(p)}
                           for m, c, p in zip(chosen["model"], chosen["config_id"], chosen["params"])}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--with-test", action="store_true", help="also export test partitions (not for the public bundle)")
    args = parser.parse_args()
    manifest = export(args.experiment, include_test=args.with_test)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
