"""Create and load frozen 80/10/10 train/validation/test splits.

Two split types, each with its own complete train/validation/test partition:

* random   -- molecules shuffled at random. Repeated structures (same canonical
              SMILES) are kept together so no test molecule also appears in training.
* scaffold -- molecules grouped by Bemis-Murcko scaffold (ring core). A whole
              group goes to one partition, so validation and test contain
              molecule families that training never saw. Ring-free molecules
              have no scaffold and are grouped by their own structure.
              "Balanced" variant: groups too large for validation/test
              (more than half their size) go to training; all other groups are
              shuffled and fill validation, then test, then training.

Usage:  python -m esol.splits            # writes data/splits/{random,scaffold}/seed-N.csv
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from esol.data import DATA_PATH, DATA_SHA256, ROOT, load_data

SPLIT_DIR = ROOT / "data" / "splits"
SPLIT_TYPES = ("random", "scaffold")
SEEDS = (0, 1, 2)
FRACTIONS = (0.8, 0.1, 0.1)
PARTITIONS = ("train", "validation", "test")


def scaffold_key(canonical_smiles: str) -> str:
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(canonical_smiles))
    return scaffold if scaffold else f"acyclic:{canonical_smiles}"


def group_keys(data: pd.DataFrame, split_type: str) -> pd.Series:
    if split_type == "random":
        return data["canonical_smiles"]
    if split_type == "scaffold":
        return data["canonical_smiles"].map(scaffold_key)
    raise ValueError(f"Unknown split type {split_type!r}; choose from {SPLIT_TYPES}.")


def make_split(data: pd.DataFrame, split_type: str, seed: int) -> pd.DataFrame:
    groups = group_keys(data, split_type)
    sizes = groups.value_counts()
    total = len(data)
    targets = {"validation": round(total * FRACTIONS[1]), "test": round(total * FRACTIONS[2])}

    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sizes.index.to_numpy()))
    if split_type == "scaffold":
        # Groups larger than half a held-out partition would dominate it: keep them in training.
        limit = min(targets.values()) / 2
        big = [g for g in order if sizes[g] > limit]
        order = [g for g in order if sizes[g] <= limit]
    else:
        big = []

    assignment = {g: "train" for g in big}
    counts = {"validation": 0, "test": 0}
    for group in order:
        for partition in ("validation", "test"):
            if counts[partition] + sizes[group] <= targets[partition]:
                assignment[group] = partition
                counts[partition] += sizes[group]
                break
        else:
            assignment[group] = "train"

    return pd.DataFrame({
        "record_id": data["record_id"],
        "compound_id": data["compound_id"],
        "canonical_smiles": data["canonical_smiles"],
        "group": groups,
        "split": groups.map(assignment),
    })


def split_path(split_type: str, seed: int) -> Path:
    return SPLIT_DIR / split_type / f"seed-{seed}.csv"


def split_id(split_type: str, seed: int) -> str:
    return f"{split_type}-seed{seed}"


def check_split(table: pd.DataFrame, data: pd.DataFrame) -> None:
    if list(table["record_id"]) != list(data["record_id"]):
        raise ValueError("Split must list every source record once, in source order.")
    if not table["canonical_smiles"].equals(data["canonical_smiles"]):
        raise ValueError("Split structures do not match the source dataset.")
    if set(table["split"]) != set(PARTITIONS):
        raise ValueError("Split must contain train, validation and test.")
    if (table.groupby("group")["split"].nunique() > 1).any():
        raise ValueError("A group is spread over more than one partition.")
    if (table.groupby("canonical_smiles")["split"].nunique() > 1).any():
        raise ValueError("A repeated structure is spread over more than one partition.")


def load_split(split_type: str, seed: int, data: pd.DataFrame | None = None) -> pd.DataFrame:
    data = load_data() if data is None else data
    table = pd.read_csv(split_path(split_type, seed))
    check_split(table, data)
    return table


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_splits() -> pd.DataFrame:
    if file_sha256(DATA_PATH) != DATA_SHA256:
        raise ValueError("Source dataset changed; refusing to regenerate frozen splits.")
    data = load_data()
    summary = []
    for split_type in SPLIT_TYPES:
        for seed in SEEDS:
            table = make_split(data, split_type, seed)
            check_split(table, data)
            path = split_path(split_type, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
            counts = table["split"].value_counts()
            summary.append({"split_id": split_id(split_type, seed), "split_type": split_type, "seed": seed,
                            **{p: int(counts[p]) for p in PARTITIONS},
                            "groups": int(table["group"].nunique()), "sha256": file_sha256(path)})
    manifest = {"dataset_sha256": DATA_SHA256, "fractions": FRACTIONS, "splits": summary}
    (SPLIT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return pd.DataFrame(summary)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print(write_splits().drop(columns="sha256").to_string(index=False))
