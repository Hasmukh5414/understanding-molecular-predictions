"""Load the exported model bundle. The dashboard only reads files; it never trains."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # repository root
RESULTS = ROOT / "results"

MODEL_LABELS = {"gcn": "GCN", "graphsage": "GraphSAGE", "gat": "GAT", "gatv2": "GATv2",
                "gine": "GINE", "attentivefp": "AttentiveFP", "dmpnn": "D-MPNN"}
PARTITION_LABELS = {"test": "Test", "validation": "Validation", "train": "Training"}

# Characteristics in the "which molecules are hard?" overview: column -> (label, kind, family).
# SHORT_NAMES label the overview rows; the full label is used for axes.
# kind: "quantile" = continuous (scatter), "count" = small integers (box per count),
#       "groups" = functional groups, a molecule can belong to several (fg_<name> columns).
# logP, molecular weight, aromatic proportion and rotatable bonds are the four ESOL-equation terms.
CHARACTERISTICS = {
    "nearest_train_similarity": ("Similarity to closest training molecule", "quantile", "Familiarity"),
    "functional_groups": ("Functional groups", "groups", "Composition"),
    "halogens": ("Halogen atoms", "count", "Composition"),
    "logp": ("logP (lipophilicity)", "quantile", "Polarity"),
    "polar_surface_area": ("Polar surface area (Å²)", "quantile", "Polarity"),
    "hbond_donors": ("H-bond donors", "count", "Polarity"),
    "aromatic_fraction": ("Aromatic proportion", "quantile", "Polarity"),
    "molecular_weight": ("Molecular weight (g/mol)", "quantile", "Size"),
    "heavy_atoms": ("Heavy atoms", "quantile", "Size"),
    "rings": ("Rings", "count", "Size"),
    "rotatable_bonds": ("Rotatable bonds", "count", "Size"),
}
SHORT_NAMES = {"nearest_train_similarity": "Similarity to training", "functional_groups": "Functional groups",
               "halogens": "Halogens", "logp": "logP", "polar_surface_area": "Polar surface area",
               "hbond_donors": "H-bond donors", "aromatic_fraction": "Aromatic proportion",
               "molecular_weight": "Molecular weight", "heavy_atoms": "Heavy atoms", "rings": "Rings",
               "rotatable_bonds": "Rotatable bonds"}
MEASUREMENT_NOISE = 0.6  # typical experimental uncertainty of aqueous solubility, log S units (0.5-0.7)


def data_folder() -> Path:
    """Bundle folder: $ESOL_DASHBOARD_DATA, else the tuned experiment, else the baseline."""
    if os.environ.get("ESOL_DASHBOARD_DATA"):
        return Path(os.environ["ESOL_DASHBOARD_DATA"])
    for experiment in ("final", "tuning", "baseline"):
        folder = RESULTS / experiment / "dashboard-data"
        if (folder / "manifest.json").exists():
            return folder
    raise FileNotFoundError("No dashboard data found. Run `python -m esol.export <experiment>`.")


def show_test() -> bool:
    """Test scores stay hidden unless ESOL_SHOW_TEST=1: the course selects the shared model on validation data,
    so test is only shown on purpose (e.g. locally, after that choice)."""
    return os.environ.get("ESOL_SHOW_TEST") == "1"


@st.cache_data(show_spinner=False)
def load_bundle(folder: str, with_test: bool = False) -> dict:
    """with_test=False drops every test row at load time, so no view (not even 'All molecules') can show it."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    molecules = pd.read_csv(folder / "molecules.csv")
    predictions = pd.read_csv(folder / "predictions.csv")
    runs = pd.read_csv(folder / "runs.csv")
    if not with_test:
        manifest["partitions"] = [p for p in manifest["partitions"] if p != "test"]
        predictions = predictions[predictions.partition != "test"].reset_index(drop=True)
        runs = runs[runs.partition != "test"].reset_index(drop=True)
    predictions["abs_error"] = predictions["error"].abs()
    history = pd.read_csv(folder / "history.csv") if (folder / "history.csv").exists() else None
    # Every run of every setting tried in the experiment (results/<experiment>/runs.csv, next to the bundle),
    # if present: one row per model, setting, split type and seed, with validation scores.
    leaderboard = folder.parent / "runs.csv"
    settings = None
    if leaderboard.exists():
        settings = pd.read_csv(leaderboard)
        settings = settings[settings.config_id != "-"].reset_index(drop=True)
    return {"manifest": manifest, "molecules": molecules, "predictions": predictions, "runs": runs,
            "history": history, "settings": settings}


def characteristic_bins(values: pd.Series, kind: str) -> pd.Series:
    """Readable groups: quartiles for continuous values, small counts as-is with an open top group."""
    if kind == "count":
        top = 3 if values.max() > 3 else int(values.max())
        labels = values.clip(upper=top).astype(int).astype(str)
        labels[values >= top] = f"{top}+" if values.max() > top else str(top)
        order = [str(v) for v in range(top)] + [f"{top}+" if values.max() > top else str(top)]
        return pd.Categorical(labels, categories=order, ordered=True)
    quartiles = pd.qcut(values, 4, duplicates="drop")
    decimals = 2 if values.max() <= 1 else (1 if values.max() <= 20 else 0)
    edges = [values.min()] + [iv.right for iv in quartiles.cat.categories[:-1]] + [values.max()]
    labels = [f"{low:.{decimals}f} – {high:.{decimals}f}" for low, high in zip(edges[:-1], edges[1:])]
    return quartiles.cat.rename_categories(labels)


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else float("nan")
