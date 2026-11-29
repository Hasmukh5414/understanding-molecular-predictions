"""Load the exported model bundle. The dashboard only reads files; it never trains."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).resolve().parents[1]
TRAINING_RESULTS = FOLDER.parent / "esol-gnn" / "results"

MODEL_LABELS = {"gcn": "GCN", "graphsage": "GraphSAGE", "gat": "GAT", "gatv2": "GATv2",
                "gine": "GINE", "attentivefp": "AttentiveFP", "dmpnn": "D-MPNN"}
PARTITION_LABELS = {"test": "Test", "validation": "Validation", "train": "Training"}

# Characteristics offered in the "error by characteristic" chart: column -> (label, kind).
# logP, molecular weight, aromatic proportion and rotatable bonds are the four ESOL-equation terms.
# "groups" = functional groups; a molecule can belong to several (fg_<name> columns).
CHARACTERISTICS = {
    "nearest_train_similarity": ("Similarity to closest training molecule", "quantile"),
    "functional_groups": ("Functional groups", "groups"),
    "logp": ("logP (lipophilicity)", "quantile"),
    "molecular_weight": ("Molecular weight (g/mol)", "quantile"),
    "aromatic_fraction": ("Aromatic proportion (share of heavy atoms)", "quantile"),
    "polar_surface_area": ("Polar surface area (Å²)", "quantile"),
    "heavy_atoms": ("Heavy atoms", "quantile"),
    "rings": ("Rings", "count"),
    "rotatable_bonds": ("Rotatable bonds", "count"),
    "hbond_donors": ("H-bond donors", "count"),
    "halogens": ("Halogen atoms", "count"),
}
MEASUREMENT_NOISE = 0.6  # typical experimental uncertainty of aqueous solubility, log S units (0.5-0.7)
SOLUBILITY_BANDS = [(-np.inf, -6), (-6, -4), (-4, -2), (-2, 0), (0, np.inf)]


def data_folder() -> Path:
    """Bundle folder: $ESOL_DASHBOARD_DATA, else the tuned experiment, else the baseline."""
    if os.environ.get("ESOL_DASHBOARD_DATA"):
        return Path(os.environ["ESOL_DASHBOARD_DATA"])
    for experiment in ("final", "tuning", "baseline"):
        folder = TRAINING_RESULTS / experiment / "dashboard"
        if (folder / "manifest.json").exists():
            return folder
    raise FileNotFoundError("No dashboard bundle found. Run `python -m esol.export <experiment>` in esol-gnn.")


@st.cache_data(show_spinner=False)
def load_bundle(folder: str) -> dict:
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    molecules = pd.read_csv(folder / "molecules.csv")
    predictions = pd.read_csv(folder / "predictions.csv")
    predictions["abs_error"] = predictions["error"].abs()
    runs = pd.read_csv(folder / "runs.csv")
    return {"manifest": manifest, "molecules": molecules, "predictions": predictions, "runs": runs}


def band_label(low: float, high: float) -> str:
    if np.isinf(low):
        return f"< {high:g}"
    if np.isinf(high):
        return f"> {low:g}"
    return f"{low:g} to {high:g}"


def solubility_bands(values: pd.Series) -> pd.Series:
    edges = [low for low, _ in SOLUBILITY_BANDS] + [np.inf]
    labels = [band_label(low, high) for low, high in SOLUBILITY_BANDS]
    return pd.cut(values, edges, labels=labels, right=False)


def characteristic_bins(values: pd.Series, kind: str) -> pd.Series:
    """Readable groups: quartiles for continuous values, small counts as-is with an open top group."""
    if kind == "count":
        top = 3 if values.max() > 3 else int(values.max())
        labels = values.clip(upper=top).astype(int).astype(str)
        labels[values >= top] = f"{top}+" if values.max() > top else str(top)
        order = [str(v) for v in range(top)] + [f"{top}+" if values.max() > top else str(top)]
        return pd.Categorical(labels, categories=order, ordered=True)
    quartiles = pd.qcut(values, 4, duplicates="drop")
    labels = [f"{iv.left:.2f} – {iv.right:.2f}" if values.max() <= 1
              else f"{iv.left:.0f} – {iv.right:.0f}" for iv in quartiles.cat.categories]
    return quartiles.cat.rename_categories(labels)


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else float("nan")
