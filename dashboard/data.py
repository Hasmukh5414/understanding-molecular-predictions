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
FAMILIES = ["Familiarity", "Composition", "Polarity", "Size"]
SHORT_NAMES = {"nearest_train_similarity": "Similarity to training", "functional_groups": "Functional groups",
               "halogens": "Halogens", "logp": "logP", "polar_surface_area": "Polar surface area",
               "hbond_donors": "H-bond donors", "aromatic_fraction": "Aromatic proportion",
               "molecular_weight": "Molecular weight", "heavy_atoms": "Heavy atoms", "rings": "Rings",
               "rotatable_bonds": "Rotatable bonds"}
# What each functional-group flag means (shown on hover). A molecule can have several.
FUNCTIONAL_GROUPS = {
    "hydroxyl": "–OH on carbon (alcohols, phenols)", "carboxylic acid": "–C(=O)OH",
    "ester": "–C(=O)O–C", "ketone or aldehyde": "C=O between carbons or at a chain end",
    "ether": "C–O–C", "amine": "nitrogen bonded to H or C (not an amide)", "amide": "–C(=O)N–",
    "nitro": "–NO₂", "nitrile": "–C≡N", "halogen": "F, Cl, Br or I", "sulfur": "any sulfur atom",
    "phosphorus": "any phosphorus atom (mostly organophosphate pesticides)", "aromatic ring": "benzene-like ring",
}
MEASUREMENT_NOISE = 0.6  # typical experimental uncertainty of aqueous solubility, log S units (0.5-0.7)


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


def characteristic_bins(values: pd.Series, kind: str, q: int = 4) -> pd.Series:
    """Readable groups: q quantile groups for continuous values, small counts as-is with an open top group."""
    if kind == "count":
        top = 3 if values.max() > 3 else int(values.max())
        labels = values.clip(upper=top).astype(int).astype(str)
        labels[values >= top] = f"{top}+" if values.max() > top else str(top)
        order = [str(v) for v in range(top)] + [f"{top}+" if values.max() > top else str(top)]
        return pd.Categorical(labels, categories=order, ordered=True)
    quartiles = pd.qcut(values, q, duplicates="drop")
    decimals = 2 if values.max() <= 1 else (1 if values.max() <= 20 else 0)
    edges = [values.min()] + [iv.right for iv in quartiles.cat.categories[:-1]] + [values.max()]
    labels = [f"{low:.{decimals}f} – {high:.{decimals}f}" for low, high in zip(edges[:-1], edges[1:])]
    return quartiles.cat.rename_categories(labels)


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else float("nan")


def rmse_interval(errors, resamples: int = 400, seed: int = 0) -> tuple[float, float]:
    """90% bootstrap interval of the RMSE: how much it could move with a different sample of molecules."""
    values = np.asarray(errors, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    picks = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    low, high = np.percentile(np.sqrt(np.mean(values[picks] ** 2, axis=1)), [5, 95])
    return float(low), float(high)
