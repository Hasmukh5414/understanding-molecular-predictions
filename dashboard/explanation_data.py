"""Data for the Explanations page (Task 2): GNNExplainer on the shared model, read from results/ (CSV only, so
the page runs without PyTorch, e.g. on Streamlit Community Cloud).

Scores per molecule and masking (definitions as in explain/examples.py):
  necessity    share of 50 equal-size random atom sets that the explanation beats on Fidelity+ (curve average)
  sufficiency  the same for Fidelity-
  quality      harmonic mean of the two (high only if both are high); 0.5 = random level
  agreement    mean Spearman correlation of the atom importances between the 5 seeds (stability)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
MAIN = RESULTS / "gnnexplainer"
MASKINGS = {"zero": "Zeroed", "delete": "Deleted"}
SCORES = {"quality": "Quality", "necessity": "Necessity", "sufficiency": "Sufficiency", "agreement": "Seed agreement"}
SCORE_HELP = {
    "quality": "Harmonic mean of necessity and sufficiency: high only when the explanation is both. 0.5 = random.",
    "necessity": "Removing the explanation's atoms changes the prediction more than removing random atoms "
                 "(share of 50 random sets beaten, averaged over 10–90 % of the atoms). 0.5 = random.",
    "sufficiency": "Keeping only the explanation's atoms preserves the prediction better than keeping random atoms "
                   "(share of random sets beaten). 0.5 = random.",
    "agreement": "Mean rank correlation of the atom importances between the 5 GNNExplainer seeds (1 = same order).",
}
ACCURACY = {"accurate": "accurate (≤ 0.5)", "moderate": "moderate", "wrong": "wrong (> 1.0)"}
MODEL_NAMES = {"attentivefp": "AttentiveFP", "dmpnn": "D-MPNN", "gine": "GINE", "gat": "GAT", "gatv2": "GATv2",
               "graphsage": "GraphSAGE", "gcn": "GCN"}


def harmonic(a: pd.Series, b: pd.Series) -> pd.Series:
    return (2 * a * b / (a + b)).where((a + b) > 0, 0.0)


@st.cache_data(show_spinner=False)
def load_explanations() -> dict:
    molecules = pd.read_csv(RESULTS / "shared_model" / "molecules.csv")
    summary = pd.read_csv(MAIN / "fidelity_summary.csv")
    stability = pd.read_csv(MAIN / "stability.csv").set_index("row_index")
    table = molecules.set_index("row_index")
    for masking in MASKINGS:
        part = summary[summary.masking == masking].set_index("row_index")
        table[f"necessity_{masking}"] = part.plus_beats_random_curve
        table[f"sufficiency_{masking}"] = part.minus_beats_random_curve
        table[f"quality_{masking}"] = harmonic(part.plus_beats_random_curve, part.minus_beats_random_curve)
        table[f"robust_sufficiency_{masking}"] = part.robust_fid_minus_curve < part.random_robust_fid_minus_curve
        table["flat_explanation"] = part.flat_explanation
    table["agreement"] = stability.rank_agreement
    table["top_overlap"] = stability.top_overlap
    table["random_top_overlap"] = stability.random_top_overlap
    table["needed_share"] = stability.needed_share
    examples = pd.read_csv(MAIN / "examples.csv")[["row_index", "example"]].set_index("row_index").example
    table["example"] = examples
    table["compound_id"] = table.compound_id.str.strip()
    table = table.reset_index()
    table["row_key"] = table.row_index.astype(str)

    effects = pd.read_csv(MAIN / "atom_effects.csv")
    seeds = pd.read_csv(MAIN / "atom_importance.csv")
    curves = pd.read_csv(MAIN / "fidelity.csv")
    features = (pd.read_csv(RESULTS / "gnnexplainer_features" / "feature_importance.csv")
                .groupby(["row_index", "atom_index", "element", "hydrogens", "charge"])
                [["element_mask", "hydrogen_mask", "charge_mask"]].mean().reset_index())
    bonds = (pd.read_csv(RESULTS / "gnnexplainer_bonds" / "bond_importance.csv")
             .groupby(["row_index", "atom_a", "atom_b", "elements", "bond_type"]).importance.mean().reset_index())
    bond_atoms = (pd.read_csv(RESULTS / "gnnexplainer_bonds" / "atom_importance.csv")
                  .groupby(["row_index", "atom_index"]).importance.mean().reset_index())
    feature_atoms = (pd.read_csv(RESULTS / "gnnexplainer_features" / "atom_importance.csv")
                     .groupby(["row_index", "atom_index"]).importance.mean().reset_index())
    # feature masks -> atom score (mean over the atom's non-zero features): same atom order as the main atom mask?
    pair = effects[["row_index", "atom_index", "importance"]].merge(feature_atoms, on=["row_index", "atom_index"],
                                                                     suffixes=("_atom", "_feature"))
    ranks = pair.groupby("row_index")[["importance_atom", "importance_feature"]].rank()
    pair = pair.assign(a=ranks.importance_atom, f=ranks.importance_feature)
    table["feature_vs_atom"] = table.row_index.map(pair.groupby("row_index").apply(
        lambda g: g.a.corr(g.f) if len(g) > 2 else np.nan, include_groups=False))
    model_columns = [c for c in molecules if c.startswith("pred_")]
    return {"table": table, "effects": effects, "seeds": seeds, "curves": curves, "features": features,
            "bonds": bonds, "bond_atoms": bond_atoms, "feature_atoms": feature_atoms,
            "model_columns": model_columns, "settings": load_settings_check()}


SETTING_NAMES = {"ours_1000": "Atom mask, 1000 epochs (ours)", "feature_mask_1000": "Feature mask, 1000 epochs",
                 "bond_mask_1000": "Atom + bond mask, 1000 epochs", "short_200": "Atom mask, 200 epochs",
                 "pyg_default_100": "Atom mask, 100 epochs (PyG default)", "bond_mask_200": "Atom + bond mask, 200 epochs"}


def load_settings_check() -> pd.DataFrame:
    """The 100-molecule settings check (explain/settings_check.py) as in the README: medians of the prediction
    change under the soft mask and of the seed agreement, mean fidelity scores. One row per GNNExplainer variant, in the order of SETTING_NAMES."""
    check = pd.read_csv(MAIN / "settings_check.csv").groupby("variant")
    medians = check[["plus_beats_random_zero", "minus_beats_random_zero"]].mean()
    medians.insert(0, "mask_change", check.mask_change.median())
    medians["rank_agreement"] = check.rank_agreement.median()
    medians = medians.reindex([v for v in SETTING_NAMES if v in medians.index])
    medians.index = [SETTING_NAMES[v] for v in medians.index]
    return medians


def score_column(score: str, masking: str) -> str:
    return "agreement" if score == "agreement" else f"{score}_{masking}"


def spearman(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 3:
        return float("nan")
    return float(a.rank().corr(b.rank()))


def share_above(values: pd.Series, level: float = 0.5) -> float:
    values = values.dropna()
    return float((values > level).mean()) if len(values) else float("nan")


def curve_summary(curves: pd.DataFrame) -> pd.DataFrame:
    """Mean Fidelity+/- of explanation and random sets per explanation size, with the interquartile range of the
    explanation's values across molecules."""
    grouped = curves.groupby("fraction")
    out = grouped[["fid_plus", "fid_minus", "random_fid_plus", "random_fid_minus"]].mean()
    for column in ("fid_plus", "fid_minus"):
        out[f"{column}_q1"] = grouped[column].quantile(0.25)
        out[f"{column}_q3"] = grouped[column].quantile(0.75)
    return out.reset_index()


def atom_labels(effects: pd.DataFrame) -> list[str]:
    return [f"{e}{i + 1}" for e, i in zip(effects.element, effects.atom_index)]


def rank_text(values: pd.Series, value: float) -> str:
    """'top 12 %' style position of a value among the shown molecules (higher = better)."""
    values = values.dropna()
    if not len(values) or np.isnan(value):
        return ""
    share = float((values > value).mean())
    return f"top {max(1, round(share * 100))} %" if share < 0.5 else f"bottom {max(1, round((1 - share) * 100))} %"
