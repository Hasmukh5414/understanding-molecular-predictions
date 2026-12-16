"""Figures for the Task 2 report, drawn from the result files only (no model runs).

Usage:  python -m explain.figures

Writes figures/task2/*.png:
  performance.png         shared model on the test set: predicted vs measured, error vs measured, error vs
                          similarity to the training set
  fidelity_curves.png     mean Fidelity+ / Fidelity- of the explanation vs random atoms over explanation size,
                          for zero and delete masking (test set)
  fidelity_scores.png     per-molecule necessity / sufficiency scores (share of random sets beaten), both maskings
  accuracy_vs_quality.png explanation quality against absolute error, and scores per accuracy group
  stability.png           agreement between the 5 seeds, against the chance level
  features_bonds.png      feature-mask groups per atom type and bond-mask values per bond type
  examples.png            the selected example molecules: atoms coloured by signed importance
  atom_vs_bond_mask.png   one molecule explained with the atom mask, and with an atom + bond mask
  characteristics.png     Spearman correlation of the error and of each explanation score with the Task 1
                          molecular characteristics (test set)

Colours: categorical slots blue / orange / aqua; atom colours are a diverging blue-gray-red scale
(blue: the atom raises the predicted log S, red: it lowers it; strength = GNNExplainer importance).
"""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

from explain.shared import ROOT  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "task2"
BLUE, ORANGE, AQUA, GRAY, RED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#ec4647"
TEXT, MUTED, NEUTRAL = "#191919", "#666666", "#efefef"
GROUP_COLOURS = {"accurate": BLUE, "moderate": AQUA, "wrong": ORANGE}
SIGNED = LinearSegmentedColormap.from_list("signed", [RED, NEUTRAL, BLUE])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def _load():
    folder = RESULTS / "gnnexplainer"
    return {
        "molecules": pd.read_csv(RESULTS / "shared_model" / "molecules.csv"),
        "fidelity": pd.read_csv(folder / "fidelity.csv"),
        "summary": pd.read_csv(folder / "fidelity_summary.csv"),
        "stability": pd.read_csv(folder / "stability.csv"),
        "examples": pd.read_csv(folder / "examples.csv"),
        "effects": pd.read_csv(folder / "atom_effects.csv"),
        "features": pd.read_csv(RESULTS / "gnnexplainer_features" / "feature_importance.csv"),
        "bonds": pd.read_csv(RESULTS / "gnnexplainer_bonds" / "bond_importance.csv"),
        "bond_atoms": pd.read_csv(RESULTS / "gnnexplainer_bonds" / "atom_importance.csv"),
    }


def performance(d):
    test = d["molecules"][d["molecules"].partition == "test"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    ax = axes[0]
    low, high = test[["measured_log_s", "predicted_log_s"]].min().min() - 0.5, test[["measured_log_s", "predicted_log_s"]].max().max() + 0.5
    ax.fill_between([low, high], [low - 1, high - 1], [low + 1, high + 1], color=NEUTRAL, zorder=0, label="within 1 log S")
    ax.plot([low, high], [low, high], color=GRAY, lw=1)
    for group, colour in GROUP_COLOURS.items():
        part = test[test.accuracy_group == group]
        ax.scatter(part.measured_log_s, part.predicted_log_s, s=16, color=colour, edgecolor="white", lw=0.5,
                   label=f"{group} ({len(part)})")
    for _, r in test.nlargest(3, "abs_error").iterrows():
        ax.annotate(r.compound_id, (r.measured_log_s, r.predicted_log_s), fontsize=7, color=TEXT,
                    xytext=(4, 2), textcoords="offset points")
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="measured log S", ylabel="predicted log S",
           title="Test set: RMSE 0.93, MAE 0.70")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    ax.axhline(0, color=GRAY, lw=1)
    ax.scatter(test.measured_log_s, test.error, s=14, color=BLUE, edgecolor="white", lw=0.5)
    slope, intercept = np.polyfit(test.measured_log_s, test.error, 1)
    xs = np.array([test.measured_log_s.min(), test.measured_log_s.max()])
    ax.plot(xs, slope * xs + intercept, color=ORANGE, lw=2, label=f"trend (slope {slope:.2f})")
    ax.set(xlabel="measured log S", ylabel="error (predicted − measured)",
           title="Extremes are pulled towards the mean")
    ax.legend(fontsize=7)
    ax = axes[2]
    bins = pd.cut(test.nearest_train_similarity, [0, 0.3, 0.4, 0.5, 1.0])
    groups = [test.abs_error[bins == b] for b in bins.cat.categories]
    ax.boxplot(groups, tick_labels=[f"{b.left:.1f}–{b.right:.1f}\n(n={len(g)})" for b, g in zip(bins.cat.categories, groups)],
               widths=0.5, patch_artist=True, boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE),
               medianprops=dict(color=BLUE, lw=2), whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=GRAY, markeredgecolor="none"))
    ax.set(xlabel="similarity to the closest training molecule", ylabel="absolute error (log S)",
           title="Unfamiliar molecules: more large errors")
    _save(fig, "performance.png")


def fidelity_curves(d):
    f = d["fidelity"][d["fidelity"].partition == "test"]
    flat = set(d["summary"].row_index[d["summary"].flat_explanation])
    f = f[~f.row_index.isin(flat)]
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True)
    for row, masking in enumerate(("zero", "delete")):
        part = f[f.masking == masking].groupby("fraction").mean(numeric_only=True)
        for col, (measure, label, better) in enumerate((("fid_plus", "Fidelity+ (remove the atoms)", "higher is better"),
                                                         ("fid_minus", "Fidelity− (keep only the atoms)", "lower is better"))):
            ax = axes[row, col]
            ax.plot(part.index, part[measure], color=BLUE, lw=2, marker="o", ms=4, label="GNNExplainer atoms")
            ax.plot(part.index, part[f"random_{measure}"], color=GRAY, lw=2, ls="--", label="random atoms, same number")
            ax.set_title(f"{label}\n{masking} masking ({better})", fontsize=9)
            ax.set_ylabel("mean |prediction change| (log S)")
            if row == 1:
                ax.set_xlabel("share of atoms in the explanation")
            if row == 0 and col == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Test molecules (n=112): explanation vs random atom sets", fontsize=10)
    fig.tight_layout()
    _save(fig, "fidelity_curves.png")


def fidelity_scores(d):
    s = d["summary"][(d["summary"].partition == "test") & ~d["summary"].flat_explanation]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (measure, title) in zip(axes, (("plus_beats_random_curve", "necessity (Fidelity+ beats random)"),
                                           ("minus_beats_random_curve", "sufficiency (Fidelity− beats random)"))):
        for i, (masking, colour) in enumerate((("zero", BLUE), ("delete", ORANGE))):
            values = s[s.masking == masking][measure]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=10, color=colour, alpha=0.7, edgecolor="none")
            ax.plot([i - 0.25, i + 0.25], [values.median()] * 2, color=TEXT, lw=2)
            ax.text(i + 0.28, values.median(), f"median {values.median():.2f}\n{(values > 0.5).mean():.0%} above 0.5",
                    fontsize=7, va="center", color=TEXT)
        ax.axhline(0.5, color=GRAY, ls="--", lw=1)
        ax.text(1.55, 0.51, "random level", fontsize=7, color=MUTED)
        ax.set_xticks([0, 1], ["zero masking", "delete masking"])
        ax.set_xlim(-0.5, 1.9)
        ax.set_title(title)
    axes[0].set_ylabel("share of 50 random sets beaten\n(curve average, per molecule)")
    _save(fig, "fidelity_scores.png")


def accuracy_vs_quality(d):
    e = d["examples"][~d["examples"].flat_explanation]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for group, colour in GROUP_COLOURS.items():
        part = e[e.accuracy_group == group]
        ax.scatter(part.abs_error, part.quality, s=18, color=colour, edgecolor="white", lw=0.5, label=group)
    for _, r in e[e.example.str.contains("strong|weak", na=False)].iterrows():
        ax.annotate(r.compound_id, (r.abs_error, r.quality), fontsize=6.5, color=TEXT, xytext=(3, 2),
                    textcoords="offset points")
    ax.axhline(0.5, color=GRAY, ls="--", lw=1)
    for x in (0.5, 1.0):
        ax.axvline(x, color=GRAY, lw=0.8, ls=":")
    rho = e.quality.rank().corr(e.abs_error.rank())
    ax.set(xlabel="absolute prediction error (log S)", ylabel="explanation quality\n(harmonic mean of the two scores)",
           title=f"Quality hardly depends on the error (Spearman {rho:+.2f})")
    ax.legend(fontsize=7, loc="center right")
    ax = axes[1]
    groups = list(GROUP_COLOURS)
    width = 0.36
    for j, (measure, colour, label) in enumerate((("necessity", BLUE, "necessity"), ("sufficiency", ORANGE, "sufficiency"))):
        data = [e[e.accuracy_group == g][measure] for g in groups]
        pos = np.arange(len(groups)) + (j - 0.5) * width
        ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True,
                   boxprops=dict(facecolor=colour, edgecolor=colour, alpha=0.35), medianprops=dict(color=colour, lw=2),
                   whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
                   flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GRAY, markeredgecolor="none"))
        ax.plot([], [], color=colour, lw=6, alpha=0.5, label=label)
    ax.axhline(0.5, color=GRAY, ls="--", lw=1)
    ax.set_xticks(range(len(groups)), [f"{g}\n(n={(e.accuracy_group == g).sum()})" for g in groups])
    ax.set(ylabel="share of random sets beaten", title="Scores per accuracy group (zero masking)")
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, "accuracy_vs_quality.png")


def stability(d):
    s = d["stability"][d["stability"].partition == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].hist(s.rank_agreement, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white")
    axes[0].axvline(s.rank_agreement.median(), color=TEXT, lw=1.5)
    axes[0].text(s.rank_agreement.median() - 0.02, axes[0].get_ylim()[1] * 0.9, f"median {s.rank_agreement.median():.2f}",
                 ha="right", fontsize=7)
    axes[0].set(xlabel="rank agreement between seeds (Spearman, mean of pairs)", ylabel="test molecules",
                title="Seeds rank the atoms alike")
    axes[1].hist(s.top_overlap, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white", label="GNNExplainer seeds")
    chance = s.random_top_overlap.mean()
    axes[1].axvline(chance, color=ORANGE, lw=2, ls="--", label=f"random atom sets (mean {chance:.2f})")
    axes[1].set(xlabel="overlap of the top 30 % atoms between seeds (Jaccard)", ylabel="test molecules",
                title="Same top atoms, far above chance")
    axes[1].legend(fontsize=7, loc="upper left")
    _save(fig, "stability.png")


def features_bonds(d):
    test_rows = set(d["molecules"].row_index[d["molecules"].partition == "test"])
    f = d["features"][d["features"].row_index.isin(test_rows)]
    f = f.groupby(["row_index", "atom_index", "element", "hydrogens"])[["element_mask", "hydrogen_mask"]].mean().reset_index()
    f["type"] = f.element + np.where(f.hydrogens > 0, "–H", "")
    order = [t for t in ["C", "C–H", "N", "N–H", "O", "O–H", "Cl", "F", "S"] if t in set(f.type)]
    stats = f.groupby("type")[["element_mask", "hydrogen_mask"]].mean().loc[order]
    counts = f.type.value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.8, 1]})
    ax = axes[0]
    x = np.arange(len(order))
    ax.bar(x - 0.19, stats.element_mask, 0.36, color=BLUE, label="element flag")
    ax.bar(x + 0.19, stats.hydrogen_mask.fillna(0), 0.36, color=ORANGE, label="hydrogen count")
    ax.set_xticks(x, [f"{t}\n{counts[t]}" for t in order], fontsize=8)
    ax.set_xlabel("atom type (number of test atoms); –H = carries hydrogens")
    ax.set(ylabel="mean feature mask", title="Per-feature masks: element vs attached hydrogens (test atoms)")
    ax.legend(fontsize=7)
    b = d["bonds"][d["bonds"].row_index.isin(test_rows)]
    b = b.groupby(["row_index", "atom_a", "atom_b", "bond_type"]).importance.mean().reset_index()
    kinds = [k for k in ["single", "double", "aromatic", "triple"] if k in set(b.bond_type)]
    ax = axes[1]
    data = [b[b.bond_type == k].importance for k in kinds]
    ax.boxplot(data, tick_labels=[f"{k}\n(n={len(v)})" for k, v in zip(kinds, data)], widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE), medianprops=dict(color=BLUE, lw=2),
               whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
               flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GRAY, markeredgecolor="none"))
    ax.set(ylabel="bond mask (mean over seeds)", title="Bond masks keep most bonds")
    _save(fig, "features_bonds.png")


def _hex(rgb):
    return tuple(float(c) for c in rgb[:3])


def draw(smiles, atom_values=None, bond_values=None, size=(340, 260), signed=True):
    """PNG of a molecule with atoms (and optionally bonds) coloured by value."""
    mol = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    options = drawer.drawOptions()
    options.clearBackground = True
    options.padding = 0.08
    options.useBWAtomPalette()
    atoms, atom_colours, radii, bonds, bond_colours = [], {}, {}, [], {}
    if atom_values is not None:
        for i, v in enumerate(atom_values):
            colour = SIGNED((v + 1) / 2) if signed else LinearSegmentedColormap.from_list("s", [NEUTRAL, BLUE])(v)
            atoms.append(i)
            atom_colours[i] = _hex(colour)
            radii[i] = 0.3 + 0.25 * abs(v)
    if bond_values is not None:
        ramp = LinearSegmentedColormap.from_list("b", [NEUTRAL, BLUE])
        for (a, b), v in bond_values.items():
            bond = mol.GetBondBetweenAtoms(int(a), int(b))
            bonds.append(bond.GetIdx())
            bond_colours[bond.GetIdx()] = _hex(ramp(v))
    drawer.DrawMolecule(mol, highlightAtoms=atoms, highlightAtomColors=atom_colours, highlightAtomRadii=radii,
                        highlightBonds=bonds, highlightBondColors=bond_colours)
    drawer.FinishDrawing()
    return plt.imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def examples(d):
    e = d["examples"][d["examples"].example.notna()].copy()
    order = ["strong, accurate", "strong, wrong", "weak, accurate", "weak, wrong", "least stable",
             "zero vs delete disagree", "flat explanation"]
    e["order"] = e.example.map({k: i for i, k in enumerate(order)})
    e = e.sort_values(["order", "quality"], ascending=[True, False])
    effects = d["effects"]
    cols = 4
    rows = int(np.ceil(len(e) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.05))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, e.iterrows()):
        values = effects[effects.row_index == r.row_index].sort_values("atom_index").signed_importance.to_numpy()
        ax.imshow(draw(r.smiles, values))
        ax.set_title(f"{r.example}\n{r.compound_id}", fontsize=8.5, color=TEXT)
        ax.text(0.5, -0.04, f"measured {r.measured_log_s:.2f}, predicted {r.predicted_log_s:.2f} (error {r.error:+.2f})\n"
                f"necessity {r.necessity:.2f} · sufficiency {r.sufficiency:.2f} · seeds {r.rank_agreement:.2f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.8, color=MUTED)
    bar = fig.add_axes([0.3, -0.02, 0.4, 0.012])
    gradient = np.linspace(-1, 1, 256)[None, :]
    bar.imshow(gradient, aspect="auto", cmap=SIGNED)
    bar.set_xticks([0, 128, 255], ["important, lowers\npredicted log S", "not important", "important, raises\npredicted log S"],
                   fontsize=7)
    bar.set_yticks([])
    fig.suptitle("Selected test molecules (atom colour = GNNExplainer importance, sign from single-atom masking)",
                 fontsize=10, y=0.995)
    fig.subplots_adjust(hspace=0.55, wspace=0.05, top=0.93, bottom=0.04)
    _save(fig, "examples.png")


def atom_vs_bond_mask(d, row_index=None):
    e = d["examples"]
    row = e[e.example == "zero vs delete disagree"].iloc[0] if row_index is None else e[e.row_index == row_index].iloc[0]
    main = d["effects"][d["effects"].row_index == row.row_index].sort_values("atom_index")
    bond_atoms = (d["bond_atoms"][d["bond_atoms"].row_index == row.row_index]
                  .groupby("atom_index").importance.mean().sort_index().to_numpy())
    bonds = (d["bonds"][d["bonds"].row_index == row.row_index].groupby(["atom_a", "atom_b"]).importance.mean().to_dict())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panels = [(draw(row.smiles, main.importance.to_numpy(), signed=False), "atom mask only (main setting)"),
              (draw(row.smiles, bond_atoms, signed=False), "atom mask, when a bond mask is added"),
              (draw(row.smiles, bond_values=bonds), "bond mask")]
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{row.compound_id}: darker blue = higher mask value", fontsize=10)
    _save(fig, "atom_vs_bond_mask.png")


def characteristics(d):
    from dashboard.data import SHORT_NAMES
    c = pd.read_csv(RESULTS / "gnnexplainer" / "characteristics.csv")
    c = c[c.group == "all"].set_index("characteristic")
    columns = {"spearman_abs_error": "absolute\nerror", "spearman_necessity": "necessity",
               "spearman_sufficiency": "sufficiency", "spearman_quality": "quality",
               "spearman_rank_agreement": "seed\nagreement", "spearman_quality_delete": "quality\n(delete)"}
    values = c[list(columns)].to_numpy()
    names = [SHORT_NAMES.get(i, "Measured log S") for i in c.index]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    image = ax.imshow(values, cmap=LinearSegmentedColormap.from_list("d", [RED, NEUTRAL, BLUE]), vmin=-0.5, vmax=0.5,
                      aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                    color=TEXT if abs(values[i, j]) < 0.35 else "white")
    ax.set_xticks(range(len(columns)), list(columns.values()), fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.axvline(0.5, color="white", lw=3)
    ax.axvline(4.5, color="white", lw=3)
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Spearman correlation with the characteristic", fontsize=8)
    bar.outline.set_visible(False)
    ax.set_title("Test molecules: what goes with larger errors and with better explanations\n"
                 "(zero masking unless marked; |r| > 0.19 is significant at 5 % for n = 112)", fontsize=9)
    _save(fig, "characteristics.png")


def run():
    d = _load()
    for make in (performance, fidelity_curves, fidelity_scores, accuracy_vs_quality, stability, features_bonds,
                 examples, atom_vs_bond_mask, characteristics):
        make(d)
    print("written:", OUT)


if __name__ == "__main__":
    run()
