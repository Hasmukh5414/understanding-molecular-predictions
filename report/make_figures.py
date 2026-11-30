"""Build every number, table and generated figure of the Task 1 report from results/ only.

Usage (from the repository root):  python report/make_figures.py
Writes report/generated/*.tex (tables, number macros) and report/figures/*.pdf|png.
Dashboard screenshots are captured separately by report/tools/capture_dashboard.py.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BUNDLE = RESULTS / "tuning" / "dashboard-data"
OUT_TEX = ROOT / "report" / "generated"
OUT_FIG = ROOT / "report" / "figures"

LABELS = {"gcn": "GCN", "graphsage": "GraphSAGE", "gat": "GAT", "gatv2": "GATv2", "gine": "GINE",
          "attentivefp": "AttentiveFP", "dmpnn": "D-MPNN"}
BLUE, GREY, INK = "#257de0", "#9c9c9c", "#191919"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": INK, "xtick.color": "#444444",
                     "ytick.color": "#444444", "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def best_configs(summary: pd.DataFrame) -> pd.DataFrame:
    models = summary[summary.model.isin(LABELS)]
    if "mean_validation_rmse" not in models:
        models = models.assign(mean_validation_rmse=(models.random_validation_rmse_mean
                                                     + models.scaffold_validation_rmse_mean) / 2)
    return models.sort_values("mean_validation_rmse").groupby("model").head(1).set_index("model")


def main() -> None:
    OUT_TEX.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    baseline = pd.read_csv(RESULTS / "baseline" / "summary.csv")
    tuning = pd.read_csv(RESULTS / "tuning" / "summary.csv")
    tuned, base = best_configs(tuning), best_configs(baseline)
    refs = tuning[tuning.model.isin(["esol_equation", "train_mean"])].set_index("model")
    order = tuned.sort_values("mean_validation_rmse").index.tolist()
    macros = {}

    # ---------- table: final validation results, identical columns for every model ----------
    runs = pd.read_csv(BUNDLE / "runs.csv")
    epochs = runs[runs.partition == "validation"].groupby("model").best_epoch.agg(["min", "max"])
    lines = []
    for name in order + ["esol_equation", "train_mean"]:
        row = tuned.loc[name] if name in tuned.index else refs.loc[name]
        label = {**LABELS, "esol_equation": "ESOL equation", "train_mean": "Training mean"}[name]
        cells = [label]
        for split in ("random", "scaffold"):
            train = row[f"{split}_train_rmse_mean"]
            cells += [f"{train:.2f}" if name in LABELS else "--",
                      f"{row[f'{split}_validation_rmse_mean']:.3f} $\\pm$ {row[f'{split}_validation_rmse_sd']:.3f}",
                      f"{row[f'{split}_validation_mae_mean']:.3f} $\\pm$ {row[f'{split}_validation_mae_sd']:.3f}"]
        cells.append(f"{int(epochs.loc[name, 'min'])}--{int(epochs.loc[name, 'max'])}" if name in LABELS else "--")
        if name == "esol_equation":
            lines.append("\\midrule")
        lines.append(" & ".join(cells) + " \\\\")
    (OUT_TEX / "table_results.tex").write_text("\n".join(lines) + "\n")

    # ---------- table: chosen settings ----------
    manifest = json.loads((BUNDLE / "manifest.json").read_text())["models"]
    params_count = runs.groupby("model").parameter_count.first()
    lines = []
    for name in order:
        p = manifest[name]["params"]
        extra = {"attentivefp": f"{p.get('num_timesteps')} steps", "gat": f"{p.get('heads')} heads",
                 "gatv2": f"{p.get('heads')} heads"}.get(name, "")
        readout = "attention" if name == "attentivefp" else p.get("pooling", "")
        lines.append(" & ".join([LABELS[name], str(p["num_layers"]), str(p["hidden"]), f"{p['dropout']:g}",
                                 f"{p['lr']:g}", str(p["batch_size"]), f"{p['weight_decay']:g}", readout, extra,
                                 f"{params_count[name] / 1000:.0f}k"]) + " \\\\")
    (OUT_TEX / "table_settings.tex").write_text("\n".join(lines) + "\n")

    # ---------- figure: baseline vs tuned ----------
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.15), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, split in zip(axes, ("random", "scaffold")):
        ax.axvline(refs.loc["esol_equation", f"{split}_validation_rmse_mean"], color=GREY, ls="--", lw=1)
        ax.text(refs.loc["esol_equation", f"{split}_validation_rmse_mean"] + 0.008, (len(order) - 1) / 2, "ESOL equation",
                rotation=90, ha="left", va="center", fontsize=6.8, color="#666666")
        for i, name in zip(y, order):
            b, t = base.loc[name, f"{split}_validation_rmse_mean"], tuned.loc[name, f"{split}_validation_rmse_mean"]
            ax.plot([b, t], [i, i], color=GREY, lw=1, zorder=1)
            ax.scatter(b, i, s=22, facecolor="white", edgecolor=GREY, lw=1.2, zorder=2,
                       label="default settings" if i == y[0] else None)
            ax.errorbar(t, i, xerr=tuned.loc[name, f"{split}_validation_rmse_sd"], fmt="o", ms=4.5, color=BLUE,
                        ecolor="#9dc8f7", elinewidth=1.2, capsize=0, zorder=3,
                        label="tuned (mean $\\pm$ sd, 3 seeds)" if i == y[0] else None)
        ax.set_title(f"{split.capitalize()} split", fontsize=8.5)
        ax.set_xlabel("Validation RMSE (log S)")
        ax.set_xlim(0.5, 0.97)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    axes[0].set_yticks(y, [LABELS[n] for n in order])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.92))
    fig.savefig(OUT_FIG / "baseline_vs_tuned.pdf")
    plt.close(fig)

    # ---------- figure: what tuning showed (pooling, robustness) ----------
    configs = tuning[tuning.model.isin(LABELS)].copy()
    configs = pd.concat([configs.reset_index(drop=True),
                         pd.json_normalize(configs.params.map(json.loads))], axis=1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.25), gridspec_kw={"width_ratios": [1, 1.25]})
    pools = ["max", "attention", "mean", "sum"]
    pooled = configs.dropna(subset=["pooling"]).groupby(["model", "pooling"]).mean_validation_rmse.median().unstack()
    for name, row in pooled[pools].iterrows():
        left.plot(range(4), row.values, color=GREY, lw=0.9, marker="o", ms=2.5, alpha=0.8)
    left.plot([], [], color=GREY, lw=0.9, marker="o", ms=2.5, label="one model")
    left.plot(range(4), pooled[pools].median().values, color=BLUE, lw=2.2, marker="o", ms=4, label="median of models")
    left.set_xticks(range(4), pools)
    left.set_xlim(-0.2, 3.2)
    left.set_xlabel("Readout (pooling)")
    left.set_ylabel("Median validation RMSE\nover sampled settings")
    left.set_title("(a) Pooling choice, six models", fontsize=8.5)
    left.legend(fontsize=6.8, frameon=False, loc="upper right")
    left.grid(axis="y", color="#e6e6e6", lw=0.6)
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        values = configs[configs.model == name].mean_validation_rmse
        right.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=6, color=GREY, alpha=0.7, lw=0)
        right.scatter(i, values.min(), s=26, color=BLUE, zorder=3, label="selected setting" if i == 0 else None)
        right.plot([i - 0.28, i + 0.28], [values.median()] * 2, color=INK, lw=1, label="median" if i == 0 else None)
    right.set_xticks(range(len(order)), [LABELS[n] for n in order], rotation=25, ha="right")
    right.set_ylabel("Mean validation RMSE\n(6 runs per setting)")
    right.set_title("(b) All 30 settings per model", fontsize=8.5)
    right.legend(fontsize=6.8, frameon=False, loc="upper left")
    right.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_FIG / "tuning_findings.pdf")
    plt.close(fig)
    spread = configs.groupby("model").mean_validation_rmse.agg(["min", "median", "max"])
    pool_median = pooled[pools].median()

    # ---------- predictions of the selected model, analysed per split type ----------
    predictions = pd.read_csv(BUNDLE / "predictions.csv")
    molecules = pd.read_csv(BUNDLE / "molecules.csv").set_index("record_id")
    names = molecules.compound_id.str.strip()
    best = order[0]
    mine = predictions[predictions.model == best].copy()
    # how well a molecule is fitted when it is a training molecule (mean signed error over those runs)
    trained_error = mine[mine.partition == "train"].groupby("record_id").error.mean()
    validation = predictions[predictions.partition == "validation"]
    chosen = validation[validation.model == best].copy()
    chosen["abs_error"] = chosen.error.abs()
    chosen["esol_error"] = chosen.record_id.map(molecules.esol_prediction) - chosen.measured_log_s
    chosen["trained_error"] = chosen.record_id.map(trained_error)
    model_in_band = chosen.abs_error <= 0.5
    equation_in_band = chosen.esol_error.abs() <= 0.5
    agreement = pd.DataFrame({
        "Both": model_in_band & equation_in_band,
        "AttentiveFP only": model_in_band & ~equation_in_band,
        "ESOL equation only": ~model_in_band & equation_in_band,
        "Neither": ~model_in_band & ~equation_in_band,
    })
    shares = agreement.groupby(chosen.split_type).mean().loc[["random", "scaffold"]] * 100
    fig, ax = plt.subplots(figsize=(6.9, 1.32))
    left = np.zeros(len(shares))
    for (label, values), color, ink in zip(shares.items(),
                                           ("#377982", BLUE, "#c8884b", "#dce0e4"),
                                           ("white", "white", INK, INK)):
        ax.barh(["Random", "Scaffold"], values, left=left, height=0.55, color=color, label=label)
        for y, (start, share) in enumerate(zip(left, values)):
            ax.text(start + share / 2, y, f"{share:.0f}%", ha="center", va="center", color=ink)
        left += values.to_numpy()
    ax.set(xlim=(0, 100), xticks=[], ylim=(1.55, -0.55))
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False)
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT_FIG / "equation_agreement.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    wide = validation.pivot_table(index=["split_type", "seed", "record_id"], columns="model", values="error")
    chosen = chosen.merge((wide.abs() > 1).sum(axis=1).rename("models_off").reset_index(),
                          on=["split_type", "seed", "record_id"])
    data = molecules
    for column in ("heavy_atoms", "rings", "polar_surface_area", "logp"):
        chosen[column] = chosen.record_id.map(data[column])
    duplicate = data.groupby("canonical_smiles").measured_log_s.agg(["min", "max", "count"])
    duplicate = duplicate[duplicate["count"] > 1]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.85), sharex=True, sharey=True)
    edges = np.arange(np.floor(chosen.measured_log_s.min()), np.ceil(chosen.measured_log_s.max()) + 1)
    for ax, split in zip(axes, ("random", "scaffold")):
        part = chosen[chosen.split_type == split]
        groups = part.groupby(pd.cut(part.measured_log_s, edges), observed=True).error.agg(["mean", "size"])
        shown = groups[groups["size"] >= 10]
        ax.axhspan(-0.6, 0.6, color="#eceef0", zorder=0)
        ax.axhline(0, color="#666666", lw=0.7)
        ax.scatter(part.measured_log_s, part.error, s=8, alpha=0.34, color=BLUE, linewidths=0)
        ax.plot([interval.mid for interval in shown.index], shown["mean"], color="#207378", lw=1.3,
                marker="o", ms=2.5)
        ax.set(title=f"{split.capitalize()} validation", xlabel="Measured log S")
    axes[0].set_ylabel("Predicted − measured log S")
    fig.tight_layout(pad=0.5, w_pad=1.4)
    fig.savefig(OUT_FIG / "validation_residuals.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # Fixed groups (quartiles over both split types), so that random and scaffold rows are comparable.
    heavy_bins = pd.qcut(chosen.heavy_atoms, 4)
    sim_bins = pd.qcut(chosen.nearest_train_similarity, 4)
    aromatic = chosen.record_id.map(data.aromatic_fraction)
    aromatic_bins = pd.cut(aromatic, [-0.001, 0, 0.27, 0.63, 1])
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05), sharey=True)
    for ax, (label, bins) in zip(axes, (("Heavy atoms", heavy_bins),
                                        ("Similarity to training", sim_bins),
                                        ("Aromatic fraction", aromatic_bins))):
        for split, color, style, marker in (("random", BLUE, "-", "o"), ("scaffold", "#a75215", "--", "s")):
            errors = chosen.loc[chosen.split_type == split, "error"]
            scores = errors.groupby(bins, observed=False).agg(rmse)
            ax.plot(range(1, len(scores) + 1), scores.values, color=color, ls=style, marker=marker,
                    ms=4, label=split.capitalize())
        ax.set_title(label)
        ax.set_xticks(range(1, 5))
        ax.set_xlabel("Group (low to high)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("Validation RMSE (log S)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT_FIG / "characteristics_by_split.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    rows = [("All validation predictions", pd.Series(True, index=chosen.index)),
            ("Measured $\\log S < -6$", chosen.measured_log_s < -6),
            ("Measured $\\log S > 0$", chosen.measured_log_s > 0),
            (f"Heavy atoms {int(heavy_bins.cat.categories[0].left) + 1}--{int(heavy_bins.cat.categories[0].right)}",
             heavy_bins == heavy_bins.cat.categories[0]),
            (f"Heavy atoms {int(heavy_bins.cat.categories[-1].left) + 1}--{int(heavy_bins.cat.categories[-1].right)}",
             heavy_bins == heavy_bins.cat.categories[-1]),
            ("No ring", chosen.rings == 0), ("Three or more rings", chosen.rings >= 3),
            (f"Similarity to training $< {sim_bins.cat.categories[0].right:.2f}$", sim_bins == sim_bins.cat.categories[0]),
            (f"Similarity to training $> {sim_bins.cat.categories[-1].left:.2f}$", sim_bins == sim_bins.cat.categories[-1])]
    for label, column in (("Phosphorus", "fg_phosphorus"), ("Amide", "fg_amide"), ("Sulfur", "fg_sulfur"),
                          ("Hydroxyl", "fg_hydroxyl"), ("Halogen", "fg_halogen"), ("Aromatic ring", "fg_aromatic ring")):
        rows.append((f"Contains {label.lower()}", chosen.record_id.map(data[column]).astype(bool)))
    lines = []
    for label, mask in rows:
        cells = [label]
        for split in ("random", "scaffold"):
            part = chosen[mask & (chosen.split_type == split)]
            cells += [f"{rmse(part.error):.2f}", f"{part.error.mean():+.2f}", str(len(part))]
        lines.append(" & ".join(cells) + " \\\\")
        if label.startswith("All") or label.startswith("Measured $\\log S > 0") or label.startswith("Similarity to training $>"):
            lines.append("\\addlinespace[2pt]")
    (OUT_TEX / "table_patterns.tex").write_text("\n".join(lines) + "\n")

    numbers = {
        "BestModel": LABELS[best],
        "BestRandom": f"{tuned.loc[best, 'random_validation_rmse_mean']:.2f}",
        "BestScaffold": f"{tuned.loc[best, 'scaffold_validation_rmse_mean']:.2f}",
        "EsolRandom": f"{refs.loc['esol_equation', 'random_validation_rmse_mean']:.2f}",
        "EsolScaffold": f"{refs.loc['esol_equation', 'scaffold_validation_rmse_mean']:.2f}",
        "GainRandom": f"{refs.loc['esol_equation', 'random_validation_rmse_mean'] - tuned.loc[best, 'random_validation_rmse_mean']:.2f}",
        "GainScaffold": f"{refs.loc['esol_equation', 'scaffold_validation_rmse_mean'] - tuned.loc[best, 'scaffold_validation_rmse_mean']:.2f}",
        "ShareBelowSix": f"{(data.measured_log_s < -6).mean() * 100:.0f}",
        "ShareAboveZero": f"{(data.measured_log_s > 0).mean() * 100:.0f}",
        "DuplicateGroups": str(len(duplicate)),
        "DuplicateMax": f"{(duplicate['max'] - duplicate['min']).max():.2f}",
        "BestMedian": f"{spread.loc[best, 'median']:.3f}", "BestWorst": f"{spread.loc[best, 'max']:.3f}",
        "OthersMedianLow": f"{spread.drop(best)['median'].min():.2f}",
        "OthersMedianHigh": f"{spread.drop(best)['median'].max():.2f}",
        "OthersWorst": f"{spread.drop(best)['max'].max():.2f}",
        "PoolMax": f"{pool_median['max']:.2f}", "PoolSum": f"{pool_median['sum']:.2f}",
        "PoolMean": f"{pool_median['mean']:.2f}",
        "TrainBest": f"{runs[(runs.model == best) & (runs.partition == 'train')].rmse.mean():.2f}",
        "ValBest": f"{runs[(runs.model == best) & (runs.partition == 'validation')].rmse.mean():.2f}",
        "SplitGapMin": f"{(tuned.scaffold_validation_rmse_mean - tuned.random_validation_rmse_mean).min():.2f}",
        "SplitGapMax": f"{(tuned.scaffold_validation_rmse_mean - tuned.random_validation_rmse_mean).max():.2f}",
        "ModelRangeRandom": f"{tuned.random_validation_rmse_mean.max() - tuned.random_validation_rmse_mean.min():.2f}",
        "ModelRangeScaffold": f"{tuned.scaffold_validation_rmse_mean.max() - tuned.scaffold_validation_rmse_mean.min():.2f}",
    }
    for split, tag in (("random", "R"), ("scaffold", "S")):
        part = chosen[chosen.split_type == split]
        big = part[part.abs_error > 1]
        part_wide = wide.loc[split]
        numbers.update({
            f"Pred{tag}": str(len(part)), f"Unique{tag}": str(part.record_id.nunique()),
            f"Within{tag}": f"{(part.abs_error <= 0.5).mean() * 100:.0f}",
            f"ModelOnly{tag}": f"{shares.loc[split, 'AttentiveFP only']:.0f}",
            f"EquationOnly{tag}": f"{shares.loc[split, 'ESOL equation only']:.0f}",
            f"Neither{tag}": f"{shares.loc[split, 'Neither']:.0f}",
            f"OverOne{tag}": str(len(big)),
            f"BetterEsol{tag}": f"{(part.abs_error < part.esol_error.abs()).mean() * 100:.0f}",
            f"Sim{tag}": f"{part.nearest_train_similarity.mean():.2f}",
            f"RingFree{tag}": f"{(part.rings == 0).mean() * 100:.0f}",
            f"Persist{tag}": str(int((big.trained_error.abs() > 1).sum())),
            f"Fitted{tag}": str(int((big.trained_error.abs() < 0.5).sum())),
            f"Corr{tag}": f"{part_wide.corr().values[np.triu_indices(len(LABELS), 1)].mean():.2f}",
            f"AllFail{tag}": str(int((part_wide.abs() > 1).all(axis=1).sum())),
            f"MostFail{tag}": str(int(((part_wide.abs() > 1).sum(axis=1) >= 6).sum())),
            f"OneFails{tag}": str(int(((part_wide.abs() > 1).sum(axis=1) == 1).sum())),
        })
    for split in ("random", "scaffold"):
        for name in LABELS:
            key = name.title().replace("2", "Two")  # LaTeX command names cannot contain digits
            numbers[f"{key}{split.title()}Base"] = f"{base.loc[name, f'{split}_validation_rmse_mean']:.2f}"
            numbers[f"{key}{split.title()}Tuned"] = f"{tuned.loc[name, f'{split}_validation_rmse_mean']:.2f}"
    numbers.update(test_numbers(order, predictions, molecules))
    macros.update(numbers)
    (OUT_TEX / "numbers.tex").write_text(
        "% generated by report/make_figures.py -- do not edit\n"
        + "".join(f"\\newcommand{{\\num{key}}}{{{value}}}\n" for key, value in macros.items()))

    # ---------- molecule examples, chosen separately within each split type ----------
    examples = {"random": [("4-methoxypteridine", 0), ("Napthacene", 1), ("Coumatetralyl", 0), ("phthalamide", 1)],
                "scaffold": [("4-methoxypteridine", 2), ("Benzo(j)fluoranthene", 0), ("norbormide", 1),
                             ("phthalamide", 1)]}
    display = {"Napthacene": "Naphthacene", "norbormide": "Norbormide", "phthalamide": "Phthalamide"}
    lines, panels = [], []
    for split, items in examples.items():
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{split.capitalize()} split}}}} \\\\")
        for name, seed in items:
            rid = names.index[names == name][0]
            row = chosen[(chosen.record_id == rid) & (chosen.split_type == split) & (chosen.seed == seed)].iloc[0]
            neighbour = int(row.nearest_train_record_id)
            label = display.get(name, name)
            lines.append(" & ".join([
                label, str(seed), f"{row.measured_log_s:.2f}", f"{row.predicted_log_s:.2f}", f"{row.error:+.2f}",
                f"{row.trained_error:+.2f}", f"{row.esol_error:+.2f}", f"{int(row.models_off)}/7",
                f"{display.get(names[neighbour], names[neighbour])} ({row.nearest_train_similarity:.2f}; "
                f"{molecules.loc[neighbour, 'measured_log_s']:.2f})"]) + " \\\\")
            panels.append((label, row, Draw.MolToImage(Chem.MolFromSmiles(molecules.loc[rid, "smiles"]),
                                                       size=(420, 330))))
        if split == "random":
            lines.append("\\addlinespace[3pt]")
    (OUT_TEX / "table_examples.tex").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 2.75))
    for ax, (label, row, image) in zip(axes.flat, panels):
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(label, fontsize=7, pad=1.5)
        ax.text(0.5, -0.03, f"{row.measured_log_s:.2f} → {row.predicted_log_s:.2f}  ({row.error:+.2f})",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
                color=BLUE if abs(row.error) < 0.5 else "#b54708")
    for ax, split in zip(axes[:, 0], ("Random split", "Scaffold split")):
        ax.text(-0.12, 0.5, split, transform=ax.transAxes, rotation=90, ha="center", va="center",
                fontsize=8, fontweight="bold", color=INK)
    fig.tight_layout(h_pad=1.2, w_pad=0.3)
    fig.savefig(OUT_FIG / "examples.png", dpi=300)
    plt.close(fig)
    print(f"wrote {len(macros)} numbers, 4 tables and 6 figures")


def test_numbers(order: list[str], predictions: pd.DataFrame, molecules: pd.DataFrame) -> dict:
    """Held-out test check (results/tuning/test_check.csv, written by `python -m esol.results tuning --test-check`):
    table_test.tex and number macros. Settings were fixed on validation before any test score was computed."""
    check = pd.read_csv(RESULTS / "tuning" / "test_check.csv")
    shared = check[check.shared_setting]
    stats = shared.groupby(["model", "split_type"]).agg(val=("validation_rmse", "mean"), test=("test_rmse", "mean"),
                                                        sd=("test_rmse", "std"), mae=("test_mae", "mean"))
    refs = check[check.config_id == "-"].groupby(["model", "split_type"]).test_rmse.agg(["mean", "std"])
    lines = []
    for name in order + ["esol_equation", "train_mean"]:
        label = {**LABELS, "esol_equation": "ESOL equation", "train_mean": "Training mean"}[name]
        cells = [label]
        for split in ("random", "scaffold"):
            if name in LABELS:
                row = stats.loc[(name, split)]
                cells += [f"{row.val:.3f}", f"{row.test:.3f} $\\pm$ {row.sd:.3f}", f"{row.mae:.3f}"]
            else:
                row = refs.loc[(name, split)]
                cells += ["--", f"{row['mean']:.3f} $\\pm$ {row['std']:.3f}", "--"]
        if name == "esol_equation":
            lines.append("\\midrule")
        lines.append(" & ".join(cells) + " \\\\")
    (OUT_TEX / "table_test.tex").write_text("\n".join(lines) + "\n")

    out = {}
    for split, tag in (("random", "R"), ("scaffold", "S")):
        part = stats.xs(split, level="split_type")
        best = part.test.idxmin()
        out[f"TestBest{tag}"] = LABELS[best]
        out[f"TestBestValue{tag}"] = f"{part.test.min():.2f}"
        out[f"TestEsol{tag}"] = f"{refs.loc[('esol_equation', split), 'mean']:.2f}"
        out[f"TestTrainMean{tag}"] = f"{refs.loc[('train_mean', split), 'mean']:.2f}"
        out[f"TestCandidate{tag}"] = f"{part.loc[order[0], 'test']:.2f}"
        out[f"TestCandidateSd{tag}"] = f"{part.loc[order[0], 'sd']:.2f}"
        out[f"TestBelowEsol{tag}"] = str(int((part.test < refs.loc[('esol_equation', split), 'mean']).sum()))
    by_split = stats.test.unstack("split_type")
    out["TestScaffoldHarder"] = str(int((by_split.scaffold > by_split.random).sum()))
    out["TestModels"] = str(len(by_split))
    gap = stats.test - stats.val
    out["TestGapMin"], out["TestGapMax"] = f"{gap.min():.2f}", f"{gap.max():.2f}"
    out["TestGapMaxOther"] = f"{gap.drop(gap.idxmax()).max():.2f}"  # largest gap without the single worst pair
    out["TestGapMedian"] = f"{gap.median():.2f}"
    out["TestGapMaxPair"] = f"{LABELS[gap.idxmax()[0]]} on {gap.idxmax()[1]}"
    out["TestHigherThanVal"] = str(int((gap > 0).sum()))
    out["TestPairs"] = str(len(gap))

    # Sensitivity: the best setting per split type (also chosen on validation) where it differs from the shared one.
    alternative = check[check.best_on_split & ~check.shared_setting]
    rows = []
    for (name, split), part in alternative.groupby(["model", "split_type"]):
        reference = shared[(shared.model == name) & (shared.split_type == split)]
        rows.append({"gain": reference.test_rmse.mean() - part.test_rmse.mean(), "sd": reference.test_rmse.std()})
    rows = pd.DataFrame(rows)
    out["SensPairs"] = str(len(rows))
    out["SensRuns"] = str(len(alternative))
    out["SensBetter"] = str(int((rows.gain > 0).sum()))
    out["SensWorse"] = str(int((rows.gain < 0).sum()))
    out["SensMaxGain"] = f"{rows.gain.abs().max():.2f}"
    out["SensWithinSd"] = str(int((rows.gain.abs() < rows.sd).sum()))

    # The largest single test error of a selected run, and how much it moves that run's RMSE.
    test = predictions[predictions.partition == "test"].copy()
    test["abs_error"] = test.error.abs()
    worst = test.loc[test.abs_error.idxmax()]
    run = test[(test.model == worst.model) & (test.split_type == worst.split_type) & (test.seed == worst.seed)]
    out["WorstModel"] = LABELS[worst.model]
    out["WorstMolecule"] = molecules.loc[worst.record_id, "compound_id"].strip()
    out["WorstRun"] = f"{worst.split_type} seed {int(worst.seed)}"
    out["WorstPredicted"] = f"{worst.predicted_log_s:.1f}"
    out["WorstMeasured"] = f"{worst.measured_log_s:.2f}"
    out["WorstRunRmse"] = f"{rmse(run.error):.2f}"
    out["WorstRunRmseWithout"] = f"{rmse(run.error[run.record_id != worst.record_id]):.2f}"
    out["WorstHeavyAtoms"] = str(int(molecules.loc[worst.record_id, "heavy_atoms"]))
    same = test[(test.record_id == worst.record_id) & (test.split_type == worst.split_type)
                & (test.seed == worst.seed) & (test.model != worst.model)].predicted_log_s
    out["WorstOthersHigh"], out["WorstOthersLow"] = f"{same.max():.2f}", f"{same.min():.2f}"  # other models, same run
    out["SingleAtomRecords"] = str(int((molecules.heavy_atoms == 1).sum()))

    # Test is not fully independent of selection: share of a run's test molecules that are validation molecules
    # in another seed of the same split type (those validation scores informed the choice of settings).
    labels = predictions[predictions.model == order[0]].pivot_table(
        index="record_id", columns=["split_type", "seed"], values="partition", aggfunc="first")
    shares = []
    for split in ("random", "scaffold"):
        seeds = sorted(labels[split].columns)
        for seed in seeds:
            in_test = labels[split][seed] == "test"
            elsewhere = (labels[split][[s for s in seeds if s != seed]] == "validation").any(axis=1)
            shares.append((in_test & elsewhere).sum() / in_test.sum())
    out["OverlapMin"], out["OverlapMax"] = f"{min(shares) * 100:.0f}", f"{max(shares) * 100:.0f}"
    return out


if __name__ == "__main__":
    main()
