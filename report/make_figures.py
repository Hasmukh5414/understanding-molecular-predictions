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

    # ---------- predictions of the selected model (validation, all six runs) ----------
    predictions = pd.read_csv(BUNDLE / "predictions.csv")
    molecules = pd.read_csv(BUNDLE / "molecules.csv").set_index("record_id")
    validation = predictions[predictions.partition == "validation"].copy()
    best = order[0]
    chosen = validation[validation.model == best].copy()
    chosen["abs_error"] = chosen.error.abs()
    chosen["esol_error"] = chosen.record_id.map(molecules.esol_prediction) - chosen.measured_log_s
    wide = validation.pivot_table(index=["split_type", "seed", "record_id"], columns="model", values="error")
    pair_corr = wide.corr().values[np.triu_indices(len(LABELS), 1)].mean()
    all_fail = int((wide.abs() > 1).all(axis=1).sum())
    chosen = chosen.merge((wide.abs() > 1).sum(axis=1).rename("models_off").reset_index(),
                          on=["split_type", "seed", "record_id"])
    bins = pd.cut(chosen.measured_log_s, [-12, -8, -6, -4, -2, 0, 2])
    bias = chosen.groupby(bins, observed=True).error.mean()
    data = molecules
    duplicate = data.groupby("canonical_smiles").measured_log_s.agg(["min", "max", "count"])
    duplicate = duplicate[duplicate["count"] > 1]

    def group_rmse(column, q=4):
        groups = pd.qcut(chosen.record_id.map(data[column]), q, duplicates="drop")
        return chosen.groupby(groups, observed=True).error.apply(rmse)

    heavy = group_rmse("heavy_atoms")
    similarity = chosen.groupby(pd.qcut(chosen.nearest_train_similarity, 4), observed=True).error.apply(rmse)
    rings = chosen.groupby(chosen.record_id.map(data.rings).clip(upper=3)).error.apply(rmse)
    psa = group_rmse("polar_surface_area")
    logp = group_rmse("logp")
    fg = {}
    for column in ("fg_phosphorus", "fg_amide", "fg_sulfur", "fg_hydroxyl", "fg_halogen", "fg_nitrile"):
        has = chosen.record_id.map(data[column]).astype(bool)
        fg[column[3:]] = (rmse(chosen.error[has]), rmse(chosen.error[~has]), int(has.sum()))
    mid_size = chosen.record_id.map(data.heavy_atoms).between(9, 12)

    def split_value(split, column):
        return f"{tuned.loc[best, f'{split}_validation_rmse_mean']:.2f}" if column == "rmse" else ""

    numbers = {
        "BestModel": LABELS[best],
        "BestRandom": f"{tuned.loc[best, 'random_validation_rmse_mean']:.2f}",
        "BestScaffold": f"{tuned.loc[best, 'scaffold_validation_rmse_mean']:.2f}",
        "EsolRandom": f"{refs.loc['esol_equation', 'random_validation_rmse_mean']:.2f}",
        "EsolScaffold": f"{refs.loc['esol_equation', 'scaffold_validation_rmse_mean']:.2f}",
        "MeanRandom": f"{refs.loc['train_mean', 'random_validation_rmse_mean']:.2f}",
        "GainRandom": f"{refs.loc['esol_equation', 'random_validation_rmse_mean'] - tuned.loc[best, 'random_validation_rmse_mean']:.2f}",
        "GainScaffold": f"{refs.loc['esol_equation', 'scaffold_validation_rmse_mean'] - tuned.loc[best, 'scaffold_validation_rmse_mean']:.2f}",
        "PooledRMSE": f"{rmse(chosen.error):.2f}", "PooledMAE": f"{chosen.abs_error.mean():.2f}",
        "WithinHalf": f"{(chosen.abs_error <= 0.5).mean() * 100:.0f}",
        "OverOne": f"{int((chosen.abs_error > 1).sum())}", "Predictions": f"{len(chosen)}",
        "BetterThanEsol": f"{(chosen.abs_error < chosen.esol_error.abs()).mean() * 100:.0f}",
        "BiasLow": f"{bias.iloc[0]:+.2f}", "BiasHigh": f"{bias.iloc[-1]:+.2f}",
        "ShareBelowSix": f"{(data.measured_log_s < -6).mean() * 100:.0f}",
        "ShareAboveZero": f"{(data.measured_log_s > 0).mean() * 100:.0f}",
        "HeavyLow": f"{heavy.iloc[0]:.2f}", "HeavyHigh": f"{heavy.iloc[-1]:.2f}",
        "RingsNone": f"{rings.iloc[0]:.2f}", "RingsMany": f"{rings.iloc[-1]:.2f}",
        "SimLow": f"{similarity.iloc[0]:.2f}", "SimHigh": f"{similarity.iloc[-1]:.2f}",
        "PsaLow": f"{psa.iloc[0]:.2f}", "PsaPeak": f"{psa.max():.2f}",
        "LogpMid": f"{logp.min():.2f}", "LogpHigh": f"{logp.iloc[-1]:.2f}",
        "PWith": f"{fg['phosphorus'][0]:.2f}", "PWithout": f"{fg['phosphorus'][1]:.2f}", "PCount": str(fg["phosphorus"][2]),
        "AmideWith": f"{fg['amide'][0]:.2f}", "SulfurWith": f"{fg['sulfur'][0]:.2f}",
        "HydroxylWith": f"{fg['hydroxyl'][0]:.2f}", "NitrileCount": str(fg["nitrile"][2]),
        "MidRandom": f"{rmse(chosen.error[mid_size & (chosen.split_type == 'random')]):.2f}",
        "MidScaffold": f"{rmse(chosen.error[mid_size & (chosen.split_type == 'scaffold')]):.2f}",
        "SimMeanRandom": f"{chosen[chosen.split_type == 'random'].nearest_train_similarity.mean():.2f}",
        "SimMeanScaffold": f"{chosen[chosen.split_type == 'scaffold'].nearest_train_similarity.mean():.2f}",
        "ErrorCorr": f"{pair_corr:.2f}", "AllFail": str(all_fail),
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
    }
    for split in ("random", "scaffold"):
        for name in LABELS:
            key = name.title().replace("2", "Two")  # LaTeX command names cannot contain digits
            numbers[f"{key}{split.title()}Base"] = f"{base.loc[name, f'{split}_validation_rmse_mean']:.2f}"
            numbers[f"{key}{split.title()}Tuned"] = f"{tuned.loc[name, f'{split}_validation_rmse_mean']:.2f}"
    macros.update(numbers)
    (OUT_TEX / "numbers.tex").write_text(
        "% generated by report/make_figures.py -- do not edit\n"
        + "".join(f"\\newcommand{{\\num{key}}}{{{value}}}\n" for key, value in macros.items()))

    # ---------- molecule examples ----------
    examples = [("Benzo(j)fluoranthene", "scaffold", 0), ("Benzo(b)fluorene", "scaffold", 1),
                ("Coumaphos", "scaffold", 0), ("Dialifor", "scaffold", 2),
                ("Coumatetralyl", "random", 0), ("1-Octadecanol", "scaffold", 0)]
    names = molecules.compound_id.str.strip()
    rows, images = [], []
    for name, split, seed in examples:
        rid = names.index[names == name][0]
        row = chosen[(chosen.record_id == rid) & (chosen.split_type == split) & (chosen.seed == seed)].iloc[0]
        neighbour = int(row.nearest_train_record_id)
        rows.append({"name": name, "run": f"{split} {seed}", "measured": row.measured_log_s,
                     "predicted": row.predicted_log_s, "error": row.error, "esol": row.esol_error,
                     "models_off": int(row.models_off), "similarity": row.nearest_train_similarity,
                     "neighbour": names[neighbour], "neighbour_measured": molecules.loc[neighbour, "measured_log_s"]})
        images.append(Draw.MolToImage(Chem.MolFromSmiles(molecules.loc[rid, "smiles"]), size=(520, 360)))
    table = []
    for r in rows:
        table.append(" & ".join([r["name"], r["run"], f"{r['measured']:.2f}", f"{r['predicted']:.2f}",
                                 f"{r['error']:+.2f}", f"{r['esol']:+.2f}", f"{r['models_off']}/7",
                                 f"{r['neighbour']} ({r['similarity']:.2f}; {r['neighbour_measured']:.2f})"]) + " \\\\")
    (OUT_TEX / "table_examples.tex").write_text("\n".join(table) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.5))
    tags = ["A, accurate", "A, inaccurate", "B, accurate", "B, inaccurate", "D", "E"]
    for ax, image, r, tag in zip(axes.flat, images, rows, tags):
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(f"({tag}) {r['name']}", fontsize=7.8, pad=2)
        ax.text(0.5, -0.04, f"measured {r['measured']:.2f} | predicted {r['predicted']:.2f} | "
                f"error {r['error']:+.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
                color=BLUE if abs(r["error"]) < 0.5 else "#b54708")
    fig.tight_layout(h_pad=1.6, w_pad=0.4)
    fig.savefig(OUT_FIG / "examples.png", dpi=300)
    plt.close(fig)
    print(f"wrote {len(macros)} numbers, 3 tables and 3 figures")


if __name__ == "__main__":
    main()
