"""Understanding Molecular Predictions: overall comparison → error patterns → one molecule.

Every block is linked through shared state:
  model           chosen by clicking a model in the comparison (or the sidebar)
  row_key         one prediction (split type | seed | molecule): click a point, a table row,
                  or the largest/smallest error button
  group           a set of predictions: drag a box or lasso on any scatter plot, or click a
                  functional-group bar
  characteristic  chosen by clicking a panel in "error by molecular characteristics"; shown in the detail chart

Split type and seed default to "All": every chart then pools the matching runs (the overall
picture). Picking one narrows every block, the model comparison included.

Clicks are handled in callbacks, which run before the page is redrawn. After each click the
chart gets a fresh key, so its own selection highlight never lingers and clicking again works.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.data import (CHARACTERISTICS, MEASUREMENT_NOISE, MODEL_LABELS, PARTITION_LABELS,
                            SHORT_NAMES, characteristic_bins, data_folder, load_bundle, rmse)
from dashboard.molecule import structure_svg

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")

bundle = load_bundle(str(data_folder()))
molecules, predictions, runs = bundle["molecules"], bundle["predictions"], bundle["runs"]
partitions = bundle["manifest"]["partitions"]
models = list(bundle["manifest"]["models"])
FG_COLUMNS = [c for c in molecules.columns if c.startswith("fg_") and molecules[c].any()]
state = st.session_state

# One fixed model order for every chart (best first): mean validation RMSE over all runs. It does not follow the
# sidebar, so a model keeps its row when the split type or seed changes.
MODEL_ORDER = (runs[runs.partition == "validation"].groupby("model").rmse.mean().sort_values().index.tolist())
TRAINING_PATIENCE = 40  # early-stopping patience used in training (esol/train.py)
PARAM_LABELS = {"hidden": "hidden size", "num_layers": "layers", "dropout": "dropout", "lr": "learning rate",
                "batch_size": "batch size", "weight_decay": "weight decay", "pooling": "pooling",
                "heads": "attention heads", "num_timesteps": "readout steps"}

# ---------- shared state and click callbacks ----------

state.setdefault("group", None)
state.setdefault("row_key", None)
state.setdefault("nonce", 0)
state.setdefault("characteristic", None)  # None: follow the characteristic that matters most


def chart_key(name: str) -> str:
    return f"{name}_{state.nonce}"


def selection(name: str) -> dict:
    widget = state.get(chart_key(name))
    return widget["selection"] if widget else {}


def on_model_click() -> None:
    if points := selection("comparison").get("points"):
        state.model = state.model_select = points[0]["customdata"]
        state.group = None
    state.nonce += 1


def on_model_select() -> None:
    state.model = state.model_select
    state.group = None


def on_scatter(name: str) -> None:
    """A click selects one molecule; a box or lasso makes the enclosed predictions the active group."""
    chosen = selection(name)
    points = [p for p in chosen.get("points", []) if isinstance(p.get("customdata"), list)]
    if chosen.get("box") or chosen.get("lasso"):
        if points:
            keys = sorted({str(p["customdata"][0]) for p in points})
            state.group = {"kind": "selection", "keys": keys, "label": f"{len(keys)} selected predictions"}
    elif points:
        state.row_key = str(points[0]["customdata"][0])
    state.nonce += 1


def on_overview_click() -> None:
    if points := selection("overview").get("points"):
        state.characteristic = points[0]["customdata"]
    state.nonce += 1


def on_functional_group_click() -> None:
    if points := selection("fg").get("points"):
        value = str(points[0]["customdata"])
        same = state.group and state.group.get("value") == value
        state.group = None if same else {"kind": "functional_groups", "value": value, "label": f"with {value}"}
    state.nonce += 1


def on_hard_click() -> None:
    if points := selection("hard").get("points"):
        data = points[0].get("customdata")
        if isinstance(data, list):
            state.row_key = str(data[0])
    state.nonce += 1


def on_table_select(table: pd.DataFrame) -> None:
    rows = selection("table").get("rows", [])
    if rows:
        state.row_key = table.iloc[rows[0]].row_key
    state.nonce += 1


def select_row(row_key: str) -> None:
    state.row_key = row_key


def clear_group() -> None:
    state.group = None


def group_members(frame: pd.DataFrame, group: dict) -> set:
    """Functional groups are rules re-applied to the current view; box/lasso selections are fixed sets."""
    if group["kind"] == "functional_groups":
        return set(frame.row_key[frame[f"fg_{group['value']}"]])
    return set(group["keys"]) & set(frame.row_key)


# ---------- sidebar: which runs and which molecules ----------

partition_options = partitions[::-1] + ["all"]
labels_for = {**PARTITION_LABELS, "all": "All molecules"}
with st.sidebar:
    st.header("Settings")
    default_partition = "test" if "test" in partitions else "validation"
    partition = st.radio("Molecules", partition_options, index=partition_options.index(default_partition),
                         format_func=labels_for.get,
                         help="Judge the model on molecules it did not train on (test or validation). "
                              "'All' also includes training molecules, which the model has already seen.")
    split_choice = st.radio("Split type", ["all", "random", "scaffold"], horizontal=True, key="split_choice",
                            format_func=lambda s: "All" if s == "all" else s.capitalize(),
                            help="Scaffold: validation and test molecules have ring cores never seen in training.")
    if "model" not in state:
        judged = runs[runs.partition == default_partition]
        state.model = state.model_select = judged.groupby("model").rmse.mean().idxmin()
    st.selectbox("Model", models, key="model_select", format_func=MODEL_LABELS.get, on_change=on_model_select)
    with st.expander("Run details"):
        seed_choice = st.radio("Seed", ["all", 0, 1, 2], horizontal=True,
                               format_func=lambda s: "All" if s == "all" else str(s),
                               help="Every model was trained 3 times on 3 different random splits (seed k = "
                                    "split file k + training seed k). 'All' pools them; pick one to inspect a single run.")
    st.caption(f"Data: `{bundle['manifest']['experiment']}` experiment · settings chosen on validation RMSE.")

split_types = ["random", "scaffold"] if split_choice == "all" else [split_choice]
seeds = [0, 1, 2] if seed_choice == "all" else [seed_choice]
model = state.model


def select_runs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.split_type.isin(split_types) & frame.seed.isin(seeds)]


run = select_runs(predictions[predictions.model == model])
if partition != "all":
    run = run[run.partition == partition]
run = run.merge(molecules.drop(columns=["measured_log_s"]), on="record_id").reset_index(drop=True)
run["row_key"] = run.split_type + "|" + run.seed.astype(str) + "|" + run.record_id.astype(str)
run["run_label"] = run.split_type + " " + run.seed.astype(str)
pooled = len(split_types) * len(seeds) > 1
both_splits = len(split_types) > 1  # then trends are drawn per split type: random solid, scaffold dashed
SPLIT_NOTE = " (solid: random split, dashed: scaffold split)" if both_splits else ""

group_keys = group_members(run, state.group) if state.group else None
if group_keys is not None and not group_keys:
    state.group, group_keys = None, None  # the group has no predictions in this view
focus = run[run.row_key.isin(group_keys)] if group_keys is not None else run
if state.row_key is not None and not (run.row_key == state.row_key).any():
    state.row_key = None
selected_row = run[run.row_key == state.row_key].iloc[0] if state.row_key is not None else None

scope = (f"{'both split types' if split_choice == 'all' else split_choice + ' split'}, "
         f"{'all 3 seeds' if seed_choice == 'all' else f'seed {seed_choice}'}")
st.title("Understanding Molecular Predictions")
status = f"**{MODEL_LABELS[model]}** · {scope} · {labels_for[partition].lower()}"
status += f" ({len(run)} predictions)" if pooled else f" ({len(run)} molecules)"
if state.group:
    status += f" · group **{state.group['label']}** ({len(focus)})"
if selected_row is not None:
    status += f" · molecule **{selected_row.compound_id.strip()}**"
st.markdown(status)
story = st.container()  # finding cards, filled at the end once every number is known

# ---------- model comparison ----------

st.subheader("Model comparison", anchor="comparison")
metric = st.radio("Metric", ["RMSE", "MAE"], horizontal=True, label_visibility="collapsed",
                  help="RMSE weighs large errors more; MAE is the average absolute error. Both in log S.")
comparison_partition = partition if partition != "all" else default_partition
part_runs = select_runs(runs[runs.partition == comparison_partition])
summary = (part_runs.groupby(["model", "split_type"])[metric.lower()]
           .agg(value_mean="mean", value_sd="std").reset_index())
summary["value_sd"] = summary.value_sd.fillna(0)
score = rmse if metric == "RMSE" else (lambda e: float(np.mean(np.abs(e))))
reference = {}
for s in split_types:
    judged = predictions[(predictions.model == model) & (predictions.split_type == s)
                         & predictions.seed.isin(seeds) & (predictions.partition == comparison_partition)]
    judged = judged.merge(molecules[["record_id", "esol_prediction"]], on="record_id")
    reference[s] = float(np.mean([score(g.esol_prediction - g.measured_log_s) for _, g in judged.groupby("seed")]))
st.plotly_chart(charts.model_comparison(summary, model, reference, MODEL_LABELS, split_types, metric,
                                         order=MODEL_ORDER),
                key=chart_key("comparison"), on_select=on_model_click, selection_mode="points", width="stretch")

model_runs = select_runs(runs[(runs.model == model) & (runs.partition == comparison_partition)])
first = model_runs.iloc[0]
settings = json.loads(first.params)
chips = " · ".join(f"{PARAM_LABELS.get(k, k)} **{v:g}**" if isinstance(v, (int, float)) else
                   f"{PARAM_LABELS.get(k, k)} **{v}**" for k, v in sorted(settings.items()))
epochs = (f"best epoch {first.best_epoch}" if len(model_runs) == 1 else
          f"best epoch {model_runs.best_epoch.min()}–{model_runs.best_epoch.max()} over {len(model_runs)} runs")
spread = "mean ± sd over 3 seeds" if seed_choice == "all" else f"seed {seed_choice} only"
st.markdown(f"**{MODEL_LABELS[model]}:** {chips} · {first.parameter_count / 1000:.0f}k parameters · {epochs}")
st.caption(f"{metric} on {labels_for[comparison_partition].lower()} molecules, {spread}. "
           "Models keep the same order (best overall first) for every selection; blue row: the model under "
           "investigation. Click a model to investigate it below.")


def ranking_note(summary: pd.DataFrame) -> str | None:
    """How many models lie within one seed standard deviation of the best one, per split type."""
    parts = []
    for s in split_types:
        part = summary[summary.split_type == s].sort_values("value_mean")
        best = part.iloc[0]
        close = part.iloc[1:][part.value_mean.iloc[1:] - best.value_mean
                              <= np.maximum(part.value_sd.iloc[1:], best.value_sd)]
        parts.append((s, best, len(close), len(part) - 1))
    if not parts or all(best.value_sd == 0 for _, best, _, _ in parts):
        return None
    text = "; ".join(f"{s}: {n} of {total} models within one seed sd of {MODEL_LABELS[best.model]} "
                     f"({best.value_mean:.2f} ± {best.value_sd:.2f})" for s, best, n, total in parts)
    close = sum(n for _, _, n, _ in parts) / sum(total for _, _, _, total in parts)
    lead = ("The ranking holds across seeds" if close <= 1 / 3 else
            "Most differences between models are within seed noise" if close >= 2 / 3 else
            "Some differences between models are within seed noise")
    return f"**{lead}** — {text}."


if seed_choice == "all" and (note := ranking_note(summary)):
    st.markdown(note)


def setting_effects(scores: pd.DataFrame) -> list[dict]:
    """Median score per value of each setting, over every model and setting that uses it."""
    params = pd.json_normalize(scores.params.map(json.loads))
    params["score"] = scores.score.to_numpy()
    effects = []
    for column in ["pooling", "num_layers", "hidden", "dropout", "lr", "weight_decay", "batch_size"]:
        if column not in params:
            continue
        stats = params.dropna(subset=[column]).groupby(column).score
        table = stats.agg(median="median", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75),
                          n="size")
        effects.append({"key": column, "name": PARAM_LABELS.get(column, column),
                        "values": [f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in table.index],
                        **{k: table[k].tolist() for k in ("median", "q1", "q3", "n")}})
    return effects


if bundle["settings"] is not None:
    # Follows the sidebar's split type and seed and the RMSE/MAE switch. Settings were only ever scored on
    # validation molecules, so this section always shows validation scores.
    tried = select_runs(bundle["settings"])
    scores = (tried.groupby(["model", "config_id", "params"])[f"validation_{metric.lower()}"].mean()
              .rename("score").reset_index())
    chosen = {m: v["config_id"] for m, v in bundle["manifest"]["models"].items()}
    within = scores.groupby("model").score.agg(lambda x: x.max() - x.min())
    best_per_model = scores.groupby("model").score.min()
    rank = {m: int((part.score < part.score[part.config_id == chosen[m]].iloc[0]).sum()) + 1
            for m, part in scores.groupby("model") if (part.config_id == chosen[m]).any()}
    n_runs = tried.groupby(["model", "config_id"]).size().max()
    # The label must not change with the selection: Streamlit identifies an expander by its label, so a new
    # label would count as a new expander and close it on every sidebar change.
    with st.expander(f"Settings explored: {len(scores)} settings, {scores.groupby('model').size().max()} per model"):
        st.caption(f"Validation {metric} · {scope} (follows the sidebar and the metric switch).")
        between = best_per_model.max() - best_per_model.min()
        lead = ("The setting matters more than the model" if within.median() > between
                else "The model matters as much as its setting")
        st.markdown(f"**{lead}:** within one model, settings differ by up to {within.max():.2f} {metric} "
                    f"({MODEL_LABELS[within.idxmax()]}; median over models {within.median():.2f}); the best settings "
                    f"of the {len(best_per_model)} models differ by {between:.2f}.")
        off = {m: r for m, r in rank.items() if r > 1}
        if not off:
            st.markdown("The chosen setting of every model is also the best one here.")
        else:
            worst = max(off, key=off.get)
            text = (f"**The chosen setting is not always the best here:** it ranks first for "
                    f"{len(rank) - len(off)} of {len(rank)} models; for {MODEL_LABELS[worst]} it ranks "
                    f"{off[worst]} of {int((scores.model == worst).sum())}. Settings were chosen on both split "
                    "types and all seeds together")
            if len(split_types) == 1:
                # Do the settings that win on this split also win on the other one, and are the gaps real?
                other = "scaffold" if split_types[0] == "random" else "random"
                all_runs = bundle["settings"][bundle["settings"].seed.isin(seeds)]
                on_other = all_runs[all_runs.split_type == other].groupby("config_id")[f"validation_{metric.lower()}"].mean()
                noise = (tried.groupby(["model", "config_id"])[f"validation_{metric.lower()}"].std()
                         if len(seeds) > 1 else None)
                losers, gaps, spreads = 0, [], []
                for m in off:
                    part = scores[scores.model == m]
                    picked = part[part.config_id == chosen[m]].iloc[0]
                    winner = part.loc[part.score.idxmin()]
                    losers += bool(on_other[winner.config_id] > on_other[picked.config_id])
                    gaps.append(picked.score - winner.score)
                    if noise is not None:
                        spreads.append(noise[(m, chosen[m])])
                n = len(off)
                count = lambda k: ("all" if k == n and n > 2 else "both" if k == n == 2 else f"{k} of {n}")
                who = "it" if n == 1 else "them"
                text += (f". Where another setting wins here, it is worse on the {other} split "
                         f"({'yes' if losers == n == 1 else 'no' if n == 1 else count(losers) + ' cases'})")
                if spreads:
                    within = sum(g <= s for g, s in zip(gaps, spreads))
                    text += (f", and {'the gap' if n == 1 else count(within) + ' gaps'} (largest {max(gaps):.3f}) "
                             f"{'is' if n == 1 else 'are'} within one seed standard deviation")
                    if losers == n and within == n:
                        text += f" — a trade-off between the splits, not a better choice for {who}"
            st.markdown(text + ".")
        runs_note = f"{n_runs} run{'s' if n_runs > 1 else ''}"
        st.plotly_chart(charts.settings_explored(scores, chosen, MODEL_LABELS,
                                                 f"Validation {metric} ({scope}, mean of {runs_note}) — lower is "
                                                 "better", metric, order=MODEL_ORDER, selected=model),
                        key=chart_key("settings"), width="stretch")
        st.caption(f"Each dot is one setting, scored on validation {metric} averaged over the {runs_note} chosen in "
                   "the sidebar. Blue: the setting that was chosen (on all six runs) and is shown everywhere else. "
                   "Hover for the setting.")
        effects = setting_effects(scores)
        spans = sorted(effects, key=lambda e: max(e["median"]) - min(e["median"]), reverse=True)
        strongest = spans[0]
        worst_value = strongest["values"][int(np.argmax(strongest["median"]))]
        weakest = spans[-1]
        weak_span = max(weakest["median"]) - min(weakest["median"])
        st.markdown(f"**{strongest['name'].capitalize()} matters most: {worst_value} is worst** "
                    f"(median {max(strongest['median']):.2f} vs {min(strongest['median']):.2f}); "
                    f"{weakest['name']} {'hardly matters' if weak_span < 0.02 else 'matters least'} "
                    f"({weak_span:.2f} between its values).")
        st.plotly_chart(charts.setting_effects(effects, metric), key=chart_key("effects"), width="stretch")
        st.caption(f"Each panel: median validation {metric} of all settings (all models) that use a value; bar = "
                   "middle half of those settings; dark dot = clearly worst value (> 0.05 above the best). Settings "
                   "were sampled together, so one panel does not hold the others fixed.")

if bundle["history"] is not None and seed_choice != "all":
    # One run per split type: only when a single seed is chosen in the sidebar (Run details).
    curves = select_runs(bundle["history"][bundle["history"].model == model])
    validated = select_runs(runs[(runs.model == model) & (runs.partition == "validation")])
    best_epochs = {(r.split_type, r.seed): int(r.best_epoch) for r in validated.itertuples()}
    kept = " · ".join(f"{r.split_type} kept epoch {r.best_epoch}, validation RMSE {r.rmse:.2f}"
                      for r in validated.itertuples())
    st.markdown(f"**Training of {MODEL_LABELS[model]}, seed {seed_choice}:** {kept}")
    st.plotly_chart(charts.training_curves(curves, best_epochs, split_types, seed_choice), key=chart_key("curves"),
                    width="stretch")
    st.caption("Each run trains until its validation error has not improved for "
               f"{TRAINING_PATIENCE} epochs (shaded), then the epoch with the lowest validation error is kept. "
               "The training line is measured during training with dropout on, so it reads higher than the "
               "kept checkpoint's training RMSE.")
elif bundle["history"] is not None:
    st.caption("Training curves: pick a seed under *Run details* in the sidebar.")

# ---------- headline numbers ----------

esol_rmse = rmse(focus.esol_prediction - focus.measured_log_s)
model_rmse = rmse(focus.error)
st.subheader(f"Overall accuracy of {MODEL_LABELS[model]}{' for this group' if state.group else ''}", anchor="accuracy")
cols = st.columns([1, 1, 1, 1.4])
cols[0].metric("RMSE (log S)", f"{model_rmse:.2f}", f"{model_rmse - esol_rmse:+.2f} vs ESOL equation",
               delta_color="inverse")
cols[1].metric("MAE (log S)", f"{focus.abs_error.mean():.2f}")
cols[2].metric("Within ±0.5 log S", f"{(focus.abs_error <= 0.5).mean():.0%}")
with cols[3]:
    worst = focus.loc[focus.abs_error.idxmax()]
    best = focus.loc[focus.abs_error.idxmin()]
    st.button(f"Largest error · {worst.compound_id.strip()} ({worst.error:+.2f})", on_click=select_row,
              args=(worst.row_key,), width="stretch", help=f"{worst.run_label}. Selects it in every chart.")
    st.button(f"Smallest error · {best.compound_id.strip()} ({best.error:+.2f})", on_click=select_row,
              args=(best.row_key,), width="stretch", help=f"{best.run_label}. Selects it in every chart.")
if state.group:
    st.button(f"✕ Clear group: {state.group['label']}", on_click=clear_group)

overall = rmse(run.error)

# ---------- prediction quality ----------

edges = np.arange(np.floor(run.measured_log_s.min()), np.ceil(run.measured_log_s.max()) + 1, 1.0)
by_bin = run.groupby(pd.cut(run.measured_log_s, edges), observed=True).error.agg(["mean", "size"])
by_bin = by_bin[by_bin["size"] >= 10]
low_end, high_end = by_bin.iloc[0], by_bin.iloc[-1]
pulled = low_end["mean"] > 0 > high_end["mean"]
ESOL_TERMS = ["logp", "molecular_weight", "aromatic_fraction", "rotatable_bonds"]  # the ESOL equation's inputs


def four_property_summary(frame: pd.DataFrame) -> dict:
    """Per run: fit the GNN's predictions and the measured values linearly on the four ESOL properties.
    explained: share of the GNN's predictions the four properties account for; rmse_linear: the GNN's RMSE
    with only that part. Averaged over runs."""
    stats = []
    for _, g in frame.groupby(["split_type", "seed"]):
        design = np.column_stack([np.ones(len(g)), g[ESOL_TERMS].to_numpy()])
        fit = design @ np.linalg.lstsq(design, g.predicted_log_s.to_numpy(), rcond=None)[0]
        stats.append({"explained": 1 - np.var(g.predicted_log_s.to_numpy() - fit) / np.var(g.predicted_log_s),
                      "rmse_linear": rmse(fit - g.measured_log_s.to_numpy()), "rmse": rmse(g.error)})
    return pd.DataFrame(stats).mean().to_dict()


left, right = st.columns(2)
with left:
    st.subheader("Predicted vs measured solubility", anchor="points")
    view = st.radio("View", ["Predicted vs measured", "GNN vs ESOL equation error"], horizontal=True, key="view",
                    label_visibility="collapsed")
    if view == "Predicted vs measured":
        figure = charts.parity(run, state.row_key, group_keys)
        note = "Grey band: within ±0.5 log S."
    else:
        figure = charts.error_vs_esol(run, state.row_key, group_keys)
        share = charts.quadrant_shares(focus.error, focus.esol_prediction - focus.measured_log_s)
        fixes, breaks = share["only GNN right"], share["only ESOL right"]
        name = MODEL_LABELS[model]
        lead = (f"{name} fixes the equation far more often than it breaks it" if fixes >= 1.5 * breaks
                else f"{name} fixes the equation somewhat more often than it breaks it" if fixes >= 1.15 * breaks
                else f"The equation beats {name} far more often than the reverse" if breaks >= 1.5 * fixes
                else f"The equation beats {name} somewhat more often than the reverse" if breaks >= 1.15 * fixes
                else f"{name} and the equation each win about equally often")
        st.markdown(f"**{lead}{' in this group' if state.group else ''}:** only {MODEL_LABELS[model]} within "
                    f"±0.5 log S for {fixes:.0%} of predictions, only the equation for {breaks:.0%}; both right "
                    f"{share['both right']:.0%}, both wrong {share['both wrong']:.0%}.")
        note = ("Grey bands: within ±0.5 log S. Outside both bands: both methods are wrong, so the molecule itself is "
                "often unusual (or its measurement is).")
    st.plotly_chart(figure, key=chart_key("points"), on_select=lambda: on_scatter("points"),
                    selection_mode=("points", "box", "lasso"), width="stretch")
    st.caption(f"{len(run)} points. {note}")
    if view != "Predicted vs measured" and run.groupby(["split_type", "seed"]).size().min() >= 30:
        four = four_property_summary(run)
        follows = ("mostly follows" if four["explained"] >= 0.6 else
                   "partly follows" if four["explained"] >= 0.3 else "hardly follows")
        gain = four["rmse_linear"] - four["rmse"]
        rest = (f"The rest makes it better: with only the four-property part its RMSE would be "
                f"{four['rmse_linear']:.2f} instead of {four['rmse']:.2f}." if gain > 0.05 else
                f"The rest adds little: with only the four-property part its RMSE would be "
                f"{four['rmse_linear']:.2f} (now {four['rmse']:.2f}).")
        st.markdown(f"**{MODEL_LABELS[model]} {follows} the ESOL equation's four properties:** it sees only atoms "
                    f"and bonds, yet logP, molecular weight, aromatic proportion and rotatable bonds explain "
                    f"{four['explained']:.0%} of its predictions here. {rest}")
with right:
    st.subheader("Error across the solubility range", anchor="range")

    def describe(interval, mean):
        return f"log S {interval.left:g} to {interval.right:g} predicted {'too soluble' if mean > 0 else 'too insoluble'} ({mean:+.2f})"
    st.markdown(f"**{'Predictions are pulled toward the middle: ' if pulled else ''}"
                f"{describe(by_bin.index[0], low_end['mean'])}; {describe(by_bin.index[-1], high_end['mean'])}**")
    n_low = int((molecules.measured_log_s <= by_bin.index[0].right).sum())
    n_high = int((molecules.measured_log_s > by_bin.index[-1].left).sum())
    sparse = max(n_low, n_high) / len(molecules) < 0.05
    st.markdown(f"{'Few examples at the ends: only ' if sparse else ''}{n_low} of {len(molecules)} molecules in the "
                f"whole dataset have log S ≤ {by_bin.index[0].right:g}, and {n_high} have log S > "
                f"{by_bin.index[-1].left:g}.")
    notes = [(float(run.measured_log_s[pd.cut(run.measured_log_s, edges) == iv].median()), float(b["mean"]),
              f"{b['mean']:+.2f} {'too soluble' if b['mean'] > 0 else 'too insoluble'}")
             for iv, b in ((by_bin.index[0], low_end), (by_bin.index[-1], high_end)) if abs(b["mean"]) >= 0.3]
    st.plotly_chart(charts.residuals(run, state.row_key, group_keys, MEASUREMENT_NOISE, by_split=both_splits,
                                     notes=notes),
                    key=chart_key("residuals"),
                    on_select=lambda: on_scatter("residuals"), selection_mode=("points", "box", "lasso"),
                    width="stretch")
    st.caption(f"Teal: mean error per log S unit{SPLIT_NOTE}. Grey band: typical measurement noise "
               f"(±{MEASUREMENT_NOISE}).")
st.caption("On any scatter plot: click a point to inspect the molecule. To select a group, pick the box or lasso "
           "tool in the chart's toolbar (top right) and drag; the selection then filters the whole page.")

# ---------- which molecules are hard ----------


def characteristic_groups(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    kind = CHARACTERISTICS[column][1]
    if kind == "groups":
        rows = [{"group": c[3:], "molecules": int(frame[c].sum()), "bias": frame.error[frame[c]].mean(),
                 "rmse": rmse(frame.error[frame[c]])} for c in FG_COLUMNS if frame[c].any()]
        return pd.DataFrame(rows)
    labels = pd.Series(characteristic_bins(frame[column], kind), index=frame.index)
    table = frame.assign(group=labels).groupby("group", observed=True)
    out = table.agg(molecules=("error", "size"), bias=("error", "mean")).reset_index()
    out["rmse"] = table.error.apply(rmse).values
    if both_splits:  # same groups, RMSE per split type
        for s in split_types:
            part = frame.split_type == s
            per = frame[part].assign(group=labels[part]).groupby("group", observed=False).error.apply(rmse)
            out[f"rmse_{s}"] = per.reindex(out.group).values
    out["group"] = out.group.astype(str)
    return out


# Small multiples of RMSE per group for every ordered characteristic; functional groups as sorted bars.
overview_rows, panels = [], []
for column, (label, kind, _) in CHARACTERISTICS.items():
    if kind == "groups":
        continue
    groups = characteristic_groups(run, column)
    groups = groups[groups.molecules >= 5].reset_index(drop=True)
    if len(groups) < 2:
        continue
    low, high = groups.loc[groups.rmse.idxmin()], groups.loc[groups.rmse.idxmax()]
    overview_rows.append({"key": column, "name": SHORT_NAMES[column], "low": low.rmse, "high": high.rmse,
                          "low_group": low.group, "high_group": high.group, "range": high.rmse - low.rmse})
    panels.append({"key": column, "kind": kind, "name": SHORT_NAMES[column], "groups": groups,
                   "range": high.rmse - low.rmse})
overview = pd.DataFrame(overview_rows)
panels.sort(key=lambda p: p["range"], reverse=True)
top = overview.loc[overview.range.idxmax()]
if state.characteristic not in set(overview.key):
    state.characteristic = None
shown = state.characteristic or top.key


def show_detail(column: str) -> None:
    label, kind, _ = CHARACTERISTICS[column]
    row = overview[overview.key == column].iloc[0]
    st.markdown(f"**{label}** · hardest: {row.high_group} (RMSE {row.high:.2f}) · "
                f"easiest: {row.low_group} ({row.low:.2f})")
    if kind == "quantile":
        figure = charts.numeric_detail(run, column, label, state.row_key, group_keys, overall)
        st.plotly_chart(figure, key=chart_key("detail"), on_select=lambda: on_scatter("detail"),
                        selection_mode=("points", "box", "lasso"), width="stretch")
        st.caption("Each dot is a molecule. Teal: RMSE per fifth of the molecules. "
                   "Box-select a range to make it the group.")
    elif kind == "count":
        labels = pd.Series(characteristic_bins(run[column], kind), index=run.index)
        order = [str(c) for c in labels.cat.categories if (labels == c).any()]
        figure = charts.count_detail(run, labels.astype(str), order, label, state.row_key, group_keys, overall)
        st.plotly_chart(figure, key=chart_key("detail"), on_select=lambda: on_scatter("detail"),
                        selection_mode=("points", "box", "lasso"), width="stretch")
        st.caption("Each dot is a molecule. Box: spread of errors per count. Teal: RMSE per count. "
                   "Box-select points to make a group.")


def show_functional_groups() -> None:
    groups = characteristic_groups(run, "functional_groups")
    marked = {c[3:] for c in FG_COLUMNS if selected_row is not None and selected_row[c]}
    active = state.group["value"] if state.group and state.group["kind"] == "functional_groups" else None
    st.plotly_chart(charts.functional_groups(groups, overall, active, marked), key=chart_key("fg"),
                    on_select=on_functional_group_click, selection_mode="points", width="stretch")
    st.caption("A molecule with several groups counts in each. Click a bar to focus on it; click again to clear. "
               "Orange outline: groups of the selected molecule.")


top_groups = next(p["groups"] for p in panels if p["key"] == top.key)
direction = ("rises" if top.high_group == top_groups.group.iloc[-1] and top.low_group == top_groups.group.iloc[0]
             else "falls" if top.high_group == top_groups.group.iloc[0] and top.low_group == top_groups.group.iloc[-1]
             else "changes")
st.subheader("Error by molecular characteristics", anchor="characteristics")
st.markdown(f"**Error {direction} most with {top['name'].lower()}: RMSE {top.low:.2f} ({top.low_group}) → "
            f"{top.high:.2f} ({top.high_group})**")
familiar = next((p for p in panels if p["key"] == "nearest_train_similarity"), None)
if familiar is not None and familiar["key"] != top.key:
    g = familiar["groups"]
    gap = g.rmse.iloc[0] - g.rmse.iloc[-1]
    lead = ("Unfamiliar molecules are harder" if gap > 0.1 else
            "Familiar molecules are harder" if gap < -0.1 else "Similarity to training hardly matters here")
    st.markdown(f"**{lead}:** RMSE {g.rmse.iloc[0]:.2f} for the least similar quarter vs "
                f"{g.rmse.iloc[-1]:.2f} for the most similar.")
st.plotly_chart(charts.characteristic_trends(panels, shown, overall), key=chart_key("overview"),
                on_select=on_overview_click, selection_mode="points", width="stretch")
st.caption("Each panel: RMSE per group, from low to high values, on the same scale. Rising line = harder for "
           "high values; flat line = hardly matters. Dotted: all molecules. Dot size: number of molecules. "
           + ("Solid line: random split, dashed line: scaffold split. " if both_splits else "") +
           "Click a panel's line for its detail below.")


def beyond_size(frame: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Spearman correlation of |error| with each size-related characteristic, raw and with the number of heavy
    atoms held fixed (partial, on ranks), per run (split type, seed) and averaged."""
    out = []
    for column in ("molecular_weight", "rings", "polar_surface_area"):
        raw, partial = [], []
        for _, g in frame.groupby(["split_type", "seed"]):
            r = g[[column, "abs_error", "heavy_atoms"]].rank()

            def residual(y):
                return y - np.polyval(np.polyfit(r.heavy_atoms, y, 1), r.heavy_atoms)
            raw.append(r[column].corr(r.abs_error))
            partial.append(float(np.corrcoef(residual(r[column]), residual(r.abs_error))[0, 1]))
        out.append((SHORT_NAMES[column], float(np.nanmean(raw)), float(np.nanmean(partial))))
    return out


if run.groupby(["split_type", "seed"]).size().min() >= 30:
    checks = [c for c in beyond_size(run) if abs(c[1]) >= 0.15]  # only characteristics that seem to matter
    gone = [f"{n.lower()} (ρ {a:.2f} → {b:.2f})" for n, a, b in checks if abs(b) < 0.1]
    kept = [f"{n.lower()} (ρ {a:.2f} → {b:.2f})" for n, a, b in checks if abs(b) >= 0.1]
    if gone or kept:
        text = "With the number of heavy atoms held fixed, "
        text += (f"{', '.join(gone)} lose{'s' if len(gone) == 1 else ''} {'its' if len(gone) == 1 else 'their'} "
                 f"effect — {'it is' if len(gone) == 1 else 'they are'} mostly molecule size again" if gone else "")
        text += ("; " if gone and kept else "")
        text += (f"{', '.join(kept)} still matter{'s' if len(kept) == 1 else ''} beyond size" if kept else "")
        st.caption(text + ". Spearman correlation with |error|, per run, averaged.")
fg_col, detail_col = st.columns(2)
with fg_col:
    fg = characteristic_groups(run, "functional_groups")
    fg = fg[fg.molecules >= 10].sort_values("rmse")
    st.markdown(f"**Functional groups: hardest with {fg.group.iloc[-1]}** (RMSE {fg.rmse.iloc[-1]:.2f}), "
                f"easiest with {fg.group.iloc[0]} ({fg.rmse.iloc[0]:.2f})")
    show_functional_groups()
with detail_col:
    show_detail(shown)

# ---------- hard for every model ----------

every = select_runs(predictions)
if partition != "all":
    every = every[every.partition == partition]
every = every.assign(row_key=every.split_type + "|" + every.seed.astype(str) + "|" + every.record_id.astype(str))
errors_by_model = every.pivot_table(index="row_key", columns="model", values="error")
errors_by_model = errors_by_model.dropna()[[m for m in models if m in errors_by_model.columns]]
if group_keys is not None:
    errors_by_model = errors_by_model[errors_by_model.index.isin(group_keys)]
LARGE = 1.0  # log S: well beyond the measurement noise
failing = (errors_by_model.abs() > LARGE).sum(axis=1)
n_models = errors_by_model.shape[1]
if len(errors_by_model) and failing.any():
    st.subheader("Hard for every model, or one model's mistake?", anchor="hard")
    most = int((failing >= n_models - 1).sum())
    single = int((failing == 1).sum())
    st.markdown(f"**{most} predictions are off by more than {LARGE:g} log S in at least {n_models - 1} of "
                f"{n_models} models; {single} fail in only one model.** Dark rows are molecules every architecture "
                "gets wrong; a single dark cell is one model's mistake.")
    ranked = errors_by_model.assign(_n=failing, _mae=errors_by_model.abs().mean(axis=1))
    ranked = ranked.sort_values(["_n", "_mae"], ascending=False).head(25)
    keys = ranked.index.tolist()
    info = run.set_index("row_key").reindex(keys)
    names = [f"{c.strip()} · {lbl}" if pooled else c.strip() for c, lbl in zip(info.compound_id, info.run_label)]
    matrix = ranked[errors_by_model.columns].rename(columns=MODEL_LABELS)
    st.plotly_chart(charts.hard_for_all(matrix, names, keys, state.row_key, MODEL_LABELS[model]),
                    key=chart_key("hard"), on_select=on_hard_click, selection_mode="points", width="stretch")
    st.caption(f"The 25 predictions with the most models off by more than {LARGE:g} log S (then by mean error). "
               "Red: predicted too soluble; blue: too insoluble. Blue frame: the model under investigation; "
               "orange frame: the selected molecule. Click a cell to inspect the molecule.")

# ---------- look-alike molecules ----------

TWIN_SIMILARITY = 0.6  # Tanimoto: the closest training molecule counts as a look-alike from here on
JUMP = 1.0  # log S: a solubility difference between look-alikes that counts as a cliff
twin_measured = molecules.set_index("record_id").measured_log_s
twins = run[run.nearest_train_similarity >= TWIN_SIMILARITY].copy()
twins["twin_measured"] = twin_measured.reindex(twins.nearest_train_record_id).to_numpy()
twins["measured_jump"] = twins.measured_log_s - twins.twin_measured
twins["predicted_jump"] = twins.predicted_log_s - twins.twin_measured
cliffs = twins[twins.measured_jump.abs() >= JUMP]
cliff_stats = None
if len(cliffs) >= 5:
    right_way = float((np.sign(cliffs.predicted_jump) == np.sign(cliffs.measured_jump)).mean())
    half_way = float((cliffs.predicted_jump / cliffs.measured_jump >= 0.5).mean())
    identical = cliffs[cliffs.nearest_train_similarity >= 0.999]
    cliff_stats = {"n": len(cliffs), "right_way": right_way, "half_way": half_way, "identical": identical}
    st.subheader("Look-alike molecules: does the model see the difference?", anchor="twins")
    lead = ("The model notices when look-alikes differ" if right_way >= 0.8 else
            "The model often misses differences between look-alikes" if right_way < 0.6 else
            "The model notices some differences between look-alikes")
    text = (f"**{lead}:** {len(cliffs)} {'predictions have' if pooled else 'molecules have'} a training look-alike "
            f"(similarity ≥ {TWIN_SIMILARITY:g}) whose solubility differs by ≥ {JUMP:g} log S. The model moves in the "
            f"right direction for {right_way:.0%} and covers at least half the jump for {half_way:.0%}.")
    if len(identical):
        example = identical.loc[identical.measured_jump.abs().idxmax()]
        twin_name = molecules.set_index("record_id").compound_id[example.nearest_train_record_id].strip()
        text += (f" {len(identical)} look identical to the fingerprint (similarity 1.00), e.g. "
                 f"{example.compound_id.strip()} vs {twin_name}: measured {example.measured_log_s:.2f} vs "
                 f"{example.twin_measured:.2f}, predicted {example.predicted_log_s:.2f}.")
    st.markdown(text)
    st.plotly_chart(charts.lookalikes(twins, JUMP, state.row_key, group_keys), key=chart_key("twins"),
                    on_select=lambda: on_scatter("twins"), selection_mode=("points", "box", "lasso"), width="stretch")
    st.caption(f"Each dot: a molecule and its closest training molecule (similarity ≥ {TWIN_SIMILARITY:g}). "
               "x: how much more soluble it really is than its look-alike; y: how much more the model predicts. "
               "On the dashed diagonal the model reproduces the difference; in the shaded corners it gets the "
               f"direction wrong. Faded: pairs that differ by less than {JUMP:g} log S. Click a dot; the molecule "
               "panel below shows both structures.")

# ---------- molecules ----------

st.subheader("Individual molecules", anchor="molecules")
table_col, mol_col = st.columns([1.9, 1])
with table_col:
    columns = ["row_key", "compound_id", "measured_log_s", "predicted_log_s", "error", "nearest_train_similarity"]
    if pooled:
        columns.insert(2, "run_label")
    table = focus.sort_values("abs_error", ascending=False)[columns].reset_index(drop=True)
    table["compound_id"] = table.compound_id.str.strip()
    st.dataframe(
        table, hide_index=True, width="stretch", height=420, key=chart_key("table"),
        on_select=lambda: on_table_select(table), selection_mode="single-row",
        column_config={"row_key": None, "compound_id": st.column_config.TextColumn("Compound", width="medium"),
                       "run_label": st.column_config.TextColumn("Run", width="small"),
                       "measured_log_s": st.column_config.NumberColumn("Measured", format="%.2f", width="small"),
                       "predicted_log_s": st.column_config.NumberColumn("Predicted", format="%.2f", width="small"),
                       "error": st.column_config.NumberColumn("Error", format="%+.2f", width="small"),
                       "nearest_train_similarity": st.column_config.NumberColumn(
                           "Similarity", format="%.2f", width="small",
                           help="Tanimoto similarity to the closest training molecule (1 = identical)")})
    st.caption(f"{len(table)} rows{' in the group' if state.group else ''}, largest error first. "
               "Select a row to inspect it.")
with mol_col:
    if selected_row is None:
        st.info("Select a molecule: click a point, a table row, or the largest/smallest error button.")
    else:
        r = selected_row
        st.markdown(f"#### {r.compound_id.strip()}")
        st.image(structure_svg(r.smiles), width="content")
        a, b, c = st.columns(3)
        a.metric("Measured", f"{r.measured_log_s:.2f}")
        b.metric("Predicted", f"{r.predicted_log_s:.2f}")
        c.metric("Error", f"{r.error:+.2f}")
        rank = int((run.abs_error > r.abs_error).sum()) + 1
        groups_present = ", ".join(c[3:] for c in FG_COLUMNS if r[c]) or "none of the listed groups"
        st.markdown(f"{r.run_label} · {r.partition} molecule · error rank **{rank} of {len(run)}**  \n"
                    f"ESOL equation {r.esol_prediction:.2f} ({r.esol_prediction - r.measured_log_s:+.2f}) · "
                    f"MW {r.molecular_weight:.0f} · logP {r.logp:.1f} · rings {r.rings}  \n"
                    f"Functional groups: {groups_present}")
        others = run[(run.record_id == r.record_id) & (run.row_key != r.row_key)]
        if len(others):
            st.markdown("Same molecule in other runs: "
                        + " · ".join(f"{o.run_label} {o.error:+.2f}" for o in others.itertuples()))
        neighbour = molecules[molecules.record_id == r.nearest_train_record_id].iloc[0]
        with st.expander(f"Closest training molecule: {neighbour.compound_id.strip()} "
                         f"(similarity {r.nearest_train_similarity:.2f}, measured {neighbour.measured_log_s:.2f})",
                         expanded=True):
            st.image(structure_svg(neighbour.smiles, 300, 200), width="content")

# ---------- finding cards (drawn at the top, computed last) ----------
# A guided start ("martini glass"): each card states one finding for the current selection and, when clicked,
# sets the page up to show its evidence (split type, group, characteristic or molecule) and scrolls there.


def apply_finding(card: str, changes: dict, anchor: str) -> None:
    if state.get("story_active") == card:  # second click: back to the overall picture
        state.story_active = None
        state.group, state.row_key, state.split_choice, state.view = None, None, "all", "Predicted vs measured"
        return
    state.story_active = card
    for key, value in changes.items():
        state[key] = value
    state.scroll_to = anchor


cards = []
cards.append({"id": "esol", "topic": "Against the published equation",
              "value": f"{model_rmse:.2f} vs {esol_rmse:.2f}",
              "text": (f"{MODEL_LABELS[model]} {'beats' if model_rmse < esol_rmse else 'does not beat'} the ESOL "
                       "equation (RMSE)"),
              "changes": {"view": "GNN vs ESOL equation error"}, "anchor": "points"})
both = predictions[(predictions.model == model) & predictions.seed.isin(seeds)]
both = both[both.partition == (partition if partition != "all" else default_partition)]
by_split = both.groupby("split_type").error.apply(rmse)
if {"random", "scaffold"} <= set(by_split.index):
    harder = by_split.scaffold > by_split.random + 0.02
    cards.append({"id": "scaffold", "topic": "Unseen ring cores",
                  "value": f"{by_split.random:.2f} → {by_split.scaffold:.2f}",
                  "text": "harder on the scaffold split" if harder else "about as hard as random molecules",
                  "changes": {"split_choice": "scaffold"}, "anchor": "comparison"})
high_keys = run.row_key[pd.Series(characteristic_bins(run[top.key], CHARACTERISTICS[top.key][1]),
                                  index=run.index).astype(str) == str(top.high_group)].tolist()
cards.append({"id": "characteristic", "topic": "Hardest characteristic",
              "value": f"{top.low:.2f} → {top.high:.2f}",
              "text": f"RMSE {direction} with {top['name'].lower()}",
              "changes": {"characteristic": top.key,
                          "group": {"kind": "selection", "keys": high_keys,
                                    "label": f"{top['name'].lower()} {top.high_group}"}},
              "anchor": "characteristics"})
if abs(low_end["mean"]) >= 0.3 or abs(high_end["mean"]) >= 0.3:
    ends = run.row_key[(run.measured_log_s <= by_bin.index[0].right) | (run.measured_log_s > by_bin.index[-1].left)]
    cards.append({"id": "extremes", "topic": "Solubility extremes",
                  "value": f"{low_end['mean']:+.2f} / {high_end['mean']:+.2f}",
                  "text": "pulled toward the middle" if pulled else "biased at the ends",
                  "changes": {"group": {"kind": "selection", "keys": ends.tolist(), "label": "solubility extremes"}},
                  "anchor": "range"})
if len(errors_by_model) and failing.any():
    hardest = ranked.index[0]
    cards.append({"id": "hard", "topic": "Hard for every model",
                  "value": f"{most}", "text": f"predictions off by > {LARGE:g} in ≥ {n_models - 1} of {n_models} models",
                  "changes": {"row_key": hardest}, "anchor": "hard"})
if cliff_stats is not None:
    cards.append({"id": "twins", "topic": "Look-alike molecules",
                  "value": f"{cliff_stats['right_way']:.0%}",
                  "text": "of solubility cliffs predicted in the right direction",
                  "changes": {"group": {"kind": "selection", "keys": cliffs.row_key.tolist(),
                                        "label": "solubility cliffs"}},
                  "anchor": "twins"})

with story:
    st.caption("Key findings for this selection. Click one to see its evidence; click again to go back.")
    for column, card in zip(st.columns(len(cards)), cards):
        with column.container(border=True):
            st.caption(card["topic"])
            st.markdown(f"<div style='font-size:1.55rem;font-weight:700;line-height:1.2'>{card['value']}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:0.9rem;min-height:2.6em'>{card['text']}</div>",
                        unsafe_allow_html=True)
            active = state.get("story_active") == card["id"]
            st.button("✓ Showing · back" if active else "Show me →", key=f"card_{card['id']}",
                      type="primary" if active else "secondary", width="stretch",
                      on_click=apply_finding, args=(card["id"], card["changes"], card["anchor"]))

if anchor := state.pop("scroll_to", None):
    # anchor is one of our fixed heading ids, never user input. st.html is not iframed, so `document` is the page.
    st.html(f"<script>setTimeout(() => {{ const el = document.getElementById('{anchor}');"
            "if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'}); }, 300);</script>",
            unsafe_allow_javascript=True)
