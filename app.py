"""Understanding Molecular Predictions: overall comparison → error patterns → one molecule.

Every block is linked through shared state:
  model    chosen by clicking a model in the comparison (or the sidebar)
  row_key  one prediction (split type | seed | molecule), chosen by clicking a point, a table row
           or the best/worst buttons
  group    a molecule group, chosen by clicking a bar (a solubility band, a characteristic range
           or a functional group)

Split type and seed default to "All": every chart then pools the matching runs (the overall
picture). Picking one split type or seed narrows every block, the comparison included.

Clicks are handled in callbacks, which run before the page is redrawn. After each click the
chart gets a fresh key, so its own selection highlight never lingers and clicking again works.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.data import (CHARACTERISTICS, MEASUREMENT_NOISE, MODEL_LABELS, PARTITION_LABELS,
                            characteristic_bins, data_folder, load_bundle, rmse, solubility_bands)
from dashboard.molecule import structure_svg

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")

bundle = load_bundle(str(data_folder()))
molecules, predictions, runs = bundle["molecules"], bundle["predictions"], bundle["runs"]
partitions = bundle["manifest"]["partitions"]
models = list(bundle["manifest"]["models"])
FG_COLUMNS = [c for c in molecules.columns if c.startswith("fg_") and molecules[c].any()]
state = st.session_state

PARAM_LABELS = {"hidden": "hidden size", "num_layers": "layers", "dropout": "dropout", "lr": "learning rate",
                "batch_size": "batch size", "weight_decay": "weight decay", "pooling": "pooling",
                "heads": "attention heads", "num_timesteps": "readout steps"}

# ---------- shared state and click callbacks ----------

state.setdefault("group", None)
state.setdefault("row_key", None)
state.setdefault("nonce", 0)


def chart_key(name: str) -> str:
    return f"{name}_{state.nonce}"


def clicked(name: str) -> list:
    widget = state.get(chart_key(name))
    return widget["selection"]["points"] if widget else []


def on_model_click() -> None:
    if points := clicked("comparison"):
        state.model = state.model_select = points[0]["customdata"]
        state.group = None
    state.nonce += 1


def on_model_select() -> None:
    state.model = state.model_select
    state.group = None


def on_point_click(name: str) -> None:
    if points := clicked(name):
        state.row_key = str(points[0]["customdata"][0])
    state.nonce += 1


def on_group_click(name: str, kind: str, label_prefix: str) -> None:
    if points := clicked(name):
        value = str(points[0]["customdata"])
        same = state.group and state.group["kind"] == kind and state.group["value"] == value
        state.group = None if same else {"kind": kind, "value": value, "label": f"{label_prefix}{value}"}
    state.nonce += 1


def on_table_select(table: pd.DataFrame) -> None:
    widget = state.get(chart_key("table"))
    rows = widget["selection"]["rows"] if widget else []
    if rows:
        state.row_key = table.iloc[rows[0]].row_key
    state.nonce += 1


def select_row(row_key: str) -> None:
    state.row_key = row_key


def clear_group() -> None:
    state.group = None


def group_labels(frame: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "band":
        return solubility_bands(frame.measured_log_s).astype(str)
    return pd.Series(characteristic_bins(frame[kind], CHARACTERISTICS[kind][1]), index=frame.index).astype(str)


def group_members(frame: pd.DataFrame, group: dict) -> set:
    """A group is a rule, re-applied to whatever predictions are shown."""
    if group["kind"] == "functional_groups":
        return set(frame.row_key[frame[f"fg_{group['value']}"]])
    return set(frame.row_key[group_labels(frame, group["kind"]) == group["value"]])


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
    split_choice = st.radio("Split type", ["all", "random", "scaffold"], horizontal=True,
                            format_func=lambda s: "All" if s == "all" else s.capitalize(),
                            help="All: both split types pooled. Scaffold: validation and test molecules have "
                                 "ring cores never seen in training.")
    seed_choice = st.radio("Seed", ["all", 0, 1, 2], horizontal=True,
                           format_func=lambda s: "All" if s == "all" else str(s),
                           help="All: the three repeats pooled. Repeat k uses split file seed-k and training seed k.")
    if "model" not in state:
        judged = runs[runs.partition == default_partition]
        state.model = state.model_select = judged.groupby("model").rmse.mean().idxmin()
    st.selectbox("Model", models, key="model_select", format_func=MODEL_LABELS.get, on_change=on_model_select)
    st.caption(f"Data: `{bundle['manifest']['experiment']}` experiment · settings chosen on validation RMSE.")

split_types = ["random", "scaffold"] if split_choice == "all" else [split_choice]
seeds = [0, 1, 2] if seed_choice == "all" else [seed_choice]
model = state.model


def select_runs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.split_type.isin(split_types) & frame.seed.isin(seeds)]


run = select_runs(predictions[predictions.model == model])
if partition != "all":
    run = run[run.partition == partition]
run = run.merge(molecules.drop(columns=["measured_log_s"]), on="record_id")
run["row_key"] = run.split_type + "|" + run.seed.astype(str) + "|" + run.record_id.astype(str)
run["run_label"] = run.split_type + " · seed " + run.seed.astype(str)
pooled = len(split_types) * len(seeds) > 1

group_keys = group_members(run, state.group) if state.group else None
if group_keys is not None and not group_keys:
    state.group, group_keys = None, None  # the rule matches nothing here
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

# ---------- ① model comparison ----------

st.subheader("① Which model predicts best?")
comparison_partition = partition if partition != "all" else default_partition
part_runs = select_runs(runs[runs.partition == comparison_partition])
summary = part_runs.groupby(["model", "split_type"]).rmse.agg(rmse_mean="mean", rmse_sd="std").reset_index()
summary["rmse_sd"] = summary.rmse_sd.fillna(0)
reference = {}
for s in split_types:
    judged = predictions[(predictions.model == model) & (predictions.split_type == s)
                         & predictions.seed.isin(seeds) & (predictions.partition == comparison_partition)]
    judged = judged.merge(molecules[["record_id", "esol_prediction"]], on="record_id")
    reference[s] = float(np.mean([rmse(g.esol_prediction - g.measured_log_s) for _, g in judged.groupby("seed")]))
st.plotly_chart(charts.model_comparison(summary, model, reference, MODEL_LABELS, split_types),
                key=chart_key("comparison"), on_select=on_model_click, selection_mode="points", width="stretch")

model_runs = select_runs(runs[(runs.model == model) & (runs.partition == comparison_partition)])
first = model_runs.iloc[0]
settings = json.loads(first.params)
chips = " · ".join(f"{PARAM_LABELS.get(k, k)} **{v:g}**" if isinstance(v, (int, float)) else
                   f"{PARAM_LABELS.get(k, k)} **{v}**" for k, v in sorted(settings.items()))
if len(model_runs) == 1:
    training = f"best epoch **{first.best_epoch}** of {first.epochs_run}"
else:
    training = (f"best epoch **{model_runs.best_epoch.min()}–{model_runs.best_epoch.max()}** "
                f"(median {model_runs.best_epoch.median():.0f}) over {len(model_runs)} runs")
st.markdown(f"**{MODEL_LABELS[model]} settings:** {chips} · **{first.parameter_count / 1000:.0f}k** parameters  \n"
            f"Training ({scope}): {training} · training stops 40 epochs after the best")
spread = "mean ± sd over 3 seeds" if seed_choice == "all" else f"seed {seed_choice} only"
st.caption(f"RMSE on {labels_for[comparison_partition].lower()} molecules, {spread}. "
           "Click a model to investigate it below.")

# ---------- ② headline numbers ----------

st.subheader(f"② How good is {MODEL_LABELS[model]}{' for this group' if state.group else ''}?")
esol_rmse = rmse(focus.esol_prediction - focus.measured_log_s)
model_rmse = rmse(focus.error)
cols = st.columns([1, 1, 1, 1.6])
cols[0].metric("RMSE (log S)", f"{model_rmse:.2f}", f"{model_rmse - esol_rmse:+.2f} vs ESOL equation",
               delta_color="inverse")
cols[1].metric("MAE (log S)", f"{focus.abs_error.mean():.2f}")
cols[2].metric("Within ±0.5 log S", f"{(focus.abs_error <= 0.5).mean():.0%}")
with cols[3]:
    worst = focus.loc[focus.abs_error.idxmax()]
    best = focus.loc[focus.abs_error.idxmin()]
    suffix = (lambda r: f", {r.run_label}") if pooled else (lambda r: "")
    st.button(f"Largest error: {worst.compound_id.strip()} ({worst.error:+.2f}{suffix(worst)})", on_click=select_row,
              args=(worst.row_key,), width="stretch", help="Select this molecule in every chart")
    st.button(f"Smallest error: {best.compound_id.strip()} ({best.error:+.2f}{suffix(best)})", on_click=select_row,
              args=(best.row_key,), width="stretch", help="Select this molecule in every chart")
if state.group:
    st.button(f"✕ Clear group filter: {state.group['label']}", on_click=clear_group)
if pooled:
    st.caption("Pooled over runs: a molecule judged in several runs appears once per run.")


def summarize_groups(frame: pd.DataFrame, labels) -> pd.DataFrame:
    table = frame.assign(group=np.asarray(labels)).groupby("group", observed=False)
    out = table.agg(molecules=("error", "size"), bias=("error", "mean")).reset_index()
    out["rmse"] = table.error.apply(rmse).values
    return out[out.molecules > 0]


def functional_group_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in FG_COLUMNS:
        part = frame[frame[column]]
        if len(part):
            rows.append({"group": column[3:], "molecules": len(part), "bias": part.error.mean(),
                         "rmse": rmse(part.error)})
    return pd.DataFrame(rows).sort_values("rmse", ascending=False)


def finding(groups: pd.DataFrame, overall: float, noun: str) -> str:
    candidates = groups[groups.molecules >= 5]
    if candidates.empty:
        return noun
    worst_group = candidates.loc[candidates.rmse.idxmax()]
    direction = "predicted too soluble" if worst_group.bias > 0 else "predicted too insoluble"
    return (f"Largest errors for {noun} {worst_group.group}: RMSE {worst_group.rmse:.2f} vs {overall:.2f} "
            f"overall, mostly {direction}")


overall = rmse(run.error)

# ---------- ③ parity + error by measured solubility ----------

left, right = st.columns([1.1, 1])
with left:
    st.subheader("③ How close are the predictions?")
    view = st.radio("View", ["Predicted vs measured", "GNN vs ESOL equation error"], horizontal=True,
                    label_visibility="collapsed")
    if view == "Predicted vs measured":
        figure = charts.parity(run, state.row_key, group_keys)
        note = "Grey band: within ±0.5 log S."
    else:
        figure = charts.error_vs_esol(run, state.row_key, group_keys)
        note = ("Top-right / bottom-left: GNN and ESOL equation wrong in the same direction, which hints at the "
                "measurement or a genuinely hard molecule.")
    st.plotly_chart(figure, key=chart_key("points"), on_select=lambda: on_point_click("points"),
                    selection_mode="points", width="stretch")
    st.caption(f"{len(run)} points in view. {note} Click a point to inspect the molecule.")
with right:
    band_labels = solubility_bands(run.measured_log_s)
    bands = summarize_groups(run, band_labels)
    st.subheader("Error by measured solubility")
    st.markdown(f"**{finding(bands, overall, 'log S')}**")
    marked = str(band_labels[run.row_key == state.row_key].iloc[0]) if selected_row is not None else None
    active = state.group["value"] if state.group and state.group["kind"] == "band" else None
    st.plotly_chart(charts.group_errors(bands, overall, active, marked, "Measured log S", MEASUREMENT_NOISE),
                    key=chart_key("bands"), on_select=lambda: on_group_click("bands", "band", "log S "),
                    selection_mode="points", width="stretch")
    st.caption("↑/↓ under each bar: mean error direction (↑ predicted too soluble). "
               "Click a bar to focus on that group; click again to clear.")

# ---------- ④ error by molecular characteristic ----------

st.subheader("④ Which kinds of molecules are hard?")
column = st.selectbox("Characteristic", list(CHARACTERISTICS), format_func=lambda c: CHARACTERISTICS[c][0],
                      label_visibility="collapsed")
label, kind = CHARACTERISTICS[column]
short = label.split(" (")[0]
if kind == "groups":
    groups = functional_group_table(run)
    marked = {c[3:] for c in FG_COLUMNS if selected_row is not None and selected_row[c]}
    noun = "molecules with a"
else:
    bins = group_labels(run, column)
    groups = summarize_groups(run, bins)
    marked = str(bins[run.row_key == state.row_key].iloc[0]) if selected_row is not None else None
    noun = short.lower()
st.markdown(f"**{finding(groups, overall, noun)}**")
active = state.group["value"] if state.group and state.group["kind"] == column else None
st.plotly_chart(charts.group_errors(groups, overall, active, marked, label, MEASUREMENT_NOISE),
                key=chart_key(f"char_{column}"),
                on_select=lambda: on_group_click(f"char_{column}", column, f"{short}: "),
                selection_mode="points", width="stretch")
st.caption(("A molecule can have several functional groups and then counts in each bar. " if kind == "groups" else "")
           + "Click a bar to focus on that group; click again to clear. Outlined: contains the selected molecule.")

# ---------- ⑤ molecules ----------

st.subheader("⑤ Individual molecules")
table_col, detail_col = st.columns([1.2, 1])
with table_col:
    columns = ["row_key", "compound_id", "measured_log_s", "predicted_log_s", "error", "nearest_train_similarity"]
    if pooled:
        columns.insert(2, "run_label")
    table = focus.sort_values("abs_error", ascending=False)[columns].reset_index(drop=True)
    st.dataframe(
        table, hide_index=True, width="stretch", height=420, key=chart_key("table"),
        on_select=lambda: on_table_select(table), selection_mode="single-row",
        column_config={"row_key": None, "compound_id": "Compound", "run_label": "Run",
                       "measured_log_s": st.column_config.NumberColumn("Measured", format="%.2f"),
                       "predicted_log_s": st.column_config.NumberColumn("Predicted", format="%.2f"),
                       "error": st.column_config.NumberColumn("Error", format="%+.2f"),
                       "nearest_train_similarity": st.column_config.ProgressColumn(
                           "Similarity to training", min_value=0, max_value=1, format="%.2f")})
    st.caption(f"{len(table)} rows{' in the group' if state.group else ''}, largest error first. "
               "Select a row to inspect it.")
with detail_col:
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
            st.markdown("Also in view: " + " · ".join(f"{o.run_label} {o.error:+.2f}" for o in others.itertuples()))
        neighbour = molecules[molecules.record_id == r.nearest_train_record_id].iloc[0]
        with st.expander(f"Closest training molecule: {neighbour.compound_id.strip()} "
                         f"(similarity {r.nearest_train_similarity:.2f}, measured {neighbour.measured_log_s:.2f})"):
            st.image(structure_svg(neighbour.smiles, 300, 200), width="content")
