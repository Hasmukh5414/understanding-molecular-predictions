"""Understanding Molecular Predictions: overall comparison → error patterns → one molecule.

Every block is linked through three pieces of shared state:
  model      chosen by clicking a model in the comparison (or the sidebar)
  record_id  one molecule, chosen by clicking a parity point, a table row or the best/worst buttons
  group      a molecule group, chosen by clicking a bar (a solubility band or a characteristic range)

Clicks are handled in callbacks, which run before the page is redrawn. After each
click the chart gets a fresh key, so its own selection highlight never lingers and
clicking the same item again works.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.data import (CHARACTERISTICS, MODEL_LABELS, PARTITION_LABELS, characteristic_bins, data_folder,
                            load_bundle, rmse, solubility_bands)
from dashboard.molecule import structure_svg

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")

bundle = load_bundle(str(data_folder()))
molecules, predictions, runs = bundle["molecules"], bundle["predictions"], bundle["runs"]
partitions = bundle["manifest"]["partitions"]
models = list(bundle["manifest"]["models"])
state = st.session_state

PARAM_LABELS = {"hidden": "hidden size", "num_layers": "layers", "dropout": "dropout", "lr": "learning rate",
                "batch_size": "batch size", "weight_decay": "weight decay", "pooling": "pooling",
                "heads": "attention heads", "num_timesteps": "readout steps"}

# ---------- shared state and click callbacks ----------

state.setdefault("group", None)
state.setdefault("record_id", None)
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


def on_molecule_click() -> None:
    if points := clicked("parity"):
        state.record_id = int(points[0]["customdata"][0])
    state.nonce += 1


def on_group_click(name: str, kind: str, label_prefix: str) -> None:
    if points := clicked(name):
        value = points[0]["customdata"]
        same = state.group and state.group["kind"] == kind and state.group["value"] == value
        state.group = None if same else {"kind": kind, "value": value, "label": f"{label_prefix}{value}"}
    state.nonce += 1


def on_table_select(table: pd.DataFrame) -> None:
    widget = state.get(chart_key("table"))
    rows = widget["selection"]["rows"] if widget else []
    if rows:
        state.record_id = int(table.iloc[rows[0]].record_id)
    state.nonce += 1


def select_molecule(record_id: int) -> None:
    state.record_id = int(record_id)


def clear_group() -> None:
    state.group = None


def group_members(frame: pd.DataFrame, group: dict) -> set:
    """A group is a rule, re-applied to whatever molecules are shown."""
    if group["kind"] == "band":
        labels = solubility_bands(frame.measured_log_s).astype(str)
    else:
        labels = pd.Series(characteristic_bins(frame[group["kind"]], CHARACTERISTICS[group["kind"]][1]),
                           index=frame.index).astype(str)
    return set(frame.record_id[labels == group["value"]])


# ---------- sidebar: which run and which molecules ----------

partition_options = partitions[::-1] + ["all"]
labels_for = {**PARTITION_LABELS, "all": "All molecules"}
with st.sidebar:
    st.header("Settings")
    default_partition = "test" if "test" in partitions else "validation"
    partition = st.radio("Molecules", partition_options, index=partition_options.index(default_partition),
                         format_func=labels_for.get,
                         help="Judge the model on molecules it did not train on (test or validation). "
                              "'All' also includes training molecules, which the model has already seen.")
    split_type = st.radio("Split type", ["random", "scaffold"], format_func=str.capitalize, horizontal=True,
                          help="Scaffold: validation and test molecules have ring cores never seen in training.")
    seed = st.radio("Seed", [0, 1, 2], horizontal=True,
                    help="Repeat k uses split file seed-k and training seed k.")
    if "model" not in state:
        judged = runs[(runs.partition == default_partition) & (runs.split_type == "random")]
        state.model = state.model_select = judged.groupby("model").rmse.mean().idxmin()
    st.selectbox("Model", models, key="model_select", format_func=MODEL_LABELS.get, on_change=on_model_select)
    st.caption(f"Data: `{bundle['manifest']['experiment']}` experiment · settings chosen on validation RMSE.")

model = state.model
run = predictions[(predictions.model == model) & (predictions.split_type == split_type) & (predictions.seed == seed)]
if partition != "all":
    run = run[run.partition == partition]
run = run.merge(molecules.drop(columns=["measured_log_s"]), on="record_id")

group_ids = group_members(run, state.group) if state.group else None
if group_ids is not None and not group_ids:
    state.group, group_ids = None, None  # the rule matches nothing here
focus = run[run.record_id.isin(group_ids)] if group_ids is not None else run
if state.record_id is not None and not (run.record_id == state.record_id).any():
    state.record_id = None
selected_row = run[run.record_id == state.record_id].iloc[0] if state.record_id is not None else None

st.title("Understanding Molecular Predictions")
status = (f"**{MODEL_LABELS[model]}** · {split_type} split, seed {seed} · "
          f"{labels_for[partition].lower()} ({len(run)} molecules)")
if state.group:
    status += f" · group **{state.group['label']}** ({len(focus)})"
if selected_row is not None:
    status += f" · molecule **{selected_row.compound_id}**"
st.markdown(status)

# ---------- ① model comparison ----------

st.subheader("① Which model predicts best?")
comparison_partition = partition if partition != "all" else default_partition
part_runs = runs[runs.partition == comparison_partition]
summary = part_runs.groupby(["model", "split_type"]).rmse.agg(rmse_mean="mean", rmse_sd="std").reset_index()
reference = {}
for s in ("random", "scaffold"):
    judged = predictions[(predictions.model == model) & (predictions.split_type == s)
                         & (predictions.partition == comparison_partition)]
    judged = judged.merge(molecules[["record_id", "esol_prediction"]], on="record_id")
    reference[s] = float(np.mean([rmse(g.esol_prediction - g.measured_log_s) for _, g in judged.groupby("seed")]))
st.plotly_chart(charts.model_comparison(summary, model, reference, MODEL_LABELS), key=chart_key("comparison"),
                on_select=on_model_click, selection_mode="points", width="stretch")

this_run = runs[(runs.model == model) & (runs.split_type == split_type) & (runs.seed == seed)].iloc[0]
settings = json.loads(this_run.params)
chips = " · ".join(f"{PARAM_LABELS.get(k, k)} **{v:g}**" if isinstance(v, (int, float)) else
                   f"{PARAM_LABELS.get(k, k)} **{v}**" for k, v in sorted(settings.items()))
model_runs = runs[(runs.model == model) & (runs.partition == comparison_partition)]
st.markdown(f"**{MODEL_LABELS[model]} settings:** {chips} · **{this_run.parameter_count / 1000:.0f}k** parameters  \n"
            f"Training ({split_type}, seed {seed}): best epoch **{this_run.best_epoch}** of {this_run.epochs_run} "
            f"(training stops 40 epochs after the best) · across all 6 runs best epoch "
            f"{model_runs.best_epoch.min()}–{model_runs.best_epoch.max()}")
st.caption(f"Mean ± sd over 3 seeds on {labels_for[comparison_partition].lower()} molecules. "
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
    st.button(f"Largest error: {worst.compound_id} ({worst.error:+.2f})", on_click=select_molecule,
              args=(worst.record_id,), width="stretch", help="Select this molecule in every chart")
    st.button(f"Smallest error: {best.compound_id} ({best.error:+.2f})", on_click=select_molecule,
              args=(best.record_id,), width="stretch", help="Select this molecule in every chart")
if state.group:
    st.button(f"✕ Clear group filter: {state.group['label']}", on_click=clear_group)


def grouped(frame: pd.DataFrame, labels) -> pd.DataFrame:
    table = frame.assign(group=np.asarray(labels)).groupby("group", observed=False)
    out = table.agg(molecules=("error", "size"), bias=("error", "mean")).reset_index()
    out["rmse"] = table.error.apply(rmse).values
    return out[out.molecules > 0]


def finding(groups: pd.DataFrame, overall: float, noun: str) -> str:
    candidates = groups[groups.molecules >= 5]
    if candidates.empty:
        return noun
    worst_group = candidates.loc[candidates.rmse.idxmax()]
    return f"Largest errors for {noun} {worst_group.group} (RMSE {worst_group.rmse:.2f} vs {overall:.2f} overall)"


overall = rmse(run.error)

# ---------- ③ parity + error by measured solubility ----------

left, right = st.columns([1.1, 1])
with left:
    st.subheader("③ Predicted vs measured")
    st.plotly_chart(charts.parity(run, state.record_id, group_ids), key=chart_key("parity"),
                    on_select=on_molecule_click, selection_mode="points", width="stretch")
    st.caption(f"All {len(run)} molecules in view. Grey band: within ±0.5 log S. Click a point to inspect it.")
with right:
    band_labels = solubility_bands(run.measured_log_s)
    bands = grouped(run, band_labels)
    st.subheader("Error by measured solubility")
    st.markdown(f"**{finding(bands, overall, 'log S')}**")
    marked = str(band_labels[run.record_id == state.record_id].iloc[0]) if selected_row is not None else None
    active = state.group["value"] if state.group and state.group["kind"] == "band" else None
    st.plotly_chart(charts.group_errors(bands, overall, active, marked, "Measured log S"), key=chart_key("bands"),
                    on_select=lambda: on_group_click("bands", "band", "log S "), selection_mode="points",
                    width="stretch")
    st.caption("Click a bar to focus on that group everywhere; click it again to clear.")

# ---------- ④ error by molecular characteristic ----------

st.subheader("④ Error by molecular characteristic")
column = st.selectbox("Characteristic", list(CHARACTERISTICS), format_func=lambda c: CHARACTERISTICS[c][0],
                      label_visibility="collapsed")
label, kind = CHARACTERISTICS[column]
short = label.split(" (")[0]
bins = pd.Series(characteristic_bins(run[column], kind), index=run.index)
groups = grouped(run, bins)
st.markdown(f"**{finding(groups, overall, short.lower())}**")
marked = str(bins[run.record_id == state.record_id].iloc[0]) if selected_row is not None else None
active = state.group["value"] if state.group and state.group["kind"] == column else None
st.plotly_chart(charts.group_errors(groups, overall, active, marked, label), key=chart_key(f"char_{column}"),
                on_select=lambda: on_group_click(f"char_{column}", column, f"{short}: "), selection_mode="points",
                width="stretch")
st.caption("Click a bar to focus on that group everywhere; click it again to clear. "
           "The outlined bar contains the selected molecule.")

# ---------- ⑤ molecules ----------

st.subheader("⑤ Individual molecules")
table_col, detail_col = st.columns([1.2, 1])
with table_col:
    table = focus.sort_values("abs_error", ascending=False)[
        ["record_id", "compound_id", "measured_log_s", "predicted_log_s", "error", "nearest_train_similarity"]
    ].reset_index(drop=True)
    st.dataframe(
        table, hide_index=True, width="stretch", height=420, key=chart_key("table"),
        on_select=lambda: on_table_select(table), selection_mode="single-row",
        column_config={"record_id": None, "compound_id": "Compound",
                       "measured_log_s": st.column_config.NumberColumn("Measured", format="%.2f"),
                       "predicted_log_s": st.column_config.NumberColumn("Predicted", format="%.2f"),
                       "error": st.column_config.NumberColumn("Error", format="%+.2f"),
                       "nearest_train_similarity": st.column_config.ProgressColumn(
                           "Similarity to training", min_value=0, max_value=1, format="%.2f")})
    st.caption(f"{len(table)} molecules{' in the group' if state.group else ''}, largest error first. "
               "Select a row to inspect it.")
with detail_col:
    if selected_row is None:
        st.info("Select a molecule: click a point in the parity plot, a table row, "
                "or the largest/smallest error button.")
    else:
        r = selected_row
        st.markdown(f"#### {r.compound_id}")
        st.image(structure_svg(r.smiles), width="content")
        a, b, c = st.columns(3)
        a.metric("Measured", f"{r.measured_log_s:.2f}")
        b.metric("Predicted", f"{r.predicted_log_s:.2f}")
        c.metric("Error", f"{r.error:+.2f}")
        rank = int((run.abs_error > r.abs_error).sum()) + 1
        st.markdown(f"Error rank **{rank} of {len(run)}** · ESOL equation {r.esol_prediction:.2f} "
                    f"({r.esol_prediction - r.measured_log_s:+.2f}) · MW {r.molecular_weight:.0f} · "
                    f"logP {r.logp:.1f} · rings {r.rings} · {r.partition} molecule")
        neighbour = molecules[molecules.record_id == r.nearest_train_record_id].iloc[0]
        with st.expander(f"Closest training molecule: {neighbour.compound_id} "
                         f"(similarity {r.nearest_train_similarity:.2f}, measured {neighbour.measured_log_s:.2f})"):
            st.image(structure_svg(neighbour.smiles, 300, 200), width="content")
