"""Where does the solubility model fail? Overall comparison → error patterns → one molecule.

Every block is linked through three pieces of shared state:
  model      chosen by clicking a model in the comparison (or the sidebar)
  molecule   chosen by clicking a point in the parity plot or a table row
  group      chosen by clicking a bar (a solubility band or a characteristic range)
"""

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.data import (CHARACTERISTICS, MODEL_LABELS, PARTITION_LABELS, characteristic_bins, data_folder,
                            load_bundle, rmse, solubility_bands)
from dashboard.molecule import structure_svg

st.set_page_config(page_title="ESOL model errors", layout="wide")

bundle = load_bundle(str(data_folder()))
molecules, predictions, runs = bundle["molecules"], bundle["predictions"], bundle["runs"]
partitions = bundle["manifest"]["partitions"]
models = list(bundle["manifest"]["models"])
state = st.session_state


# ---------- shared state and click handling ----------

def new_event(key: str, event) -> list | None:
    """Return the clicked points only when this chart's selection changed since last time."""
    points = (event or {}).get("selection", {}).get("points", []) if event else []
    signature = str([p.get("customdata") for p in points])
    if state.get(f"_last_{key}") == signature:
        return None
    state[f"_last_{key}"] = signature
    return points or None


def set_group(kind: str, value: str, label: str) -> None:
    """A group is a rule (band or characteristic range), re-applied to whatever run is shown.
    Clicking the active group again clears it."""
    same = state.group and state.group["kind"] == kind and state.group["value"] == value
    state.group = None if same else {"kind": kind, "value": value, "label": label}


def group_members(frame, group) -> set:
    if group["kind"] == "band":
        labels = solubility_bands(frame.measured_log_s).astype(str)
    else:
        labels = pd.Series(characteristic_bins(frame[group["kind"]], CHARACTERISTICS[group["kind"]][1]),
                           index=frame.index).astype(str)
    return set(frame.record_id[labels == group["value"]])


state.setdefault("group", None)
state.setdefault("record_id", None)

# ---------- sidebar: which run and which molecules ----------

with st.sidebar:
    st.header("Settings")
    default_partition = "test" if "test" in partitions else "validation"
    partition = st.radio("Molecules", partitions[::-1], index=partitions[::-1].index(default_partition),
                         format_func=PARTITION_LABELS.get,
                         help="Judge the model on molecules it did not train on (test or validation).")
    split_type = st.radio("Split type", ["random", "scaffold"], format_func=str.capitalize, horizontal=True,
                          help="Scaffold: validation/test molecules have ring cores never seen in training.")
    seed = st.radio("Seed", [0, 1, 2], horizontal=True,
                    help="Repeat k uses split file seed-k and training seed k.")
    if "model" not in state:
        part = runs[(runs.partition == partition) & (runs.split_type == split_type)]
        state.model = part.groupby("model").rmse.mean().idxmin()
    st.selectbox("Model", models, key="model", format_func=MODEL_LABELS.get)
    st.caption(f"Data: `{bundle['manifest']['experiment']}` experiment · settings chosen on validation RMSE.")

model = state.model
run = predictions[(predictions.model == model) & (predictions.split_type == split_type)
                  & (predictions.seed == seed) & (predictions.partition == partition)]
run = run.merge(molecules.drop(columns=["measured_log_s"]), on="record_id")
group_ids = group_members(run, state.group) if state.group else None
if group_ids is not None and not group_ids:
    state.group, group_ids = None, None  # the rule matches nothing in this run
focus = run[run.record_id.isin(group_ids)] if group_ids is not None else run
if state.record_id is not None and not (run.record_id == state.record_id).any():
    state.record_id = None

st.title("Where does the solubility model fail?")
status = (f"**{MODEL_LABELS[model]}** · {split_type} split, seed {seed} · "
          f"{PARTITION_LABELS[partition].lower()} molecules ({len(run)})")
if state.group:
    status += f" · group **{state.group['label']}** ({len(focus)})"
st.markdown(status)

# ---------- ① model comparison ----------

st.subheader("① Which model predicts best?")
part_runs = runs[runs.partition == partition]
summary = part_runs.groupby(["model", "split_type"]).rmse.agg(rmse_mean="mean", rmse_sd="std").reset_index()
reference = {}
for s in ("random", "scaffold"):
    ids = predictions[(predictions.model == model) & (predictions.split_type == s) & (predictions.partition == partition)]
    merged = ids.merge(molecules[["record_id", "esol_prediction"]], on="record_id")
    reference[s] = float(np.mean([rmse(g.esol_prediction - g.measured_log_s) for _, g in merged.groupby("seed")]))
event = st.plotly_chart(charts.model_comparison(summary, model, reference, MODEL_LABELS), key="comparison",
                        on_select="rerun", selection_mode="points", width="stretch")
if points := new_event("comparison", event):
    state.model = points[0]["customdata"]
    state.group = None
    st.rerun()
st.caption(f"Mean ± sd over 3 seeds on {PARTITION_LABELS[partition].lower()} molecules. "
           "Click a model to investigate it below.")

# ---------- ② headline numbers ----------

st.subheader(f"② How good is {MODEL_LABELS[model]}{' for this group' if state.group else ''}?")
esol_rmse = rmse(focus.esol_prediction - focus.measured_log_s)
model_rmse = rmse(focus.error)
cols = st.columns(4)
cols[0].metric("RMSE (log S)", f"{model_rmse:.2f}", f"{model_rmse - esol_rmse:+.2f} vs ESOL equation",
               delta_color="inverse")
cols[1].metric("MAE (log S)", f"{focus.abs_error.mean():.2f}")
cols[2].metric("Within ±0.5 log S", f"{(focus.abs_error <= 0.5).mean():.0%}")
cols[3].metric("Largest error", f"{focus.abs_error.max():.2f}",
               focus.loc[focus.abs_error.idxmax(), "compound_id"] if len(focus) else None, delta_color="off")
if state.group and st.button(f"✕ Clear group filter: {state.group['label']}"):
    state.group = None
    st.rerun()


def grouped(frame: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    table = frame.assign(group=labels.values).groupby("group", observed=False)
    out = table.agg(molecules=("error", "size"), bias=("error", "mean")).reset_index()
    out["rmse"] = table.error.apply(rmse).values
    return out[out.molecules > 0]


def finding(groups: pd.DataFrame, overall: float, noun: str) -> str:
    candidates = groups[groups.molecules >= 5]
    if candidates.empty:
        return noun
    worst = candidates.loc[candidates.rmse.idxmax()]
    return f"Largest errors for {noun} {worst.group} (RMSE {worst.rmse:.2f} vs {overall:.2f} overall)"


selected_row = run[run.record_id == state.record_id].iloc[0] if state.record_id is not None else None
overall = rmse(run.error)

# ---------- ③ parity + error by measured solubility ----------

left, right = st.columns([1.1, 1])
with left:
    st.subheader("③ Predicted vs measured")
    event = st.plotly_chart(charts.parity(run, state.record_id, group_ids), key="parity",
                            on_select="rerun", selection_mode="points", width="stretch")
    if points := new_event("parity", event):
        state.record_id = int(points[0]["customdata"][0])
        st.rerun()
    st.caption("Grey band: within ±0.5 log S. Click a point to inspect the molecule.")
with right:
    bands = grouped(run, solubility_bands(run.measured_log_s))
    st.subheader("Error by measured solubility")
    st.markdown(f"**{finding(bands, overall, 'log S')}**")
    marked = str(solubility_bands(pd.Series([selected_row.measured_log_s])).iloc[0]) if selected_row is not None else None
    active = state.group["value"] if state.group and state.group["kind"] == "band" else None
    event = st.plotly_chart(charts.group_errors(bands, overall, active, marked, "Measured log S"), key="bands",
                            on_select="rerun", selection_mode="points", width="stretch")
    if points := new_event("bands", event):
        band = points[0]["customdata"]
        set_group("band", band, f"log S {band}")
        st.rerun()
    st.caption("Click a bar to focus on that group everywhere.")

# ---------- ④ error by molecular characteristic ----------

st.subheader("④ Error by molecular characteristic")
column = st.selectbox("Characteristic", list(CHARACTERISTICS), format_func=lambda c: CHARACTERISTICS[c][0],
                      label_visibility="collapsed")
label, kind = CHARACTERISTICS[column]
bins = pd.Series(characteristic_bins(run[column], kind), index=run.index)
groups = grouped(run, bins)
st.markdown(f"**{finding(groups, overall, label.split(' (')[0].lower())}**")
marked = str(bins[run.record_id == state.record_id].iloc[0]) if selected_row is not None else None
active = state.group["value"] if state.group and state.group["kind"] == column else None
event = st.plotly_chart(charts.group_errors(groups, overall, active, marked, label), key=f"char_{column}",
                        on_select="rerun", selection_mode="points", width="stretch")
if points := new_event(f"char_{column}", event):
    value = points[0]["customdata"]
    set_group(column, value, f"{label.split(' (')[0]}: {value}")
    st.rerun()

# ---------- ⑤ molecules ----------

st.subheader("⑤ Individual molecules")
table_col, detail_col = st.columns([1.2, 1])
with table_col:
    table = focus.sort_values("abs_error", ascending=False)[
        ["record_id", "compound_id", "measured_log_s", "predicted_log_s", "error", "nearest_train_similarity"]]
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=420, on_select="rerun",
        selection_mode="single-row", key=f"table_{model}_{split_type}_{seed}_{partition}",
        column_config={"record_id": None, "compound_id": "Compound",
                       "measured_log_s": st.column_config.NumberColumn("Measured", format="%.2f"),
                       "predicted_log_s": st.column_config.NumberColumn("Predicted", format="%.2f"),
                       "error": st.column_config.NumberColumn("Error", format="%+.2f"),
                       "nearest_train_similarity": st.column_config.ProgressColumn(
                           "Similarity to training", min_value=0, max_value=1, format="%.2f")})
    rows = event.selection.rows if event else []
    signature = str(rows)
    if rows and state.get("_last_table") != signature:
        state._last_table = signature
        state.record_id = int(table.iloc[rows[0]].record_id)
        st.rerun()
    st.caption("Sorted by absolute error, largest first. Select a row to inspect it.")
with detail_col:
    if selected_row is None:
        st.info("Select a molecule in the parity plot or the table.")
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
                    f"logP {r.logp:.1f} · rings {r.rings}")
        neighbour = molecules[molecules.record_id == r.nearest_train_record_id].iloc[0]
        with st.expander(f"Closest training molecule: {neighbour.compound_id} "
                         f"(similarity {r.nearest_train_similarity:.2f}, measured {neighbour.measured_log_s:.2f})"):
            st.image(structure_svg(neighbour.smiles, 300, 200), width="content")
