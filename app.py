"""Understanding Molecular Predictions: overall comparison → error patterns → one molecule.

Every block is linked through shared state:
  model           chosen by clicking a model in the comparison (or the sidebar)
  row_key         one prediction (split type | seed | molecule): click a point, a table row,
                  or the largest/smallest error button
  group           a set of predictions: drag a box or lasso on any scatter plot, click a
                  functional-group bar or a cell of the combination grid
  characteristic  chosen by clicking a panel in "which molecules are hard?"; it is then crossed
                  with similarity to training in the combination grid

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
from dashboard.data import (CHARACTERISTICS, FUNCTIONAL_GROUPS, MEASUREMENT_NOISE, MODEL_LABELS,
                            PARTITION_LABELS, SHORT_NAMES, characteristic_bins, data_folder, load_bundle, rmse,
                            rmse_interval)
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


def on_combination_click() -> None:
    """A grid cell (one group of each characteristic) becomes the group; clicking it again clears it."""
    if points := selection("combination").get("points"):
        x_value, y_value = (str(v) for v in points[0]["customdata"])
        x_col, y_col = combination_columns(state.characteristic or state.get("top_characteristic"))
        same = state.group and state.group.get("values") == [x_value, y_value] and state.group.get("columns") == [x_col, y_col]
        state.group = None if same else {
            "kind": "combination", "columns": [x_col, y_col], "values": [x_value, y_value],
            "label": f"{SHORT_NAMES[x_col].lower()} {x_value} & {SHORT_NAMES[y_col].lower()} {y_value}"}
    state.nonce += 1


def combination_columns(column: str) -> tuple[str, str]:
    """The chosen characteristic against similarity to training (or against size, if it is similarity)."""
    return (column, "heavy_atoms") if column == "nearest_train_similarity" else (column, "nearest_train_similarity")


def combination_bins(frame: pd.DataFrame, x_col: str, y_col: str) -> tuple[pd.Series, pd.Series]:
    """x: the characteristic's usual groups; y: thirds, so each cell keeps enough molecules."""
    x = pd.Series(characteristic_bins(frame[x_col], CHARACTERISTICS[x_col][1]), index=frame.index)
    y_kind = CHARACTERISTICS[y_col][1]
    y = pd.Series(characteristic_bins(frame[y_col], y_kind, q=3) if y_kind == "quantile"
                  else characteristic_bins(frame[y_col], y_kind), index=frame.index)
    return x, y


def on_functional_group_click() -> None:
    if points := selection("fg").get("points"):
        value = str(points[0]["customdata"])
        same = state.group and state.group.get("value") == value
        state.group = None if same else {"kind": "functional_groups", "value": value, "label": f"with {value}"}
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
    if group["kind"] == "combination":  # bins are recomputed for the current view
        x, y = combination_bins(frame, *group["columns"])
        return set(frame.row_key[(x.astype(str) == group["values"][0]) & (y.astype(str) == group["values"][1])])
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
    split_choice = st.radio("Split type", ["all", "random", "scaffold"], horizontal=True,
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
epochs = (f"best epoch {first.best_epoch}" if len(model_runs) == 1 else
          f"best epoch {model_runs.best_epoch.min()}–{model_runs.best_epoch.max()} over {len(model_runs)} runs")
spread = "mean ± sd over 3 seeds" if seed_choice == "all" else f"seed {seed_choice} only"
st.markdown(f"**{MODEL_LABELS[model]}:** {chips} · {first.parameter_count / 1000:.0f}k parameters · {epochs}")
st.caption(f"RMSE on {labels_for[comparison_partition].lower()} molecules, {spread}. "
           "Click a model to investigate it below.")

# ---------- ② headline numbers ----------

st.subheader(f"② How good is {MODEL_LABELS[model]}{' for this group' if state.group else ''}?")
esol_rmse = rmse(focus.esol_prediction - focus.measured_log_s)
model_rmse = rmse(focus.error)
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

# ---------- ③ prediction quality ----------

left, right = st.columns(2)
with left:
    st.subheader("③ How close are the predictions?")
    view = st.radio("View", ["Predicted vs measured", "GNN vs ESOL equation error"], horizontal=True,
                    label_visibility="collapsed")
    if view == "Predicted vs measured":
        figure = charts.parity(run, state.row_key, group_keys)
        note = "Grey band: within ±0.5 log S."
    else:
        figure = charts.error_vs_esol(run, state.row_key, group_keys)
        note = "Outside both grey bands in the same direction: GNN and ESOL equation are both wrong the same way."
    st.plotly_chart(figure, key=chart_key("points"), on_select=lambda: on_scatter("points"),
                    selection_mode=("points", "box", "lasso"), width="stretch")
    st.caption(f"{len(run)} points. {note}")
with right:
    st.subheader("Where along the solubility range?")
    edges = np.arange(np.floor(run.measured_log_s.min()), np.ceil(run.measured_log_s.max()) + 1, 1.0)
    by_bin = run.groupby(pd.cut(run.measured_log_s, edges), observed=True).error.agg(["mean", "size"])
    by_bin = by_bin[by_bin["size"] >= 10]
    low_end, high_end = by_bin.iloc[0], by_bin.iloc[-1]

    def describe(interval, mean):
        return f"log S {interval.left:g} to {interval.right:g} predicted {'too soluble' if mean > 0 else 'too insoluble'} ({mean:+.2f})"
    pulled = low_end["mean"] > 0 > high_end["mean"]
    st.markdown(f"**{'Predictions are pulled toward the middle: ' if pulled else ''}"
                f"{describe(by_bin.index[0], low_end['mean'])}; {describe(by_bin.index[-1], high_end['mean'])}**")
    st.plotly_chart(charts.residuals(run, state.row_key, group_keys, MEASUREMENT_NOISE), key=chart_key("residuals"),
                    on_select=lambda: on_scatter("residuals"), selection_mode=("points", "box", "lasso"),
                    width="stretch")
    st.caption(f"Teal: mean error per log S unit. Grey band: typical measurement noise (±{MEASUREMENT_NOISE}).")
st.caption("On any scatter plot: click a point to inspect the molecule. To select a group, pick the box or lasso "
           "tool in the chart's toolbar (top right) and drag; the selection then filters the whole page.")

# ---------- ④ which molecules are hard ----------


def with_interval(rows: list[dict], errors: list) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    out[["low", "high"]] = [rmse_interval(e) for e in errors]
    return out


def characteristic_groups(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """RMSE, bias and 90% interval per group of one characteristic (or per functional group)."""
    if CHARACTERISTICS[column][1] == "groups":
        members = {c[3:]: frame.error[frame[c]] for c in FG_COLUMNS if frame[c].sum() >= 5}
        rows = [{"group": g, "molecules": len(e), "bias": e.mean(), "rmse": rmse(e),
                 "description": FUNCTIONAL_GROUPS.get(g, "")} for g, e in members.items()]
        return with_interval(rows, list(members.values()))
    labels = pd.Series(characteristic_bins(frame[column], CHARACTERISTICS[column][1]), index=frame.index)
    parts = [(str(g), frame.error[labels == g]) for g in labels.cat.categories if (labels == g).sum() >= 5]
    rows = [{"group": g, "molecules": len(e), "bias": e.mean(), "rmse": rmse(e)} for g, e in parts]
    return with_interval(rows, [e for _, e in parts])


panels = []
for column, (label, kind, family) in CHARACTERISTICS.items():
    if kind == "groups":
        continue
    groups = characteristic_groups(run, column)
    if len(groups) >= 2:
        panels.append({"key": column, "kind": kind, "name": SHORT_NAMES[column], "groups": groups,
                       "range": float(groups.rmse.max() - groups.rmse.min())})
panels.sort(key=lambda p: p["range"], reverse=True)
state.top_characteristic = panels[0]["key"]
if state.characteristic not in {p["key"] for p in panels}:
    state.characteristic = None
shown = state.characteristic or panels[0]["key"]
top = panels[0]["groups"]
easy, hard = top.loc[top.rmse.idxmin()], top.loc[top.rmse.idxmax()]


def show_functional_groups() -> None:
    groups = characteristic_groups(run, "functional_groups")
    active = state.group["value"] if state.group and state.group["kind"] == "functional_groups" else None
    st.markdown("**Functional groups** · chemical building blocks such as –OH or –C(=O)N– (hover for each)")
    st.plotly_chart(charts.functional_groups(groups, overall, active), key=chart_key("fg"),
                    on_select=on_functional_group_click, selection_mode="points", width="stretch")
    st.caption("A molecule with several groups counts in each. Whisker: 90% interval; when it crosses the dashed "
               "line the difference may be chance. Click a bar to make it the group, again to clear.")


def show_combination(column: str) -> None:
    x_col, y_col = combination_columns(column)
    x, y = combination_bins(run, x_col, y_col)
    cells = run.assign(x=x, y=y).groupby(["y", "x"], observed=True).error
    table = cells.agg(rmse=rmse, molecules="size").reset_index()
    table = table[table.molecules >= 5]
    table[["x", "y"]] = table[["x", "y"]].astype(str)
    worst, best = table.loc[table.rmse.idxmax()], table.loc[table.rmse.idxmin()]
    def cell(row):
        return f"{SHORT_NAMES[x_col].lower()} {row.x}, {SHORT_NAMES[y_col].lower()} {row.y}"
    st.markdown(f"**{SHORT_NAMES[x_col]} × {SHORT_NAMES[y_col].lower()}**  \nhardest: {cell(worst)} "
                f"(RMSE {worst.rmse:.2f})  \neasiest: {cell(best)} ({best.rmse:.2f})")
    active = (tuple(state.group["values"]) if state.group and state.group["kind"] == "combination"
              and state.group["columns"] == [x_col, y_col] else None)
    st.plotly_chart(charts.combination_grid(table, CHARACTERISTICS[x_col][0], CHARACTERISTICS[y_col][0], active),
                    key=chart_key("combination"), on_select=on_combination_click, selection_mode="points",
                    width="stretch")
    st.caption("Both characteristics at once: does one still matter when the other is held fixed? "
               "Darker = larger error. Click a cell to make it the group; click a panel above to change the row.")


st.subheader("④ Which kinds of molecules are hard?")
direction = "rises" if hard.group == top.group.iloc[-1] else "falls" if hard.group == top.group.iloc[0] else "changes"
st.markdown(f"**Error {direction} most with {panels[0]['name'].lower()}: RMSE {easy.rmse:.2f} ({easy.group}) → "
            f"{hard.rmse:.2f} ({hard.group})**")
st.plotly_chart(charts.characteristic_trends(panels, shown, overall), key=chart_key("overview"),
                on_select=on_overview_click, selection_mode="points", width="stretch")
st.caption("Each panel: RMSE per group, from low to high values, on the same scale. Rising line = harder for high "
           "values; flat line = hardly matters. Whisker: 90% interval (how much the RMSE could move with other "
           "molecules). Dashed: all molecules. Click a panel's line to cross it with similarity below.")
fg_col, combo_col = st.columns(2)
with fg_col:
    show_functional_groups()
with combo_col:
    show_combination(shown)

# ---------- ⑤ molecules ----------

st.subheader("⑤ Individual molecules")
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
                         f"(similarity {r.nearest_train_similarity:.2f}, measured {neighbour.measured_log_s:.2f})"):
            st.image(structure_svg(neighbour.smiles, 300, 200), width="content")
