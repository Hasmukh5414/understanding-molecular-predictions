"""Page 2, Explanations (Task 2). Centre of the page: every molecule's explanation score against its prediction
error, linked to the selected molecule's explanation drawn next to it. Details sit in tabs: the molecule in detail,
which molecules are explained well, how faithful the explanations are overall, and the full molecule list.

The shared model (fixed weights) is explained with GNNExplainer, 5 seeds per molecule. Every block is linked through
shared state (keys start with x_ so they never collide with the Task 1 page):
  x_row    one molecule: click a point, a table row, or pick an example (a strong example when nothing is chosen)
  x_group  a set of molecules: box or lasso on a scatter plot, or click a functional-group bar
  x_char   the characteristic shown in detail: click a panel in "Which molecules are explained well?"
The sidebar chooses the molecules (test = the course's evaluation set), how atoms are removed for fidelity (zeroed or
deleted) and the score shown in every chart.
"""

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import explanation_charts as charts
from dashboard.data import CHARACTERISTICS, MEASUREMENT_NOISE, SHORT_NAMES, characteristic_bins
from dashboard.explanation_data import (ACCURACY, MASKINGS, MODEL_NAMES, SCORE_HELP, SCORES, atom_labels,
                                        curve_summary, load_explanations, rank_text, score_column, share_above,
                                        spearman)
from dashboard.explanation_molecule import explanation_svg

data = load_explanations()
table = data["table"]
state = st.session_state
state.setdefault("x_group", None)
state.setdefault("x_row", None)
state.setdefault("x_nonce", 0)
state.setdefault("x_char", None)
PARTITIONS = {"test": "Test", "validation": "Validation", "train": "Training"}
TRAITS = {"measured_log_s": ("Measured log S", "quantile")}
TRAITS.update({k: (v[0], v[1]) for k, v in CHARACTERISTICS.items() if v[1] != "groups"})
TRAIT_NAMES = {"measured_log_s": "Measured log S", **SHORT_NAMES}
FG_COLUMNS = [c for c in table.columns if c.startswith("fg_")]


def chart_key(name: str) -> str:
    return f"x_{name}_{state.x_nonce}"


def how_to_read(text: str) -> None:
    with st.popover("How to read", icon=":material/help:", type="tertiary"):
        st.markdown(text)


def selection(name: str) -> dict:
    widget = state.get(chart_key(name))
    return widget["selection"] if widget else {}


def on_scatter(name: str) -> None:
    """A click selects one molecule; a box or lasso makes the enclosed molecules the active group."""
    chosen = selection(name)
    points = [p for p in chosen.get("points", []) if isinstance(p.get("customdata"), list)]
    if chosen.get("box") or chosen.get("lasso"):
        if points:
            keys = sorted({str(p["customdata"][0]) for p in points})
            state.x_group = {"kind": "selection", "keys": keys, "label": f"{len(keys)} selected molecules"}
    elif points:
        state.x_row = str(points[0]["customdata"][0])
        if name != "err":  # charts in the tabs: the molecule appears at the top of the page
            st.toast(f"Showing {points[0]['customdata'][1]} at the top", icon=":material/arrow_upward:")
    state.x_nonce += 1


def on_trend_click() -> None:
    if points := selection("trends").get("points"):
        state.x_char = points[0]["customdata"]
    state.x_nonce += 1


def on_fg_click() -> None:
    if points := selection("fg").get("points"):
        value = str(points[0]["customdata"])
        same = state.x_group and state.x_group.get("value") == value
        state.x_group = None if same else {"kind": "functional_groups", "value": value, "label": f"with {value}"}
    state.x_nonce += 1


def on_table_select(shown: pd.DataFrame) -> None:
    if rows := selection("table").get("rows", []):
        state.x_row = shown.iloc[rows[0]].row_key
        st.toast(f"Showing {shown.iloc[rows[0]].compound_id} at the top", icon=":material/arrow_upward:")
    state.x_nonce += 1


def on_example() -> None:
    choice = state.get("x_example")
    if choice:
        state.x_row = choice
    state.x_example = None


def clear_group() -> None:
    state.x_group = None


def reset_view() -> None:
    """Back to the state the page opens in: test molecules, quality, zeroed atoms, the start molecule, no filter."""
    state.x_group, state.x_row, state.x_char = None, None, None
    state.x_molecules, state.x_score, state.x_masking = "test", next(iter(SCORES)), "zero"
    state.x_mode = "direction"
    state.x_nonce += 1


def group_members(frame: pd.DataFrame, group: dict) -> set:
    if group["kind"] == "functional_groups":
        return set(frame.row_key[frame[f"fg_{group['value'].replace('_', ' ')}"].astype(bool)])
    return set(group["keys"]) & set(frame.row_key)


# ---------- sidebar ----------

with st.sidebar:
    st.header("Settings")
    partition = st.segmented_control(
        "Molecules", list(PARTITIONS), default="test", required=True, key="x_molecules", bind="query-params",
        format_func=PARTITIONS.get, width="stretch",
        help="Test: the course's evaluation set (113 molecules with scaffolds unseen in training). Validation "
             "confirms the test results; training molecules are a reference (the model has seen them).")
    score = st.selectbox("Score", list(SCORES), format_func=SCORES.get, key="x_score", bind="query-params",
                         help="Shown in every chart. " + " ".join(f"**{SCORES[k]}**: {v}" for k, v in SCORE_HELP.items()))
    with st.expander("Advanced"):
        masking = st.segmented_control(
            "Atom removal", list(MASKINGS), default="zero", required=True, key="x_masking", bind="query-params",
            format_func=MASKINGS.get, width="stretch",
            help="How fidelity removes atoms. Zeroed: all 11 features of the atom set to 0, bonds kept (the "
                 "operation GNNExplainer's mask uses). Deleted: atom and bonds removed; the molecule gets smaller, "
                 "which this model reads as more soluble. Neither is a neutral baseline, so both are kept.")
    st.caption("GNNExplainer (PyTorch Geometric) explains the shared model's own prediction: one mask value per atom, "
               "1000 epochs, 5 seeds per molecule. Model weights fixed.")

column = score_column(score, masking)
label = SCORES[score] + (" (deleted atoms)" if masking == "delete" and score != "agreement" else "")
view = table[table.partition == partition].reset_index(drop=True)
informative = view[~view.flat_explanation].reset_index(drop=True)
group_keys = group_members(view, state.x_group) if state.x_group else None
if group_keys is not None and not group_keys:
    state.x_group, group_keys = None, None
focus = informative[informative.row_key.isin(group_keys)] if group_keys is not None else informative
if state.x_row is None and "x_molecule" in st.query_params and not state.get("x_url_read"):
    state.x_row = st.query_params["x_molecule"]
state.x_url_read = True
if state.x_row is not None and not (view.row_key == state.x_row).any():
    state.x_row = None
if state.x_row is None:  # never an empty panel: start on a strong, accurate example (else the best explained)
    starts = view[view.example == "strong, accurate"]
    state.x_row = (starts if len(starts) else informative).sort_values(column, ascending=False).row_key.iloc[0]
st.query_params["x_molecule"] = state.x_row
r = view[view.row_key == state.x_row].iloc[0]

# ---------- header ----------

st.title("Explaining the shared model")
st.markdown("GNNExplainer marks, for every prediction, **the atoms the shared model relied on**. The scores test that "
            "claim: does the prediction really change when those atoms are removed, more than for random atoms?")
cols = st.columns(4)
cols[0].metric("Necessity above random", f"{share_above(focus[f'necessity_{masking}']):.0%}",
               help="Highlighted atoms are needed: share of molecules where removing the highlighted atoms changes the prediction more than removing "
                    "random atoms (necessity > 0.5). " + SCORE_HELP["necessity"])
cols[1].metric("Sufficiency above random", f"{share_above(focus[f'sufficiency_{masking}']):.0%}",
               help="Highlighted atoms are enough: share of molecules where keeping only the highlighted atoms preserves the prediction better than "
                    "keeping random atoms (sufficiency > 0.5). " + SCORE_HELP["sufficiency"])
cols[2].metric("Seed agreement", f"{focus.agreement.median():.2f}",
               help="Same atoms in every run: median rank agreement of the 5 GNNExplainer seeds (1 = identical). " + SCORE_HELP["agreement"])
scored = view[view.row_key.isin(group_keys)] if group_keys is not None else view  # every molecule, flat ones too
cols[3].metric("Model error (RMSE)", f"{np.sqrt((scored.error ** 2).mean()):.2f}",
               help=f"Root mean squared error of the shared model in log S, the metric used throughout Task 1. "
                    f"MAE {scored.abs_error.mean():.2f}; {(scored.accuracy_group == 'wrong').mean():.0%} of these "
                    "molecules are wrong by more than 1 log S.")
with st.container(horizontal=True, gap="small", vertical_alignment="center"):
    st.badge(f"{PARTITIONS[partition]} · {len(view)} molecules", icon=":material/science:", color="gray")
    if masking == "delete":
        st.badge("atoms deleted", icon=":material/layers_clear:", color="gray")
    if state.x_group:
        st.badge(f"filtered: {state.x_group['label']} ({len(focus)})", icon=":material/filter_alt:", color="blue")
        st.button("Clear filter", icon=":material/close:", on_click=clear_group, type="tertiary")
    else:
        st.caption("Tip: box- or lasso-select dots (chart toolbar) or click a bar to filter the whole page.")
    st.button("Reset view", icon=":material/restart_alt:", on_click=reset_view, key="x_reset",
              help="Back to how the page opens: test molecules, quality, zeroed atoms, the start molecule, no filter.")

# ---------- main: scores beside errors, linked to one molecule ----------

left, right = st.columns([1.05, 1], gap="large")
with left:
    st.subheader("Score vs prediction error")
    rho = spearman(focus[column], focus.abs_error)
    medians = focus.groupby("accuracy_group")[column].median()
    if {"accurate", "wrong"} <= set(medians.index):
        gap = medians["wrong"] - medians["accurate"]
        lead = ("Wrong predictions are explained about as well as accurate ones" if abs(gap) < 0.1 else
                "Wrong predictions are explained worse" if gap < 0 else "Wrong predictions are explained better")
        st.markdown(f"**{lead}** (median {medians['accurate']:.2f} vs {medians['wrong']:.2f}, ρ = {rho:+.2f}).")
    st.plotly_chart(charts.score_vs_error(focus, column, label, state.x_row, group_keys), key=chart_key("err"),
                    on_select=lambda: on_scatter("err"), selection_mode=("points", "box", "lasso"), width="stretch")
    how_to_read(f"Each dot is a molecule; orange: the one shown on the right. **Click a dot** to show it. **Box or "
                f"lasso** (chart toolbar) filters the whole page to those molecules. Shaded: moderate errors "
                f"(0.5–1 log S; ESOL's measurement noise is about {MEASUREMENT_NOISE}); right of it: wrong predictions. "
                "Dashed: random level. An explanation describes what the model does, so a good explanation of a wrong "
                "prediction shows why the model is wrong.")
    examples = view[view.example.notna()].sort_values("example")
    if len(examples):
        names_by_key = examples.set_index("row_key")
        st.selectbox("Jump to an example (chosen by a fixed rule)", examples.row_key.tolist(), index=None,
                     placeholder="Strong and weak examples…", key="x_example", on_change=on_example,
                     format_func=lambda k: f"{names_by_key.loc[k, 'example']} · {names_by_key.loc[k, 'compound_id']}")

effects = data["effects"][data["effects"].row_index == r.row_index].sort_values("atom_index")
names = dict(zip(effects.atom_index, atom_labels(effects)))
order = effects.sort_values("importance", ascending=False).atom_index.tolist()
with right:
    st.markdown(f"### {r.compound_id}")
    with st.container(horizontal=True, gap="small"):
        st.badge(f"{ACCURACY[r.accuracy_group]} prediction", color="gray")
        st.badge(f"{int(r.atoms)} atoms", color="gray")
        if isinstance(r.example, str):
            st.badge(f"example: {r.example}", color="orange")
        if r.flat_explanation:
            st.badge("flat explanation", color="red")
    cols = st.columns(3)
    cols[0].metric("Measured log S", f"{r.measured_log_s:.2f}")
    cols[1].metric("Predicted", f"{r.predicted_log_s:.2f}")
    cols[2].metric("Error", f"{r.error:+.2f}")
    cols = st.columns(3)
    for col, key in zip(cols, ("necessity", "sufficiency", "agreement")):
        name = score_column(key, masking)
        col.metric(SCORES[key], f"{r[name]:.2f}", rank_text(informative[name], r[name]) or None, delta_color="off",
                   delta_arrow="off", help=SCORE_HELP[key] + " Badge: position among the molecules shown.")
    mode = st.segmented_control(
        "Colour atoms by", ["direction", "importance", "features", "bonds"], default="direction", required=True,
        key="x_mode", width="stretch",
        format_func={"direction": "Direction", "importance": "Importance", "features": "Features",
                     "bonds": "Bonds"}.get,
        help="Direction: GNNExplainer's atom mask, coloured by whether masking the atom alone lowers "
             "(blue: the atom raises the predicted log S) or raises the prediction (red). Importance: the mask "
             "alone. Features: a second run with one mask per atom feature. Bonds: a run with atom and bond masks; "
             "darker bonds pass more of the model's messages.")
    if mode == "direction":
        svg = explanation_svg(r.smiles, tuple(effects.signed_importance.round(3)), signed=True)
        note = "Blue atoms raise, red atoms lower the predicted log S; stronger colour = more important."
    elif mode == "importance":
        svg = explanation_svg(r.smiles, tuple(effects.importance.round(3)))
        note = "Darker blue = higher GNNExplainer importance (mean of 5 seeds)."
    elif mode == "features":
        atoms = data["feature_atoms"][data["feature_atoms"].row_index == r.row_index].sort_values("atom_index")
        svg = explanation_svg(r.smiles, tuple(atoms.importance.round(3)))
        rho_fa = r.feature_vs_atom
        note = ("A separate run with one mask per feature. Atom score = mean of the masks of the atom's own features "
                "(element, hydrogen count, charge if not 0); darker blue = higher."
                + (f" Agreement of its atom order with the main atom mask: ρ = {rho_fa:+.2f}." if pd.notna(rho_fa)
                   else "")
                + " Element vs hydrogens: tab below.")
    else:
        atoms = data["bond_atoms"][data["bond_atoms"].row_index == r.row_index].sort_values("atom_index")
        bonds = data["bonds"][data["bonds"].row_index == r.row_index]
        svg = explanation_svg(r.smiles, tuple(atoms.importance.round(3)),
                              bond_values=tuple(((int(a), int(b)), round(float(v), 3))
                                                for a, b, v in zip(bonds.atom_a, bonds.atom_b, bonds.importance)))
        note = "Atom and bond masks learned together; darker = higher mask. Bond list: tab below."
    st.image(svg, width="stretch")
    st.caption(note)
    top_atoms = effects.set_index("atom_index").loc[order[:3]]
    st.markdown("**Top atoms:** " + " · ".join(
        f"{names[a]} {row.importance:.2f} ({'raises' if row.zero_contribution > 0 else 'lowers'} log S)"
        for a, row in top_atoms.iterrows()))

# ---------- details in tabs ----------

detail_tab, well_tab, faithful_tab, list_tab = st.tabs(
    ["Selected molecule in detail", "Which molecules are explained well?", "How faithful overall?", "All molecules"],
    key="x_tab")

with detail_tab:
    left, right = st.columns(2, gap="large")
    with left:
        curve = data["curves"][(data["curves"].row_index == r.row_index) & (data["curves"].masking == masking)]
        st.markdown("**Removing its top atoms vs random atoms**")
        st.plotly_chart(charts.fidelity_curves(curve.sort_values("fraction"), single=True),
                        key=chart_key("mol_curve"), width="stretch")
        how_to_read("Blue: this molecule's prediction change when its top atoms are removed (left: should be above "
                    "grey) or kept alone (right: should be below grey). Grey: random atom sets of the same size, "
                    "band = ± one standard deviation over 50 sets.")
    with right:
        if mode == "features":
            features = data["features"][data["features"].row_index == r.row_index]
            st.markdown("**Element or hydrogens?** Feature masks per atom")
            st.plotly_chart(charts.feature_breakdown(features, names, order), key=chart_key("features"),
                            width="stretch")
            how_to_read("Blue: mask of the atom's element flag; teal: mask of its hydrogen count (none when the atom "
                        "carries no hydrogens). A high hydrogen mask means the model needs the hydrogens more than "
                        "the element itself.")
        elif mode == "bonds":
            bonds = data["bonds"][data["bonds"].row_index == r.row_index].sort_values("importance", ascending=False)
            bonds = bonds.assign(bond=[f"{names[a]}–{names[b]}" for a, b in zip(bonds.atom_a, bonds.atom_b)])
            st.markdown(f"**Bond masks:** {(bonds.importance > 0.5).mean():.0%} of the bonds above 0.5")
            st.dataframe(bonds[["bond", "bond_type", "importance"]], hide_index=True, width="stretch", height=300,
                         column_config={"bond": "Bond", "bond_type": "Type",
                                        "importance": st.column_config.ProgressColumn("Mask", min_value=0,
                                                                                      max_value=1, format="%.2f")})
        else:
            seeds = data["seeds"][data["seeds"].row_index == r.row_index]
            st.markdown(f"**Do the 5 runs agree?** (agreement {r.agreement:.2f})")
            st.plotly_chart(charts.seed_spread(seeds, names, order), key=chart_key("seeds"), width="stretch")
            how_to_read("One row per atom, most important on top. Dots: the importance in each of the 5 GNNExplainer "
                        "runs; bar: their mean. Dots close together = a stable explanation. Switch the atom colouring "
                        "to Features or Bonds to see those masks here.")
    if r.partition == "test" and data["model_columns"]:
        ours = {MODEL_NAMES.get(c[5:], c[5:]): float(r[c]) for c in data["model_columns"] if not np.isnan(r[c])}
        hard = sum(abs(v - r.measured_log_s) > 1.0 for v in ours.values())
        st.markdown(f"**Our Task 1 models on the same molecule** (retrained on the shared split)"
                    + (f": {hard} of {len(ours)} are also wrong by more than 1 log S." if r.accuracy_group == "wrong"
                       else ""))
        st.plotly_chart(charts.model_predictions(r.measured_log_s, r.predicted_log_s, ours), key=chart_key("models"),
                        width="stretch")

with well_tab:
    panels = []
    for trait, (name, kind) in TRAITS.items():
        groups = pd.Series(characteristic_bins(focus[trait], kind), index=focus.index)
        stats = (focus.assign(group=groups).groupby("group", observed=True)
                 .agg(score=(column, "median"), molecules=(column, "size")).reset_index())
        stats = stats[stats.molecules >= 5].reset_index(drop=True)
        stats["group"] = stats.group.astype(str)
        if len(stats) >= 2:
            panels.append({"key": trait, "kind": kind, "name": TRAIT_NAMES[trait], "groups": stats,
                           "rho": spearman(focus[trait], focus[column])})
    panels.sort(key=lambda p: abs(p["rho"]), reverse=True)
    overall = float(focus[column].median())
    if panels:
        top = panels[0]
        if state.x_char not in {p["key"] for p in panels}:
            state.x_char = None
        shown = state.x_char or top["key"]
        low = top["groups"].loc[top["groups"].score.idxmin()]
        high = top["groups"].loc[top["groups"].score.idxmax()]
        st.markdown(f"**{label} {'rises' if top['rho'] > 0 else 'falls'} most clearly with {top['name']}** "
                    f"(ρ = {top['rho']:+.2f}; median {low.score:.2f} for {low.group} vs {high.score:.2f} for "
                    f"{high.group}). Same characteristics as the Task 1 page.")
        show_all = len(panels) <= 4 or st.toggle(f"Show all {len(panels)} characteristics", key="x_all_traits")
        trends = panels if show_all else panels[:4]
        if shown not in {p["key"] for p in trends}:
            trends = trends + [next(p for p in panels if p["key"] == shown)]
        st.plotly_chart(charts.score_trends(trends, shown, overall, label), key=chart_key("trends"),
                        on_select=on_trend_click, selection_mode="points", width="stretch")
        how_to_read("Each panel: median score per group of molecules, from low to high values of the characteristic "
                    "(Task 1 grouping: quarters, or counts), strongest rank correlation first. Dotted: all molecules. "
                    "**Click a line** to see that characteristic molecule by molecule below.")
    left, right = st.columns(2, gap="large")
    with left:
        rows = [{"group": c[3:], "molecules": int(focus[c].sum()),
                 "score": float(focus.loc[focus[c].astype(bool), column].median())}
                for c in FG_COLUMNS if focus[c].sum() >= 5]
        if rows:
            fg = pd.DataFrame(rows).sort_values("score")
            marked = {c[3:] for c in FG_COLUMNS if bool(r[c])}
            active = state.x_group["value"] if state.x_group and state.x_group["kind"] == "functional_groups" else None
            st.markdown(f"**Functional groups:** best with {fg.group.iloc[-1]} ({fg.score.iloc[-1]:.2f}), weakest "
                        f"with {fg.group.iloc[0]} ({fg.score.iloc[0]:.2f})")
            st.plotly_chart(charts.functional_group_scores(fg, overall, active, marked, label), key=chart_key("fg"),
                            on_select=on_fg_click, selection_mode="points", width="stretch")
            how_to_read("Groups with at least 5 molecules; a molecule with several groups counts in each. **Click a "
                        "bar** to filter the page to it, again to clear. Orange outline: groups of the shown molecule.")
    with right:
        if panels:
            name, kind = TRAITS[shown]
            rho_shown = next(p["rho"] for p in panels if p["key"] == shown)
            st.markdown(f"**{name}** · ρ = {rho_shown:+.2f}")
            st.plotly_chart(charts.score_detail(focus, shown, name, column, label, state.x_row, group_keys, overall,
                                                count=kind == "count"),
                            key=chart_key("detail"), on_select=lambda: on_scatter("detail"),
                            selection_mode=("points", "box", "lasso"), width="stretch")
            how_to_read("Each dot is a molecule; teal: median per fifth of the molecules (or per count). **Click a "
                        "dot** to show it at the top; box-select a range to filter the page.")

with faithful_tab:
    necessity, sufficiency = focus[f"necessity_{masking}"], focus[f"sufficiency_{masking}"]
    other = "delete" if masking == "zero" else "zero"
    robust = focus[f"robust_sufficiency_{masking}"].mean()
    if masking == "zero":
        st.markdown(f"**Clearly necessary, less often sufficient.** Removing the highlighted atoms beats random atoms "
                    f"for {share_above(necessity):.0%} of the molecules, keeping only them for "
                    f"{share_above(sufficiency):.0%} ({robust:.0%} when only a few atoms are removed at a time, robust "
                    f"fidelity). With atoms deleted instead of zeroed: {share_above(focus[f'necessity_{other}']):.0%} "
                    f"and {share_above(focus[f'sufficiency_{other}']):.0%} (Advanced in the sidebar).")
    else:
        st.markdown(f"**With atoms deleted, the verdict flips:** necessity beats random for "
                    f"{share_above(necessity):.0%} and sufficiency for {share_above(sufficiency):.0%} of the molecules. "
                    "Deleting any atom makes the molecule smaller, which the model reads as more soluble; GNNExplainer "
                    "picks atoms by their chemical identity, not by this size effect.")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("**Prediction change: highlighted vs random atoms**")
        curves = data["curves"]
        st.plotly_chart(charts.fidelity_curves(curve_summary(curves[curves.row_index.isin(focus.row_index)
                                                                    & (curves.masking == masking)]), single=False),
                        key=chart_key("curves"), width="stretch")
        how_to_read("Blue: mean prediction change when the explanation's atoms are removed (left) or kept alone "
                    "(right), for explanations of 10 % to 90 % of the atoms. Grey dashed: the same for random atoms. "
                    "Band: middle half of the molecules. Good: above grey on the left, below grey on the right.")
        by_group = focus.groupby("accuracy_group")
        summary = by_group[[f"necessity_{masking}", f"sufficiency_{masking}", "agreement"]].median()
        summary.insert(0, "molecules", by_group.size())
        summary = summary.reindex([g for g in ACCURACY if g in summary.index])
        summary.index = [ACCURACY[g] for g in summary.index]
        st.markdown("**Median scores by prediction accuracy**")
        st.dataframe(summary, width="stretch",
                     column_config={"_index": st.column_config.TextColumn("Prediction"),
                                    "molecules": st.column_config.NumberColumn("Molecules"),
                                    f"necessity_{masking}": st.column_config.NumberColumn("Necessity", format="%.2f"),
                                    f"sufficiency_{masking}": st.column_config.NumberColumn("Sufficiency",
                                                                                           format="%.2f"),
                                    "agreement": st.column_config.NumberColumn("Agreement", format="%.2f")})
    with right:
        rho = spearman(necessity, sufficiency)
        st.markdown(f"**Necessity and sufficiency are {'unrelated' if abs(rho) < 0.2 else 'related'}** "
                    f"(ρ = {rho:+.2f})")
        st.plotly_chart(charts.necessity_sufficiency(focus, masking, state.x_row, group_keys), key=chart_key("ns"),
                        on_select=lambda: on_scatter("ns"), selection_mode=("points", "box", "lasso"),
                        width="stretch")
        how_to_read("Each dot is a molecule. Dashed lines: random level (0.5). **Click a dot** to show it at the top; "
                    "box or lasso to filter the page.")
    st.markdown("**Does the choice of mask matter?** The same scores for 6 GNNExplainer variants "
                "(100 held-out molecules, 5 seeds each)")
    settings = data["settings"]
    st.dataframe(settings, width="stretch",
                 column_config={"_index": st.column_config.TextColumn("Variant", width="large"),
                                "mask_change": st.column_config.NumberColumn("Mask keeps prediction (change)",
                                                                             format="%.2f"),
                                "plus_beats_random_zero": st.column_config.NumberColumn("Necessity", format="%.2f"),
                                "minus_beats_random_zero": st.column_config.NumberColumn("Sufficiency",
                                                                                         format="%.2f"),
                                "rank_agreement": st.column_config.NumberColumn("Seed agreement", format="%.2f")})
    test_rho = view.feature_vs_atom.median()
    how_to_read("Necessity and sufficiency: means over the molecules (atoms zeroed); the other two: medians. "
                "*Mask keeps prediction*: how far the prediction "
                "moves when GNNExplainer's own soft mask is applied (small = the mask reproduces the model). The feature "
                "mask (one value per feature, averaged over the atom's non-zero features into an atom score) is as "
                "faithful and stable as our atom mask"
                + (f"; its atom order agrees with ours to a median ρ = {test_rho:.2f} on these molecules, but not "
                   "always: it often rates the hydrogens on carbon atoms higher, so the two can pick different top "
                   "atoms (see a molecule's Features view)" if pd.notna(test_rho) else "")
                + ". Fewer epochs are less stable; adding a bond mask makes the atom ranking less faithful.")
    flat = int(view.flat_explanation.sum())
    if flat:
        st.caption(f"{flat} molecule{'s' if flat > 1 else ''} with a flat explanation (all atoms within 0.05 "
                   "importance) left out of the scores: the top atoms would be arbitrary.")

with list_tab:
    listing = (view[view.row_key.isin(group_keys)] if group_keys is not None else view).sort_values(column)
    columns = ["row_key", "compound_id", "measured_log_s", "predicted_log_s", "error", f"necessity_{masking}",
               f"sufficiency_{masking}", "agreement", "example"]
    shown_table = listing[columns].reset_index(drop=True)
    shown_table["example"] = shown_table.example.fillna("")
    st.caption(f"{len(shown_table)} molecules{' in the filter' if state.x_group else ''}, lowest {label.lower()} "
               "first. **Select a row** to show it at the top.")
    st.dataframe(shown_table, hide_index=True, width="stretch", height=420, key=chart_key("table"),
                 on_select=lambda: on_table_select(shown_table), selection_mode="single-row",
                 column_config={"row_key": None,
                                "compound_id": st.column_config.TextColumn("Compound", width="medium"),
                                "measured_log_s": st.column_config.NumberColumn("Measured", format="%.2f"),
                                "predicted_log_s": st.column_config.NumberColumn("Predicted", format="%.2f"),
                                "error": st.column_config.NumberColumn("Error", format="%+.2f"),
                                f"necessity_{masking}": st.column_config.ProgressColumn("Necessity", min_value=0,
                                                                                        max_value=1, format="%.2f"),
                                f"sufficiency_{masking}": st.column_config.ProgressColumn("Sufficiency", min_value=0,
                                                                                          max_value=1, format="%.2f"),
                                "agreement": st.column_config.NumberColumn("Agreement", format="%.2f"),
                                "example": st.column_config.TextColumn("Example", width="medium")})
