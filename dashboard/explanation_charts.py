"""Plotly figures for the Explanations page. Same colour rules as dashboard/charts.py: blue = data, orange = the
selected molecule, grey = references (random level, all molecules), teal = trends.

  score_vs_error        scatter        explanation score against absolute prediction error (click / box / lasso)
  necessity_sufficiency scatter        the two fidelity scores against each other, quadrants at the random level
  fidelity_curves       lines + band   Fidelity+ / Fidelity- over explanation size, explanation vs random atoms
  score_trends          small mult.    median score per group of each Task 1 characteristic (click a panel)
  score_detail          scatter+trend  score against one characteristic
  functional_group_scores bars         median score per functional group (click to focus)
  seed_spread           dot plot       importance of every atom in each of the 5 seeds
  feature_breakdown     bars           per-feature masks of every atom: element flag vs hydrogen count
  model_predictions     dot plot       the shared model and our 7 models on one test molecule
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.charts import (BLUE, BLUE_LIGHT, GREY, GRID, KEEP, SELECTED, TREND, _layout, _points,
                              _reference_line, _ring)

BAND = "rgba(37,125,224,0.15)"
GREY_BAND = "rgba(156,156,156,0.22)"


def score_vs_error(points: pd.DataFrame, column: str, label: str, selected_key: str | None,
                   group_keys: set | None) -> go.Figure:
    fig = go.Figure()
    for x0, x1 in ((0.5, 1.0),):
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(128,128,128,0.06)", line_width=0, layer="below")
    _points(fig, points, points.abs_error, points[column], group_keys,
            "%{customdata[1]}<br>|error| %{x:.2f} · " + label.lower() + " %{y:.2f}<extra></extra>")
    if column != "agreement":
        _reference_line(fig, 0.5, "random level", axis="y")
    for x, text in ((0.25, "accurate"), (0.75, "moderate"), (min(1.6, points.abs_error.max()), "wrong")):
        fig.add_annotation(x=x, y=1.0, yref="paper", text=text, showarrow=False, yanchor="bottom",
                           font=dict(size=11, color=GREY))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row.abs_error, row[column])
    fig.update_xaxes(title_text="Absolute prediction error (log S)", rangemode="tozero")
    fig.update_yaxes(title_text=label, showgrid=True, gridcolor=GRID)
    return _layout(fig, 400)


def necessity_sufficiency(points: pd.DataFrame, masking: str, selected_key: str | None,
                          group_keys: set | None) -> go.Figure:
    fig = go.Figure()
    x, y = points[f"necessity_{masking}"], points[f"sufficiency_{masking}"]
    _points(fig, points, x, y, group_keys,
            "%{customdata[1]}<br>necessity %{x:.2f} · sufficiency %{y:.2f}<extra></extra>")
    fig.add_vline(x=0.5, line=dict(color=GREY, dash="dash", width=1.2))
    fig.add_hline(y=0.5, line=dict(color=GREY, dash="dash", width=1.2))
    for qx, qy, text, xa, ya in ((1, 1, "necessary and sufficient", "right", "top"),
                                 (1, 0, "necessary, not sufficient", "right", "bottom"),
                                 (0, 1, "sufficient, not necessary", "left", "top"),
                                 (0, 0, "neither (random level)", "left", "bottom")):
        fig.add_annotation(x=qx, y=qy, xref="x domain", yref="y domain", text=text, showarrow=False,
                           xanchor=xa, yanchor=ya, font=dict(size=11, color=GREY))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row[f"necessity_{masking}"], row[f"sufficiency_{masking}"])
    fig.update_xaxes(title_text="Necessity (Fidelity+ beats random)", range=[-0.03, 1.03])
    fig.update_yaxes(title_text="Sufficiency (Fidelity− beats random)", range=[-0.03, 1.03], showgrid=True,
                     gridcolor=GRID)
    return _layout(fig, 400)


def fidelity_curves(curve: pd.DataFrame, single: bool) -> go.Figure:
    """Two panels. Group view: mean over molecules, band = middle half of the molecules. Single molecule: its
    values, band = random mean ± one standard deviation over the 50 random sets."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Fidelity+: removed (↑ = needed)",
                                        "Fidelity−: kept alone (↓ = enough)"])
    x = curve.fraction * 100
    for col, measure in ((1, "fid_plus"), (2, "fid_minus")):
        if single:
            low = (curve[f"random_{measure}"] - curve[f"random_{measure}_sd"]).clip(lower=0)
            high = curve[f"random_{measure}"] + curve[f"random_{measure}_sd"]
            band, name = GREY_BAND, "random ± sd"
        else:
            low, high = curve[f"{measure}_q1"], curve[f"{measure}_q3"]
            band, name = BAND, "middle half of molecules"
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([high, low[::-1]]), fill="toself",
                                 mode="lines", fillcolor=band, line=dict(width=0), hoverinfo="skip", name=name), row=1, col=col)
        fig.add_trace(go.Scatter(x=x, y=curve[f"random_{measure}"], mode="lines",
                                 line=dict(color=GREY, dash="dash", width=2), name="random atoms",
                                 hovertemplate="%{x:.0f} %% of atoms · random %{y:.2f}<extra></extra>"), row=1, col=col)
        fig.add_trace(go.Scatter(x=x, y=curve[measure], mode="lines+markers", line=dict(color=BLUE, width=3),
                                 marker=dict(size=6), name="GNNExplainer atoms",
                                 hovertemplate="%{x:.0f} %% of atoms · explanation %{y:.2f}<extra></extra>"),
                      row=1, col=col)
        fig.update_xaxes(title_text="atoms in the explanation (%)", row=1, col=col)
        fig.update_yaxes(title_text="|prediction change| (log S)" if col == 1 else None, rangemode="tozero",
                         showgrid=True, gridcolor=GRID, row=1, col=col)
    fig.update_annotations(font_size=12)
    return _layout(fig, 330)


def score_trends(panels: list[dict], selected: str, overall: float, label: str, columns: int = 4) -> go.Figure:
    """Small multiples: median score per group (low → high) for each characteristic, same axes everywhere."""
    rows = -(-len(panels) // columns)
    fig = make_subplots(rows=rows, cols=columns, shared_yaxes=True, vertical_spacing=0.22, horizontal_spacing=0.03,
                        subplot_titles=[f"<b>{p['name']}</b>" if p["key"] == selected else p["name"] for p in panels])
    values = pd.concat([p["groups"].score for p in panels])
    low, high = float(values.min()), float(values.max())
    pad = max(0.05, (high - low) * 0.15)
    for i, panel in enumerate(panels):
        row, col = i // columns + 1, i % columns + 1
        groups = panel["groups"]
        x = list(range(len(groups)))
        colour = BLUE if panel["key"] == selected else GREY
        fig.add_trace(go.Scatter(
            x=x, y=groups.score, mode="lines+markers", line=dict(color=colour, width=3 if colour == BLUE else 2),
            marker=dict(size=[max(6, min(14, 4 + n ** 0.5 * 1.2)) for n in groups.molecules], color=colour,
                        line=dict(color="white", width=1)),
            customdata=[panel["key"]] * len(groups), text=groups.group.astype(str), meta=groups.molecules.tolist(),
            **KEEP, hovertemplate=panel["name"] + " %{text}<br>median " + label.lower()
                                  + " %{y:.2f} · n=%{meta}<extra>click for detail</extra>"), row=row, col=col)
        fig.add_hline(y=overall, line=dict(color=GREY, dash="dot", width=1), row=row, col=col)
        ticks = (groups.group.astype(str).tolist() if panel["kind"] == "count"
                 else ["low"] + [""] * (len(groups) - 2) + ["high"])
        fig.update_xaxes(tickmode="array", tickvals=x, ticktext=ticks, range=[-0.4, len(groups) - 0.6],
                         showgrid=False, tickfont=dict(size=10), row=row, col=col)
    fig.update_yaxes(range=[low - pad, high + pad], showgrid=True, gridcolor=GRID, tickfont=dict(size=10))
    fig.update_yaxes(title_text=f"median {label.lower()}", col=1)
    fig.update_annotations(font_size=12)
    return _layout(fig, 210 * rows + 40)


def score_detail(points: pd.DataFrame, column: str, title: str, score: str, label: str,
                 selected_key: str | None, group_keys: set | None, overall: float, count: bool) -> go.Figure:
    fig = go.Figure()
    x = points[column].astype(float)
    if count:
        x = x + pd.Series(np.random.default_rng(0).uniform(-0.18, 0.18, len(points)), index=points.index)
    _points(fig, points, x, points[score], group_keys,
            "%{customdata[1]}<br>" + title + " %{x:.2f} · " + label.lower() + " %{y:.2f}<extra></extra>")
    bins = points[column].clip(upper=3) if count else pd.qcut(points[column], 5, duplicates="drop")
    trend = points.groupby(bins, observed=True).agg(x=(column, "median"), y=(score, "median"))
    fig.add_trace(go.Scatter(x=trend.x, y=trend.y, mode="lines+markers", line=dict(color=TREND, width=2.5),
                             marker=dict(size=7, color=TREND),
                             hovertemplate="median %{y:.2f}<extra>trend</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}", axis="y")
    if selected_key is not None and (points.row_key == selected_key).any():
        index = points.index[points.row_key == selected_key][0]
        _ring(fig, float(x[index]), float(points.loc[index, score]))
    fig.update_xaxes(title_text=title)
    fig.update_yaxes(title_text=label, showgrid=True, gridcolor=GRID)
    return _layout(fig, 360)


def functional_group_scores(groups: pd.DataFrame, overall: float, active: str | None, marked: set,
                            label: str) -> go.Figure:
    groups = groups.sort_values("score", ascending=False)
    labels = [f"{g}  <span style='color:{GREY}'>n={n}</span>" for g, n in zip(groups.group, groups.molecules)]
    colours = [BLUE if (active is None or g == active) else BLUE_LIGHT for g in groups.group]
    outline = [SELECTED if g in marked else "rgba(0,0,0,0)" for g in groups.group]
    fig = go.Figure(go.Bar(y=labels, x=groups.score, orientation="h",
                           marker=dict(color=colours, line=dict(color=outline, width=3)), customdata=groups.group,
                           **KEEP, hovertemplate="%{customdata}: median " + label.lower()
                                                 + " %{x:.2f}<extra>click to focus</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}")
    fig.update_xaxes(title_text=f"median {label.lower()}", range=[0, 1.02])
    fig.update_yaxes(type="category")
    return _layout(fig, 28 * len(groups) + 90)


def seed_spread(seeds: pd.DataFrame, labels: dict[int, str], order: list[int]) -> go.Figure:
    """One row per atom (most important on top): the 5 seeds as grey dots, their mean as a blue bar."""
    fig = go.Figure()
    names = [labels[a] for a in order]
    mean = seeds.groupby("atom_index").importance.mean().reindex(order)
    fig.add_trace(go.Bar(y=names, x=mean, orientation="h", marker=dict(color=BLUE_LIGHT), name="mean",
                         hovertemplate="%{y}: mean %{x:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(y=[labels[a] for a in seeds.atom_index], x=seeds.importance, mode="markers",
                             marker=dict(size=7, color=BLUE, opacity=0.8, line=dict(color="white", width=0.5)),
                             text=seeds.seed, hovertemplate="%{y}: seed %{text} → %{x:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="GNNExplainer importance (0–1)", range=[0, 1.02])
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=names[::-1], tickfont=dict(size=10))
    return _layout(fig, max(220, 18 * len(order) + 80))


def feature_breakdown(features: pd.DataFrame, labels: dict[int, str], order: list[int]) -> go.Figure:
    """Per atom: mask of its element flag and of its hydrogen count (absent when it carries no hydrogens)."""
    rows = features.set_index("atom_index").reindex(order)
    names = [labels[a] for a in order]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=rows.element_mask, orientation="h", name="element", marker=dict(color=BLUE),
                         hovertemplate="%{y}: element mask %{x:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=rows.hydrogen_mask.fillna(0), orientation="h", name="hydrogens",
                         marker=dict(color=TREND), hovertemplate="%{y}: hydrogen mask %{x:.2f}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(title_text="feature mask (0–1)", range=[0, 1.02])
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=names[::-1], tickfont=dict(size=10))
    fig = _layout(fig, max(240, 26 * len(order) + 80))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return fig


def model_predictions(measured: float, shared: float, ours: dict[str, float]) -> go.Figure:
    names = ["Shared model"] + list(ours)
    values = [shared] + list(ours.values())
    fig = go.Figure()
    fig.add_vrect(x0=measured - 0.5, x1=measured + 0.5, fillcolor="rgba(128,128,128,0.10)", line_width=0)
    fig.add_vline(x=measured, line=dict(color=GREY, dash="dash", width=1.5))
    fig.add_annotation(x=measured, y=1.0, yref="paper", text=f"measured {measured:.2f}", showarrow=False,
                       yanchor="bottom", font=dict(size=11, color=GREY))
    fig.add_trace(go.Scatter(x=values, y=names, mode="markers",
                             marker=dict(size=11, color=[SELECTED] + [BLUE] * len(ours),
                                         line=dict(color="white", width=1)),
                             hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Predicted log S (grey band: within ±0.5 of measured)")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=names[::-1])
    return _layout(fig, 300)
