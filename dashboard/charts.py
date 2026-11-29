"""Plotly figures. Colour rules: blue = the selected thing, grey = everything else / references.
Plotly's own click-dimming is switched off (selected/unselected opacity); the app draws selection itself.

Every figure carries `customdata` so a click can be turned back into a model,
a molecule or a molecule group.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
GREY = "#9c9c9c"
GREY_LIGHT = "#d9d9d9"
INK = "#191919"
ERROR_SCALE = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]  # one-hue sequential ramp


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      hoverlabel=dict(bgcolor="white"), clickmode="event+select")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


SPLIT_TITLES = {"random": "Random split", "scaffold": "Scaffold split (unseen ring cores)"}


def model_comparison(summary: pd.DataFrame, selected: str, reference: dict[str, float],
                     labels: dict[str, str], split_types: list[str]) -> go.Figure:
    """Dot + error bar (mean ± sd over the chosen seeds) per model, one panel per chosen split type.
    Models are sorted by the first panel, best at the top."""
    order = (summary[summary.split_type == split_types[0]].sort_values("rmse_mean", ascending=False)["model"].tolist())
    fig = make_subplots(rows=1, cols=len(split_types), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[SPLIT_TITLES[s] for s in split_types])
    for col, split_type in enumerate(split_types, 1):
        part = summary[summary.split_type == split_type].set_index("model").loc[order].reset_index()
        colours = [BLUE if m == selected else GREY for m in part["model"]]
        fig.add_trace(go.Scatter(
            x=part["rmse_mean"], y=[labels[m] for m in part["model"]], mode="markers",
            error_x=dict(type="data", array=part["rmse_sd"], color=GREY_LIGHT, thickness=2, width=0),
            marker=dict(size=[14 if m == selected else 10 for m in part["model"]], color=colours,
                        line=dict(color="white", width=2)),
            customdata=part["model"],
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hovertemplate="%{y}<br>RMSE %{x:.3f} ± %{error_x.array:.3f} (3 seeds)<extra></extra>"),
            row=1, col=col)
        fig.add_vline(x=reference[split_type], line=dict(color=GREY, dash="dash", width=1.5), row=1, col=col)
        fig.add_annotation(x=reference[split_type], y=1.0, yref="y domain", text="ESOL equation",
                           showarrow=False, xanchor="right", font=dict(size=11, color=GREY), row=1, col=col)
    fig.update_xaxes(title_text="RMSE (log S) — lower is better")
    return _layout(fig, 300)


def parity(points: pd.DataFrame, selected_key: str | None, group_keys: set | None) -> go.Figure:
    lo = float(min(points.measured_log_s.min(), points.predicted_log_s.min())) - 0.5
    hi = float(max(points.measured_log_s.max(), points.predicted_log_s.max())) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi, hi, lo], y=[lo - 0.5, hi - 0.5, hi + 0.5, lo + 0.5], fill="toself",
                             fillcolor="rgba(156,156,156,0.12)", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash", width=1),
                             hoverinfo="skip"))
    in_group = points.row_key.isin(group_keys) if group_keys is not None else pd.Series(True, index=points.index)
    for mask, opacity in ((~in_group, 0.15), (in_group, 0.9)):
        part = points[mask]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part.measured_log_s, y=part.predicted_log_s, mode="markers",
            marker=dict(size=8, color=part.abs_error, colorscale=ERROR_SCALE, cmin=0,
                        cmax=float(points.abs_error.quantile(0.98)), opacity=opacity,
                        line=dict(color="white", width=0.5),
                        colorbar=dict(title="|error|", thickness=10, len=0.6) if opacity > 0.5 else None),
            customdata=np.stack([part.row_key, part.compound_id], axis=1),
            selected=dict(marker=dict(opacity=opacity)), unselected=dict(marker=dict(opacity=opacity)),
            hovertemplate="%{customdata[1]}<br>measured %{x:.2f} · predicted %{y:.2f}<extra></extra>"))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        fig.add_trace(go.Scatter(x=[row.measured_log_s], y=[row.predicted_log_s], mode="markers",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                                 hoverinfo="skip"))
    fig.update_xaxes(title_text="Measured log S", range=[lo, hi])
    fig.update_yaxes(title_text="Predicted log S", range=[lo, hi], showgrid=True,
                     gridcolor="rgba(128,128,128,0.15)", scaleanchor="x")
    return _layout(fig, 420)


def group_errors(groups: pd.DataFrame, overall: float, active: str | None, marked: str | None,
                 x_title: str, noise: float = 0.6) -> go.Figure:
    """RMSE per molecule group, with the overall RMSE and the measurement-noise level as references.
    Bar labels: group size and mean error direction (↑ predicted too soluble, ↓ too insoluble)."""
    colours = [BLUE if g == active else (BLUE if active is None else BLUE_LIGHT) for g in groups["group"]]
    marked = {marked} if isinstance(marked, str) else (marked or set())
    outline = [INK if str(g) in marked else "rgba(0,0,0,0)" for g in groups["group"]]
    fig = go.Figure(go.Bar(
        x=groups["group"].astype(str), y=groups["rmse"], marker=dict(color=colours, line=dict(color=outline, width=2.5)),
        text=[f"n={n}<br>{'↑' if b > 0 else '↓'}{abs(b):.2f}" for n, b in zip(groups["molecules"], groups["bias"])],
        textposition="outside", textfont=dict(size=11, color=GREY),
        customdata=groups["group"].astype(str),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        hovertemplate="%{x}<br>RMSE %{y:.2f}<br>mean error %{meta:+.2f} (+ = predicted too soluble)<extra></extra>",
        meta=groups["bias"].round(2).tolist()))
    fig.add_hline(y=overall, line=dict(color=GREY, dash="dash", width=1.5),
                  annotation_text=f"all molecules {overall:.2f}", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    fig.add_hline(y=noise, line=dict(color=GREY_LIGHT, dash="dot", width=1.5),
                  annotation_text=f"measurement noise ≈{noise:.1f}", annotation_position="bottom right",
                  annotation_font=dict(size=10, color=GREY))
    fig.update_yaxes(title_text="RMSE (log S)", rangemode="tozero", showgrid=True,
                     gridcolor="rgba(128,128,128,0.15)", range=[0, max(groups["rmse"].max(), overall) * 1.35])
    fig.update_xaxes(title_text=x_title, showgrid=False, type="category")
    return _layout(fig, 320)


def error_vs_esol(points: pd.DataFrame, selected_key: str | None, group_keys: set | None) -> go.Figure:
    """GNN error against ESOL-equation error. Top-right/bottom-left corners: both wrong in the same
    direction, which points at the measurement or a genuinely hard molecule rather than the GNN."""
    esol_error = points.esol_prediction - points.measured_log_s
    limit = float(max(esol_error.abs().max(), points.error.abs().max())) + 0.3
    fig = go.Figure()
    for value in (-0.5, 0.5):
        fig.add_vline(x=value, line=dict(color=GREY_LIGHT, width=1))
        fig.add_hline(y=value, line=dict(color=GREY_LIGHT, width=1))
    in_group = points.row_key.isin(group_keys) if group_keys is not None else pd.Series(True, index=points.index)
    for mask, opacity in ((~in_group, 0.15), (in_group, 0.9)):
        part = points[mask]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=esol_error[mask], y=part.error, mode="markers",
            marker=dict(size=8, color=BLUE, opacity=opacity, line=dict(color="white", width=0.5)),
            customdata=np.stack([part.row_key, part.compound_id], axis=1),
            selected=dict(marker=dict(opacity=opacity)), unselected=dict(marker=dict(opacity=opacity)),
            hovertemplate="%{customdata[1]}<br>ESOL equation error %{x:+.2f} · GNN error %{y:+.2f}<extra></extra>"))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        fig.add_trace(go.Scatter(x=[row.esol_prediction - row.measured_log_s], y=[row.error], mode="markers",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                                 hoverinfo="skip"))
    fig.update_xaxes(title_text="ESOL equation error (log S)", range=[-limit, limit])
    fig.update_yaxes(title_text="GNN error (log S)", range=[-limit, limit], showgrid=True,
                     gridcolor="rgba(128,128,128,0.15)", scaleanchor="x")
    return _layout(fig, 420)
