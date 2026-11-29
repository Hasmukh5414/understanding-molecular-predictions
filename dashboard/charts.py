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


def model_comparison(summary: pd.DataFrame, selected: str, reference: dict[str, float],
                     labels: dict[str, str]) -> go.Figure:
    """Dot + error bar (mean ± sd over 3 seeds) per model, one panel per split type."""
    split_types = ["random", "scaffold"]
    order = (summary[summary.split_type == "random"].sort_values("rmse_mean", ascending=False)["model"].tolist())
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["Random split", "Scaffold split (unseen ring cores)"])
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


def parity(points: pd.DataFrame, selected_id: int | None, group_ids: set | None) -> go.Figure:
    lo = float(min(points.measured_log_s.min(), points.predicted_log_s.min())) - 0.5
    hi = float(max(points.measured_log_s.max(), points.predicted_log_s.max())) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi, hi, lo], y=[lo - 0.5, hi - 0.5, hi + 0.5, lo + 0.5], fill="toself",
                             fillcolor="rgba(156,156,156,0.12)", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash", width=1),
                             hoverinfo="skip"))
    in_group = points.record_id.isin(group_ids) if group_ids is not None else pd.Series(True, index=points.index)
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
            customdata=np.stack([part.record_id, part.compound_id], axis=1),
            selected=dict(marker=dict(opacity=opacity)), unselected=dict(marker=dict(opacity=opacity)),
            hovertemplate="%{customdata[1]}<br>measured %{x:.2f} · predicted %{y:.2f}<extra></extra>"))
    if selected_id is not None and (points.record_id == selected_id).any():
        row = points[points.record_id == selected_id].iloc[0]
        fig.add_trace(go.Scatter(x=[row.measured_log_s], y=[row.predicted_log_s], mode="markers",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                                 hoverinfo="skip"))
    fig.update_xaxes(title_text="Measured log S", range=[lo, hi])
    fig.update_yaxes(title_text="Predicted log S", range=[lo, hi], showgrid=True,
                     gridcolor="rgba(128,128,128,0.15)", scaleanchor="x")
    return _layout(fig, 420)


def group_errors(groups: pd.DataFrame, overall: float, active: str | None, marked: str | None,
                 x_title: str) -> go.Figure:
    """RMSE per molecule group with the overall RMSE as a reference line and n under each bar."""
    colours = [BLUE if g == active else (BLUE if active is None else BLUE_LIGHT) for g in groups["group"]]
    outline = [INK if g == marked else "rgba(0,0,0,0)" for g in groups["group"]]
    fig = go.Figure(go.Bar(
        x=groups["group"].astype(str), y=groups["rmse"], marker=dict(color=colours, line=dict(color=outline, width=2.5)),
        text=[f"n={n}" for n in groups["molecules"]], textposition="outside", textfont=dict(size=11, color=GREY),
        customdata=groups["group"].astype(str),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        hovertemplate="%{x}<br>RMSE %{y:.2f} · %{text}<br>mean error %{meta:+.2f}<extra></extra>",
        meta=groups["bias"].round(2).tolist()))
    fig.add_hline(y=overall, line=dict(color=GREY, dash="dash", width=1.5),
                  annotation_text=f"all molecules {overall:.2f}", annotation_position="top left",
                  annotation_font=dict(size=11, color=GREY))
    fig.update_yaxes(title_text="RMSE (log S)", rangemode="tozero", showgrid=True,
                     gridcolor="rgba(128,128,128,0.15)", range=[0, max(groups["rmse"].max(), overall) * 1.25])
    fig.update_xaxes(title_text=x_title, showgrid=False, type="category")
    return _layout(fig, 320)
