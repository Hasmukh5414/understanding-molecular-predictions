"""Plotly figures. Colour rules: blue = data / the selected thing, grey = references and context.

Each chart type matches its question:
  model_comparison          dot + error bar      compare a few summary numbers with their spread
  parity, error_vs_esol     scatter              every prediction; click one molecule
  residuals                 scatter + trend      signed error against measured log S (direction visible)
  characteristic_trends     small multiples      RMSE per group (low → high) for each characteristic, 90% intervals
  combination_grid          heatmap              one characteristic crossed with similarity to training
  functional_groups         horizontal bars      error per functional group, sorted, 90% intervals

Every figure carries `customdata` so a click or a box/lasso selection can be turned back into
a model, a prediction (row_key) or a characteristic. Plotly's own selection dimming is switched
off; the app draws the selection itself.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
GREY = "#9c9c9c"
INK = "#191919"
SELECTED = "#f47230"  # orange: only ever the selected molecule (and its functional groups)
TREND = "#00b894"  # teal: trend lines. Blue/orange/teal pass the palette validator (all pairs, light + dark)
ERROR_SCALE = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]  # one-hue sequential ramp
GRID = "rgba(128,128,128,0.15)"
KEEP = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
SPLIT_TITLES = {"random": "Random split", "scaffold": "Scaffold split (unseen ring cores)"}


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def _layout(fig: go.Figure, height: int, dragmode="zoom") -> go.Figure:
    """dragmode stays "zoom": in "select" mode Plotly swallows single clicks. Box/lasso are in the toolbar."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_color=INK), clickmode="event+select", dragmode=dragmode)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def _reference_line(fig: go.Figure, value: float, text: str, axis: str = "x") -> None:
    """One labelled reference line, label outside the data area so it never collides with marks."""
    if axis == "x":
        fig.add_vline(x=value, line=dict(color=GREY, dash="dash", width=1.5))
        fig.add_annotation(x=value, y=1.0, yref="paper", text=text, showarrow=False, xanchor="center",
                           yanchor="bottom", font=dict(size=11, color=GREY))
    else:
        fig.add_hline(y=value, line=dict(color=GREY, dash="dash", width=1.5))
        fig.add_annotation(x=1.0, xref="paper", y=value, text=text, showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(size=11, color=GREY))


def _ring(fig: go.Figure, x: float, y: float) -> None:
    """The selected molecule: a solid orange dot on top of everything, white edge to separate it."""
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="skip",
                             marker=dict(size=14, color=SELECTED, opacity=1, line=dict(color="white", width=2))))


def _points(fig: go.Figure, frame: pd.DataFrame, x: pd.Series, y: pd.Series, group_keys: set | None,
            hover: str, color: pd.Series | None = None) -> None:
    """Scatter of predictions; outside the active group they fade."""
    in_group = frame.row_key.isin(group_keys) if group_keys is not None else pd.Series(True, index=frame.index)
    for mask, opacity in ((~in_group, 0.12), (in_group, 0.85)):
        if not mask.any():
            continue
        part = frame[mask]
        marker = dict(size=7, opacity=opacity, line=dict(color="white", width=0.5),
                      color=BLUE if color is None else color[mask])
        if color is not None:
            marker |= dict(colorscale=ERROR_SCALE, cmin=0, cmax=float(color.quantile(0.98)),
                           colorbar=dict(title="|error|", thickness=10, len=0.5) if opacity > 0.5 else None)
        fig.add_trace(go.Scatter(x=x[mask], y=y[mask], mode="markers", marker=marker,
                                 customdata=np.stack([part.row_key, part.compound_id.str.strip()], axis=1),
                                 selected=dict(marker=dict(opacity=opacity)),
                                 unselected=dict(marker=dict(opacity=opacity)), hovertemplate=hover))


def model_comparison(summary: pd.DataFrame, selected: str, reference: dict[str, float],
                     labels: dict[str, str], split_types: list[str]) -> go.Figure:
    """Dot + error bar (mean ± sd over the chosen seeds) per model, one panel per chosen split type."""
    order = summary[summary.split_type == split_types[0]].sort_values("rmse_mean", ascending=False)["model"].tolist()
    fig = make_subplots(rows=1, cols=len(split_types), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[SPLIT_TITLES[s] for s in split_types])
    for col, split_type in enumerate(split_types, 1):
        part = summary[summary.split_type == split_type].set_index("model").loc[order].reset_index()
        fig.add_trace(go.Scatter(
            x=part["rmse_mean"], y=[labels[m] for m in part["model"]], mode="markers",
            error_x=dict(type="data", array=part["rmse_sd"], color=GREY, thickness=1.5, width=0),
            marker=dict(size=[14 if m == selected else 10 for m in part["model"]],
                        color=[BLUE if m == selected else GREY for m in part["model"]],
                        line=dict(color="white", width=2)),
            customdata=part["model"], **KEEP,
            hovertemplate="%{y}<br>RMSE %{x:.3f} ± %{error_x.array:.3f}<extra></extra>"), row=1, col=col)
        fig.add_vline(x=reference[split_type], line=dict(color=GREY, dash="dash", width=1.5), row=1, col=col)
        fig.add_annotation(x=reference[split_type], y=-0.6, text="ESOL equation", showarrow=False,
                           xanchor="right", yanchor="middle", font=dict(size=11, color=GREY), row=1, col=col)
    fig.update_xaxes(title_text="RMSE (log S) — lower is better")
    return _layout(fig, 300)


def parity(points: pd.DataFrame, selected_key: str | None, group_keys: set | None) -> go.Figure:
    lo = float(min(points.measured_log_s.min(), points.predicted_log_s.min())) - 0.5
    hi = float(max(points.measured_log_s.max(), points.predicted_log_s.max())) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi, hi, lo], y=[lo - 0.5, hi - 0.5, hi + 0.5, lo + 0.5], fill="toself",
                             fillcolor="rgba(156,156,156,0.15)", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash", width=1),
                             hoverinfo="skip"))
    _points(fig, points, points.measured_log_s, points.predicted_log_s, group_keys,
            "%{customdata[1]}<br>measured %{x:.2f} · predicted %{y:.2f}<extra></extra>", color=points.abs_error)
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row.measured_log_s, row.predicted_log_s)
    fig.update_xaxes(title_text="Measured log S", range=[lo, hi])
    fig.update_yaxes(title_text="Predicted log S", range=[lo, hi], showgrid=True, gridcolor=GRID, scaleanchor="x")
    return _layout(fig, 430)


def error_vs_esol(points: pd.DataFrame, selected_key: str | None, group_keys: set | None) -> go.Figure:
    """GNN error against ESOL-equation error. Same-direction corners: both wrong the same way."""
    esol_error = points.esol_prediction - points.measured_log_s
    limit = float(max(esol_error.abs().max(), points.error.abs().max())) + 0.3
    fig = go.Figure()
    fig.add_shape(type="rect", x0=-0.5, x1=0.5, y0=-limit, y1=limit, fillcolor="rgba(156,156,156,0.12)", line_width=0)
    fig.add_shape(type="rect", x0=-limit, x1=limit, y0=-0.5, y1=0.5, fillcolor="rgba(156,156,156,0.12)", line_width=0)
    _points(fig, points, esol_error, points.error, group_keys,
            "%{customdata[1]}<br>ESOL equation error %{x:+.2f} · GNN error %{y:+.2f}<extra></extra>")
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row.esol_prediction - row.measured_log_s, row.error)
    fig.update_xaxes(title_text="ESOL equation error (log S)", range=[-limit, limit])
    fig.update_yaxes(title_text="GNN error (log S)", range=[-limit, limit], showgrid=True, gridcolor=GRID,
                     scaleanchor="x")
    return _layout(fig, 430)


def residuals(points: pd.DataFrame, selected_key: str | None, group_keys: set | None, noise: float) -> go.Figure:
    """Signed error against measured log S, with the mean error per 1-log-unit bin as the trend.
    Above zero: predicted too soluble. The grey band is the typical measurement noise."""
    lo, hi = float(points.measured_log_s.min()) - 0.3, float(points.measured_log_s.max()) + 0.3
    fig = go.Figure()
    fig.add_shape(type="rect", x0=lo, x1=hi, y0=-noise, y1=noise, fillcolor="rgba(156,156,156,0.15)", line_width=0)
    fig.add_hline(y=0, line=dict(color=GREY, width=1))
    _points(fig, points, points.measured_log_s, points.error, group_keys,
            "%{customdata[1]}<br>measured %{x:.2f} · error %{y:+.2f}<extra></extra>")
    bins = pd.cut(points.measured_log_s, np.arange(np.floor(lo), np.ceil(hi) + 1, 1.0))
    trend = points.groupby(bins, observed=True).agg(x=("measured_log_s", "median"), y=("error", "mean"),
                                                    n=("error", "size"))
    trend = trend[trend.n >= 5]
    fig.add_trace(go.Scatter(x=trend.x, y=trend.y, mode="lines+markers", line=dict(color=TREND, width=2.5),
                             marker=dict(size=7, color=TREND), customdata=trend.n,
                             hovertemplate="mean error %{y:+.2f} (n=%{customdata})<extra>trend</extra>"))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row.measured_log_s, row.error)
    fig.add_annotation(x=0.99, y=0.99, xref="paper", yref="paper", text="↑ predicted too soluble", showarrow=False,
                       xanchor="right", yanchor="top", font=dict(size=11, color=GREY))
    fig.add_annotation(x=0.99, y=0.01, xref="paper", yref="paper", text="↓ predicted too insoluble",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=GREY))
    fig.update_xaxes(title_text="Measured log S", range=[lo, hi])
    fig.update_yaxes(title_text="Error = predicted − measured", showgrid=True, gridcolor=GRID)
    return _layout(fig, 430)


def functional_groups(groups: pd.DataFrame, overall: float, active: str | None) -> go.Figure:
    """Horizontal bars, hardest group on top; n in the label; whisker = 90% interval of the RMSE."""
    groups = groups.sort_values("rmse")
    labels = [f"{g}  <span style='color:{GREY}'>n={n}</span>" for g, n in zip(groups.group, groups.molecules)]
    colours = [BLUE if (active is None or g == active) else BLUE_LIGHT for g in groups.group]
    fig = go.Figure(go.Bar(
        y=labels, x=groups.rmse, orientation="h", marker=dict(color=colours),
        error_x=dict(type="data", symmetric=False, array=groups.high - groups.rmse,
                     arrayminus=groups.rmse - groups.low, color=GREY, thickness=1.5, width=3),
        customdata=groups.group, **KEEP, text=groups.description, textposition="none",
        meta=[f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(groups.low, groups.high)],
        hovertemplate="<b>%{customdata}</b>: %{text}<br>RMSE %{x:.2f} (90% interval %{meta})"
                      "<extra>click to make it the group</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}")
    fig.update_xaxes(title_text="RMSE (log S)", rangemode="tozero")
    fig.update_yaxes(type="category")
    return _layout(fig, 28 * len(groups) + 90)


def combination_grid(table: pd.DataFrame, x_title: str, y_title: str, active: tuple | None) -> go.Figure:
    """RMSE for every combination of two characteristics (columns x, rows y); text = RMSE and n.
    A transparent scatter over the cells makes them clickable (Streamlit cannot select heatmap cells)."""
    xs, ys = list(dict.fromkeys(table.x)), list(dict.fromkeys(table.y))
    z = [[None] * len(xs) for _ in ys]
    text = [[""] * len(xs) for _ in ys]
    for row in table.itertuples():
        z[ys.index(row.y)][xs.index(row.x)] = row.rmse
        text[ys.index(row.y)][xs.index(row.x)] = f"<b>{row.rmse:.2f}</b><br>n={row.molecules}"
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, text=text, texttemplate="%{text}", textfont=dict(size=12),
                               colorscale=ERROR_SCALE, hoverinfo="skip", xgap=3, ygap=3,
                               colorbar=dict(title="RMSE", thickness=10, len=0.8)))
    fig.add_trace(go.Scatter(
        x=table.x, y=table.y, mode="markers", marker=dict(size=40, opacity=0.001, color=INK),
        customdata=np.stack([table.x, table.y], axis=1), meta=table.molecules.tolist(), text=table.rmse.round(2),
        hovertemplate=x_title + " %{x}<br>" + y_title + " %{y}<br>RMSE %{text} · n=%{meta}"
                      "<extra>click to make it the group</extra>", **KEEP))
    if active is not None and active[0] in xs and active[1] in ys:
        i, j = xs.index(active[0]), ys.index(active[1])
        for colour, width in ((INK, 5), ("white", 2)):
            fig.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=j - 0.5, y1=j + 0.5, line=dict(color=colour, width=width))
    fig.update_xaxes(title_text=x_title, type="category", showgrid=False)
    fig.update_yaxes(title_text=y_title, type="category", showgrid=False)
    return _layout(fig, 360)


def characteristic_trends(panels: list[dict], selected: str, overall: float, columns: int = 5) -> go.Figure:
    """Small multiples: RMSE per group (low → high) for each ordered characteristic, all on the same axes.
    A rising line means error grows with that characteristic; a flat line means it hardly matters.
    Whiskers: 90% interval of each RMSE."""
    rows = -(-len(panels) // columns)
    fig = make_subplots(rows=rows, cols=columns, shared_yaxes=True, vertical_spacing=0.2, horizontal_spacing=0.025,
                        subplot_titles=[f"<b>{p['name']}</b>" if p["key"] == selected else p["name"] for p in panels])
    top = max(float(p["groups"].high.max()) for p in panels)
    for i, panel in enumerate(panels):
        row, col = i // columns + 1, i % columns + 1
        groups = panel["groups"]
        x = list(range(len(groups)))
        colour = BLUE if panel["key"] == selected else GREY
        fig.add_trace(go.Scatter(
            x=x, y=groups.rmse, mode="lines+markers", line=dict(color=colour, width=3 if colour == BLUE else 2),
            marker=dict(size=[max(6, min(14, 4 + n ** 0.5 / 1.5)) for n in groups.molecules], color=colour,
                        line=dict(color="white", width=1)),
            error_y=dict(type="data", symmetric=False, array=groups.high - groups.rmse,
                         arrayminus=groups.rmse - groups.low, color=colour, thickness=1.2, width=0),
            customdata=[panel["key"]] * len(groups), text=groups.group.astype(str), meta=groups.molecules.tolist(),
            **KEEP, hovertemplate=panel["name"] + " %{text}<br>RMSE %{y:.2f} · n=%{meta}<extra>click to cross it with similarity</extra>"),
            row=row, col=col)
        fig.add_hline(y=overall, line=dict(color=GREY, dash="dash", width=1), row=row, col=col)
        if panel["kind"] == "count":
            ticks = groups.group.astype(str).tolist()
        else:
            ticks = ["low"] + [""] * (len(groups) - 2) + ["high"]
        fig.update_xaxes(tickmode="array", tickvals=x, ticktext=ticks, range=[-0.4, len(groups) - 0.6],
                         showgrid=False, tickfont=dict(size=10), row=row, col=col)
    fig.update_yaxes(range=[0, top * 1.12], showgrid=True, gridcolor=GRID, tickfont=dict(size=10))
    fig.update_yaxes(title_text="RMSE", col=1)
    fig.update_annotations(font_size=12)
    return _layout(fig, 230 * rows + 40)
