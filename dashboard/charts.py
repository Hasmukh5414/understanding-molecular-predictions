"""Plotly figures. Colour rules: blue = data / the selected thing, grey = references and context.

Each chart type matches its question:
  model_comparison          dot + error bar      compare a few summary numbers with their spread
  training_curves           line                 training and validation RMSE per epoch, best epoch marked
  parity, error_vs_esol     scatter              every prediction; click one molecule
  residuals                 scatter + trend      signed error against measured log S (direction visible)
  characteristic_trends     small multiples      RMSE per group (low → high) for every characteristic
  numeric_detail            scatter + trend      error against a continuous characteristic
  count_detail              box + points         error per count (rings, bonds...)
  functional_groups         horizontal bars      error per functional group, sorted
  settings_explored         strip                every setting tried per model, the chosen one highlighted
  setting_effects           small multiples      validation RMSE per value of each setting
  hard_for_all              heatmap              hardest predictions x models, signed error
  lookalikes                scatter              solubility jump to the closest training molecule: measured vs predicted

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
# Diverging blue <-> red with a grey midpoint: signed error (blue = predicted too insoluble, red = too soluble)
SIGNED_SCALE = [[0, "#0e3d7e"], [0.25, "#5fa3ee"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1, "#a8191b"]]
GRID = "rgba(128,128,128,0.15)"
KEEP = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
SPLIT_DASH = {"random": "solid", "scaffold": "dash"}  # split types are told apart by line style, not colour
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


def _label_points(fig: go.Figure, x: pd.Series, y: pd.Series, names: pd.Series, offsets=((40, -30), (-40, 30))) -> None:
    """Name a few points directly on the chart (embedded annotation), with a thin leader line."""
    for i, (xi, yi, name) in enumerate(zip(x, y, names)):
        ax, ay = offsets[i % len(offsets)]
        fig.add_annotation(x=xi, y=yi, text=name, showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=GREY,
                           ax=ax, ay=ay, font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,0.8)")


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


def _row_bands(fig: go.Figure, n_rows: int, highlight: int | None = None) -> None:
    """Light alternating bands behind the rows of a dot chart; the highlighted row (the model under
    investigation) is tinted blue. Bands span the whole width, across subplots."""
    for i in range(n_rows):
        if i == highlight:
            colour = "rgba(37,125,224,0.10)"
        elif i % 2 == 0:
            colour = "rgba(128,128,128,0.07)"
        else:
            continue
        fig.add_shape(type="rect", xref="paper", yref="y", x0=0, x1=1, y0=i - 0.5, y1=i + 0.5, fillcolor=colour,
                      line_width=0, layer="below")


def model_comparison(summary: pd.DataFrame, selected: str, reference: dict[str, float],
                     labels: dict[str, str], split_types: list[str], metric: str = "RMSE",
                     order: list[str] | None = None) -> go.Figure:
    """Dot + error bar (mean ± sd over the chosen seeds) per model, one panel per chosen split type.
    summary has columns value_mean / value_sd for the chosen metric (RMSE or MAE).
    order: models from top to bottom, kept fixed across selections (default: by the first split's mean)."""
    if order is None:
        order = summary[summary.split_type == split_types[0]].sort_values("value_mean")["model"].tolist()
    order = [m for m in order if m in set(summary.model)][::-1]  # Plotly draws the first category at the bottom
    fig = make_subplots(rows=1, cols=len(split_types), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[SPLIT_TITLES[s] for s in split_types])
    for col, split_type in enumerate(split_types, 1):
        part = summary[summary.split_type == split_type].set_index("model").loc[order].reset_index()
        fig.add_trace(go.Scatter(
            x=part["value_mean"], y=list(range(len(order))), mode="markers",
            error_x=dict(type="data", array=part["value_sd"], color=GREY, thickness=1.5, width=0),
            marker=dict(size=[14 if m == selected else 10 for m in part["model"]],
                        color=[BLUE if m == selected else GREY for m in part["model"]],
                        line=dict(color="white", width=2)),
            customdata=part["model"], text=[labels[m] for m in part["model"]], **KEEP,
            hovertemplate="%{text}<br>" + metric + " %{x:.3f} ± %{error_x.array:.3f}<extra></extra>"), row=1, col=col)
        fig.add_vline(x=reference[split_type], line=dict(color=GREY, dash="dash", width=1.5), row=1, col=col)
        fig.add_annotation(x=reference[split_type], y=-0.6, text="ESOL equation", showarrow=False,
                           xanchor="right", yanchor="middle", font=dict(size=11, color=GREY), row=1, col=col)
    fig.update_xaxes(title_text=f"{metric} (log S) — lower is better")
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(order))), range=[-0.6, len(order) - 0.4],
                     ticktext=[f"<b>{labels[m]}</b>" if m == selected else labels[m] for m in order])
    _row_bands(fig, len(order), order.index(selected) if selected in order else None)
    return _layout(fig, 300)


def training_curves(history: pd.DataFrame, best: dict, split_types: list[str], seed: int) -> go.Figure:
    """One run per split type (the chosen seed), one panel each: training and validation RMSE per epoch.
    Dotted line + dot: the best validation epoch, the checkpoint that was kept. Shaded: the epochs after it
    without improvement, until early stopping."""
    fig = make_subplots(rows=1, cols=len(split_types), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[f"{SPLIT_TITLES[s]} · seed {seed}" for s in split_types])
    for col, split_type in enumerate(split_types, 1):
        run = history[(history.split_type == split_type) & (history.seed == seed)]
        for column, colour, name in (("train_rmse", GREY, "Training error (measured during training)"),
                                     ("validation_rmse", BLUE, "Validation error")):
            fig.add_trace(go.Scatter(x=run.epoch, y=run[column], mode="lines", line=dict(color=colour, width=2),
                                     name=name, legendgroup=name, showlegend=col == 1,
                                     hovertemplate=f"{name}<br>epoch %{{x}} · RMSE %{{y:.2f}}<extra></extra>"),
                          row=1, col=col)
        epoch, stopped = best[(split_type, seed)], int(run.epoch.max())
        value = float(run.loc[run.epoch == epoch, "validation_rmse"].iloc[0])
        fig.add_vrect(x0=epoch, x1=stopped, fillcolor="rgba(156,156,156,0.12)", line_width=0, row=1, col=col)
        fig.add_vline(x=epoch, line=dict(color=BLUE, dash="dot", width=1.5), row=1, col=col)
        fig.add_trace(go.Scatter(x=[epoch], y=[value], mode="markers", name="Kept checkpoint (best validation epoch)",
                                 legendgroup="kept", showlegend=col == 1,
                                 marker=dict(size=9, color=BLUE, line=dict(color="white", width=1.5)),
                                 hovertemplate=f"kept epoch {epoch} · validation RMSE {value:.2f}<extra></extra>"),
                      row=1, col=col)
        xref = "x" if col == 1 else f"x{col}"
        fig.add_annotation(x=epoch, y=1.3, xref=xref, yref="y", text=f"kept: epoch {epoch}<br>validation {value:.2f}",
                           showarrow=False, xanchor="right", align="right", xshift=-6, font=dict(size=11, color=BLUE))
        fig.add_annotation(x=(epoch + stopped) / 2, y=1.3, xref=xref, yref="y",
                           text=f"{stopped - epoch} epochs without<br>improvement → stop", showarrow=False,
                           font=dict(size=11, color=GREY))
    fig.update_xaxes(title_text="Epoch", showgrid=False)
    fig.update_yaxes(range=[0, 1.5], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="RMSE (log S)", col=1)
    _layout(fig, 340)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=1.12, x=0), margin=dict(t=70))
    return fig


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
    pool = points[points.row_key.isin(group_keys)] if group_keys is not None else points
    worst = pool.nlargest(3, "abs_error").drop_duplicates("record_id")
    _label_points(fig, worst.measured_log_s, worst.predicted_log_s, worst.compound_id.str.strip(),
                  offsets=[(-60, -25) if e > 0 else (60, 25) for e in worst.error])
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


def quadrant_shares(gnn_error: pd.Series, esol_error: pd.Series, tolerance: float = 0.5) -> dict:
    """Share of predictions where each method is within ±tolerance log S."""
    gnn_ok, esol_ok = gnn_error.abs() <= tolerance, esol_error.abs() <= tolerance
    return {"both right": float((gnn_ok & esol_ok).mean()), "only GNN right": float((gnn_ok & ~esol_ok).mean()),
            "only ESOL right": float((~gnn_ok & esol_ok).mean()), "both wrong": float((~gnn_ok & ~esol_ok).mean())}


def residuals(points: pd.DataFrame, selected_key: str | None, group_keys: set | None, noise: float,
              by_split: bool = False, notes: list[tuple[float, float, str]] = ()) -> go.Figure:
    """Signed error against measured log S, with the mean error per 1-log-unit bin as the trend
    (with by_split: one trend per split type, random solid, scaffold dashed).
    Above zero: predicted too soluble. The grey band is the typical measurement noise."""
    lo, hi = float(points.measured_log_s.min()) - 0.3, float(points.measured_log_s.max()) + 0.3
    fig = go.Figure()
    fig.add_shape(type="rect", x0=lo, x1=hi, y0=-noise, y1=noise, fillcolor="rgba(156,156,156,0.15)", line_width=0)
    fig.add_hline(y=0, line=dict(color=GREY, width=1))
    _points(fig, points, points.measured_log_s, points.error, group_keys,
            "%{customdata[1]}<br>measured %{x:.2f} · error %{y:+.2f}<extra></extra>")
    bins = pd.cut(points.measured_log_s, np.arange(np.floor(lo), np.ceil(hi) + 1, 1.0))
    lines = [(s, points.split_type == s) for s in SPLIT_DASH] if by_split else [("all", points.index == points.index)]
    for name, mask in lines:
        trend = points[mask].groupby(bins[mask], observed=True).agg(
            x=("measured_log_s", "median"), y=("error", "mean"), n=("error", "size"))
        trend = trend[trend.n >= 5]
        fig.add_trace(go.Scatter(x=trend.x, y=trend.y, mode="lines+markers",
                                 line=dict(color=TREND, width=2.5, dash=SPLIT_DASH.get(name, "solid")),
                                 marker=dict(size=7, color=TREND), customdata=trend.n,
                                 hovertemplate="mean error %{y:+.2f} (n=%{customdata})<extra>"
                                               + ("trend" if name == "all" else name) + "</extra>"))
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row.measured_log_s, row.error)
    middle = (lo + hi) / 2
    for x, y, text in notes:  # embedded annotation: the mean bias at either end of the range, label pulled inward
        fig.add_annotation(x=x, y=y, text=text, showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5,
                           arrowcolor=TREND, ax=50 if x < middle else -50, ay=-45 if y > 0 else 45,
                           font=dict(size=12, color=INK),
                           bgcolor="rgba(255,255,255,0.85)", bordercolor=TREND, borderpad=3)
    fig.add_annotation(x=0.99, y=0.99, xref="paper", yref="paper", text="↑ predicted too soluble", showarrow=False,
                       xanchor="right", yanchor="top", font=dict(size=11, color=GREY))
    fig.add_annotation(x=0.99, y=0.01, xref="paper", yref="paper", text="↓ predicted too insoluble",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=GREY))
    fig.update_xaxes(title_text="Measured log S", range=[lo, hi])
    fig.update_yaxes(title_text="Error = predicted − measured", showgrid=True, gridcolor=GRID)
    return _layout(fig, 430)


def numeric_detail(points: pd.DataFrame, column: str, title: str, selected_key: str | None,
                   group_keys: set | None, overall: float) -> go.Figure:
    """Absolute error against a continuous characteristic, with RMSE per quintile as the trend."""
    fig = go.Figure()
    _points(fig, points, points[column], points.abs_error, group_keys,
            "%{customdata[1]}<br>" + title + " %{x:.2f} · |error| %{y:.2f}<extra></extra>")
    quintiles = pd.qcut(points[column], 5, duplicates="drop")
    trend = points.groupby(quintiles, observed=True).agg(x=(column, "median"), rmse=("error", rmse))
    fig.add_trace(go.Scatter(x=trend.x, y=trend.rmse, mode="lines+markers", line=dict(color=TREND, width=2.5),
                             marker=dict(size=7, color=TREND), hovertemplate="RMSE %{y:.2f}<extra>trend</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}", axis="y")
    if selected_key is not None and (points.row_key == selected_key).any():
        row = points[points.row_key == selected_key].iloc[0]
        _ring(fig, row[column], row.abs_error)
    fig.update_xaxes(title_text=title)
    fig.update_yaxes(title_text="Absolute error (log S)", showgrid=True, gridcolor=GRID, rangemode="tozero")
    return _layout(fig, 380)


def count_detail(points: pd.DataFrame, labels: pd.Series, order: list[str], title: str, selected_key: str | None,
                 group_keys: set | None, overall: float) -> go.Figure:
    """Absolute error per count category: box for the spread, jittered points for single molecules,
    RMSE per category as the trend."""
    fig = go.Figure()
    counts = labels.value_counts()
    for i, group in enumerate(order):
        values = points.abs_error[labels == group]
        fig.add_trace(go.Box(x=[i] * len(values), y=values, boxpoints=False, fillcolor="rgba(0,0,0,0)",
                             line=dict(color=GREY, width=1.5), hoverinfo="skip", width=0.55))
    jitter = pd.Series(np.random.default_rng(0).uniform(-0.2, 0.2, len(points)), index=points.index)
    position = labels.map({g: i for i, g in enumerate(order)}).astype(float) + jitter
    _points(fig, points, position, points.abs_error, group_keys, "%{customdata[1]}<br>|error| %{y:.2f}<extra></extra>")
    per_group = [rmse(points.error[labels == g]) for g in order]
    fig.add_trace(go.Scatter(x=list(range(len(order))), y=per_group, mode="lines+markers",
                             line=dict(color=TREND, width=2.5), marker=dict(size=7, color=TREND),
                             hovertemplate="RMSE %{y:.2f}<extra>trend</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}", axis="y")
    if selected_key is not None and (points.row_key == selected_key).any():
        index = points.index[points.row_key == selected_key][0]
        _ring(fig, float(position[index]), float(points.abs_error[index]))
    fig.update_xaxes(title_text=title, tickmode="array", tickvals=list(range(len(order))),
                     ticktext=[f"{g}<br><span style='color:{GREY}'>n={counts.get(g, 0)}</span>" for g in order],
                     range=[-0.6, len(order) - 0.4], showgrid=False)
    fig.update_yaxes(title_text="Absolute error (log S)", showgrid=True, gridcolor=GRID, rangemode="tozero")
    return _layout(fig, 380)


def functional_groups(groups: pd.DataFrame, overall: float, active: str | None, marked: set) -> go.Figure:
    """Horizontal bars, hardest group on top; n in the label, no text on the bars."""
    groups = groups.sort_values("rmse")
    labels = [f"{g}  <span style='color:{GREY}'>n={n}</span>" for g, n in zip(groups.group, groups.molecules)]
    colours = [BLUE if (active is None or g == active) else BLUE_LIGHT for g in groups.group]
    outline = [SELECTED if g in marked else "rgba(0,0,0,0)" for g in groups.group]
    fig = go.Figure(go.Bar(
        y=labels, x=groups.rmse, orientation="h", marker=dict(color=colours, line=dict(color=outline, width=3)),
        customdata=groups.group, **KEEP, meta=groups.bias.round(2).tolist(),
        hovertemplate="%{customdata}: RMSE %{x:.2f}<br>mean error %{meta:+.2f} (+ = predicted too soluble)"
                      "<extra>click to focus</extra>"))
    _reference_line(fig, overall, f"all molecules {overall:.2f}")
    fig.update_xaxes(title_text="RMSE (log S)", rangemode="tozero")
    fig.update_yaxes(type="category")
    return _layout(fig, 28 * len(groups) + 90)


def characteristic_trends(panels: list[dict], selected: str, overall: float, columns: int = 5) -> go.Figure:
    """Small multiples: RMSE per group (low → high) for each ordered characteristic, all on the same axes.
    A rising line means error grows with that characteristic; a flat line means it hardly matters.
    Random and scaffold splits are drawn as separate lines when both are shown."""
    rows = -(-len(panels) // columns)
    fig = make_subplots(rows=rows, cols=columns, shared_yaxes=True, vertical_spacing=0.2, horizontal_spacing=0.025,
                        subplot_titles=[f"<b>{p['name']}</b>" if p["key"] == selected else p["name"] for p in panels])
    top = max(float(p["groups"].filter(like="rmse").max().max()) for p in panels)
    for i, panel in enumerate(panels):
        row, col = i // columns + 1, i % columns + 1
        groups = panel["groups"]
        x = list(range(len(groups)))
        colour = BLUE if panel["key"] == selected else GREY
        series = [(s, f"rmse_{s}") for s in SPLIT_DASH if f"rmse_{s}" in groups] or [("all", "rmse")]
        for name, column in series:
            label = "" if name == "all" else f" ({name})"
            fig.add_trace(go.Scatter(
                x=x, y=groups[column], mode="lines+markers",
                line=dict(color=colour, width=3 if colour == BLUE else 2, dash=SPLIT_DASH.get(name, "solid")),
                marker=dict(size=[max(6, min(14, 4 + n ** 0.5 / 1.5)) for n in groups.molecules], color=colour,
                            line=dict(color="white", width=1)),
                customdata=[panel["key"]] * len(groups), text=groups.group.astype(str), meta=groups.molecules.tolist(),
                **KEEP, hovertemplate=panel["name"] + " %{text}" + label
                                      + "<br>RMSE %{y:.2f} · n=%{meta}<extra>click for detail</extra>"),
                row=row, col=col)
        fig.add_hline(y=overall, line=dict(color=GREY, dash="dot", width=1), row=row, col=col)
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


def settings_explored(settings: pd.DataFrame, chosen: dict[str, str], labels: dict[str, str], axis_title: str,
                      metric: str = "RMSE", order: list[str] | None = None, selected: str | None = None) -> go.Figure:
    """Every setting tried, one row per model: x = its score (column `score`) on the chosen runs.
    Grey dots: the other settings; blue: the chosen one. order: models from top to bottom, kept fixed across
    selections (default: by the chosen setting's score). selected: the model under investigation (tinted row)."""
    if order is None:
        order = settings[settings.config_id.isin(chosen.values())].sort_values("score").model.tolist()
    order = [m for m in order if m in set(settings.model)][::-1]  # Plotly draws the first row at the bottom
    fig = go.Figure()
    for model in order:
        part = settings[(settings.model == model) & (settings.config_id != chosen[model])]
        jitter = np.random.default_rng(len(model)).uniform(-0.18, 0.18, len(part))
        fig.add_trace(go.Scatter(
            x=part.score, y=order.index(model) + jitter, mode="markers",
            marker=dict(size=8, color=GREY, opacity=0.55, line=dict(color="white", width=1)),
            text=part.params, hovertemplate=labels[model] + f" · {metric} %{{x:.3f}}<br>%{{text}}<extra></extra>"))
    # The chosen settings last, in one trace, so they are always drawn on top of the grey dots.
    best = settings[settings.config_id == settings.model.map(chosen)].set_index("model").loc[order]
    fig.add_trace(go.Scatter(
        x=best.score, y=list(range(len(order))), mode="markers",
        marker=dict(size=13, color=BLUE, line=dict(color="white", width=2)), text=best.params,
        customdata=[labels[m] for m in order],
        hovertemplate="%{customdata} · chosen · " + metric + " %{x:.3f}<br>%{text}<extra></extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(order))), range=[-0.6, len(order) - 0.4],
                     ticktext=[f"<b>{labels[m]}</b>" if m == selected else labels[m] for m in order])
    _row_bands(fig, len(order), order.index(selected) if selected in order else None)
    fig.update_xaxes(title_text=axis_title)
    return _layout(fig, 40 * len(order) + 90)


def setting_effects(effects: list[dict], metric: str = "RMSE") -> go.Figure:
    """One panel per setting: median validation score per value (dot) with the middle half of settings (bar).
    effects: [{"name", "values": [str], "median": [float], "q1": [float], "q3": [float], "n": [int]}]"""
    fig = make_subplots(rows=1, cols=len(effects), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[e["name"] for e in effects])
    for col, effect in enumerate(effects, 1):
        x = list(range(len(effect["values"])))
        median, q1, q3 = (np.array(effect[k]) for k in ("median", "q1", "q3"))
        worst = int(np.argmax(median)) if median.max() - median.min() > 0.05 else -1  # only a clear worst value
        fig.add_trace(go.Scatter(
            x=x, y=median, mode="markers",
            error_y=dict(type="data", symmetric=False, array=q3 - median, arrayminus=median - q1, color=GREY,
                         thickness=1.5, width=0),
            marker=dict(size=10, color=[BLUE if i != worst else INK for i in x], line=dict(color="white", width=2)),
            text=effect["values"], meta=effect["n"],
            hovertemplate=effect["name"] + f" %{{text}}<br>median {metric} %{{y:.3f}} · %{{meta}} settings<extra></extra>"),
            row=1, col=col)
        fig.update_xaxes(tickmode="array", tickvals=x, ticktext=effect["values"], range=[-0.6, len(x) - 0.4],
                         showgrid=False, tickfont=dict(size=10), row=1, col=col)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, tickfont=dict(size=10))
    fig.update_yaxes(title_text=f"Validation {metric}", col=1)
    fig.update_annotations(font_size=12)
    return _layout(fig, 260)


def hard_for_all(matrix: pd.DataFrame, names: list[str], row_keys: list[str], selected_key: str | None,
                 selected_model: str) -> go.Figure:
    """Rows: the hardest predictions; columns: models. Colour = signed error (diverging, grey = 0).
    A row that is dark in every column is hard for every model; a single dark cell is one model's mistake."""
    limit = 2.5
    z = matrix.to_numpy()
    text = np.vectorize(lambda v: f"{v:+.1f}")(z)
    custom = np.array([[[key, name] for _ in matrix.columns] for key, name in zip(row_keys, names)])
    fig = go.Figure(go.Heatmap(
        z=z, x=list(matrix.columns), y=list(range(len(names))), zmin=-limit, zmax=limit, colorscale=SIGNED_SCALE,
        text=text, texttemplate="%{text}", textfont=dict(size=10), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="error", side="right"), thickness=10, len=0.6,
                      tickvals=[-2, -1, 0, 1, 2], ticktext=["−2 too insoluble", "−1", "0", "+1", "+2 too soluble"]),
        hoverinfo="skip"))
    # Heatmap cells do not send selections; an invisible marker on every cell carries hover and click.
    xs, ys = np.meshgrid(np.arange(len(matrix.columns)), np.arange(len(names)))
    fig.add_trace(go.Scatter(
        x=np.array(matrix.columns)[xs.ravel()], y=ys.ravel(), mode="markers",
        marker=dict(size=18, symbol="square", color="rgba(0,0,0,0)"), **KEEP,
        customdata=custom.reshape(-1, 2), meta=z.ravel().tolist(),
        hovertemplate="%{customdata[1]}<br>%{x}: error %{meta:+.2f}<extra>click to inspect</extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(names))), ticktext=names, autorange="reversed",
                     showgrid=False, tickfont=dict(size=11))
    fig.update_xaxes(side="top", showgrid=False, tickfont=dict(size=11))
    if selected_model in matrix.columns:
        i = list(matrix.columns).index(selected_model)
        fig.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=-0.5, y1=len(names) - 0.5,
                      line=dict(color=BLUE, width=2))
    if selected_key in row_keys:
        j = row_keys.index(selected_key)
        fig.add_shape(type="rect", x0=-0.5, x1=len(matrix.columns) - 0.5, y0=j - 0.5, y1=j + 0.5,
                      line=dict(color=SELECTED, width=2.5))
    fig = _layout(fig, 24 * len(names) + 70)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig




def lookalikes(pairs: pd.DataFrame, jump: float, selected_key: str | None, group_keys: set | None) -> go.Figure:
    """Each molecule against its closest training molecule: x = measured difference, y = predicted difference
    (both relative to the look-alike's measured value). Diagonal: the model reproduces the difference.
    Shaded corners: wrong direction. Pairs whose measured difference is below `jump` are faded."""
    limit = float(max(pairs.measured_jump.abs().max(), pairs.predicted_jump.abs().max())) + 0.4
    fig = go.Figure()
    for x0, x1, y0, y1 in ((0, limit, -limit, 0), (-limit, 0, 0, limit)):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor="rgba(214,69,61,0.07)", line_width=0)
    fig.add_shape(type="rect", x0=-jump, x1=jump, y0=-limit, y1=limit, fillcolor="rgba(156,156,156,0.10)",
                  line_width=0)
    fig.add_trace(go.Scatter(x=[-limit, limit], y=[-limit, limit], mode="lines", hoverinfo="skip",
                             line=dict(color=GREY, dash="dash", width=1)))
    cliff_keys = set(pairs.row_key[pairs.measured_jump.abs() >= jump])
    keys = cliff_keys if group_keys is None else cliff_keys & group_keys
    _points(fig, pairs, pairs.measured_jump, pairs.predicted_jump, keys,
            "%{customdata[1]}<br>really %{x:+.2f} vs its look-alike · predicted %{y:+.2f}<extra></extra>")
    if selected_key is not None and (pairs.row_key == selected_key).any():
        row = pairs[pairs.row_key == selected_key].iloc[0]
        _ring(fig, row.measured_jump, row.predicted_jump)
    fig.add_annotation(x=0.99, y=0.02, xref="paper", yref="paper", text="wrong direction", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=11, color=GREY))
    fig.add_annotation(x=0.01, y=0.98, xref="paper", yref="paper", text="wrong direction", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=11, color=GREY))
    fig.update_xaxes(title_text="Measured: more soluble than its look-alike by (log S)", range=[-limit, limit])
    fig.update_yaxes(title_text="Predicted: more soluble by (log S)", range=[-limit, limit], showgrid=True,
                     gridcolor=GRID)
    return _layout(fig, 430)
