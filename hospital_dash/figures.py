# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from settings import *
from data_utils import circadian_binned_mean, event_aligned, sankey_counts

def fig_timeseries(rows):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scattergl(x=rows["dt"], y=rows[BG_COL], mode="lines",
                               name="BG (mmol/L)"), secondary_y=False)
    # события (точки)
    if rows[CARB_COL].fillna(0).gt(0).any():
        fig.add_trace(go.Scatter(x=rows.loc[rows[CARB_COL]>0,"dt"],
                                 y=rows.loc[rows[CARB_COL]>0,BG_COL],
                                 mode="markers", name="Meal (g>0)",
                                 marker=dict(symbol="triangle-up", size=8, opacity=0.7)))
    if rows[INS_COL].fillna(0).gt(0).any():
        fig.add_trace(go.Scatter(x=rows.loc[rows[INS_COL]>0,"dt"],
                                 y=rows.loc[rows[INS_COL]>0,BG_COL],
                                 mode="markers", name="Bolus (U>0)",
                                 marker=dict(symbol="x", size=8, opacity=0.7)))
    # вторые оси
    fig.add_trace(go.Bar(x=rows["dt"], y=rows[INS_COL], name="Insulin (U)", opacity=.35),
                  secondary_y=True)
    fig.add_trace(go.Bar(x=rows["dt"], y=rows[CARB_COL], name="Carbs (g)", opacity=.35),
                  secondary_y=True)

    # границы TIR
    fig.add_hline(y=HYPO_THR_HI, line_color="#ff7f7f", opacity=0.4)
    fig.add_hline(y=NORM_THR_HI, line_color="#f2b36f", opacity=0.4)

    fig.update_layout(height=520, margin=dict(t=30), legend=dict(orientation="h"))
    fig.update_yaxes(title_text="BG", secondary_y=False)
    fig.update_yaxes(title_text="Insulin/Carbs", secondary_y=True)
    fig.update_xaxes(title_text="Datetime")
    return fig

def fig_polar(rows, value_col, title, bin_min):
    theta, r = circadian_binned_mean(rows, value_col, bin_min)
    fig = go.Figure(go.Scatterpolar(theta=theta, r=r, mode="lines"))
    fig.update_layout(height=420, margin=dict(t=30), title=title,
                      polar=dict(angularaxis=dict(direction="clockwise")))
    return fig

def fig_event(rows, event_col, title, window_min):
    ea = event_aligned(rows, event_col, window_min=window_min, step=5)
    if ea["x"].size==0:
        return go.Figure(layout=dict(title=f"{title}: нет событий"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ea["x"], y=ea["mean"], mode="lines", name="Mean BG"))
    fig.add_trace(go.Scatter(x=ea["x"], y=ea["p25"],  mode="lines", name="p25", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=ea["x"], y=ea["p75"],  mode="lines", name="p75", line=dict(dash="dot")))
    fig.add_vline(x=0, line=dict(dash="dot", color="black"))
    fig.update_layout(height=380, margin=dict(t=30), title=title,
                      xaxis_title="Minutes from event", yaxis_title="BG (mmol/L)")
    return fig

def fig_sankey(rows):
    nodes, src, trg, val = sankey_counts(rows)
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=nodes, pad=20, thickness=18),
        link=dict(source=src, target=trg, value=val)
    ))
    fig.update_layout(height=430, margin=dict(t=30), title="BG state transitions (within-day)")
    return fig

def fig_umap(umap_df):
    if umap_df is None or umap_df.empty:
        return go.Figure(layout=dict(title="UMAP: coords.csv не найден"))
    fig = go.Figure(go.Scatter(
        x=umap_df["umap_x"], y=umap_df["umap_y"], mode="markers+text",
        text=umap_df["id"], textposition="top center",
        marker=dict(size=12, color=pd.to_numeric(umap_df["cluster"], errors="coerce"),
                    colorscale="Viridis", showscale=False)
    ))
    fig.update_layout(height=500, margin=dict(t=30), title="UMAP (patients & clusters)",
                      xaxis_title="umap_x", yaxis_title="umap_y")
    return fig
