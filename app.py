# -*- coding: utf-8 -*-
"""
CGM mini-dashboard (fix: no point loss)
- Фильтрация: сначала patient+dates, затем для каждого графика свой диапазон
- Без ресемплинга: рисуем только реальные точки
- BG: подсветка гипо/гипер + маркеры
- Автопоиск столбца шагов: steps | step_count | steps_count
"""

import numpy as np
import pandas as pd
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# ---------- thresholds & column names ----------
HYPO_THR  = 3.9
HYPER_THR = 10.0

ID_COL   = "id"
DATE_COL = "date"
TIME_COL = "time"
BG_COL   = "blood_glucose_mmol_L"
INS_COL  = "insulin_units"
CARB_COL = "carbohydrates_g"
HR_COL   = "heart_rate_bpm"
STEP_CANDIDATES = ["steps", "step_count", "steps_count"]

# ---------- load ----------
def load_data():
    df = pd.read_excel("preprocessed_train_updated.xlsx")

    df["datetime"] = pd.to_datetime(
        df[DATE_COL].astype(str) + " " + df[TIME_COL].astype(str),
        format="%d.%m.%Y %H:%M:%S", errors="coerce"
    )
    df[ID_COL] = df[ID_COL].astype(str).str.strip().str.lower()

    for c in [BG_COL, INS_COL, CARB_COL, HR_COL, *STEP_CANDIDATES]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[ID_COL, "datetime"]).sort_values([ID_COL, "datetime"]).copy()

    # доп. признаки (могут пригодиться)
    df["delta_bg_15min"] = df.groupby(ID_COL)[BG_COL].diff(3)
    df["rolling_hr_15min"] = (
        df.groupby(ID_COL)[HR_COL].rolling(window=3, min_periods=1).mean()
          .reset_index(level=0, drop=True)
        if HR_COL in df.columns else np.nan
    )

    # выбрать колонку шагов, если есть
    step_col = None
    for c in STEP_CANDIDATES:
        if c in df.columns:
            step_col = c
            break

    print(f"[load] rows total: {len(df)} | with valid datetime: {df['datetime'].notna().sum()} | steps_col: {step_col}")
    return df, step_col

data, STEPS_COL = load_data()
PATIENTS = sorted(data[ID_COL].unique())

# ---------- helpers ----------
def patient_bounds(df, pid):
    d = df[df[ID_COL] == pid]
    b = {
        "date_min": d["datetime"].min().date(),
        "date_max": d["datetime"].max().date(),
        "bg_min":   float(np.nanmin(d[BG_COL]  )) if BG_COL   in d else 0.0,
        "bg_max":   float(np.nanmax(d[BG_COL]  )) if BG_COL   in d else 1.0,
        "ins_min":  float(np.nanmin(d[INS_COL] )) if INS_COL  in d else 0.0,
        "ins_max":  float(np.nanmax(d[INS_COL] )) if INS_COL  in d else 1.0,
        "carb_min": float(np.nanmin(d[CARB_COL])) if CARB_COL in d else 0.0,
        "carb_max": float(np.nanmax(d[CARB_COL])) if CARB_COL in d else 1.0,
    }
    for k, v in list(b.items()):
        if isinstance(v, float) and not np.isfinite(v):
            b[k] = 0.0
    return b

def nice_marks(vmin, vmax, n=7):
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        return {}
    rng = vmax - vmin
    step = 10 ** np.floor(np.log10(rng / max(n-1, 1)))
    ticks = np.arange(np.floor(vmin/step)*step, np.ceil(vmax/step)*step + 1e-9, step)
    if len(ticks) > n*3:
        every = int(np.ceil(len(ticks)/n))
        ticks = ticks[::every]
    return {float(t): f"{t:.0f}" if step >= 1 else f"{t:.1f}" for t in ticks}

# ---------- Dash UI ----------
app = dash.Dash(__name__)
server = app.server
pid0 = PATIENTS[0]
b0 = patient_bounds(data, pid0)

controls = html.Div([
    html.Label("Select Patient:"),
    dcc.Dropdown(
        id="patient", options=[{"label": p, "value": p} for p in PATIENTS],
        value=pid0, clearable=False
    ),

    html.Label("Select Date Range:"),
    dcc.DatePickerRange(
        id="daterange",
        start_date=b0["date_min"], end_date=b0["date_max"],
        min_date_allowed=b0["date_min"], max_date_allowed=b0["date_max"],
        display_format="YYYY-MM-DD",
    ),

    html.Div(style={"height": "8px"}),

    html.Label("Glucose Range:"),
    dcc.RangeSlider(
        id="bg_range", min=b0["bg_min"], max=b0["bg_max"], step=0.1,
        value=[b0["bg_min"], b0["bg_max"]],
        marks=nice_marks(b0["bg_min"], b0["bg_max"])
    ),

    html.Label("Insulin Range:"),
    dcc.RangeSlider(
        id="ins_range", min=b0["ins_min"], max=b0["ins_max"], step=0.1,
        value=[b0["ins_min"], b0["ins_max"]],
        marks=nice_marks(b0["ins_min"], b0["ins_max"])
    ),

    html.Label("Carbohydrates Range:"),
    dcc.RangeSlider(
        id="carb_range", min=b0["carb_min"], max=b0["carb_max"], step=1,
        value=[b0["carb_min"], b0["carb_max"]],
        marks=nice_marks(b0["carb_min"], b0["carb_max"])
    ),

    html.Label("Select Graphs to Display:"),
    dcc.Checklist(
        id="graphs",
        options=[
            {"label": "Blood Glucose", "value": "glucose"},
            {"label": "Insulin",        "value": "insulin"},
            {"label": "Heart Rate",     "value": "heart_rate"},
            {"label": "Carbohydrates",  "value": "carbohydrates"},
            {"label": "Δ Blood Glucose","value": "delta"},
            {"label": "Steps",          "value": "steps"},
        ],
        value=["glucose", "carbohydrates", "delta"],
        inline=True
    ),
], style={"padding":"20px","border":"1px solid #ccc","marginBottom":"20px"})

app.layout = html.Div([
    controls,
    dcc.Store(id="bounds_store"),
    html.Div(id="graphs_container", style={"display":"grid","gap":"20px"})
])

@app.callback(Output("bounds_store","data"), Input("patient","value"))
def _rebounds(pid):
    return patient_bounds(data, pid)

@app.callback(
    [
        Output("daterange","start_date"),
        Output("daterange","end_date"),
        Output("daterange","min_date_allowed"),
        Output("daterange","max_date_allowed"),
        Output("bg_range","min"),  Output("bg_range","max"),  Output("bg_range","value"),  Output("bg_range","marks"),
        Output("ins_range","min"), Output("ins_range","max"), Output("ins_range","value"), Output("ins_range","marks"),
        Output("carb_range","min"),Output("carb_range","max"),Output("carb_range","value"),Output("carb_range","marks"),
    ],
    Input("bounds_store","data"),
    prevent_initial_call=True
)
def _reset_controls(b):
    if not b: raise dash.exceptions.PreventUpdate
    return (
        b["date_min"], b["date_max"], b["date_min"], b["date_max"],
        b["bg_min"], b["bg_max"], [b["bg_min"], b["bg_max"]], nice_marks(b["bg_min"], b["bg_max"]),
        b["ins_min"], b["ins_max"], [b["ins_min"], b["ins_max"]], nice_marks(b["ins_min"], b["ins_max"]),
        b["carb_min"], b["carb_max"], [b["carb_min"], b["carb_max"]], nice_marks(b["carb_min"], b["carb_max"]),
    )

# ---------- main callback (NO resampling; per-trace filtering) ----------
@app.callback(
    Output("graphs_container","children"),
    [
        Input("patient","value"),
        Input("daterange","start_date"),
        Input("daterange","end_date"),
        Input("bg_range","value"),
        Input("ins_range","value"),
        Input("carb_range","value"),
        Input("graphs","value"),
    ]
)
def _update(pid, dfrom, dto, bg_rng, ins_rng, carb_rng, selected):
    # 1) patient + dates only
    dfrom_dt = pd.to_datetime(dfrom)
    dto_dt   = pd.to_datetime(dto) + pd.Timedelta(days=1)  # включаем весь конечный день

    base = data[(data[ID_COL]==pid) & (data["datetime"]>=dfrom_dt) & (data["datetime"]<dto_dt)].copy()
    if base.empty:
        return [html.Div("No data for the selected parameters.")]

    figs = []

    # 2) BLOOD GLUCOSE — фильтр только по BG диапазону
    if "glucose" in selected and BG_COL in base:
        s = base[[ "datetime", BG_COL ]].dropna()
        s = s[(s[BG_COL] >= bg_rng[0]) & (s[BG_COL] <= bg_rng[1])]
        hypo  = s[s[BG_COL] < HYPO_THR]
        hyper = s[s[BG_COL] > HYPER_THR]

        traces = [{
            "x": s["datetime"], "y": s[BG_COL],
            "type": "scattergl", "mode": "lines+markers",
            "name": f"Blood Glucose (n={len(s)})", "marker": {"size": 5}
        }]
        if not hyper.empty:
            traces.append({"x": hyper["datetime"], "y": hyper[BG_COL],
                           "type":"scattergl","mode":"markers","name":f"Hyper (>{HYPER_THR})",
                           "marker":{"size":8,"color":"darkorange","symbol":"triangle-up"}})
        if not hypo.empty:
            traces.append({"x": hypo["datetime"], "y": hypo[BG_COL],
                           "type":"scattergl","mode":"markers","name":f"Hypo (<{HYPO_THR})",
                           "marker":{"size":8,"color":"crimson","symbol":"x"}})

        y_min = float(s[BG_COL].min()) if len(s) else 0
        y_max = float(s[BG_COL].max()) if len(s) else 1
        y0, y1 = min(y_min, HYPO_THR)-0.5, max(y_max, HYPER_THR)+0.5

        layout = {
            "title": "Blood Glucose",
            "height": 320,
            "shapes": [
                {"type":"rect","xref":"paper","yref":"y","x0":0,"x1":1,"y0":0,"y1":HYPO_THR,
                 "fillcolor":"rgba(220,20,60,0.08)","line":{"width":0},"layer":"below"},
                {"type":"rect","xref":"paper","yref":"y","x0":0,"x1":1,"y0":HYPER_THR,"y1":y1,
                 "fillcolor":"rgba(255,140,0,0.08)","line":{"width":0},"layer":"below"},
            ],
            "yaxis": {"range": [y0, y1]},
        }
        figs.append(dcc.Graph(figure={"data": traces, "layout": layout}))

    # 3) INSULIN — фильтр только по INS диапазону; показываем ненулевые события
    if "insulin" in selected and INS_COL in base:
        s = base[["datetime", INS_COL]].dropna()
        s = s[(s[INS_COL] >= ins_rng[0]) & (s[INS_COL] <= ins_rng[1]) & (s[INS_COL] > 0)]
        figs.append(dcc.Graph(figure={
            "data":[{"x":s["datetime"],"y":s[INS_COL],"type":"scattergl","mode":"markers",
                     "name":"Insulin (events)","marker":{"size":8}}],
            "layout":{"title":"Insulin (units) — events only","height":260}
        }))

    # 4) CARBS — фильтр только по CARB диапазону; ненулевые события
    if "carbohydrates" in selected and CARB_COL in base:
        s = base[["datetime", CARB_COL]].dropna()
        s = s[(s[CARB_COL] >= carb_rng[0]) & (s[CARB_COL] <= carb_rng[1]) & (s[CARB_COL] > 0)]
        figs.append(dcc.Graph(figure={
            "data":[{"x":s["datetime"],"y":s[CARB_COL],"type":"scattergl","mode":"markers",
                     "name":"Carbohydrates (g)","marker":{"size":8}}],
            "layout":{"title":"Carbohydrates (g) — meals only","height":260}
        }))

    # 5) HEART RATE — если есть
    if "heart_rate" in selected and "rolling_hr_15min" in base:
        s = base[["datetime","rolling_hr_15min"]].dropna()
        if len(s):
            figs.append(dcc.Graph(figure={
                "data":[{"x":s["datetime"],"y":s["rolling_hr_15min"],
                         "type":"scattergl","mode":"lines+markers","name":"Heart Rate 15min"}],
                "layout":{"title":"Heart Rate 15min (bpm)","height":260}
            }))

    # 6) STEPS — автоопределённая колонка
    if "steps" in selected and STEPS_COL is not None and STEPS_COL in base:
        s = base[["datetime", STEPS_COL]].dropna()
        if len(s):
            figs.append(dcc.Graph(figure={
                "data":[{"x":s["datetime"],"y":s[STEPS_COL],
                         "type":"scattergl","mode":"lines+markers","name":"Steps"}],
                "layout":{"title":"Steps","height":240}
            }))

    # 7) ΔBG — как есть, по реальному diff
    if "delta" in selected and "delta_bg_15min" in base:
        s = base[["datetime","delta_bg_15min"]].dropna()
        if len(s):
            rise = s[s["delta_bg_15min"] > 0]
            drop = s[s["delta_bg_15min"] < 0]
            figs.append(dcc.Graph(figure={
                "data":[
                    {"x":rise["datetime"],"y":rise["delta_bg_15min"],"type":"bar","name":"Increase"},
                    {"x":drop["datetime"],"y":drop["delta_bg_15min"],"type":"bar","name":"Decrease"},
                ],
                "layout":{"title":"Δ Blood Glucose (Increase/Decrease)","height":260}
            }))

    return figs

# ---------- run ----------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=True)
