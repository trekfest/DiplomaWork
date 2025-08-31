# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State

# ---------- 1) Загрузка ----------
FILE_PATH = "preprocessed_train_updated.csv"  # твой формат ; и десятичная запятая
data = pd.read_csv(FILE_PATH, sep=";", decimal=",")

# Дата+время
data["datetime"] = pd.to_datetime(
    data["date"].astype(str) + " " + data["time"].astype(str),
    format="%d.%m.%Y %H:%M:%S",
    errors="coerce"
)
# Идентификаторы
data["id"] = data["id"].astype(str).str.strip().str.lower()
data = data.dropna(subset=["id","datetime"]).sort_values(["id","datetime"])

# Базовые производные (как у тебя)
data["delta_bg_15min"] = data.groupby("id")["blood_glucose_mmol_L"].diff(3)
data["rolling_carbs_1h"] = (
    data.groupby("id")["carbohydrates_g"]
        .rolling(window=12, min_periods=1).sum()
        .reset_index(level=0, drop=True)
)
data["rolling_hr_15min"] = (
    data.groupby("id")["heart_rate_bpm"]
        .rolling(window=3, min_periods=1).mean()
        .reset_index(level=0, drop=True)
)

# Вспомогательные функции для динамических лимитов
def patient_bounds(df, pid):
    d = df[df["id"] == pid]
    if d.empty:
        return None
    bounds = {
        "date_min": d["datetime"].min().date(),
        "date_max": d["datetime"].max().date(),
        "bg_min":   float(np.nanmin(d["blood_glucose_mmol_L"])),
        "bg_max":   float(np.nanmax(d["blood_glucose_mmol_L"])),
        "ins_min":  float(np.nanmin(d["insulin_units"])),
        "ins_max":  float(np.nanmax(d["insulin_units"])),
        "carb_min": float(np.nanmin(d["carbohydrates_g"])),
        "carb_max": float(np.nanmax(d["carbohydrates_g"])),
    }
    # защитимся от NaN/inf:
    for k,v in list(bounds.items()):
        if isinstance(v, float) and (not np.isfinite(v)):
            bounds[k] = 0.0
    return bounds

PATIENTS = sorted(data["id"].unique())

# ---------- 2) Приложение ----------
app = dash.Dash(__name__)

def make_controls(initial_pid):
    b = patient_bounds(data, initial_pid)
    return html.Div([
        html.Label("Select Patient:"),
        dcc.Dropdown(
            id="patient",
            options=[{"label": p, "value": p} for p in PATIENTS],
            value=initial_pid,
            clearable=False
        ),
        html.Label("Select Date Range:"),
        dcc.DatePickerRange(
            id="daterange",
            start_date=b["date_min"],
            end_date=b["date_max"],
            display_format="YYYY-MM-DD"
        ),
        html.Label("Glucose Range:"),
        dcc.RangeSlider(
            id="bg_range",
            min=b["bg_min"], max=b["bg_max"], step=0.1,
            value=[b["bg_min"], b["bg_max"]],
            tooltip={"always_visible": False}
        ),
        html.Label("Insulin Range:"),
        dcc.RangeSlider(
            id="ins_range",
            min=b["ins_min"], max=b["ins_max"], step=0.1,
            value=[b["ins_min"], b["ins_max"]],
            tooltip={"always_visible": False}
        ),
        html.Label("Carbohydrates Range:"),
        dcc.RangeSlider(
            id="carb_range",
            min=b["carb_min"], max=b["carb_max"], step=1,
            value=[b["carb_min"], b["carb_max"]],
            tooltip={"always_visible": False}
        ),
        html.Label("Select Graphs to Display:"),
        dcc.Checklist(
            id="graphs",
            options=[
                {"label":"Blood Glucose","value":"glucose"},
                {"label":"Insulin","value":"insulin"},
                {"label":"Heart Rate","value":"heart_rate"},
                {"label":"Carbohydrates","value":"carbohydrates"},
                {"label":"Δ Blood Glucose","value":"delta"},
            ],
            value=["glucose","delta"], inline=True
        ),
    ], style={"padding":"20px","border":"1px solid #ccc","marginBottom":"20px"})

app.layout = html.Div([
    make_controls(PATIENTS[0]),
    # динамически обновляем лимиты слайдеров при смене пациента
    dcc.Store(id="bounds_store"),
    html.Div(id="graphs_container", style={"display":"grid","gap":"20px"})
])

# ---------- 3) Коллбэки ----------
# a) при смене пациента — обновить старт/энд даты и диапазоны слайдеров
@app.callback(
    Output("bounds_store","data"),
    [Input("patient","value")]
)
def update_bounds_on_patient(pid):
    return patient_bounds(data, pid)

@app.callback(
    [Output("daterange","start_date"),
     Output("daterange","end_date"),
     Output("bg_range","min"),  Output("bg_range","max"),  Output("bg_range","value"),
     Output("ins_range","min"), Output("ins_range","max"), Output("ins_range","value"),
     Output("carb_range","min"),Output("carb_range","max"),Output("carb_range","value")],
    [Input("bounds_store","data")],
    prevent_initial_call=True
)
def reset_controls(b):
    if not b:
        raise dash.exceptions.PreventUpdate
    return (b["date_min"], b["date_max"],
            b["bg_min"], b["bg_max"], [b["bg_min"], b["bg_max"]],
            b["ins_min"], b["ins_max"], [b["ins_min"], b["ins_max"]],
            b["carb_min"], b["carb_max"], [b["carb_min"], b["carb_max"]])

# b) построение графиков (без «стресса»)
@app.callback(
    Output("graphs_container","children"),
    [Input("patient","value"),
     Input("daterange","start_date"),
     Input("daterange","end_date"),
     Input("bg_range","value"),
     Input("ins_range","value"),
     Input("carb_range","value"),
     Input("graphs","value")]
)
def update_graphs(pid, dfrom, dto, bg_rng, ins_rng, carb_rng, selected):
    df = data[
        (data["id"] == pid) &
        (data["datetime"] >= pd.to_datetime(dfrom)) &
        (data["datetime"] <= pd.to_datetime(dto)) &
        (data["blood_glucose_mmol_L"] >= bg_rng[0]) &
        (data["blood_glucose_mmol_L"] <= bg_rng[1]) &
        (data["insulin_units"] >= ins_rng[0]) &
        (data["insulin_units"] <= ins_rng[1]) &
        (data["carbohydrates_g"] >= carb_rng[0]) &
        (data["carbohydrates_g"] <= carb_rng[1])
    ].copy()

    if df.empty:
        return [html.Div("No data for the selected parameters.")]

    # локальный пересчёт роллинг-признаков на отфильтрованном фрагменте
    df = df.sort_values("datetime")
    df["delta_bg_15min"]   = df["blood_glucose_mmol_L"].diff(3)
    df["rolling_carbs_1h"] = df["carbohydrates_g"].rolling(12, min_periods=1).sum()
    df["rolling_hr_15min"] = df["heart_rate_bpm"].rolling(3, min_periods=1).mean()

    figs = []

    # 1) BG
    if "glucose" in selected:
        figs.append(dcc.Graph(figure={
            "data": [{
                "x": df["datetime"], "y": df["blood_glucose_mmol_L"],
                "type": "scattergl", "mode": "lines+markers", "name": "Blood Glucose"
            }],
            "layout": {"title": f"Blood Glucose: {pid}", "height": 320}
        }))

    # 2) Insulin
    if "insulin" in selected:
        figs.append(dcc.Graph(figure={
            "data": [{
                "x": df["datetime"], "y": df["insulin_units"],
                "type": "scatter", "mode": "lines+markers", "name": "Insulin"
            }],
            "layout": {"title": "Insulin (units)", "height": 260}
        }))

    # 3) Heart rate (rolling 15m)
    if "heart_rate" in selected:
        figs.append(dcc.Graph(figure={
            "data": [{
                "x": df["datetime"], "y": df["rolling_hr_15min"],
                "type": "scatter", "mode": "lines+markers", "name": "Rolling HR 15min"
            }],
            "layout": {"title": "Heart Rate 15min (bpm)", "height": 260}
        }))

    # 4) Carbohydrates
    if "carbohydrates" in selected:
        figs.append(dcc.Graph(figure={
            "data": [{
                "x": df["datetime"], "y": df["carbohydrates_g"],
                "type": "scatter", "mode": "lines+markers", "name": "Carbohydrates"
            }],
            "layout": {"title": "Carbohydrates (g)", "height": 260}
        }))

    # 5) Delta BG bars
    if "delta" in selected:
        rise = df[df["delta_bg_15min"] > 0]
        drop = df[df["delta_bg_15min"] < 0]
        figs.append(dcc.Graph(figure={
            "data": [
                {"x": rise["datetime"], "y": rise["delta_bg_15min"], "type": "bar",
                 "name": "Glucose Increase"},
                {"x": drop["datetime"], "y": drop["delta_bg_15min"], "type": "bar",
                 "name": "Glucose Decrease"}
            ],
            "layout": {"title": "Δ Blood Glucose (Increase/Decrease)", "height": 260}
        }))

    return figs

# ---------- 4) run ----------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=True)
