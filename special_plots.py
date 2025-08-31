# -*- coding: utf-8 -*-
# Спец-визуализации: Sankey, Polar (циркадные), Event-aligned BG после еды/болюса
# Сохраняет артефакты в папку viz_special/
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# ====== настройки ввода/вывода ======
RAW_PATH = "preprocessed_train_updated.xlsx"   # тот же файл, что и в твоём пайплайне
OUT_DIR  = "viz_special"
os.makedirs(OUT_DIR, exist_ok=True)

# Названия колонок — как у тебя
BG_COL   = "blood_glucose_mmol_L"
INS_COL  = "insulin_units"
CARB_COL = "carbohydrates_g"
ID_COL   = "id"
DATE_COL = "date"
TIME_COL = "time"

# Пороговые зоны BG (ммоль/л)
HYPO_THR_LO = 0.0
HYPO_THR_HI = 3.9
NORM_THR_LO = 3.9
NORM_THR_HI = 10.0
HYPER_THR   = 10.0

# ====== загрузка и подготовка ======
def load_raw():
    df = pd.read_excel(RAW_PATH)
    df["dt"] = pd.to_datetime(
        df[DATE_COL].astype(str) + " " + df[TIME_COL].astype(str),
        dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["dt", ID_COL]).copy()
    for c in [BG_COL, INS_COL, CARB_COL]:
        if c not in df.columns: df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date_only"] = df["dt"].dt.date
    df["time_of_day_min"] = df["dt"].dt.hour * 60 + df["dt"].dt.minute
    # округлим к 5-минутной сетке для стыковки сигналов
    df["dt5"] = df["dt"].dt.floor("5min")
    return df.sort_values(["id", "dt5"])

def state_from_bg(bg):
    if pd.isna(bg):
        return np.nan
    if bg < HYPO_THR_HI:
        return "Hypo"
    if bg <= NORM_THR_HI:
        return "In-range"
    return "Hyper"

df = load_raw()

# ====== 1) Sankey: переходы между состояниями BG (по соседним точкам) ======
def build_sankey_transitions(df: pd.DataFrame, out_html: str):
    work = df.dropna(subset=[BG_COL]).copy()
    work["state"] = work[BG_COL].apply(state_from_bg)
    # считаем соседние переходы по времени для каждого пациента
    work["state_next"] = work.groupby(ID_COL)["state"].shift(-1)
    # отбрасываем переходы через границы суток (чтобы не считать ночь->след. день как «соседей»)
    work["date_only_next"] = work.groupby(ID_COL)["date_only"].shift(-1)
    valid = work["state"].notna() & work["state_next"].notna() & (work["date_only"] == work["date_only_next"])
    trans = (work[valid]
             .groupby(["state", "state_next"])
             .size()
             .reset_index(name="count"))

    if trans.empty:
        print("Sankey: нет валидных переходов.")
        return

    nodes = ["Hypo", "In-range", "Hyper"]
    node_idx = {n:i for i,n in enumerate(nodes)}
    sources = trans["state"].map(node_idx).tolist()
    targets = trans["state_next"].map(node_idx).tolist()
    values  = trans["count"].tolist()

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(label=nodes, pad=20, thickness=20),
        link=dict(source=sources, target=targets, value=values)
    )])
    fig.update_layout(title="BG state transitions within a day (Sankey)")
    fig.write_html(out_html)
    print("Sankey saved:", out_html)

build_sankey_transitions(df, os.path.join(OUT_DIR, "sankey_bg_state_transitions.html"))

# ====== 2) Polar (циркадные ритмы): усреднение по времени суток ======
def circadian_polar(df: pd.DataFrame, value_col: str, title: str, out_png: str, bin_minutes: int = 15):
    work = df.copy()
    # бин по минутам суток
    work["tod_bin"] = (work["time_of_day_min"] // bin_minutes) * bin_minutes
    agg = (work.groupby("tod_bin")[value_col]
           .mean(numeric_only=True)
           .reindex(range(0, 24*60, bin_minutes)))
    # углы в радианы: 0..2π
    theta = np.deg2rad(agg.index.values / (24*60) * 360.)
    r = agg.values.astype(float)

    plt.figure(figsize=(7,7))
    ax = plt.subplot(111, projection="polar")
    ax.plot(theta, r, linewidth=2)
    ax.set_theta_zero_location("N")  # полночь сверху
    ax.set_theta_direction(-1)       # по часовой
    ax.set_title(title)
    # подписи часов
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 30)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0,24,2)])
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print("Polar saved:", out_png)

# BG и инсулин в полярных координатах (можно добавить carb при желании)
circadian_polar(df.dropna(subset=[BG_COL]),  BG_COL,  "Circadian BG (mean)",  os.path.join(OUT_DIR, "polar_bg_mean.png"))
circadian_polar(df.dropna(subset=[INS_COL]), INS_COL, "Circadian Insulin (mean)", os.path.join(OUT_DIR, "polar_insulin_mean.png"))

# ====== 3) Event-aligned: средняя динамика BG после еды/болюса ======
def event_aligned_response(df: pd.DataFrame,
                           event_col: str,
                           event_name: str,
                           window_min: int,
                           step_min: int,
                           out_png: str):
    """
    Строит среднюю кривую BG относительно времени события (t=0),
    окно [-window_min, +window_min], шаг step_min.
    """
    work = df.copy()
    # события: положительные/ненулевые значения
    events = work[work[event_col].fillna(0) > 0][["id", "dt5"]].rename(columns={"dt5": "event_time"})
    if events.empty:
        print(f"No events found for {event_name}")
        return

    # таблица BG (в 5-мин сетке)
    bg = work[["id", "dt5", BG_COL]].dropna()

    # подготовим набор сдвигов
    offsets = np.arange(-window_min, window_min + step_min, step_min)
    aligned = []

    for off in offsets:
        # время, в которое измерим BG для каждого события
        t = events.copy()
        t["target_time"] = t["event_time"] + pd.to_timedelta(off, unit="m")
        # присоединяем ближайшее BG на/после целевой точки с толерансом 5 мин
        merged = pd.merge_asof(
            t.sort_values("target_time"),
            bg.sort_values("dt5"),
            left_on="target_time",
            right_on="dt5",
            by="id",
            direction="nearest",
            tolerance=pd.Timedelta("5min")
        )
        aligned.append(pd.DataFrame({"offset_min": off, "bg": merged[BG_COL].values}))

    aligned_df = pd.concat(aligned, ignore_index=True)
    # агрегируем: среднее и доверительный «коридор» (25–75 перцентили, без SciPy)
    agg = aligned_df.groupby("offset_min")["bg"].agg(["mean", "count", lambda x: np.nanpercentile(x, 25), lambda x: np.nanpercentile(x, 75)])
    agg.columns = ["mean", "count", "p25", "p75"]
    agg = agg.reset_index()

    # рисуем
    plt.figure(figsize=(8,5))
    plt.plot(agg["offset_min"], agg["mean"], linewidth=2, label="Mean BG")
    plt.fill_between(agg["offset_min"], agg["p25"], agg["p75"], alpha=0.2, label="IQR (25–75)")
    plt.axvline(0, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Minutes from event")
    plt.ylabel("BG (mmol/L)")
    plt.title(f"Event-aligned BG response: {event_name} (±{window_min} min)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print("Event-aligned saved:", out_png)

# Построим для еды и для болюсов
event_aligned_response(df, CARB_COL, "Meal",   window_min=120, step_min=5, out_png=os.path.join(OUT_DIR, "aligned_bg_after_meal.png"))
event_aligned_response(df, INS_COL,  "Bolus",  window_min=120, step_min=5, out_png=os.path.join(OUT_DIR, "aligned_bg_after_bolus.png"))

print("\nГотово. Файлы лежат в папке:", OUT_DIR)
