import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.dates as mdates
from datetime import timedelta

# ---------- Settings ----------
OUT_DIR = "patient_daily_timeseries"
BG_COL = "blood_glucose_mmol_L"
INS_COL = "insulin_units"
CARB_COL = "carbohydrates_g"

BG_YLIM = (2.0, 20.0)             # фиксированная шкала BG
BOLUS_THRESHOLD_U = 0.20          # ед/5 мин
MEAL_MAX_LABELS = 6               # максимум подписей CHO на день
MEAL_MIN_GAP_MIN = 90             # минимум 90 минут между подписями CHO
MEAL_SIZE_MIN, MEAL_SIZE_MAX = 10, 220  # размер точек (scatter)

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Load & prepare ----------
df = pd.read_excel("preprocessed_train_updated.xlsx")

df["dt"] = pd.to_datetime(
    df["date"].astype(str) + " " + df["time"].astype(str),
    dayfirst=True,
    errors="coerce",
)
df = df.dropna(subset=["dt"])
df["day"] = df["dt"].dt.date

for col in (BG_COL, INS_COL, CARB_COL):
    if col not in df.columns:
        df[col] = np.nan

# basal (U/h) & bolus flag
df["ins_basal_u_per_h"] = df[INS_COL] * 12.0
df["is_bolus"] = df[INS_COL].fillna(0) > BOLUS_THRESHOLD_U
df["bolus_units"] = np.where(df["is_bolus"], df[INS_COL], np.nan)

patients = sorted(df["id"].dropna().unique().tolist())

# ---------- Helper: sparse meal labels ----------
def select_sparse_meals(meals_df, max_labels=MEAL_MAX_LABELS, min_gap_min=MEAL_MIN_GAP_MIN):
    """Возвращает подмножество приемов пищи с интервалом не меньше min_gap_min между подписями."""
    if meals_df.empty:
        return meals_df
    meals_sorted = meals_df.sort_values(CARB_COL, ascending=False).copy()
    chosen = []
    for _, row in meals_sorted.iterrows():
        t = row["dt"]
        if all(abs(t - c["dt"]) >= timedelta(minutes=min_gap_min) for c in chosen):
            chosen.append(row)
        if len(chosen) >= max_labels:
            break
    return pd.DataFrame(chosen)

# ---------- Plot per patient ----------
export_paths = []

for pid in patients:
    dpf = df[df["id"] == pid].sort_values("dt")
    if dpf.empty:
        continue

    days = list(dpf["day"].dropna().unique())
    if not days:
        continue

    pdf_path = os.path.join(OUT_DIR, f"patient_{pid}_daily_timeseries.pdf")
    export_paths.append(pdf_path)

    with PdfPages(pdf_path) as pdf:
        for day in days:
            day_df = dpf[dpf["day"] == day].copy()
            if day_df.empty:
                continue

            # Figure & axes
            fig, ax_bg = plt.subplots(figsize=(14, 5))

            # BG line
            if day_df[BG_COL].notna().any():
                ax_bg.plot(day_df["dt"], day_df[BG_COL], linewidth=1.2)

            # TIR band 3.9–10 mmol/L
            ax_bg.axhspan(3.9, 10.0, alpha=0.08)
            ax_bg.axhline(3.9, linestyle="--", linewidth=0.8)
            ax_bg.axhline(10.0, linestyle="--", linewidth=0.8)

            ax_bg.set_ylim(*BG_YLIM)

            # X: midnight → midnight, ticks every 6h
            day_start = pd.Timestamp.combine(pd.to_datetime(day), pd.Timestamp.min.time())
            day_end = day_start + pd.Timedelta(days=1)
            ax_bg.set_xlim(day_start, day_end)

            ax_bg.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
            ax_bg.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax_bg.xaxis.set_minor_locator(mdates.HourLocator(interval=1))

            ax_bg.set_title(f"Patient {pid} — {day} (midnight→midnight)")
            ax_bg.set_xlabel("Time")
            ax_bg.set_ylabel("Blood glucose (mmol/L)")

            # Meals: scatter + sparse labels
            meals = day_df[day_df[CARB_COL].fillna(0) > 0][["dt", CARB_COL, BG_COL]].dropna(subset=["dt"])
            if not meals.empty:
                y_scatter = meals[BG_COL].copy()
                if y_scatter.isna().any():
                    y_scatter = y_scatter.fillna(method="ffill").fillna(method="bfill")
                sizes = np.clip(meals[CARB_COL], MEAL_SIZE_MIN, MEAL_SIZE_MAX)
                ax_bg.scatter(meals["dt"], y_scatter, s=sizes, alpha=0.9)

                meals_annot = select_sparse_meals(meals, MEAL_MAX_LABELS, MEAL_MIN_GAP_MIN)
                for _, row in meals_annot.iterrows():
                    y = row[BG_COL]
                    if pd.isna(y):
                        y = day_df[BG_COL].median()
                    ax_bg.text(row["dt"], y, f'{int(row[CARB_COL])}g',
                               fontsize=8, va="bottom", ha="center")

            # Insulin (secondary axis)
            ax_ins = ax_bg.twinx()
            if day_df["ins_basal_u_per_h"].notna().any():
                ax_ins.plot(day_df["dt"], day_df["ins_basal_u_per_h"], linewidth=0.8, alpha=0.9)
            ax_ins.set_ylabel("Basal insulin (U/h) / Bolus (vertical lines)")

            # Bolus lines + annotate few biggest
            bolus = day_df[day_df["is_bolus"] & day_df["bolus_units"].notna()][["dt", "bolus_units"]]
            for _, row in bolus.iterrows():
                ax_ins.axvline(row["dt"], linestyle=":", linewidth=0.9, alpha=0.8)
            if not bolus.empty:
                bolus_annot = bolus.sort_values("bolus_units", ascending=False).head(6)
                ymax = ax_ins.get_ylim()[1] if np.isfinite(ax_ins.get_ylim()[1]) else 1.0
                for _, row in bolus_annot.iterrows():
                    ax_ins.text(row["dt"], ymax*0.85, f'{row["bolus_units"]:.1f}U',
                                fontsize=8, rotation=90, va="top", ha="center")

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

print("Saved files:")
for p in export_paths:
    print(" -", p)
