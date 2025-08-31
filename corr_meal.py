import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# === Settings ===
DATA_PATH = "preprocessed_train_updated.xlsx"
LAG_SUMMARY_PATH = "meal_lag_effects_summary.csv"
OUT_DIR = "patient_final_heatmaps"
os.makedirs(OUT_DIR, exist_ok=True)

BG_COL, INS_COL, CARB_COL = "blood_glucose_mmol_L", "insulin_units", "carbohydrates_g"
TIME_TOL = pd.Timedelta("5min")

# --- Load data ---
df = pd.read_excel(DATA_PATH)
df["dt"] = pd.to_datetime(
    df["date"].astype(str) + " " + df["time"].astype(str),
    dayfirst=True, errors="coerce"
)
df = df.dropna(subset=["dt"])

# --- Load best-lag summary ---
lag_summary = pd.read_csv(LAG_SUMMARY_PATH)
best_lags = dict(zip(lag_summary["patient_id"], lag_summary["best_lag_min"]))

exported = []
for pid, lag in best_lags.items():
    sub = df[df["id"] == pid].copy()
    if sub.empty:
        continue

    meals = sub[sub[CARB_COL].fillna(0) > 0][["dt", CARB_COL]].sort_values("dt")
    bg    = sub[["dt", BG_COL]].dropna().sort_values("dt")
    ins   = sub[["dt", INS_COL]].dropna().sort_values("dt")

    if meals.empty or bg.empty:
        continue

    # shift carbs by best lag
    lag = int(lag)
    shifted = meals.copy()
    shifted["dt"] = shifted["dt"] + pd.Timedelta(minutes=lag)

    merged = pd.merge_asof(bg, shifted, on="dt", tolerance=TIME_TOL, direction="backward")
    merged = pd.merge_asof(merged.sort_values("dt"), ins, on="dt", tolerance=TIME_TOL, direction="backward")

    num_df = merged[[BG_COL, INS_COL, CARB_COL]].dropna()
    if num_df.empty:
        continue

    corr = num_df.corr(method="pearson")

    # Plot heatmap
    plt.figure(figsize=(5,4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True, fmt=".2f")
    plt.title(f"Patient {pid} — best lag {lag} min", fontsize=11)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, f"patient_{pid}_final_heatmap.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    exported.append(out_path)
    print("Saved:", out_path)

print(f"\nГотово! Все финальные heatmap сохранены в папку {OUT_DIR}")
