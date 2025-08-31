import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# === Settings ===
OUT_DIR = "patient_corr_heatmaps"
os.makedirs(OUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_excel("preprocessed_train_updated.xlsx")

# Ensure datetime
df["dt"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                          dayfirst=True, errors="coerce")
df = df.dropna(subset=["dt"])

# Select numeric columns available in dataset
candidate_cols = [
    "blood_glucose_mmol_L",
    "predicted_blood_glucose_mmol_L",
    "insulin_units",
    "carbohydrates_g",
    "heart_rate_bpm",
    "steps_count",
    "calories_burned",
]
cols_num = [c for c in candidate_cols if c in df.columns]

# Compute per-patient heatmaps
patients = sorted(df["id"].dropna().unique().tolist())
exported_files = []

for pid in patients:
    dpf = df[df["id"] == pid]
    if dpf.empty:
        continue
    
    num_df = dpf[cols_num].copy()
    if num_df.dropna().empty:
        continue
    
    corr = num_df.corr(method="pearson")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f",
                cbar=True, square=True)
    plt.title(f"Patient {pid} — Correlation heatmap", fontsize=14)
    plt.tight_layout()
    
    out_path = os.path.join(OUT_DIR, f"patient_{pid}_correlation_heatmap.png")
    plt.savefig(out_path, dpi=160)
    plt.close()
    exported_files.append(out_path)

exported_files[:5], len(exported_files)
