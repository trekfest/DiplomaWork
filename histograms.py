import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Загружаем датасет
df = pd.read_excel("preprocessed_train_updated.xlsx")

# Порядок пациентов и метрик
patients = sorted(df["id"].dropna().unique().tolist())
metrics = [
    ("blood_glucose_mmol_L", "blood_glucose_mmol_L"),
    ("insulin_units", "insulin_units"),
    ("carbohydrates_g", "carbohydrates_g"),
    ("heart_rate_bpm", "heart_rate_bpm"),
    ("steps_count", "steps_count"),
    ("calories_burned", "calories_burned"),
    ("predicted_blood_glucose_mmol_L", "predicted_blood_glucose_mmol_L"),
]

n_rows = len(metrics)
n_cols = len(patients)

# --- 1) сколько бинов на метрику (узким — больше бинов) ---
bins_count_per_metric = {
    "blood_glucose_mmol_L": 30,
    "insulin_units": 60,
    "carbohydrates_g": 60,
    "heart_rate_bpm": 30,
    "steps_count": 60,
    "calories_burned": 60,
    "predicted_blood_glucose_mmol_L": 30,
}

# --- 2) общие бины для каждой метрики (одинаковые для всех пациентов) ---
bins_per_metric = {}
for _, col in metrics:
    series = df[col].dropna().astype(float)
    if series.empty:
        bins_per_metric[col] = np.linspace(0, 1, 10)
        continue
    cmin, cmax = float(series.min()), float(series.max())
    if cmin == cmax:
        cmax = cmin + 1e-6
    nbins = bins_count_per_metric.get(col, 30)
    bins_per_metric[col] = np.linspace(cmin, cmax, nbins)

# --- 3) подрезаем ось X у узких метрик, чтобы не «липло» к левому краю ---
x_limits = {
    "insulin_units": (0, 20),
    "carbohydrates_g": (0, 150),
    "steps_count": (0, 600),
    "calories_burned": (0, 50),
}

# --- 4) рисуем сетку гистограмм ---
fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4*n_cols, 2.6*n_rows), squeeze=False)

for r, (_, col) in enumerate(metrics):
    for c, pid in enumerate(patients):
        ax = axes[r, c]
        subset = df.loc[df["id"] == pid, col].dropna().astype(float)
        bins = bins_per_metric[col]

        if not subset.empty:
            # edgecolor — чётче; linewidth — тонкая обводка, чтобы столбцы визуально «стройнее»
            ax.hist(subset, bins=bins, edgecolor="black", linewidth=0.4)

        if r == 0:
            ax.set_title(f"Patient {pid}", fontsize=10)
        if c == 0:
            ax.set_ylabel(col, fontsize=9)

        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.grid(True, alpha=0.2)

        if col in x_limits:
            ax.set_xlim(x_limits[col])

plt.tight_layout()
out_path = "Histograms_by_patient.png"
plt.savefig(out_path, dpi=180)
print(f"Сохранено в файл: {out_path}")
