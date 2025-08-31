# umap_patient_profiles.py
# -*- coding: utf-8 -*-
import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt

try:
    import umap
except Exception as e:
    raise ImportError("Нужен пакет umap-learn: pip install umap-learn") from e

try:
    from sklearn.manifold import TSNE
    HAS_TSNE = True
except Exception:
    HAS_TSNE = False

try:
    import hdbscan
    HAS_HDBSCAN = True
except Exception:
    HAS_HDBSCAN = False

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ===================== НАСТРОЙКИ =====================
DATA_PATH = "preprocessed_train_updated.xlsx"
OUT_DIR   = "patient_profiles_umap"

# какие признаки считаем
USE_BG_ONLY = False  # если True — только метрики BG; если False — BG + insulin + carbs
ADD_TSNE    = False  # включить t-SNE дополнительно (медленнее)

# UMAP параметры (хорошее дефолтное сочетание для табличек)
UMAP_N_NEIGHBORS = 8
UMAP_MIN_DIST    = 0.2
UMAP_METRIC      = "euclidean"
RANDOM_STATE     = 42
# =====================================================

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1) Загрузка и подготовка ----------
df = pd.read_excel(DATA_PATH)
# аккуратный datetime
df["dt"] = pd.to_datetime(
    df["date"].astype(str) + " " + df["time"].astype(str),
    dayfirst=True, errors="coerce"
)
df = df.dropna(subset=["dt"])

BG_COL   = "blood_glucose_mmol_L"
INS_COL  = "insulin_units"
CARB_COL = "carbohydrates_g"

for col in [BG_COL, INS_COL, CARB_COL]:
    if col not in df.columns:
        df[col] = np.nan

# ---------- 2) Агрегация по пациентам ----------
def build_patient_features(data: pd.DataFrame, use_bg_only: bool = False) -> pd.DataFrame:
    rows = []
    for pid, g in data.groupby("id"):
        g = g.sort_values("dt")

        bg   = g[BG_COL].astype(float)
        ins  = g[INS_COL].astype(float)
        carbs = g[CARB_COL].astype(float)

        # клинически понятные метрики
        bg_valid = bg.dropna()
        n_bg = len(bg_valid)

        if n_bg > 0:
            bg_mean = float(bg_valid.mean())
            bg_std  = float(bg_valid.std(ddof=0))
            bg_cv   = float(bg_std / bg_mean) if bg_mean > 0 else np.nan
            tir = float(((bg_valid >= 3.9) & (bg_valid <= 10.0)).mean())
            tbr = float((bg_valid < 3.9).mean())
            tar = float((bg_valid > 10.0).mean())
        else:
            bg_mean = bg_std = bg_cv = tir = tbr = tar = np.nan

        # по еде и инсулину (используем только то, что действительно есть)
        meals = carbs.fillna(0) > 0
        n_meals = int(meals.sum())
        carbs_per_meal_mean = float(carbs[meals].mean()) if n_meals > 0 else 0.0
        carbs_per_meal_median = float(carbs[meals].median()) if n_meals > 0 else 0.0
        carbs_daily_total = float(g.set_index("dt")[CARB_COL].resample("D").sum(min_count=1).fillna(0).mean())

        # инсулин: среднее по рядам (5-мин интервалов) + суточная сумма
        ins_mean = float(ins.mean(skipna=True)) if ins.notna().any() else 0.0
        ins_daily_total = float(g.set_index("dt")[INS_COL].resample("D").sum(min_count=1).fillna(0).mean())

        row = {
            "id": pid,
            "bg_mean": bg_mean,
            "bg_std": bg_std,
            "bg_cv": bg_cv,
            "tir_3_9_10": tir,
            "tbr_lt_3_9": tbr,
            "tar_gt_10": tar,
        }

        if not use_bg_only:
            row.update({
                "meals_count": n_meals,
                "carbs_per_meal_mean": carbs_per_meal_mean,
                "carbs_per_meal_median": carbs_per_meal_median,
                "carbs_daily_total": carbs_daily_total,
                "ins_mean": ins_mean,
                "ins_daily_total": ins_daily_total,
            })

        rows.append(row)

    prof = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    return prof

profiles = build_patient_features(df, use_bg_only=USE_BG_ONLY)

# сохраним признаки
profiles.to_csv(Path(OUT_DIR, "patient_features.csv"), index=False)
profiles.to_excel(Path(OUT_DIR, "patient_features.xlsx"), index=False)

# ---------- 3) Подготовка матрицы признаков ----------
id_col = profiles["id"]
feat_cols = [c for c in profiles.columns if c != "id"]
X = profiles[feat_cols].copy()

# заполним редкие NaN медианами по колонкам
X = X.apply(lambda s: s.fillna(s.median()), axis=0)

# масштабируем
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# немного PCA (устойчивость и скорость), оставим до 95% дисперсии (минимум 2 компоненты)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pca = PCA(n_components=None, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
expl_var = np.cumsum(pca.explained_variance_ratio_)
n_pca = max(2, int(np.searchsorted(expl_var, 0.95) + 1))
X_pca = X_pca[:, :n_pca]

# ---------- 4) UMAP / t-SNE ----------
umap_model = umap.UMAP(
    n_neighbors=UMAP_N_NEIGHBORS,
    min_dist=UMAP_MIN_DIST,
    metric=UMAP_METRIC,
    random_state=RANDOM_STATE
)
umap_2d = umap_model.fit_transform(X_pca)

coords = pd.DataFrame({
    "id": id_col,
    "umap_x": umap_2d[:, 0],
    "umap_y": umap_2d[:, 1],
})
if ADD_TSNE and HAS_TSNE:
    tsne_model = TSNE(n_components=2, random_state=RANDOM_STATE, init="pca", learning_rate="auto")
    tsne_2d = tsne_model.fit_transform(X_pca)
    coords["tsne_x"] = tsne_2d[:, 0]
    coords["tsne_y"] = tsne_2d[:, 1]

coords.to_csv(Path(OUT_DIR, "patient_embedding_coords.csv"), index=False)

# ---------- 5) Кластеры ----------
def cluster_labels(points_2d: np.ndarray, prefer_hdbscan=True):
    if prefer_hdbscan and HAS_HDBSCAN:
        # HDBSCAN устойчив к форме кластеров и выкидышам
        cl = hdbscan.HDBSCAN(min_cluster_size=3, min_samples=2)
        labs = cl.fit_predict(points_2d)
        alg = "hdbscan"
    else:
        # запасной вариант — KMeans (задаём максимум 4 профиля)
        n_clusters = min(4, max(2, len(points_2d)//3))
        km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init="auto")
        labs = km.fit_predict(points_2d)
        alg = f"kmeans_{n_clusters}"
    return labs, alg

labels, clust_alg = cluster_labels(umap_2d, prefer_hdbscan=True)
coords["cluster"] = labels

# сохраним
coords.to_csv(Path(OUT_DIR, f"patient_embedding_coords_{clust_alg}.csv"), index=False)

# ---------- 6) Визуализация ----------
def plot_scatter(df_coords: pd.DataFrame, title: str, fname_png: Path, use_tsne=False):
    plt.figure(figsize=(7, 6))
    if use_tsne and {"tsne_x","tsne_y"}.issubset(df_coords.columns):
        x, y = "tsne_x", "tsne_y"
    else:
        x, y = "umap_x", "umap_y"

    # цвета по кластерам; -1 для HDBSCAN = шум
    labs = df_coords["cluster"].values
    unique_labs = np.unique(labs)

    for lab in unique_labs:
        m = df_coords["cluster"] == lab
        label = f"cluster {lab}" if lab != -1 else "noise (-1)"
        plt.scatter(df_coords.loc[m, x], df_coords.loc[m, y], s=80, alpha=0.85, label=label)

        # подписи айдишников (аккуратно)
        for _, row in df_coords.loc[m, ["id", x, y]].iterrows():
            plt.text(row[x], row[y], str(row["id"]), fontsize=9, ha="center", va="center")

    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend(loc="best", fontsize=9, frameon=True)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(fname_png, dpi=180)
    plt.close()

plot_scatter(coords, f"UMAP patient profiles ({clust_alg})", Path(OUT_DIR, "umap_patient_profiles.png"), use_tsne=False)

if ADD_TSNE and HAS_TSNE:
    plot_scatter(coords, f"t-SNE patient profiles ({clust_alg})", Path(OUT_DIR, "tsne_patient_profiles.png"), use_tsne=True)

# --- интерактивный HTML (если есть plotly) ---
try:
    import plotly.express as px
    fig = px.scatter(
        coords, x="umap_x", y="umap_y", color=coords["cluster"].astype(str),
        hover_data=["id"], title=f"UMAP patient profiles ({clust_alg})"
    )
    # подписи id прямо на точках
    fig.update_traces(text=coords["id"], textposition="top center", mode="markers+text")
    fig.write_html(str(Path(OUT_DIR, "umap_patient_profiles.html")))
except Exception:
    pass

print(f"Готово. Файлы в: {OUT_DIR}")
print(f"Признаки: {Path(OUT_DIR,'patient_features.csv')}")
print(f"Координаты: {Path(OUT_DIR,'patient_embedding_coords_'+clust_alg+'.csv')}")
print(f"Картинка: {Path(OUT_DIR,'umap_patient_profiles.png')}")
