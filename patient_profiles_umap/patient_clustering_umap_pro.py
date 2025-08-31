# Re-run the pipeline with per-day features, bootstrap stability (ARI),
# and produce an interpretation table. Outputs are saved to umap_grid_results_v2
# -*- coding: utf-8 -*-
import os, json, warnings
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# viz
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ml
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans, AgglomerativeClustering
import umap
import hdbscan

warnings.filterwarnings("ignore")

# ---------------- config ----------------
RAW_PATH = "preprocessed_train_updated.xlsx"
OUT_DIR = "umap_grid_results_v2"
os.makedirs(OUT_DIR, exist_ok=True)

BG_COL   = "blood_glucose_mmol_L"
INS_COL  = "insulin_units"
CARB_COL = "carbohydrates_g"
ID_COL   = "id"
DATE_COL = "date"
TIME_COL = "time"

MEAL_LAGS_MIN  = [30, 45, 60, 90]
MEAL_CORR_PICK = "maxabs"  # или "maxpos"

UMAP_GRID = [
    {"n_neighbors": 5, "min_dist": 0.6, "metric": "correlation"},
    {"n_neighbors": 7, "min_dist": 0.3, "metric": "correlation"},
    {"n_neighbors": 9, "min_dist": 0.1, "metric": "euclidean"},
]
K_RANGE = [2, 3, 4]
HDBSCAN_PARAMS = [
    {"min_cluster_size": 2, "min_samples": 1},
    {"min_cluster_size": 3, "min_samples": 1},
]
N_BOOT = 100  # bootstrap runs for ARI stability

# ---------------- utils ----------------
def _safe_median(series: pd.Series, default=np.nan):
    try:
        v = np.nanmedian(series.values.astype(float))
        return float(v) if np.isfinite(v) else default
    except Exception:
        return default

def _percent_in_range(a: np.ndarray, lo: float, hi: float) -> float:
    a = a.astype(float)
    valid = np.isfinite(a)
    if valid.sum() == 0:
        return np.nan
    return float(((a[valid] >= lo) & (a[valid] <= hi)).mean())

def _percent_lt(a: np.ndarray, thr: float) -> float:
    a = a.astype(float); valid = np.isfinite(a)
    if valid.sum() == 0: return np.nan
    return float((a[valid] < thr).mean())

def _percent_gt(a: np.ndarray, thr: float) -> float:
    a = a.astype(float); valid = np.isfinite(a)
    if valid.sum() == 0: return np.nan
    return float((a[valid] > thr).mean())

def _pearson(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    ok = x.notna() & y.notna()
    if ok.sum() < 5:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])

# ---------------- load ----------------
def load_raw() -> pd.DataFrame:
    df = pd.read_excel(RAW_PATH)
    df["dt"] = pd.to_datetime(
        df[DATE_COL].astype(str) + " " + df[TIME_COL].astype(str),
        dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["dt", ID_COL]).copy()
    df["day"] = df["dt"].dt.date
    for c in [BG_COL, INS_COL, CARB_COL]:
        if c not in df.columns: df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# -------------- feature builders --------------
def meal_lag_correlations(df: pd.DataFrame, lags_min: List[int]) -> pd.DataFrame:
    out = {ID_COL: [], "lag_min": [], "corr_meal_lag_bg": []}
    for pid, g in df.groupby(ID_COL):
        g = g.sort_values("dt").copy()
        meals = g[g[CARB_COL].fillna(0) > 0][["dt", CARB_COL]]
        bg = g[["dt", BG_COL]].dropna()
        if meals.empty or bg.empty:
            for lag in lags_min:
                out[ID_COL].append(pid); out["lag_min"].append(lag); out["corr_meal_lag_bg"].append(np.nan)
            continue
        meals["dt5"] = meals["dt"].dt.floor("5min")
        bg["dt5"]    = bg["dt"].dt.floor("5min")
        for lag in lags_min:
            shifted = meals.copy()
            shifted["target_time"] = shifted["dt5"] + pd.Timedelta(minutes=lag)
            merged = pd.merge_asof(
                shifted.sort_values("target_time"),
                bg.sort_values("dt5"),
                left_on="target_time",
                right_on="dt5",
                direction="forward",
                tolerance=pd.Timedelta("10min"),
            )
            corr = _pearson(merged[CARB_COL], merged[BG_COL])
            out[ID_COL].append(pid)
            out["lag_min"].append(lag)
            out["corr_meal_lag_bg"].append(corr)
    return pd.DataFrame(out)

def pick_best_meal_lag(df_lag: pd.DataFrame, mode="maxabs") -> pd.DataFrame:
    rows = []
    for pid, g in df_lag.groupby(ID_COL):
        g = g.dropna(subset=["corr_meal_lag_bg"])
        if g.empty:
            rows.append({ID_COL: pid, "best_lag_min": np.nan, "best_meal_lag_corr": np.nan})
            continue
        if mode == "maxpos":
            best = g.loc[g["corr_meal_lag_bg"].idxmax()]
        else:
            best = g.iloc[np.argmax(np.abs(g["corr_meal_lag_bg"].values))]
        rows.append({
            ID_COL: pid,
            "best_lag_min": int(best["lag_min"]),
            "best_meal_lag_corr": float(best["corr_meal_lag_bg"])
        })
    return pd.DataFrame(rows)

def per_patient_features(df: pd.DataFrame) -> pd.DataFrame:
    """Базовые и per-day признаки."""
    rows = []
    for pid, g in tqdm(df.groupby(ID_COL), desc="Build features"):
        g = g.sort_values("dt")
        days_obs = g["day"].nunique()

        bg = g[BG_COL].to_numpy(dtype=float)
        bg_mean = np.nanmean(bg) if np.isfinite(bg).any() else np.nan
        bg_std  = np.nanstd(bg)  if np.isfinite(bg).any() else np.nan
        tir = _percent_in_range(bg, 3.9, 10.0)
        pct_hypo  = _percent_lt(bg, 3.9)
        pct_hyper = _percent_gt(bg, 10.0)

        meals = g[g[CARB_COL].fillna(0) > 0]
        n_meals = int(len(meals))
        total_cho = float(np.nansum(meals[CARB_COL])) if n_meals else 0.0
        total_ins = float(np.nansum(g[INS_COL])) if g[INS_COL].notna().any() else 0.0
        mean_bolus_per_meal = float(np.nanmean(meals[INS_COL])) if n_meals and meals[INS_COL].notna().any() else np.nan
        insulin_cho_ratio = (np.nanmean(meals[INS_COL] / meals[CARB_COL])
                             if n_meals and (meals[CARB_COL] > 0).any() else np.nan)

        # NEW: per-day derived
        total_cho_per_day = total_cho / days_obs if days_obs else np.nan
        total_ins_per_day = total_ins / days_obs if days_obs else np.nan
        meals_per_day     = n_meals / days_obs if days_obs else np.nan

        # correlations at meal timestamps
        if n_meals:
            corr_bg_carbs   = _pearson(meals[CARB_COL], meals[BG_COL])
            corr_bg_ins     = _pearson(meals[INS_COL],  meals[BG_COL])
            corr_ins_carbs  = _pearson(meals[INS_COL],  meals[CARB_COL])
        else:
            corr_bg_carbs = corr_bg_ins = corr_ins_carbs = np.nan

        rows.append({
            ID_COL: pid,
            "days_observed": days_obs,
            "bg_mean": bg_mean, "bg_std": bg_std,
            "tir_3_9_10": tir, "pct_hypo_lt3_9": pct_hypo, "pct_hyper_gt10": pct_hyper,
            "n_meals": n_meals, "meals_per_day": meals_per_day,
            "total_cho": total_cho, "total_cho_per_day": total_cho_per_day,
            "total_insulin": total_ins, "total_insulin_per_day": total_ins_per_day,
            "mean_bolus_per_meal": mean_bolus_per_meal, "insulin_cho_ratio": insulin_cho_ratio,
            "corr_bg_carbs": corr_bg_carbs, "corr_bg_insulin": corr_bg_ins, "corr_insulin_carbs": corr_ins_carbs,
        })
    return pd.DataFrame(rows)

# ---------------- run: features ----------------
df        = load_raw()
df_base   = per_patient_features(df)
df_lags   = meal_lag_correlations(df, MEAL_LAGS_MIN)
df_best   = pick_best_meal_lag(df_lags, mode=MEAL_CORR_PICK)
df_feats  = df_base.merge(df_best, on=ID_COL, how="left")
feat_path = os.path.join(OUT_DIR, "patient_features_v2.csv")
df_feats.to_csv(feat_path, index=False)

# ---------------- matrix ----------------
id_list  = df_feats[ID_COL].astype(str).tolist()
feat_cols = [c for c in df_feats.columns if c != ID_COL]
X_raw = df_feats[feat_cols].copy()
for c in feat_cols:
    X_raw[c] = X_raw[c].fillna(_safe_median(X_raw[c]))
X = RobustScaler().fit_transform(X_raw.values.astype(float))

# ---------------- UMAP + clustering grid ----------------
@dataclass
class ResultPack:
    reducer: Dict
    clusterer: Dict
    silhouette: Optional[float]
    labels: List[int]
    coords: np.ndarray

def run_one_umap_cluster(X: np.ndarray,
                         umap_params: Dict,
                         clusterer_name: str,
                         cluster_params: Dict) -> ResultPack:
    reducer = umap.UMAP(
        n_neighbors=umap_params["n_neighbors"],
        min_dist=umap_params["min_dist"],
        metric=umap_params["metric"],
        random_state=42,
        n_components=2
    )
    emb = reducer.fit_transform(X)

    if clusterer_name == "kmeans":
        k = cluster_params["k"]
        labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(emb)
    elif clusterer_name == "agglomerative":
        k = cluster_params["k"]
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(emb)
    elif clusterer_name == "hdbscan":
        labels = hdbscan.HDBSCAN(**cluster_params).fit_predict(emb)
    else:
        raise ValueError("Unknown clusterer")

    sil = None
    uniq = np.unique(labels)
    if len(uniq) >= 2 and not (len(uniq) == 1 and uniq[0] == -1):
        mask = labels != -1 if clusterer_name == "hdbscan" else np.ones_like(labels, dtype=bool)
        if mask.sum() > 1 and len(np.unique(labels[mask])) >= 2:
            sil = float(silhouette_score(emb[mask], labels[mask]))
    return ResultPack(umap_params, {**cluster_params, "name": clusterer_name}, sil, labels.tolist(), emb)

jobs = []
for up in UMAP_GRID:
    for k in K_RANGE:
        jobs += [("kmeans", {"k": k}, up), ("agglomerative", {"k": k}, up)]
    for hp in HDBSCAN_PARAMS:
        jobs += [("hdbscan", hp, up)]

results = [run_one_umap_cluster(X, up, name, params) for (name, params, up) in jobs]

rank = []
for r in results:
    lbl = np.array(r.labels)
    n_eff = len(np.unique(lbl[lbl != -1])) if r.clusterer["name"] == "hdbscan" else len(np.unique(lbl))
    score = r.silhouette if r.silhouette is not None else -1.0
    rank.append((score, n_eff, r))
rank.sort(key=lambda x: (x[0], x[1]), reverse=True)
best = rank[0][2]

# ---------------- save plots ----------------
coords = pd.DataFrame(best.coords, columns=["umap_x", "umap_y"])
coords[ID_COL] = id_list
coords["cluster"] = best.labels
base = f"perday_best_{best.clusterer['name']}_{best.reducer['n_neighbors']}n_{best.reducer['min_dist']}md_{best.reducer['metric']}"

coords_path = os.path.join(OUT_DIR, f"{base}_coords.csv")
coords.to_csv(coords_path, index=False)

plt.figure(figsize=(8,7))
for cl, g in coords.groupby("cluster"):
    plt.scatter(g["umap_x"], g["umap_y"], s=120, alpha=0.85, label=f"cluster {cl}")
    for _, row in g.iterrows():
        plt.text(row["umap_x"], row["umap_y"], str(row[ID_COL]), fontsize=9, ha="center", va="center")
title = f"UMAP patient profiles (per-day features, {best.clusterer['name']}) | {best.reducer} | silhouette={best.silhouette:.3f}" if best.silhouette is not None else "UMAP"
plt.title(title); plt.xlabel("umap_x"); plt.ylabel("umap_y"); plt.legend()
plt.tight_layout()
png_path = os.path.join(OUT_DIR, f"{base}.png")
plt.savefig(png_path, dpi=180); plt.close()

fig = px.scatter(coords, x="umap_x", y="umap_y",
                 color=coords["cluster"].astype(str),
                 text=ID_COL, title=title)
fig.update_traces(textposition="top center")
html_path = os.path.join(OUT_DIR, f"{base}.html")
fig.write_html(html_path)

# ---------------- cluster profiles + radar ----------------
prof = df_feats.copy()
prof["cluster"] = coords["cluster"].values
cluster_profile = prof.groupby("cluster").mean(numeric_only=True).reset_index()
cluster_profile_path = os.path.join(OUT_DIR, f"{base}_cluster_profiles.csv")
cluster_profile.to_csv(cluster_profile_path, index=False)

def radar_chart_cluster_profiles(df_feats_: pd.DataFrame, labels: np.ndarray, title: str, out_png: str):
    work = df_feats_.copy()
    work["cluster"] = labels
    if (work["cluster"] == -1).all():
        return
    agg = work.groupby("cluster").mean(numeric_only=True)
    norm = (agg - agg.min()) / (agg.max() - agg.min() + 1e-9)
    norm = norm.reset_index().melt(id_vars="cluster", var_name="feature", value_name="value")

    plt.figure(figsize=(7,7))
    categories = norm["feature"].unique().tolist()
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    ax = plt.subplot(111, polar=True)
    for cl, g in norm.groupby("cluster"):
        vals = g.set_index("feature").loc[categories, "value"].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=f"cluster {cl}")
        ax.fill(angles, vals, alpha=0.15)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(categories, fontsize=8)
    ax.set_yticklabels([])
    plt.title(title); plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    plt.tight_layout(); plt.savefig(out_png, dpi=180); plt.close()

radar_png = os.path.join(OUT_DIR, f"{base}_radar.png")
radar_chart_cluster_profiles(
    df_feats.set_index(ID_COL)[feat_cols],
    coords["cluster"].values,
    "Cluster radar (normalized, per-day added)",
    radar_png
)

# ---------------- bootstrap stability (ARI) ----------------
def run_single_seed(seed: int):
    reducer = umap.UMAP(
        n_neighbors=best.reducer["n_neighbors"],
        min_dist=best.reducer["min_dist"],
        metric=best.reducer["metric"],
        random_state=seed,
        n_components=2
    )
    emb = reducer.fit_transform(X)
    if best.clusterer["name"] == "kmeans":
        labels = KMeans(n_clusters=best.clusterer["k"], n_init=20, random_state=seed).fit_predict(emb)
    elif best.clusterer["name"] == "agglomerative":
        labels = AgglomerativeClustering(n_clusters=best.clusterer["k"], linkage="ward").fit_predict(emb)
    else:
        labels = hdbscan.HDBSCAN(
            min_cluster_size=best.clusterer["min_cluster_size"],
            min_samples=best.clusterer["min_samples"]
        ).fit_predict(emb)
    return labels

baseline_labels = np.array(coords["cluster"].values)
aris = []
for s in range(N_BOOT):
    labels_s = run_single_seed(1000 + s)
    aris.append(adjusted_rand_score(baseline_labels, labels_s))

ari_stats = {
    "n_runs": N_BOOT,
    "mean": float(np.mean(aris)),
    "std":  float(np.std(aris)),
    "min":  float(np.min(aris)),
    "max":  float(np.max(aris)),
}
with open(os.path.join(OUT_DIR, f"{base}_bootstrap_ari.json"), "w", encoding="utf-8") as f:
    json.dump(ari_stats, f, ensure_ascii=False, indent=2)

plt.figure(figsize=(6,4))
plt.hist(aris, bins=10)
plt.title("Bootstrap stability (ARI)"); plt.xlabel("ARI vs baseline"); plt.ylabel("Count")
plt.tight_layout()
ari_hist_png = os.path.join(OUT_DIR, f"{base}_bootstrap_ari_hist.png")
plt.savefig(ari_hist_png, dpi=180); plt.close()

# ---------------- interpretation table ----------------
global_means = prof.drop(columns=["cluster"]).mean(numeric_only=True)
global_stds  = prof.drop(columns=["cluster"]).std(numeric_only=True).replace(0, np.nan)

interpret_rows = []
for cl, g in prof.groupby("cluster"):
    means = g.mean(numeric_only=True)
    z = (means - global_means) / global_stds
    z_sorted = z.sort_values(ascending=False)
    top_up   = z_sorted.head(3).index.tolist()
    top_down = z_sorted.tail(3).index.tolist()

    label = []
    if z.get("bg_mean", 0) > 0.8 and z.get("bg_std", 0) > 0.5:
        label.append("Higher mean BG & variability (hyper-prone)")
    if z.get("pct_hypo_lt3_9", 0) > 0.8:
        label.append("Hypoglycemia-prone")
    if z.get("best_meal_lag_corr", 0) > 0.8 or z.get("corr_bg_carbs", 0) > 0.8:
        label.append("Strong meal→BG coupling")
    if z.get("meals_per_day", 0) > 0.8 and z.get("mean_bolus_per_meal", 0) < -0.5:
        label.append("More meals, lower bolus per meal")
    if not label:
        label.append("Near-average profile")

    interpret_rows.append({
        "cluster": int(cl),
        "n_patients": int(g.shape[0]),
        "top_features_high": ", ".join(top_up),
        "top_features_low": ", ".join(top_down),
        "label_suggestion": "; ".join(label),
    })

interpret_df = pd.DataFrame(interpret_rows).sort_values("cluster")
interpret_path = os.path.join(OUT_DIR, f"{base}_interpretations.csv")
interpret_df.to_csv(interpret_path, index=False)

print("\nDone!")
print("Best:", best.reducer, "|", best.clusterer, "| silhouette:", best.silhouette)
print("Coords:", coords_path)
print("PNG:", png_path)
print("HTML:", html_path)
print("Cluster profiles:", cluster_profile_path)
print("Radar:", radar_png)
print("Bootstrap ARI stats:", ari_stats)
print("Interpretations:", interpret_path)
