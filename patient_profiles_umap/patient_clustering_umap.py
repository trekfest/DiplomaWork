# patient_clustering_umap.py
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

import umap  # pip install umap-learn

# HDBSCAN (опционально)
try:
    import hdbscan  # pip install hdbscan
    HDBSCAN_AVAILABLE = True
except Exception:
    HDBSCAN_AVAILABLE = False

# ------------------------------
# Settings
# ------------------------------
RANDOM_STATE = 42
OUTDIR = "umap_patient_clustering"

UMAP_PARAM_GRID = [
    {"n_neighbors": 3, "min_dist": 0.9, "metric": "cosine"},
    {"n_neighbors": 4, "min_dist": 0.6, "metric": "cosine"},
    {"n_neighbors": 5, "min_dist": 0.6, "metric": "correlation"},
    {"n_neighbors": 5, "min_dist": 0.3, "metric": "euclidean"},
    {"n_neighbors": 7, "min_dist": 0.6, "metric": "manhattan"},
]
KMEANS_KS = [2, 3, 4]

BASE_DIR = Path(__file__).resolve().parent

# ------------------------------
# IO
# ------------------------------
def load_features():
    for fname in ["patient_features.csv", "patient_features.xlsx"]:
        path = BASE_DIR / fname
        if path.exists():
            df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
            df.columns = [str(c).strip() for c in df.columns]
            return df, path.name
    raise FileNotFoundError(
        "Не найден patient_features.csv или patient_features.xlsx рядом со скриптом."
    )

def detect_id_column(df: pd.DataFrame) -> str:
    candidates = ["id", "patient_id", "pid", "subject", "patient"]
    for c in df.columns:
        if c.lower() in candidates:
            return c
    # если нет — создадим
    df.insert(0, "patient_id", [f"p{i+1:02d}" for i in range(len(df))])
    return "patient_id"

def pick_feature_columns(df: pd.DataFrame, id_col: str):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    blacklist = {id_col.lower(), "cluster", "umap_x", "umap_y"}
    num_cols = [c for c in num_cols if c.lower() not in blacklist]

    preferred_keywords = [
        "glucose", "bg", "mmol",
        "insulin", "units",
        "carb", "cho",
        "tir", "range", "hypo", "hyper",
        "std", "var", "cv",
        "corr", "r2",
        "mean", "median", "p25", "p75",
        "time_in_range",  # на всякий
    ]
    preferred = [c for c in num_cols if any(k in c.lower() for k in preferred_keywords)]
    feat_cols = preferred if len(preferred) >= 3 else num_cols

    if len(feat_cols) < 2:
        raise ValueError("Мало числовых колонок для кластеризации. Проверь patient_features.")
    return feat_cols

# ------------------------------
# Embedding & clustering
# ------------------------------
def embed_umap(X, params):
    reducer = umap.UMAP(
        n_components=2,
        random_state=RANDOM_STATE,
        **params
    )
    return reducer.fit_transform(X)

def try_clusterings(embedding):
    res = []

    # KMeans
    for k in KMEANS_KS:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        lab = km.fit_predict(embedding)
        sil = None
        if len(set(lab)) > 1 and embedding.shape[0] > len(set(lab)):
            try:
                sil = silhouette_score(embedding, lab)
            except Exception:
                sil = None
        res.append(("kmeans", {"k": k}, lab, sil))

    # HDBSCAN
    if HDBSCAN_AVAILABLE and embedding.shape[0] >= 5:
        for mcs in [2, 3]:
            for ms in [1, 2]:
                cl = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms)
                lab = cl.fit_predict(embedding)  # -1 = noise
                sil = None
                uniq = set(lab) - {-1}
                if len(uniq) > 1:
                    try:
                        sil = silhouette_score(embedding, lab)
                    except Exception:
                        sil = None
                res.append(("hdbscan", {"min_cluster_size": mcs, "min_samples": ms}, lab, sil))

    # Agglomerative (на маленьких n часто устойчивее)
    for k in [2, 3]:
        ag = AgglomerativeClustering(n_clusters=k)
        lab = ag.fit_predict(embedding)
        sil = None
        if len(set(lab)) > 1 and embedding.shape[0] > len(set(lab)):
            try:
                sil = silhouette_score(embedding, lab)
            except Exception:
                sil = None
        res.append(("agglo", {"k": k}, lab, sil))

    return res

def choose_best(cands):
    # 1) по силуэту
    with_sil = [c for c in cands if c[3] is not None]
    if with_sil:
        return sorted(with_sil, key=lambda x: x[3], reverse=True)[0]
    # 2) по количеству кластеров (без -1) и мин. шуму
    def score(c):
        labs = c[2]
        uniq = set(labs)
        uniq.discard(-1)
        return (len(uniq), -np.count_nonzero(labs == -1))
    return sorted(cands, key=score, reverse=True)[0]

# ------------------------------
# Plot helpers
# ------------------------------
def save_plotly(out_df, feat_cols, html_path, title):
    hover_cols = [c for c in feat_cols if len(c) < 60]
    fig = px.scatter(
        out_df, x="umap_x", y="umap_y",
        color=out_df["cluster"].astype(str),
        hover_name=out_df.columns[0],
        hover_data=out_df[hover_cols] if set(hover_cols).issubset(out_df.columns) else None,
        title=title
    )
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
    fig.write_html(html_path)

def save_png(emb, labels, names, png_path, subtitle):
    plt.figure(figsize=(8, 7))
    uniq = sorted(set(labels))
    palette = sns.color_palette("tab10", n_colors=max(2, len(uniq)))
    col_map = {lab: palette[i % len(palette)] for i, lab in enumerate(uniq)}
    for lab in uniq:
        m = labels == lab
        plt.scatter(emb[m, 0], emb[m, 1], s=110, color=col_map[lab], label=f"cluster {lab}")
        for x, y, name in zip(emb[m, 0], emb[m, 1], names[m]):
            plt.text(x, y, name, fontsize=9, ha="center", va="center", color="black")
    plt.title(subtitle)
    plt.xlabel("umap_x"); plt.ylabel("umap_y")
    plt.grid(alpha=0.25); plt.legend(title="Cluster", loc="best")
    plt.tight_layout(); plt.savefig(png_path, dpi=180); plt.close()

# ------------------------------
# Pipeline
# ------------------------------
def main():
    os.makedirs(BASE_DIR / OUTDIR, exist_ok=True)

    df, src_name = load_features()
    id_col = detect_id_column(df)
    feat_cols = pick_feature_columns(df, id_col)

    X_raw = df[feat_cols].copy()
    scaler = RobustScaler()
    X = scaler.fit_transform(X_raw.values)

    best_overall = None
    all_runs = []

    for params in UMAP_PARAM_GRID:
        emb = embed_umap(X, params)
        variants = try_clusterings(emb)
        best_for_emb = choose_best(variants)

        run = {
            "umap_params": params,
            "best_algo": best_for_emb[0],
            "best_params": best_for_emb[1],
            "labels": best_for_emb[2].tolist(),
            "silhouette": None if best_for_emb[3] is None else float(best_for_emb[3]),
            "embedding": emb.tolist(),
        }
        all_runs.append(run)

        # выбор глобально лучшего
        def key(run):
            sil = run["silhouette"]
            labs = np.array(run["labels"])
            ncl = len(set(labs) - {-1})
            return (-1, 0) if sil is None else (sil, ncl)
        if best_overall is None or key(run) > key(best_overall):
            best_overall = run

    # --- save best ---
    emb = np.array(best_overall["embedding"])
    labels = np.array(best_overall["labels"])
    umap_params = best_overall["umap_params"]
    algo = best_overall["best_algo"]
    algo_params = best_overall["best_params"]
    silhouette = best_overall["silhouette"]

    out_base = f"best_umap_{algo}_{umap_params['n_neighbors']}n_{umap_params['min_dist']}md_{umap_params['metric']}"
    out_dir = BASE_DIR / OUTDIR
    coords_csv = out_dir / f"{out_base}_coords.csv"
    html_path  = out_dir / f"{out_base}.html"
    png_path   = out_dir / f"{out_base}.png"
    prof_csv   = out_dir / f"{out_base}_cluster_profiles.csv"
    meta_json  = out_dir / f"{out_base}_meta.json"

    coords = pd.DataFrame({
        id_col: df[id_col].values,
        "umap_x": emb[:, 0],
        "umap_y": emb[:, 1],
        "cluster": labels
    })
    # добавим удобные фичи в тултип HTML
    coords = coords.join(df[feat_cols])
    coords.to_csv(coords_csv, index=False)

    # профили кластеров
    prof = (pd.concat([df[[id_col]], X_raw], axis=1)
            .join(pd.DataFrame({"cluster": labels}))
            .groupby("cluster")[feat_cols].mean()
            .sort_index())
    prof.to_csv(prof_csv)

    title = f"UMAP patient profiles — best: {algo} {algo_params} | {umap_params} | silhouette={silhouette} | src={src_name}"
    save_plotly(coords, feat_cols, html_path, title)
    names = coords[id_col].values
    save_png(emb, labels, names, png_path, title)

    # meta
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump({
            "source_file": src_name,
            "id_col": id_col,
            "used_features": feat_cols,
            "best": best_overall,
            "all_runs": all_runs
        }, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"Used features ({len(feat_cols)}): {feat_cols}")
    print(f"Best: {algo} {algo_params} | UMAP {umap_params} | silhouette={silhouette}")
    print(f"Saved:\n- {html_path}\n- {png_path}\n- {coords_csv}\n- {prof_csv}\n- {meta_json}")

if __name__ == "__main__":
    main()
