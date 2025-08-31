# data_utils.py
import os, glob
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from datetime import timedelta
from pathlib import Path
from settings import *

def _find_first(patterns: List[str]) -> str | None:
    """Ищем файлы в APP_DIR, BASE_DIR и рекурсивно ниже BASE_DIR."""
    # 1) прямые пути в текущей папке запуска
    for pat in patterns:
        hits = list(Path.cwd().glob(pat))
        if hits: return str(hits[0])

    # 2) точно в APP_DIR и BASE_DIR
    for root in [APP_DIR, BASE_DIR]:
        for pat in patterns:
            p = root / pat
            if p.exists(): return str(p)

    # 3) рекурсивно по всему проекту от BASE_DIR
    for pat in patterns:
        hits = list(BASE_DIR.rglob(pat))
        if hits: return str(hits[0])

    return None

def load_timeseries() -> pd.DataFrame:
    # пробуем найти CSV или XLSX в разных местах
    csv_path  = _find_first([DATA_CSV])
    xlsx_path = _find_first([DATA_XLSX])

    if csv_path is None and xlsx_path is None:
        raise FileNotFoundError(
            "Не найден preprocessed_train_updated.csv/.xlsx ни в hospital_dash/, ни в HOSPITAL/, ни в подпапках."
        )

    if csv_path:
        try:
            df = pd.read_csv(csv_path, sep=';', decimal=',')
        except Exception:
            df = pd.read_csv(csv_path)
    else:
        df = pd.read_excel(xlsx_path)

    # datetime
    df["datetime"] = pd.to_datetime(
        df[DATE_COL].astype(str) + " " + df[TIME_COL].astype(str),
        format="%d.%m.%Y %H:%M:%S", errors="coerce"
    )
    df = df.dropna(subset=["datetime", ID_COL]).copy()
    df[ID_COL] = df[ID_COL].astype(str).str.strip().str.lower()

    # числовые
    for c in [BG_COL, INS_COL, CARB_COL, HR_COL]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    df["dt"] = df["datetime"]
    df["dt5"] = df["dt"].dt.floor("5min")
    df["date_only"] = df["dt"].dt.date
    df["tod_min"] = df["dt"].dt.hour * 60 + df["dt"].dt.minute
    df = df.sort_values([ID_COL, "dt5"])
    return df

def glob_latest(mask: str):
    # ищем в текущей папке, APP_DIR и рекурсивно от BASE_DIR
    hits = list(Path.cwd().glob(mask)) + list(APP_DIR.glob(mask)) + list(BASE_DIR.rglob(mask))
    hits = [p for p in hits if p.is_file()]
    if not hits: return None
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(hits[0])

def load_umap_coords():
    path = glob_latest(COORDS_MASK)
    if not path: return None
    df = pd.read_csv(path)
    # привести имена колонок, если в файле регистр другой
    ren = {}
    for want in ["umap_x","umap_y","cluster","id"]:
        if want not in df.columns:
            for c in df.columns:
                if c.lower()==want:
                    ren[c]=want
    if ren: df = df.rename(columns=ren)
    need = {"umap_x","umap_y","cluster","id"}
    if not need.issubset(df.columns): return None
    return df[["id","umap_x","umap_y","cluster"]].copy()

def load_interpretations():
    path = glob_latest(INTERP_MASK)
    if not path: return None
    return pd.read_csv(path)
