import re
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

INPUT_PATH = "train.csv"
XLSX_OUT   = "preprocessed_train_updated.xlsx"
MISSING_REPORT_PATH = "preprocess_missing_report.csv"
DAYCOUNTS_REPORT_PATH = "preprocess_daycounts_report.csv"
START_DATE = datetime(2024, 9, 9)

# ---------------- helpers ----------------
def first_non_null(series_like):
    for v in series_like:
        if pd.notna(v):
            return v
    return pd.NA

def safe_cols(df, candidates):
    return [c for c in candidates if c in df.columns]

def count_missing(df, cols):
    out = {}
    for c in cols:
        if c in df.columns:
            out[c] = int(df[c].isna().sum())
    return out

def minutes_from_bg_name(name: str) -> int | None:
    m = re.fullmatch(r"bg-(\d+):(\d{2})", name)
    if not m:
        return None
    h, mm = int(m.group(1)), int(m.group(2))
    return h * 60 + mm

def compute_day_index_per_participant(df):
    out = []
    for pid, g in df.groupby("p_num", sort=False):
        t = pd.to_datetime(g["time"], format="%H:%M:%S", errors="coerce")
        day_idx, day, prev_t = [], 0, None
        for tt in t:
            if prev_t is not None and tt.time() < prev_t.time():
                day += 1
            day_idx.append(day)
            prev_t = tt
        gg = g.copy()
        gg["__orig_day_index"] = day_idx
        out.append(gg)
    return pd.concat(out, ignore_index=True)

def add_dates_by_time_rollover(df, start_date):
    res = []
    for pid, g in df.groupby("p_num", sort=False):
        g = g.copy()
        times = pd.to_datetime(g["time"], format="%H:%M:%S", errors="coerce")
        current_date, prev_t, dates = start_date, None, []
        for tt in times:
            if prev_t is not None and tt.time() < prev_t.time():
                current_date += timedelta(days=1)
            dates.append(current_date.strftime("%d.%m.%Y"))
            prev_t = tt
        g["date"] = dates
        res.append(g)
    return pd.concat(res, ignore_index=True)

def trim_to_original_days(df, orig_days_map):
    out = []
    for pid, g in df.groupby("p_num", sort=False):
        g = g.copy()
        n_days = int(orig_days_map.loc[pid]) if pid in orig_days_map.index else g["date"].nunique()
        first_days = list(dict.fromkeys(g["date"]))[:n_days]
        out.append(g[g["date"].isin(first_days)])
    return pd.concat(out, ignore_index=True)

# ---------------- load -------------------
print("Loading train.csv ...")
df_raw = pd.read_csv(INPUT_PATH, low_memory=False)
assert "p_num" in df_raw.columns and "time" in df_raw.columns, "train.csv must have p_num and time"
_ = pd.to_datetime(df_raw["time"], format="%H:%M:%S", errors="raise")

# Оригинальные дни
df_days = compute_day_index_per_participant(df_raw)
orig_days_count = df_days.groupby("p_num")["__orig_day_index"].max() + 1

# ---------------- impute (NO time shifts) -------------
print("Imputing (no time shifts)...")
df = df_raw.copy()

key_targets = [
    "bg-0:00", "insulin-0:00", "carbs-0:00",
    "hr-0:00", "steps-0:00", "cals-0:00", "activity-0:00",
    "bg+1:00"
]
missing_before = count_missing(df, key_targets)

# insulin-0:00 — median by patient -> global median
if "insulin-0:00" in df.columns:
    df["insulin-0:00"] = df.groupby("p_num")["insulin-0:00"].transform(lambda s: s.fillna(s.median()))
    df["insulin-0:00"] = df["insulin-0:00"].fillna(df["insulin-0:00"].median())

# BG из всех минусовых лагов
bg_lag_cols = [c for c in df.columns if c.startswith("bg-") and c != "bg+1:00"]
bg_lag_cols = [c for c in bg_lag_cols if minutes_from_bg_name(c) is not None]
bg_lag_cols_sorted = sorted(bg_lag_cols, key=minutes_from_bg_name)
bg_candidates = ["bg-0:00"] + [c for c in bg_lag_cols_sorted if c != "bg-0:00"]

df["bg-0:00"] = pd.DataFrame({c: df[c] for c in bg_candidates}).apply(first_non_null, axis=1)

def _bg_first_source(row):
    for c in bg_candidates:
        v = row.get(c, pd.NA)
        if pd.notna(v):
            return c
    return pd.NA
df["__bg_source"] = df[bg_candidates].apply(_bg_first_source, axis=1)

# Остальные 0:00 из ближайших двух лагов
fill_specs = [
    ("carbs-0:00", ["carbs-0:00", "carbs-0:05", "carbs-0:10"]),
    ("hr-0:00",    ["hr-0:00",    "hr-0:05",    "hr-0:10"]),
    ("steps-0:00", ["steps-0:00", "steps-0:05", "steps-0:10"]),
    ("cals-0:00",  ["cals-0:00",  "cals-0:05",  "cals-0:10"]),
    ("activity-0:00", ["activity-0:00", "activity-0:05", "activity-0:10"]),
]
for target, candidates in fill_specs:
    avail = safe_cols(df, candidates)
    if len(avail) >= 1 and target in avail:
        df[target] = pd.DataFrame({c: df[c] for c in avail}).apply(first_non_null, axis=1)

missing_after = count_missing(df, key_targets)

# ---------------- dates & trim ------------------------
print("Restoring dates and trimming to original day counts...")
df = add_dates_by_time_rollover(df, START_DATE)
df = trim_to_original_days(df, orig_days_count)

# ---------------- assemble final structure -------------
required_cols = {
    "date": "date",
    "time": "time",
    "p_num": "id",
    "bg-0:00": "bg",
    "insulin-0:00": "insulin",
    "carbs-0:00": "carbs",
    "hr-0:00": "hr",
    "steps-0:00": "steps",
    "cals-0:00": "cals",
    "activity-0:00": "activity",
    "bg+1:00": "bg_prediction",
    "__bg_source": "__bg_source",
}
present = [src for src in required_cols if src in df.columns]
new_df = df[present].copy()
new_df.columns = [required_cols[c] for c in present]

for must in ["date","time","id","bg","insulin","carbs","hr","steps","cals","activity","bg_prediction","__bg_source"]:
    if must not in new_df.columns:
        new_df[must] = pd.NA
new_df = new_df[["date","time","id","bg","insulin","carbs","hr","steps","cals","activity","bg_prediction","__bg_source"]]

# ---------------- features ----------------------------
print("Adding features...")
new_df["datetime"] = pd.to_datetime(new_df["date"] + " " + new_df["time"], format="%d.%m.%Y %H:%M:%S")
day_map = {1:"Monday",2:"Tuesday",3:"Wednesday",4:"Thursday",5:"Friday",6:"Saturday",7:"Sunday"}
new_df["day_of_week"] = (new_df["datetime"].dt.dayofweek + 1).map(day_map)
def time_of_day(h):
    if 0 <= h < 6: return "Night"
    if 6 <= h < 12: return "Morning"
    if 12 <= h < 18: return "Afternoon"
    return "Evening"
new_df["time_of_day"] = new_df["datetime"].dt.hour.apply(time_of_day)

# ---------- human-readable names ----------
rename_map = {
    "bg": "blood_glucose_mmol_L",
    "insulin": "insulin_units",
    "carbs": "carbohydrates_g",
    "hr": "heart_rate_bpm",
    "steps": "steps_count",
    "cals": "calories_burned",
    "activity": "activity_type",
    "bg_prediction": "predicted_blood_glucose_mmol_L",
}
new_df.rename(columns=rename_map, inplace=True)

# ---------------- enforce numeric types ---------------
numeric_cols = [
    "blood_glucose_mmol_L","insulin_units","carbohydrates_g",
    "heart_rate_bpm","steps_count","calories_burned",
    "predicted_blood_glucose_mmol_L"
]
for col in numeric_cols:
    if col in new_df.columns:
        new_df[col] = pd.to_numeric(new_df[col], errors="coerce")

# ---------------- BG: interpolation + median ----------
print("Finalizing BG via interpolation/median...")
bg_col = "blood_glucose_mmol_L"

# флаг: подставлено из лагов (внутренне; потом удалим из финального экспорта)
from_lag_flag = new_df.get("__bg_source").notna() & (new_df.get("__bg_source") != "bg-0:00") if "__bg_source" in new_df.columns else pd.Series(False, index=new_df.index)
need_interp = new_df[bg_col].isna()

def _interp_grp(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("datetime")
    g_idx = g.set_index("datetime")
    g_idx[bg_col] = pd.to_numeric(g_idx[bg_col], errors="coerce")
    g_idx[bg_col] = g_idx[bg_col].interpolate(method="time", limit_direction="both")
    return g_idx.reset_index()

new_df = (
    new_df.groupby("id", group_keys=False)
          .apply(_interp_grp)
          .reset_index(drop=True)
)

imputed_by_interp = need_interp & new_df[bg_col].notna()
still_nan_before_median = new_df[bg_col].isna()
med_by_id = new_df.groupby("id")[bg_col].transform("median")
new_df[bg_col] = new_df[bg_col].fillna(med_by_id)
imputed_by_median = still_nan_before_median & new_df[bg_col].notna()

# служебные флаги (для внутренних отчётов). В ФИНАЛЕ мы их удалим.
new_df["from_lag_flag"] = from_lag_flag
new_df["imputed_by_interp"] = imputed_by_interp
new_df["imputed_by_median"] = imputed_by_median
new_df["bg_was_imputed"] = new_df[["from_lag_flag","imputed_by_interp","imputed_by_median"]].any(axis=1)

# больше не нужен служебный столбец
if "__bg_source" in new_df.columns:
    new_df.drop(columns=["__bg_source"], inplace=True)

# мягкий клип нереалистичных значений
new_df[bg_col] = new_df[bg_col].clip(lower=0, upper=45)

# ---------------- reports -----------------------------
print("Building reports...")
missing_report_rows = []
all_keys = sorted(set(list(missing_before.keys()) + list(missing_after.keys())))
for k in all_keys:
    missing_report_rows.append({
        "column": k,
        "missing_before": missing_before.get(k, 0),
        "missing_after": missing_after.get(k, 0)
    })
pd.DataFrame(missing_report_rows).sort_values("column").to_csv(MISSING_REPORT_PATH, index=False, encoding="utf-8")
print("Missing report:", MISSING_REPORT_PATH)

current_days_count = new_df.groupby("id")["date"].nunique().rename("days_after").reset_index()
orig_days = orig_days_count.rename_axis("id").reset_index().rename(columns={"__orig_day_index":"orig_days"})
daycounts_report = pd.merge(orig_days, current_days_count, on="id", how="outer").sort_values("id")
daycounts_report["match_days"] = daycounts_report["orig_days"].astype("Int64") == daycounts_report["days_after"].astype("Int64")
daycounts_report.to_csv(DAYCOUNTS_REPORT_PATH, index=False, encoding="utf-8")
print("Day-counts report:", DAYCOUNTS_REPORT_PATH)
print(f"[REPORT] Remaining NaNs in blood_glucose_mmol_L: {int(new_df[bg_col].isna().sum())}")

# ---------------- write XLSX (CLEAN EXPORT) -----------
print("Writing XLSX...")
try:
    with pd.ExcelWriter(XLSX_OUT, engine="xlsxwriter") as writer:
        # === СБОРКА ЧИСТОГО ЭКСПОРТА: без 'datetime' и без флагов ===
        keep_cols = [
            "date","time","id",
            "blood_glucose_mmol_L","insulin_units","carbohydrates_g",
            "heart_rate_bpm","steps_count","calories_burned",
            "activity_type","predicted_blood_glucose_mmol_L",
            "day_of_week","time_of_day"
        ]
        export_df = new_df[keep_cols].copy()

        # пишем «чистые» данные
        export_df.to_excel(writer, sheet_name="data", index=False)

        # отдельный лист статистики (можно оставить как есть)
        stats = (
            new_df.groupby("id").agg(
                days=("date","nunique"),
                bg_min=("blood_glucose_mmol_L","min"),
                bg_max=("blood_glucose_mmol_L","max"),
                bg_mean=("blood_glucose_mmol_L","mean"),
                bg_std=("blood_glucose_mmol_L","std"),
                hr_min=("heart_rate_bpm","min"),
                hr_max=("heart_rate_bpm","max")
            ).reset_index()
        )
        base_days = orig_days_count.rename_axis("id").reset_index().rename(columns={"__orig_day_index":"orig_days"})
        stats = stats.merge(base_days, on="id", how="left")
        stats["match_days"] = stats["days"] == stats["orig_days"]
        stats.to_excel(writer, sheet_name="stats", index=False)

        # Форматы чисел
        wb  = writer.book
        ws  = writer.sheets["data"]
        num_fmt  = wb.add_format({"num_format": "0.00"})
        int_fmt  = wb.add_format({"num_format": "0"})
        col_idx = {c:i for i, c in enumerate(export_df.columns)}

        for c in ["blood_glucose_mmol_L","insulin_units","carbohydrates_g","heart_rate_bpm","calories_burned","predicted_blood_glucose_mmol_L"]:
            if c in col_idx:
                ws.set_column(col_idx[c], col_idx[c], 12, num_fmt)
        if "steps_count" in col_idx:
            ws.set_column(col_idx["steps_count"], col_idx["steps_count"], 10, int_fmt)

    print(f"Saved: {XLSX_OUT}")
except ModuleNotFoundError:
    print("ERROR: xlsxwriter is not installed. Install with: pip install xlsxwriter")
    raise
