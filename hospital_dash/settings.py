# settings.py
from pathlib import Path

# корень проекта = папка уровнем выше, где лежит HOSPITAL/
BASE_DIR = Path(__file__).resolve().parents[1]  # .../HOSPITAL
APP_DIR  = Path(__file__).resolve().parent      # .../HOSPITAL/hospital_dash

# имена файлов-источников (без жёсткого пути)
DATA_BASENAME = "preprocessed_train_updated"
DATA_CSV  = DATA_BASENAME + ".csv"
DATA_XLSX = DATA_BASENAME + ".xlsx"

# маски для артефактов UMAP/интерпретаций
COORDS_MASK = "**/*coords.csv"
INTERP_MASK = "**/*interpretations.csv"

# колонки
BG_COL   = "blood_glucose_mmol_L"
INS_COL  = "insulin_units"
CARB_COL = "carbohydrates_g"
HR_COL   = "heart_rate_bpm"
ID_COL   = "id"
DATE_COL = "date"
TIME_COL = "time"

HYPO_THR_HI = 3.9
NORM_THR_HI = 10.0

CIRCADIAN_BIN_MIN = 15
EVENT_WINDOW_MIN  = 120
