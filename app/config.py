from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models"

DATA_PATH = ROOT / "data" / "processed"

REPORT_PATH = ROOT / "reports"

FEATURE_DATA_PATH = DATA_PATH / "ml_features.parquet"

APP_NAME = "RAILSENTINEL ML"

APP_VERSION = "1.0.0"

WINDOW_MINUTES = 5

FORECAST_HORIZON_MINUTES = 30

FAILURE_HORIZON_HOURS = 24