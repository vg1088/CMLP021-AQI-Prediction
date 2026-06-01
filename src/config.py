"""Project paths and training configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_FILE = DATA_DIR / "city_day.csv"
PROCESSED_DATA_FILE = DATA_DIR / "processed_aqi.csv"

FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.15

POLLUTANT_COLUMNS = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

TARGET_COLUMN = "AQI"

MODEL_NAMES = ("linear_regression", "random_forest", "xgboost")
