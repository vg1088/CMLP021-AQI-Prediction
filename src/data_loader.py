"""Load air quality dataset from the data folder."""
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, RAW_DATA_FILE


def resolve_dataset_path(data_path: Path | None = None) -> Path:
    """Return path to city_day.csv, checking common Kaggle extract layouts."""
    if data_path is not None:
        path = Path(data_path)
        if path.is_file():
            return path
        raise FileNotFoundError(f"Dataset not found: {path}")

    candidates = [
        RAW_DATA_FILE,
        DATA_DIR / "city_day.csv",
        DATA_DIR / "air-quality-data-in-india" / "city_day.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "city_day.csv not found in data/. "
        "Download the Kaggle dataset with: python scripts/download_data.py"
    )


def load_raw_data(data_path: Path | None = None) -> pd.DataFrame:
    """Load the raw city-level daily air quality dataset."""
    path = resolve_dataset_path(data_path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df
