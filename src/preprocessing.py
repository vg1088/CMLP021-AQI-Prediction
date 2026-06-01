"""Data cleaning, feature engineering, and train/test splitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    POLLUTANT_COLUMNS,
    PROCESSED_DATA_FILE,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_raw_data


def _add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["year"] = out["Date"].dt.year
    out["month"] = out["Date"].dt.month
    out["day_of_week"] = out["Date"].dt.dayofweek
    out["day_of_year"] = out["Date"].dt.dayofyear
    return out


def _engineer_pollutant_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pm25 = out.get("PM2.5")
    pm10 = out.get("PM10")
    if pm25 is not None and pm10 is not None:
        out["pm_ratio"] = pm25 / (pm10 + 1e-6)
    no2 = out.get("NO2")
    nox = out.get("NOx")
    if no2 is not None and nox is not None:
        out["no2_nox_ratio"] = no2 / (nox + 1e-6)
    pollutant_cols = [c for c in POLLUTANT_COLUMNS if c in out.columns]
    if pollutant_cols:
        out["pollutant_mean"] = out[pollutant_cols].mean(axis=1)
        out["pollutant_std"] = out[pollutant_cols].std(axis=1)
    return out


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, invalid targets, and impute missing pollutant values."""
    work = df.copy()
    work = work.drop_duplicates()

    if TARGET_COLUMN in work.columns:
        work = work.dropna(subset=[TARGET_COLUMN])
        work = work[work[TARGET_COLUMN] > 0]

    pollutant_cols = [c for c in POLLUTANT_COLUMNS if c in work.columns]
    for col in pollutant_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        median = work[col].median()
        work[col] = work[col].fillna(median)

    if "City" in work.columns:
        work["City"] = work["City"].astype(str).str.strip()

    return work


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare model features and target from cleaned data."""
    work = clean_dataset(df)
    work = _add_date_features(work)
    work = _engineer_pollutant_features(work)

    if "City" in work.columns:
        city_dummies = pd.get_dummies(work["City"], prefix="city", dtype=float)
        work = pd.concat([work, city_dummies], axis=1)

    exclude = {
        TARGET_COLUMN,
        "AQI_Bucket",
        "Date",
        "City",
    }
    feature_cols = [
        c
        for c in work.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(work[c])
    ]

    X = work[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = work[TARGET_COLUMN].astype(float)
    return X, y, feature_cols


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Split into train, validation, and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=relative_val, random_state=RANDOM_STATE
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def scale_features(
    splits: dict[str, pd.DataFrame | pd.Series],
) -> tuple[dict[str, pd.DataFrame | pd.Series], StandardScaler]:
    """Standardize features using training-set statistics."""
    scaler = StandardScaler()
    scaled = dict(splits)
    scaled["X_train"] = pd.DataFrame(
        scaler.fit_transform(splits["X_train"]),
        columns=splits["X_train"].columns,
        index=splits["X_train"].index,
    )
    for key in ("X_val", "X_test"):
        scaled[key] = pd.DataFrame(
            scaler.transform(splits[key]),
            columns=splits[key].columns,
            index=splits[key].index,
        )
    return scaled, scaler


def preprocess_pipeline(
    data_path: Path | None = None,
    save_processed: bool = True,
) -> dict:
    """Run full preprocessing and return splits plus metadata."""
    raw = load_raw_data(data_path)
    X, y, feature_cols = build_feature_matrix(raw)
    splits = split_data(X, y)
    scaled_splits, scaler = scale_features(splits)

    if save_processed:
        PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        processed = scaled_splits["X_train"].copy()
        processed[TARGET_COLUMN] = scaled_splits["y_train"].values
        processed.to_csv(PROCESSED_DATA_FILE, index=False)

    return {
        "splits": scaled_splits,
        "scaler": scaler,
        "feature_columns": feature_cols,
        "raw_shape": raw.shape,
        "processed_rows": len(y),
    }


def save_preprocessing_metadata(metadata: dict, output_path: Path) -> None:
    """Persist feature column names and dataset stats for evaluation."""
    payload = {
        "feature_columns": metadata["feature_columns"],
        "raw_shape": list(metadata["raw_shape"]),
        "processed_rows": metadata["processed_rows"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
