"""Exploratory analysis and evaluation plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, POLLUTANT_COLUMNS, TARGET_COLUMN
from src.data_loader import load_raw_data
from src.preprocessing import clean_dataset


def _ensure_figures_dir() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def plot_aqi_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Histogram of AQI values."""
    if TARGET_COLUMN not in df.columns:
        return
    clean = clean_dataset(df)
    plt.figure(figsize=(8, 5))
    sns.histplot(clean[TARGET_COLUMN], bins=40, kde=True)
    plt.title("Distribution of Air Quality Index (AQI)")
    plt.xlabel("AQI")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_aqi_by_city(df: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    """Boxplot of AQI for cities with most records."""
    if "City" not in df.columns or TARGET_COLUMN not in df.columns:
        return
    clean = clean_dataset(df)
    top_cities = clean["City"].value_counts().head(top_n).index
    subset = clean[clean["City"].isin(top_cities)]
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=subset, x="City", y=TARGET_COLUMN, order=list(top_cities))
    plt.xticks(rotation=45, ha="right")
    plt.title(f"AQI by City (Top {top_n} by record count)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_pollutant_correlation(df: pd.DataFrame, output_path: Path) -> None:
    """Heatmap of pollutant correlations including AQI."""
    clean = clean_dataset(df)
    cols = [c for c in POLLUTANT_COLUMNS + [TARGET_COLUMN] if c in clean.columns]
    if len(cols) < 2:
        return
    corr = clean[cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Pollutant and AQI Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_aqi_time_series(df: pd.DataFrame, output_path: Path, city: str = "Delhi") -> None:
    """Line plot of daily mean AQI over time for one city."""
    if "Date" not in df.columns or TARGET_COLUMN not in df.columns:
        return
    clean = clean_dataset(df)
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    if "City" in clean.columns:
        clean = clean[clean["City"] == city]
    series = clean.groupby("Date")[TARGET_COLUMN].mean().reset_index()
    if series.empty:
        return
    plt.figure(figsize=(12, 5))
    plt.plot(series["Date"], series[TARGET_COLUMN], linewidth=1)
    plt.title(f"Daily Mean AQI Over Time — {city}")
    plt.xlabel("Date")
    plt.ylabel("AQI")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_predicted_vs_actual(
    predictions: pd.DataFrame,
    output_path: Path,
    model_name: str,
) -> None:
    """Scatter plot of predicted vs actual AQI on test set."""
    plt.figure(figsize=(7, 7))
    plt.scatter(
        predictions["actual_aqi"],
        predictions["predicted_aqi"],
        alpha=0.4,
        s=12,
    )
    lims = [
        min(predictions["actual_aqi"].min(), predictions["predicted_aqi"].min()),
        max(predictions["actual_aqi"].max(), predictions["predicted_aqi"].max()),
    ]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual AQI")
    plt.ylabel("Predicted AQI")
    plt.title(f"Predicted vs Actual AQI — {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_residuals(
    predictions: pd.DataFrame,
    output_path: Path,
    model_name: str,
) -> None:
    """Residual distribution for test predictions."""
    plt.figure(figsize=(8, 5))
    sns.histplot(predictions["residual"], bins=40, kde=True)
    plt.axvline(0, color="red", linestyle="--")
    plt.title(f"Prediction Residuals — {model_name}")
    plt.xlabel("Residual (Actual − Predicted)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_eda_plots(data_path: Path | None = None) -> list[Path]:
    """Create exploratory visualizations from raw data."""
    _ensure_figures_dir()
    df = load_raw_data(data_path)
    outputs = [
        FIGURES_DIR / "aqi_distribution.png",
        FIGURES_DIR / "aqi_by_city.png",
        FIGURES_DIR / "pollutant_correlation.png",
        FIGURES_DIR / "aqi_timeseries_delhi.png",
    ]
    plot_aqi_distribution(df, outputs[0])
    plot_aqi_by_city(df, outputs[1])
    plot_pollutant_correlation(df, outputs[2])
    plot_aqi_time_series(df, outputs[3])
    return outputs


def generate_evaluation_plots(
    predictions: pd.DataFrame,
    model_name: str,
) -> list[Path]:
    """Create evaluation plots for a trained model."""
    _ensure_figures_dir()
    outputs = [
        FIGURES_DIR / f"{model_name}_predicted_vs_actual.png",
        FIGURES_DIR / f"{model_name}_residuals.png",
    ]
    plot_predicted_vs_actual(predictions, outputs[0], model_name)
    plot_residuals(predictions, outputs[1], model_name)
    return outputs
