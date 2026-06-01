#!/usr/bin/env python3
"""Generate a small synthetic city_day.csv for local testing without Kaggle."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad"]
BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def generate(n_rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_rows, freq="D")
    cities = rng.choice(CITIES, size=n_rows)

    pm25 = rng.uniform(20, 180, n_rows)
    pm10 = pm25 * rng.uniform(1.2, 2.0, n_rows)
    no2 = rng.uniform(10, 80, n_rows)
    nox = no2 * rng.uniform(1.0, 1.8, n_rows)

    aqi = (
        0.35 * pm25
        + 0.25 * pm10
        + 0.15 * no2
        + 0.1 * nox
        + rng.normal(0, 15, n_rows)
    ).clip(30, 500)

    def bucket(a):
        if a <= 50:
            return "Good"
        if a <= 100:
            return "Satisfactory"
        if a <= 200:
            return "Moderate"
        if a <= 300:
            return "Poor"
        if a <= 400:
            return "Very Poor"
        return "Severe"

    return pd.DataFrame(
        {
            "City": cities,
            "Date": dates.strftime("%Y-%m-%d"),
            "PM2.5": pm25,
            "PM10": pm10,
            "NO": rng.uniform(5, 40, n_rows),
            "NO2": no2,
            "NOx": nox,
            "NH3": rng.uniform(5, 30, n_rows),
            "CO": rng.uniform(0.5, 5, n_rows),
            "SO2": rng.uniform(5, 25, n_rows),
            "O3": rng.uniform(10, 60, n_rows),
            "Benzene": rng.uniform(0, 5, n_rows),
            "Toluene": rng.uniform(0, 5, n_rows),
            "Xylene": rng.uniform(0, 3, n_rows),
            "AQI": aqi,
            "AQI_Bucket": [bucket(a) for a in aqi],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample city_day.csv")
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "city_day.csv",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.rows)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
