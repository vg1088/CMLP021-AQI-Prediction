#!/usr/bin/env python3
"""Download Air Quality Data in India from Kaggle into the data/ folder."""
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET = "rohanrao/air-quality-data-in-india"


def download_with_kaggle_api() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET,
            "-p",
            str(DATA_DIR),
            "--unzip",
        ],
        check=True,
    )


def extract_zip_if_needed() -> None:
    zip_path = DATA_DIR / "air-quality-data-in-india.zip"
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)


def main() -> None:
    print(f"Downloading dataset '{DATASET}' to {DATA_DIR}...")
    print("Ensure Kaggle API credentials are configured (~/.kaggle/kaggle.json).")
    try:
        download_with_kaggle_api()
        extract_zip_if_needed()
        city_day = DATA_DIR / "city_day.csv"
        if city_day.is_file():
            print(f"Success: {city_day}")
        else:
            nested = DATA_DIR / "air-quality-data-in-india" / "city_day.csv"
            if nested.is_file():
                print(f"Success: {nested}")
            else:
                print("Download finished. Verify city_day.csv is under data/.")
    except subprocess.CalledProcessError as exc:
        print("Kaggle download failed.", file=sys.stderr)
        print(
            "1. Create API token: https://www.kaggle.com/settings → Create New Token",
            file=sys.stderr,
        )
        print("2. Place kaggle.json in ~/.kaggle/ with chmod 600", file=sys.stderr)
        print(f"3. Run: kaggle datasets download -d {DATASET} -p data/ --unzip", file=sys.stderr)
        sys.exit(exc.returncode if exc.returncode else 1)


if __name__ == "__main__":
    main()
