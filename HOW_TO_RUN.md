# How to Run the AQI Prediction Project

## Prerequisites

- Python 3.10 or newer
- pip

## 1. Clone and enter the project

```bash
git clone <repository-url>
cd aqi-prediction-ml
```

## 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Prepare the dataset

### Option A — Kaggle (recommended for real results)

1. Create a Kaggle account and API token: https://www.kaggle.com/settings  
2. Place `kaggle.json` in `~/.kaggle/` and run `chmod 600 ~/.kaggle/kaggle.json`  
3. Download the dataset:

```bash
python scripts/download_data.py
```

Confirm `data/city_day.csv` exists.

### Option B — Sample data (quick local test)

```bash
python scripts/generate_sample_data.py
```

This writes `data/city_day.csv` with synthetic rows for pipeline testing.

## 5. Run the full pipeline

From the project root:

```bash
python main.py
```

This will:

1. Preprocess data and save processed features  
2. Generate EDA plots in `results/figures/`  
3. Train Linear Regression, Random Forest, and XGBoost  
4. Evaluate on the test set and save metrics to `results/metrics/`  

## 6. Common command options

```bash
# Skip EDA plots (faster)
python main.py --skip-eda

# Hyperparameter tuning (slower, may improve accuracy)
python main.py --tune

# Train only specific models
python main.py --models random_forest xgboost

# Run individual steps
python main.py --step preprocess
python main.py --step train
python main.py --step evaluate

# Custom dataset path
python main.py --data-path /path/to/city_day.csv
```

## 7. View results

| Output | Location |
|--------|----------|
| Trained models | `models/` |
| Test metrics (MAE, RMSE, R²) | `results/metrics/` |
| Predictions | `results/predictions/` |
| Plots | `results/figures/` |
| Training comparison | `results/metrics/training_summary.json` |

## 8. Optional: Jupyter notebook

Place exploratory notebooks in `notebooks/` and ensure the project root is on the Python path:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..").resolve()))
from src.data_loader import load_raw_data
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `city_day.csv not found` | Run `download_data.py` or `generate_sample_data.py` |
| Kaggle authentication error | Check `~/.kaggle/kaggle.json` permissions |
| Out of memory during tuning | Run without `--tune` or use `--models linear_regression` |

For model details, see `docs/MODEL_DOCUMENTATION.md`.
