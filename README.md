# CMLP021 – AQI Prediction

Machine learning pipeline to predict **Air Quality Index (AQI)** from environmental and pollution-related parameters using the [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) dataset (2015–2020).

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py    # or: python scripts/generate_sample_data.py
python main.py
```

**Detailed instructions:** see [HOW_TO_RUN.md](HOW_TO_RUN.md).

## Project objective

Develop regression models that forecast AQI from pollutant readings (PM2.5, PM10, NO₂, etc.) to support environmental monitoring and air quality awareness.

## Technologies

- Python, Pandas, NumPy  
- Scikit-learn, XGBoost  
- Matplotlib, Seaborn  

## Project structure

```text
aqi-prediction-ml/
├── data/                    # Kaggle dataset (city_day.csv)
├── docs/                    # Model and evaluation documentation
├── models/                  # Saved model checkpoints and scaler
├── notebooks/               # Optional Jupyter notebooks
├── results/
│   ├── figures/             # EDA and evaluation plots
│   ├── metrics/             # JSON metrics and reports
│   └── predictions/         # Test-set prediction CSVs
├── scripts/
│   ├── download_data.py     # Download from Kaggle
│   └── generate_sample_data.py
├── src/
│   ├── config.py            # Paths and constants
│   ├── data_loader.py       # Load dataset from data/
│   ├── preprocessing.py     # Cleaning, features, splits
│   ├── models.py            # Model definitions
│   ├── train.py             # Training and tuning
│   ├── evaluate.py          # MAE, RMSE, R² evaluation
│   └── visualize.py         # EDA and result plots
├── main.py                  # Main execution entry point
├── requirements.txt
├── HOW_TO_RUN.md
└── README.md
```

## Pipeline overview

| Stage | Module | Deliverable |
|-------|--------|-------------|
| Setup | `scripts/download_data.py` | Raw CSV in `data/` |
| Preprocessing | `src/preprocessing.py` | Train/val/test splits, scaled features |
| EDA | `src/visualize.py` | Plots in `results/figures/` |
| Training | `src/train.py` | Models in `models/` |
| Evaluation | `src/evaluate.py` | MAE, RMSE, R² in `results/metrics/` |

## Models

- Linear Regression (baseline)  
- Random Forest Regressor  
- XGBoost Regressor  

The best model is selected by validation RMSE and evaluated on the held-out test set.

## Milestones (course alignment)

1. **Setup** — Repository structure, `data/` folder, dependencies  
2. **Preprocessing & EDA** — Missing values, normalization, feature engineering, visualizations  
3. **Training** — Multi-model training, optional hyperparameter tuning  
4. **Evaluation** — MAE, RMSE, R², predicted vs actual plots, documentation  

## Documentation

- [HOW_TO_RUN.md](HOW_TO_RUN.md) — Setup and execution guide  
- [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md) — Features, models, limitations  

## Future improvements

- Real-time sensor integration  
- Weather features and time-series models (LSTM)  
- Deployment as a monitoring API or dashboard  
