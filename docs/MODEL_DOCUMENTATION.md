# Model Documentation — AQI Prediction

## Problem

Predict **Air Quality Index (AQI)** from pollutant concentrations and temporal/city context using daily city-level records from India (2015–2020).

## Target

- **Target variable:** `AQI` (continuous regression)
- **Excluded from features:** `AQI_Bucket` (derived label), raw `Date`, `City` (encoded as one-hot)

## Features

1. **Pollutants:** PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene  
2. **Engineered:** `pm_ratio`, `no2_nox_ratio`, `pollutant_mean`, `pollutant_std`  
3. **Temporal:** year, month, day_of_week, day_of_year  
4. **Location:** one-hot encoded city columns  

Missing pollutant values are imputed with column medians. Features are standardized with `StandardScaler` fit on the training set.

## Models

| Model | Description |
|-------|-------------|
| `linear_regression` | Baseline linear model |
| `random_forest` | Ensemble of decision trees (200 estimators) |
| `xgboost` | Gradient boosted trees (300 estimators) |

The pipeline trains all three models, selects the best by **validation RMSE**, and reports **test-set MAE, RMSE, and R²**.

## Hyperparameter tuning

Pass `--tune` to `main.py` to run `GridSearchCV` for Random Forest and XGBoost (slower; improves accuracy).

## Outputs

- **models/** — `{model_name}_aqi_model.joblib`, `feature_scaler.joblib`
- **results/metrics/** — JSON metrics and training summary
- **results/predictions/** — test-set prediction CSVs
- **results/figures/** — EDA and evaluation plots

## Limitations

- Daily city aggregates may hide intra-day spikes.
- Missing data imputation introduces bias in sparse regions.
- Model performance varies by city and season; see residual plots in `results/figures/`.
