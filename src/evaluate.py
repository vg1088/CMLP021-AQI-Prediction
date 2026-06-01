"""Model evaluation metrics and prediction export."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import METRICS_DIR, MODELS_DIR, PREDICTIONS_DIR, TARGET_COLUMN


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² for regression."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def load_model(model_name: str):
    """Load a trained model checkpoint from the models folder."""
    path = MODELS_DIR / f"{model_name}_aqi_model.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}. Run training first.")
    return joblib.load(path)


def evaluate_model(
    model_name: str,
    splits: dict,
) -> dict:
    """Evaluate a trained model on the test set."""
    model = load_model(model_name)
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test.values, y_pred)

    predictions = pd.DataFrame(
        {
            "actual_aqi": y_test.values,
            "predicted_aqi": y_pred,
            "residual": y_test.values - y_pred,
        },
        index=y_test.index,
    )
    return {
        "model_name": model_name,
        "metrics": metrics,
        "predictions": predictions,
    }


def save_evaluation_results(
    eval_result: dict,
    metrics_dir: Path = METRICS_DIR,
    predictions_dir: Path = PREDICTIONS_DIR,
) -> None:
    """Persist test metrics and prediction CSV."""
    name = eval_result["model_name"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = metrics_dir / f"{name}_test_metrics.json"
    metrics_path.write_text(json.dumps(eval_result["metrics"], indent=2))

    pred_path = predictions_dir / f"{name}_test_predictions.csv"
    eval_result["predictions"].to_csv(pred_path, index=True)


def evaluate_all_trained_models(
    splits: dict,
    model_names: list[str],
) -> dict[str, dict]:
    """Evaluate each model that has a saved checkpoint."""
    results = {}
    for name in model_names:
        model_path = MODELS_DIR / f"{name}_aqi_model.joblib"
        if model_path.is_file():
            eval_result = evaluate_model(name, splits)
            save_evaluation_results(eval_result)
            results[name] = eval_result["metrics"]
    return results
