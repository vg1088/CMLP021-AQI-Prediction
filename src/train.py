"""Model training and hyperparameter tuning."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor

from src.config import MODEL_NAMES, MODELS_DIR, RANDOM_STATE
from src.models import get_model


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_single_model(
    model_name: str,
    splits: dict,
    tune: bool = False,
) -> tuple[object, dict]:
    """Train one model and return fitted estimator plus validation metrics."""
    model = get_model(model_name)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    if tune and model_name == "random_forest":
        search = GridSearchCV(
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            param_grid={
                "n_estimators": [100, 200],
                "max_depth": [12, 20, None],
                "min_samples_leaf": [1, 2, 4],
            },
            scoring="neg_root_mean_squared_error",
            cv=3,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
    elif tune and model_name == "xgboost":
        search = GridSearchCV(
            XGBRegressor(
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                n_jobs=-1,
            ),
            param_grid={
                "n_estimators": [200, 300],
                "max_depth": [6, 8, 10],
                "learning_rate": [0.03, 0.05, 0.1],
            },
            scoring="neg_root_mean_squared_error",
            cv=3,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
    else:
        model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    metrics = _regression_metrics(y_val.values, val_pred)
    if tune and hasattr(model, "get_params"):
        metrics["best_params"] = getattr(model, "get_params", lambda: {})()
    return model, metrics


def train_all_models(
    splits: dict,
    tune: bool = False,
    model_names: tuple[str, ...] | None = None,
) -> dict[str, dict]:
    """Train all configured models and save checkpoints."""
    names = model_names or MODEL_NAMES
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name in names:
        model, val_metrics = train_single_model(name, splits, tune=tune)
        model_path = MODELS_DIR / f"{name}_aqi_model.joblib"
        joblib.dump(model, model_path)
        results[name] = {
            "validation_metrics": val_metrics,
            "model_path": str(model_path),
        }

    return results


def select_best_model(training_results: dict[str, dict]) -> str:
    """Pick model with lowest validation RMSE."""
    return min(
        training_results,
        key=lambda n: training_results[n]["validation_metrics"]["rmse"],
    )


def save_training_summary(
    training_results: dict[str, dict],
    best_model: str,
    output_path: Path,
) -> None:
    """Write training comparison to JSON."""
    summary = {
        "best_model": best_model,
        "models": {
            name: info["validation_metrics"] for name, info in training_results.items()
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))

