#!/usr/bin/env python3
"""
AQI Prediction — main entry point.

Runs preprocessing, EDA visualizations, model training, and evaluation.
"""
from __future__ import annotations

import argparse
import json
import joblib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, MODEL_NAMES, RESULTS_DIR
from src.evaluate import evaluate_all_trained_models, evaluate_model
from src.preprocessing import preprocess_pipeline, save_preprocessing_metadata
from src.train import (
    save_training_summary,
    select_best_model,
    train_all_models,
)
from src.visualize import generate_eda_plots, generate_evaluation_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate AQI prediction models."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to city_day.csv (default: data/city_day.csv)",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip exploratory data analysis plots",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning for Random Forest and XGBoost",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_NAMES),
        default=list(MODEL_NAMES),
        help="Models to train (default: all)",
    )
    parser.add_argument(
        "--step",
        choices=("all", "preprocess", "train", "evaluate"),
        default="all",
        help="Pipeline step to run",
    )
    return parser.parse_args()


def run_preprocess(data_path: Path | None) -> dict:
    print("=== Preprocessing ===")
    metadata = preprocess_pipeline(data_path=data_path)
    meta_path = RESULTS_DIR / "metrics" / "preprocessing_metadata.json"
    save_preprocessing_metadata(metadata, meta_path)
    print(f"Raw shape: {metadata['raw_shape']}")
    print(f"Processed rows: {metadata['processed_rows']}")
    print(f"Features: {len(metadata['feature_columns'])}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(metadata["scaler"], MODELS_DIR / "feature_scaler.joblib")
    return metadata


def run_train(splits: dict, tune: bool, model_names: list[str]) -> str:
    print("=== Training ===")
    training_results = train_all_models(
        splits["splits"] if "splits" in splits else splits,
        tune=tune,
        model_names=tuple(model_names),
    )
    best = select_best_model(training_results)
    summary_path = RESULTS_DIR / "metrics" / "training_summary.json"
    save_training_summary(training_results, best, summary_path)
    print(f"Best model (validation RMSE): {best}")
    for name, info in training_results.items():
        m = info["validation_metrics"]
        print(f"  {name}: MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}, R²={m['r2']:.4f}")
    return best


def run_evaluate(splits: dict, best_model: str | None) -> None:
    print("=== Evaluation (test set) ===")
    split_data = splits["splits"] if isinstance(splits.get("splits"), dict) else splits
    model_names = [p.stem.replace("_aqi_model", "") for p in MODELS_DIR.glob("*_aqi_model.joblib")]
    if not model_names:
        model_names = list(MODEL_NAMES)

    test_metrics = evaluate_all_trained_models(split_data, model_names)
    summary = {"test_metrics": test_metrics}
    if best_model:
        summary["best_model"] = best_model
        eval_result = evaluate_model(best_model, split_data)
        generate_evaluation_plots(eval_result["predictions"], best_model)
        print(f"\nBest model ({best_model}) test metrics:")
        for k, v in eval_result["metrics"].items():
            print(f"  {k}: {v:.4f}")

    report_path = RESULTS_DIR / "metrics" / "evaluation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved under: {RESULTS_DIR}")


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = None
    best_model = None

    if args.step in ("all", "preprocess"):
        metadata = run_preprocess(args.data_path)
        if not args.skip_eda:
            print("=== Exploratory analysis plots ===")
            paths = generate_eda_plots(args.data_path)
            for p in paths:
                print(f"  Saved: {p}")

    if args.step in ("all", "train", "evaluate"):
        if metadata is None:
            metadata = preprocess_pipeline(data_path=args.data_path, save_processed=False)

    if args.step in ("all", "train"):
        best_model = run_train(metadata, args.tune, args.models)

    if args.step in ("all", "evaluate"):
        if best_model is None:
            training_summary = RESULTS_DIR / "metrics" / "training_summary.json"
            if training_summary.is_file():
                data = json.loads(training_summary.read_text())
                best_model = data.get("best_model")
        run_evaluate(metadata, best_model)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
