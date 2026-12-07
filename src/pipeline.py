"""Prefect workflow automation for Early Filter Backwash Requirement Prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
os.environ.setdefault("PREFECT_HOME", str(Path(__file__).resolve().parent.parent / ".prefect"))

from prefect import flow, get_run_logger, task

from src.evaluate import evaluate_locked_tests
from src.feature_engineering import build_feature_store
from src.generate_data import generate_all_datasets
from src.preprocessing import create_and_save_splits
from src.train import train_and_select_models


@task(name="1-dataset-validation", retries=1)
def validate_datasets_task(
    v1_path: str = "data/raw/V1.csv",
    v2_path: str = "data/raw/V2.csv",
) -> dict[str, str]:
    """Ensure raw V1 and V2 datasets exist (generate if absent) and validate paths."""
    logger = get_run_logger()
    p1, p2 = Path(v1_path), Path(v2_path)
    if not p1.exists() or not p2.exists():
        logger.info("Raw datasets not found; generating V1 and V2 datasets.")
        generate_all_datasets(p1.parent)
    logger.info("Validated raw datasets: %s, %s", p1, p2)
    return {"v1_path": str(p1), "v2_path": str(p2)}


@task(name="2-data-preprocessing")
def preprocess_and_split_task(paths: dict[str, str]) -> dict[str, Any]:
    """Validate schemas/ranges and produce stratified 60/20/20 splits."""
    logger = get_run_logger()
    summary = create_and_save_splits(
        v1_path=paths["v1_path"],
        v2_path=paths["v2_path"],
        output_dir="data/processed",
    )
    logger.info("Created stratified 60/20/20 splits: %s", list(summary["splits"].keys()))
    return summary


@task(name="3-feature-engineering")
def feature_engineering_task(paths: dict[str, str]) -> dict[str, Any]:
    """Build and persist versioned local feature store tables."""
    logger = get_run_logger()
    fs_summary = build_feature_store(
        v1_path=paths["v1_path"],
        v2_path=paths["v2_path"],
        feature_store_dir="feature_store",
    )
    logger.info("Feature store updated for versions: %s", list(fs_summary["versions"].keys()))
    return fs_summary


@task(name="4-model-training")
def model_training_task(
    split_summary: dict[str, Any],
    fs_summary: dict[str, Any],
) -> dict[str, Any]:
    """Train candidates, track in MLflow, and select best model on validation Macro F1."""
    logger = get_run_logger()
    _ = (split_summary, fs_summary)
    metadata = train_and_select_models()
    logger.info(
        "Selected model: %s (%s), val_macro_f1=%.4f",
        metadata["best_model"]["model_name"],
        metadata["best_model"]["feature_set"],
        metadata["best_model"]["val_macro_f1"],
    )
    return metadata


@task(name="5-model-evaluation")
def model_evaluation_task(model_metadata: dict[str, Any]) -> dict[str, Any]:
    """Evaluate frozen best and baseline models on locked V1, V2, and Pooled test sets."""
    logger = get_run_logger()
    _ = model_metadata
    results_df = evaluate_locked_tests()
    logger.info("Completed locked test evaluation across %d rows.", len(results_df))
    return {"test_rows": len(results_df), "results_path": "reports/test_results.csv"}


@task(name="6-model-saving-verification")
def verify_saved_models_task(
    model_metadata: dict[str, Any],
    eval_summary: dict[str, Any],
) -> dict[str, Any]:
    """Verify frozen model artifacts and reports exist on disk."""
    logger = get_run_logger()
    best_path = Path(model_metadata["best_model_path"])
    base_path = Path(model_metadata["baseline_model_path"])
    if not best_path.exists() or not base_path.exists():
        raise FileNotFoundError("Expected frozen model artifacts were not saved.")

    summary = {
        "best_model_path": str(best_path),
        "baseline_model_path": str(base_path),
        "registered_model_name": model_metadata["registered_model_name"],
        "registered_version": model_metadata["registered_version"],
        "eval_results_path": eval_summary["results_path"],
    }
    logger.info("Verified frozen artifacts: %s", json.dumps(summary))
    return summary


@flow(name="early-filter-backwash-mlops-pipeline")
def mlops_pipeline(
    v1_path: str = "data/raw/V1.csv",
    v2_path: str = "data/raw/V2.csv",
) -> dict[str, Any]:
    """End-to-end Prefect MLOps pipeline for Early Filter Backwash Prediction."""
    paths = validate_datasets_task(v1_path=v1_path, v2_path=v2_path)
    split_summary = preprocess_and_split_task(paths)
    fs_summary = feature_engineering_task(paths)
    model_metadata = model_training_task(split_summary, fs_summary)
    eval_summary = model_evaluation_task(model_metadata)
    final_summary = verify_saved_models_task(model_metadata, eval_summary)
    return final_summary


if __name__ == "__main__":
    output = mlops_pipeline()
    print(json.dumps(output, indent=2))
