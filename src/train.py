"""Model training, validation-only hyperparameter tuning, MLflow tracking, and model freezing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    COMBINED_FEATURES,
    FEATURE_SETS,
    FeatureEngineeringTransformer,
    ORIGINAL_FEATURES,
    load_features_for_split,
)
from src.generate_data import TARGET_COLUMN
from src.preprocessing import build_preprocessor

EXPERIMENT_NAME = "Early_Filter_Backwash_Prediction"
REGISTERED_MODEL_NAME = "EarlyBackwashClassifier"


def compute_classification_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute macro F1, macro precision, macro recall, accuracy, and confusion matrix counts."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_pos": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def build_model_pipeline(feature_set: str, estimator: Any) -> Pipeline:
    """Create a full end-to-end Pipeline with feature engineering, preprocessing, and estimator."""
    selected_cols = FEATURE_SETS[feature_set]
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineeringTransformer(feature_set=feature_set)),
            ("preprocessor", build_preprocessor(selected_cols)),
            ("classifier", estimator),
        ]
    )


def _get_tracking_uri(mlruns_dir: str | Path = "mlruns") -> str:
    """Return a Windows-safe MLflow tracking URI under mlruns/."""
    ml_path = Path(mlruns_dir).resolve()
    ml_path.mkdir(parents=True, exist_ok=True)
    db_path = ml_path / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def _candidate_specs() -> list[dict[str, Any]]:
    """Define model candidates across algorithms, feature combinations, and tuning grids."""
    candidates: list[dict[str, Any]] = []

    # Phase 1: Baseline & default algorithm comparison across all 3 feature sets
    for feature_set in ("original", "engineered", "combined"):
        candidates.append(
            {
                "model_name": "LogisticRegression",
                "stage": "comparison",
                "feature_set": feature_set,
                "params": {"C": 1.0, "max_iter": 1000, "random_state": 42},
                "estimator_fn": lambda p: LogisticRegression(**p),
            }
        )
        candidates.append(
            {
                "model_name": "RandomForestClassifier",
                "stage": "comparison",
                "feature_set": feature_set,
                "params": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "random_state": 42},
                "estimator_fn": lambda p: RandomForestClassifier(**p),
            }
        )
        candidates.append(
            {
                "model_name": "GradientBoostingClassifier",
                "stage": "comparison",
                "feature_set": feature_set,
                "params": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3, "random_state": 42},
                "estimator_fn": lambda p: GradientBoostingClassifier(**p),
            }
        )

    # Phase 2: Hyperparameter tuning using validation set only
    lr_grid = [
        {"C": 0.1, "max_iter": 1000, "random_state": 42},
        {"C": 0.5, "max_iter": 1000, "random_state": 42},
        {"C": 5.0, "max_iter": 1000, "random_state": 42},
    ]
    for params in lr_grid:
        candidates.append(
            {
                "model_name": "LogisticRegression",
                "stage": "tuned",
                "feature_set": "combined",
                "params": params,
                "estimator_fn": lambda p: LogisticRegression(**p),
            }
        )

    rf_grid = [
        {"n_estimators": 150, "max_depth": 5, "min_samples_leaf": 3, "random_state": 42},
        {"n_estimators": 250, "max_depth": 8, "min_samples_leaf": 2, "random_state": 42},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 4, "random_state": 42},
        {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 2, "random_state": 42},
    ]
    for feature_set in ("original", "combined"):
        for params in rf_grid:
            candidates.append(
                {
                    "model_name": "RandomForestClassifier",
                    "stage": "tuned",
                    "feature_set": feature_set,
                    "params": params,
                    "estimator_fn": lambda p: RandomForestClassifier(**p),
                }
            )

    gb_grid = [
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "subsample": 0.9, "random_state": 42},
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.9, "random_state": 42},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2, "subsample": 0.85, "random_state": 42},
        {"n_estimators": 120, "learning_rate": 0.08, "max_depth": 2, "subsample": 1.0, "random_state": 42},
    ]
    for feature_set in ("original", "combined"):
        for params in gb_grid:
            candidates.append(
                {
                    "model_name": "GradientBoostingClassifier",
                    "stage": "tuned",
                    "feature_set": feature_set,
                    "params": params,
                    "estimator_fn": lambda p: GradientBoostingClassifier(**p),
                }
            )

    return candidates


def verify_feature_store_consistency(
    train_df: pd.DataFrame,
    feature_store_dir: str | Path = "feature_store",
) -> None:
    """Verify FeatureEngineeringTransformer output matches persisted feature store values."""
    fs_df = load_features_for_split(train_df, feature_store_dir=feature_store_dir)
    transformer = FeatureEngineeringTransformer(feature_set="combined")
    computed = transformer.fit_transform(train_df[ORIGINAL_FEATURES])
    if not np.allclose(fs_df[COMBINED_FEATURES].to_numpy(), computed[COMBINED_FEATURES].to_numpy(), atol=1e-9):
        raise AssertionError("Mismatch between persisted feature store and FeatureEngineeringTransformer.")


def train_and_select_models(
    processed_dir: str | Path = "data/processed",
    feature_store_dir: str | Path = "feature_store",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    mlruns_dir: str | Path = "mlruns",
) -> dict[str, Any]:
    """Train candidates, track in MLflow, select best by validation Macro F1, and freeze artifacts."""
    proc_path = Path(processed_dir)
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    pooled_train = pd.read_csv(proc_path / "pooled_train.csv")
    pooled_val = pd.read_csv(proc_path / "pooled_val.csv")
    v1_train = pd.read_csv(proc_path / "v1_train.csv")
    v1_val = pd.read_csv(proc_path / "v1_val.csv")

    verify_feature_store_consistency(pooled_train, feature_store_dir=feature_store_dir)

    tracking_uri = _get_tracking_uri(mlruns_dir)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train = pooled_train[ORIGINAL_FEATURES]
    y_train = pooled_train[TARGET_COLUMN].to_numpy()
    X_val = pooled_val[ORIGINAL_FEATURES]
    y_val = pooled_val[TARGET_COLUMN].to_numpy()

    records: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_pipeline: Pipeline | None = None
    baseline_pipeline: Pipeline | None = None

    # Log V1-only baseline run for dataset_version comparison in MLflow
    with mlflow.start_run(run_name="V1_LogisticRegression_original") as run:
        v1_pipe = build_model_pipeline(
            "original",
            LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        )
        v1_pipe.fit(v1_train[ORIGINAL_FEATURES], v1_train[TARGET_COLUMN].to_numpy())
        v1_tr_m = compute_classification_metrics(
            v1_train[TARGET_COLUMN].to_numpy(),
            v1_pipe.predict(v1_train[ORIGINAL_FEATURES]),
        )
        v1_va_m = compute_classification_metrics(
            v1_val[TARGET_COLUMN].to_numpy(),
            v1_pipe.predict(v1_val[ORIGINAL_FEATURES]),
        )
        mlflow.log_params(
            {
                "dataset_version": "V1",
                "model_name": "LogisticRegression",
                "feature_combination": "original",
                "stage": "v1_reference",
                "C": 1.0,
                "max_iter": 1000,
                "random_state": 42,
            }
        )
        mlflow.log_metrics(
            {
                "train_macro_f1": v1_tr_m["macro_f1"],
                "train_precision": v1_tr_m["precision"],
                "train_recall": v1_tr_m["recall"],
                "train_accuracy": v1_tr_m["accuracy"],
                "val_macro_f1": v1_va_m["macro_f1"],
                "val_precision": v1_va_m["precision"],
                "val_recall": v1_va_m["recall"],
                "val_accuracy": v1_va_m["accuracy"],
            }
        )
        records.append(
            {
                "run_id": run.info.run_id,
                "dataset_version": "V1",
                "model_name": "LogisticRegression",
                "stage": "v1_reference",
                "feature_set": "original",
                "hyperparameters": json.dumps({"C": 1.0, "max_iter": 1000}),
                "train_macro_f1": v1_tr_m["macro_f1"],
                "train_accuracy": v1_tr_m["accuracy"],
                "val_macro_f1": v1_va_m["macro_f1"],
                "val_precision": v1_va_m["precision"],
                "val_recall": v1_va_m["recall"],
                "val_accuracy": v1_va_m["accuracy"],
                "val_tn": v1_va_m["tn"],
                "val_fp": v1_va_m["fp"],
                "val_fn": v1_va_m["fn"],
                "val_tp": v1_va_m["tp"],
            }
        )

    # Evaluate all candidate models on Pooled (V1+V2) train/val
    for idx, spec in enumerate(_candidate_specs(), start=1):
        model_name = spec["model_name"]
        stage = spec["stage"]
        feature_set = spec["feature_set"]
        params = spec["params"]
        estimator = spec["estimator_fn"](params)

        pipeline = build_model_pipeline(feature_set=feature_set, estimator=estimator)
        pipeline.fit(X_train, y_train)

        train_preds = pipeline.predict(X_train)
        val_preds = pipeline.predict(X_val)

        tr_m = compute_classification_metrics(y_train, train_preds)
        va_m = compute_classification_metrics(y_val, val_preds)

        run_name = f"Pooled_{model_name}_{feature_set}_{stage}_{idx}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "dataset_version": "V1+V2",
                    "model_name": model_name,
                    "feature_combination": feature_set,
                    "stage": stage,
                    **params,
                }
            )
            mlflow.log_metrics(
                {
                    "train_macro_f1": tr_m["macro_f1"],
                    "train_precision": tr_m["precision"],
                    "train_recall": tr_m["recall"],
                    "train_accuracy": tr_m["accuracy"],
                    "val_macro_f1": va_m["macro_f1"],
                    "val_precision": va_m["precision"],
                    "val_recall": va_m["recall"],
                    "val_accuracy": va_m["accuracy"],
                }
            )

            row = {
                "run_id": run.info.run_id,
                "dataset_version": "V1+V2",
                "model_name": model_name,
                "stage": stage,
                "feature_set": feature_set,
                "hyperparameters": json.dumps(params),
                "train_macro_f1": tr_m["macro_f1"],
                "train_accuracy": tr_m["accuracy"],
                "val_macro_f1": va_m["macro_f1"],
                "val_precision": va_m["precision"],
                "val_recall": va_m["recall"],
                "val_accuracy": va_m["accuracy"],
                "val_tn": va_m["tn"],
                "val_fp": va_m["fp"],
                "val_fn": va_m["fn"],
                "val_tp": va_m["tp"],
            }
            records.append(row)

            if model_name == "LogisticRegression" and feature_set == "original" and stage == "comparison":
                baseline_pipeline = pipeline
                sig = infer_signature(X_train.astype(float), baseline_pipeline.predict(X_train))
                mlflow.sklearn.log_model(
                    sk_model=baseline_pipeline,
                    name="baseline_model",
                    signature=sig,
                    skops_trusted_types=[
                        "numpy.dtype",
                        "src.feature_engineering.FeatureEngineeringTransformer",
                    ],
                )

            if best_record is None or va_m["macro_f1"] > best_record["val_macro_f1"]:
                best_record = row
                best_pipeline = pipeline

    assert best_record is not None and best_pipeline is not None and baseline_pipeline is not None

    # Log and register the selected final model in MLflow Model Registry
    with mlflow.start_run(run_name=f"BEST_{best_record['model_name']}_{best_record['feature_set']}") as best_run:
        mlflow.log_params(
            {
                "dataset_version": best_record["dataset_version"],
                "model_name": best_record["model_name"],
                "feature_combination": best_record["feature_set"],
                "stage": f"selected_{best_record['stage']}",
                "hyperparameters": best_record["hyperparameters"],
                "selection_criterion": "val_macro_f1",
            }
        )
        mlflow.log_metrics(
            {
                "train_macro_f1": best_record["train_macro_f1"],
                "train_accuracy": best_record["train_accuracy"],
                "val_macro_f1": best_record["val_macro_f1"],
                "val_precision": best_record["val_precision"],
                "val_recall": best_record["val_recall"],
                "val_accuracy": best_record["val_accuracy"],
            }
        )
        signature = infer_signature(X_train.astype(float), best_pipeline.predict(X_train))
        model_info = mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="best_model",
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
                "src.feature_engineering.FeatureEngineeringTransformer",
            ],
        )
        best_run_id = best_run.info.run_id

    # Save frozen model pipelines
    best_model_path = models_path / "best_model.pkl"
    baseline_model_path = models_path / "baseline_model.pkl"
    joblib.dump(best_pipeline, best_model_path)
    joblib.dump(baseline_pipeline, baseline_model_path)

    # Save model comparison table sorted by validation Macro F1 descending
    comp_df = pd.DataFrame(records).sort_values(
        by=["val_macro_f1", "val_accuracy"],
        ascending=[False, False],
    )
    comp_df.to_csv(reports_path / "model_comparison.csv", index=False)

    # Export MLflow evidence
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["metrics.val_macro_f1 DESC"])
    mlflow_runs_df = pd.DataFrame(
        [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                **r.data.params,
                **r.data.metrics,
            }
            for r in runs
        ]
    )
    mlflow_runs_df.to_csv(reports_path / "mlflow_runs_evidence.csv", index=False)

    reg_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    registry_evidence = {
        "tracking_uri": tracking_uri,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": exp.experiment_id,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "best_run_id": best_run_id,
        "logged_model_uri": model_info.model_uri,
        "versions": [
            {
                "version": v.version,
                "run_id": v.run_id,
                "status": v.status,
                "source": v.source,
            }
            for v in reg_versions
        ],
    }
    (reports_path / "mlflow_registry_evidence.json").write_text(
        json.dumps(registry_evidence, indent=2),
        encoding="utf-8",
    )

    model_metadata = {
        "best_model": best_record,
        "best_run_id": best_run_id,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_version": registry_evidence["versions"][-1]["version"] if registry_evidence["versions"] else "1",
        "best_model_path": str(best_model_path.as_posix()),
        "baseline_model_path": str(baseline_model_path.as_posix()),
        "total_mlflow_runs": len(mlflow_runs_df),
    }
    (models_path / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2),
        encoding="utf-8",
    )
    return model_metadata


if __name__ == "__main__":
    result = train_and_select_models()
    print(json.dumps(result, indent=2))
