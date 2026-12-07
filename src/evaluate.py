"""Final locked-test evaluation and visualization generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_engineering import ORIGINAL_FEATURES
from src.generate_data import TARGET_COLUMN
from src.train import compute_classification_metrics


def _save_confusion_matrix_plot(
    cm_counts: tuple[int, int, int, int],
    title: str,
    out_path: Path,
) -> None:
    """Render and save a clean 2x2 confusion matrix PNG."""
    tn, fp, fn, tp = cm_counts
    matrix = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=180)
    im = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["0: Continue", "1: Backwash"]
    ax.set_xticks([0, 1], labels=labels, fontsize=9)
    ax.set_yticks([0, 1], labels=labels, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_locked_tests(
    processed_dir: str | Path = "data/processed",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
) -> pd.DataFrame:
    """Evaluate frozen best_model and baseline_model on V1, V2, and Pooled locked test sets."""
    proc_path = Path(processed_dir)
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    cm_dir = reports_path / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    best_model = joblib.load(models_path / "best_model.pkl")
    baseline_model = joblib.load(models_path / "baseline_model.pkl")

    meta_path = models_path / "model_metadata.json"
    best_label = "Best Model"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        best_info = meta.get("best_model", {})
        best_label = f"{best_info.get('model_name', 'BestModel')} ({best_info.get('feature_set', 'combined')})"

    models_to_eval = [
        ("LogisticRegression_Baseline", "LogisticRegression (original)", baseline_model),
        ("Frozen_Best_Model", best_label, best_model),
    ]

    test_sets = [
        ("V1_Test", proc_path / "v1_test.csv"),
        ("V2_Test", proc_path / "v2_test.csv"),
        ("Pooled_Test", proc_path / "pooled_test.csv"),
    ]

    rows: list[dict[str, Any]] = []
    for test_name, csv_path in test_sets:
        df = pd.read_csv(csv_path)
        X_test = df[ORIGINAL_FEATURES]
        y_test = df[TARGET_COLUMN].to_numpy()

        for model_key, display_name, pipeline in models_to_eval:
            preds = pipeline.predict(X_test)
            metrics = compute_classification_metrics(y_test, preds)
            row = {
                "test_set": test_name,
                "n_samples": int(len(df)),
                "model_key": model_key,
                "model_description": display_name,
                **metrics,
            }
            rows.append(row)

            plot_file = cm_dir / f"{model_key.lower()}_{test_name.lower()}.png"
            _save_confusion_matrix_plot(
                (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]),
                title=f"{display_name}\n{test_name} (Macro F1 = {metrics['macro_f1']:.4f})",
                out_path=plot_file,
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(reports_path / "test_results.csv", index=False)
    return results_df


if __name__ == "__main__":
    df_res = evaluate_locked_tests()
    print(df_res.to_string(index=False))
