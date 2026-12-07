"""Unit tests for frozen model loading, predictions, and batch predict.py."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from predict import run_batch_prediction
from src.feature_engineering import ORIGINAL_FEATURES
from src.preprocessing import DataValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def test_models_load_and_predict_valid_records() -> None:
    best_model = joblib.load(MODELS_DIR / "best_model.pkl")
    baseline_model = joblib.load(MODELS_DIR / "baseline_model.pkl")

    sample = pd.DataFrame(
        [
            {
                "inlet_turbidity": 12.0,
                "differential_pressure": 0.35,
                "flow_rate": 45.0,
                "hours_since_backwash": 6,
                "filter_media_age": 4,
                "water_temperature": 21.0,
                "chemical_dose_efficiency": 92.0,
                "heavy_rain_alert": 0,
            },
            {
                "inlet_turbidity": 92.0,
                "differential_pressure": 1.85,
                "flow_rate": 140.0,
                "hours_since_backwash": 64,
                "filter_media_age": 32,
                "water_temperature": 33.0,
                "chemical_dose_efficiency": 45.0,
                "heavy_rain_alert": 1,
            },
        ],
        columns=ORIGINAL_FEATURES,
    )

    best_preds = best_model.predict(sample)
    base_preds = baseline_model.predict(sample)
    assert set(best_preds.tolist()).issubset({0, 1})
    assert set(base_preds.tolist()).issubset({0, 1})
    assert best_preds.tolist() == [0, 1]


def test_batch_predict_script_valid_and_invalid(tmp_path: Path) -> None:
    valid_csv = tmp_path / "unseen_valid.csv"
    out_csv = tmp_path / "predictions.csv"

    pd.DataFrame(
        [
            {
                "record_id": "UNSEEN_001",
                "inlet_turbidity": 15.5,
                "differential_pressure": 0.4,
                "flow_rate": 50.0,
                "hours_since_backwash": 8,
                "filter_media_age": 6,
                "water_temperature": 22.0,
                "chemical_dose_efficiency": 90.0,
                "heavy_rain_alert": 0,
            },
            {
                "record_id": "UNSEEN_002",
                "inlet_turbidity": 88.0,
                "differential_pressure": 1.75,
                "flow_rate": 135.0,
                "hours_since_backwash": 60,
                "filter_media_age": 30,
                "water_temperature": 32.0,
                "chemical_dose_efficiency": 48.0,
                "heavy_rain_alert": 1,
            },
        ]
    ).to_csv(valid_csv, index=False)

    preds_df = run_batch_prediction(valid_csv, out_csv)
    assert out_csv.exists()
    assert list(preds_df.columns) == ["record_id", "prediction"]
    assert len(preds_df) == 2
    assert set(preds_df["prediction"].tolist()).issubset({0, 1})

    # Missing column test
    missing_csv = tmp_path / "missing_col.csv"
    pd.DataFrame(
        [
            {
                "record_id": "BAD_001",
                "inlet_turbidity": 20.0,
                "differential_pressure": 0.5,
            }
        ]
    ).to_csv(missing_csv, index=False)

    with pytest.raises(DataValidationError):
        run_batch_prediction(missing_csv, tmp_path / "bad_out.csv")

    # Negative inlet_turbidity, chemical_dose_efficiency > 100, and invalid heavy_rain_alert
    invalid_values_csv = tmp_path / "invalid_values.csv"
    pd.DataFrame(
        [
            {
                "record_id": "BAD_002",
                "inlet_turbidity": -5.0,
                "differential_pressure": 0.5,
                "flow_rate": 60.0,
                "hours_since_backwash": 12,
                "filter_media_age": 6,
                "water_temperature": 22.0,
                "chemical_dose_efficiency": 110.0,
                "heavy_rain_alert": 2,
            }
        ]
    ).to_csv(invalid_values_csv, index=False)

    with pytest.raises(DataValidationError):
        run_batch_prediction(invalid_values_csv, tmp_path / "bad_vals_out.csv")
