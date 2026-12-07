"""Unit tests for raw datasets, schema, valid ranges, target values, and splits."""

from pathlib import Path

import pandas as pd
import pytest

from src.generate_data import ID_COLUMN, INPUT_COLUMNS, TARGET_COLUMN
from src.preprocessing import DataValidationError, VALID_RANGES, validate_input_dataframe

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"


def test_raw_dataset_dimensions() -> None:
    v1 = pd.read_csv(RAW_DIR / "V1.csv")
    v2 = pd.read_csv(RAW_DIR / "V2.csv")
    assert v1.shape == (800, 10)
    assert v2.shape == (400, 10)


def test_required_columns_and_no_leakage_columns() -> None:
    expected_cols = [ID_COLUMN] + INPUT_COLUMNS + [TARGET_COLUMN]
    for name in ("V1.csv", "V2.csv"):
        df = pd.read_csv(RAW_DIR / name)
        assert list(df.columns) == expected_cols
        assert "risk" not in df.columns
        assert "noise" not in df.columns
        assert df[ID_COLUMN].is_unique


def test_valid_input_ranges_and_target_values() -> None:
    for name in ("V1.csv", "V2.csv"):
        df = pd.read_csv(RAW_DIR / name)
        validated = validate_input_dataframe(df, require_target=True, require_record_id=True)
        for col, (low, high) in VALID_RANGES.items():
            assert validated[col].between(low, high).all(), f"{col} out of range in {name}"
        assert set(validated[TARGET_COLUMN].unique()).issubset({0, 1})
        assert set(validated["heavy_rain_alert"].unique()).issubset({0, 1})

    # Verify V2 shifted monsoon conditions on a, b, c, g
    v2 = pd.read_csv(RAW_DIR / "V2.csv")
    assert v2["inlet_turbidity"].min() >= 1.0 + 0.25 * 99.0 - 1e-4
    assert v2["differential_pressure"].min() >= 0.1 + 0.25 * 1.9 - 1e-4
    assert v2["flow_rate"].min() >= 20.0 + 0.25 * 130.0 - 1e-4
    assert v2["chemical_dose_efficiency"].max() <= 40.0 + 0.75 * 60.0 + 1e-4


def test_split_sizes_and_no_overlap() -> None:
    v1_tr = pd.read_csv(PROC_DIR / "v1_train.csv")
    v1_va = pd.read_csv(PROC_DIR / "v1_val.csv")
    v1_te = pd.read_csv(PROC_DIR / "v1_test.csv")
    assert len(v1_tr) == 480 and len(v1_va) == 160 and len(v1_te) == 160
    assert len(set(v1_tr[ID_COLUMN]) & set(v1_va[ID_COLUMN])) == 0
    assert len(set(v1_tr[ID_COLUMN]) & set(v1_te[ID_COLUMN])) == 0
    assert len(set(v1_va[ID_COLUMN]) & set(v1_te[ID_COLUMN])) == 0

    v2_tr = pd.read_csv(PROC_DIR / "v2_train.csv")
    v2_va = pd.read_csv(PROC_DIR / "v2_val.csv")
    v2_te = pd.read_csv(PROC_DIR / "v2_test.csv")
    assert len(v2_tr) == 240 and len(v2_va) == 80 and len(v2_te) == 80


def test_validation_rejects_invalid_inputs() -> None:
    base_row = {
        "inlet_turbidity": 30.0,
        "differential_pressure": 0.9,
        "flow_rate": 80.0,
        "hours_since_backwash": 24,
        "filter_media_age": 12,
        "water_temperature": 25.0,
        "chemical_dose_efficiency": 80.0,
        "heavy_rain_alert": 0,
    }

    bad_turb = pd.DataFrame([{**base_row, "inlet_turbidity": -5.0}])
    with pytest.raises(DataValidationError):
        validate_input_dataframe(bad_turb)

    bad_chem = pd.DataFrame([{**base_row, "chemical_dose_efficiency": 110.0}])
    with pytest.raises(DataValidationError):
        validate_input_dataframe(bad_chem)

    bad_rain = pd.DataFrame([{**base_row, "heavy_rain_alert": 2}])
    with pytest.raises(DataValidationError):
        validate_input_dataframe(bad_rain)

    missing_col = pd.DataFrame([{k: v for k, v in base_row.items() if k != "flow_rate"}])
    with pytest.raises(DataValidationError):
        validate_input_dataframe(missing_col)
