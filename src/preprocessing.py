"""Data validation, stratified splitting, and Scikit-learn preprocessing utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.generate_data import ID_COLUMN, INPUT_COLUMNS, TARGET_COLUMN

VALID_RANGES: dict[str, tuple[float, float]] = {
    "inlet_turbidity": (1.0, 100.0),
    "differential_pressure": (0.1, 2.0),
    "flow_rate": (20.0, 150.0),
    "hours_since_backwash": (1.0, 72.0),
    "filter_media_age": (1.0, 36.0),
    "water_temperature": (15.0, 38.0),
    "chemical_dose_efficiency": (40.0, 100.0),
}

SPLIT_RANDOM_STATE = 21


class DataValidationError(ValueError):
    """Raised when input data fails schema or physical range validation."""


def validate_input_dataframe(
    df: pd.DataFrame,
    require_target: bool = False,
    require_record_id: bool = False,
) -> pd.DataFrame:
    """Validate required columns, missing values, and physical bounds."""
    if df is None or df.empty:
        raise DataValidationError("Input dataset is empty.")

    required_cols = list(INPUT_COLUMNS)
    if require_target:
        required_cols.append(TARGET_COLUMN)
    if require_record_id:
        required_cols.append(ID_COLUMN)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required column(s): {missing_cols}")

    if df[required_cols].isna().any().any():
        null_cols = df[required_cols].columns[df[required_cols].isna().any()].tolist()
        raise DataValidationError(f"Null/missing values found in column(s): {null_cols}")

    for col, (low, high) in VALID_RANGES.items():
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.isna().any():
            raise DataValidationError(f"Non-numeric values found in '{col}'.")
        if (numeric_series < low).any() or (numeric_series > high).any():
            bad_min = float(numeric_series.min())
            bad_max = float(numeric_series.max())
            raise DataValidationError(
                f"Column '{col}' out of valid range [{low}, {high}] "
                f"(observed min={bad_min}, max={bad_max})."
            )

    rain_vals = pd.to_numeric(df["heavy_rain_alert"], errors="coerce")
    if rain_vals.isna().any() or not rain_vals.isin([0, 1]).all():
        raise DataValidationError("Column 'heavy_rain_alert' must contain only binary values 0 or 1.")

    if require_target:
        target_vals = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        if target_vals.isna().any() or not target_vals.isin([0, 1]).all():
            raise DataValidationError(
                f"Target column '{TARGET_COLUMN}' must contain only binary values 0 or 1."
            )

    return df.copy()


def split_dataset_60_20_20(
    df: pd.DataFrame,
    random_state: int = SPLIT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset into 60% train, 20% validation, and 20% locked test with stratification."""
    stratify_full = df[TARGET_COLUMN] if df[TARGET_COLUMN].nunique() > 1 else None
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=random_state,
        stratify=stratify_full,
    )

    stratify_temp = temp_df[TARGET_COLUMN] if temp_df[TARGET_COLUMN].nunique() > 1 else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=stratify_temp,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def create_and_save_splits(
    v1_path: str | Path = "data/raw/V1.csv",
    v2_path: str | Path = "data/raw/V2.csv",
    output_dir: str | Path = "data/processed",
    random_state: int = SPLIT_RANDOM_STATE,
) -> dict[str, Any]:
    """Validate V1 and V2, split each 60/20/20 separately, and save processed CSVs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_v1 = validate_input_dataframe(pd.read_csv(v1_path), require_target=True, require_record_id=True)
    df_v2 = validate_input_dataframe(pd.read_csv(v2_path), require_target=True, require_record_id=True)

    v1_train, v1_val, v1_test = split_dataset_60_20_20(df_v1, random_state=random_state)
    v2_train, v2_val, v2_test = split_dataset_60_20_20(df_v2, random_state=random_state)

    pooled_train = pd.concat([v1_train, v2_train], ignore_index=True)
    pooled_val = pd.concat([v1_val, v2_val], ignore_index=True)
    pooled_test = pd.concat([v1_test, v2_test], ignore_index=True)

    splits = {
        "v1_train": v1_train,
        "v1_val": v1_val,
        "v1_test": v1_test,
        "v2_train": v2_train,
        "v2_val": v2_val,
        "v2_test": v2_test,
        "pooled_train": pooled_train,
        "pooled_val": pooled_val,
        "pooled_test": pooled_test,
    }

    summary: dict[str, Any] = {"random_state": random_state, "splits": {}}
    for name, split_df in splits.items():
        split_df.to_csv(out_dir / f"{name}.csv", index=False)
        summary["splits"][name] = {
            "n_rows": int(len(split_df)),
            "positive_count": int(split_df[TARGET_COLUMN].sum()),
            "negative_count": int((split_df[TARGET_COLUMN] == 0).sum()),
            "positive_rate": round(float(split_df[TARGET_COLUMN].mean()), 4),
        }

    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numeric features and preserves binary flags."""
    binary_cols = [c for c in feature_columns if c == "heavy_rain_alert"]
    numeric_cols = [c for c in feature_columns if c != "heavy_rain_alert"]

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", num_pipe, numeric_cols))
    if binary_cols:
        bin_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("binary", bin_pipe, binary_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
