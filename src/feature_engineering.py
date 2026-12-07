"""Feature engineering and local CSV feature store utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.generate_data import ID_COLUMN, INPUT_COLUMNS, TARGET_COLUMN

ORIGINAL_FEATURES: list[str] = list(INPUT_COLUMNS)

ENGINEERED_FEATURES: list[str] = [
    "pressure_flow_ratio",
    "turbidity_pressure_index",
    "backwash_age_ratio",
    "media_age_pressure_index",
    "turbidity_flow_load",
    "chemical_deficit_turbidity",
]

COMBINED_FEATURES: list[str] = ORIGINAL_FEATURES + ENGINEERED_FEATURES

FEATURE_SETS: dict[str, list[str]] = {
    "original": ORIGINAL_FEATURES,
    "engineered": ENGINEERED_FEATURES,
    "combined": COMBINED_FEATURES,
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "pressure_flow_ratio": "differential_pressure / flow_rate (hydraulic resistance per m3/h)",
    "turbidity_pressure_index": "inlet_turbidity * differential_pressure (solids-headloss stress)",
    "backwash_age_ratio": "hours_since_backwash / filter_media_age (cycle wear relative to media age)",
    "media_age_pressure_index": "filter_media_age * differential_pressure (aged media fouling load)",
    "turbidity_flow_load": "inlet_turbidity * flow_rate (suspended solids mass flux proxy)",
    "chemical_deficit_turbidity": "(100 - chemical_dose_efficiency) * inlet_turbidity (uncoagulated burden)",
}


def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic derived features from raw operational inputs."""
    missing = [col for col in ORIGINAL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns for feature engineering: {missing}")

    out = df.copy()
    flow_safe = np.maximum(out["flow_rate"].astype(float), 1e-6)
    media_age_safe = np.maximum(out["filter_media_age"].astype(float), 1.0)

    out["pressure_flow_ratio"] = out["differential_pressure"].astype(float) / flow_safe
    out["turbidity_pressure_index"] = (
        out["inlet_turbidity"].astype(float) * out["differential_pressure"].astype(float)
    )
    out["backwash_age_ratio"] = out["hours_since_backwash"].astype(float) / media_age_safe
    out["media_age_pressure_index"] = (
        out["filter_media_age"].astype(float) * out["differential_pressure"].astype(float)
    )
    out["turbidity_flow_load"] = (
        out["inlet_turbidity"].astype(float) * out["flow_rate"].astype(float)
    )
    out["chemical_deficit_turbidity"] = (
        100.0 - out["chemical_dose_efficiency"].astype(float)
    ) * out["inlet_turbidity"].astype(float)

    return out


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying deterministic feature engineering and feature-set selection."""

    def __init__(self, feature_set: str = "combined") -> None:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unsupported feature_set '{feature_set}'. Choose from {list(FEATURE_SETS)}.")
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineeringTransformer":
        """Stateless transformer; records expected output columns."""
        self.feature_names_out_ = list(FEATURE_SETS[self.feature_set])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute derived features and return the selected feature subset."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=ORIGINAL_FEATURES)
        enriched = compute_engineered_features(X)
        selected_cols = FEATURE_SETS[self.feature_set]
        return enriched[selected_cols].copy()

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(FEATURE_SETS[self.feature_set])


def build_feature_store(
    v1_path: str | Path = "data/raw/V1.csv",
    v2_path: str | Path = "data/raw/V2.csv",
    feature_store_dir: str | Path = "feature_store",
) -> dict[str, Any]:
    """Generate and persist versioned feature store tables and metadata."""
    fs_dir = Path(feature_store_dir)
    fs_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"versions": {}, "features": FEATURE_DESCRIPTIONS}

    for version, raw_path in [("v1", Path(v1_path)), ("v2", Path(v2_path))]:
        raw_df = pd.read_csv(raw_path)
        feat_df = compute_engineered_features(raw_df)

        ordered_cols = (
            ([ID_COLUMN] if ID_COLUMN in feat_df.columns else [])
            + ORIGINAL_FEATURES
            + ENGINEERED_FEATURES
            + ([TARGET_COLUMN] if TARGET_COLUMN in feat_df.columns else [])
        )
        feat_df = feat_df[ordered_cols]

        out_csv = fs_dir / f"features_{version}.csv"
        feat_df.to_csv(out_csv, index=False)

        results["versions"][version] = {
            "path": str(out_csv.as_posix()),
            "n_rows": int(len(feat_df)),
            "n_columns": int(len(feat_df.columns)),
            "original_features": ORIGINAL_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
        }

    (fs_dir / "feature_registry.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    return results


def load_features_for_split(
    split_df: pd.DataFrame,
    feature_store_dir: str | Path = "feature_store",
) -> pd.DataFrame:
    """Reuse precomputed features from the local feature store by record_id."""
    fs_dir = Path(feature_store_dir)
    v1_fs = pd.read_csv(fs_dir / "features_v1.csv")
    v2_fs = pd.read_csv(fs_dir / "features_v2.csv")
    combined_fs = pd.concat([v1_fs, v2_fs], ignore_index=True)

    merged = split_df[[ID_COLUMN]].merge(combined_fs, on=ID_COLUMN, how="left", validate="one_to_one")
    if merged[COMBINED_FEATURES].isna().any().any():
        raise ValueError("Feature store lookup returned missing feature values for some record_ids.")
    return merged
