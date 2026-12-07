"""Unit tests for feature engineering transformations and the local feature store."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import (
    COMBINED_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_SETS,
    FeatureEngineeringTransformer,
    ORIGINAL_FEATURES,
    compute_engineered_features,
    load_features_for_split,
)
from src.generate_data import ID_COLUMN, TARGET_COLUMN

REPO_ROOT = Path(__file__).resolve().parent.parent
FS_DIR = REPO_ROOT / "feature_store"
PROC_DIR = REPO_ROOT / "data" / "processed"


def test_engineered_feature_formulas() -> None:
    sample = pd.DataFrame(
        [
            {
                "inlet_turbidity": 50.0,
                "differential_pressure": 1.2,
                "flow_rate": 60.0,
                "hours_since_backwash": 36,
                "filter_media_age": 12,
                "water_temperature": 26.0,
                "chemical_dose_efficiency": 70.0,
                "heavy_rain_alert": 1,
            }
        ]
    )
    out = compute_engineered_features(sample)
    assert np.isclose(out.loc[0, "pressure_flow_ratio"], 1.2 / 60.0)
    assert np.isclose(out.loc[0, "turbidity_pressure_index"], 50.0 * 1.2)
    assert np.isclose(out.loc[0, "backwash_age_ratio"], 36.0 / 12.0)
    assert np.isclose(out.loc[0, "media_age_pressure_index"], 12.0 * 1.2)
    assert np.isclose(out.loc[0, "turbidity_flow_load"], 50.0 * 60.0)
    assert np.isclose(out.loc[0, "chemical_deficit_turbidity"], (100.0 - 70.0) * 50.0)


def test_feature_sets_and_transformer_no_leakage() -> None:
    assert len(ORIGINAL_FEATURES) == 8
    assert len(ENGINEERED_FEATURES) == 6
    assert len(COMBINED_FEATURES) == 14

    v1_train = pd.read_csv(PROC_DIR / "v1_train.csv")
    for fs_name, expected_cols in FEATURE_SETS.items():
        transformer = FeatureEngineeringTransformer(feature_set=fs_name)
        transformed = transformer.fit_transform(v1_train[ORIGINAL_FEATURES])
        assert list(transformed.columns) == expected_cols
        assert ID_COLUMN not in transformed.columns
        assert TARGET_COLUMN not in transformed.columns


def test_feature_store_files_and_reuse_consistency() -> None:
    fs_v1 = pd.read_csv(FS_DIR / "features_v1.csv")
    fs_v2 = pd.read_csv(FS_DIR / "features_v2.csv")
    assert len(fs_v1) == 800
    assert len(fs_v2) == 400
    for col in ENGINEERED_FEATURES:
        assert col in fs_v1.columns
        assert col in fs_v2.columns

    pooled_train = pd.read_csv(PROC_DIR / "pooled_train.csv")
    reused = load_features_for_split(pooled_train, feature_store_dir=FS_DIR)
    computed = FeatureEngineeringTransformer(feature_set="combined").fit_transform(
        pooled_train[ORIGINAL_FEATURES]
    )
    assert np.allclose(reused[COMBINED_FEATURES].to_numpy(), computed[COMBINED_FEATURES].to_numpy())
