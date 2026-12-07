"""Dataset generator for Early Filter Backwash Requirement Prediction (SET 12).

Generates V1 (800 records, seed=42, normal operating conditions) and
V2 (400 records, seed=43, monsoon/changed operating conditions) following
the examination's normalized sampling procedure and risk equation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "inlet_turbidity": {"norm_var": "a", "min": 1.0, "max": 100.0, "type": "float", "unit": "NTU"},
    "differential_pressure": {"norm_var": "b", "min": 0.1, "max": 2.0, "type": "float", "unit": "bar"},
    "flow_rate": {"norm_var": "c", "min": 20.0, "max": 150.0, "type": "float", "unit": "m3/h"},
    "hours_since_backwash": {"norm_var": "d", "min": 1, "max": 72, "type": "int", "unit": "hours"},
    "filter_media_age": {"norm_var": "e", "min": 1, "max": 36, "type": "int", "unit": "months"},
    "water_temperature": {"norm_var": "f", "min": 15.0, "max": 38.0, "type": "float", "unit": "C"},
    "chemical_dose_efficiency": {"norm_var": "g", "min": 40.0, "max": 100.0, "type": "float", "unit": "%"},
    "heavy_rain_alert": {"norm_var": "h", "min": 0, "max": 1, "type": "binary", "unit": "flag"},
}

INPUT_COLUMNS = list(FEATURE_SPECS.keys())
ID_COLUMN = "record_id"
TARGET_COLUMN = "early_backwash_required"

RISK_COEFFICIENTS = {
    "a": 0.17,
    "b": 0.17,
    "c": 0.10,
    "d": 0.15,
    "e": 0.09,
    "f": 0.05,
    "1_minus_g": 0.10,
    "h": 0.06,
    "a_times_c": 0.16,
}
NOISE_STD = 0.09
RISK_THRESHOLD = 0.54


def _generate_dataset(
    version: str,
    n_records: int,
    seed: int,
    changed_conditions: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a synthetic dataset version using normalized sampling."""
    rng = np.random.default_rng(seed)

    if changed_conditions:
        # V2: monsoon runoff effects (higher turbidity, pressure, flow; lower chemical efficiency)
        a = rng.uniform(0.25, 1.0, size=n_records)
        b = rng.uniform(0.25, 1.0, size=n_records)
        c = rng.uniform(0.25, 1.0, size=n_records)
        g = rng.uniform(0.0, 0.75, size=n_records)
    else:
        # V1: normal operating conditions
        a = rng.uniform(0.0, 1.0, size=n_records)
        b = rng.uniform(0.0, 1.0, size=n_records)
        c = rng.uniform(0.0, 1.0, size=n_records)
        g = rng.uniform(0.0, 1.0, size=n_records)

    d_raw = rng.uniform(0.0, 1.0, size=n_records)
    e_raw = rng.uniform(0.0, 1.0, size=n_records)
    f = rng.uniform(0.0, 1.0, size=n_records)
    h = rng.binomial(1, 0.5, size=n_records).astype(float)

    # Map normalized inputs to physical ranges
    inlet_turbidity = 1.0 + a * (100.0 - 1.0)
    differential_pressure = 0.1 + b * (2.0 - 0.1)
    flow_rate = 20.0 + c * (150.0 - 20.0)

    # Round integer-count variables and recompute normalized values
    hours_since_backwash = np.rint(1 + d_raw * (72 - 1)).astype(int)
    d = (hours_since_backwash - 1) / (72 - 1)

    filter_media_age = np.rint(1 + e_raw * (36 - 1)).astype(int)
    e = (filter_media_age - 1) / (36 - 1)

    water_temperature = 15.0 + f * (38.0 - 15.0)
    chemical_dose_efficiency = 40.0 + g * (100.0 - 40.0)
    heavy_rain_alert = h.astype(int)

    # Exact risk equation and Gaussian noise
    risk = (
        0.17 * a
        + 0.17 * b
        + 0.10 * c
        + 0.15 * d
        + 0.09 * e
        + 0.05 * f
        + 0.10 * (1.0 - g)
        + 0.06 * h
        + 0.16 * a * c
    )
    noise = rng.normal(loc=0.0, scale=NOISE_STD, size=n_records)
    target = ((risk + noise) >= RISK_THRESHOLD).astype(int)

    record_ids = [f"{version}_{idx:04d}" for idx in range(1, n_records + 1)]

    df = pd.DataFrame(
        {
            ID_COLUMN: record_ids,
            "inlet_turbidity": np.round(inlet_turbidity, 4),
            "differential_pressure": np.round(differential_pressure, 4),
            "flow_rate": np.round(flow_rate, 4),
            "hours_since_backwash": hours_since_backwash,
            "filter_media_age": filter_media_age,
            "water_temperature": np.round(water_temperature, 4),
            "chemical_dose_efficiency": np.round(chemical_dose_efficiency, 4),
            "heavy_rain_alert": heavy_rain_alert,
            TARGET_COLUMN: target,
        }
    )

    metadata = {
        "version": version,
        "n_records": n_records,
        "seed": seed,
        "changed_conditions": changed_conditions,
        "distributions": {
            "a_inlet_turbidity": "U(0.25, 1.0)" if changed_conditions else "U(0.0, 1.0)",
            "b_differential_pressure": "U(0.25, 1.0)" if changed_conditions else "U(0.0, 1.0)",
            "c_flow_rate": "U(0.25, 1.0)" if changed_conditions else "U(0.0, 1.0)",
            "d_hours_since_backwash": "U(0.0, 1.0) -> rounded int [1, 72]",
            "e_filter_media_age": "U(0.0, 1.0) -> rounded int [1, 36]",
            "f_water_temperature": "U(0.0, 1.0)",
            "g_chemical_dose_efficiency": "U(0.0, 0.75)" if changed_conditions else "U(0.0, 1.0)",
            "h_heavy_rain_alert": "Bernoulli(0.5)",
        },
        "positive_count": int(target.sum()),
        "negative_count": int((target == 0).sum()),
        "positive_rate": round(float(target.mean()), 4),
    }

    return df, metadata


def generate_all_datasets(output_dir: str | Path = "data/raw") -> dict[str, Any]:
    """Generate and save V1.csv, V2.csv, and generation_metadata.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df_v1, meta_v1 = _generate_dataset(
        version="V1",
        n_records=800,
        seed=42,
        changed_conditions=False,
    )
    df_v2, meta_v2 = _generate_dataset(
        version="V2",
        n_records=400,
        seed=43,
        changed_conditions=True,
    )

    v1_path = out_path / "V1.csv"
    v2_path = out_path / "V2.csv"
    meta_path = out_path / "generation_metadata.json"

    df_v1.to_csv(v1_path, index=False)
    df_v2.to_csv(v2_path, index=False)

    full_metadata = {
        "project": "Early Filter Backwash Requirement Prediction (SET 12)",
        "risk_equation": (
            "risk = 0.17*a + 0.17*b + 0.10*c + 0.15*d + 0.09*e "
            "+ 0.05*f + 0.10*(1-g) + 0.06*h + 0.16*a*c"
        ),
        "risk_coefficients": RISK_COEFFICIENTS,
        "noise_distribution": f"N(0, {NOISE_STD}^2)",
        "threshold": RISK_THRESHOLD,
        "feature_specs": FEATURE_SPECS,
        "datasets": {
            "V1": meta_v1,
            "V2": meta_v2,
        },
    }
    meta_path.write_text(json.dumps(full_metadata, indent=2), encoding="utf-8")
    return full_metadata


if __name__ == "__main__":
    summary = generate_all_datasets()
    print(json.dumps(summary["datasets"], indent=2))
