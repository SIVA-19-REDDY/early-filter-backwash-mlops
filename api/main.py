"""FastAPI model deployment for Early Filter Backwash Requirement Prediction."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.feature_engineering import ORIGINAL_FEATURES

MODEL_PATH = REPO_ROOT / "models" / "best_model.pkl"
METADATA_PATH = REPO_ROOT / "models" / "model_metadata.json"

PREDICTION_LABELS = {
    1: "Early Backwash Required",
    0: "Continue Operation",
}


class FilterTelemetryInput(BaseModel):
    """Validated input schema for a single filter telemetry observation."""

    model_config = ConfigDict(extra="forbid")

    record_id: str | None = Field(default=None, description="Optional identifier (not used as a model feature).")
    inlet_turbidity: float = Field(..., ge=1.0, le=100.0, description="Inlet turbidity in NTU [1, 100].")
    differential_pressure: float = Field(..., ge=0.1, le=2.0, description="Differential pressure in bar [0.1, 2.0].")
    flow_rate: float = Field(..., ge=20.0, le=150.0, description="Flow rate in m3/h [20, 150].")
    hours_since_backwash: int = Field(..., ge=1, le=72, description="Hours since last backwash [1, 72].")
    filter_media_age: int = Field(..., ge=1, le=36, description="Filter media age in months [1, 36].")
    water_temperature: float = Field(..., ge=15.0, le=38.0, description="Water temperature in C [15, 38].")
    chemical_dose_efficiency: float = Field(..., ge=40.0, le=100.0, description="Chemical dose efficiency % [40, 100].")
    heavy_rain_alert: int = Field(..., description="Heavy rain alert binary flag (0 or 1).")

    @field_validator("heavy_rain_alert", mode="before")
    @classmethod
    def validate_binary_rain_alert(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("heavy_rain_alert must be integer 0 or 1, not boolean.")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("heavy_rain_alert must be integer 0 or 1.")
        if value not in (0, 1):
            raise ValueError("heavy_rain_alert must be 0 or 1.")
        return int(value)


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    record_id: str | None = None
    prediction: int
    prediction_label: str
    probability_early_backwash: float | None = None
    model_name: str


def _load_model_and_meta() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Frozen model file not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    meta: dict[str, Any] = {}
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, meta


app = FastAPI(
    title="Early Filter Backwash Requirement Prediction API",
    description="MLOps SET 12 - Predicts whether a water treatment filter requires early backwashing.",
    version="1.0.0",
)


def get_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Lazy-load and cache frozen model pipeline on app.state."""
    if not hasattr(app.state, "model") or app.state.model is None:
        model, meta = _load_model_and_meta()
        app.state.model = model
        app.state.metadata = meta
    return app.state.model, app.state.metadata


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service health and loaded model status endpoint."""
    try:
        _, meta = get_model_bundle()
        best_info = meta.get("best_model", {})
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": best_info.get("model_name", "Unknown"),
            "feature_set": best_info.get("feature_set", "Unknown"),
            "registered_model_name": meta.get("registered_model_name", "EarlyBackwashClassifier"),
            "registered_version": meta.get("registered_version", "1"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model unavailable: {exc}") from exc


@app.post("/predict", response_model=PredictionResponse)
def predict_backwash(payload: FilterTelemetryInput) -> PredictionResponse:
    """Predict early backwash requirement (0 or 1) using the frozen pipeline."""
    model, meta = get_model_bundle()

    row_dict = {col: getattr(payload, col) for col in ORIGINAL_FEATURES}
    input_df = pd.DataFrame([row_dict], columns=ORIGINAL_FEATURES)

    pred = int(model.predict(input_df)[0])
    prob: float | None = None
    if hasattr(model, "predict_proba"):
        prob = round(float(model.predict_proba(input_df)[0][1]), 4)

    best_info = meta.get("best_model", {})
    return PredictionResponse(
        record_id=payload.record_id,
        prediction=pred,
        prediction_label=PREDICTION_LABELS[pred],
        probability_early_backwash=prob,
        model_name=best_info.get("model_name", "FrozenBestPipeline"),
    )
