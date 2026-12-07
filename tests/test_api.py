"""API tests for FastAPI /health and /predict endpoints."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_valid_inputs() -> None:
    # Case 1: Normal low-risk conditions -> Continue Operation (0)
    low_risk_payload = {
        "record_id": "TEST_LOW_01",
        "inlet_turbidity": 10.0,
        "differential_pressure": 0.3,
        "flow_rate": 40.0,
        "hours_since_backwash": 5,
        "filter_media_age": 4,
        "water_temperature": 20.0,
        "chemical_dose_efficiency": 95.0,
        "heavy_rain_alert": 0,
    }
    resp1 = client.post("/predict", json=low_risk_payload)
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["prediction"] == 0
    assert data1["prediction_label"] == "Continue Operation"

    # Case 2: High-load monsoon conditions -> Early Backwash Required (1)
    high_risk_payload = {
        "record_id": "TEST_HIGH_02",
        "inlet_turbidity": 94.0,
        "differential_pressure": 1.9,
        "flow_rate": 145.0,
        "hours_since_backwash": 66,
        "filter_media_age": 32,
        "water_temperature": 34.0,
        "chemical_dose_efficiency": 44.0,
        "heavy_rain_alert": 1,
    }
    resp2 = client.post("/predict", json=high_risk_payload)
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["prediction"] == 1
    assert data2["prediction_label"] == "Early Backwash Required"


def test_predict_invalid_inputs_rejected() -> None:
    base_payload = {
        "inlet_turbidity": 40.0,
        "differential_pressure": 0.9,
        "flow_rate": 80.0,
        "hours_since_backwash": 20,
        "filter_media_age": 12,
        "water_temperature": 25.0,
        "chemical_dose_efficiency": 80.0,
        "heavy_rain_alert": 0,
    }

    # 1. Negative inlet_turbidity
    resp_neg = client.post("/predict", json={**base_payload, "inlet_turbidity": -10.0})
    assert resp_neg.status_code == 422

    # 2. chemical_dose_efficiency > 100
    resp_chem = client.post("/predict", json={**base_payload, "chemical_dose_efficiency": 125.0})
    assert resp_chem.status_code == 422

    # 3. Missing required field
    incomplete = {k: v for k, v in base_payload.items() if k != "differential_pressure"}
    resp_missing = client.post("/predict", json=incomplete)
    assert resp_missing.status_code == 422

    # 4. Invalid binary value for heavy_rain_alert
    resp_rain = client.post("/predict", json={**base_payload, "heavy_rain_alert": 2})
    assert resp_rain.status_code == 422
