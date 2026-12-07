"""Demonstrate FastAPI testing using Python requests (without Swagger UI)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def main() -> None:
    evidence: dict[str, object] = {"base_url": BASE_URL}

    # 1. Health check
    health_resp = requests.get(f"{BASE_URL}/health", timeout=10)
    evidence["health"] = {
        "status_code": health_resp.status_code,
        "response": health_resp.json(),
    }

    # 2. Valid Request 1: Normal / Low-risk conditions -> Continue Operation (0)
    valid_req_1 = {
        "record_id": "API_UNSEEN_001",
        "inlet_turbidity": 14.5,
        "differential_pressure": 0.35,
        "flow_rate": 48.0,
        "hours_since_backwash": 8,
        "filter_media_age": 5,
        "water_temperature": 21.5,
        "chemical_dose_efficiency": 92.0,
        "heavy_rain_alert": 0,
    }
    resp_1 = requests.post(f"{BASE_URL}/predict", json=valid_req_1, timeout=10)
    evidence["valid_request_1"] = {
        "request": valid_req_1,
        "status_code": resp_1.status_code,
        "response": resp_1.json(),
    }

    # 3. Valid Request 2: High-load monsoon conditions -> Early Backwash Required (1)
    valid_req_2 = {
        "record_id": "API_UNSEEN_002",
        "inlet_turbidity": 91.2,
        "differential_pressure": 1.82,
        "flow_rate": 138.0,
        "hours_since_backwash": 62,
        "filter_media_age": 31,
        "water_temperature": 33.5,
        "chemical_dose_efficiency": 46.0,
        "heavy_rain_alert": 1,
    }
    resp_2 = requests.post(f"{BASE_URL}/predict", json=valid_req_2, timeout=10)
    evidence["valid_request_2"] = {
        "request": valid_req_2,
        "status_code": resp_2.status_code,
        "response": resp_2.json(),
    }

    # 4. Invalid Request: Negative inlet_turbidity, chemical_dose_efficiency > 100, invalid heavy_rain_alert
    invalid_req = {
        "record_id": "API_INVALID_003",
        "inlet_turbidity": -12.0,
        "differential_pressure": 0.85,
        "flow_rate": 75.0,
        "hours_since_backwash": 20,
        "filter_media_age": 10,
        "water_temperature": 25.0,
        "chemical_dose_efficiency": 115.0,
        "heavy_rain_alert": 2,
    }
    resp_invalid = requests.post(f"{BASE_URL}/predict", json=invalid_req, timeout=10)
    evidence["invalid_request"] = {
        "request": invalid_req,
        "status_code": resp_invalid.status_code,
        "response": resp_invalid.json(),
    }

    out_path = Path("reports/api_test_evidence.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
