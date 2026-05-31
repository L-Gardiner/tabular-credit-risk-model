"""API tests using FastAPI's TestClient against the tiny model fixture."""

from __future__ import annotations

from fastapi.testclient import TestClient

from credit_risk.api import app


def test_health_ok(loaded_model) -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_returns_valid_schema(loaded_model, sample_payload: dict) -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json=sample_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "default_probability",
        "risk_band",
        "prediction",
        "threshold",
        "model_version",
    }
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}


def test_predict_rejects_bad_payload(loaded_model, sample_payload: dict) -> None:
    sample_payload["checking_status"] = "bogus"
    with TestClient(app) as client:
        resp = client.post("/predict", json=sample_payload)
    assert resp.status_code == 422  # Pydantic validation error
