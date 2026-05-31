"""Tests for prediction output and risk-band logic."""

from __future__ import annotations

import pytest

from credit_risk.predict import PredictionRequest, predict, risk_band


def test_risk_band_boundaries() -> None:
    assert risk_band(0.0) == "low"
    assert risk_band(0.19) == "low"
    assert risk_band(0.2) == "medium"
    assert risk_band(0.49) == "medium"
    assert risk_band(0.5) == "high"
    assert risk_band(1.0) == "high"


def test_predict_returns_valid_output(loaded_model, sample_payload: dict) -> None:
    response = predict(PredictionRequest(**sample_payload), model=loaded_model)
    assert 0.0 <= response.default_probability <= 1.0
    assert response.risk_band in {"low", "medium", "high"}
    assert response.prediction in {0, 1}
    assert response.model_version


def test_predict_rejects_invalid_category() -> None:
    bad = {"checking_status": "not-a-real-category"}
    with pytest.raises(ValueError):
        PredictionRequest(**bad)  # type: ignore[arg-type]


def test_predict_rejects_negative_amount(sample_payload: dict) -> None:
    sample_payload["credit_amount"] = -100.0
    with pytest.raises(ValueError):
        PredictionRequest(**sample_payload)
