"""Inference logic, imported by api.py / app.py.

Loads the trained pipeline artifact once (cached) and exposes single/batch
prediction plus the discrete risk-band mapping.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from credit_risk.config import MODEL_VERSION, settings
from credit_risk.data import BorrowerFeatures

RiskBand = Literal["low", "medium", "high"]

# PredictionRequest is exactly the validated borrower feature schema.
PredictionRequest = BorrowerFeatures


class PredictionResponse(BaseModel):
    default_probability: float = Field(..., ge=0.0, le=1.0, description="P(default) in [0, 1].")
    risk_band: RiskBand = Field(..., description="Discrete band derived from the probability.")
    prediction: int = Field(..., ge=0, le=1, description="1 if P(default) >= threshold else 0.")
    threshold: float = Field(..., description="Decision threshold applied.")
    model_version: str = Field(..., description="Version of the model artifact used.")


def risk_band(probability: float) -> RiskBand:
    """Map a default probability onto a low/medium/high band."""
    if probability < settings.band_low_max:
        return "low"
    if probability < settings.band_medium_max:
        return "medium"
    return "high"


@lru_cache(maxsize=1)
def load_model(path: str | None = None) -> Pipeline:
    """Load and cache the fitted pipeline artifact."""
    model_path = Path(path or settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `make train` (python -m "
            "credit_risk.train) to create it."
        )
    return joblib.load(model_path)


def predict_proba(features: pd.DataFrame, model: Pipeline | None = None) -> list[float]:
    """Return P(default) for each row of a feature DataFrame."""
    model = model or load_model()
    return [float(p) for p in model.predict_proba(features)[:, 1]]


def predict(request: PredictionRequest, model: Pipeline | None = None) -> PredictionResponse:
    """Score a single borrower and return probability, band and metadata."""
    probability = predict_proba(request.to_frame(), model=model)[0]
    return PredictionResponse(
        default_probability=round(probability, 4),
        risk_band=risk_band(probability),
        prediction=int(probability >= settings.decision_threshold),
        threshold=settings.decision_threshold,
        model_version=MODEL_VERSION,
    )
