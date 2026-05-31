"""Shared pytest fixtures.

A tiny model is trained on synthetic-but-schema-valid data so the API/predict
tests never depend on downloading the real dataset or a full training run.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
import pytest

from credit_risk.data import (
    CODE_MAPS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    BorrowerFeatures,
)
from credit_risk.train import build_logreg


def _synthetic_frame(n: int = 80, seed: int = 0) -> pd.DataFrame:
    """Generate schema-valid rows with both target classes present."""
    rng = random.Random(seed)
    numeric_choices: dict[str, list] = {
        "duration_months": [6, 12, 24, 36, 48],
        "credit_amount": [500.0, 1500.0, 3500.0, 8000.0],
        "installment_rate": [1, 2, 3, 4],
        "residence_since": [1, 2, 3, 4],
        "age_years": [22, 30, 40, 55, 67],
        "existing_credits": [1, 2, 3],
        "num_dependents": [1, 2],
    }
    rows = []
    for i in range(n):
        row = {col: rng.choice(numeric_choices[col]) for col in NUMERIC_FEATURES}
        for col, mapping in CODE_MAPS.items():
            row[col] = rng.choice(list(mapping.values()))
        # Mild signal so the model is non-degenerate; alternate to keep classes balanced.
        row[TARGET] = int((row["duration_months"] > 24) ^ (i % 2 == 0))
        rows.append(row)
    return cast("pd.DataFrame", pd.DataFrame(rows)[FEATURE_COLUMNS + [TARGET]])


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a tiny logistic pipeline and persist it; return the artifact path."""
    df = _synthetic_frame()
    model = build_logreg().fit(df[FEATURE_COLUMNS], df[TARGET])
    path = tmp_path_factory.mktemp("models") / "pipeline.joblib"
    joblib.dump(model, path)
    return path


@pytest.fixture
def loaded_model(trained_model_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point config at the tiny artifact and clear the cached loader."""
    from credit_risk import predict
    from credit_risk.config import settings

    monkeypatch.setattr(settings, "model_path", str(trained_model_path))
    predict.load_model.cache_clear()
    yield predict.load_model()
    predict.load_model.cache_clear()


@pytest.fixture
def sample_payload() -> dict:
    """A valid borrower payload matching BorrowerFeatures."""
    payload = {
        "duration_months": 24,
        "credit_amount": 3500.0,
        "installment_rate": 2,
        "residence_since": 2,
        "age_years": 35,
        "existing_credits": 1,
        "num_dependents": 1,
        "checking_status": "<0 DM",
        "credit_history": "existing paid",
        "purpose": "radio/tv",
        "savings_status": "<100 DM",
        "employment_since": "1-4 yrs",
        "personal_status_sex": "male single",
        "other_debtors": "none",
        "property_type": "real estate",
        "other_installment_plans": "none",
        "housing": "own",
        "job": "skilled",
        "telephone": "none",
        "foreign_worker": "yes",
    }
    # Validate it really matches the schema (fail loudly if the schema drifts).
    BorrowerFeatures(**payload)
    return payload
