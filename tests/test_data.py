"""Tests for splitting and preprocessing (shapes, stratification, no leakage)."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from credit_risk.data import (
    CODE_MAPS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    make_splits,
)
from credit_risk.features import build_preprocessor


def _toy_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data: dict[str, object] = {col: rng.integers(1, 50, n) for col in NUMERIC_FEATURES}
    for col, mapping in CODE_MAPS.items():
        data[col] = rng.choice(list(mapping.values()), n)
    data[TARGET] = rng.integers(0, 2, n)
    return cast("pd.DataFrame", pd.DataFrame(data)[FEATURE_COLUMNS + [TARGET]])


def test_split_shapes_sum_to_total() -> None:
    df = _toy_df(200)
    s = make_splits(df)
    assert len(s.y_train) + len(s.y_val) + len(s.y_test) == len(df)
    assert len(s.y_train) == 120  # 60%
    assert len(s.y_val) == len(s.y_test) == 40  # 20% each
    assert list(s.X_train.columns) == FEATURE_COLUMNS


def test_split_is_stratified() -> None:
    df = _toy_df(400)
    s = make_splits(df)
    base = df[TARGET].mean()
    # Class balance preserved across splits within a small tolerance.
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - base) < 0.05


def test_split_is_deterministic() -> None:
    df = _toy_df(200)
    a, b = make_splits(df, random_state=42), make_splits(df, random_state=42)
    assert a.X_train.index.equals(b.X_train.index)


def test_preprocessor_fits_on_train_only() -> None:
    """Fitting on train must not require knowledge of val/test rows (no leakage)."""
    df = _toy_df(200)
    s = make_splits(df)
    pre = build_preprocessor()
    train_t = np.asarray(pre.fit_transform(s.X_train))
    val_t = np.asarray(pre.transform(s.X_val))
    # Same feature dimensionality, and the scaler was fit on train statistics only.
    assert train_t.shape[1] == val_t.shape[1]
    scaler = pre.named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, s.X_train[NUMERIC_FEATURES].mean().to_numpy())
