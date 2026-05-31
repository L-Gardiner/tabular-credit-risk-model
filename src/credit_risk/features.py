"""Preprocessing pipeline construction.

A single :class:`~sklearn.compose.ColumnTransformer` handles both feature blocks:
numeric features are standardised, categoricals are one-hot encoded. Wrapping this
in a ``Pipeline`` with the estimator guarantees the transform is fit on training
data only (no leakage) and that the exact same object trains, evaluates and serves.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build the feature preprocessing transformer.

    - Numeric features -> :class:`StandardScaler` (helps the logistic baseline;
      harmless for the tree model).
    - Categorical features -> one-hot encoding, ignoring unseen categories at
      inference time so the service never crashes on an unexpected value.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    # Emit a DataFrame so feature names propagate consistently through the pipeline
    # (silences sklearn's "X does not have valid feature names" warning at inference).
    preprocessor.set_output(transform="pandas")
    return preprocessor
