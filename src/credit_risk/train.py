"""Training entrypoint. Run via ``python -m credit_risk.train`` or ``make train``.

Tells a clear baseline -> improvement story:

1. Logistic-regression baseline (interpretable reference point).
2. LightGBM gradient-boosted model (the main model).
3. Probability calibration of LightGBM (Platt scaling, fit on the validation set).

The calibrated pipeline is saved as the serving artifact. Metrics for all three
models and feature importances are written to ``docs/metrics.json``; diagnostic
plots are written to ``docs/img``.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk import evaluate
from credit_risk.config import MODEL_VERSION, settings
from credit_risk.data import Splits, load_raw, make_splits
from credit_risk.features import build_preprocessor


def build_logreg() -> Pipeline:
    """Interpretable logistic-regression baseline (balanced for class imbalance)."""
    return Pipeline(
        [
            ("pre", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=settings.random_state
                ),
            ),
        ]
    )


def build_lgbm() -> Pipeline:
    """Main model: LightGBM gradient-boosted trees with light, sensible defaults."""
    return Pipeline(
        [
            ("pre", build_preprocessor()),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=30,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    class_weight="balanced",
                    random_state=settings.random_state,
                    verbosity=-1,
                ),
            ),
        ]
    )


def _proba(model: Pipeline | CalibratedClassifierCV, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def top_importances(pipeline: Pipeline, n: int = 15) -> dict[str, float]:
    """Return the top-n LightGBM feature importances keyed by encoded feature name."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    names = pre.get_feature_names_out()
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:n]
    return {str(names[i]): float(importances[i]) for i in order}


def train(splits: Splits) -> tuple[CalibratedClassifierCV, dict]:
    """Train baseline + LightGBM + calibrated LightGBM; return artifact and metrics."""
    threshold = settings.decision_threshold

    # 1. Baseline.
    logreg = build_logreg().fit(splits.X_train, splits.y_train)

    # 2. Main model.
    lgbm = build_lgbm().fit(splits.X_train, splits.y_train)

    # 3. Calibrate the fitted LightGBM on the held-out validation set (Platt scaling).
    #    FrozenEstimator keeps the fitted model fixed so only the calibrator is trained.
    calibrated = CalibratedClassifierCV(FrozenEstimator(lgbm), method="sigmoid")
    calibrated.fit(splits.X_val, splits.y_val)

    metrics = {
        "model_version": MODEL_VERSION,
        "n_train": int(len(splits.y_train)),
        "n_val": int(len(splits.y_val)),
        "n_test": int(len(splits.y_test)),
        "test_default_rate": float(splits.y_test.mean()),
        "logreg_baseline": evaluate.compute_metrics(
            splits.y_test, _proba(logreg, splits.X_test), threshold
        ),
        "lgbm_uncalibrated": evaluate.compute_metrics(
            splits.y_test, _proba(lgbm, splits.X_test), threshold
        ),
        "lgbm_calibrated": evaluate.compute_metrics(
            splits.y_test, _proba(calibrated, splits.X_test), threshold
        ),
        "top_feature_importances": top_importances(lgbm),
    }
    return calibrated, metrics


def main() -> None:
    print("Loading German Credit data ...")
    df = load_raw(settings.raw_data_path)
    splits = make_splits(df, random_state=settings.random_state)
    print(f"  train={len(splits.y_train)} val={len(splits.y_val)} test={len(splits.y_test)}")

    print("Training baseline + LightGBM + calibration ...")
    artifact, metrics = train(splits)

    # Persist artifact.
    model_path = Path(settings.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    print(f"  saved model -> {model_path}")

    # Persist metrics.
    metrics_path = Path(settings.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  saved metrics -> {metrics_path}")

    # Diagnostic plots from the final calibrated model on the test set.
    y_test = splits.y_test
    proba = _proba(artifact, splits.X_test)
    img = Path("docs/img")
    evaluate.plot_roc(y_test, proba, img / "roc_curve.png")
    evaluate.plot_pr(y_test, proba, img / "pr_curve.png")
    evaluate.plot_confusion(
        y_test, proba, img / "confusion_matrix.png", settings.decision_threshold
    )
    evaluate.plot_calibration(y_test, proba, img / "calibration_curve.png")
    print(f"  saved plots -> {img}/")

    cal = metrics["lgbm_calibrated"]
    base = metrics["logreg_baseline"]
    print(
        f"Done. Baseline ROC-AUC={base['roc_auc']:.3f} | "
        f"LightGBM (calibrated) ROC-AUC={cal['roc_auc']:.3f} PR-AUC={cal['pr_auc']:.3f}"
    )


if __name__ == "__main__":
    main()
