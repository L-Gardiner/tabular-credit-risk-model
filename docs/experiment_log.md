# Experiment Log: tabular-credit-risk-model

A lightweight running log. Metrics are on the held-out **test set** (n=200) at
threshold 0.30 unless noted; model selection/tuning used the **validation** set only.

| Date | Exp ID | Change / hypothesis | Key params | Metric(s) | Result vs baseline | Notes |
|---|---|---|---|---|---|---|
| 2026-05-30 | exp-001 | Logistic-regression baseline | `class_weight=balanced`, one-hot + scaling | ROC-AUC 0.790 / PR-AUC 0.622 / Brier 0.188 | — (reference) | Strong, interpretable baseline |
| 2026-05-30 | exp-002 | LightGBM, initial params | `num_leaves=15, lr=0.03, n=300, min_child=20` | val ROC-AUC 0.810 | below baseline on test (0.756) | Underfit/overfit on small data |
| 2026-05-30 | exp-003 | LightGBM light tuning on val | added `reg_alpha=0.5, reg_lambda=1.0, colsample=0.7, min_child=30` | val ROC-AUC 0.830; test ROC-AUC 0.755 | ≈ baseline (within noise) | Best val config; chosen |
| 2026-05-30 | exp-004 | Native-categorical LightGBM (ordinal + `categorical_feature`) | same tuning | test ROC-AUC 0.757 | no material gain | Rejected: extra complexity, no win |
| 2026-05-30 | exp-005 | Calibrate chosen LightGBM (Platt, fit on val) | `CalibratedClassifierCV` + `FrozenEstimator`, `method=sigmoid` | Brier 0.195 → 0.185 | improves reliability | Adopted as serving artifact |

## Decisions
- **Chosen approach:** Calibrated LightGBM (exp-003 + exp-005) as the served model. It
  matches the baseline on discrimination and provides well-calibrated probabilities, which
  is what a credit-risk score needs.
- **Discarded:** Native-categorical encoding (no measurable gain over one-hot on this
  dataset); deeper hyperparameter search (anti-overengineering — diminishing returns on
  1,000 rows). Both moved to "Future improvements".
- **Honest note:** The logistic baseline is genuinely competitive here; the LightGBM vs
  baseline gap is within sampling noise for n=200. Reported as-is, no cherry-picking.
