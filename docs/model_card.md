# Model Card: tabular-credit-risk-model

## Overview
- **Task:** Binary classification — probability of loan default.
- **Model type:** LightGBM gradient-boosted trees in a `scikit-learn` Pipeline
  (StandardScaler + one-hot encoding), with Platt-scaling probability calibration.
- **Version:** 0.1.0
- **Date:** 2026-05-30

## Intended use
- **Primary use case:** Portfolio demonstration of end-to-end tabular ML — estimating
  `P(default)` and a low/medium/high risk band from loan-application features.
- **Out-of-scope / not intended for:** Real credit decisions, underwriting, or any
  consequential decision about a person. This is a public-benchmark demo, not a deployed
  credit system.

## Data
- **Training data:** UCI Statlog German Credit, 1,000 rows / 20 features, ~30% default
  rate (see `data/README.md`). Stratified 60/20/20 train/validation/test split, seed 42.
- **Evaluation data:** The held-out 20% test split (n=200).
- **Known biases / gaps:** Small, single-source, historical European data; contains
  protected/proxy attributes (`personal_status_sex`, `foreign_worker`).

## Metrics
Test set (n=200), threshold 0.30. Full values in `docs/metrics.json`.

| Metric | Logistic baseline | LightGBM (calibrated) | Notes |
|---|---|---|---|
| ROC-AUC | 0.790 | 0.755 | Within sampling noise for n=200 |
| PR-AUC | 0.622 | 0.539 | Reported due to class imbalance |
| Brier score | 0.188 | 0.185 | Calibration lowers it from 0.195 (uncalibrated) |
| Precision @0.30 | 0.45 | 0.46 | |
| Recall @0.30 | 0.88 | 0.62 | |

Confusion matrix (calibrated LightGBM @0.30): TN=96, FP=44, FN=23, TP=37.

## Evaluation method
Stratified 60/20/20 split with a fixed seed. Validation set used for light LightGBM tuning
and to fit the calibrator; the **test set is touched only for final reporting**. The
logistic regression is the baseline the main model is compared against.

## Limitations & ethical considerations
- **Fairness:** Includes proxy/protected attributes; a production model would need a
  fairness audit and likely feature removal. No such audit is done here.
- **Threshold:** 0.30 reflects the higher cost of missing a default (false negative); the
  correct value is a business decision.
- **Generalisation:** Single small dataset; not representative of any real loan book.

## Caveats
**Not financial advice and not a credit-decision system.** Outputs are illustrative only
and must not be used to make decisions about real people.
