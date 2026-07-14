# tabular-credit-risk-model

![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/ui-Streamlit-FF4B4B)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)
![Domain](https://img.shields.io/badge/domain-tabular--ml-purple)
![License](https://img.shields.io/badge/license-MIT-green)

> A credit-risk classifier that predicts the probability a borrower defaults, with
> calibrated probabilities and a risk band, served behind a FastAPI endpoint.

> **Not a real credit-decision system.** This uses a public benchmark dataset for
> reproducibility and portfolio demonstration only. See [Limitations](#8-limitations).

## 1. Project summary
End-to-end tabular ML on the UCI German Credit dataset: EDA → a logistic-regression
baseline → a LightGBM model → probability **calibration** → honest held-out evaluation →
a typed FastAPI service and a Streamlit demo. The same `scikit-learn` `Pipeline` trains,
evaluates and serves.

## 2. Problem statement
Lenders need a *probability* of default, not just a yes/no label, because the decision
threshold depends on business cost (a missed default is far more expensive than a false
alarm). This project predicts `P(default)` and maps it to a low/medium/high risk band.

## 3. Dataset / source
UCI / Statlog **German Credit** — 1,000 rows, 20 features, binary good/bad target
(~30% default). Public, well-documented, runs in seconds. The raw file is **not
committed**; it is fetched on demand. Details + license in [`data/README.md`](data/README.md).

## 4. Approach
A clear baseline → improvement narrative (see [`docs/experiment_log.md`](docs/experiment_log.md)):

1. **EDA** — class balance, types, missingness, distributions, correlations
   ([`notebooks/eda.ipynb`](notebooks/eda.ipynb)).
2. **Logistic-regression baseline** — interpretable reference point (balanced classes).
3. **LightGBM** — the main model (lightly regularised; light tuning on the validation set).
4. **Calibration** — Platt scaling (`CalibratedClassifierCV` + `FrozenEstimator`) fit on
   the validation set; improves the Brier score and the reliability curve.
5. **Feature importance** — LightGBM gain-based importance (top features: credit amount,
   age, duration, checking-account status, credit history).

## 5. Model / pipeline architecture
`ColumnTransformer` (StandardScaler for numerics + one-hot for categoricals) → estimator,
wrapped in a single `Pipeline` so preprocessing is fit on **train only** (no leakage) and
the exact same object serves predictions. See [`docs/architecture.md`](docs/architecture.md).

## 6. How to run locally
```bash
uv sync
make check          # ruff + pyright + pytest
make train          # downloads data, trains, writes models/ + docs/metrics.json + docs/img/
make run-api        # FastAPI root redirects to Swagger docs at http://127.0.0.1:8000/docs
make run-app        # Streamlit demo
```
Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' \
  -d '{"duration_months":24,"credit_amount":3500,"installment_rate":2,"residence_since":2,
       "age_years":35,"existing_credits":1,"num_dependents":1,"checking_status":"<0 DM",
       "credit_history":"existing paid","purpose":"radio/tv","savings_status":"<100 DM",
       "employment_since":"1-4 yrs","personal_status_sex":"male single","other_debtors":"none",
       "property_type":"real estate","other_installment_plans":"none","housing":"own",
       "job":"skilled","telephone":"none","foreign_worker":"yes"}'
```

## 7. Results
Held-out **test set** (n=200), metrics at decision threshold **0.30** (chosen below 0.5
to reflect credit-risk cost asymmetry). Honest numbers, not cherry-picked.

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression (baseline) | **0.790** | **0.622** | 0.188 | 0.45 | 0.88 |
| LightGBM (uncalibrated) | 0.755 | 0.539 | 0.195 | 0.44 | 0.80 |
| LightGBM (calibrated) | 0.755 | 0.539 | **0.185** | 0.46 | 0.62 |

**Honest finding:** on this small dataset the regularised logistic baseline is *as strong
as or stronger than* LightGBM on the test split — the gap (≈0.03 ROC-AUC) is within
sampling noise for n=200, and confirms that linear models are a genuinely competitive
baseline on German Credit. **Calibration** lowers the Brier score (0.195 → 0.185) and
tightens the reliability curve, which is the point that matters most for a probability
model. Full numbers in [`docs/metrics.json`](docs/metrics.json); decisions in the
[experiment log](docs/experiment_log.md) and [model card](docs/model_card.md).

| Calibration | ROC | PR | Confusion @0.30 |
|---|---|---|---|
| ![calibration](docs/img/calibration_curve.png) | ![roc](docs/img/roc_curve.png) | ![pr](docs/img/pr_curve.png) | ![confusion](docs/img/confusion_matrix.png) |

## 8. Limitations
- **Not a production credit system.** Public benchmark data; no real underwriting policy,
  monitoring, or regulatory controls.
- **Fairness / proxy features.** `personal_status_sex` and `foreign_worker` are
  protected/proxy attributes; using them is acceptable for a benchmark demo but would
  require a fairness review and likely removal in production.
- **Threshold depends on business cost.** 0.30 is illustrative; the right value comes from
  the cost of false negatives vs false positives.
- **Small data.** 1,000 rows → a 200-row test set has wide confidence intervals; treat
  model-to-model differences cautiously.

## 9. Future improvements
SHAP explanations; fairness analysis across protected attributes; threshold optimisation
by business cost; native-categorical LightGBM; MLflow tracking; a batch-scoring endpoint.

## 10. What this project demonstrates to employers
- **Tabular ML fundamentals** — baseline → model → calibration → honest, leakage-free
  evaluation with the right metrics (ROC-AUC, PR-AUC, Brier, calibration curve).
- **DS → MLE bridge** — one `sklearn` Pipeline that trains, evaluates *and* serves;
  artifact persisted with `joblib` and loaded once at startup.
- **Shipping a model as a service** — typed Pydantic v2 schemas, FastAPI with OpenAPI docs,
  a Streamlit demo, tests (incl. `TestClient`), and a green `ruff + pyright + pytest` gate in CI.

## License
MIT.
