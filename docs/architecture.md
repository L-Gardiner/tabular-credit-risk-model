# Architecture

## Diagram
```mermaid
flowchart LR
    A["german.data (UCI download)"] --> B["data.py: decode + stratified split"]
    B --> C["features.py: scale + one-hot"]
    C --> D["train.py: LightGBM + calibration"]
    D --> E[("models/pipeline.joblib")]
    D --> F["docs/metrics.json + docs/img/*.png"]
    E --> G["predict.py: prob + risk band"]
    G --> H["api.py FastAPI / app.py Streamlit"]
```

## Components
- **Data layer (`data.py`):** Downloads the raw file, decodes coded categoricals into
  readable labels, defines the `BorrowerFeatures` Pydantic schema, and produces a
  stratified 60/20/20 split.
- **Feature layer (`features.py`):** A `ColumnTransformer` — `StandardScaler` for numeric
  features, one-hot (`handle_unknown="ignore"`) for categoricals.
- **Model layer (`train.py` / `evaluate.py`):** Builds the logistic baseline and the
  LightGBM pipeline, calibrates LightGBM on the validation set, evaluates on the held-out
  test set, and persists the artifact, metrics and plots.
- **Serving layer (`predict.py` / `api.py` / `app.py`):** Loads the artifact once (cached),
  returns `P(default)`, a risk band and the model version. FastAPI exposes `/health` and
  `/predict`; Streamlit provides a form-based demo.

## Data flow
Raw download → decode + split → fit preprocessing **on train only** → fit model → calibrate
on validation → evaluate on test → save pipeline → load once at API/app startup → validated
request → `predict_proba` → probability + risk band + model version.

## Key decisions
- **One Pipeline, fit on train only** — guarantees no leakage and that the same object
  trains, evaluates and serves.
- **Calibration over raw scores** — credit risk is about probabilities; Platt scaling on a
  held-out validation set improves reliability without retraining the model.
- **Pydantic v2 schema** — strong validation at the boundary (constrained numerics,
  `Literal` categoricals) and free OpenAPI docs.
- **Threshold < 0.5** — encodes the cost asymmetry of missing a default.
