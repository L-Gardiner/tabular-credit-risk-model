"""FastAPI inference service.

Loads the trained pipeline once at startup (via the cached ``load_model``) so
requests never trigger training. Pydantic v2 schemas validate the borrower
payload and define the OpenAPI docs at ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from credit_risk import __version__
from credit_risk.predict import PredictionRequest, PredictionResponse, load_model, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the model cache at startup; fail fast if the artifact is missing.
    load_model()
    yield


app = FastAPI(
    title="tabular-credit-risk-model",
    version=__version__,
    description="Predicts the probability that a borrower defaults, with a risk band.",
    lifespan=lifespan,
)


@app.get("/")
def root():
    """Redirect root to interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(request: PredictionRequest) -> PredictionResponse:
    return predict(request)
