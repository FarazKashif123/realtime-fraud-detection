"""Real-time fraud scoring API.

Run it with:  uvicorn fraud_detection.api.app:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.

POST /predict takes one transaction and answers within milliseconds with the
fraud probability, the decision (using the cost-based cutoff from Day 6) and
the top reasons behind the score (SHAP values from Day 7).
"""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, create_model

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, PCA_FEATURES
from fraud_detection.models.explain import explain_one

MODEL_PATH = PROJECT_ROOT / "models" / "lgbm.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "reports" / "threshold_results.json"

# Request body: Time, V1..V28, Amount. Built in a loop instead of typing 28 fields.
Transaction = create_model(
    "Transaction",
    Time=(float, Field(ge=0, description="Seconds since the first transaction")),
    **{v: (float, 0.0) for v in PCA_FEATURES},
    Amount=(float, Field(ge=0, description="Transaction amount")),
)


class Reason(BaseModel):
    feature: str
    value: float
    impact: float
    direction: str


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    top_reasons: list[Reason]


@lru_cache
def load_model():
    """Load the model and cutoff once, on the first request, then reuse them."""
    model = joblib.load(MODEL_PATH)
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        threshold = json.load(f)["threshold"]
    return model, threshold


app = FastAPI(title="Real-Time Fraud Detection API", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> Prediction:  # type: ignore[valid-type]
    model, threshold = load_model()
    row = pd.DataFrame([tx.model_dump()])[FEATURES]
    proba = float(model.predict_proba(row)[0, 1])
    return Prediction(
        fraud_probability=proba,
        is_fraud=proba >= threshold,
        threshold=threshold,
        top_reasons=explain_one(model, row, top_k=3),
    )
