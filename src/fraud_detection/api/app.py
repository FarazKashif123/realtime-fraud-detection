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
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, PCA_FEATURES

MODEL_PATH = PROJECT_ROOT / "models" / "lgbm.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "reports" / "threshold_results.json"

# Request body: Time, V1..V28, Amount. Built in a loop instead of typing 28 fields.
# Unknown fields are refused: a typo like "v14" would otherwise be dropped and V14 scored as 0.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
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


def score_and_explain(model, values: np.ndarray, top_k: int = 3) -> tuple[float, list[dict]]:
    """Fraud probability and top reasons from ONE model call.

    pred_contrib=True returns a SHAP value per feature plus a bias term. Their sum is
    the model's raw score (log-odds), so the probability is just sigmoid(sum). That
    gives us the prediction and the explanation together, without a second pass
    through the trees and without building a pandas DataFrame per request.
    """
    contrib = model.booster_.predict(values.reshape(1, -1), pred_contrib=True)[0]
    proba = float(1.0 / (1.0 + np.exp(-contrib.sum())))
    shap = contrib[:-1]  # last column is the bias
    top = np.argsort(-np.abs(shap))[:top_k]
    reasons = [
        {
            "feature": FEATURES[i],
            "value": float(values[i]),
            "impact": float(shap[i]),
            "direction": "towards fraud" if shap[i] > 0 else "towards normal",
        }
        for i in top
    ]
    return proba, reasons


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> Prediction:  # type: ignore[valid-type]
    model, threshold = load_model()
    data = tx.model_dump()
    values = np.array([data[f] for f in FEATURES], dtype=np.float64)
    proba, reasons = score_and_explain(model, values)
    return Prediction(
        fraud_probability=proba,
        is_fraud=proba >= threshold,
        threshold=threshold,
        top_reasons=reasons,
    )
