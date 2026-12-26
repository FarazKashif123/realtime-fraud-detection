import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import app as api
from fraud_detection.data.validate import FEATURES


@pytest.fixture
def client(monkeypatch):
    # A tiny model so the test runs without the real trained model file.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, len(FEATURES))), columns=FEATURES)
    y = (X["V14"] < -1).astype(int)
    model = lgb.LGBMClassifier(n_estimators=20, verbose=-1, random_state=0).fit(X, y)
    monkeypatch.setattr(api, "load_model", lambda: (model, 0.5))
    return TestClient(api.app)


def transaction(**overrides):
    tx = {f: 0.0 for f in FEATURES}
    tx.update({"Time": 1000.0, "Amount": 50.0}, **overrides)
    return tx


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_flags_fraud_pattern(client):
    body = client.post("/predict", json=transaction(V14=-5.0)).json()
    assert body["is_fraud"] is True
    assert body["top_reasons"][0]["feature"] == "V14"


def test_predict_normal_transaction(client):
    body = client.post("/predict", json=transaction(V14=2.0)).json()
    assert body["is_fraud"] is False
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_negative_amount_rejected(client):
    assert client.post("/predict", json=transaction(Amount=-10.0)).status_code == 422


def test_unknown_field_rejected(client):
    # "v14" is a typo for "V14"; scoring it as V14=0 would hide a fraud.
    response = client.post("/predict", json={"Time": 1000.0, "Amount": 50.0, "v14": -5.0})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "v14"]


def test_fast_path_matches_predict_proba(client):
    # The one-call SHAP shortcut must give the same probability as predict_proba.
    model, _ = api.load_model()
    tx = transaction(V14=-3.0, V10=-2.0)
    row = pd.DataFrame([tx])[FEATURES]
    expected = float(model.predict_proba(row)[0, 1])
    proba, reasons = api.score_and_explain(model, row.to_numpy()[0])
    assert proba == pytest.approx(expected, abs=1e-9)
    assert len(reasons) == 3
