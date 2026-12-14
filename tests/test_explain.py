import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud_detection.data.validate import FEATURES
from fraud_detection.models.explain import explain_one, shap_values


def tiny_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, len(FEATURES))), columns=FEATURES)
    y = (X["V14"] < -1).astype(int)  # fraud depends only on V14
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
    return model, X


def test_shap_values_add_up_to_model_output():
    model, X = tiny_model()
    shap_df = shap_values(model, X.head(5))
    raw = model.predict(X.head(5)[FEATURES], raw_score=True)
    bias = model.booster_.predict(X.head(5)[FEATURES], pred_contrib=True)[:, -1]
    assert np.allclose(shap_df.sum(axis=1) + bias, raw)


def test_explain_one_finds_the_real_driver():
    model, X = tiny_model()
    reasons = explain_one(model, X.head(1), top_k=3)
    assert reasons[0]["feature"] == "V14"
    assert len(reasons) == 3
