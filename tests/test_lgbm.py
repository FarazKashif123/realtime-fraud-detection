import numpy as np
import optuna
import pandas as pd

from fraud_detection.models.train_lgbm import fit, suggest_params


def toy_data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=n) > 1.5).astype(int))
    return X, y


def test_fit_returns_probabilities():
    X, y = toy_data()
    params = suggest_params(
        optuna.trial.FixedTrial(
            {
                "learning_rate": 0.1,
                "num_leaves": 8,
                "min_child_samples": 10,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
                "scale_pos_weight": 1.0,
            }
        )
    )
    model = fit(params, X[:300], y[:300], X[300:], y[300:])
    proba = model.predict_proba(X[300:])[:, 1]
    assert proba.shape == (100,)
    assert ((proba >= 0) & (proba <= 1)).all()
