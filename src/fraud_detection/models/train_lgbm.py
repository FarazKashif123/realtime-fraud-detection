"""Train a LightGBM model and tune its settings with Optuna.

LightGBM builds hundreds of small decision trees one after another, each
one fixing the mistakes of the previous ones ("gradient boosting").
Optuna tries many combinations of settings and keeps the one with the best
PR-AUC on the validation set. The test set is NOT touched here.
"""

from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import optuna
import pandas as pd

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, TARGET
from fraud_detection.models.metrics import evaluate
from fraud_detection.tracking import log_run

logger = logging.getLogger(__name__)
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"
SEED = 42
N_TRIALS = 30

FIXED_PARAMS = {
    "objective": "binary",
    "n_estimators": 2000,  # upper limit; early stopping picks the real number
    "random_state": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": 4,
    "verbose": -1,
}


def suggest_params(trial: optuna.Trial) -> dict:
    """The search space: which settings Optuna may try, and in what range."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 50.0, log=True),
    }


def fit(params: dict, X_train, y_train, X_val, y_val) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**FIXED_PARAMS, **params)
    model.fit(
        X_train,
        y_train,
        eval_X=(X_val,),
        eval_y=(y_val,),
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    def objective(trial: optuna.Trial) -> float:
        model = fit(suggest_params(trial), X_train, y_train, X_val, y_val)
        score = evaluate(y_val, model.predict_proba(X_val)[:, 1])["pr_auc"]
        logger.info("Trial %2d: PR-AUC %.4f", trial.number, score)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)

    best = {**study.best_params, "subsample_freq": 1}
    model = fit(best, X_train, y_train, X_val, y_val)
    metrics = evaluate(y_val, model.predict_proba(X_val)[:, 1])
    logger.info("Best trial %d, %d trees", study.best_trial.number, model.best_iteration_)
    logger.info(
        "Validation PR-AUC %.4f | caught %d, false alarms %d, missed %d (threshold 0.5)",
        metrics["pr_auc"],
        metrics["frauds_caught"],
        metrics["false_alarms"],
        metrics["frauds_missed"],
    )

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "lgbm.joblib")
    with open(REPORT_DIR / "lgbm_results.json", "w", encoding="utf-8") as f:
        json.dump({"best_params": best, "val_metrics": metrics}, f, indent=2)
    logger.info("Saved model to %s", MODEL_DIR / "lgbm.joblib")

    log_run(
        "lightgbm_optuna",
        {**best, "n_trees": model.best_iteration_, "n_trials": N_TRIALS},
        metrics,
        model_path=MODEL_DIR / "lgbm.joblib",
    )
    logger.info("Logged run to MLflow")


if __name__ == "__main__":
    main()
