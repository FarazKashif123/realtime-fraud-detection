"""Train simple baseline models and compare them on the validation set.

Baselines tell us what "good" means. Any fancy model later must beat these.
"""

from __future__ import annotations

import json
import logging

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, TARGET
from fraud_detection.models.metrics import evaluate
from fraud_detection.tracking import log_run

logger = logging.getLogger(__name__)
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"


def build_models() -> dict:
    return {
        # Always predicts "normal": the 99.8%-accuracy trap.
        "always_normal": DummyClassifier(strategy="prior"),
        # Linear model; class_weight makes each fraud count ~500x more.
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        # Many decision trees voting together; captures non-linear patterns.
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    results = {}
    for name, model in build_models().items():
        logger.info("Training %s ...", name)
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_val)[:, 1]
        results[name] = evaluate(y_val, scores)
        accuracy = ((scores >= 0.5) == y_val).mean()
        results[name]["accuracy"] = float(accuracy)
        log_run(name, {"model_type": type(model).__name__}, results[name])

    table = pd.DataFrame(results).T
    cols = ["accuracy", "pr_auc", "recall_at_p50", "frauds_caught", "false_alarms", "frauds_missed"]
    print(f"\nValidation set: {len(val)} transactions, {int(y_val.sum())} fraud\n")
    print(table[cols].round(3).to_string())

    REPORT_DIR.mkdir(exist_ok=True)
    with open(REPORT_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved %s", REPORT_DIR / "baseline_metrics.json")


if __name__ == "__main__":
    main()
