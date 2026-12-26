"""Pick the fraud cutoff by business cost, then take the final exam on TEST.

The model outputs a fraud probability. We must decide above which value we
block a payment. Instead of the default 0.5, we choose the cutoff that loses
the least money on the validation set:

    total cost = missed frauds x COST_MISSED_FRAUD + false alarms x COST_FALSE_ALARM

Then, and only then, we score the untouched test set once.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, TARGET
from fraud_detection.models.metrics import evaluate
from fraud_detection.tracking import log_run

logger = logging.getLogger(__name__)
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "lgbm.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"

# Business assumptions (in euros, the dataset's currency). Change them and rerun.
COST_MISSED_FRAUD = 100.0  # money lost when a fraud goes through
COST_FALSE_ALARM = 5.0  # support call + annoyed customer when we block a real payment


def total_cost(y_true, scores, threshold: float) -> float:
    m = evaluate(y_true, scores, threshold)
    return m["frauds_missed"] * COST_MISSED_FRAUD + m["false_alarms"] * COST_FALSE_ALARM


def best_threshold(y_true, scores) -> float:
    """Try 999 cutoffs between 0.001 and 0.999 and keep the cheapest one."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    candidates = np.linspace(0.001, 0.999, 999)
    # With sorted scores, one binary search per cutoff counts how many fall below it,
    # so the PR and ROC curves are not recomputed 999 times just to get two counts.
    fraud = np.sort(scores[y_true == 1])
    legit = np.sort(scores[y_true == 0])
    missed = np.searchsorted(fraud, candidates, side="left")
    false_alarms = len(legit) - np.searchsorted(legit, candidates, side="left")
    costs = missed * COST_MISSED_FRAUD + false_alarms * COST_FALSE_ALARM
    return float(candidates[int(np.argmin(costs))])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    model = joblib.load(MODEL_PATH)
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    test = pd.read_parquet(DATA_DIR / "test.parquet")
    val_scores = model.predict_proba(val[FEATURES])[:, 1]
    test_scores = model.predict_proba(test[FEATURES])[:, 1]

    threshold = best_threshold(val[TARGET], val_scores)
    logger.info("Cheapest cutoff on validation: %.3f", threshold)

    results = {}
    for name, df, scores in [("val", val, val_scores), ("test", test, test_scores)]:
        for label, t in [("default_0.5", 0.5), ("cost_based", threshold)]:
            m = evaluate(df[TARGET], scores, t)
            m["cost"] = total_cost(df[TARGET], scores, t)
            results[f"{name}_{label}"] = m

    table = pd.DataFrame(results).T
    cols = [
        "pr_auc",
        "recall",
        "precision",
        "frauds_caught",
        "false_alarms",
        "frauds_missed",
        "cost",
    ]
    print(f"\nCost of a missed fraud = {COST_MISSED_FRAUD}, of a false alarm = {COST_FALSE_ALARM}")
    print(f"Chosen cutoff = {threshold:.3f}\n")
    print(table[cols].round(3).to_string())

    REPORT_DIR.mkdir(exist_ok=True)
    with open(REPORT_DIR / "threshold_results.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "results": results}, f, indent=2)
    test_metrics = {f"test_{k}": v for k, v in results["test_cost_based"].items()}
    log_run("lightgbm_cost_threshold", {"threshold": threshold}, test_metrics)
    logger.info("Saved %s", REPORT_DIR / "threshold_results.json")


if __name__ == "__main__":
    main()
