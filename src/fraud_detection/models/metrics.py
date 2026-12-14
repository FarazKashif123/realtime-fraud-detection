"""Metrics that make sense for rare-event problems like fraud."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_precision(y_true, scores, min_precision: float) -> float:
    """Highest recall reachable while keeping precision >= ``min_precision``."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def evaluate(y_true, scores, threshold: float = 0.5) -> dict[str, float]:
    """Summarise a model's scores on one dataset."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred = scores >= threshold
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_p50": recall_at_precision(y_true, scores, 0.5),
        "recall_at_p80": recall_at_precision(y_true, scores, 0.8),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "frauds_caught": tp,
        "false_alarms": fp,
        "frauds_missed": fn,
    }
