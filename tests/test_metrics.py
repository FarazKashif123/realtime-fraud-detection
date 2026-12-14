import numpy as np
import pytest

from fraud_detection.models.metrics import evaluate, recall_at_precision

Y = np.array([0, 0, 0, 0, 1, 1])


def test_perfect_model():
    scores = np.array([0.1, 0.2, 0.1, 0.3, 0.9, 0.8])
    m = evaluate(Y, scores)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["frauds_caught"] == 2
    assert m["false_alarms"] == 0
    assert m["frauds_missed"] == 0


def test_counts_at_threshold():
    scores = np.array([0.1, 0.6, 0.1, 0.1, 0.9, 0.2])  # 1 false alarm, 1 miss
    m = evaluate(Y, scores)
    assert (m["frauds_caught"], m["false_alarms"], m["frauds_missed"]) == (1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_recall_at_precision():
    scores = np.array([0.1, 0.2, 0.1, 0.95, 0.9, 0.8])  # top score is a false alarm
    assert recall_at_precision(Y, scores, 0.6) == pytest.approx(1.0)
    assert recall_at_precision(Y, scores, 0.99) == pytest.approx(0.0)
