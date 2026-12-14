import numpy as np

from fraud_detection.models.threshold import best_threshold, total_cost

Y = np.array([0, 0, 0, 0, 1, 1])
SCORES = np.array([0.05, 0.10, 0.20, 0.30, 0.25, 0.90])


def test_cost_counts_misses_and_false_alarms():
    # Cutoff 0.5: one fraud missed (0.25), no false alarms -> 1 x 100
    assert total_cost(Y, SCORES, 0.5) == 100.0


def test_best_threshold_catches_cheap_fraud():
    # Lowering the cutoff to catch the 0.25 fraud costs one false alarm (0.30),
    # which is far cheaper than missing a fraud, so the cutoff must go below 0.25.
    t = best_threshold(Y, SCORES)
    assert t <= 0.25
    assert total_cost(Y, SCORES, t) <= 5.0
