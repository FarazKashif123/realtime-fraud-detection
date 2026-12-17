import numpy as np

from fraud_detection.monitoring.drift import psi, status


def test_same_distribution_has_tiny_psi():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20_000), rng.normal(size=20_000)
    assert psi(a, b) < 0.01


def test_shifted_distribution_has_high_psi():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20_000), rng.normal(loc=1.0, size=20_000)
    assert status(psi(a, b)) == "high"
