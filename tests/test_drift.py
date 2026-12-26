import numpy as np
import pytest

from fraud_detection.monitoring.drift import psi, status


def test_same_distribution_has_tiny_psi():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20_000), rng.normal(size=20_000)
    assert psi(a, b) < 0.01


def test_shifted_distribution_has_high_psi():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20_000), rng.normal(loc=1.0, size=20_000)
    assert status(psi(a, b)) == "high"


def test_constant_reference_detects_change():
    ref = np.zeros(100)
    assert psi(ref, np.zeros(50)) == pytest.approx(0.0)
    assert status(psi(ref, np.ones(50))) == "high"
    assert status(psi(ref, -np.ones(50))) == "high"


def test_empty_sample_rejected():
    with pytest.raises(ValueError):
        psi(np.array([]), np.ones(10))
    with pytest.raises(ValueError):
        psi(np.ones(10), np.array([]))
