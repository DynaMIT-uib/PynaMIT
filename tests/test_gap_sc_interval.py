"""Analytic interval transforms at a causal dynamical boundary."""

import numpy as np
import pytest
from experiments.gap_native.sc_interval import interval_weights, ramp_weights, timing_bounds

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_against_direct_integration():
    """Check reversals, onset and the constant tail separately."""
    s = np.array([0.007, 0.007 + 0.08j, 0.05 + 1.5j])
    f = np.array([[0.1, 0.4, 0.4, 0.1], [-0.25, 0.75, 0.75, -0.25]])
    x, w = np.polynomial.legendre.leggauss(20)
    knots = np.arange(5) * 2.5
    t = knots[:-1, None] + (1 + x) * 1.25
    expected = []
    for j, fractions in enumerate(f):
        y = np.interp(t, knots, np.r_[0, np.cumsum(fractions)])
        a = np.exp(-s[:, None, None] * (t + j * 10))
        pulse = (a * y * w * 1.25).sum(axis=(1, 2))
        expected.append(pulse + np.exp(-s * (j + 1) * 10) / s)
    np.testing.assert_allclose(interval_weights(s, 10, f), np.stack(expected, axis=1), rtol=2e-13)


def test_linear_ramp_and_endpoint_conservation():
    """Moving a rise to either half recovers the same average."""
    s = np.array([1e-12, 0.003 + 0.17j, 5 + 6j])
    weights = ramp_weights(s, 10, [[1, 0], [0, 1]])
    ramp = -np.expm1(-10 * s) / (10 * s * s)
    np.testing.assert_allclose(weights.mean(1), ramp, rtol=1e-14)
    np.testing.assert_allclose(weights[:, 1], weights[:, 0] * np.exp(-s * 5), rtol=1e-14)
    np.testing.assert_allclose(ramp_weights(s, 10, [[0.25] * 4])[:, 0], ramp, rtol=1e-14)


def test_delayed_relaxation():
    """Invert the response of a delayed first-order relaxation."""
    period = 320
    s = (16 + 2j * np.pi * np.arange(2560)) / period
    h = 10
    delay = 7
    tau = 6
    response = np.exp(-s * delay) / (1 + s * tau)
    steps = [2.0, -3.0, 4.0]
    y = response * (interval_weights(s, h, [[0.5, 0.5]] * 3) @ steps)
    t = np.arange(1, 78, 2)
    inverse = (2 * np.real(np.exp(np.outer(t, s)) @ y) - np.exp(t * s[0]) * y[0]) / period

    def ramp(x):
        p = np.maximum(x, 0)
        return p + tau * np.expm1(-p / tau)

    exact = sum(
        a * (ramp(t - delay - j * h) - ramp(t - delay - (j + 1) * h)) / h
        for j, a in enumerate(steps)
    )
    np.testing.assert_allclose(inverse.real, exact, atol=6e-6)


@pytest.mark.parametrize(
    ("s", "seconds", "rows"),
    [([0], 1, [[1]]), ([1j], 2, [[1]]), ([1], -1, [[1]]), ([1], 2, [[0.2, 0.1]]), ([1], 1, [1])],
)
def test_invalid_ramps(s, seconds, rows):
    """Reject noncausal frequencies and malformed intervals."""
    with pytest.raises(ValueError):
        interval_weights(s, seconds, rows)


def test_first_and_second_order_timing():
    """Check the exact transfer ratios for two ramp shapes."""
    s = np.array([0.004, 0.02 + 0.09j, 0.01 + 0.43j])
    base, early, center = ramp_weights(s, 10, [[0.25] * 4, [0.5, 0.5, 0, 0], [0, 0.5, 0.5, 0]]).T
    np.testing.assert_allclose(early / base, 1 + np.tanh(2.5 * s), rtol=1e-13)
    np.testing.assert_allclose(center / base, 1 / np.cosh(2.5 * s), rtol=1e-13)


def test_independent_timing_bound():
    """Verify the optimum and the early stopping certificate."""
    # Two independent changes saturate different faces. The last
    # component cannot be changed by any choice of temporal profile.
    a = np.array([[1, 0, 0], [0, 2, 0]])
    profiles = np.stack((a, -a), axis=1)
    y = np.array([0.5, -3, 2])
    lower, upper = timing_bounds(profiles, y)
    exact = 1 - 5 / (y @ y)
    assert lower <= exact + 1e-13 and upper >= exact - 1e-13
    assert upper - lower < 1e-6
    lo, hi = timing_bounds(profiles, y, iterations=1)
    assert lo <= exact <= hi
    assert timing_bounds(0 * profiles, y) == (0.0, 0.0)
    with pytest.raises(ValueError):
        timing_bounds(profiles, y * 0)


def test_one_timing_per_interval():
    """Keep simultaneous spatial components together."""
    # Contradictory station residuals. Giving each station its
    # own timing would incorrectly fit both exactly.
    a = [[[1, 1], [-1, -1]]]
    assert timing_bounds(a, [1, -1]) == (0.0, 0.0)
