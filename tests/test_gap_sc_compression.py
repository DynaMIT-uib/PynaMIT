"""Check the common compression test on independent small systems."""

import numpy as np
import pytest
from experiments.gap_native.sc_compression import (
    delayed_rates,
    filter_change,
    match_increments,
    projection_ceiling,
)
from experiments.gap_native.sc_ground import rates
from scipy.signal import lfilter


def test_common_transfer():
    """Recover a signed echo and commute it with an unrelated load."""
    x = np.r_[17.0, 20.0, 19.0, 21.0, 22.0, 21.0, 20.0]
    kernel = [1.1, -0.2, 0.7]
    y = 5 + lfilter(kernel, [1.0], x - x[0])
    taps = match_increments(x, y)
    np.testing.assert_allclose(taps, np.r_[kernel, 0, 0, 0], atol=1e-13)
    signal = np.arange(42.0).reshape(3, 14) ** 2
    response = lfilter([0.7, -0.3], [1.0, -0.6], signal - signal[:, :1])
    expected = lfilter([0.7, -0.3], [1.0, -0.6], filter_change(signal, taps, 2))
    np.testing.assert_allclose(filter_change(response, taps, 2), expected, atol=1e-12)
    with pytest.raises(ValueError):
        match_increments([1, 1, 2], [1, 2, 3])


def test_delayed_rates():
    """The delay matrix agrees with filtering before differencing."""
    times = np.arange(0, 101, 5)
    x = np.random.default_rng(7).normal(size=(4, 2, len(times)))
    centers = np.arange(15, 96)
    H = delayed_rates(times, x, centers, 5, spacing=10)
    taps = np.linspace(1, -1, 10)
    expected = rates(times + 5, filter_change(x, taps, 2), centers)
    np.testing.assert_allclose(H @ taps, expected, atol=1e-14)


def test_projection_ceiling():
    """Compare the bound with a direct search on the QR circle."""
    rng = np.random.default_rng(55)
    H = rng.normal(size=(3, 2, 23, 2))
    g = rng.normal(size=H.shape[:-1])
    A = rng.normal(size=(2, 23, 2))
    y = rng.normal(size=(2, 23))
    limit = projection_ceiling(H, g, A, y)
    Q, R = np.linalg.qr(H.reshape(-1, 2))
    z = Q.T @ g.ravel()
    angle = np.linspace(0, 2 * np.pi, 1501)
    rhs = z[:, None] + np.linalg.norm(R[:, 0] - z) * np.stack([np.cos(angle), np.sin(angle)])
    coeff = np.linalg.solve(R, rhs)
    v = (A[0] + 1j * A[1]) @ coeff
    for ref in [y, y[::-1], np.stack([y[1], -y[0]])]:
        assert projection_ceiling(H, g, A, ref) == pytest.approx(limit)
        score = abs((ref[0] - 1j * ref[1]) @ v) / np.sum(ref**2)
        assert score.max() <= limit + 1e-12
    with pytest.raises(ValueError):
        projection_ceiling(H, g, A, y, budget=0)
    with pytest.raises(ValueError):
        projection_ceiling(H * 0, g, A, y)


def test_one_dimensional_tight_case():
    """An identical column and observation saturate the bound."""
    y = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    assert projection_ceiling(y[..., None], y, y[..., None], y) == pytest.approx(1)
