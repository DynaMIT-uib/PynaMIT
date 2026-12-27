"""Analytic controls for the finite wind history on a causal contour."""

import numpy as np
import pytest
from experiments.gap_native.boris_pulse import invert, pulse_spectrum
from scipy.integrate import quad_vec

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_compact_pulse():
    """Integral and complex spectrum of a smooth finite wind."""
    s = 0.03 + 1j * np.array([0, 0.071, np.pi / 30, np.pi / 10, 0.5, 1.7])
    exact, _ = quad_vec(lambda t: np.sin(np.pi * t / 60) ** 6 * np.exp(-s * t), 0.0, 60.0)
    np.testing.assert_allclose(pulse_spectrum(s), exact, atol=1e-13)


def test_fractional_delay_and_derivative():
    """Recover a delayed launch and its rate without a precursor."""
    time = np.arange(-10, 130.25, 0.25)
    s = 21 / 640 + 2j * np.pi * np.fft.rfftfreq(640, 1.0)
    lag = 31.73
    phase = np.pi * np.clip((time - lag) / 60, 0, 1)
    expected = np.sin(phase) ** 6
    derivative = np.pi / 10 * np.sin(phase) ** 5 * np.cos(phase)
    delayed = np.exp(-s * lag)
    values = invert(s, np.stack((delayed, s * delayed), axis=1), time)
    np.testing.assert_allclose(values[:, 0], expected, atol=1e-8)
    np.testing.assert_allclose(values[:, 1], derivative, atol=3e-8)
    assert abs(values[time < lag, 0]).max() < 1e-8
