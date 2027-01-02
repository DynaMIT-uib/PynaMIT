"""Checks for the cross-event timing analysis."""

import numpy as np
import pytest
from experiments.gap_native.sc_geography import matches, peak_times, predict_contrasts

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("width", [10, 20, 30, 40])
def test_delay(width):
    """Find the center of a smooth step, including a negative step."""
    t = np.arange(-210, 331)
    b = np.zeros((2, len(t), 2))
    b[:, :, 0] = 1000 + np.array([[1], [-1]]) * np.tanh((t - np.array([[20], [37]])) / 9)
    z = peak_times(t, b, width)
    np.testing.assert_array_equal(z["peak"], [20, 37])
    assert z["signed"][0] == 20 and z["signed_amplitude"][1] <= 0
    r = peak_times(t, b[:, :, ::-1], width)
    np.testing.assert_allclose(z["amplitude"], r["amplitude"])
    edge = np.tanh((30 + width / 2) / 9) - np.tanh((30 - width / 2) / 9)
    np.testing.assert_allclose(z["rival"], edge / width, atol=1e-12)


def test_pulse_switch():
    """Almost equal pulses can make the argmax jump by a minute."""
    t = np.arange(-210, 331)
    b = np.zeros((2, len(t), 2))
    b[:, :, 0] = np.tanh(t / 4) + np.array([[0.999], [1.001]]) * np.tanh((t - 60) / 4)
    z = peak_times(t, b)
    assert (z["rival"] > 0.998 * z["amplitude"]).all()
    np.testing.assert_array_equal(z["peak"], [0, 60])
    with pytest.raises(ValueError):
        peak_times(t[::2], b[:, ::2])
    with pytest.raises(ValueError):
        peak_times(t, b, 21)
    b[:, 0] = np.nan
    with pytest.raises(ValueError):
        peak_times(t, b)


def test_wrap():
    """Include midnight matches and all neighbors within one hour."""
    i, j = matches([23.5, 0.5, 23, 22], [True, False, False, False], [False, True, True, True])
    np.testing.assert_array_equal(i, [0, 0])
    np.testing.assert_array_equal(j, [1, 2])


def test_holdout():
    """Cancel common shifts and keep the test year separate."""
    e = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    c = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    t = 100 * e - 6 * c
    y, p = predict_contrasts(e, e, c, t)
    np.testing.assert_allclose(y, p, atol=1e-12)
    y2, p2 = predict_contrasts(e, e, c, t + 1234 * e)
    np.testing.assert_allclose(y2, y, atol=1e-12)
    np.testing.assert_allclose(p2, p, atol=1e-12)
    t[0] += 20
    _, p3 = predict_contrasts(e, e, c, t)
    np.testing.assert_allclose(p3[:3], p[:3], atol=1e-12)
    with pytest.raises(ValueError, match="disconnected"):
        predict_contrasts(e, e, np.arange(len(t)), t)
    with pytest.raises(ValueError, match="multiple"):
        predict_contrasts(e, c, c, t)
