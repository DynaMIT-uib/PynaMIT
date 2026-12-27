"""Forecast and delay controls on synthetic paired wave histories."""

import numpy as np
import pytest
from experiments.gap_native.mage_return_observed import compare, return_signals

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("count", [8, 32])
def test_uniform_return_forecast(count):
    """Test a matched line with integer and fractional 10 s lags."""
    tau = np.linspace(0, [20.0, 35.0], 129).T
    outgoing = np.random.default_rng(13).normal(size=(90, 2, 2))
    result = return_signals(outgoing, tau, np.ones_like(tau), count=count)
    expected = np.zeros_like(outgoing)
    expected[2:, 0] = outgoing[:-2, 0, ::-1]
    expected[3:, 1] = outgoing[:-3, 1, ::-1] / 2
    expected[4:, 1] += outgoing[:-4, 1, ::-1] / 2
    for name in ("past", "full", "pure_delay"):
        np.testing.assert_allclose(result[name], expected, atol=1e-13)
    np.testing.assert_allclose(result["same_end"], expected[..., ::-1], atol=1e-13)
    np.testing.assert_allclose(result["late"][1:], expected[:-1], atol=1e-13)
    scores = compare(expected, result)
    assert scores["past"]["relative"] < 1e-13
    assert scores["now"]["relative"] == pytest.approx(1)


def test_forecast_excludes_prompt_reflection():
    """A new pulse may change the diagnostic but not the forecast."""
    tau = np.linspace(0, 20, 129)[None, :]
    Y = 1 + tau / 5
    outgoing = np.zeros((30, 1, 2))
    outgoing[10, 0, 0] = 1
    result = return_signals(outgoing, tau, Y, count=32)
    np.testing.assert_allclose(result["past"][:11], 0, atol=1e-13)
    assert result["full"][10, 0, 0] < 0
    np.testing.assert_allclose(result["full"][:12, 0, 1], 0, atol=1e-13)
    assert result["past"][12, 0, 1] > 0
