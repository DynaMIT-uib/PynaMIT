"""Two-station frequency tests with a common uncertain driver."""

import numpy as np
import pytest
from experiments.gap_native.sc_pair_response import pair_loss

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_projection_by_least_squares():
    """Fit a different complex amplitude per bin independently."""
    rng = np.random.default_rng(32)
    m = rng.normal(size=(9, 2)) + 1j * rng.normal(size=(9, 2))
    m[0] = 0
    o = rng.normal(size=(3, 9, 2)) + 1j * rng.normal(size=(3, 9, 2))
    expected = []
    for event in o:
        e = 0.0
        for b, a in zip(event, m, strict=True):
            x = np.linalg.lstsq(a[:, None], b, rcond=None)[0]
            e += np.linalg.norm(b - x * a) ** 2
        expected.append(e / np.linalg.norm(event) ** 2)
    np.testing.assert_allclose(pair_loss(o, m), expected, atol=1e-14)
    np.testing.assert_allclose(pair_loss(o[..., ::-1], m[:, ::-1]), expected)


def test_pulse_distortion():
    """Preserve differential phase through a shared delay and filter."""
    s = 2j * np.pi * np.arange(60) / 240
    m = np.stack((1.25 / (1 + 20 * s), np.ones_like(s)), axis=-1)
    obs = m * (np.exp(-37 * s) / (1 + 5 * s))[:, None]
    assert pair_loss(obs, m) < 1e-28
    assert pair_loss(obs, m.conj()) > 0.1
    assert pair_loss(obs, np.zeros_like(m)) == pytest.approx(1)
    assert pair_loss(obs, 1.0e-240 * m) < 1e-28


def test_nulls():
    """A node at either station is a legitimate measurement."""
    x = np.eye(2)
    assert pair_loss(x, x) == 0
    assert pair_loss(x, x[::-1]) == 1
    with pytest.raises(ValueError):
        pair_loss(np.zeros_like(x), x)
    with pytest.raises(ValueError):
        pair_loss(x, x[:1])
    with pytest.raises(ValueError):
        pair_loss(x, np.full_like(x, np.nan))


def test_loss_with_integer_counts():
    """Guard against overflow of squared integer counts."""
    y = np.array([[1000, 2000], [3000, 0]], dtype=np.int16)
    m = np.array([[1, 2], [0, 1]])
    assert pair_loss(y, m) == pytest.approx(9 / 14)


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-315])
def test_loss_invariant_to_units_and_prediction_normalization(scale):
    """Check independent unit changes on both signals."""
    y = np.array([[1j, 2j], [3.0, 0], [0, 4j]])
    m = np.array([[1.0, 2.0], [0, 1j], [0, 0]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for a, b in [(scale, 1.0), (1.0, scale), (scale, scale)]:
            assert pair_loss(a * y, b * m) == pytest.approx(25 / 30)
