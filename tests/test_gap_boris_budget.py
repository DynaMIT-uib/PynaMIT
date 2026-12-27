"""Fixed-state and speed-dependent tests of the Dong audit."""

import numpy as np
import pytest
from experiments.gap_native.boris_budget import (
    CA,
    RHO_UNIT,
    accounting,
    projected_inertia,
    rescale,
    shell_moments,
    spectral_projection,
    stability,
    waves,
)
from scipy.constants import c, mu_0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_signed_boris_contribution():
    """Projection is additive, while an RMS fraction is not."""
    q = np.array([[1.0, 0], [0, -1.0]] * 12)
    ortho = q[:, ::-1]
    b = 0.4 * q + 0.3 * ortho
    u = q - b
    zero = np.zeros_like(u)
    data = np.stack([q, q, q, zero, zero, zero, u, b], axis=-1)
    output = accounting(data)
    np.testing.assert_allclose(
        [output["boris"], output["local"], output["boris_size"], output["boris_cosine"]],
        [0.4, 0.6, 0.5, 0.8],
        atol=1e-14,
    )
    assert output["residual_logged"] < 1e-14
    assert output["residual_physical"] == pytest.approx((1 - (CA / c) ** 2) * 0.5)
    summary = stability(np.tile(data, (1, 3, 1)), block=6)
    np.testing.assert_allclose(summary["resampled"], 0.4, atol=1e-14)


def test_centered_velocity_derivative():
    """Force sign, units and exactness for a quintic drift."""
    times = np.arange(-3, 4) * 10.0
    samples = np.zeros((7, 1, 7))
    samples[:, 0, 2] = 1500  # nT along z
    samples[:, 0, 3] = 200  # particles per cubic cm
    samples[:, 0, 4] = (2 * times + 1e-5 * times**5) * 1e-3  # km/s along x
    weights = np.eye(3)
    projected = projected_inertia(weights, samples, times)
    B = 1.5e-6
    expected = np.array([200 * RHO_UNIT / B, B / (mu_0 * CA**2)])
    np.testing.assert_allclose(projected[:, 1], np.array([2.1, 1.6, 2.0])[:, None] * expected)
    np.testing.assert_allclose(projected[:, [0, 2]], 0)


def test_fixed_terminal_current_and_causality():
    """Launch an impulse on paired lines with unequal flight times."""
    B = 2e-6
    rho = B**2 / (mu_0 * CA**2)
    lengths = np.array([7.5, 14.5, 23.5]) * CA / np.sqrt(2)
    Y = np.ones((3, 17, 2)) * 2.5
    e = np.zeros((30, 3, 2, 2))
    e[3, :, 0, 0] = 1.0
    line = dict(
        rho_kg_m3=np.full((3, 17), rho),
        B_T=np.full((3, 17), B),
        ds_m=np.broadcast_to(lengths[:, None] / 16, (3, 16)),
        Y=Y,
        e=e,
        diff=e.copy(),
    )
    original = waves(line, CA, count=8, horizon=12)
    # The 7.5 s earlier-than-bin transmission splits over lags 0 and 1.
    np.testing.assert_allclose(original[3, 0, 0], [-2.5, 0, 0, 2.5 * 0.25], atol=1e-14)
    np.testing.assert_allclose(original[4, 0, 0, 2], 2.5 * 0.75, atol=1e-14)
    tau, admittance, magnetic = rescale(line, c)
    ratio = np.sqrt((1 + (CA / c) ** 2) / 2)
    np.testing.assert_allclose(tau[:, -1], ratio * lengths * np.sqrt(2) / CA)
    np.testing.assert_allclose(admittance, Y * ratio)
    np.testing.assert_allclose(magnetic, e / ratio)
    changed = waves(line, c, count=8, horizon=12)
    np.testing.assert_allclose(changed[..., :2].sum(axis=-1), original[..., :2].sum(axis=-1))
    # Change the future. The simultaneous and future launch at t>=3
    # cannot alter forecasts through t=3, including sub-bin paths.
    line["e"][3:] = 3.5
    newer = waves(line, c, count=8, horizon=12)
    np.testing.assert_allclose(newer[:4, ..., 2], changed[:4, ..., 2], atol=1e-13)
    dW = np.ones((3, 2, 2))
    masked = shell_moments(original, dW, np.array([False, True, True]))
    np.testing.assert_allclose(masked[3, 0], [-5, 0, 0, 0], atol=1e-14)


def test_signed_spectral_weights():
    """The spectral fractions sum to the tapered time projection."""
    data = np.random.default_rng(100).normal(size=(353, 6, 8))
    summary = spectral_projection(data)
    weight = sum(v["weight"] for v in summary.values())
    signed = sum(v["weight"] * v["boris"] for v in summary.values())
    expected = accounting(data * np.hanning(len(data))[:, None, None])
    assert weight == pytest.approx(1.0, abs=1e-14)
    assert signed == pytest.approx(expected["boris"], abs=1e-14)
