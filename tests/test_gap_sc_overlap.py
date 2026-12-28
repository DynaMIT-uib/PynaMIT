"""Check Alaska sensitivity and rapid vector observables."""

import numpy as np
import pytest
from experiments.gap_native.sc_aurora import pair_changes, pair_frame, radial_moments, transport
from experiments.gap_native.sc_gmag import pulses
from experiments.gap_native.sc_overlap import conductance_weights, pair_kernel, relocation_gain
from experiments.gap_native.sc_replay import TIMES
from kompe import SHBasis


@pytest.mark.parametrize("delay", [30, 45])
def test_signed_adjoint(delay):
    """Match the independent forward harmonic and Earth calculation."""
    coords = np.array([[71.3, 70.36], [-156.6, -148.79], [5.0, 10.0]])
    up, _, ned = pair_frame(coords)
    axis = np.cross(up.sum(axis=0), [0.2, -0.3, 1])
    axis /= np.linalg.norm(axis)
    theta = np.linspace(0.05, 0.8, 13)
    rng = np.random.default_rng(105)
    p, h, et, ep = rng.normal(size=(4, len(TIMES), len(theta), 36))
    kernel = pair_kernel(coords, axis, theta, degree=12, delay=delay, nlon=36)
    wp, wh = conductance_weights(kernel, theta, et, ep)
    np.testing.assert_allclose(kernel.sum(axis=0), 0, atol=2e-12)
    d = -2 * np.cos(theta[:, None]) / np.sqrt(1 + 3 * np.cos(theta[:, None]) ** 2)
    edges = np.r_[0, (theta[1:] + theta[:-1]) / 2, theta[-1]]
    br = radial_moments(
        p * ep + h * et / d,
        h * ep / d - p * et / d**2,
        theta,
        -np.diff(np.cos(edges)),
        SHBasis(12, 12),
    )
    forward = pair_changes(coords, {"test": br}, degree=12, delay=delay)["test"]
    expected = transport(up, ned, forward)[:, :, -1].sum(axis=0) @ axis
    np.testing.assert_allclose(np.sum(wp * p + wh * h), expected, atol=1e-10)


def test_signed_bound():
    """Check every donor, including across the longitude seam."""
    rng = np.random.default_rng(58)
    theta = np.array([0.12, 0.16])
    w = rng.normal(size=(2, 4, 2, 8))
    field = rng.random(size=w.shape)
    assert relocation_gain(w, field, theta, 0, 0) == 0
    total = 0
    for i, t, a, b in np.ndindex(field.shape):
        choices = []
        for u, c, d in np.ndindex(field.shape[1:]):
            cosine = np.cos(theta[a]) * np.cos(theta[c]) + np.sin(theta[a]) * np.sin(
                theta[c]
            ) * np.cos((b - d) * np.pi / 4)
            if abs(t - u) <= 1 and cosine >= np.cos(700 / 6500):
                choices.append(w[i, t, a, b] * (field[i, u, c, d] - field[i, t, a, b]))
        total += max(choices)
    assert relocation_gain(w, field, theta, 700, 10) == pytest.approx(total)
    with pytest.raises(ValueError):
        relocation_gain(w, field, theta, 700, 15)


def test_pulse_invariants():
    """A fixed azimuth, gain or clock shift preserves the two shapes."""
    t = np.arange(1700, 2101)
    field = np.array([30 * np.tanh((t - 1872) / 6), 60 * np.tanh((t - 1933) / 6)])
    assert pulses(t, field * 0) is None
    a = pulses(t, field)
    b = pulses(t + 8, 3 * field[::-1])
    np.testing.assert_allclose(a[4:], [61, 2, 90], atol=1e-5)
    np.testing.assert_allclose(a[4:], b[4:])
    np.testing.assert_allclose(b[:2], np.add(a[:2], 8))


def test_relaxed_error():
    """Recover arbitrary rotations and a known irreducible residual."""
    from experiments.gap_native.sc_gmag import gain_floor

    a, b, c, d = np.eye(4)
    p, h, rest = [(v, 0 * v) for v in [a, b, c]]
    obs = [2 * a, -3 * b + c]
    assert gain_floor(obs, rest, p, h) < 1e-12
    obs[0] += d
    assert gain_floor(obs, rest, p, h) == pytest.approx(1 / np.sqrt(15))
    with pytest.raises(ValueError):
        gain_floor(np.zeros_like(obs), rest, p, h)
