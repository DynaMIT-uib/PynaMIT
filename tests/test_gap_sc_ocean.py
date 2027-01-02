"""Limiting cases for the opt-in local coastal magnetic response."""

import numpy as np
import pytest
from experiments.gap_native.sc_ocean import ocean_transfer

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
PROFILE = ([0, 10], [100, 20])
S = 2j * np.pi / 90


@pytest.mark.parametrize("depth", [0.0, 3000.0])
@pytest.mark.parametrize("thin", [True, False])
def test_homogeneous_patch(depth, thin):
    """Uniform water depth produces no local anomaly."""
    f, _ = ocean_transfer(np.full((2, 32, 32), depth), 1000, S, PROFILE, thin=thin)
    np.testing.assert_allclose(f, np.eye(3, 2), rtol=0, atol=1.0e-12)


@pytest.mark.parametrize("axis", [0, 1])
def test_first_order_coast(axis):
    """A sinusoidal film gives one harmonic at first order."""
    n = 48
    spacing = 1000
    k = 2 * np.sin(np.pi / n) / spacing
    mu = 4e-7 * np.pi
    rho = 100.0
    sig = 3.2
    h = 100.0
    q = np.sqrt(S * mu / rho)
    A0 = q / (S * mu) + sig * h
    A1 = (np.sqrt(q * q + k * k) + k) / (S * mu) + sig * h
    offset = np.indices((n, n))[axis] - n // 2
    waves = np.array([np.sin(2 * np.pi * (offset + 0.5 * (axis == j)) / n) for j in range(2)])

    def at(eps):
        return ocean_transfer(
            h + eps * waves,
            spacing,
            S,
            ([0], [rho]),
            height=130,
            conductivity=sig,
            thin=True,
            rtol=1.0e-12,
        )[0]

    obs = (at(0.01) - at(-0.01)) / 0.02
    ref = np.zeros_like(obs)
    ref[2, axis] = -np.exp(-k * 130) * k * sig / (S * mu * A0 * A1)
    np.testing.assert_allclose(obs, ref, rtol=1.0e-6, atol=5.0e-10)


def test_time_and_axis_symmetry():
    """Swap horizontal axes and reverse the driving frequency."""
    a = np.random.default_rng(38).uniform(0.0, 4000.0, (2, 24, 24))
    a[:, 10:13, 10:13] = 0
    r, _ = ocean_transfer(a, 900, S, PROFILE, rtol=1.0e-10)
    z, _ = ocean_transfer(a[::-1].transpose(0, 2, 1), 900, -S, PROFILE, rtol=1.0e-10)
    np.testing.assert_allclose(z, r.conj()[[1, 0, 2], ::-1], rtol=0, atol=1.0e-7)


def test_domain():
    """Reject zero frequency and negative depths."""
    a = np.zeros((2, 8, 8))
    with pytest.raises(ValueError):
        ocean_transfer(a, 500, 0.0, PROFILE)
    with pytest.raises(ValueError):
        ocean_transfer(a - 1.0, 500, S, PROFILE)
