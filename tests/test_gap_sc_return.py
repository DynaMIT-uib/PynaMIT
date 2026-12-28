"""Analytic and passivity checks for the radial control."""

import numpy as np
import pytest
from experiments.gap_native.sc_return import radial_return, sheet_return
from scipy.constants import mu_0


def test_uniform_pulse():
    """A planar wave picks up an exact round trip with no gain."""
    r = np.array([1.0, 1.25, 1.8, 2.5])
    s = np.array([0.01 + 2j, 3 + 1j, 1e5])
    for inner in (-1.0, 0.0, 0.45, 1.0):
        a, h = radial_return(s, r, np.full_like(r, 2), 0, inner)
        np.testing.assert_allclose(a, inner * np.exp(-s[:, None] * (r - r[0])), atol=1e-13)
        np.testing.assert_allclose(
            h, r[-1] / r * np.exp(-s[:, None] * (r[-1] - r) / 2), atol=1e-13
        )


def test_angular_magnetostatic_limit():
    """A locked sphere admits the regular minus irregular solution."""
    for degree in [1, 3]:
        r = np.linspace(1.0, 3.0, 1001)
        s = 0.00001
        a, _ = radial_return([s], r, np.ones_like(r), degree, 1)
        q = (r[0] / r[-1]) ** (2 * degree + 1)
        exact = (degree + 1 + degree * q) / (r[-1] * (1 - q))
        measured = s * (1 + a[0, -1]) / (1 - a[0, -1])
        np.testing.assert_allclose(measured, exact, rtol=3e-6)


def test_radius_composition():
    """Eliminating a lower shell preserves the outer response."""
    r = np.geomspace(7e6, 4e7, 41)
    c = np.geomspace(4e5, 1.2e7, len(r))
    s = 0.01 + 1j * np.linspace(0, 1, 31)
    inner = sheet_return(s, 1, c[0], 5.0, 0.0)
    full, tr = radial_return(s, r, c, 1, inner)
    low, lo = radial_return(s, r[:18], c[:18], 1, inner)
    high, hi = radial_return(s, r[17:], c[17:], 1, low[:, -1])
    np.testing.assert_allclose(high, full[:, 17:], atol=1e-13)
    np.testing.assert_allclose(lo * hi[:, [0]], tr[:, :18], atol=1e-13)
    assert np.max(abs(full)) <= 1 + 1e-12


def test_sheet_sign_and_power():
    """A passive sheet dissipates the missing characteristic flux."""
    s = np.array([1e-12 + 0.1j])
    c = 5e5
    sigma = 3.0
    for earth in (0, 1):
        a = sheet_return(s, 1, c, sigma, earth)
        np.testing.assert_allclose(1 - abs(a) ** 2, mu_0 * c * sigma * abs(1 - a) ** 2, atol=1e-10)
    assert abs(sheet_return(s, 1, c, 1e9, 0)[0] - 1) < 1e-8


def test_flux_conservation():
    """Lossless transport preserves net power."""
    s = np.array([1e-13 + 0.8j])
    r = np.linspace(1e7, 4e7, 141)
    c = 1e6 * (1 + np.sin(2 * r / 1e7) ** 2)
    a, h = radial_return(s, r, c, 3, 0.25)
    flux = r**2 * c * abs(h) ** 2 * (1 - abs(a) ** 2)
    np.testing.assert_allclose(flux / flux[0, 0], 1, rtol=1e-9)


@pytest.mark.parametrize(
    "s,r,v,a",
    [
        ([0], [1, 2], [2, 2], 1),
        ([1], [1, 1], [2, 2], 1),
        ([1], [1, 2], [2, -1], 1),
        ([1], [1, 2], [2, 2], 1.2),
    ],
)
def test_invalid_inputs(s, r, v, a):
    """Reject noncausal or active inputs."""
    with pytest.raises(ValueError):
        radial_return(s, r, v, 1, a)
