"""Independent controls for the ReMIX common-voltage current map."""

import numpy as np
import pytest
from experiments.gap_native.mage_lateral_map import (
    GAMMA,
    angular_steps,
    dipole_volume,
    gradients,
    polarization,
    pressure_rate,
    project,
)
from scipy.constants import mu_0
from scipy.integrate import quad

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_native_gradient_virtual_work():
    """Linear voltage in colatitude, across the longitude seam."""
    shape = (54, 360)
    step, dp = angular_steps(*shape)
    theta = (np.arange(54) + 1) * step
    a = np.array([3.2, 13.5, 43.8]) * step
    phi = np.array([-0.01, 0.32, 2 * np.pi - 0.003])
    val = (theta[:, None] + 5) * np.ones(shape)[None]
    d = gradients(val)
    rows = project(shape, a, phi, np.eye(3))
    np.testing.assert_allclose(rows @ d[0, 0].ravel(), 1.0)
    np.testing.assert_array_equal(rows @ d[0, 1].ravel(), 0.0)
    cols = np.broadcast_to(np.arange(shape[1]), shape).ravel()
    np.testing.assert_allclose(
        (rows @ cols)[[0, 2]], (shape[1] - 1) * np.array([0.01, 0.003]) / dp
    )


def test_volume_element():
    """Check ds/B from the arclength of the actual dipole."""
    L = 4.1
    cut = 1.99

    def integral(lat):
        r = L * np.cos(lat) ** 2
        dr = -L * np.sin(2 * lat)
        return np.hypot(dr, r) * r**3 / np.sqrt(1 + 3 * np.sin(lat) ** 2)

    exact = 2 * quad(integral, 0, np.arccos(np.sqrt(cut / L)))[0]
    np.testing.assert_allclose(dipole_volume(cut, L, 1.0, 1.0), exact, rtol=1e-13)


def test_azimuthal_pressure_spring():
    """Constant P and a cosine voltage give positive restoring work."""

    class Uniform:
        moment = -30000.0
        re = 6378.0e3

        def values(self, xyz, *, full):
            return np.broadcast_to([0, 0, 0, 0, 1.0], (len(xyz), 5))

    cut = 1.95
    band = (2.25, 4.5)
    a, b = band
    re = Uniform.re
    Be = abs(Uniform.moment) * 1e-9
    shape = (54, 360)
    operator = pressure_rate(Uniform(), cut, band, shape, 128, 60, 4)

    def integral(L):
        h = 1e-5

        def v(r, shell):
            return dipole_volume(r, shell, re, Be)

        dlog = (np.log(v(1.5, L + h)) - np.log(v(1.5, L - h))) / (2 * h)
        dv = (v(cut, L + h) - v(cut, L - h)) / (2 * h)
        env = np.sin(np.pi * (L - a) / (b - a)) ** 2
        return np.pi * GAMMA * 1e-9 * dv * dlog * env / (Be * re**2 / L**2)

    exact = quad(integral, a, b)[0]
    phi = np.arange(360) * 2 * np.pi / 360
    m = np.arange(1, 4)
    voltage = np.broadcast_to(np.cos(m[:, None, None] * phi), (3, *shape))
    measured = operator @ gradients(voltage).reshape(3, -1).T
    np.testing.assert_allclose(measured[:3] / exact, np.diag(m**2), rtol=2e-3, atol=1e-9)
    np.testing.assert_allclose(measured[3:] / exact, 0, atol=1e-9)


def test_polarization_sign_and_units():
    """One equatorial volume element with longitudinal driving."""
    re = 6.378e6
    vol = re**3 / 3
    face = np.array([[[re, re], [re, 2 * re]]])
    xyz = np.array([[[[3 * re, 0.0, 0.0]]]])
    grid = (re, None, face, xyz, None, np.array([[vol]]), np.array([1.0]), np.array([0.0]))
    state = np.array([0.0, 0.0, 1000.0, 20.0])
    matrix = polarization(grid, 0, (2.0, 4.0), (54, 360), state)
    # Unit dPhi/dphi rate at phi=0, including the seam.
    launch = np.zeros((2, 54, 360))
    launch[1] = 1
    result = matrix @ launch.ravel()
    # Grad W = m e_phi / r for sine modes. Cosine work vanishes.
    expected = np.array([20 * 1.67e-21 / 1e-12, 1 / (mu_0 * 1e12)]) * vol / (3 * re) ** 2
    np.testing.assert_allclose(result[:, 3:], expected[:, None] * [1, 2, 3], rtol=1e-14)
    np.testing.assert_allclose(result[:, :3], 0, atol=1e-14)
