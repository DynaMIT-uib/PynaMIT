"""Analytic surface potentials with a kink at the last closed line."""

import numpy as np
import pytest

from pynamit.simulation.electrodynamics.gap_potential import (
    project_voltage,
    voltage_at_points,
    voltage_on_rows,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def chart(edge, count):
    """Make a sheared longitude chart, lambda_geo = lambda + x."""
    z, w = np.polynomial.legendre.leggauss(count)
    bounds = [-1, -edge, 0, edge, 1] if edge else [-1, 0, 1]
    a, b = np.asarray(bounds[:-1])[:, None], np.asarray(bounds[1:])[:, None]
    x = ((a + b + (b - a) * z) / 2).ravel()
    columns = 2 * count
    area = np.repeat(((b - a) * w / 2).ravel(), columns) * (2 * np.pi / columns)
    longitude = np.tile(np.arange(columns) * (2 * np.pi / columns), len(x))
    u = np.repeat(x, columns)
    one = np.ones_like(u)
    # At fixed physical longitude, d lambda / d theta = sin(theta).
    gradient_map = np.array([[one, 1 - u**2], [0 * one, one]])
    return x, u, longitude, area, gradient_map


def voltage(edge, x, phi):
    """Differentiate a voltage with unequal transverse slopes."""
    s = np.sqrt(1 - x**2)
    # A zonal kink plus both longitude phases and a second order.
    v = np.maximum(x**2 - edge**2, 0) if edge else abs(x)
    dv = np.where(abs(x) > edge, 2 * x, 0) if edge else np.sign(x)
    g = 0.4 * np.sin(phi) - np.cos(phi)
    f = v + s * g + s**2 * np.sin(2 * phi)
    east = 0.4 * np.cos(phi) + np.sin(phi) + 2 * s * np.cos(2 * phi)
    south = -s * dv + x * g + 2 * x * s * np.sin(2 * phi) + s**2 * east
    return f, np.stack((south, east))


@pytest.mark.parametrize("edge", [0.0, 0.6])
def test_gradient_and_voltage(edge):
    """Check the physical components and the gauge on a second grid."""
    rows, x, phi, area, A = chart(edge, 12)
    f, G = voltage(edge, x, phi)
    gauge = np.average(f, weights=area)
    c, fit, gradient = project_voltage(rows, edge, A, area, G[..., None], degree=7)
    np.testing.assert_allclose(fit[:, 0], f - gauge, atol=2e-13)
    np.testing.assert_allclose(gradient[..., 0], G, atol=2e-13)
    rows, x, phi, _, A = chart(edge, 15)
    f, G = voltage(edge, x, phi)
    v, g = voltage_on_rows(rows, edge, A, 7, c)
    np.testing.assert_allclose(v[:, 0], f - gauge, atol=2e-13)
    np.testing.assert_allclose(g[..., 0], G, atol=2e-13)
    x = np.array([-1, -edge, 0, edge, 1])
    phi = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    expected, _ = voltage(edge, x, phi)
    np.testing.assert_allclose(voltage_at_points(x, phi, edge, 7, c), expected - gauge, atol=2e-13)


def test_circulation_remains_visible():
    """Keep a nonzero closed-loop voltage out of the fitted gradient."""
    rows, x, _, area, A = chart(0.6, 10)
    A[0, 1] = 0
    W = np.stack((0 * x, np.sqrt(1 - x * x)))
    _, f, gradient = project_voltage(rows, 0.6, A, area, W[..., None], 6)
    np.testing.assert_allclose(f, 0.0, atol=2e-14)
    np.testing.assert_allclose(gradient, 0.0, atol=2e-14)
