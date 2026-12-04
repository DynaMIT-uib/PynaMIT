"""Manufactured free and upper-image fields of current elements."""

import numpy as np
import pytest
from numpy.polynomial import Legendre
from scipy.special import roots_legendre
from scripts.tools.prepare_sheet_ribbon_maps import poloidal_current_field


@pytest.mark.parametrize("r", [0.75, 1.6, 2.0])
def test_sheet_poloidal_field_tilted_toroidal_shell(r):
    """Isolate each harmonic, vector component, and Green term."""
    s, top = 1.1, 2.0
    mu, w = roots_legendre(50)
    phi = 2 * np.pi * np.arange(128) / 128
    xy = np.sqrt(1 - mu[:, None] ** 2)
    m = np.stack(np.broadcast_arrays(xy * np.cos(phi), xy * np.sin(phi), mu[:, None]), -1)
    area = np.broadcast_to(w[:, None] * s**2 * 2 * np.pi / len(phi), m.shape[:2]).ravel()
    m = m.reshape(-1, 3)
    axis = np.array([2.0, -1, 3]) / np.sqrt(14)
    n = np.array([-1.0, 3, 2]) / np.sqrt(14)
    for ell in (1, 2, 3, 6):
        P = Legendre.basis(ell)
        J = np.cross(m, axis) * (area * P.deriv()(m @ axis))[:, None]
        free, image = poloidal_current_field(r * n, s * m, J, upper_radius=top, inside=r < s)
        Y = P(n @ axis)
        grad = P.deriv()(n @ axis) * (axis - (n @ axis) * n)
        scale = -ell * (ell + 1) / (2 * ell + 1)
        if r < s:
            f, tangent = (r / s) ** (ell - 1), 1 / ell
        else:
            f, tangent = (s / r) ** (ell + 2), -1 / (ell + 1)
        im = ell / (ell + 1) * (s / top) ** (ell + 2) * (r / top) ** (ell - 1)
        np.testing.assert_allclose(free.sum(0), scale * f * (Y * n + tangent * grad), atol=8e-13)
        np.testing.assert_allclose(image.sum(0), scale * im * (Y * n + grad / ell), atol=8e-13)
        if r == top:
            np.testing.assert_allclose(np.cross(n, free + image), 0, atol=1e-17)


def test_single_element_radial_field_is_biot_savart():
    """Do not mistake a radial Green construction for radial current."""
    point = np.array([1.0, 0.2, -0.15])
    source = np.array([[0.2, 0.8, 0.3], [-0.4, 0.1, 1.3], [0.7, -1.1, 0.1]])
    J = np.array([[0.5, 0.1, -0.3], [-0.4, -1.0, 0.7], [0.2, 0.8, 0.01]])
    inside = np.linalg.norm(point) < np.linalg.norm(source, axis=-1)
    free, _ = poloidal_current_field(point, source, J, upper_radius=1.9, inside=inside)
    delta = point - source
    exact = np.cross(J, delta) / (4 * np.pi * np.linalg.norm(delta, axis=1)[:, None] ** 3)
    np.testing.assert_allclose(free @ point, exact @ point, atol=1e-16)
    radial = poloidal_current_field(point, source, source, upper_radius=1.9, inside=inside)
    np.testing.assert_allclose(radial, 0, atol=3e-16)


def test_coincident_sheet_field_has_no_assigned_point_value():
    """Do not soften an exactly coincident source."""
    x = np.array([1.0, 0, 0])
    with pytest.raises(ValueError, match="Coincident"):
        poloidal_current_field(x, x, np.array([0.0, 1, 0]), upper_radius=1.5, inside=True)
