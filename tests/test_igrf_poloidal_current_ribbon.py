"""A current's zero-normal poloidal field on an oriented gap ribbon."""

import numpy as np
import pytest
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from numpy.polynomial.legendre import Legendre
from scipy.special import roots_legendre
from scripts.tools.prepare_poloidal_current_ribbon_flux import (
    INNER,
    OUTER,
    poloidal_ribbon_moments,
    shell_flux_moments,
)


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_zero_normal_current_flux_matches_conical_surface_integral(degree):
    """Recover a nonzero flux from j alone, including its sign."""
    a, R = INNER, OUTER
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    z, w = roots_legendre(24)
    r, dr = (a + R + (R - a) * z) / 2, (R - a) * w / 2
    theta, slope = 0.8, 0.7
    # A wedge at constant theta, bounded by phi=0 and phi(r) on
    # either side. The outward path is radial; the return path bends.
    edges = []
    for phi, derivative, sign in [(np.zeros_like(r), 0, 1), (0.3 + slope * (r - a), slope, -1)]:
        normal = np.stack(
            np.broadcast_arrays(
                np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
            ),
            axis=1,
        )
        east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        tangent = sign * dr[:, None] * (normal + (r * np.sin(theta) * derivative)[:, None] * east)
        edges.append((r[:, None] * normal, r, tangent))
    # Boundary arcs give no flux because this field has B_r(a)=B_r(R)=0.
    loop = tuple(np.concatenate(values) for values in zip(*edges, strict=True))
    radius, moment = shell_flux_moments(basis, [loop], radial_order=32, green_order=64)
    N = degree * (degree + 1)
    # g=B_r=(r-a)(R-r)/r². Div B gives r B_cf=(r²g)'/N.
    # Curl B gives j_DF=[(r²g)''/N-g]/r, in normalized magnetic units.
    g = (radius - a) * (R - radius) / radius**2
    j_df = (-2 / N - g) / radius
    observed = j_df @ moment[:, (ell == degree) & (m == 0), 0].ravel()
    # Direct surface flux: -sin(theta) d_theta Y int r B_cf phi(r) dr.
    dtheta = -np.sin(theta) * Legendre.basis(degree).deriv()(np.cos(theta))
    expected = np.sin(theta) * dtheta * slope * (R - a) ** 3 / (6 * N)
    np.testing.assert_allclose(observed, expected, rtol=2e-11, atol=2e-14)

    # Truncating the spectrum preserves the weights of retained modes.
    # Include the differently normalized constant term in the shell DCT.
    he = (ell == degree) & (m == 0)
    modes = poloidal_ribbon_moments(basis, loop, radial_order=7, green_order=64)
    c = np.array([0.8, 0.2, -0.4, 0.1, -0.15, 0.0, 0.07])
    t = np.sqrt(R - radius)
    sampled_j = chebval(2 * t / np.sqrt(R - a) - 1, c) / t
    np.testing.assert_allclose(
        c @ modes[:, he].ravel(), sampled_j @ moment[:, he, 0].ravel(), rtol=2e-11, atol=2e-14
    )
