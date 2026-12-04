"""Physical signs and normalization of spherical test windows."""

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.compare_boundary_faraday_work import spherical_windows, window_moments


def test_rotated_window_moments_match_direct_sphere_integration():
    """Recover signed harmonic moments and the exact band limit."""
    basis = SHBasis(12, 12, legendre_method="scipy")
    centres = np.array([[0.36, -0.48, 0.8], [-0.6, 0.8, 0]])
    orders = np.array([3, 5])
    mu, w = roots_legendre(24)
    phi = 2 * np.pi * np.arange(48) / 48
    r = np.sqrt(1 - mu**2)[:, None]
    x = np.stack(np.broadcast_arrays(r * np.cos(phi), r * np.sin(phi), mu[:, None]), axis=-1)
    x = x.reshape(-1, 3)
    H = spherical_windows(x @ centres.T, orders).reshape(len(x), -1)
    Y = spherical_arrays(x, basis, include_gradient=False)[2]
    direct = (H.T * np.repeat(w * 2 * np.pi / len(phi), len(phi))) @ Y
    np.testing.assert_allclose(window_moments(centres, orders, basis), direct, atol=4e-13)


def test_scalar_work_is_minus_normal_flux_on_both_spheres():
    """Check the work sign using a current-carrying shell."""
    ell = np.array([1, 2, 5, 9])
    N = ell * (ell + 1)
    # Unit variations of the free scalars: lower jump +1, upper trace
    # -1. In both cases the test sheet current is +n cross grad(h).
    lower = np.tile([1.0, 0.0], (len(ell), 1))
    upper = np.tile([0.0, -1.0], (len(ell), 1))
    bx = potential_modes(ell, INNER, lower, upper)[0]
    z, w = roots_legendre(48)
    work = np.zeros_like(bx)
    for left, right in [(0, INNER), (INNER, OUTER)]:
        for r, weight in zip(
            (left + right) / 2 + (right - left) * z / 2, (right - left) * w / 2, strict=True
        ):
            if left == 0:
                tr = (r / INNER) ** (ell - 1)
                radial, horizontal = tr[:, None] * bx, (tr / ell)[:, None] * bx
                b = r ** (ell - 1) * (1 + 0.3 * INNER**2)
                h = b / ell
            else:
                radial, horizontal = potential_modes(ell, r, lower, upper)[:2]
                b = r ** (ell - 1) * (1 + 0.3 * r**2)
                # Solenoidality fixes the tangential field. This is not
                # the continuation of a vacuum harmonic in the gap.
                h = r ** (ell - 1) * ((ell + 1) + 0.3 * (ell + 3) * r**2) / N
            work += weight * r**2 * (b[:, None] * radial + (N * h)[:, None] * horizontal)
    expected = np.column_stack([-(r ** (ell + 1)) * (1 + 0.3 * r**2) for r in (INNER, OUTER)])
    np.testing.assert_allclose(work, expected, rtol=2e-13)
