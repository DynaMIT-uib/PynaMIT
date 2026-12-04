"""Physical tests of the independent lower-sphere Faraday solve."""

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_lower_induction_space import (
    INNER,
    ToroidalHarmonics,
    apply_load,
    complete_scalar,
    lower_load_grid,
    native_curl,
    patch_functionals,
)
from scripts.tools.observe_coupled_faraday import observation_knots, patch_area
from scripts.tools.observe_coupled_fields import boundary_quadrature, hodge_fields, splines

from tests.test_igrf_source_solve import geometry as geometry


def test_isotropic_solution_cancels_flux_on_unfitted_polar_cap():
    """Y10 has a closed-form flux and latitude circulation."""
    pytest.importorskip("ducc0")
    s = ToroidalHarmonics(5)
    rho, rings = 2.3, 18
    R, area = lower_load_grid(rings, lambda p: np.broadcast_to(rho * np.eye(3), (len(p), 3, 3)))
    rate = np.zeros(len(s.norm))
    i = np.flatnonzero((s.basis.n == 1) & (s.basis.m == 0))[0]
    rate[i] = 1.7
    u, _ = complete_scalar(s, rate, R, area, tolerance=1e-12)
    ell = np.asarray(s.basis.n)
    np.testing.assert_allclose(
        u / s.grad_norm, INNER**2 * rate / (rho * ell * (ell + 1)), atol=2e-14
    )
    z = roots_legendre(rings)[0][::-1]
    flux = np.pi * INNER**2 * rate[i] * (1 - z**2)
    ephi = rho * s.field(u, R.shape[-2:])[1] / INNER
    circulation = 2 * np.pi * INNER * np.sqrt(1 - z**2) * ephi.mean(1)
    np.testing.assert_allclose(circulation + flux, 0, atol=2e-14)


def test_loaded_toroidal_modes_match_cartesian_gradients_with_hall():
    """Use actual gradients and area integrals on a different grid."""
    pytest.importorskip("ducc0")
    s, w = ToroidalHarmonics(4), ToroidalHarmonics(7)
    A = np.array([[2.1, 0.6, 0.3], [-0.2, 1.4, 0.2], [0.4, -0.1, 1.8]])

    def tensor(p):
        return A + 0.13 * (p[:, 1] / INNER)[:, None, None] * np.eye(3)

    z, weights = roots_legendre(17)
    phi = np.arange(39) * 2 * np.pi / 39
    p = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    _, _, _, G = spherical_arrays(p, w.basis)
    T = np.cross(p[..., None], G, axis=1) / w.grad_norm
    kept = w.basis.n <= s.basis.max_degree
    u = np.random.default_rng(4103).normal(size=len(s.norm))
    K = T[..., kept] @ u
    E = (tensor(INNER * p) @ K[..., None])[..., 0]
    area = np.repeat(weights, len(phi)) * 2 * np.pi / len(phi)
    paired = np.einsum("p,pck,pc->k", area, T, E)
    R, dw = lower_load_grid(15, tensor)
    observed = apply_load(s, w, u, R, dw)
    np.testing.assert_allclose(observed, paired, rtol=2e-13, atol=2e-13)
    rate = (s.grad_norm / (INNER**2 * s.norm)) * paired[kept]
    fitted, _ = complete_scalar(s, rate, R, dw, tolerance=1e-12)
    np.testing.assert_allclose(fitted, u, rtol=2e-11, atol=2e-11)
    assert np.linalg.norm(paired[~kept]) > 0.1


def test_patch_voltage_has_the_physical_area_orientation_on_both_legs(geometry):
    """Y10 tests all four edges of two separator-crossing rectangles."""
    pytest.importorskip("ducc0")
    s = ToroidalHarmonics(3)
    opts = {side + "_scalar": [6, 2, 3] for side in ("lower", "upper")}
    opts.update({side + "_source": [7, 2, 16, 5, 3] for side in ("lower", "upper")})
    u0, u1, v, width = 1.4, 1.58, 0.73, 0.14
    obs = dict(
        options=dict(longitudes=[v], longitude_width=width),
        patches=[dict(upper=False, leg=k, longitude=v, apex_bounds=[u0, u1]) for k in (0, 1)],
    )
    labels, A = patch_functionals(
        geometry, opts, obs, s, lambda p: np.broadcast_to(np.eye(3), (len(p), 3, 3)), 16
    )
    sel = (s.basis.n == 1) & (s.basis.m == 0)
    for row, (_, leg, _, bounds) in zip(A, labels, strict=True):
        tab, oriented = patch_area(
            geometry,
            leg,
            bounds,
            (v - width / 2, v + width / 2),
            observation_knots(opts),
            order=18,
        )
        n = tab["points"] / INNER
        flux = 2 / INNER**2 * np.sum(np.einsum("pc,pc->p", oriented, n) * n[:, 2])
        np.testing.assert_allclose(row[sel] * s.grad_norm[sel] + flux, 0, atol=2e-9)


def test_native_weak_curl_equals_laplacian_with_interface_slopes(geometry):
    """Integrate the scalar values, not the gradients or work rows."""
    pytest.importorskip("ducc0")
    s = ToroidalHarmonics(5)
    k, m, p = 5, 2, 3
    options = dict(lower_scalar=(k, m, p), lower_source=(7, 3, 20, 4, 3))
    nodes = 4 * (len(splines(k, p).c) - 1) + 1
    coeff = np.random.default_rng(25).normal(size=(nodes, 2 * m + 1, 2))
    coeff[[0, -1], 1:] = 0
    coef = np.concatenate((np.zeros_like(coeff), coeff), axis=-1)
    integ = np.zeros((len(s.norm), 2))
    for tab, area in boundary_quadrature(
        options, geometry, upper=False, order=14, longitudes=48, harmonic_degree=5
    ):
        value = hodge_fields(coef, tab, k, m, degree=p)[0][:, 2:]
        Y = spherical_arrays(tab["points"], s.basis, include_gradient=False)[2]
        integ += Y.T @ (value * area[:, None] / INNER**2)
    curl = native_curl(
        coeff, s, geometry, options, lambda x: np.broadcast_to(np.eye(3), (len(x), 3, 3)), (12, 40)
    )
    ell = np.asarray(s.basis.n)
    expected = -(ell * (ell + 1) / (s.norm * INNER**2))[:, None] * integ
    np.testing.assert_allclose(curl, expected, atol=8e-5)
