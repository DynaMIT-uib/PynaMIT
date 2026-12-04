"""Check the loop-flux observer on analytic spherical current layers."""

import numpy as np
import pytest
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.sheet_normal_flux import sheet_normal_operator
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from numpy.polynomial.legendre import Legendre
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import poloidal_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.observe_coupled_faraday import CurrentBasis
from scripts.tools.observe_sheet_patch_flux import spherical_loop_weights

from tests.test_igrf_source_solve import geometry as geometry


@pytest.mark.parametrize("radius", [0.75, 1.8])
def test_current_layer_flux_and_regular_upper_image(radius):
    """Recover both fields of a tilted multipole inside and outside."""
    # Surface current n × grad P_l(n.p) on s: the free field is regular
    # inside and decaying outside. The upper image enforces total U=0.
    upper, s, costheta = 1.8, 1.15, 0.37
    axis = np.array([0.36, -0.48, 0.8])
    mu, w = roots_legendre(56)
    phi = np.arange(96) * 2 * np.pi / 96
    xy = np.sqrt(1 - mu[:, None] ** 2)
    n = np.stack(np.broadcast_arrays(xy * np.cos(phi), xy * np.sin(phi), mu[:, None]), axis=-1)
    area = np.broadcast_to(s**2 * w[:, None] * 2 * np.pi / len(phi), n.shape[:2]).ravel()
    n = n.reshape(-1, 3)
    st = np.sqrt(1 - costheta**2)
    loop = radius * np.column_stack(
        (st * np.cos(phi), st * np.sin(phi), np.full_like(phi, costheta))
    )
    dl = (
        radius
        * st
        * (2 * np.pi / len(phi))
        * np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    )
    weights = spherical_loop_weights(loop, dl, s * n, radius, upper)
    for ell in (1, 2, 3, 5):
        P = Legendre.basis(ell)
        current = (area * P.deriv()(n @ axis))[:, None] * np.cross(n, axis)
        actual = np.einsum("arc,rc->a", weights, current)
        # Addition theorem: angular integral over a north-polar cap,
        # even though the generating current axis is tilted.
        angular = 2 * np.pi * P(axis[2]) * (P.integ()(1) - P.integ()(costheta))
        br = -ell * (ell + 1) / (2 * ell + 1)
        free = (radius / s) ** (ell - 1) if radius < s else (s / radius) ** (ell + 2)
        image = ell / (ell + 1) * (radius / upper) ** (ell - 1) * (s / upper) ** (ell + 2)
        np.testing.assert_allclose(
            actual, radius**2 * angular * br * np.array([free, image]), rtol=2e-10, atol=2e-12
        )


def test_coincident_contour_does_not_soften_the_kernel():
    """Coincident source and quadrature point have no point value."""
    x = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="coincident"):
        spherical_loop_weights(x, np.array([[0.0, 1.0, 0.0]]), x, 1.0, 1.5)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_sheet_normal_map_and_transpose_match_volume_reconstruction(geometry):
    """Check independent radial Green fields and the upper image."""
    m = 2
    model = CurrentBasis(
        geometry, closed=(2, m), cap=(2, m), log_order=m, paired_log=True, cap_coordinate="angle"
    )
    c = model.coordinates()
    rng = np.random.default_rng(716)
    a = rng.normal(size=(2, 2 * m + 1, 3))
    # The zonal meridional current produces only toroidal B.
    a[:, 1:, 0] = 0
    raw = np.zeros((c["regular"].shape[0], 3))
    raw[-2 * (2 * m + 1) :] = a.reshape(-1, 3)
    c = dict(c, regular=raw, logarithmic=np.zeros((c["logarithmic"].shape[0], 3)))
    basis = SHBasis(5, 5, min_degree=2, legendre_method="scipy")
    op = sheet_normal_operator(geometry, basis, m, along_order=40, longitudes=32, method="direct")
    observed = op(a)
    np.testing.assert_allclose(observed[..., 0], 0, atol=4e-12)
    nr = 24
    t = np.sqrt(OUTER - INNER) * (1 + np.cos((np.arange(nr) + 0.5) * np.pi / nr)) / 2
    df = []
    for point in t:
        shell, _ = shell_current_operator(
            geometry, basis, OUTER - point**2, c, order=6, longitudes=28, method="direct"
        )
        df.append(point * shell(np.eye(3))[2])
    coeff = dct(np.stack(df), type=2, axis=0) / nr
    coeff[0] /= 2
    ell = np.asarray(basis.n)
    field = poloidal_field_coefficients(
        ell,
        coeff,
        [INNER, OUTER],
        source="independent-segments",
        current_field="free",
        quadrature_order=56,
    )
    upper = -OUTER * field[1, 1]
    expected = np.stack(
        [
            field[i, 0] + potential_modes(ell, r, np.zeros_like(upper), upper)[0]
            for i, r in enumerate((INNER, OUTER))
        ]
    )
    np.testing.assert_allclose(observed, expected, rtol=3e-9, atol=4e-11)
    h = rng.normal(size=(*op.output_shape, 4))
    np.testing.assert_allclose(
        h.reshape(-1, 4).T @ observed.reshape(-1, 3),
        op.adjoint()(h).reshape(-1, 4).T @ a.reshape(-1, 3),
        rtol=2e-13,
        atol=1e-13,
    )
