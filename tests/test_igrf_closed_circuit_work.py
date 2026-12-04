"""Mutual energy and actual magnetic flux of closed current bundles."""

from types import SimpleNamespace

import numpy as np
import pytest
from experiments.igrf.spectral_energy import radial_energy_blocks
from experiments.igrf.surface_scalar import splines
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry
from scripts.tools.closed_circuit_work import (
    circuit_sources,
    flux_weights,
    footprint_legs,
    magnetic_work_weights,
    sampled_perimeter_moments,
)
from scripts.tools.closed_ribbon_bundle import (
    INNER,
    OUTER,
    ClosedRibbonBundle,
    _density,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_faraday import patch_grid, spherical_arrays, surface_coordinates

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("width", [0.0, 0.06])
def test_shell_source_reproduces_a_sine_test_on_one_leg(width):
    """Check an independent apex integral, also at a turning line."""
    P = splines(7, degree=3)
    n = len(P.c)
    form = SimpleNamespace(
        charts=[("closed", 0), ("closed", 1)], bases=[P, P], shape=(2 * n - 1, 5), local_count=n
    )
    b = ClosedRibbonBundle(1.34, 0.41, 0.33, width, 0.0)
    r = 1.31
    load = b.shell_source_load(form, r, meridian_order=16, longitude_order=12)
    greville = np.array([P.t[i + 1 : i + P.k + 1].mean() for i in range(n)])
    measured = greville[::-1] @ load[:n, 3]  # northern q sin(v); zero on the other leg
    if width:
        x, w = roots_legendre(32)
        t = (x + 1) / 2
        hi = b.apex + width
        u = r + (hi - r) * t**2
        q = t * np.sqrt(OUTER * (hi - r) / (u * (OUTER - r)))
        density = 35 / (32 * width) * (1 - ((u - b.apex) / width) ** 2) ** 3
        integral = (w * t * (hi - r) * density) @ q
    else:
        integral = np.sqrt(OUTER * (b.apex - r) / (b.apex * (OUTER - r)))
    jump = np.sin(b.longitude - b.span / 2) - np.sin(b.longitude + b.span / 2)
    np.testing.assert_allclose(measured, integral * jump, atol=1e-13)
    np.testing.assert_array_equal(
        b.shell_source_load(form, 1.44, meridian_order=8, longitude_order=8), 0
    )


def test_perimeter_integrates_oriented_harmonics_at_the_actual_radii():
    """Compare grouped moments to a direct pointwise integral."""
    Y = SHBasis(4, 3)
    mid = (INNER + OUTER) / 2
    # Nearby shells can carry different current weights.
    r = np.array([INNER, mid, OUTER, np.nextafter(mid, OUTER), INNER, mid])
    rng = np.random.default_rng(167)
    direction, dl = rng.normal(size=(2, len(r), 3))
    points = r[:, None] * direction / np.linalg.norm(direction, axis=1, keepdims=True)
    radii, m = sampled_perimeter_moments(Y, points, r, dl)
    np.testing.assert_array_equal(radii, np.unique(r))
    _, normal, y, grad = spherical_arrays(points, Y)
    for radius, (radial, rotated) in zip(radii, m, strict=True):
        at = r == radius
        tangent = np.cross(normal[at, :, None], grad[at], axis=1)
        np.testing.assert_allclose(
            radial, np.einsum("pc,pc,ph->h", dl[at], normal[at], y[at]), atol=2e-11
        )
        np.testing.assert_allclose(rotated, np.einsum("pc,pch->h", dl[at], tangent), atol=2e-11)


def test_difference_of_field_line_bundles_reproduces_longitude_ribbon():
    """Check the orientation, normalization, seam and turning shells."""
    geo = {
        "closed": prepare_tube_geometry(dipole, "closed", degree=16, along_degree=14, longitudes=4)
    }
    h = SHBasis(4, 3)
    b = ClosedRibbonBundle(1.31, 0.03, 0.20, 0.07, 0.08)
    for r in (1.18, 1.32, 1.39):
        actual = np.zeros((3, len(h.n)))
        expected = actual.copy()
        for side, sign in ((-0.5, 1), (0.5, -1)):
            end = (b.apex, b.longitude + side * b.span, b.du, b.dv)
            for x, dl in footprint_legs(geo, r, end, 18):
                actual += sign * perimeter_harmonics(x, dl, None, h)[0]
        for x, dl, _ in b.shell_crossings(geo, r, 22):
            expected += perimeter_harmonics(x, dl, None, h)[0]
        np.testing.assert_allclose(actual, expected, atol=2e-10)


def test_meridional_line_integral_of_gradient_equals_endpoint_difference():
    """Check orientation with a known Cartesian linear potential."""
    geo = {
        "closed": prepare_tube_geometry(dipole, "closed", degree=18, along_degree=16, longitudes=4)
    }
    endpoints = [(1.21, 1.1, 0.06, 0.10), (1.32, 1.1, 0.06, 0.10)]
    edges = [u + sign * du for u, _, du, _ in endpoints for sign in (-1, 1)]
    r, dr = gap_shell_quadrature(80, apex_edges=edges, min_panel_order=18)
    z, w = roots_legendre(20)
    weight = np.outer(w * _density(z), w * _density(z)).ravel()
    actual, expected = np.zeros(3), np.zeros(3)
    for end, sign in zip(endpoints, (1, -1), strict=True):
        for rad, dw in zip(r, dr, strict=True):
            for _, dl in footprint_legs(geo, rad, end, 18):
                actual += sign * dw * dl.sum(axis=0)
        u, v, du, dv = end
        for leg, orient in ((0, -1), (1, 1)):
            tab, _, _ = surface_coordinates(geo, leg, u + du * z[:, None], v + dv * z[None, :])
            expected += sign * orient * (weight @ tab["points"])
    assert np.linalg.norm(expected) > 0.01
    np.testing.assert_allclose(actual, expected, atol=2e-9)


def test_physical_return_current_reproduces_oriented_arcs_across_longitude_seam():
    """Compare the surface current with its oriented arc weight."""
    g = {
        "closed": prepare_tube_geometry(dipole, "closed", degree=16, along_degree=14, longitudes=4)
    }
    b = ClosedRibbonBundle.at_footprint(g, 1.32, 0.01, 0.2, fwhm_km=220, earth_radius_km=6371.2)
    for table, dl, omega in b.boundary_arcs(g, 14):
        table["labels"][:, 1] %= 2 * np.pi
        np.testing.assert_allclose(
            b.lower_current(table) * (omega * INNER**2)[:, None], dl, rtol=3e-11, atol=2e-15
        )


@pytest.mark.parametrize("leg", [0, 1])
def test_footprint_edge_outflow_balances_transported_volume_current(leg):
    """Compare the physical edge integral to signed field-line ends."""
    g = {
        "closed": prepare_tube_geometry(dipole, "closed", degree=16, along_degree=14, longitudes=4)
    }
    b = ClosedRibbonBundle.at_footprint(g, 1.32, 0.10, 0.2, fwhm_km=200, earth_radius_km=6371.2)
    edges = b.apex + np.array([-0.7, 0.5]) * b.du
    longitude = b.longitude - b.span / 2 + np.array([-0.6, 0.7]) * b.dv
    point, xu, xv = surface_coordinates(g, leg, np.mean(edges), np.mean(longitude))
    orientation = np.sign(point["points"][0] @ np.cross(xu[0], xv[0]))
    tab, dl, C, _ = patch_grid(g, leg, edges, longitude, (np.array([]), np.array([])), order=16)
    outward = np.cross(dl * C[:, :1], tab["points"] / INNER)
    surface = np.sum(outward * b.lower_current(tab))
    volume = b.lower_radial_current(edges, longitude, leg=leg)
    assert abs(volume) > 0.4
    np.testing.assert_allclose(surface, -orientation * volume, atol=2e-12)


def test_magnetic_work_includes_ball_upper_image_and_both_cross_terms():
    """Compare unequal radial orders to independent energy blocks."""
    Y = SHBasis(4, 3)
    ell = np.asarray(Y.n)
    rng = np.random.default_rng(921)
    sa, sb = (rng.normal(size=(2, len(ell), n)) for n in (3, 2))
    ca, cb = (rng.normal(size=(k, 2, len(ell), n)) for k, n in ((6, 3), (9, 2)))
    d, g = magnetic_work_weights(Y, sa, ca, source_order=9, green_order=32, energy_order=36)
    work = np.einsum("ihb,ihc->bc", d, sb) + np.einsum("kihb,kihc->bc", g, cb)
    blocks = radial_energy_blocks(np.unique(ell), 9, green_order=32, energy_order=36)
    a = np.concatenate((sa, *np.pad(ca, ((0, 3), (0, 0), (0, 0), (0, 0))).swapaxes(0, 1)))
    b = np.concatenate((sb, *cb.swapaxes(0, 1)))
    expected = sum(
        np.einsum("ihb,ij,jhc->bc", a[:, ell == degree], H, b[:, ell == degree])
        for degree, H in enumerate(blocks, 1)
    )
    np.testing.assert_allclose(work, expected, rtol=2e-12, atol=2e-12)


def test_smooth_dipole_circuit_work_converges_to_direct_perimeter():
    """Mutual energy agrees with flux for a broad dipole current."""
    geometry = {
        "closed": prepare_tube_geometry(dipole, "closed", degree=16, along_degree=14, longitudes=4)
    }
    b = ClosedRibbonBundle.at_footprint(
        geometry, 1.27, 0.6, 0.3, fwhm_km=380, earth_radius_km=6371.2
    )
    Y = SHBasis(4, 3)
    d, g = flux_weights(
        geometry, b, Y, source_order=6, green_order=40, shell_order=20, path_order=12
    )
    errs = []
    for k in (30, 80):
        s, c = circuit_sources(geometry, [b], Y, k, 12)
        w, v = magnetic_work_weights(Y, s, c, source_order=6, green_order=96, energy_order=112)
        errs.append(np.linalg.norm(np.r_[(w[..., 0] - d).ravel(), (v[..., 0] - g).ravel()]))
    assert errs[1] < 0.05 * errs[0]
    assert errs[1] < 2e-4 * np.linalg.norm(np.r_[d.ravel(), g.ravel()])
