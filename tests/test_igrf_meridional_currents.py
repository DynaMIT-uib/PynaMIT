"""Independent conservation and dipole tests of closed FAC circuits."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from experiments.igrf.closed_tube_currents import (
    apex_column_transport,
    apex_patch_longitudes,
    apex_patch_profiles,
    apex_patch_transport,
    apex_prolongation,
    closed_current_sources,
    closed_return_current,
    local_longitude_shell_load,
    local_longitude_transport,
    local_return_factors,
    local_return_patch_current,
    longitude_patch_current,
    longitude_shell_load,
    longitude_transport,
    meridional_current_sources,
    meridional_patch_current,
    meridional_return_curl_load,
    meridional_return_current,
    meridional_shell_flux,
    meridional_shell_load,
    meridional_transport,
    spline_meridional_shell_load,
    spline_meridional_transport,
)
from experiments.igrf.surface_scalar import splines
from kompe import SHBasis
from scipy.fft import idct
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry
from scripts.tools.observe_coupled_faraday import patch_grid, surface_coordinates

from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def geometry():
    """Trace both legs of an aligned dipole."""
    return {
        "closed": prepare_tube_geometry(dipole, "closed", degree=20, along_degree=15, longitudes=4)
    }


def test_apex_patch_unit_currents_close_at_both_ends_and_wrap_in_longitude():
    """Integrate both FAC lobes and the return to every interior cut."""
    edges = np.array([INNER, 1.13, 1.37, OUTER])
    z, w = roots_legendre(8)
    du = np.diff(edges)
    u = edges[:-1, None] + du[:, None] * (1 + z) / 2
    lobes, _ = apex_patch_profiles(u, edges)
    np.testing.assert_allclose(
        (du / 2)[:, None] * np.einsum("q,aqi->ai", w, lobes), np.eye(3), atol=3e-15
    )
    np.testing.assert_array_equal(
        apex_patch_profiles(edges, edges)[1], [[0, 0], [1, 0], [0, 1], [0, 0]]
    )
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        cut = left + 0.71 * (right - left)
        sample = left + (cut - left) * (1 + z) / 2
        f = apex_patch_profiles(sample, edges)[0]
        jump = np.diff(apex_patch_profiles(np.array([left, cut]), edges)[1], axis=0)[0]
        np.testing.assert_allclose((cut - left) / 2 * w @ (f[:, :-1] - f[:, 1:]), jump, atol=4e-15)
    n = 8
    delta = 2 * np.pi / n
    v = delta * (np.arange(n)[:, None] + (1 + z) / 2)
    g = apex_patch_longitudes(v, n)
    np.testing.assert_allclose(delta / 2 * np.einsum("q,jqk->k", w, g), 1, atol=3e-15)
    np.testing.assert_allclose(apex_patch_longitudes(v - 2 * np.pi, n), g, atol=4e-15)


def test_local_pair_grid_spans_every_balanced_lobe_current():
    """Route arbitrary balanced charges across a periodic grid."""
    edges = np.array([INNER, 1.15, 1.31, 1.41, OUTER])
    nv = 8
    rng = np.random.default_rng(631)
    Q = rng.normal(size=(len(edges) - 1, nv))
    Q[-1, -1] = -np.sum(Q.ravel()[:-1])
    u, v = rng.uniform(INNER, OUTER, 160), rng.uniform(-2 * np.pi, 4 * np.pi, 160)
    U, G = apex_patch_profiles(u, edges)[0], apex_patch_longitudes(v, nv)
    expected = np.einsum("bi,bj,ij->b", U, G, Q)
    height = apex_patch_transport(u, v, edges, nv)[1]
    for anchor in (0, 2, len(Q) - 1):
        # The height pairs supply everything except the column totals.
        # Carry those totals between columns on just one row.
        vertical = Q.copy()
        vertical[anchor] -= Q.sum(axis=0)
        horizontal = apex_column_transport(u, v, edges, nv, anchor)[1]
        measured = (
            height @ vertical.cumsum(axis=0)[:-1].ravel()
            + horizontal @ Q.sum(axis=0).cumsum()[:-1]
        )
        np.testing.assert_allclose(measured, expected, atol=4e-13)


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("direction", ["apex", "longitude"])
def test_apex_patch_fac_balances_cartesian_lower_sheet(geometry, leg, direction):
    """Compare area FAC to Cartesian sheet outflow on the perimeter."""
    edges = np.array([INNER, 1.15, 1.31, 1.41, OUTER])
    source = (
        partial(apex_patch_transport, edges=edges, count=8)
        if direction == "apex"
        else partial(apex_column_transport, edges=edges, count=8, cell=1)
    )
    u = np.array([1.24, 1.365])
    v = np.array([-0.31, -0.08])
    knots = edges[1:-1]
    q = np.sqrt(OUTER * (knots - INNER) / (knots * (OUTER - INNER)))
    tab, dl, inc, _ = patch_grid(geometry, leg, u, v, (q, np.array([])), order=10)
    mid, xu, xv = surface_coordinates(geometry, leg, u.mean(), v.mean())
    orientation = np.sign(mid["points"][0] @ np.cross(xu[0], xv[0]))
    outward = orientation * np.cross(dl * inc[:, :1], tab["points"] / INNER)
    sheet = closed_return_current(tab, source, direction=direction)
    z, w = roots_legendre(9)
    cuts = np.r_[u[0], knots[(knots > u[0]) & (knots < u[1])], u[1]]
    us = cuts[:-1, None] + np.diff(cuts)[:, None] * (1 + z) / 2
    vs = v[0] + np.diff(v)[0] * (1 + z) / 2
    fac = source(us[..., None], vs)[1]
    incoming = (
        (1 - 2 * leg) * np.diff(v)[0] / 4 * np.einsum("a,i,j,aijk->k", np.diff(cuts), w, w, fac)
    )
    assert np.max(np.abs(incoming)) > 1e-3
    np.testing.assert_allclose(np.einsum("pc,pcf->f", outward, sheet), -incoming, atol=3e-13)


@pytest.mark.parametrize("along_column", [False, True])
def test_local_patch_geographic_moment_matches_independent_traced_leg_integral(
    basis_module, geometry, along_column
):
    """Compare two leg quadratures and direct vs. DUCC harmonics."""
    pytest.importorskip("ducc0")
    from apex_patch_work import patch_df_moments
    from scripts.tools.check_igrf_spectral_energy import source_pairings
    from scripts.tools.closed_circuit_work import footprint_legs

    h = SHBasis(5, 5, legendre_method="scipy")
    edges = np.array([INNER, 1.16, 1.27, 1.39, OUTER])
    r, n = 1.19, 8
    result = patch_df_moments(
        geometry, h, r, edges, n, 16, 12, column_cell=1 if along_column else None
    )
    expected = np.zeros(len(h.n))
    # Pair one is entirely interior, straddles a turning shell, and
    # meridian zero crosses the periodic seam.
    for i, j, sign in ((1, 0, 1), (1, 1, -1) if along_column else (2, 0, -1)):
        lo, hi = edges[i : i + 2]
        for x, dl in footprint_legs(
            geometry, r, [(lo + hi) / 2, 2 * np.pi * j / n, (hi - lo) / 2, 2 * np.pi / n], 28
        ):
            expected += (
                sign * source_pairings(x, h, dl[..., None], vector=True, method="direct")[1, :, 0]
            )
    np.testing.assert_allclose(
        result[:, 0 if along_column else n], expected, rtol=3e-10, atol=2e-11
    )


def test_patch_flux_recovers_dipole_axial_and_poloidal_work(basis_module, geometry):
    """Compare geographic flux with analytic and direct fields."""
    pytest.importorskip("ducc0")
    from apex_patch_observation import patch_flux
    from apex_patch_work import patch_df_moments
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    r, count = 1.19, 8
    edges = np.array([INNER, 1.16, 1.27, 1.39, OUTER])
    h = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(h.n)
    axial = ((ell == 1) & (np.asarray(h.m) == 0)).astype(float)[:, None]
    measured = patch_flux(geometry, h, r, axial, None, edges, count, 18, 14)
    # The two dipole legs have cos(theta) = ±sqrt(1-r/u).
    # The stored leg ordering fixes which one is positive.
    x, _ = tube_jacobian(geometry["closed"], np.array([[0.8, 0.0, 0.4]]))
    sign = np.sign(x[0, 0, 2])
    z, w = roots_legendre(36)
    integral = np.zeros(len(edges) - 1)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if b <= r:
            continue
        left, right = np.sqrt(max(a - r, 0)), np.sqrt(b - r)
        s = (left + right + (right - left) * z) / 2
        u = r + s * s
        # du = 2s ds; the two opposite Y10 signs add.
        integral[i] = (
            (right - left) * w @ (2 * s * s / np.sqrt(u) * apex_patch_profiles(u, edges)[0][:, i])
        )
    expected = sign * (integral[:-1] - integral[1:]) / (r * r * 4 * np.pi / 3)
    np.testing.assert_allclose(measured[0], np.repeat(expected, count), atol=9e-8)
    P = np.random.default_rng(512).normal(size=(len(ell), 2))
    df = patch_df_moments(geometry, h, r, edges, count, 24, 22)
    norm = r * r * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    np.testing.assert_allclose(
        patch_flux(geometry, h, r, None, P, edges, count, 18, 14),
        (P / norm[:, None]).T @ df,
        atol=5e-11,
    )
    bridge = patch_df_moments(geometry, h, r, edges, count, 24, 22, column_cell=1)
    np.testing.assert_allclose(
        patch_flux(geometry, h, r, None, P, edges, count, 18, 14, column_cell=1),
        (P / norm[:, None]).T @ bridge,
        atol=5e-11,
    )
    # A longitude-independent radial test sees equal and opposite
    # currents at the two longitudes of every column transfer.
    np.testing.assert_allclose(
        patch_flux(geometry, h, r, axial, None, edges, count, 18, 14, column_cell=1), 0, atol=3e-13
    )


def test_projected_footprints_conserve_charge_and_refine_in_density(basis_module):
    """Check the projections on independent split Gauss nodes."""
    from closed_voltage_spectrum import radial_tests
    from scripts.tools.closed_ribbon_bundle import _density

    edges = np.linspace(INNER, OUTER, 7)
    pairs = np.array([[[1.31, 0.2, 0.068, 0.1], [1.31, 0.6, 0.068, 0.1]]])
    evaluate, cuts, errors = radial_tests(pairs, edges, [1, 2, 4])
    z, w = roots_legendre(15)
    u = ((cuts[:-1] + cuts[1:])[:, None] + np.diff(cuts)[:, None] * z).ravel() / 2
    du = (np.diff(cuts)[:, None] * w / 2).ravel()
    values = evaluate(u)[:, 0]
    exact = _density((u - 1.31) / 0.068) / 0.068
    np.testing.assert_allclose(values[:, 0], exact)
    np.testing.assert_allclose(du @ values, 1, rtol=0, atol=8e-14)
    np.testing.assert_allclose(
        errors[:, 0], du @ (values[:, 1:] - exact[:, None]) ** 2 / (du @ exact**2)
    )
    assert np.all(np.diff(errors[:, 0]) < 0)
    # Orthogonality is to variations of zero net charge, not to w.
    coarse = spline_meridional_transport(u, 0, edges, 0)[1]
    np.testing.assert_allclose((du * (values[:, 1] - exact)) @ coarse, 0, atol=3e-12)


def test_combined_shell_source_preserves_the_inserted_closed_currents(basis_module, monkeypatch):
    """Compare the batched action with source-by-source assembly."""
    import apex_patch_work as work

    rng = np.random.default_rng(624)
    A = rng.normal(size=(2, 3, 86))
    extra = rng.normal(size=(2, 3, 90))
    rates = rng.normal(size=(176, 4))
    source = SimpleNamespace(count=86, form=None, source_load=lambda x: (A @ x)[:, :, None, :])
    monkeypatch.setattr(work, "separated_shell_loads", lambda *args: [(np.arange(83, 173), extra)])
    direct = work.combined_parent_load(source, 1.2, 8, [], None, [], 3, rates)
    blocks = sum(a @ rates[k] for k, a in work.parent_shell_loads(source, 1.2, 8, [], None, [], 3))
    expected = np.concatenate((A[:, :, :83], extra, A[:, :, 83:]), axis=-1) @ rates
    np.testing.assert_allclose(direct, expected, rtol=3e-14, atol=2e-14)
    np.testing.assert_allclose(blocks, expected, rtol=3e-14, atol=2e-14)


def test_closed_voltage_spectrum_recovers_one_dipole_order(basis_module, geometry):
    """Project a pure m=2 field on two offset physical footprints."""
    pytest.importorskip("ducc0")
    from closed_footprint_work import poloidal_test_loads
    from closed_voltage_spectrum import poloidal_modes, radial_tests
    from common_poloidal_field import radial_trial

    h = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(h.n)
    pairs = np.array([[[1.31, -0.12, 0.08, 0.14], [1.31, 0.19, 0.08, 0.14]]])
    b, _, _ = radial_trial(4, [], 8)
    field = np.random.default_rng(915).normal(size=(b.c.shape[1], len(ell), 1))
    field[:, np.asarray(h.m) != 2] = 0
    load = poloidal_test_loads(geometry, h, b, pairs, 4, [], 10)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    voltage = np.sum(field[:, :, 0] * load[:, :, 0] * norm)
    assert abs(voltage) > 1e-3
    profiles, knots, _ = radial_tests(pairs, [])
    modes = poloidal_modes(geometry, field, pairs, (3, 4), [], 10, 18, 41, profiles, knots)[
        :, 0, 0
    ]
    np.testing.assert_allclose(modes[2], voltage, rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(np.delete(modes, 2), 0, atol=2e-10)


def test_curved_dipole_flux_from_work_and_normal_field(basis_module, geometry):
    """The two observed fluxes must equal a dipole line integral."""
    pytest.importorskip("ducc0")
    from closed_footprint_voltage import poloidal_perimeters
    from closed_footprint_work import poloidal_test_loads
    from common_poloidal_field import radial_trial
    from periodic_radial_reconstruction import perimeter_test_load
    from scripts.tools.closed_ribbon_bundle import _density

    # For Y = sin(theta) sin(phi) and A = -(s/r) n x grad_Omega Y,
    # A.dl on the north-to-south dipole line r = u sin²(theta) is
    # s(r) cos(phi) dtheta. Both lower return arcs have s(INNER)=0.
    h = SHBasis(1, 1)
    ends = np.array([[1.22, 0.36, 0.035, 0.11], [1.38, 1.13, 0.06, 0.16]])

    def s(r):
        return (r - INNER) * (OUTER - r)

    z, w = roots_legendre(24)
    pole, longitude, du, dv = ends.T
    u = pole[:, None] + du[:, None] * z
    half_arc = np.arccos(np.sqrt(INNER / u))
    theta = np.pi / 2 + half_arc[..., None] * z
    line = half_arc * (s(u[..., None] * np.sin(theta) ** 2) @ w)
    average = (line @ (w * _density(z))) * (
        np.cos(longitude[:, None] + dv[:, None] * z) @ (w * _density(z))
    )
    exact = average[0] - average[1]
    assert abs(exact) > 1e-3

    b, r, _ = radial_trial(4, [], 8)
    amplitude = np.linalg.lstsq(b(r), s(r), rcond=None)[0]
    ell = np.asarray(h.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    work = poloidal_test_loads(geometry, h, b, ends[None], 4, [], 24)
    levels, rings = poloidal_perimeters(geometry, h, ends, 48, 20)
    normal = perimeter_test_load(b, ell, levels, rings)
    # Last real harmonic is the degree-one sine, not its cosine.
    for measured in (work, normal):
        np.testing.assert_allclose(norm[-1] * (amplitude @ measured[:, -1, 0]), exact, rtol=2e-9)


def test_crossed_field_and_rate_work_keeps_the_mixed_term(basis_module):
    """A changing field and changing current need not add separately."""
    from solved_circuit_work import field_rate_steps

    rows = np.array([[1.5, -2.0], [-0.5, 3.0], [2.0, -1.0]])
    rate = np.array([[[3.0, 1.0], [2.0, -1.0]], [[2.0, 0.5], [-4.0, 2.0]], np.eye(2)])
    crossed = np.einsum("hc,kcd->hkd", rows, rate)
    dh, dx = np.diff(rows, axis=0), np.diff(rate, axis=0)
    terms = field_rate_steps(crossed)
    for part, a, b in zip(terms, (dh, rows[:-1], dh), (rate[:-1], dx, dx), strict=True):
        np.testing.assert_allclose(part, np.einsum("kc,kcd->kd", a, b))
    assert np.linalg.norm(terms[2]) > 1
    np.testing.assert_allclose(
        terms.sum(axis=0), np.diff(np.einsum("kc,kcd->kd", rows, rate), axis=0)
    )


def test_signed_footprint_power_matches_dipole_area_and_degree_one(basis_module, geometry):
    """Use the dipole area element and Cartesian dipole harmonics."""
    pytest.importorskip("ducc0")
    from closed_fac_coverage import footprint_power
    from scripts.tools.closed_ribbon_bundle import _density

    a, du, dv = 1.34, 0.04, 0.12
    v1, v2 = -0.03, 0.05  # overlapping footprints across zero longitude
    ends = np.array([[a, 2 * np.pi + v1, du, dv], [a, v2, du, dv]])
    z, w = roots_legendre(24)
    u = a + du * z
    # A dipole line obeys sin²(theta) = a_I/u, hence dΩ = J du dv.
    J = INNER / (2 * u**2 * np.sqrt(1 - INNER / u))
    radial = w @ (_density(z) ** 2 / J) / du
    edges = np.sort([v1 - dv, v1 + dv, v2 - dv, v2 + dv])
    v = (edges[:-1] + edges[1:])[:, None] / 2 + np.diff(edges)[:, None] * z / 2
    profile = (_density((v - v1) / dv) - _density((v - v2) / dv)) / dv
    total = radial * ((np.diff(edges) / 2) @ (profile**2 @ w))
    # The two signed endpoints have equal z moment. Their horizontal
    # moment is a rotated difference of two unit longitude vectors.
    moment = (
        2
        * np.sin((v2 - v1) / 2)
        * (w @ (_density(z) * np.sqrt(INNER / u)))
        * (w @ (_density(z) * np.cos(dv * z)))
    )
    for leg in (0, 1):
        spectrum, measured = footprint_power(geometry, leg, ends, SHBasis(3, 3), 12)
        np.testing.assert_allclose(measured, total, rtol=2e-7)
        np.testing.assert_allclose(spectrum[1], 3 * moment**2 / (4 * np.pi), rtol=2e-7)


def test_periodic_apex_redistributions_close_with_their_own_sheet_current():
    """Integrate independently normalized cubic FACs up to each cut."""
    cells, m = 8, 4
    h = (OUTER - INNER) / cells
    v = np.array([0.31, 2.4, 5.7])
    phase = np.column_stack(
        (np.ones(len(v)), *[f(i * v) for i in range(1, m + 1) for f in (np.cos, np.sin)])
    )
    knots = np.linspace(INNER, OUTER, cells + 1)
    z, w = roots_legendre(6)
    for cut in (INNER + 2.4 * h, INNER + 6.7 * h, OUTER):
        edges = np.r_[knots[knots < cut], cut]
        u = (edges[:-1, None] + np.diff(edges)[:, None] * (1 + z) / 2).ravel()
        du = (np.diff(edges)[:, None] * w / 2).ravel()
        t = (u - INNER) / (OUTER - INNER)
        cubic = local_return_factors(u, 0, cells, 32)[0] / h
        current = cubic - (30 * t**2 * (1 - t) ** 2 / (OUTER - INNER))[:, None]
        sheet, _ = spline_meridional_transport(cut, v, cells, m)
        expected = (du @ current)[None, :, None] * phase[:, None, :]
        np.testing.assert_allclose(sheet, expected.reshape(len(v), -1), atol=3e-14)
    np.testing.assert_allclose(
        spline_meridional_transport([INNER, OUTER], 0.0, cells, m), 0, atol=3e-14
    )
    # The first cubic has no support near the outer edge. The small
    # sheet return there is exactly the remaining integral of w.
    near_edge = OUTER - 1e-6 * h
    z = (OUTER - near_edge) / (OUTER - INNER)
    actual = spline_meridional_transport(near_edge, 0.0, cells, 0)[0][0]
    np.testing.assert_allclose(actual, z**3 * (10 - 15 * z + 6 * z**2), atol=0, rtol=1e-14)


def test_nonuniform_apex_trial_preserves_the_density_and_sheet_primitive(basis_module):
    """Compare knot insertion with local cubics and their integrals."""
    from periodic_current_work import periodic_apex_edges

    uniform = periodic_apex_edges(False)
    end_refined = periodic_apex_edges(True)
    bisected = periodic_apex_edges(True, subdivisions=2)
    np.testing.assert_array_equal(bisected[::2], end_refined)
    for coarse, edges in (
        (uniform, end_refined),
        (uniform, np.sort(np.r_[uniform, (uniform[-2] + OUTER) / 2])),
        (end_refined, bisected),
    ):
        C = apex_prolongation(coarse, edges)
        np.testing.assert_allclose(C.sum(axis=0), 1, atol=2e-15)
        assert np.all(C >= 0)
        u = np.sort(np.r_[np.linspace(INNER, OUTER, 41), OUTER - 1e-10])
        sheet, fac = spline_meridional_transport(u, 0, edges, 0)
        x = (u - INNER) / (OUTER - INNER)
        w = 30 * (x * (1 - x)) ** 2 / (OUTER - INNER)
        integral_w = x**3 * (10 - 15 * x + 6 * x**2)
        for i, knots in enumerate(np.lib.stride_tricks.sliding_window_view(edges, 5)):
            b = BSpline.basis_element(knots)
            scale = 4 / (knots[-1] - knots[0])
            s = np.clip(u, knots[0], knots[-1])
            np.testing.assert_allclose(fac[:, i], scale * b(s) - w, atol=3e-14)
            np.testing.assert_allclose(
                sheet[:, i], scale * b.antiderivative()(s) - integral_w, atol=3e-14
            )
        for fine, old in zip(
            (sheet, fac), spline_meridional_transport(u, 0, coarse, 0), strict=True
        ):
            np.testing.assert_allclose(fine @ C, old, atol=3e-14)


def test_nested_heights_add_only_independent_neutral_densities_and_sheets(basis_module):
    """Check the added span, the FAC integrals and the sheet."""
    from apex_height_work import height_profiles
    from periodic_current_work import periodic_apex_edges

    coarse = periodic_apex_edges(True)
    fine, added, nearby, density = height_profiles(coarse)
    P = apex_prolongation(coarse, fine)
    D = np.eye(len(P))[:, added] - P[:, nearby]
    assert len(added) == 12
    assert np.linalg.matrix_rank(np.column_stack((P, D))) == len(P) == 21
    z, w = roots_legendre(8)
    u = (fine[:-1, None] + np.diff(fine)[:, None] * (z + 1) / 2).ravel()
    du = (np.diff(fine)[:, None] * w / 2).ravel()
    value = density(u)
    np.testing.assert_allclose(du @ value, 0, atol=3e-15)
    np.testing.assert_allclose(
        spline_meridional_transport(u, 0, fine, 0)[1] @ D, value, atol=8e-14
    )
    # Direct integral of the FAC gives the matching sheet at every knot.
    cut = np.cumsum((value * du[:, None]).reshape(len(fine) - 1, len(z), -1).sum(axis=1), axis=0)
    primitive = spline_meridional_transport(fine[1:], 0, fine, 0)[0] @ D
    np.testing.assert_allclose(primitive, cut, atol=4e-15)


def test_nested_poloidal_source_matches_separately_oriented_traced_legs(basis_module, geometry):
    """Reconstruct the same source separately on both dipole legs."""
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles, poloidal_source
    from experiments.igrf.closed_tube_currents import closed_shell_source_moments
    from periodic_current_observation import periodic_flux_work
    from periodic_current_work import periodic_apex_edges
    from regular_cap_weak_faraday import closed_meridian_rule

    h = SHBasis(6, 6, legendre_method="scipy")
    coarse = periodic_apex_edges(True)
    fine, idx, parent, density = height_profiles(coarse)
    r, order, q, nv = 1.26, 3, 6, 25
    df = poloidal_source(geometry, h, r, fine, density, order, q, nv)

    def currents(u, v):
        fields = []
        for grid, take in ((fine, idx), (coarse, parent)):
            _, fac = spline_meridional_transport(u, v, grid, order)
            fields.append(fac.reshape(len(u), -1, 2 * order + 1)[:, take])
        return None, (fields[0] - fields[1]).reshape(len(u), -1)

    d = np.sqrt(OUTER - r)
    beta, w = closed_meridian_rule(r, q, turn_panels=2, apex_edges=fine)
    radial, independent = closed_shell_source_moments(
        geometry,
        h,
        currents,
        d,
        np.repeat(beta, nv),
        np.tile(np.arange(nv) * (2 * np.pi / nv), len(w)),
        np.repeat(w, nv) * (2 * np.pi / nv),
    )
    ell = np.asarray(h.n)
    norm = r**2 * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    np.testing.assert_allclose(df, independent * (norm / d)[:, None], atol=2e-11, rtol=3e-12)
    T, P = np.random.default_rng(925).normal(size=(2, len(ell), 3))
    work = periodic_flux_work(geometry, h, r, T, P, order, q, nv, 2, apex_edges=fine)
    old, extra = nested_flux_rows(work, apex_prolongation(coarse, fine), idx, parent, order)
    np.testing.assert_allclose(extra, T.T @ radial + P.T @ (independent / d), atol=2e-12)
    np.testing.assert_allclose(
        old,
        periodic_flux_work(geometry, h, r, T, P, order, 12, nv, 2, apex_edges=coarse),
        atol=2e-8,
    )


def test_angular_extension_uses_one_poloidal_field_for_self_and_mutual_work(basis_module):
    """Recover the work of prescribed radial potentials from sources."""
    from angular_current_switch import poloidal_field_work
    from common_poloidal_field import radial_trial

    b, r, dr = radial_trial(4, [], 12)
    V, D = b(r), b(r, nu=1)
    K, M = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
    rng = np.random.default_rng(148)
    degrees = np.array([1, 3, 3, 5])
    potentials = rng.normal(size=(len(K), len(degrees), 3))
    sources = np.empty_like(potentials)
    work = np.zeros((3, 3))
    for j, ell in enumerate(degrees):
        N = ell * (ell + 1)
        sources[:, j] = (K + N * M) @ potentials[:, j]
        value, slope = V @ potentials[:, j], D @ potentials[:, j]
        work += (4 * np.pi * N / (2 * ell + 1)) * (
            slope.T @ (dr[:, None] * slope) + N * value.T @ ((dr / r**2)[:, None] * value)
        )
    field = sources.copy()
    gram = poloidal_field_work(field, degrees, K, M)
    np.testing.assert_allclose(gram, work, rtol=2e-14)
    np.testing.assert_allclose(sources.reshape(-1, 3).T @ field.reshape(-1, 3), work, rtol=2e-14)
    # A signed combination also tests mutual energies.
    x = np.array([0.7, -1.4, 0.2])
    np.testing.assert_allclose(np.sum((sources @ x) * (field @ x)), x @ work @ x, rtol=2e-14)


def test_longitude_band_sources_match_both_magnetic_components(basis_module, geometry):
    """The new sine and cosine directions carry the standard FACs."""
    from apex_height_work import angular_band_factors, poloidal_source, unit_apex_lobes
    from periodic_current_observation import periodic_flux_work
    from periodic_current_work import periodic_labels

    edges = np.linspace(INNER, OUTER, 8)
    h = SHBasis(5, 5)
    r, q, nv, first, last = 1.23, 10, 32, 2, 3
    k = (periodic_labels(last, edges)[:, 1] + 1) // 2 >= first
    nphase = 2 * (last - first + 1)
    F = poloidal_source(
        geometry, h, r, edges, lambda u: unit_apex_lobes(u, edges), last, q, nv, first_order=first
    )
    F = F.reshape(len(h.n), -1, nphase)
    F[:, 1:] -= F[:, :1]
    P = np.random.default_rng(661).normal(size=(len(h.n), 3))
    norm = r**2 * 4 * np.pi * h.n * (h.n + 1) / (2 * h.n + 1)
    together = periodic_flux_work(geometry, h, r, None, P, last, q, nv, 2, apex_edges=edges)
    old = periodic_flux_work(geometry, h, r, None, P, first - 1, q, nv, 2, apex_edges=edges)
    np.testing.assert_allclose(together[:, ~k], old, atol=2e-13)
    direct = together[:, k]
    assert np.linalg.norm(direct) > 0.1
    np.testing.assert_allclose((P / norm[:, None]).T @ F.reshape(len(h.n), -1), direct, atol=2e-11)

    spline = splines(7, degree=3)
    n = len(spline.c)
    form = SimpleNamespace(
        local_count=n,
        charts=[("closed", 0), ("closed", 1)],
        bases=[spline, spline],
        shape=(2 * n - 1, 11),
    )
    radial, phases = angular_band_factors(form, r, edges, first, last, q)
    psi = np.random.default_rng(773).normal(size=(*form.shape, 2))
    factored = np.pi * np.einsum("qp,qmd->pmd", radial, psi[:, phases]).reshape(-1, 2)
    complete = np.concatenate(
        (
            longitude_shell_load(form, r, last, quadrature_order=q),
            spline_meridional_shell_load(form, r, edges, last, quadrature_order=q),
        ),
        axis=-1,
    )
    expected = np.einsum("qmc,qmd->cd", complete[..., k], psi)
    np.testing.assert_allclose(factored, expected, atol=2e-11)
    with pytest.raises(ValueError, match="must contain every current phase"):
        angular_band_factors(form, r, edges, first, 6, q)


def test_periodic_apex_source_load_matches_direct_two_leg_flux_including_mean():
    """Integrate the mean, sine and cosine shell tests on both legs."""
    P = splines(7, degree=3)
    n = len(P.c)
    form = SimpleNamespace(
        local_count=n, charts=[("closed", 0), ("closed", 1)], bases=[P, P], shape=(2 * n - 1, 9)
    )
    cells, m, r = 8, 4, 1.247
    load = spline_meridional_shell_load(form, r, cells, m, quadrature_order=12)
    g = np.array([P.t[i + 1 : i + P.k + 1].mean() for i in range(n)])
    traces = np.r_[g[::-1], -0.5 * g[1:]]
    # Test = q (1 + cos(2v) - 2 sin(3v)) on the first leg;
    # the second leg has -q/2 and the opposite current orientation.
    measured = traces @ (load[:, 0] + load[:, 2] - 2 * load[:, m + 3])
    z, w = roots_legendre(12)
    knots = np.linspace(INNER, OUTER, cells + 1)
    edges = np.sqrt(np.r_[0, knots[knots > r] - r])
    s = (edges[:-1, None] + np.diff(edges)[:, None] * (1 + z) / 2).ravel()
    u = r + s**2
    du = (np.diff(edges)[:, None] * w).ravel() * s
    q = s * np.sqrt(OUTER / (u * (OUTER - r)))
    v = 2 * np.pi * np.arange(32) / 32
    fac = spline_meridional_transport(u[:, None], v, cells, m)[1]
    angular = 2 * np.pi / len(v) * (1 + np.cos(2 * v) - 2 * np.sin(3 * v))
    expected = np.einsum("u,v,uvj->j", 1.5 * q * du, angular, fac)
    np.testing.assert_allclose(measured, expected, atol=4e-13)


def test_periodic_trial_refines_the_sheet_and_volume_current_together(basis_module):
    """Compare nested trials with independently evaluated currents."""
    from periodic_current_solve import closed_trial
    from periodic_current_work import periodic_labels

    u = np.linspace(INNER, OUTER, 79)
    v = np.linspace(-1, 2 * np.pi + 1, len(u))
    labels = periodic_labels(36)
    full = [
        np.column_stack(row)
        for row in zip(
            longitude_transport(u, v, 36), spline_meridional_transport(u, v, 8, 36), strict=True
        )
    ]
    for cells, order in ((4, 16), (4, 28), (8, 32)):
        D = closed_trial(labels, cells, order)
        for z, w, a in zip(
            full,
            longitude_transport(u, v, order),
            spline_meridional_transport(u, v, cells, order),
            strict=True,
        ):
            np.testing.assert_allclose(z @ D, np.column_stack((w[:, 32:], a)), atol=3e-14)


def test_crossed_apex_and_longitude_trials_nest_in_physical_currents(basis_module):
    """Reproduce every retained FAC and sheet on both nested axes."""
    from periodic_current_solve import closed_trial
    from periodic_current_work import periodic_apex_edges, periodic_labels

    fine = periodic_apex_edges(True)
    labels = periodic_labels(64, fine)
    u = np.linspace(INNER, OUTER, 43)
    v = np.linspace(-1, 1 + 2 * np.pi, len(u))
    full = [
        np.column_stack(pair)
        for pair in zip(
            longitude_transport(u, v, 64), spline_meridional_transport(u, v, fine, 64), strict=True
        )
    ]
    for grid in (8, fine):
        for order in (48, 64):
            D = closed_trial(labels, grid, order, integrated_apex=fine)
            for all_fields, transfers, redistribution in zip(
                full,
                longitude_transport(u, v, order),
                spline_meridional_transport(u, v, grid, order),
                strict=True,
            ):
                np.testing.assert_allclose(
                    all_fields @ D,
                    np.column_stack((transfers[:, 32:], redistribution)),
                    atol=4e-14,
                )


@pytest.mark.parametrize("leg", [0, 1])
def test_periodic_sheet_returns_balance_geographic_edge_outflow(geometry, leg):
    """Check both returns on a footprint crossing longitude zero."""
    cells, m = 8, 4
    u, v = np.array([1.37, 1.481]), np.array([-0.18, 0.16])
    knots = np.linspace(INNER, OUTER, cells + 1)[1:-1]
    q = np.sqrt(OUTER * (knots - INNER) / (knots * (OUTER - INNER)))
    tab, dl, inc, _ = patch_grid(geometry, leg, u, v, (q, np.array([])), order=12)
    mid, xu, xv = surface_coordinates(geometry, leg, u.mean(), v.mean())
    orientation = np.sign(mid["points"][0] @ np.cross(xu[0], xv[0]))
    outward = orientation * np.cross(dl * inc[:, :1], tab["points"] / INNER)
    apex = partial(spline_meridional_transport, radial_cells=cells, order=m)
    longitude = partial(longitude_transport, order=m)
    # Exact apex integral of dI^u/du and Fourier average on the arc.
    value = apex(u, v.mean())[0].reshape(2, -1, 2 * m + 1)
    orders = np.r_[0, np.repeat(np.arange(1, m + 1), 2)]
    width = v[1] - v[0]
    radial = (1 - 2 * leg) * (value[1] - value[0]) * width * np.sinc(orders * width / (2 * np.pi))
    for source, direction, incoming in (
        (apex, "apex", radial.ravel()),
        (longitude, "longitude", longitude_patch_current(u, v, leg, m)),
    ):
        K = closed_return_current(tab, source, direction=direction)
        np.testing.assert_allclose(np.einsum("pc,pcf->f", outward, K), -incoming, atol=3e-12)


def test_chebyshev_radial_load_integrates_turn_regular_current(basis_module):
    """Recover polynomial field work for a turn-singular current."""
    from common_poloidal_field import radial_trial
    from periodic_radial_reconstruction import radial_source_load
    from scipy.integrate import quad

    def potential(r):
        return (r - INNER) * (OUTER - r)

    for panels, n in ((4, 9), (14, 24)):
        b, rr, _ = radial_trial(panels, [1.3], 6)
        coeff = np.linalg.lstsq(b(rr), potential(rr), rcond=None)[0]
        r, M = radial_source_load(b, n)
        t = np.sqrt(OUTER - r)
        current = (1 + 0.8 * t + 0.3 * t**2) / t
        exact = quad(
            lambda x: (
                -2 * (OUTER - x * x) * potential(OUTER - x * x) * (1 + 0.8 * x + 0.3 * x * x)
            ),
            0,
            np.sqrt(OUTER - INNER),
        )[0]
        np.testing.assert_allclose(coeff @ M @ current, exact, rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("refine_ends", [False, True])
def test_periodic_observer_matches_forward_geographic_source_moments(
    basis_module, geometry, refine_ends
):
    """Check Fourier phases against both physical leg currents."""
    from experiments.igrf.closed_tube_currents import closed_shell_source_moments
    from periodic_current_observation import periodic_flux_work
    from periodic_current_work import periodic_apex_edges
    from regular_cap_weak_faraday import closed_meridian_rule

    r = 1.31
    d = np.sqrt(OUTER - r)
    order, q, nv = 5, 8, 32
    h = SHBasis(7, 7, legendre_method="scipy")
    apex = periodic_apex_edges(refine_ends)
    b, w = closed_meridian_rule(r, q, turn_panels=2, apex_edges=apex)
    vv = np.tile(2 * np.pi * np.arange(nv) / nv, len(b))

    def sources(u, v):
        return None, np.column_stack(
            (
                longitude_transport(u, v, order)[1],
                spline_meridional_transport(u, v, apex, order)[1],
            )
        )

    jr, df = closed_shell_source_moments(
        geometry, h, sources, d, np.repeat(b, nv), vv, np.repeat(w, nv) * (2 * np.pi / nv)
    )
    rng = np.random.default_rng(1237)
    for T, P in ((rng.normal(size=(len(h.n), 3)), None), (None, rng.normal(size=(len(h.n), 3)))):
        expected = T.T @ jr if P is None else P.T @ df / d
        assert np.linalg.norm(expected) > 0.1
        np.testing.assert_allclose(
            periodic_flux_work(geometry, h, r, T, P, order, q, nv, 2, apex_edges=apex),
            expected,
            atol=2e-11,
        )


def test_radial_green_and_weak_perimeter_recover_manufactured_normal_field(basis_module):
    """A manufactured poloidal field fixes sign and normalization."""
    from common_poloidal_field import radial_trial
    from grazing_closed_flux import poloidal_weights
    from periodic_radial_reconstruction import (
        perimeter_test_load,
        radial_source_load,
        radial_test_field,
    )

    ell = np.array([2, 5])
    N = ell * (ell + 1)
    omega = 4 * np.pi / (2 * ell + 1)
    sample = np.array([1.08, 1.29, 1.485])
    perimeter = np.array([[0.3, -0.7], [-0.5, 0.4], [0.6, 0.8]])

    def field(r):
        return (r - INNER) * (OUTER - r)

    # Manufacture j_DF from -s'' + l(l+1)s/r² = -r j_DF.
    # The observable is Br = l(l+1)s/r² on the physical perimeter.
    def current(r):
        return -(2 + N * field(r)[:, None] / r[:, None] ** 2) / r[:, None]

    exact = np.sum(perimeter * N * field(sample)[:, None] / sample[:, None] ** 2)
    rr, green = poloidal_weights(ell, [sample], [perimeter], 32)
    np.testing.assert_allclose(np.sum(green[:, :, 0] * current(rr)), exact, rtol=2e-12)
    b, r, w = radial_trial(8, [], 10)
    rr, M = radial_source_load(b, 32)
    V, D = b(r), b(r, nu=1)
    test = b(sample).T @ (perimeter / (omega * sample[:, None] ** 2))
    source = M @ current(rr)
    K0 = D.T @ (w[:, None] * D)
    K1 = V.T @ ((w / r**2)[:, None] * V)
    coefficients = radial_test_field(ell, K0, K1, source[..., None])[..., 0]
    np.testing.assert_allclose(
        b(sample) @ coefficients,
        np.broadcast_to(field(sample)[:, None], perimeter.shape),
        rtol=3e-12,
    )
    observed = 0
    for j, n in enumerate(N):
        observed += omega[j] * n * test[:, j] @ np.linalg.solve(K0 + n * K1, source[:, j])
    np.testing.assert_allclose(observed, exact, rtol=2e-12)

    # The actual closed circuit subtracts two curved legs. Their
    # radial sample points and signed magnetic moments need not match.
    other = np.array([1.12, 1.39])
    moment = np.array([[-0.5, 0.6], [0.1, -0.2]])
    expected = exact - np.sum(moment * N * field(other)[:, None] / other[:, None] ** 2)
    _, other_green = poloidal_weights(ell, [other], [moment], 32)
    np.testing.assert_allclose(
        np.sum((green[..., 0] - other_green[..., 0]) * current(rr)), expected, rtol=2e-12
    )
    pair = perimeter_test_load(b, ell, [sample, other], [perimeter, moment])
    reciprocal = radial_test_field(ell, K0, K1, pair)[..., 0]
    np.testing.assert_allclose(np.sum(reciprocal * source * (omega * N)), expected, rtol=2e-12)


@pytest.mark.parametrize("both_ends", [False, True])
def test_interpolated_fac_preserves_the_bounded_turning_current(basis_module, both_ends):
    """Both radial coordinates retain the physical turning factor."""
    from lower_fac_interpolation import interpolation_rule

    lo, hi = INNER, INNER + 0.015
    target = lo + (hi - lo) * np.array([0.0001, 0.11, 0.4, 0.83, 0.999])
    nodes, project = interpolation_rule(lo, hi, 8, target, both_ends=both_ends)

    def current(r):
        x, y = np.sqrt(hi - r), np.sqrt(r - lo)
        s = 2 / np.pi * np.arctan2(x, y) if both_ends else x / np.sqrt(hi - lo)
        # The current diverges at the upper endpoint; x*j is regular.
        return np.column_stack((1 + s**7, s - 2 * s**3)) / x[:, None]

    np.testing.assert_allclose(project @ current(nodes), current(target), rtol=2e-11, atol=2e-11)


def test_same_field_cutoff_budget_requires_the_whole_gap(basis_module, monkeypatch, tmp_path):
    """Opposite shell errors cancel in the signed radial integral."""
    import periodic_footprint_work as obs

    F = np.array([4.0, 6.0])
    r, w = np.array([1.1, 1.4]), np.array([0.2, 0.3])
    common = dict(paths=[3], current_orders=[80])
    meta = dict(solution_sha256="s", geometry_sha256="g", radial_order=8)
    field = dict(meta, field_rule=[48, 80, 288, 10], endpoints=[[[1.2, 1, 0.01, 0.02]] * 2])
    fields = np.zeros((1, 2, 1, 2, 1, 1))
    fields[0, 1, 0, :, 0, 0] = [8.5, 9.85]
    inputs = {
        "solution": (
            dict(**common, native_components_V=np.array([2, 9]).reshape(1, 2, 1, 1)),
            dict(meta, sha256="s"),
        ),
        "geographic": (dict(**common, cutoffs=[1, 2], components_V=fields), meta),
        "joined": (
            dict(
                **common,
                shells=[0, 1],
                radii=r,
                weights=w,
                toroidal_V_per_shell=F.reshape(2, 1, 1, 1),
            ),
            field,
        ),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=[[1.0]]),
            meta,
        ),
    }
    # Higher degree errs on opposite sides of the two full-shell
    # measurements: (3.5-4) + (6.1-6) = -0.4, not +0.6.
    for i, modes in enumerate(([3, 3.5], [5, 6.1])):
        inputs[str(i)] = (
            dict(
                paths=[3],
                radii=r,
                weights=w,
                shells=[i],
                cutoffs=[1, 2],
                drive=np.ones((1, 1)),
                drive_paths=[3],
                full_V=F[i : i + 1, None, None],
                projected_V=np.asarray(modes).reshape(1, 1, 2, 1, 1),
            ),
            dict(field, observations=[[384, 10]]),
        )

    def read(path, provenance, *, keys=None):
        a, m = inputs[Path(path).name]
        return {k: np.asarray(a[k]) for k in (a if keys is None else keys)}, m

    monkeypatch.setattr(obs, "read_arrays", read)
    out = tmp_path / "budget.npz"
    args = tmp_path, out, "solution", "geographic", "joined"
    for incomplete in (["1"], ["0", "0"]):
        with pytest.raises(ValueError, match="every contributing radial sample exactly once"):
            obs.angular_budget(*args, incomplete)
    obs.angular_budget(*args, ["1", "0"])
    with np.load(out) as a:
        np.testing.assert_allclose(a["radial_sampling_V"], 1)
        np.testing.assert_allclose(a["forward_minus_dual_V_per_shell"], 0)
        np.testing.assert_allclose(a["cutoff_V"].ravel(), [-2, -0.4])
        np.testing.assert_allclose(a["common_band_V"].ravel(), [0.5, 0.25])

    # Remeasuring the final old band supplies a check, not an extra
    # contribution to T. Then hold P fixed and add signed new work.
    field["sha256"] = "joined"
    fields[0, 0, 0, 1] = 2.0
    for i, band in enumerate(([0.5, 1.0], [0.95, -2.0])):
        inputs[str(i)] = (
            dict(
                **common,
                radii=r,
                weights=w,
                shells=[i],
                cutoffs=[1, 2, 3],
                voltage_per_band_V=np.asarray(band).reshape(1, 1, 2, 1, 1),
            ),
            dict(field, source_rules={}, provenance={"reference": "joined"}),
        )
    out = tmp_path / "physical.npz"
    obs.higher_toroidal_budget(tmp_path, out, "geographic", "joined", ["1", "0"])
    with np.load(out) as a:
        np.testing.assert_allclose(a["overlap_difference_V"], 0.1)
        np.testing.assert_allclose(a["toroidal_V"].ravel(), [9.85, 8.85])
        np.testing.assert_allclose(a["combined_V"].ravel(), [11.85, 10.85])


def test_panel_green_resolves_current_ending_inside_gap(basis_module):
    """A 1/sqrt(edge-r) source with zero field outside its support."""
    from grazing_closed_flux import panel_poloidal_weights

    ell = np.array([2, 5, 5])
    N = ell * (ell + 1)
    edge = 1.314
    legs = [np.array([INNER, 1.09, 1.302, 1.37]), np.array([1.18, edge, OUTER])]
    weights = [np.arange(12).reshape(4, 3) / 10, np.arange(9).reshape(3, 3) / 7]
    r, W = panel_poloidal_weights(ell, legs, weights, [INNER, edge, OUTER], 16)
    rs, Ws = panel_poloidal_weights(ell, legs, weights, [INNER, edge, OUTER], 16, intervals=[1])
    np.testing.assert_array_equal(rs, r[16:])
    np.testing.assert_array_equal(Ws, W[16:])
    # Manufacture s=(r-I)(edge-r)^(3/2) below edge and zero above.
    # Both s and s' vanish at the cutoff: there is no delta-current.
    at = r < edge
    x, y = np.sqrt(edge - r[at]), r[at] - INNER
    s, d2s = y * x**3, -3 * x + 0.75 * y / x
    current = np.zeros((len(r), len(ell)))
    current[at] = (d2s[:, None] - N * s[:, None] / r[at, None] ** 2) / r[at, None]
    for i, (u, moment) in enumerate(zip(legs, weights, strict=True)):
        flux = (u - INNER) * np.maximum(edge - u, 0) ** 1.5
        expected = np.sum(moment * N * (flux / u**2)[:, None], axis=0)
        np.testing.assert_allclose((W[..., i] * current).sum(0), expected, atol=2e-13)


def test_toroidal_circuit_integrates_source_and_perimeter_endpoints(basis_module, monkeypatch):
    """Source and observing legs terminate at three different radii."""
    import closed_footprint_voltage as observer

    # Manufacture unit oriented radial moments at the north pole,
    # where Y10=1. No IGRF geometry or boundary law is under test.
    def radial_moment(geo, r, end, order):
        if r < end[0] + end[2]:
            yield np.array([[0, 0, r]]), np.array([[0, 0, 1]])

    monkeypatch.setattr(observer, "footprint_legs", radial_moment)
    pair = np.array([[[1.18, 0, 0.01, 0.01], [1.40, 0, 0.02, 0.01]]])
    edge = 1.31
    h = SHBasis(1, 0, legendre_method="scipy")
    radii, fields = observer.footprint_weights(
        None, [], h, pair, "toroidal", 12, 4, source_panels=([edge], 4)
    )
    terms = [W[0, 0] - W[0, 1] if r < edge else 0 for r, W in fields]
    assert len(terms) == len(radii)
    # Integral of r²/[l(l+1)] between the two effective endpoints.
    np.testing.assert_allclose(sum(terms), (1.19**3 - edge**3) / 6, atol=2e-13)


def test_panel_green_at_the_full_geographic_observation_degree(basis_module):
    """Check short radial Green scales, not only broad harmonics."""
    from grazing_closed_flux import panel_poloidal_weights

    ell = np.array([64, 96, 176, 208])
    N = ell * (ell + 1)
    edges = np.linspace(INNER, OUTER, 25)
    edge = edges[14]
    radii = np.array([INNER, 1.07, 1.19, edge - 0.003, edge, 1.39, OUTER])
    legs = [np.array([r]) for r in radii]
    moments = [np.ones((1, len(ell))) for _ in radii]
    field = (radii - INNER) * np.maximum(edge - radii, 0) ** 1.5
    expected = field[:, None] * N / radii[:, None] ** 2
    errors = []
    for order in (4, 8):
        r, W = panel_poloidal_weights(ell, legs, moments, edges, order)
        inside = r < edge
        u, x = r[inside], np.sqrt(edge - r[inside])
        s, d2s = (u - INNER) * x**3, -3 * x + 0.75 * (u - INNER) / x
        j = (d2s[:, None] - s[:, None] * N / u[:, None] ** 2) / u[:, None]
        measured = np.einsum("rlp,rl->pl", W[inside], j)
        np.testing.assert_array_equal(measured[[0, -1]], 0)
        errors.append(
            np.linalg.norm(measured - expected, axis=0) / np.linalg.norm(expected, axis=0)
        )
    assert np.max(errors[0]) < 5e-4
    assert np.max(errors[1]) < 1e-8


def test_radial_splines_and_green_rule_use_identical_turning_current(basis_module):
    """Test the exact weak load of a current with a turning point."""
    from common_poloidal_field import radial_trial
    from grazing_closed_flux import panel_poloidal_weights
    from numpy.polynomial import Polynomial
    from periodic_radial_reconstruction import panel_radial_source_load

    edges = [INNER, 1.16, 1.31, OUTER]
    x = Polynomial([0, 1])
    totals = 0
    source = []
    order = 5
    green_nodes, _ = panel_poloidal_weights(
        np.array([2]), [np.array([1.24])], [np.ones((1, 1))], edges, order
    )
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        r = hi - x**2
        y = (k + 1) - 0.4 * x + 3 * x**3
        primitive = (-2 * r * (r - INNER) * (OUTER - r) * y).integ()
        totals += primitive(np.sqrt(hi - lo)) - primitive(0)
        xx = np.sqrt(hi - green_nodes[k * order : (k + 1) * order])
        source.extend(y(xx) / xx)
    for panels in (4, 9):
        b, nodes, _ = radial_trial(panels, [], 4)
        r, weak_load = panel_radial_source_load(b, edges, order)
        np.testing.assert_array_equal(r, green_nodes)
        # This global quadratic belongs to both cubic Dirichlet trials.
        test = np.linalg.lstsq(b(nodes), (nodes - INNER) * (OUTER - nodes), rcond=None)[0]
        np.testing.assert_allclose(test @ weak_load @ source, totals, rtol=8e-14)


def test_observed_bands_add_signed_flux_on_each_physical_drive(
    basis_module, monkeypatch, tmp_path
):
    """A field can cancel in one band and reinforce in the next."""
    import periodic_current_observation as observer

    rate = np.array([[1.0, 2.0], [-1.0, 3.0]])
    base = np.array([[3.0, -2.0], [4.0, 1.0]])
    p = np.array([[[1.0, 0.0], [-1.0, 2.0]], [[0.0, 1.0], [2.0, -1.0]]])
    t = np.stack((-p[0], 2 * p[1]))
    fresh_p = np.array([[[2.0, -1.0]], [[3.0, 0.0]], [[0.0, 2.0]]])
    fresh_t = np.array([[[-1.0, -2.0]], [[-3.0, 0.0]], [[0.0, -1.0]]])
    tag = dict(geometry_sha256="manufactured")

    def packet(path, provenance, **kwargs):
        name = path.name
        if name.startswith("smooth-upper"):
            return dict(physical_drive_gram=np.diag([1.0, 4.0])), tag
        if "independent" in name:
            B = base[None, None, None, None]
            return dict(closed_V=B, poloidal_V=2 * B, toroidal_V=-B, native_V=base), tag
        if "switch" in name:
            return dict(
                rate=rate[None, None],
                bands=np.array([5]),
                trials=np.array([[2, 1]]),
                native_V=base,
            ), dict(tag, voltage_unit=2.0)
        if name.startswith("shifted-"):
            part = name.removeprefix("shifted-")
            field = fresh_p if part == "poloidal" else fresh_t
            return dict(paths=np.array([10]), flux=field), dict(
                tag, component=part, bands=[[1, 144], [145, 176], [177, 208]], endpoints=[[10, 11]]
            )
        field = p if name == "poloidal" else t
        # Intentionally store the physical paths in reverse order.
        return dict(paths=np.array([1, 0]), flux=field[:, ::-1]), dict(
            tag, component=name, bands=[[145, 176], [177, 208]], endpoints=[[1, 2], [0, 1]]
        )

    monkeypatch.setattr(observer, "read_arrays", packet)
    result = {}
    monkeypatch.setattr(
        observer,
        "write_packet",
        lambda path, data, report, **kwargs: result.update(data=data, report=report),
    )
    observer.compare_tail(
        tmp_path,
        tmp_path / "result",
        [tmp_path / s for s in ("poloidal", "toroidal", "shifted-poloidal", "shifted-toroidal")],
    )
    expected = np.stack((base, base, base + 6 * p[1] @ rate))
    expected = np.concatenate((expected, 2 * np.cumsum(fresh_p + fresh_t, axis=0) @ rate), axis=1)
    for x in result["data"]["observed_V"]:
        np.testing.assert_array_equal(x[0, 0], expected)
    np.testing.assert_allclose(
        result["data"]["voltage_max_V"][0, 0, 0], np.linalg.norm(expected / [1.0, 2.0], axis=-1)
    )
    assert result["report"]["paths"] == [0, 1, 10]


def test_matched_field_resolve_recovers_physical_rates_and_cross_energy(basis_module, monkeypatch):
    """Compare the assembled equations with a separate dense model."""
    import apex_height_solve as model

    rng = np.random.default_rng(942)
    n, old = 9, 5
    f, h = rng.normal(size=(17, n)), rng.normal(size=(15, n))
    P, T = f.T @ f, h.T @ h
    Q = np.eye(n)
    Q[:4, 1] = [0.25, 1.5, -0.1, 0.4]
    ps, ts = Q.T @ P @ Q, Q.T @ T @ Q
    E = np.zeros((n, 3))
    E[:3] = rng.normal(size=(3, 3))
    # Circuit 0 is a represented undriven current; 7 is held out.
    wp, wt = (rng.normal(size=(3, n)) @ Q for _ in range(2))
    wp[0], wt[0] = P[3] @ Q, T[3] @ Q
    paths = np.array([0, 2, 7])
    phase = np.array([65, -65, 80, -80])
    X = rng.normal(size=(old, 3))
    action = ts[:, :old] @ X
    radii = np.array([1.17, 1.33])
    weights = np.array([0.4, 0.6])
    profile = np.zeros(len(phase), dtype=int)
    a = {}

    def put(name, data, **meta):
        a[name] = data, dict(geometry_sha256="g", solution_sha256="s", **meta)

    put(
        "source",
        dict(
            old_indices=np.arange(3),
            paths=paths[:2],
            rate=(Q[:old, :old] @ X)[None, None],
            difference_rate=X[None, None, 1:2],
        ),
        sha256="s",
        native_observation_degree=96,
        coarse_edges=[1.1, 1.5],
        apex_edges=[1.1, 1.3, 1.5],
        voltage_unit=2.5,
        difference_work=dict(coordinates="basis", poloidal="difference"),
    )
    put(
        "basis",
        dict(change=Q[:4, 1:2], replaced=np.array([1]), old_indices=np.arange(3)),
        sha256="c",
    )
    put(
        "difference",
        dict(mutual=ps[None, 1:2, :old], self_work=ps[None, 1:2, 1:2]),
        coordinates_sha256="c",
    )
    put("crossed-apex-poloidal-work-20261125.npz", dict(work=P[None, :3, :3]))
    for name, j in (("complete", 3), ("bisected", 4)):
        put(
            f"{name}-apex-poloidal-work-20261125.npz",
            dict(mutual=P[None, j : j + 1, :j], self_work=P[None, j : j + 1, j : j + 1]),
        )
    put(
        "new",
        dict(
            mutual=ps[old:, :old],
            self_work=ps[old:, old:],
            paths=paths[:2],
            test_cross=wp[:2, old:],
            profile=profile,
            signed_order=phase,
        ),
        sha256="p",
        coordinates_sha256="c",
        degree=96,
        first_order=65,
        order=80,
    )
    put(
        "perimeters",
        dict(
            paths=paths,
            profile=profile,
            signed_order=phase,
            test_cross=wp[:, old:],
            perimeter_minus_weak=np.zeros((2, 4)),
        ),
        poloidal_sha256="p",
    )
    put(
        "bisected-apex-poloidal-traces-20261126.npz",
        dict(paths=paths, test_work=wp[None, :, :old]),
    )
    for j, w in enumerate(weights):
        put(
            str(j),
            dict(
                work=w * ts,
                test_cross=w * wt,
                radii=radii,
                weights=weights,
                paths=paths,
                shells=[j],
            ),
            coordinates_sha256="c",
            order=80,
            rule=[2, 80, 180, 6],
            old_count=old,
        )
    put(
        "action",
        dict(
            paths=paths[:2],
            drive=np.eye(3),
            action=action[:old],
            new_toroidal_work=action[old:],
            gram=X.T @ action[:old],
            observed_V=2.5 * wt[:2, :old] @ X,
            radii=radii,
            weights=weights,
            shells=[0, 1],
        ),
        rule=[2, 80, 180, 6],
    )
    put("cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", dict(work=E[:3]))
    put(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        dict(physical_drive_gram=np.eye(3)),
    )

    def read(path, provenance, keys=None):
        data, meta = a[Path(path).name]
        provenance[str(path)] = meta.get("sha256", str(path))
        # As with a real archive, each read returns fresh arrays. The
        # shell assembly legitimately accumulates into its first block.
        return {k: np.array(v) for k, v in data.items() if keys is None or k in keys}, meta

    monkeypatch.setattr(model, "read_arrays", read)
    result = {}
    monkeypatch.setattr(model, "write_packet", lambda path, data, meta, **k: result.update(data))
    model.angular_switch(Path("."), "source", "new", ["1", "0"], "perimeters", "action", "result")
    for k, m in enumerate((64, 72, 80)):
        ids = np.r_[:old, old + np.flatnonzero(abs(phase) <= m)]
        x = np.zeros_like(E)
        x[ids] = np.linalg.solve((P + T)[np.ix_(ids, ids)], -E[ids])
        np.testing.assert_allclose(result["rate"][k], x, atol=8e-15)
        np.testing.assert_allclose(
            result["native_V"][k], 2.5 * (wp + wt) @ np.linalg.solve(Q, x), atol=3e-14
        )
        np.testing.assert_allclose(result["native_V"][k, 0], 0, atol=2e-14)
        p, t, w = result["magnetic_and_upper_rate_gram"][k]
        np.testing.assert_allclose(p, x.T @ P @ x, atol=2e-15)
        np.testing.assert_allclose(t, x.T @ T @ x, atol=2e-15)
        np.testing.assert_allclose(p + t, w, atol=2e-15)
    assert np.linalg.norm(result["native_V"][-1, 2]) > 0.01
    # Fixing the old physical rates projects the best correction
    # into the added current space; it cannot capture more magnetic
    # energy than the full, coupled re-solve.
    H = P + T
    coarse, full = result["rate"][0], result["rate"][-1]
    defect = H[old:] @ coarse
    frozen = np.linalg.solve(H[old:, old:], -defect)
    np.testing.assert_allclose(result["missing_after_field_resolve_V"], 2.5 * defect, atol=2e-14)
    np.testing.assert_allclose(
        result["frozen_current_correction_gram"], frozen.T @ H[old:, old:] @ frozen, atol=2e-14
    )
    np.testing.assert_allclose(
        result["full_current_correction_gram"], (full - coarse).T @ H @ (full - coarse), atol=2e-14
    )
    np.testing.assert_allclose(result["full_rate_gram"], full.T @ H @ full, atol=2e-14)
    assert (
        np.linalg.eigvalsh(
            result["full_current_correction_gram"] - result["frozen_current_correction_gram"]
        )[0]
        > -2e-14
    )
    np.testing.assert_allclose(
        result["frozen_circuit_change_V"], 2.5 * (wp + wt)[:, old:] @ frozen
    )
    np.testing.assert_allclose(
        result["full_circuit_change_V"], result["native_V"][-1] - result["native_V"][0], atol=2e-14
    )
    # Add a magnetic field (not a new physical current). Independent
    # dense self/mutual and circuit work must predict the new rates
    # and fluxes on both the represented and the held-out circuit.
    a["reference"] = (
        {k: np.asarray(v) for k, v in result.items()},
        dict(
            sha256="old",
            geometry_sha256="g",
            baseline_sha256="s",
            provenance={"new": "p", "perimeters": "perimeters", "action": "action"},
        ),
    )
    W = rng.normal(size=(2, 2, n))
    F = rng.normal(size=(2, 2, len(paths)))
    F[:, :, 0] = W[:, :, 3]
    a["compact"] = (
        dict(
            radii=radii,
            weights=weights,
            shells=np.arange(2),
            paths=paths,
            replaced=np.array([1]),
            current_factor=W,
            difference_factor=(W @ Q)[..., 1:2],
            circuit_factor=F,
        ),
        dict(
            solution_sha256="old",
            baseline_sha256="s",
            geometry_sha256="g",
            coordinates_sha256="c",
            old_rule=[2, 80, 180, 6],
            fine_rule=[2, 140, 300, 6],
        ),
    )
    model.angular_switch(
        Path("."),
        "source",
        "new",
        ["0", "1"],
        "perimeters",
        "action",
        "result",
        compact_field=["reference", "compact"],
    )
    added = W.reshape(-1, n)
    h = P + T + added.T @ added
    obs = np.linalg.solve(Q.T, (wp + wt).T).T + F.reshape(-1, len(paths)).T @ added
    for k, m in enumerate((64, 72, 80)):
        ids = np.r_[:old, old + np.flatnonzero(abs(phase) <= m)]
        x = np.zeros_like(E)
        x[ids] = np.linalg.solve(h[np.ix_(ids, ids)], -E[ids])
        np.testing.assert_allclose(result["rate"][k], x, atol=2e-15)
        np.testing.assert_allclose(result["native_V"][k], 2.5 * obs @ x, atol=1e-14)
        np.testing.assert_allclose(result["native_V"][k, 0], 0, atol=1e-14)
        original = a["reference"][0]["rate"][k]
        np.testing.assert_allclose(result["rate_change"][k], x - original, atol=3e-15)
        np.testing.assert_allclose(
            E.T @ result["rate_change"][k], (added @ original).T @ (added @ x), atol=2e-15
        )
    with pytest.raises(AssertionError):
        model.angular_switch(
            Path("."), "source", "new", ["0", "0"], "perimeters", "action", "result"
        )


def test_angular_geographic_voltage_requires_common_sources_and_keeps_signed_work(
    basis_module, monkeypatch
):
    """Measure the physical rates, independent of their solved work."""
    import periodic_current_observation as observer

    rng = np.random.default_rng(88)
    W = rng.normal(size=(2, 2, 2, 5))
    W[:, :, 0] = 0
    rate = rng.normal(size=(3, 5, 2))
    before = rng.normal(size=(3, 2))
    native = rng.normal(size=(3, 2, 2))
    paths, phases = [0, 7], np.array([65, -65])
    common = dict(
        geometry_sha256="g",
        apex_edges=[1, 1.2, 1.5],
        paths=paths,
        endpoints=[0, 1],
        perimeter_rule=[96, 48],
        source_rule=[16, 384],
        support_order=4,
        bands=[[1, 5], [6, 8]],
    )
    data = {
        "solve": (
            dict(
                rate=rate,
                native_V=native,
                paths=np.array(paths),
                signed_order=phases,
                profile=[0, 0],
                current_orders=[64, 72, 80],
            ),
            dict(**common, sha256="s", baseline_sha256="b", old_count=3, voltage_unit=4),
        ),
        "bisected-apex-switch-20261125.npz": (dict(rate=before[None, None]), dict(sha256="b")),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=np.diag([1.0, 4.0])),
            dict(geometry_sha256="g"),
        ),
    }
    for k, component in enumerate(("poloidal", "toroidal")):
        meta = dict(**common, component=component, source_shell_count=20 + k)
        data[component + "-old"] = (
            dict(parent_flux=W[k, :, :, :2], flux=W[k, :, :, 2:3]),
            dict(**meta, measured_parent_currents=True),
        )
        data[component + "-added"] = (
            dict(flux=W[k, :, :, 3:], signed_order=phases, profile=[0, 0]),
            dict(**meta, baseline_sha256="b"),
        )
    monkeypatch.setattr(observer, "read_arrays", lambda path, pr, keys=None: data[Path(path).name])
    result = {}
    monkeypatch.setattr(observer, "write_packet", lambda path, a, meta, **k: result.update(a))
    parts = ["toroidal-added", "poloidal-old", "toroidal-old", "poloidal-added"]
    observer.angular_voltage(Path("."), "out", "solve", parts)
    expected = 4 * W.sum(0).cumsum(0)
    np.testing.assert_allclose(result["geographic_V"], [expected @ x for x in rate], atol=2e-14)
    np.testing.assert_allclose(
        result["original_geographic_V"], expected[:, :, :3] @ before, atol=2e-14
    )
    maximum = np.linalg.norm(np.array([expected @ x for x in rate]) / [1, 2], axis=-1)
    np.testing.assert_allclose(result["geographic_max_V"], maximum)
    assert np.all(np.isnan(result["native_on_geographic_worst_V"][:, 0]))
    data["toroidal-added"][1]["source_shell_count"] += 1
    with pytest.raises(AssertionError):
        observer.angular_voltage(Path("."), "out", "solve", parts)


def test_upper_circuits_retain_the_signed_drive_when_adding_closed_facs(basis_module, monkeypatch):
    """A closed FAC still induces flux in an upper loop."""
    import periodic_current_observation as observer

    rng = np.random.default_rng(729)
    rate = rng.normal(size=(3, 4, 2))
    old_rate = rng.normal(size=(2, 2))
    old, added, applied = rng.normal(size=(3, 40, 2))
    phases = dict(profile=[0, 0], signed_order=[65, -65])
    meta = dict(geometry_sha256="geometry", sha256="observation")
    data = {
        "solve": (
            dict(rate=rate, current_orders=[64, 72, 80], **phases),
            dict(**meta, old_count=2, baseline_sha256="base", voltage_unit=3.0),
        ),
        "bisected-apex-switch-20261125.npz": (
            dict(rate=old_rate[None, None]),
            dict(sha256="base"),
        ),
        "bisected-apex-complete-independent-switch-20261125.npz": (
            dict(
                upper_applied_V=applied,
                upper_V_per_current=old,
                upper_V=(applied + old @ old_rate)[None, None],
            ),
            meta,
        ),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=np.eye(2)),
            meta,
        ),
    }
    groups = ("original", "new", "fresh")
    for name, ix in zip(groups, np.split(np.arange(40), [8, 24]), strict=True):
        ref = dict(**meta, paths=ix.tolist(), bands=[[1, 4], [5, 6]], source_rule=[16, 384])
        data[f"bisected-apex-geographic-{name}-20261125.npz"] = ({}, ref)
        data[name] = (
            dict(flux=np.stack((2 * added[ix], -added[ix])), **phases),
            dict(**ref, component=name, baseline_sha256="base"),
        )
    monkeypatch.setattr(observer, "read_arrays", lambda path, pr, keys=None: data[Path(path).name])
    result = {}
    monkeypatch.setattr(observer, "write_packet", lambda path, a, meta, **k: result.update(a))
    observer.angular_upper_voltage(Path("."), "out", "solve", groups[::-1])
    expected = applied + old @ rate[:, :2] + 3.0 * added @ rate[:, 2:]
    np.testing.assert_allclose(result["upper_V"], expected, atol=2e-14)
    np.testing.assert_allclose(result["parent_replay_V"], 0, atol=1e-14)
    assert result["upper_percent"].shape == (3, 5)
    with pytest.raises(ValueError, match="All three"):
        observer.angular_upper_voltage(Path("."), "out", "solve", groups[:2])


def test_compensating_old_currents_preserves_the_full_magnetic_equation(basis_module):
    """A closed, undriven FAC still changes the driven currents."""
    from coupled_apex_response import compensated_fields, equilibrium_in_spans

    H = np.array(
        [[4.0, 1.0, 0.0, 2.0], [1.0, 3.0, 1.0, 0.0], [0.0, 1.0, 4.0, -1.0], [2.0, 0.0, -1.0, 5.0]]
    )
    drive = np.array([[2.0], [-1.0], [3.0], [0.0]])
    old = H[:3, :3]
    X = np.array([[1.0], [2.0], [0.0]])
    U = -np.linalg.solve(old, old @ X + drive[:3])
    V = -np.linalg.solve(old, H[:3, 3:])
    basis = np.zeros((4, 3))
    basis[:3] = np.column_stack((X, U, V))
    Y = np.eye(4)[:, -1:]
    B = compensated_fields(basis, Y)
    np.testing.assert_array_equal(B[:, 3:] - B[:, 2:3], Y)
    np.testing.assert_array_equal(drive.T @ Y, 0)
    trials = B @ equilibrium_in_spans(B.T @ H @ B, B.T @ drive)
    np.testing.assert_allclose(trials[0, :3], X)
    np.testing.assert_allclose((H @ trials[2] + drive)[:3], 0, atol=3e-14)
    np.testing.assert_allclose((H @ trials[2] + drive)[3, 0], -19 / 40)
    np.testing.assert_allclose(trials[-1], -np.linalg.solve(H, drive), atol=3e-14)
    np.testing.assert_array_equal(compensated_fields(basis[None], Y[None]), B[None])


def test_complete_residual_adds_new_currents_without_refitting_a_loop(basis_module):
    """Work on a new field equals its pairing with the old equations."""
    from current_krylov import old_current_directions
    from green_switch_iteration import magnetic_span_step

    rng = np.random.default_rng(853)
    fields = rng.normal(size=(13, 8))
    H = fields.T @ fields
    old = rng.normal(size=(6, 2))
    K = np.zeros((8, 4))
    K[:6, :2], K[6:, 2:] = old, np.eye(2)
    drive = rng.normal(size=(8, 2))
    drive[6:] = 0
    exact = -np.linalg.solve(H, drive)
    initial = K @ magnetic_span_step(K.T @ H @ K, K.T @ drive)
    residual = H @ initial + drive
    W = old_current_directions(
        np.eye(6), np.ones(6), residual[:6], old, H[:6, :6] @ old, old.T @ H[:6, :6] @ old
    )
    np.testing.assert_allclose(W.T @ H[:6, :6] @ old, 0, atol=4e-14)
    Z = np.vstack((W, np.zeros((2, 2))))
    np.testing.assert_allclose(W.T @ (H @ K)[:6], (fields @ Z).T @ (fields @ K), atol=5e-14)
    trial = np.column_stack((K, Z))
    after = trial @ magnetic_span_step(trial.T @ H @ trial, trial.T @ drive)
    assert np.linalg.norm(fields @ (after - exact)) < np.linalg.norm(fields @ (initial - exact))


def test_old_and_finer_currents_use_all_cross_terms_of_the_same_field(basis_module):
    """Compare the work blocks with the physical fields."""
    from coupled_apex_response import compensated_fields
    from current_krylov import extend_magnetic_work, retained_sources
    from green_switch_iteration import magnetic_span_step

    rng = np.random.default_rng(416)
    p, t = rng.normal(size=(2, 13, 10))
    # Eight original currents, two finer ones. The last two fields in
    # the starting basis contain both an original and a finer source.
    old, W = np.split(np.linalg.qr(rng.normal(size=(8, 8)))[0], [6], axis=1)
    basis = compensated_fields(np.pad(old, ((0, 2), (0, 0))), np.eye(10)[:, -2:])
    add = np.pad(W, ((0, 2), (0, 0)))
    all_currents = np.column_stack((basis, add))
    np.testing.assert_array_equal(retained_sources(old[:, :2], old[:, 2:], [W]), all_currents[:8])
    H = p.T @ p + t.T @ t
    P, T = extend_magnetic_work(
        (p @ basis).T @ (p @ basis),
        (t @ basis).T @ (t @ basis),
        basis[:8],
        basis[8:],
        W,
        t[:, :8].T @ (t @ add),
        t[:, :8].T @ t[:, 8:],
        add.T @ H @ basis,
        (p @ add).T @ (p @ add),
    )
    for form, field in ((P, p), (T, t)):
        physical = field @ all_currents
        np.testing.assert_allclose(form, physical.T @ physical, atol=2e-14)
    drive = np.pad(rng.normal(size=(8, 2)), ((0, 2), (0, 0)))
    # No upper work is applied to the two closed finer currents.
    rates = all_currents @ magnetic_span_step(P + T, all_currents.T @ drive)
    np.testing.assert_allclose(rates, -np.linalg.solve(H, drive), rtol=2e-13, atol=1e-15)


def test_separate_external_and_finer_fac_loads_recover_the_full_residual(basis_module):
    """Test two drives and a signed closed FAC."""
    from coupled_apex_response import old_current_load_defects

    rng = np.random.default_rng(163)
    field = np.eye(6)
    field[:, -1] = [0.5, -1, 0.25, 2, -3, 1]
    H = field.T @ field
    old = np.eye(5)[:, :3]
    force = rng.normal(size=(5, 2))
    B = H[:5, 5:]
    tests = H[:5, :5] @ old
    gram = old.T @ tests
    drive_defect, finer_defect = old_current_load_defects(
        gram, old.T @ force, old.T @ B, tests, force, B
    )
    y = np.array([[0.9, -1.3]])
    for amp in (np.zeros_like(y), y, -y):
        total_force = force + B @ amp
        measured = total_force - tests @ np.linalg.solve(gram, old.T @ total_force)
        np.testing.assert_allclose(drive_defect + finer_defect @ amp, measured, atol=4e-14)
    np.testing.assert_allclose(old.T @ finer_defect, 0, atol=2e-14)
    np.testing.assert_array_equal(finer_defect[:, 0], [0, 0, 0, 2, -3])


def test_finite_apex_enclosure_integrates_every_pattern_on_both_legs(basis_module):
    """Compare endpoint transport with direct volume FAC quadrature."""
    from grazing_current_contours import enclosed_apex_currents

    count, order, cell = 8, 6, 4
    coarse = np.linspace(INNER, OUTER, 8)
    fine = np.linspace(INNER, OUTER, 15)
    ub, vb = [1.211, 1.429], [6.12, 6.47]

    def points(bounds, breaks):
        lo, hi = bounds
        cuts = np.r_[lo, breaks[(lo < breaks) & (breaks < hi)], hi]
        z, w = roots_legendre(12)
        return (
            (cuts[:-1, None] + np.diff(cuts)[:, None] * (1 + z) / 2).ravel(),
            (np.diff(cuts)[:, None] * w / 2).ravel(),
        )

    u, wu = points(ub, fine)
    v, wv = points(vb, np.arange(2 * count) * 2 * np.pi / count)
    U, V = np.meshgrid(u, v, indexing="ij")
    charge = [
        f(U, V, *args)[1]
        for f, args in (
            (longitude_transport, (order,)),
            (spline_meridional_transport, (fine, order)),
            (apex_patch_transport, (coarse, count)),
            (apex_column_transport, (coarse, count, cell)),
        )
    ]
    integrated = [np.einsum("i,j,ijk->k", wu, wv, x) for x in charge]
    for leg in (0, 1):
        p, c = enclosed_apex_currents(ub, vb, leg, fine, order, coarse, count, cell)
        np.testing.assert_allclose(
            p, (1 - 2 * leg) * np.r_[integrated[0], integrated[1]], atol=3e-14
        )
        np.testing.assert_allclose(
            c, (1 - 2 * leg) * np.r_[integrated[2], integrated[3]], atol=3e-14
        )
        p, c = enclosed_apex_currents([1.51, 1.57], vb, leg, fine, order, coarse, count, cell)
        np.testing.assert_array_equal(np.r_[p, c], 0)


def test_enclosed_current_balance_includes_the_sheet_on_each_rate(basis_module, monkeypatch):
    """A patch can enclose a surface current even at zero volume FAC."""
    import grazing_current_contours as contours

    rng = np.random.default_rng(996)
    x = rng.normal(size=(3, 5, 2))
    v, k, error = rng.normal(size=(3, 4, 5))
    v[1] = 0
    line = v + k + np.stack((error, 0.1 * error))
    phases = dict(profile=[0, 0], signed_order=[65, -65])
    base = dict(geometry_sha256="g", baseline_sha256="b")
    data = {
        "solve": (dict(rate=x, current_orders=[64, 72, 80], **phases), dict(**base, sha256="s")),
        "window": (
            dict(volume_current=v, sheet_current=k, circulation=line, **phases),
            dict(
                **base,
                rules=[1, 2],
                paths=[
                    dict(edge_order=q, apex=b) for b in ([1.25, 1.4], [1.45, 1.55]) for q in (4, 8)
                ],
            ),
        ),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=np.eye(2)),
            base,
        ),
    }
    monkeypatch.setattr(contours, "read_arrays", lambda path, pr, keys=None: data[Path(path).name])
    result = {}
    monkeypatch.setattr(contours, "write_packet", lambda path, a, meta, **k: result.update(a))
    contours.check_enclosed_rates(Path("."), "out", "solve", "window")
    np.testing.assert_allclose(result["circulation"], np.stack([row @ x for row in line]))
    np.testing.assert_allclose(result["defect"], np.stack((error @ x, 0.1 * error @ x)))
    np.testing.assert_allclose(result["sheet_current"], k @ x)
    np.testing.assert_allclose(
        result["relative_to_largest_enclosed"][1], 0.1 * result["relative_to_largest_enclosed"][0]
    )
    np.testing.assert_allclose(
        result["region_transported_max"], result["transported_max"][:, [1, 3]]
    )
    np.testing.assert_allclose(result["region_defect_max"], result["defect_max"][:, :, [1, 3]])
    # Comparing two reconstructions must keep the physical patch,
    # current amplitudes and normalized drive fixed, even if the
    # second field reverses the signed error.
    data["solve"][0]["old_indices"] = np.array([1, 83])
    data["solve"][1]["old_count"] = 3
    data["bisected-apex-switch-20261125.npz"] = (
        {},
        dict(sha256="b", coarse_edges=[1.0, 1.5], longitude_count=2),
    )
    data["fine"] = (
        dict(data["window"][0], circulation=(v + k - error)[None]),
        dict(data["window"][1], rules=[3]),
    )
    contours.closed_patch_budget(Path("."), "out", "solve", ["window", "fine"])
    drive = result["unit_drive"]
    scale = np.linalg.norm(k[1] @ x[-1])
    signed = error[1] * (x[-1] @ drive) / scale
    by_source = [signed[0], signed[1], signed[2], 0, signed[3:].sum()]
    np.testing.assert_allclose(result["signed_relative_defect"], np.outer([1, 0.1, -1], by_source))
    assert np.sum(result["signed_relative_defect"][1]) > 0
    data["old-rate"] = (
        dict(rate=x[None, :, :3]),
        dict(sha256="b", geometry_sha256="g", orders=[-1, 16, 32]),
    )
    contours.check_enclosed_rates(Path("."), "out", "old-rate", "window")
    np.testing.assert_allclose(result["volume_current"], v[:, :3] @ x[:, :3])
    np.testing.assert_allclose(result["sheet_current"], k[:, :3] @ x[:, :3])


def test_radial_field_refinement_keeps_work_between_separate_sources(basis_module):
    """Disjoint radial currents still have mutual magnetic energy."""
    from common_poloidal_field import additional_radial_fields, radial_prolongation, radial_trial
    from scripts.tools.check_igrf_currents import INNER, OUTER

    coarse, _, _ = radial_trial(4, [], 12)
    fine, r, w = radial_trial(8, [], 12)
    J = radial_prolongation(coarse, fine)
    V, D = fine(r), fine(r, nu=1)
    np.testing.assert_allclose(V @ J, coarse(r), atol=5e-16)
    # Three independent signed sources, with non-overlapping radial
    # supports. The inverse Dirichlet operator couples their fields.
    points = INNER + (OUTER - INNER) * np.array([0.11, 0.29, 0.73])
    loads = fine(points).T * [1.0, -0.8, 1.4]
    for ell in (1, 17, 96):
        K = D.T @ (w[:, None] * D) + ell * (ell + 1) * (V.T @ ((w / r**2)[:, None] * V))
        phi = additional_radial_fields(K, J)
        np.testing.assert_allclose(phi.T @ K @ phi, np.eye(phi.shape[1]), atol=2e-14)
        np.testing.assert_allclose(phi.T @ K @ J, 0, atol=5e-14)
        base = loads.T @ J @ np.linalg.solve(J.T @ K @ J, J.T @ loads)
        direct = loads.T @ np.linalg.solve(K, loads)
        added = phi.T @ loads
        np.testing.assert_allclose(base + added.T @ added, direct, atol=2e-15)
        assert abs((added.T @ added)[0, 1]) > 1e-6
    other, _, _ = radial_trial(5, [], 12)
    with pytest.raises(ValueError, match="coarse knots"):
        radial_prolongation(other, fine)


def test_projected_longitude_pair_retains_charge_and_signed_fourier_work(basis_module):
    """Reverse two overlapping lobes across the periodic cut."""
    from closed_fac_coverage import longitude_pair_projection, panel_rule
    from scripts.tools.closed_ribbon_bundle import _density

    edges = np.linspace(INNER, OUTER, 13)
    a, hu, hv, order = INNER + 0.28, 0.061, 0.14, 9
    centres = np.array([-0.05, 0.13])
    ends = np.column_stack((np.full(2, a), centres, np.full(2, hu), np.full(2, hv)))
    coeff, phase, radial, cap = longitude_pair_projection(ends, edges, order, 12)
    u, du = panel_rule(np.unique(np.r_[edges, a - hu, a + hu]), 16)
    v, dv = panel_rule(
        np.unique(
            np.r_[
                np.linspace(0, 2 * np.pi, 21),
                (centres - hv) % (2 * np.pi),
                (centres + hv) % (2 * np.pi),
            ]
        ),
        16,
    )
    radial_fit = (
        longitude_transport(u, 0, 1)[1][:, 0]
        + spline_meridional_transport(u, 0, edges, 0)[1] @ coeff
    )
    angle = v[:, None] * np.arange(1, order + 1)
    phases = np.column_stack(
        (np.ones(len(v)), np.stack((np.cos(angle), np.sin(angle)), axis=-1).reshape(len(v), -1))
    )
    lobes = _density(((v[:, None] - centres + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
    target = np.outer(_density((u - a) / hu) / hu, lobes[:, 0] - lobes[:, 1])
    fit = np.outer(radial_fit, phases @ phase)
    np.testing.assert_allclose(du @ radial_fit, 1, atol=5e-15)
    np.testing.assert_allclose(du @ fit @ dv, 0, atol=3e-14)
    for i in (1, 2, 9, 16):
        np.testing.assert_allclose(du @ (target - fit) @ (dv * phases[:, i]), 0, atol=3e-14)
    weights = np.outer(du, dv)
    error = np.sum(weights * (target - fit) ** 2) / np.sum(weights * target**2)
    np.testing.assert_allclose(error, 1 - cap[-1] + cap[-1] * radial**2, atol=3e-14)
    _, reversed_phase, _, _ = longitude_pair_projection(ends[::-1], edges, order, 12)
    np.testing.assert_allclose(reversed_phase, -phase)


def test_apex_separated_pair_has_zonal_current_but_no_net_charge(basis_module):
    """Integrate a difference of finite lobes, not a net source."""
    from closed_fac_coverage import axis_pair_projection, panel_rule
    from scripts.tools.closed_ribbon_bundle import _density

    edges = np.linspace(INNER, OUTER, 18)
    centres, lon, hu, hv, order = np.array([1.25, 1.34]), 2.4, 0.066, 0.1, 11
    ends = np.column_stack((centres, np.tile([lon, hu, hv], (2, 1))))
    c, phase, area, radial_error, captured = axis_pair_projection(ends, edges, order, 16)
    u, du = panel_rule(np.unique(np.r_[edges, centres - hu, centres + hu]), 18)
    v, dv = panel_rule(np.unique(np.r_[np.linspace(0, 2 * np.pi, 19), lon - hv, lon + hv]), 18)
    fitted = spline_meridional_transport(u, 0, edges, 0)[1] @ c
    target = (_density((u[:, None] - centres) / hu) / hu) @ [1, -1]
    angular = _density((v - lon) / hv) / hv
    modes = v[:, None] * np.arange(1, order + 1)
    fourier = np.column_stack(
        (np.ones(len(v)), np.stack((np.cos(modes), np.sin(modes)), axis=-1).reshape(len(v), -1))
    )
    assert area == 0 and phase[0] == 1 / (2 * np.pi)
    np.testing.assert_allclose(du @ fitted, 0, atol=5e-14)
    np.testing.assert_allclose(
        radial_error**2, (du @ (fitted - target) ** 2) / (du @ target**2), atol=2e-14
    )
    np.testing.assert_allclose(
        fourier.T @ (dv * angular), np.pi * np.r_[2.0, np.ones(2 * order)] * phase, atol=2e-14
    )
    np.testing.assert_allclose(
        captured[-1], (dv @ (fourier @ phase) ** 2) / (dv @ angular**2), atol=3e-14
    )
    rev, phase_rev, *rest = axis_pair_projection(ends[::-1], edges, order, 16)
    np.testing.assert_allclose(rev, -c, atol=3e-14)
    np.testing.assert_allclose(phase_rev, phase)


def test_angular_footprint_work_resolves_the_turn_without_mixing_modes(basis_module, monkeypatch):
    """Measure a known field on two legs, including a partial lobe."""
    import closed_exchange_currents
    from localized_cap_currents import cell_fourier_moments
    from observe_current_rates import footprint_band_work, poloidal_footprint_bands
    from scipy.special import betainc
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, _density

    bundle = ClosedRibbonBundle(1.32, 1.17, 0.21, 0.047, 0.082)
    centres = bundle.longitude + np.array([-0.5, 0.5]) * bundle.span

    def field(_, sh, r, beta, v, T, P):
        du = (OUTER - r) * np.sin(2 * beta)
        return (du * (4 + 2 * np.cos(5 * v) - 0.7 * np.sin(7 * v)))[:, None] * P[0]

    monkeypatch.setattr(closed_exchange_currents, "closed_test_density", field)
    cuts = np.array([3, 5, 7, 12])
    moments = cell_fourier_moments(centres, bundle.dv, cuts[-1], degree=0)[:, :, 0]
    moments = np.column_stack(np.split((moments[0] - moments[1])[1:], 2))
    z, w = roots_legendre(24)
    v = centres + bundle.dv * z[:, None]
    cos = 2 * (w * _density(z)) @ (np.cos(5 * v[:, 0]) - np.cos(5 * v[:, 1]))
    sin = -0.7 * (w * _density(z)) @ (np.sin(7 * v[:, 0]) - np.sin(7 * v[:, 1]))
    for r in (1.12, 1.32, 1.34, 1.40):
        weight = betainc(4, 4, np.clip((1 + (bundle.apex - r) / bundle.du) / 2, 0, 1))
        reference = weight * np.array([0, cos, cos + sin, cos + sin])
        whole, bands = poloidal_footprint_bands(
            None, None, r, np.ones(1), bundle, moments, cuts, 20, 80
        )
        np.testing.assert_allclose(whole, reference[-1], atol=5e-13)
        np.testing.assert_allclose(bands, np.tile(reference, (2, 1)), atol=5e-13)

    # The Green dual includes its radial weights, with signs. Do not
    # integrate the radii a second time or take an unsigned sum.
    radii = np.array([1.12, 1.32, 1.40])
    weighted = np.array([[2.0], [-3.0], [7.0]])
    orders, whole, bands = footprint_band_work(
        None, None, radii, weighted, bundle, moments, cuts, 80
    )
    np.testing.assert_array_equal(orders, [8, 16])
    fraction = betainc(4, 4, np.clip((1 + (bundle.apex - radii) / bundle.du) / 2, 0, 1))
    target = weighted[:, 0] * fraction
    np.testing.assert_allclose(whole[-1], target * (cos + sin), atol=2e-11)
    expected = np.outer(target, [0, cos, cos + sin, cos + sin])
    for grid in bands[-1].transpose(1, 0, 2):
        np.testing.assert_allclose(grid, expected, atol=2e-11)

    # One geometry evaluation serves both fields without mixing them.
    factors = np.array([2.0, -0.3])
    _, pair, spectral = footprint_band_work(
        None, None, radii, weighted[..., None] * factors, bundle, moments, cuts, 80
    )
    np.testing.assert_allclose(pair, whole[..., None] * factors, atol=1e-13)
    np.testing.assert_allclose(spectral, bands[..., None] * factors, atol=1e-13)


def test_shell_footprint_work_keeps_both_real_phases(basis_module):
    """Integrate a signed footprint against two known fields."""
    from closed_footprint_work import footprint_work_by_order

    v = 2 * np.pi * np.arange(64) / 64
    basis = np.stack([np.ones_like(v), np.cos(v), np.cos(2 * v), np.sin(v), np.sin(2 * v)])
    density = np.stack([1 + np.sin(v), 0.5 * np.cos(v) - 2 * np.sin(2 * v)])
    field = np.zeros((2, 5, 2))
    field[0, :, 0] = [2, 1, 0, -3, 0]
    field[1, :, 1] = [3, 4, 0, 1, -5]
    load = 2 * np.pi / len(v) * density @ basis.T
    work = footprint_work_by_order(load, field)
    np.testing.assert_allclose(work, np.pi * np.array([[4, 0], [-3, 2], [0, 10]]), atol=2e-14)
    direct = (
        2 * np.pi * np.mean(density[:, :, None] * np.einsum("mv,qmd->qvd", basis, field), axis=1)
    )
    np.testing.assert_allclose(work.sum(0), direct.sum(0), atol=2e-14)
    # Each ribbon has its own signed load; they share one shell field.
    several = np.stack([load, -load[::-1], 0.25 * load], axis=-1)
    by_ribbon = footprint_work_by_order(several, field)
    np.testing.assert_allclose(by_ribbon.sum(axis=0), np.einsum("qmi,qmd->id", several, field))
    np.testing.assert_allclose(by_ribbon[:, 0], work)


def test_one_compact_load_reproduces_the_whole_enriched_response(basis_module):
    """Include mixed low/high metric work and unequal source scales."""
    from compact_field_work import compact_response_load
    from green_apex_fields import compact_work_coordinates

    rng = np.random.default_rng(835)
    A = rng.normal(size=(9, 9))
    H = A.T @ A + np.eye(9)
    B = rng.normal(size=(9, 3)) * [0.002, 1.0, 4.0]

    def added(load):
        potential = np.linalg.solve(H, load)
        potential[:4] -= np.linalg.solve(H[:4, :4], load[:4])
        return potential

    response = added(B)
    L = np.linalg.cholesky(response.T @ H @ response)
    F = np.linalg.solve(L, response.T).T
    applied = rng.normal(size=9)
    root_weight = 0.037
    C = root_weight * F.T @ B
    g = compact_work_coordinates(C, root_weight**2 * B.T @ added(applied[:, None]))
    np.testing.assert_allclose(g[:, 0], root_weight * F.T @ applied, atol=2e-15)
    load = compact_response_load(B, root_weight * F.T @ B, root_weight * F.T @ applied)
    np.testing.assert_allclose(added(load), F @ (F.T @ applied), atol=2e-14)
    # A test containing only high longitude orders annihilates the
    # coarse field even when the metric couples the two spaces.
    np.testing.assert_allclose(np.linalg.solve(H, load)[4:], added(load)[4:], atol=2e-14)


def test_apex_refinement_directions_recover_a_physical_current_without_a_circuit(basis_module):
    """Recover two signed FAC redistributions from integrated work."""
    from apex_height_work import (
        height_profiles,
        refinement_current_directions,
        refinement_work_spectrum,
    )

    coarse = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    fine, added, _, D = height_profiles(coarse)
    z, w = roots_legendre(9)
    du = np.diff(fine)
    u = (fine[:-1, None] + du[:, None] * (1 + z) / 2).ravel()
    v = 2 * np.pi * np.arange(13) / 13
    phase = np.column_stack((np.ones(len(v)), np.cos(v), np.sin(v), np.cos(2 * v), np.sin(2 * v)))
    basis = np.einsum("ui,vm->uvim", D(u), phase)
    physical = np.random.default_rng(83).normal(size=(len(added), 5, 2))
    current = np.einsum("uvim,imd->uvd", basis, physical)
    measure = np.outer(du, w / 2).ravel() * (2 * np.pi / len(v))
    residual = -np.einsum("u,uvim,uvd->dim", measure, basis, current).reshape(2, -1)
    a, amplitude = refinement_current_directions(coarse, 2, residual)
    np.testing.assert_allclose(a, physical, atol=3e-13)
    fine_fac = spline_meridional_transport(u, 0, fine, 0)[1]
    np.testing.assert_allclose(
        np.einsum("ui,vm,imd->uvd", fine_fac, phase, amplitude), current, atol=3e-12
    )
    np.testing.assert_allclose(amplitude.sum(0), 0, atol=3e-14)
    assert np.all(np.linalg.eigvalsh(-residual @ a.reshape(-1, 2)) > 0)
    edges, spectrum = refinement_work_spectrum(coarse, 2, residual)
    np.testing.assert_array_equal(edges, fine)
    for m, phases in enumerate((slice(0, 1), slice(1, 3), slice(3, 5))):
        f = np.einsum("uvim,imd->uvd", basis[..., phases], physical[:, phases])
        f = f.reshape(len(du), len(w), len(v), 2)
        reference = np.einsum("cq,cqvi,cqvj->cij", measure.reshape(len(du), len(w)), f, f)
        np.testing.assert_allclose(spectrum[:, m], reference, rtol=3e-12, atol=2e-12)


def test_residual_facs_extend_the_source_space_without_adding_boundary_drives(
    basis_module, tmp_path
):
    """Check FAC transport and density cross terms against work rows."""
    from apex_height_work import height_profiles, refinement_current_directions
    from extend_longitude_potentials import write_packet
    from green_apex_refinement import residual_sources
    from magnetic_fields import read_arrays

    coarse = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    edges, added, _, _ = height_profiles(coarse)
    rng = np.random.default_rng(14)
    # One retained FAC; two new FAC shapes from two boundary drives.
    work = rng.normal(size=(3, len(added) * 5))
    old, old_fields = refinement_current_directions(coarse, 2, work[:1])
    common = dict(apex_edges=edges, drives=np.eye(2))
    retained = dict(geometry_sha256="g", solution_sha256="s", candidate_sha256="x")
    prior, tests, nested = [tmp_path / f"{n}.npz" for n in ("prior", "tests", "nested")]
    write_packet(prior, dict(**common, contrast_currents=old, fine_currents=old_fields), retained)
    write_packet(
        tests,
        dict(**common, after=work[1:]),
        dict(geometry_sha256="g", step_sha256="step", provenance={str(prior): retained["sha256"]}),
    )
    residual_sources(nested, prior, tests)
    a, meta = read_arrays(nested, {})
    assert meta["retained_FAC_count"] == 1
    np.testing.assert_array_equal(a["fine_currents"][..., :1], old_fields)
    np.testing.assert_array_equal(a["drives"], np.eye(2))
    # The independently integrated density Gram must reproduce the
    # signed work on every retained and newly generated current.
    expected = -work @ a["contrast_currents"].reshape(-1, 3)
    np.testing.assert_allclose(a["previous_and_added_density_gram"], expected, rtol=2e-12)
    assert np.max(abs(a["net_meridional_current"]) / a["unsigned_meridional_current"]) < 2e-14


def test_new_closed_currents_respond_by_mutual_work_without_new_upper_forcing(basis_module):
    """Check the coupled magnetic step against a full physical solve."""
    from green_switch_iteration import magnetic_span_step

    rng = np.random.default_rng(42)
    W = rng.normal(size=(6, 6))
    H = W.T @ W + np.eye(6)
    drive = np.vstack((rng.normal(size=(3, 2)), np.zeros((3, 2))))
    expected = np.linalg.solve(H, -drive)
    coordinates = np.diag([1e-4, 2, 0.5, 55, 0.02, 4])
    old = rng.normal(size=(6, 2))
    old[3:] = 0
    defect = coordinates.T @ (H @ old + drive)
    dx = magnetic_span_step(coordinates.T @ H @ coordinates, defect)
    np.testing.assert_allclose(old + coordinates @ dx, expected, atol=3e-14)
    assert np.linalg.norm(expected[3:]) > 0.01


def test_geographic_toroidal_flux_and_energy_by_direct_surface_integration(basis_module):
    """Check physical flux and gradient energy, including mutuals."""
    from closed_ribbon_survey import toroidal_harmonic_work

    mu, w = roots_legendre(12)
    v = np.arange(24) * (2 * np.pi / 24)
    z, phi = np.broadcast_arrays(mu[:, None], v)
    h = np.sqrt(1 - z * z)
    xyz = np.stack((h * np.cos(phi), h * np.sin(phi), z), axis=-1).reshape(-1, 3)
    x, y, z = xyz.T
    area = np.repeat(w * 2 * np.pi / 24, 24)
    # Real Schmidt quadrupole and two dipoles, intentionally unsorted.
    ell = np.array([2, 1, 1])
    Y = np.column_stack(((3 * z * z - 1) / 2, x, y))
    axis = np.eye(3)
    grad = np.stack(
        (
            3 * z[:, None] * (axis[2] - z[:, None] * xyz),
            axis[0] - x[:, None] * xyz,
            axis[1] - y[:, None] * xyz,
        ),
        axis=1,
    )
    radius = 1.34
    amplitude = np.array([[0.7, -0.2], [-0.3, 0.9], [0.4, 0.1]])
    jr = (ell * (ell + 1))[:, None] * amplitude / radius**2
    test = Y @ np.array([[0.1, 0.7], [-1.1, 0.4], [0.3, -0.5]])
    F, H, G = toroidal_harmonic_work(ell, radius, jr, Y.T @ (area[:, None] * test))
    np.testing.assert_allclose(F.sum(0), test.T @ (area[:, None] * (Y @ amplitude)), atol=2e-14)
    dA = np.einsum("pli,lf->pif", grad, amplitude)
    np.testing.assert_allclose(H.sum(0), np.einsum("p,pia,pib->ab", area, dA, dA), atol=3e-14)
    np.testing.assert_allclose(G.sum(0), area @ (test**2), atol=2e-14)


@pytest.mark.parametrize("longitude_return", [False, True])
def test_batched_apex_spectrum_pairs_with_both_physical_test_fields(
    basis_module, geometry, longitude_return
):
    """Compare the two-leg source with synthesis on the same shell."""
    from green_apex_fields import closed_apex_spectrum
    from periodic_current_observation import periodic_flux_work

    sh = SHBasis(7, 7, legendre_method="scipy")
    r, m, q, nv = 1.23, 3, 10, 48
    edges = np.linspace(INNER, OUTER, 11)
    rng = np.random.default_rng(831)
    source = rng.normal(size=(len(edges) - 4, 2 * m + 1, 3))
    transfer = rng.normal(size=(2 * m, 3)) if longitude_return else None
    T, P = rng.normal(size=(2, len(sh.n), 4))
    jr, df = closed_apex_spectrum(
        geometry,
        sh,
        r,
        edges,
        source,
        q,
        nv,
        longitude_return=transfer,
        components=("radial", "df"),
    )
    for t, p, result in ((T, None, T.T @ jr), (None, P, P.T @ df)):
        rows = periodic_flux_work(geometry, sh, r, t, p, m, q, nv, 2, apex_edges=edges)
        expected = rows[:, 2 * m :] @ source.reshape(-1, 3)
        if transfer is not None:
            expected += rows[:, : 2 * m] @ transfer
        np.testing.assert_allclose(result, expected, atol=3e-12)


def test_nested_apex_sources_pair_with_the_same_fine_test_field(basis_module):
    """An overlapping coarse neighbour receives every signed return."""
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from poloidal_current_spectrum import periodic_source_amplitudes

    rng = np.random.default_rng(478)
    edges = np.linspace(INNER, OUTER, 9)
    fine, added, nearby, _ = height_profiles(edges)
    knot = apex_prolongation(edges, fine)
    order, last = 2, 4
    width = 2 * order + 1
    test = rng.normal(size=(3, 1 + len(knot), 2 * last + 1))
    low = test[:, :, :width].reshape(3, -1)[:, 1:]
    coarse, height = nested_flux_rows(low, knot, added, nearby, order)
    high = test[:, :, width:].reshape(3, -1)
    rates = [rng.normal(size=(work.shape[1], 2)) for work in (coarse, height, high)]
    physical = periodic_source_amplitudes(knot, added, nearby, *rates, order, last)
    expected = coarse @ rates[0] + height @ rates[1] + high @ rates[2]
    np.testing.assert_allclose(np.einsum("apm,pmf->af", test, physical), expected, atol=1e-13)
    np.testing.assert_array_equal(physical[0, 0], 0)


def test_cap_source_mixture_restores_the_reference_charge(basis_module):
    """Merging coincident supports must preserve both legs and work."""
    from localized_cap_currents import CapFootprints
    from poloidal_current_spectrum import combined_cap_patches

    geo = {"cap": None}
    cap, _ = CapFootprints.ring(geo, 8, 7, quadratic=True)
    rng = np.random.default_rng(184)
    rates = rng.normal(size=(cap.count, 3))
    combined = combined_cap_patches(geo, cap.patches, cap.transfers, rates)

    def integrate(patches):
        return np.concatenate(
            [(np.sin(2 * v + a) + leg * np.cos(3 * v)) @ w for leg, a, v, w in patches]
        )

    work = cap.balanced(integrate(cap.patches)) @ rates
    integrated = integrate(combined.patches).reshape(-1, 3).sum(0)
    np.testing.assert_allclose(integrated, work, atol=2e-14)
    np.testing.assert_allclose(combined.charge.reshape(-1, 3).sum(0), 0, atol=2e-14)


def test_radial_source_transfer_keeps_a_turning_current_singularity(basis_module):
    """A sampling change preserves the bounded quantity x*j."""
    from radial_green_response import source_interpolation

    old, new = 8, 20
    x, xx = ((1 + roots_legendre(q)[0]) / 2 for q in (old, new))
    lift = source_interpolation(old, new)
    j = np.column_stack((1 / x, (1 + x**5) / x, 1 + x**3))
    expected = np.column_stack((1 / xx, (1 + xx**5) / xx, 1 + xx**3))
    np.testing.assert_allclose(lift @ j, expected, rtol=2e-13)


def test_green_corrections_recover_known_two_current_solution(basis_module, monkeypatch):
    """The independently paired boundary force recovers both FACs."""
    import green_switch_iteration as switch

    edges = np.array([1.0, 1.27, 1.5])
    degree, order = np.array([1, 2, 2]), np.array([0, -1, 1])
    radii, sources = [], []
    for i, q in enumerate((9, 5)):
        x = (1 + roots_legendre(q)[0]) / 2
        radii.extend(edges[i + 1] - np.diff(edges)[i] * x**2)
        # One bounded source, one integrable turning current; they
        # share harmonic components so their mutual work is nonzero.
        sources.append(
            np.stack(
                ((1 + x[:, None]) * degree, (1 + order * x[:, None] ** 2) / x[:, None]), axis=-1
            )
        )
    P, volume, dual = switch._green_work(edges, degree, sources)
    measured = np.einsum("rmi,rmj->ij", np.concatenate(sources), dual)
    np.testing.assert_allclose(measured, volume.sum(0), rtol=1e-11)
    assert abs(measured[0, 1]) > 0.1 * np.sqrt(np.prod(measured.diagonal()))
    T = np.array([[1.1, -0.2], [-0.2, 0.8]])
    H = P.sum(0) + T
    true = np.array([[0.45], [-0.72]])
    applied = -H @ true
    X, V = np.array([[0.1], [0.3]]), np.array([[1.0], [0.0]])
    B = np.column_stack((X, V))
    alpha = np.array([[0.15]])
    r0 = H @ X + applied
    rates = np.ones((1, 1))
    grid = dict(
        source_radii=np.array(radii),
        radial_edges=edges,
        offsets=np.array([0, 9, 14]),
        degree=degree,
        order=order,
        drives=rates,
    )
    cm = dict(
        sha256="c",
        geometry_sha256="geom",
        solution_sha256="s",
        radial_sha256="a",
        direction_sha256="v",
        factor_sha256="h",
    )
    data = {
        "c": (
            dict(
                **grid,
                physical_candidate=X + V @ alpha,
                equation_candidate=X + V @ alpha,
                coefficient_step=alpha,
                equation_basis=B,
                source_dual=dual @ B,
            ),
            cm,
        ),
        "r": (
            dict(
                drives=rates,
                residual=np.stack((r0, r0 + H @ V @ alpha)),
                current_action_on_directions=H @ V,
            ),
            dict(sha256="r", candidate_sha256="c", factor_sha256="h"),
        ),
        "v": (dict(drives=rates, equation_direction=V, physical_direction=V), dict(sha256="v")),
        "h": (
            dict(
                toroidal_work=T,
                upper_work=applied,
                factor=np.eye(2),
                scale=np.ones(2),
                replaced=np.array([], dtype=int),
            ),
            dict(sha256="h", coordinates_sha256="basis", solution_sha256="s"),
        ),
        "basis": (
            dict(replaced=np.array([], dtype=int), change=np.empty((2, 0))),
            dict(sha256="basis"),
        ),
    }
    monkeypatch.setattr(switch, "read_arrays", lambda path, pr, keys=None: data[path])

    def save(name, arrays, meta, **kw):
        data[name] = arrays, dict(meta, sha256=name)

    monkeypatch.setattr(switch, "write_packet", save)
    switch.next_directions("next", "c", "r", "v", "h", "basis")
    d, _ = data["next"]
    np.testing.assert_allclose(V.T @ d["residual"], 0, atol=1e-12)
    np.testing.assert_allclose(V.T @ H @ d["equation_direction"], 0, atol=1e-12)
    for i, src in enumerate(sources):
        a, b = grid["offsets"][i : i + 2]
        data[i] = (
            dict(
                intervals=[i],
                direction_df=src @ d["physical_direction"],
                radii=grid["source_radii"][a:b],
                degree=degree,
                order=order,
                drives=rates,
            ),
            dict(direction_sha256="next", radial_sha256="a", source_order=b - a),
        )
    switch.step("answer", "next", "c", "h", [1, 0])
    solved, _ = data["answer"]
    np.testing.assert_allclose(
        solved["projected_defect"], solved["direct_projected_defect"], rtol=1e-12
    )
    np.testing.assert_allclose(solved["physical_candidate"], true, atol=1e-12)
    for i, src in enumerate(sources):
        lo, hi = grid["offsets"][i : i + 2]
        rows = np.einsum("qmi,qmj->ij", src, solved["source_dual"][lo:hi])
        data[f"work{i}"] = (
            dict(work=rows[None], intervals=[i], replaced=np.array([], dtype=int), drives=rates),
            dict(field_sha256="answer", solution_sha256="s", coordinates_sha256="basis"),
        )
    switch.check_step("check", "answer", "next", "h", ["work1", "work0"])
    verified, _ = data["check"]
    np.testing.assert_allclose(verified["residual"][1], 0, atol=1e-12)
    np.testing.assert_allclose(
        verified["work_gram_from_rows"], verified["work_gram_from_field"], rtol=1e-12
    )


def test_toroidal_circuit_extension_keeps_poloidal_field_and_excludes_overlap(
    basis_module, monkeypatch
):
    """Hold the rates fixed and do not add the overlap twice."""
    import observe_current_rates as observe

    src = dict(old_indices=np.arange(2), profile=[], signed_order=[])
    old, changed = np.eye(2), np.array([[0.3, 2], [1, -1]])
    drives = np.array([[1, -0.6], [0, 0.8]])
    anchor = np.array([[[[0, 0]], [[3, -1]]], [[[1, 2]], [[2, -2]]]])
    bands = np.array([[[1, -4]], [[5, 2]], [[-1, -3]]])
    paths, ends = np.array([3]), np.zeros((1, 2, 4))
    geo = dict(geometry_sha256="geom")
    meta = dict(**geo, solution_sha256="s")
    data = {
        "s": (dict(**src, rate=old[None]), dict(**geo, sha256="s", voltage_unit=1)),
        "c": (dict(drives=drives, physical_candidate=changed @ drives), dict(**meta, sha256="c")),
        "anchor": (
            dict(geographic_work=anchor, cutoffs=[2, 3], paths=paths),
            dict(**meta, support_order=8),
        ),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=old),
            geo,
        ),
        "bisected-apex-poloidal-traces-20261126.npz": (dict(paths=paths, endpoints=ends), geo),
    }
    for i, weight in enumerate((0.4, 0.6)):
        data[str(i)] = (
            dict(
                **src,
                work_per_current=weight * bands,
                cutoffs=[2, 3, 5, 9],
                paths=paths,
                radii=[1.1, 1.4],
                weights=[0.4, 0.6],
                shells=[i],
            ),
            dict(**meta, source_rules={}, endpoints=ends.tolist(), radial_order=8),
        )
    result = {}
    monkeypatch.setattr(observe, "read_arrays", lambda path, pr, keys=None: data[str(path)])
    monkeypatch.setattr(
        observe, "write_packet", lambda out, arrays, meta, **kw: result.update(arrays)
    )
    observe.extend_toroidal(None, Path("s"), "c", "anchor", ["1", "0"])
    expected = np.array([[5, -3], [10, -1], [9, -4]])
    np.testing.assert_allclose(result["baseline_all_drives_V"][:, 0], expected)
    np.testing.assert_allclose(result["fixed_drive_V"][1, :, 0], expected @ changed @ drives)
    np.testing.assert_allclose(
        result["span_operator_norm_V"][1, :, 0], np.linalg.norm(expected @ changed, axis=1)
    )
    np.testing.assert_allclose(result["overlap_V"], 0, atol=1e-15)
    with pytest.raises(AssertionError):
        observe.extend_toroidal(None, Path("s"), "c", "anchor", ["0", "0"])


def test_zero_projected_green_defect_can_leave_a_full_current_residual(basis_module, monkeypatch):
    """A one-direction re-solve does not prove all current equations."""
    import green_switch_iteration as switch

    X, V = np.eye(3)[:, :1], np.eye(3)[:, 1:2]
    basis = np.column_stack((X, V))
    T = 0.2 * np.eye(3)
    P0 = np.eye(3) - T
    P = P0 + 0.3 * np.ones((3, 3))
    H = T + P
    alpha = -np.linalg.solve(V.T @ H @ V, V.T @ (P - P0) @ X)
    candidate = X + V @ alpha
    r0, r1 = H @ X - X, H @ candidate - X
    np.testing.assert_allclose(V.T @ r1, 0, atol=1e-15)
    assert abs(r1[2, 0]) > 0.1
    rates = np.ones((1, 1))
    data = {
        "candidate": (
            dict(
                equation_basis=basis,
                coefficient_step=alpha,
                joint_work=basis.T @ H @ basis,
                radial_edges=[1, 1.2, 1.5],
                drives=rates,
                volume_by_degree=(basis.T @ P @ basis)[None],
                candidate_V=np.ones((1, 1)),
                paths=[7],
            ),
            dict(
                sha256="c",
                field_sha256="g",
                factor_sha256="h",
                solution_sha256="s",
                geometry_sha256="geo",
            ),
        ),
        "field": (dict(native_work=P0 @ X, drives=rates), dict(sha256="g", solution_sha256="s")),
        "factor": (
            dict(toroidal_work=T, upper_work=-X, factor=np.eye(3), scale=np.ones(3), replaced=[]),
            dict(sha256="h", solution_sha256="s", coordinates_sha256="basis"),
        ),
    }
    for j, scale in enumerate((1.7, -0.7)):
        data[str(j)] = (
            dict(work=scale * np.stack((P @ X, P @ V)), intervals=[j], drives=rates, replaced=[]),
            dict(field_sha256="c", solution_sha256="s", coordinates_sha256="basis"),
        )
    monkeypatch.setattr(switch, "read_arrays", lambda name, pr, keys=None: data[name])
    result = {}
    monkeypatch.setattr(
        switch, "write_packet", lambda out, arrays, meta, **kw: result.update(arrays)
    )
    switch.independent_residual("out", "candidate", "field", "factor", ["1", "0"])
    np.testing.assert_allclose(result["residual"], np.stack((r0, r1)), atol=2e-15)
    np.testing.assert_allclose(
        result["work_gram_from_rows"], result["work_gram_from_field"], atol=1e-15
    )
    assert result["relative_dual_norm"][1][0] > 0.1
    # An imperfect old solve is not the physical forcing. Changing
    # its stored work must not move the new equation residual.
    data["field"][0]["native_work"] += np.array([[0.2], [-0.1], [0.05]])
    switch.independent_residual("out", "candidate", "field", "factor", ["0", "1"])
    np.testing.assert_allclose(result["residual"], np.stack((r0, r1)), atol=2e-15)
    assert not np.allclose(result["baseline_change_from_old_work"], r0)
    with pytest.raises(AssertionError):
        switch.independent_residual("out", "candidate", "field", "factor", ["0", "0"])


def test_held_out_voltage_bound_contains_known_solution_for_both_signs(basis_module):
    """An inexact adjoint encloses the exact native voltage."""
    from green_footprint_adjoint import converged_voltage_interval

    # Two noncommuting magnetic work matrices with a mutual FAC term.
    T = np.array([[4.0, -1.2, 0.8], [-1.2, 2.4, 0.1], [0.8, 0.1, 1.5]])
    B = np.array([[0.3, 0.8, -1.1], [0.4, -0.2, 0.5]])
    H = T + B.T @ B
    scale = np.array([3.0, 0.2, 1.7])
    L = np.linalg.cholesky(T / np.outer(scale, scale))
    test = np.array([-0.3, 0.8, 1.1])
    exact = np.array([[1.0, -1.0, 0.2], [-0.3, 0.3, -0.1], [0.7, -0.7, 1.0]])
    force = -H @ exact
    rates = exact + np.array([[0.4, -0.4, 0.0], [0.1, -0.1, 0.0], [-0.5, 0.5, 0.0]])
    residual, target = H @ rates + force, test @ exact
    projection = np.linalg.solve(H, test)
    for z in (np.zeros(3), projection + np.array([0.01, -0.03, 0.04]), projection):
        lo, hi = converged_voltage_interval(L, scale, z, test - H @ z, residual, test @ rates)
        assert np.all(lo <= target + 1.0e-14) and np.all(target <= hi + 1.0e-14)
        # Reversing the same drive reverses the interval, not its width.
        np.testing.assert_allclose([lo[1], hi[1]], [-hi[0], -lo[0]], atol=1.0e-14)
        np.testing.assert_allclose([lo[2], hi[2]], target[2], atol=1.0e-14)
    np.testing.assert_allclose([lo, hi], [target, target], atol=1.0e-14)


def test_frozen_fac_voltage_bound_keeps_mutual_work_and_direct_flux(basis_module):
    """Freezing a FAC is not the same as setting its field to zero."""
    from green_footprint_adjoint import converged_voltage_interval

    T = np.array([[3.0, -1.0, 0.5], [-1.0, 2.0, 0.2], [0.5, 0.2, 1.5]])
    p = np.array([-0.4, 0.9, 0.7])
    H = T + np.outer(p, p)
    h, drive = np.array([0.6, -0.3, 1.4]), np.array([2.0, -1.0])
    y = np.array([1.3, -1.3])
    force = drive[:, None] + H[:2, 2, None] * y
    exact_old = -np.linalg.solve(H[:2, :2], force)
    target = h[:2] @ exact_old + h[2] * y
    trial = np.array([[1.0, 2.0], [0.0, 1.0]])
    residual = H[:2, :2] @ trial + force
    adj = np.linalg.solve(H[:2, :2], h[:2])
    lo, hi = converged_voltage_interval(
        np.linalg.cholesky(T[:2, :2]),
        np.ones(2),
        adj,
        h[:2] - H[:2, :2] @ adj,
        residual,
        h[:2] @ trial + h[2] * y,
    )
    np.testing.assert_allclose([lo, hi], [target, target], atol=4e-15)
    assert not np.allclose(target, h @ -np.linalg.solve(H, np.r_[drive, 0.0]))


def test_measured_poloidal_fields_tighten_the_native_voltage_bound(basis_module):
    """Compare the bound with an exact physical energy projection."""
    from green_footprint_adjoint import (
        converged_voltage_interval,
        measured_field_bound,
        minimum_width_interval,
    )

    rng = np.random.default_rng(4911)
    C = rng.normal(size=(6, 4))
    T = C.T @ C
    field = rng.normal(size=(5, 4))
    H = T + field.T @ field
    trial = rng.normal(size=(4, 2))
    G = (field @ trial).T @ (field @ trial)
    J = field.T @ (field @ trial)
    s = T.diagonal() ** 0.5
    L = np.linalg.cholesky(T / np.outer(s, s))
    q, factor = measured_field_bound(L, s, J, G)
    h = rng.normal(size=4)
    r = rng.normal(size=(4, 3))
    z = np.zeros(4)
    lo, hi = converged_voltage_interval(L, s, z, h, r, np.zeros(3), fields=(q, factor))
    exact = -h @ np.linalg.solve(H, r)
    assert np.all(lo <= exact) and np.all(exact <= hi)
    oldlo, oldhi = converged_voltage_interval(L, s, z, h, r, np.zeros(3))
    assert np.all(oldlo < lo) and np.all(hi < oldhi)
    inverse = np.linalg.inv(T + J @ np.linalg.solve(G, J.T))
    centre = -0.5 * h @ inverse @ r
    radius = 0.5 * np.sqrt((h @ inverse @ h) * np.diag(r.T @ inverse @ r))
    np.testing.assert_allclose([lo, hi], [centre - radius, centre + radius], atol=5e-14)
    tight = minimum_width_interval(L, s, (q, factor), trial, H @ trial, h, z, h, r, np.zeros(3))
    assert np.all(tight[0] <= exact) and np.all(exact <= tight[1])
    assert np.all(tight[1] - tight[0] < hi - lo)
    full = minimum_width_interval(L, s, (q, factor), np.eye(4), H, h, z, h, r, np.zeros(3))
    np.testing.assert_allclose(full, [exact, exact], atol=4e-14)


def test_one_equilibrium_can_bound_an_independent_circuit_and_its_bands(basis_module):
    """Two observation rows act on the same exact magnetic solution."""
    from green_footprint_adjoint import (
        minimum_width_error_form,
        minimum_width_interval,
        voltage_bounds,
    )

    rng = np.random.default_rng(427)
    S = rng.normal(size=(8, 5))
    T = S.T @ S
    P = rng.normal(size=(3, 5))
    H = T + P.T @ P
    rates, drive = rng.normal(size=(2, 5, 3))
    residual = H @ rates + drive
    exact = -np.linalg.solve(H, drive)
    native, band, z = rng.normal(size=(3, 5))
    scale = T.diagonal() ** 0.5
    L = np.linalg.cholesky(T / np.outer(scale, scale))
    for row, start, defect in (
        (native + band, z, (native - H @ z) + band),
        (band, np.zeros_like(z), band),
    ):
        for span in (np.eye(5)[:, :2], np.eye(5)):
            inf, sup = minimum_width_interval(
                L, scale, None, span, H @ span, row, start, defect, residual, row @ rates
            )
            truth = row @ exact
            assert np.all(inf <= truth + 1e-13) and np.all(truth <= sup + 1e-13)
            centre, error = minimum_width_error_form(
                L, scale, None, span, H @ span, row, start, defect, residual, row @ rates
            )
            U = rng.normal(size=(drive.shape[1], 12))
            low, high = voltage_bounds(centre, np.linalg.qr(error, mode="r"), U)
            direct = minimum_width_interval(
                L, scale, None, span, H @ span, row, start, defect, residual @ U, row @ rates @ U
            )
            np.testing.assert_allclose([low, high], direct, atol=1e-13)
            assert np.all(low <= truth @ U + 1e-13) and np.all(truth @ U <= high + 1e-13)
            if span.shape[1] == 5:
                np.testing.assert_allclose([inf, sup], [truth, truth], atol=1e-13)


def test_footprint_adjoint_keeps_signed_mutual_work(basis_module, monkeypatch):
    """Independently sum the two FACs before or after magnetic work."""
    import green_footprint_adjoint as adjoint
    from green_switch_iteration import _green_work

    sh = SHBasis(1, 1, legendre_method="scipy")
    edges = np.array([INNER, 1.23, OUTER])
    radii, currents = [], []
    for lo, hi, q in zip(edges[:-1], edges[1:], (9, 6), strict=True):
        x = (1 + roots_legendre(q)[0]) / 2
        radii.extend(hi - (hi - lo) * x * x)
        currents.append(
            np.stack((sh.n + x[:, None], (1 + sh.m * x[:, None] ** 2) / x[:, None]), axis=-1)
        )
    nodes = dict(zip(radii, np.concatenate(currents), strict=True))
    # The second test equation is the contrast j2-j1.
    C = np.array([[1.0, -1.0], [0.0, 1.0]])
    P = C.T @ _green_work(edges, np.asarray(sh.n), currents)[1].sum(0) @ C
    T = np.array([[1.2, -0.2], [-0.2, 0.9]])
    H = T + P
    scale, unit = np.array([0.4, 1.7]), 3.5
    test = np.array([[0.2, -0.6], [-0.4, 0.3]])
    exact = np.array([[0.45, 0.33], [-0.24, 0.52]])
    rates = exact + np.array([[0.1, -0.05], [-0.12, 0.03]])
    coeff = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.6, -0.8], [0.3, 0.7]]])
    volts = unit * np.einsum("pd,lpd->lp", test @ rates, coeff)
    ids = np.arange(2)
    common = dict(
        geometry_sha256="g",
        solution_sha256="sol",
        candidate_sha256="rates",
        factor_sha256="factor",
    )
    packets = {}

    def packet(name, arrays, **meta):
        packets[name] = arrays, dict(common, sha256=name, **meta)

    packet(
        "sol",
        dict(old_indices=ids),
        baseline_sha256="bisected-apex-switch-20261125.npz",
        voltage_unit=unit,
    )
    packet(
        "bisected-apex-switch-20261125.npz",
        dict(old_indices=ids),
        difference_work={"coordinates": "coordinates"},
    )
    packet("coordinates", dict(old_indices=ids, replaced=[1], change=C[:, 1:]))
    packet(
        "rates",
        dict(
            source_radii=np.array(radii),
            offsets=[0, 9, 15],
            radial_edges=edges,
            degree=sh.n,
            order=sh.m,
            drives=np.eye(2),
        ),
    )
    # Deliberately use an imperfect inverse for the initial adjoint.
    packet(
        "factor",
        dict(
            factor=np.linalg.cholesky((T + 0.6 * P) / np.outer(scale, scale)),
            scale=scale,
            replaced=[1],
            toroidal_work=T.copy(),
        ),
        coordinates_sha256="coordinates",
    )
    packet(
        "footprint",
        dict(
            paths=[3, 7],
            solved_field_row=test,
            drives=np.eye(2),
            maximizing_coefficients=coeff,
            maximizing_terms_V=volts[..., None],
            toroidal_cutoffs=[96, 144],
        ),
    )
    packet("residual", dict(drives=np.eye(2), residual=[H @ (rates - exact)]))

    def read(name, pr, keys=None):
        data, meta = packets[Path(name).name]
        pr[str(name)] = meta["sha256"]
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in data.items()}, meta

    monkeypatch.setattr(adjoint, "read_arrays", read)
    monkeypatch.setattr(
        adjoint,
        "write_packet",
        lambda name, arrays, meta, **kw: packets.update({name: (arrays, dict(meta, sha256=name))}),
    )
    monkeypatch.setattr(adjoint, "physical_current_sources", lambda *args: (None, None, None, "g"))
    monkeypatch.setattr(
        adjoint, "current_spectrum", lambda *args: lambda sh, r: nodes[r] @ args[-1]
    )
    monkeypatch.setattr(
        adjoint, "matched_poloidal_sources", lambda *args: lambda sh, r, w: w.T @ nodes[r]
    )
    args = (Path("sol"), "rates", "factor", "footprint")
    adjoint.measure("field", *args, None)
    adjoint.measure("checked", *args, ("field", "residual"), row_workers=2)
    z = packets["field"][0]["equation_test"]
    out = packets["checked"][0]
    np.testing.assert_allclose(out["adjoint_residual"], test.T - H @ z, atol=2e-13)
    for key in ("source_work_from_field", "source_work_from_rows"):
        np.testing.assert_allclose(out[key], z.T @ P @ z, atol=2e-13)
    expected = unit * np.einsum("pd,lpd->pl", test @ exact, coeff)
    for key in ("fully_solved_native_voltage_interval_V", "reversed_order_interval_V"):
        lo, hi = np.moveaxis(out[key], 1, 0)
        assert np.all(lo <= expected) and np.all(expected <= hi)
    previous = ("field", "checked")
    adjoint.measure("increment", *args, None, previous=previous)
    adjoint.measure("refined", *args, ("increment", "residual"), previous=previous)
    updated = packets["increment"][0]["equation_test"]
    step = packets["increment"][0]["equation_increment"]
    refined = packets["refined"][0]
    np.testing.assert_allclose(updated, z + step, atol=2e-14)
    np.testing.assert_allclose(refined["adjoint_residual"], test.T - H @ updated, atol=2e-13)
    np.testing.assert_allclose(refined["source_work_from_field"], step.T @ P @ step, atol=2e-13)
    for key in ("fully_solved_native_voltage_interval_V", "reversed_order_interval_V"):
        lo, hi = np.moveaxis(refined[key], 1, 0)
        assert np.all(lo <= expected) and np.all(expected <= hi)
        assert np.all(hi - lo < np.diff(out[key], axis=1)[:, 0])


@pytest.mark.parametrize("ell", [2, 96])
def test_radial_green_work_of_manufactured_magnetic_fields(basis_module, ell):
    """Test self, mutual and cross-shell work against field energy."""
    from numpy.polynomial import Polynomial
    from poloidal_rate_energy import green_work
    from radial_green_response import green_response, volume_work

    edges = np.array([INNER, 1.13, 1.24, 1.43, OUTER])
    z, _ = roots_legendre(8)
    x = np.sqrt(np.diff(edges))[:, None] * (1 + z) / 2
    r = edges[1:, None] - x * x
    t = Polynomial([0, 1])
    shape = (t - INNER) * (OUTER - t)
    N = ell * (ell + 1)
    # s=r^3*shape and -r^4*shape vanish at both boundaries;
    # -r*j_DF=-s''+N*s/r². Here x*j_DF is a polynomial in x.
    fields = (t**3 * shape, -(t**4) * shape)
    current = np.stack([(s.deriv(2)(r) - N * s(r) / r**2) / r for s in fields], axis=-1)
    q, w = roots_legendre(20)
    rr = INNER + (OUTER - INNER) * (1 + q) / 2
    w = w * (OUTER - INNER) / 2
    V = np.column_stack([s(rr) / rr for s in fields])
    D = np.column_stack([s.deriv()(rr) for s in fields])
    expected = (
        4 * np.pi * N / (2 * ell + 1) * (D.T @ (w[:, None] * D) + N * V.T @ (w[:, None] * V))
    )
    np.testing.assert_allclose(
        green_work(ell, edges, current[:, :, None, :], 32), expected, rtol=8e-13, atol=1e-14
    )
    paired, radii, dr, S, Sp, owner = green_response(
        ell, edges, current[:, :, None, :], 32, field_knots=[1.16, 1.415]
    )
    np.testing.assert_allclose(
        S[..., 0, :], np.stack([s(radii) for s in fields], axis=-1), atol=2e-14
    )
    np.testing.assert_allclose(
        Sp[..., 0, :], np.stack([s.deriv()(radii) for s in fields], axis=-1), atol=6e-14
    )
    np.testing.assert_allclose(np.einsum("iqd,iqme->de", current, paired), expected, rtol=9e-13)
    np.testing.assert_allclose(
        volume_work(ell, radii, dr, S, Sp, owner).sum(0), expected, rtol=9e-13
    )
    assert expected[0, 1] < 0


def test_mapped_current_split_preserves_both_leg_sheets_and_logarithm(basis_module):
    """Separate physical contributions without changing their sum."""
    from inner_fac_source import split_mapped_current

    rng = np.random.default_rng(356)
    regular, log = rng.normal(size=(33, 4)), rng.normal(size=(3, 4))
    native = dict(m=1, degree=2, regular=regular, logarithmic=log)
    out = split_mapped_current(native)
    R, L = out["regular"].reshape(33, 6, 4), out["logarithmic"].reshape(3, 6, 4)
    np.testing.assert_array_equal(R.sum(axis=1), regular)
    np.testing.assert_array_equal(L.sum(axis=1), log)
    np.testing.assert_array_equal(L[:, 1], log)
    for i, sl in zip(
        (0, 2, 3, 4, 5),
        (slice(9), slice(9, 18), slice(18, 27), slice(27, 30), slice(30, 33)),
        strict=True,
    ):
        np.testing.assert_array_equal(R[sl, i], regular[sl])


def test_radial_convergence_sums_signed_intervals_on_one_solution(basis_module, monkeypatch):
    """Interval maxima cannot be added in place of signed voltages."""
    import periodic_radial_reconstruction as radial

    rng = np.random.default_rng(637)
    old = rng.normal(size=(4, 2, 3))
    change = rng.normal(size=old.shape)
    change[:, 0] = 0
    change[2, 1] = -change[0, 1]
    meta = dict(geometry_sha256="g", solve_degree=96, perimeter_rule=[96, 48])
    edges = np.linspace(INNER, OUTER, len(old) + 1)
    paths = [3, 7]
    data = {
        "coarse": (
            dict(
                paths=paths,
                poloidal_V_per_source_interval=old[:, None],
                radial_poloidal_V=old.sum(0)[None],
            ),
            dict(
                **meta,
                source_edges=edges,
                support_order=8,
                radial_methods=["Dirichlet Green"],
                provenance={"solve": "s"},
            ),
        ),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz": (
            dict(physical_drive_gram=np.diag([1.0, 4.0, 9.0])),
            meta,
        ),
    }
    for name, ix in (("first", [0, 2]), ("other", [3, 1])):
        data[name] = (
            dict(
                paths=paths,
                radial_edges=edges,
                selected_intervals=ix,
                poloidal_V_per_interval=(old + change)[ix],
            ),
            dict(**meta, solution_sha256="s", source_order=12),
        )
    monkeypatch.setattr(radial, "read_arrays", lambda path, pr, keys=None: data[Path(path).name])
    result = {}
    monkeypatch.setattr(radial, "write_packet", lambda path, a, meta, **k: result.update(a))
    radial.compare_source_intervals(Path("."), "out", "coarse", ["other", "first"])
    np.testing.assert_allclose(
        result["source_change_max_V"], np.linalg.norm(change.sum(0) / [1, 2, 3], axis=-1)
    )
    np.testing.assert_allclose(
        result["interval_change_on_same_drive_V"].sum(0), result["source_change_max_V"]
    )
    np.testing.assert_allclose(result["poloidal_V"][1], (old + change).sum(0))
    with pytest.raises(ValueError, match="exactly once"):
        radial.compare_source_intervals(Path("."), "out", "coarse", ["first", "first"])


def test_nested_switch_solves_the_full_projected_energy_without_an_upper_load_on_closed_currents(
    basis_module,
):
    """Manufacture a flux norm, its cross terms and an upper voltage."""
    from periodic_current_solve import switch_rate

    rng = np.random.default_rng(87)
    field = rng.normal(size=(17, 11))
    H = field.T @ field
    old = np.array([0, 2, 3, 5])
    D = rng.normal(size=(5, 3))
    A = np.zeros((11, 7))
    A[old, :4] = np.eye(4)
    A[6:, 4:] = D
    E = rng.normal(size=(6, 2))
    upper = np.vstack((E, np.zeros((5, 2))))
    # A physical represented closed current and an unfitted field.
    W = np.vstack((A[:, -1] @ H, rng.normal(size=11)))
    rate, norm2, res = switch_rate(H, W, E, old, D)
    reduced = A.T @ H @ A
    expected = A @ np.linalg.solve(reduced, -A.T @ upper)
    physical_projection = A @ np.linalg.solve(reduced, A.T @ W.T)
    np.testing.assert_allclose(rate, expected, atol=2e-15)
    np.testing.assert_allclose(
        norm2, np.sum((field @ physical_projection) ** 2, axis=0), rtol=2e-14
    )
    np.testing.assert_allclose(W @ rate, -physical_projection.T @ upper, atol=6e-15)
    np.testing.assert_allclose(W[0] @ rate, 0, atol=6e-15)
    assert res < 1e-14


@pytest.mark.parametrize("remeasured", [False, True])
def test_common_circuit_measurement_uses_the_measured_parent(
    basis_module, monkeypatch, tmp_path, remeasured
):
    """A stored voltage must not mask a new integral on that path."""
    import apex_height_observation as observer

    parent = np.array([12.0, 13.0, 14.0])
    profiles = dict(fine_profiles=[1], coarse_profiles=[0])
    tag = dict(geometry_sha256="manufactured", apex_edges=[1.0, 1.5])
    s = dict(
        rate=np.array([[[[1.0], [2.0]]]]),
        bands=np.array([3]),
        orders=np.array([1]),
        paths=np.array([7]),
        native_V=np.zeros((1, 1, 1, 1)),
        **profiles,
    )
    packets = {
        "solution": (s, dict(tag, parent_currents=1, voltage_unit=1.0)),
        "complete-apex-independent-switch-20261125": (
            dict(
                paths=[7],
                closed_V=parent.reshape(1, 1, 3, 1, 1),
                closed_V_per_current=parent.reshape(3, 1, 1),
            ),
            tag,
        ),
        "complete-apex-switch-20261125": (dict(rate=np.ones((1, 1, 1, 1)), bands=[3]), tag),
        "smooth-upper-gradient-current-coverage-k64-m80-20261119": (
            dict(physical_drive_gram=np.eye(1)),
            tag,
        ),
    }
    pair = [[1.22, 0.5, 0.02, 0.03], [1.27, 0.5, 0.02, 0.03]]
    for part, amplitude in (("poloidal", 3.0), ("toroidal", -1.0)):
        new = np.full((3, 1, 1), amplitude)
        packets[part] = (
            dict(flux=new, parent_flux=2 * new if remeasured else new[..., :0], **profiles),
            dict(
                tag,
                component=part,
                paths=[7],
                bands=[[1, 144], [145, 176], [177, 208]],
                endpoints=[pair] if remeasured else None,
            ),
        )
    monkeypatch.setattr(observer, "read_arrays", lambda path, *args, **kw: packets[path.stem])
    result = {}
    monkeypatch.setattr(
        observer, "write_packet", lambda path, data, *args, **kw: result.update(data)
    )
    observer.compare(
        tmp_path,
        tmp_path / "out",
        tmp_path / "solution",
        [tmp_path / part for part in ("poloidal", "toroidal")],
    )
    accumulated = np.arange(1, 4)
    expected_parent = 4 * accumulated if remeasured else parent
    np.testing.assert_array_equal(result["closed_V_per_current"][:, 0, 0], expected_parent)
    np.testing.assert_array_equal(
        result["closed_V"][0, 0, :, 0, 0], expected_parent + 4 * accumulated
    )
    if remeasured:
        packets["toroidal"][1]["endpoints"] = [pair[::-1]]
        with pytest.raises(ValueError, match="different ends of circuit 7"):
            observer.compare(
                tmp_path,
                tmp_path / "out",
                tmp_path / "solution",
                [tmp_path / part for part in ("poloidal", "toroidal")],
            )


def test_finite_shell_cannot_distinguish_sector_from_its_retained_fourier_modes(basis_module):
    """Check the exact overlap before combining two current trials."""
    from closed_exchange_currents import ClosedExchangeCurrents

    m, r = 16, 1.247
    P = splines(7, degree=3)
    n = len(P.c)
    form = SimpleNamespace(
        local_count=n,
        charts=[("closed", 0), ("closed", 1)],
        bases=[P, P],
        shape=(2 * n - 1, 2 * m + 1),
    )
    old = ClosedExchangeCurrents()
    sector = 7
    k = np.flatnonzero(np.all(old.labels == [4, sector], axis=1)).item()
    compact = old.shell_load(form, r, 12)[..., k]
    # Use independent Gauss integration of this sector's angular
    # source. A circle derivative has no longitude mean.
    z, w = roots_legendre(40)
    v = old.centres[sector] + old.half_width * z
    slope = -(105 / 16) * z * (1 - z**2) ** 2
    mv = v[:, None] * np.arange(1, m + 1)
    phase = np.stack((np.cos(mv), np.sin(mv)), axis=-1).reshape(len(v), -1)
    coeff = np.r_[0, (w * slope) @ phase / np.pi]
    full = spline_meridional_shell_load(form, r, 8, m, quadrature_order=12)
    # Five cubics have apex centres 2..6. Centre 4 is the third.
    periodic = full.reshape(*form.shape, 5, 2 * m + 1)[:, :, 2] @ coeff
    np.testing.assert_allclose(periodic, compact, atol=2e-13, rtol=1e-12)


def test_full_circle_returns_separate_transfer_and_apex_redistribution(basis_module):
    """The matched current pairs differ only in their apex transport."""
    from closed_exchange_currents import ClosedExchangeCurrents

    c = ClosedExchangeCurrents()
    z, w = roots_legendre(6)
    edges = c.radial_knots
    u = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    du = (np.diff(edges)[:, None] * w).ravel() / 2
    np.testing.assert_allclose(du @ c.apex_profiles(u), [1, 0, 0, 0], atol=3e-14)
    v = c.centres + 0.41 * c.half_width
    sheet, fac = c.transport((INNER + OUTER) / 2, v)
    np.testing.assert_allclose(
        c.transport((INNER + OUTER) / 2, v - 2 * np.pi)[0], sheet, atol=1e-13
    )
    step = 1e-6
    dI = (
        c.transport((INNER + OUTER) / 2, v + step)[0]
        - c.transport((INNER + OUTER) / 2, v - step)[0]
    )
    np.testing.assert_allclose(dI / (2 * step), fac, rtol=1e-9, atol=1e-10)
    # No transport at either apex limit; no net FAC in a whole sector.
    np.testing.assert_allclose(c.transport([INNER, OUTER], v[0]), 0, atol=1e-15)
    vv = (c.centres[:, None] + c.half_width * z).ravel()
    signed = c.transport(1.3, vv)[1].reshape(len(c.centres), len(w), -1)
    np.testing.assert_allclose(np.einsum("q,cqj->cj", w, signed), 0, atol=3e-13)


def test_full_circle_native_load_matches_conjugate_fac_on_each_sector(basis_module):
    """Check joined-shell signs and Fourier phases by quadrature."""
    from closed_exchange_currents import ClosedExchangeCurrents
    from regular_cap_weak_faraday import closed_meridian_rule

    c = ClosedExchangeCurrents()
    b = splines(6, degree=3)
    n = len(b.c)
    form = SimpleNamespace(
        local_count=n, charts=[("closed", 0), ("closed", 1)], bases=[b, b], shape=(2 * n - 1, 97)
    )
    r = 1.247
    load = c.shell_load(form, r, 12)
    greville = np.array([b.t[i + 1 : i + b.k + 1].mean() for i in range(n)])
    # The difference of the two continuous test traces is 3q.
    test = np.r_[greville[::-1], -2 * greville[1:]]
    beta, bw = closed_meridian_rule(r, 24)
    u = r + (OUTER - r) * np.sin(beta) ** 2
    q = np.sin(beta) * np.sqrt(OUTER / u)
    du = bw * (OUTER - r) * np.sin(2 * beta)
    z, w = roots_legendre(38)
    v = (c.centres[:, None] + c.half_width * z).ravel()
    dv = c.half_width * np.tile(w, len(c.centres))
    fac = c.transport(u[:, None], v)[1]
    for m in (1, 16, 43):
        for f, j in ((np.cos, m), (np.sin, 48 + m)):
            direct = np.einsum("u,v,uvk->k", 3 * q * du, f(m * v) * dv, fac)
            np.testing.assert_allclose(test @ load[:, j], direct, rtol=2e-11, atol=2e-13)


def test_exchange_flux_transpose_matches_traced_geographic_currents(basis_module, geometry):
    """Check current moments against reciprocal flux per component."""
    from closed_exchange_currents import ClosedExchangeCurrents
    from experiments.igrf.closed_tube_currents import closed_shell_source_moments

    c = ClosedExchangeCurrents(sectors=6)
    h = SHBasis(6, 6, legendre_method="scipy")
    r = 1.30
    d = np.sqrt(OUTER - r)
    b, dv, w, _ = c.sector_rule(r, 8, 12)
    k = len(c.centres)
    jr, df = closed_shell_source_moments(
        geometry,
        h,
        c.transport,
        d,
        np.tile(b, k),
        (c.centres[:, None] + dv).ravel(),
        np.tile(w, k),
    )
    sr, sd = c.shell_moments(geometry, h, r, 8, 12, ("radial", "df"))
    np.testing.assert_allclose(sr, jr, atol=2e-12)
    np.testing.assert_allclose(sd, df, atol=2e-12)
    T, P = np.random.default_rng(829).normal(size=(2, len(h.n), 2))
    for t, p in ((T, None), (None, P), (T, P)):
        expected = (0 if t is None else t.T @ jr) + (0 if p is None else p.T @ df / d)
        np.testing.assert_allclose(c.flux_work(geometry, h, r, t, p, 8, 12), expected, atol=2e-11)


def test_local_return_has_nested_current_and_fac_and_no_sheet():
    """Cubic refinement preserves the currents and their divergence."""
    u = np.linspace(INNER, OUTER, 63)
    v = np.linspace(-0.5, 2 * np.pi + 0.6, 63)
    mask = np.array([1, 4, 6, 4, 1]) / 8
    for coarse, fine in zip(
        local_return_factors(u, v, 8, 32), local_return_factors(u, v, 16, 64), strict=True
    ):
        for j in range(coarse.shape[-1]):
            np.testing.assert_allclose(coarse[:, j], fine[:, 2 * j : 2 * j + 5] @ mask, atol=4e-14)
    arc, fac = local_longitude_transport(u, v, 8, 32)
    U, V, dV = local_return_factors(u, v, 8, 32)
    np.testing.assert_array_equal(
        arc.reshape(len(u), U.shape[-1], -1), U[..., None] * V[:, None, :]
    )
    np.testing.assert_array_equal(
        fac.reshape(len(u), U.shape[-1], -1), U[..., None] * dV[:, None, :]
    )
    np.testing.assert_array_equal(local_longitude_transport([INNER, OUTER], 0.7, 8, 32), 0)
    np.testing.assert_allclose(
        local_longitude_transport(u, v + 2 * np.pi, 8, 32), (arc, fac), atol=5e-14
    )


def test_local_fac_equals_net_longitude_return_on_an_arbitrary_patch():
    """Integrate the volume FAC independently of the two edge values."""
    u = np.array([1.22, 1.35])
    lo, hi = 0.31, 1.09
    knots = np.unique(np.r_[lo, hi, np.arange(2, 6) * 2 * np.pi / 32])
    knots = knots[(knots >= lo) & (knots <= hi)]
    z, w = roots_legendre(4)
    v = (knots[:-1, None] + np.diff(knots)[:, None] * (1 + z) / 2).ravel()
    weight = (np.diff(knots)[:, None] * w / 2).ravel()
    fac = local_longitude_transport(u[:, None], v, 8, 32)[1]
    measured = np.einsum("v,uvj->uj", weight, fac)
    edges = local_longitude_transport(u[:, None], np.array([lo, hi]), 8, 32)[0]
    np.testing.assert_allclose(measured, edges[:, 1] - edges[:, 0], atol=2e-14)
    # Cross several complete support intervals, including the apex
    # limit. A primitive evaluated outside its support must saturate.
    low = INNER - 0.02
    high = 1.39
    knots = np.linspace(INNER, OUTER, 9)
    knots = np.r_[low, knots[(knots > low) & (knots < high)], high]
    u = (knots[:-1, None] + np.diff(knots)[:, None] * (1 + z) / 2).ravel()
    wu = (np.diff(knots)[:, None] * w / 2).ravel()
    fac = local_longitude_transport(u[:, None], v, 8, 32)[1]
    area = np.einsum("u,v,uvj->j", wu, weight, fac)
    for leg in (0, 1):
        np.testing.assert_allclose(
            local_return_patch_current([low, high], [lo, hi], leg, 8, 32),
            (1 - 2 * leg) * area,
            atol=3e-15,
        )


@pytest.mark.parametrize("order", [4, 16])
def test_longitude_return_supplies_the_missing_apex_mean(order):
    """Integrate over all apices and differentiate in longitude."""
    x, w = roots_legendre(12)
    span = OUTER - INNER
    u = INNER + span * (1 + x[:, None]) / 2
    v = np.array([0.37, 1.23, 2.7])
    m = np.arange(1, order + 1)
    arc, current = longitude_transport(u, v, order)
    phase = m * v[:, None]
    expected = np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(len(v), -1)
    np.testing.assert_allclose(np.einsum("u,uvk->vk", w * span / 2, current), expected, atol=2e-14)
    derivative = longitude_transport(u, v + 1e-20j, order)[0].imag / 1e-20
    np.testing.assert_allclose(current, derivative, atol=2e-14)
    _, meridional = meridional_transport(u, v, 3, order)
    np.testing.assert_allclose(np.einsum("u,uvk->vk", w * span / 2, meridional), 0, atol=1e-13)
    np.testing.assert_array_equal(longitude_transport(np.array([INNER, OUTER]), 0.4, order), 0)


@pytest.mark.parametrize("leg", [0, 1])
def test_longitude_return_closes_the_physical_footprint_current(geometry, leg):
    """Compare Cartesian edge current to a closed-form area integral."""
    u, v = np.array([1.15, 1.31]), np.array([-0.27, 0.64])
    tab, dl, inc, _ = patch_grid(geometry, leg, u, v, (np.array([]), np.array([])), order=16)
    current = closed_return_current(
        tab, partial(longitude_transport, order=3), direction="longitude"
    )
    edge = np.cross(dl * inc[:, :1], tab["points"] / INNER)
    outflow = np.einsum("pc,pcf->f", edge, current)
    pt, xu, xv = surface_coordinates(geometry, leg, u.mean(), v.mean())
    orientation = np.sign(pt["points"][0] @ np.cross(xu[0], xv[0]))
    t = (u - INNER) / (OUTER - INNER)
    integral = np.diff(10 * t**3 - 15 * t**4 + 6 * t**5)[0]
    m = np.arange(1, 4)
    phi = v[:, None] * m
    primitive = np.stack((np.sin(phi) / m, -np.cos(phi) / m), axis=-1).reshape(2, -1)
    fac = (1 - 2 * leg) * integral * np.diff(primitive, axis=0)[0]
    np.testing.assert_allclose(longitude_patch_current(u, v, leg, 3), fac, atol=2e-15)
    np.testing.assert_array_equal(longitude_patch_current([OUTER, OUTER + 0.1], v, leg, 3), 0)
    np.testing.assert_allclose(outflow, -orientation * fac, atol=1e-12)


def test_longitude_fac_recovers_the_analytic_dipole_quadrupole(geometry):
    """A longitude-one current drives the real xz/yz harmonic pair."""
    basis = SHBasis(5, 5, legendre_method="scipy")
    count = 12
    trace, coeff = closed_current_sources(
        geometry,
        basis,
        partial(longitude_transport, order=1),
        direction="longitude",
        radial_order=count,
        meridian_order=24,
        longitudes=28,
    )
    np.testing.assert_array_equal(trace[1], 0)
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    quad = (ell == 2) & (np.abs(m) == 1)
    assert quad.sum() == 2
    samples = coeff[:, 0, quad].copy()
    samples[0] *= 2
    jr = count * idct(samples, type=2, axis=0)
    radius = (
        OUTER - (OUTER - INNER) * ((1 + np.cos(np.pi * (np.arange(count) + 0.5) / count)) / 2) ** 2
    )
    # Y21 = sqrt(3) xz or sqrt(3) yz on the unit sphere. Opposite
    # legs add. The pair norm does not depend on longitude origin.
    a, weight = roots_legendre(40)
    s = (1 + a) / 2
    for i, r in enumerate(radius):
        u = r + (OUTER - r) * s**2
        t = (u - INNER) / (OUTER - INNER)
        w = 30 * (t * (1 - t)) ** 2 / (OUTER - INNER)
        moment = weight @ ((OUTER - r) * s * w * np.sqrt(r / u) * np.sqrt(1 - r / u))
        expected = 5 * np.sqrt(3) * moment / (2 * r**2)
        np.testing.assert_allclose(np.linalg.norm(jr[i], axis=0), expected, atol=6e-8, rtol=6e-8)


@pytest.mark.parametrize(("p", "m"), [(1, 1), (3, 3)])
@pytest.mark.parametrize("leg", [0, 1])
def test_same_fac_different_returns_differ_by_a_sheet_streamfunction(geometry, p, m, leg):
    """A change of return direction need not change the FAC."""
    u = np.array([1.11, 1.25, 1.38, 1.46])
    v = np.array([-1.7, -0.08, 0.48, 2.6])
    tab, xu, xv = surface_coordinates(geometry, leg, u, v)

    def along_longitude(apex, longitude):
        _, slope = meridional_transport(apex, 0, p, 0)
        du = slope[..., -1]
        return (
            (du * np.sin(m * longitude) / m)[..., None],
            (du * np.cos(m * longitude))[..., None],
        )

    # div(D cos(mv),0) = div(0,D' sin(mv)/m) in flux labels.
    # Their *physical* sheet currents are not equal: the difference
    # is the rotated surface gradient of a known scalar.
    merid = meridional_return_current(tab, p, m)[..., -2]
    zonal = closed_return_current(tab, along_longitude, direction="longitude")[..., 0]
    _, merid_fac = meridional_transport(u, v, p, m)
    np.testing.assert_allclose(merid_fac[..., -2], along_longitude(u, v)[1][..., 0], atol=1e-14)
    D, Du = meridional_transport(u, 0, p, 0)
    derivatives = np.stack((Du[..., -1] * np.sin(m * v) / m, D[..., -1] * np.cos(m * v)), axis=-1)
    tangents = np.stack((xu, xv), axis=-1)
    metric = tangents.swapaxes(1, 2) @ tangents
    gradient = (tangents @ np.linalg.solve(metric, derivatives[..., None]))[..., 0]
    normal = tab["points"] / INNER
    orientation = np.sign(np.einsum("pc,pc->p", normal, np.cross(xu, xv)))
    stream = (2 * leg - 1) * orientation[:, None] * np.cross(normal, gradient)
    np.testing.assert_allclose(zonal - merid, stream, rtol=2e-11, atol=2e-10)


@pytest.mark.parametrize("leg", [0, 1])
def test_edge_current_balances_independent_geographic_footprint_fac(geometry, leg):
    """Check both edge signs on a patch crossing longitude zero."""
    u = np.array([1.15, 1.31])
    v = np.array([-0.27, 0.64])
    tab, dl, inc, _ = patch_grid(geometry, leg, u, v, (np.array([]), np.array([])), order=14)
    edges = np.cross(dl * inc[:, :1], tab["points"] / INNER)
    measured = np.einsum("pc,pcf->f", edges, meridional_return_current(tab, 2, 2))
    pt, xu, xv = surface_coordinates(geometry, leg, u.mean(), v.mean())
    orientation = np.sign(pt["points"][0] @ np.cross(xu[0], xv[0]))
    t = (u - INNER) / (OUTER - INNER)
    transported = np.diff(
        (16 * (t * (1 - t)) ** 2)[:, None]
        * np.column_stack((np.ones(2), 2 * t - 1, (3 * (2 * t - 1) ** 2 - 1) / 2)),
        axis=0,
    )[0]
    phase = [v[1] - v[0]]
    for m in (1, 2):
        phase.extend((np.diff(np.sin(m * v))[0] / m, -np.diff(np.cos(m * v))[0] / m))
    incoming = (1 - 2 * leg) * np.outer(transported, phase).ravel()
    np.testing.assert_allclose(meridional_patch_current(u, v, leg, 2, 2), incoming, atol=1e-15)
    np.testing.assert_allclose(measured, -orientation * incoming, atol=8e-12)


def test_no_meridional_patch_source_beyond_separator():
    """A crossing patch receives only its closed part and no sheet."""
    v = (0.23, 0.81)
    inside = meridional_patch_current([1.3, OUTER], v, 0, 2, 2)
    assert np.linalg.norm(inside) > 0
    np.testing.assert_array_equal(meridional_patch_current([1.3, OUTER + 0.1], v, 0, 2, 2), inside)
    np.testing.assert_array_equal(meridional_patch_current([OUTER, OUTER + 0.1], v, 0, 2, 2), 0)


def test_return_curl_work_matches_cartesian_current_on_two_twisted_charts(basis_module):
    """Check both signs and the metric against a Cartesian current."""
    from surface_form import SurfaceForm

    z, w = roots_legendre(24)
    v = np.arange(32) * (2 * np.pi / 32)
    leg = np.repeat([0, 1], len(z))
    q = np.tile((1 + z) / 2, 2)
    phi = v + 0.43 * q[:, None]
    tilt = (1 - 2 * leg)[:, None]
    theta = np.pi / 2 + tilt * (0.64 - 0.5 * q[:, None])
    xyz = np.stack(
        np.broadcast_arrays(
            np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
        ),
        axis=-1,
    )
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    xv = INNER * np.sin(theta)[..., None] * east
    xq = -0.5 * INNER * tilt[..., None] * np.cross(east, xyz) + 0.43 * xv
    jac = np.stack((xq, xv), axis=-2)
    area = np.linalg.norm(np.cross(xq, xv), axis=-1)
    weights = area * np.tile(w / 2, 2)[:, None] * (2 * np.pi / len(v))
    form = SurfaceForm(
        leg,
        q,
        np.linalg.pinv(jac).swapaxes(-2, -1),
        xyz,
        weights,
        charts=(("closed", 0), ("closed", 1)),
        intervals=5,
        m=4,
        degree=3,
    )
    u = INNER * OUTER / (OUTER - (OUTER - INNER) * q**2)
    angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
    du_dq = 2 * q * (OUTER - INNER) * u**2 / (INNER * OUTER)
    dq_da = (OUTER - INNER) * np.sin(2 * angle) / du_dq
    jac[..., 0, :] *= dq_da[:, None, None]
    angle_grid, v_grid = np.broadcast_arrays(angle[:, None], v)
    table = dict(
        points=(INNER * xyz).reshape(-1, 3),
        surface_jacobian=jac.reshape(-1, 2, 3),
        region=np.zeros(phi.size, int),
        leg=np.repeat(leg, len(v)),
        labels=np.column_stack((angle_grid.ravel(), v_grid.ravel())),
    )
    current = meridional_return_current(table, 2, 2).reshape(*phi.shape, 3, 15)
    test = np.random.default_rng(324).normal(size=form.shape)
    direct = np.einsum(
        "qv,qvc,qvcf->f", weights, form.gradient(test, rotated=True)[..., 0], current
    )
    loads = meridional_return_curl_load(form, 2, 2)
    assert np.linalg.norm(direct) > 1
    np.testing.assert_allclose(np.einsum("nm,nmf->f", test, loads), direct, rtol=3e-12, atol=1e-12)


def test_meridional_shell_source_on_one_leg_against_apex_integral():
    """Test with q sin(v) on one leg, zero on the other."""
    P = splines(7, degree=3)
    n = len(P.c)
    form = SimpleNamespace(
        local_count=n, charts=[("closed", 0), ("closed", 1)], bases=[P, P], shape=(2 * n - 1, 7)
    )
    r = 1.24
    load = meridional_shell_load(form, r, 2, 2, quadrature_order=12)
    np.testing.assert_allclose(load[:, 0].sum(axis=0), 0, atol=2e-14)
    greville = np.array([P.t[i + 1 : i + P.k + 1].mean() for i in range(n)])
    measured = greville[::-1] @ load[:n, 4]  # sine one in the shell's real Fourier basis
    x, w = roots_legendre(32)
    t = (1 + x) / 2
    u = r + (OUTER - r) * t**2
    q = t * np.sqrt(OUTER / u)
    _, density = meridional_transport(u, 0, 2, 0)
    expected = np.zeros((3, 5))
    expected[:, 2] = np.pi * (w * t * (OUTER - r) * q) @ density
    np.testing.assert_allclose(measured, expected.ravel(), atol=2e-13)


def test_longitude_shell_load_matches_direct_two_leg_fac():
    """A q-dependent Fourier test samples each leg independently."""
    basis = splines(6, degree=3)
    n = len(basis.c)
    form = SimpleNamespace(
        local_count=n,
        charts=[("closed", 0), ("closed", 1)],
        bases=[basis, basis],
        shape=(2 * n - 1, 9),
    )
    r = 1.23
    load = longitude_shell_load(form, r, 3, quadrature_order=14)
    np.testing.assert_array_equal(load[:, 0], 0)
    greville = np.array([basis.t[i + 1 : i + basis.k + 1].mean() for i in range(n)])
    # One continuous scalar with q at the apex join on both legs;
    # the radial factors differ. A constant offset cancels between legs.
    test = np.zeros(form.shape)
    test[:n, 6] = greville[::-1]
    test[n - 1 :, 6] = -2 * greville
    z, w = roots_legendre(32)
    t = (z + 1) / 2
    u = r + (OUTER - r) * t**2
    q = t * np.sqrt(OUTER / u)
    a = (u - INNER) / (OUTER - INNER)
    density = 30 * a**2 * (1 - a) ** 2 / (OUTER - INNER)
    expected = np.zeros(6)
    expected[3] = 3 * np.pi * (w * (OUTER - r) * t) @ (density * q)
    np.testing.assert_allclose(np.einsum("qm,qmf->f", test, load), expected, atol=2e-13)


def test_local_shell_source_matches_independent_quadrature_in_u_v():
    """Compare analytic harmonic moments to direct two-leg integrals."""
    basis = splines(6, degree=3)
    n = len(basis.c)
    form = SimpleNamespace(
        local_count=n,
        charts=[("closed", 0), ("closed", 1)],
        bases=[basis, basis],
        shape=(2 * n - 1, 9),
    )
    r = 1.23
    load = local_longitude_shell_load(form, r, 8, 32, quadrature_order=10)
    np.testing.assert_array_equal(load[:, 0], 0)
    greville = np.array([basis.t[i + 1 : i + basis.k + 1].mean() for i in range(n)])
    test = np.zeros(form.shape)
    test[:n, 2], test[:n, 6] = greville[::-1], -2 * greville[::-1]
    test[n - 1 :, 2], test[n - 1 :, 6] = -greville, 2 * greville
    # Use u=r+t² to integrate the turning point without sampling dq/du.
    z, w = roots_legendre(14)
    edges = np.linspace(INNER, OUTER, 9)
    te = np.sqrt(np.r_[0, edges[edges > r] - r])
    t = (te[:-1, None] + np.diff(te)[:, None] * (1 + z) / 2).ravel()
    u = r + t**2
    wu = (np.diff(te)[:, None] * w).ravel() * t
    q = t * np.sqrt(OUTER / (u * (OUTER - r)))
    vv = np.linspace(0, np.pi / 2, 9)
    v = (vv[:-1, None] + np.diff(vv)[:, None] * (1 + z) / 2).ravel()
    wv = (np.diff(vv)[:, None] * w / 2).ravel()
    fac = local_longitude_transport(u[:, None], v, 8, 32)[1]
    expected = np.einsum("u,v,uvj->j", 2 * q * wu, wv * (np.cos(2 * v) - 2 * np.sin(2 * v)), fac)
    np.testing.assert_allclose(np.einsum("nm,nmj->j", test, load), expected, atol=1e-13)


def test_axisymmetric_dipole_sources_have_analytic_radial_fac_and_no_poloidal_field(geometry):
    """Check the nonzero radial FAC and vanishing poloidal field."""
    basis = SHBasis(5, 5, legendre_method="scipy")
    K = 12
    tr, coeff = meridional_current_sources(
        geometry, basis, 0, 0, radial_order=K, meridian_order=20, longitudes=24
    )
    np.testing.assert_allclose(tr, 0, atol=1e-10)
    np.testing.assert_allclose(coeff[:, 1], 0, atol=1e-10)
    ell = np.asarray(basis.n)
    y10 = (ell == 1) & (np.asarray(basis.m) == 0)
    sampled = coeff[:, 0, y10, 0].ravel().copy()
    sampled[0] *= 2
    sampled = K * idct(sampled, type=2)
    radii = OUTER - (OUTER - INNER) * ((1 + np.cos(np.pi * (np.arange(K) + 0.5) / K)) / 2) ** 2
    sign = np.sign(surface_coordinates(geometry, 0, 1.31, 0.4)[0]["points"][0, 2])
    # On the north leg u=r/(1-mu²), Y10=mu. Integration by parts
    # in u replaces I_u * mu by -I dmu; both legs give equal moments.
    z, w = roots_legendre(24)
    expected = []
    for r in radii:
        limit = np.sqrt(1 - r / OUTER)
        mu = limit * (1 + z) / 2
        u = r / (1 - mu**2)
        t = (u - INNER) / (OUTER - INNER)
        expected.append(-3 * sign * (w @ (16 * (t * (1 - t)) ** 2)) * limit / (2 * r**2))
    assert max(abs(sampled)) > 0.5
    np.testing.assert_allclose(sampled, expected, atol=3e-8, rtol=3e-8)


def test_current_and_density_vanish_at_both_edges():
    """Extending the transport by zero adds no endpoint current."""
    value, density = meridional_transport(np.array([INNER, OUTER]), 0.62, 3, 2)
    np.testing.assert_array_equal(value, 0.0)
    np.testing.assert_array_equal(density, 0.0)


def test_meridional_flux_matches_independent_dipole_magnetic_work(geometry):
    """An azimuthal magnetic field tests ribbon area and orientation."""
    radius = 1.24
    v = 0.4
    north = np.sign(surface_coordinates(geometry, 0, 1.35, v)[0]["points"][0, 2])

    def magnetic(x):
        # Smooth azimuthal b = zhat cross x. On an aligned dipole a
        # unit circuit's test field is -north * I grad(longitude).
        return np.cross([0.0, 0.0, 1.0], x)[..., None]

    measured = meridional_shell_flux(
        geometry, radius, magnetic, 1, 1, meridian_order=24, longitudes=32
    )[:, 0]
    z, w = roots_legendre(36)
    limit = np.sqrt(1 - radius / OUTER)
    mu = (1 + z) * limit / 2
    u = radius / (1 - mu**2)
    t = (u - INNER) / (OUTER - INNER)
    env = 16 * (t * (1 - t)) ** 2
    expected = np.zeros(6)
    expected[[0, 3]] = (
        -north * 2 * np.pi * radius**2 * limit * (w @ np.column_stack((env, env * (2 * t - 1))))
    )
    np.testing.assert_allclose(measured, expected, rtol=2e-8, atol=2e-9)
