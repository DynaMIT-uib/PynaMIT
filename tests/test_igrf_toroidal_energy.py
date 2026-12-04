"""Analytic current/energy checks independent of magnetic harmonics."""

import hashlib
import json
import weakref
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import quad_vec
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import boundary_flux_moments, shell_current_moments

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_gap_shell_rule_resolves_global_work_and_local_turning_lines():
    """Integrate global magnetic work and local turning-line flux."""
    from experiments.igrf.toroidal_energy import INNER, OUTER, gap_shell_quadrature
    from scipy.special import eval_legendre

    # High-apex bundles leave the bottom half of the gap unpartitioned.
    edges = INNER + (OUTER - INNER) * np.array([0, 0.48, 0.61, 0.75, 0.76, 0.92, 1])
    degrees = np.array([0, 17, 24])
    # Exact self and mutual work of fields spanning the gap.
    exact = np.diag((OUTER - INNER) / (2 * degrees + 1))
    errors = []
    for order in (48, 96, 144):
        r, dr = gap_shell_quadrature(order, apex_edges=edges, min_panel_order=6)
        assert np.all(dr > 0)
        x = 2 * (r - INNER) / (OUTER - INNER) - 1
        fields = eval_legendre(degrees, x[:, None])
        errors.append(np.max(np.abs(fields.T @ (dr[:, None] * fields) - exact)))
    assert errors[1] < errors[0] / 100 and errors[2] < errors[1] / 100
    assert errors[2] < 5e-11
    # A distinct integrable apex singularity on each panel.
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        on_panel = (r > lo) & (r < hi)
        np.testing.assert_allclose(
            dr[on_panel] @ (1 / np.sqrt(hi - r[on_panel])), 2 * np.sqrt(hi - lo), rtol=2e-11
        )


@pytest.fixture
def energy(monkeypatch):
    """Load the independent CPU energy audit."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )
    from experiments.igrf import toroidal_energy

    return toroidal_energy


def test_source_toroidal_replacement_preserves_other_energy_and_cross_terms(energy):
    """Orthogonal fields fix the replacement without a solver."""
    from replace_toroidal_energy import replace_toroidal_form

    rng = np.random.default_rng(217)
    poloidal = rng.normal(size=(8, 5))
    retained_field = rng.normal(size=(7, 3))
    tail_field = rng.normal(size=(4, 3))
    retained = retained_field.T @ retained_field
    complete = retained + tail_field.T @ tail_field
    # Directed quadrature may have an antisymmetric error; physical
    # quadratic energy contains neither that error nor a second copy
    # of the retained harmonics.
    antisymmetric = rng.normal(size=(3, 3))
    source = complete + antisymmetric - antisymmetric.T
    H = poloidal.T @ poloidal
    H[-3:, -3:] += retained
    current = poloidal[:, -3:].T @ poloidal[:, -3:] + retained
    old_H, old_current = H.copy(), current.copy()
    new_H, new_current = replace_toroidal_form(H, current, retained, source)
    expected = poloidal.T @ poloidal
    expected[-3:, -3:] += complete
    np.testing.assert_allclose(new_H, expected, atol=1e-14)
    np.testing.assert_allclose(new_current, expected[-3:, -3:], atol=1e-14)
    np.testing.assert_array_equal(new_H[:2], old_H[:2])
    np.testing.assert_array_equal(new_H[:, :2], old_H[:, :2])
    np.testing.assert_array_equal(H, old_H)
    np.testing.assert_array_equal(current, old_current)


def test_source_toroidal_replacement_requires_the_entire_current_space(energy):
    """Do not replace a selected subset of the current coordinates."""
    from replace_toroidal_energy import replace_toroidal_form

    with pytest.raises(ValueError, match="every current coordinate"):
        replace_toroidal_form(np.eye(5), np.eye(3), np.eye(3), np.eye(2))


def test_source_toroidal_replacement_can_decrease_energy_without_clipping(energy):
    """A quadrature correction is not a positive regularization."""
    from replace_toroidal_energy import replace_toroidal_form

    H, current = replace_toroidal_form(np.eye(4), np.eye(2), np.eye(2), np.eye(2) / 2)
    np.testing.assert_array_equal(H, np.diag([1, 1, 0.5, 0.5]))
    np.testing.assert_array_equal(current, np.eye(2) / 2)


@pytest.mark.parametrize("with_logarithm", [False, True])
def test_saved_source_integrals_use_only_the_new_amplitudes(energy, tmp_path, with_logarithm):
    """Reuse geometry, never the old trajectory's appended rate."""
    geometry, steady, sources = (
        tmp_path / name for name in ("geometry", "steady.json", "sources.npz")
    )
    geometry.write_bytes(b"fixed geometry")
    steady.write_text(json.dumps(dict(options=dict(geometry=str(geometry)))))
    coordinates = np.array([[1, 0], [0, 1], [-1, -1]])
    log_data = {"closed_log_coordinates": np.array([[0.2, -0.1]])} if with_logarithm else {}
    np.savez(sources, coordinates=coordinates, **log_data)
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (geometry, steady, sources)
    }
    report = dict(options=dict(steady=str(steady), sources=str(sources)), provenance=provenance)
    matrix = tmp_path / "energy.npz"
    # The old-rate diagnostic row and column are deliberately enormous.
    pairs = np.full((2, 2, 3, 3), 1e12)
    pairs[:, :, :2, :2] = np.arange(16).reshape(2, 2, 2, 2)
    np.savez(matrix, source_pairings=pairs, current_coordinates=coordinates, **log_data)
    saved = dict(
        matrix_domain="gap",
        provenance=provenance,
        matrix_path=str(matrix),
        matrix_sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),
        current_indices=[0, 1],
        rows=[dict(flux=[[1, -2, 1e12], [-1, 2, -1e12]])],
    )
    path = tmp_path / "energy.json"
    path.write_text(json.dumps(saved))
    amplitudes = np.array([[0.1, 0.3, -0.2], [-0.4, 0.2, 0.7]])
    paired, flux = energy.saved_current_pairings(report, amplitudes, path)
    expected = np.array(
        [[amplitudes.T @ pairs[i, j, :2, :2] @ amplitudes for j in (0, 1)] for i in (0, 1)]
    )
    np.testing.assert_allclose(paired, expected, atol=2e-15)
    np.testing.assert_allclose(flux[0], np.array([[1, -2], [-1, 2]]) @ amplitudes)
    with pytest.raises(ValueError, match="Amplitudes"):
        energy.saved_current_pairings(report, amplitudes[:1], path)
    if with_logarithm:
        # Equal polynomial coordinates do not establish equal physical
        # currents when the independent logarithmic family is missing.
        np.savez(matrix, source_pairings=pairs, current_coordinates=coordinates)
        saved["matrix_sha256"] = hashlib.sha256(matrix.read_bytes()).hexdigest()
        path.write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="logarithmic current coordinates"):
            energy.saved_current_pairings(report, amplitudes, path)
    geometry.write_bytes(b"different geometry")
    with pytest.raises(ValueError, match="different physical sources"):
        energy.saved_current_pairings(report, amplitudes, path)


def circle(mu, v):
    """Exact small circle and its longitude tangent on a unit sphere."""
    s = np.sqrt(1 - mu**2)
    return (
        np.column_stack((s * np.cos(v), s * np.sin(v), np.full_like(v, mu))),
        np.column_stack((-s * np.sin(v), s * np.cos(v), np.zeros_like(v))),
    )


@pytest.mark.parametrize("degree", [1, 8, 48])
def test_harmonic_green_kernel_is_the_same_finite_source_energy(energy, degree):
    """Independent Schmidt harmonics fix kernel factors and signs."""
    from scripts.tools.check_igrf_spectral_energy import source_pairings

    v = np.arange(128) * 2 * np.pi / 128
    curves = [circle(c, v) for c in (0.4, -0.2)]
    directions, tangents = (np.stack([c[i] for c in curves]) for i in (0, 1))
    rng = np.random.default_rng(437)
    # Smooth but unrelated signed densities; no artificial balancing
    # of individual sheets. The common mean-free kernel is linear.
    profiles = np.column_stack((np.ones_like(v), np.cos(v), np.sin(3 * v)))
    density = profiles @ rng.normal(size=(2, 3, 4))
    pairs = energy.sheet_toroidal_pairings(directions, tangents, density, harmonic_degree=degree)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    metric = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    moments = np.stack(
        [source_pairings(directions[i], basis, 2 * np.pi / len(v) * density[i]) for i in (0, 1)]
    )
    expected = np.einsum("aki,bkj,k->abij", moments, moments, metric)
    np.testing.assert_allclose(pairs, expected, rtol=4e-13, atol=8e-13)


def test_complete_sheet_energy_matches_independent_circle_fourier_modes(energy):
    """Analytic cross-circle potentials fix all directed pairings."""
    v = np.arange(64) * 2 * np.pi / 64
    mu = np.array([0.4, -0.2])
    curves = [circle(c, v) for c in mu]
    directions, tangents = (np.stack([c[i] for c in curves]) for i in (0, 1))
    modes = np.column_stack((np.ones_like(v), np.cos(v), np.sin(2 * v)))
    amplitudes = np.random.default_rng(651).normal(size=(2, 3, 4))
    density = np.einsum("vp,lpf->lvf", modes, amplitudes)
    actual = energy.sheet_toroidal_pairings(directions, tangents, density)
    expected = np.empty_like(actual)
    for i, a in enumerate(mu):
        for j, b in enumerate(mu):
            separation = 1 - a * b + abs(a - b)
            decay = np.sqrt((1 - a * a) * (1 - b * b)) / separation
            metric = np.pi * np.array(
                [2 * np.log(2) - 1 - np.log(separation), decay / 2, decay**2 / 4]
            )
            expected[i, j] = amplitudes[i].T @ (metric[:, None] * amplitudes[j])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(actual, actual.transpose(1, 0, 3, 2), atol=2e-14)


@pytest.mark.parametrize("count", [15, 16, 32])
def test_periodic_ring_energy_and_every_resolved_fourier_mode(energy, count):
    """The log-sine Fourier series is an independent exact solution."""
    v = np.arange(count) * 2 * np.pi / count
    points, tangent = circle(0, v)
    density = np.column_stack((np.ones(count), np.cos(v), np.sin(2 * v), np.cos((count // 2) * v)))
    potential = energy.periodic_green_action(
        points, points, tangent, density, target_tangents=tangent
    )
    expected = density * np.array([(2 * np.log(2) - 1) / 2, 1 / 2, 1 / 4, 1 / (2 * (count // 2))])
    np.testing.assert_allclose(potential, expected, atol=2e-15)


@pytest.mark.parametrize("offset", [0.3, 1e-4, 1e-9])
def test_neighbouring_ring_is_not_softened(energy, offset):
    """Check the exact ring potential up to the sheet trace."""
    v = np.arange(64) * 2 * np.pi / 64
    source, tangent = circle(0, v)
    target, target_tangent = circle(offset, v)
    value = energy.periodic_green_action(
        target, source, tangent, np.ones((len(v), 1)), target_tangents=target_tangent
    )
    expected = (2 * np.log(2) - 1 - np.log(1 + abs(offset))) / 2
    np.testing.assert_allclose(value, expected, atol=2e-14)


def test_distorted_curve_against_independent_adaptive_integral(energy):
    """Check a nonuniform current on a noncircular self trace."""

    def curve(v):
        theta = 1.1 + 0.08 * np.sin(3 * v)
        derivative = 0.24 * np.cos(3 * v)
        n = np.stack(
            (np.sin(theta) * np.cos(v), np.sin(theta) * np.sin(v), np.cos(theta)), axis=-1
        )
        tangent = np.stack(
            (
                derivative * np.cos(theta) * np.cos(v) - np.sin(theta) * np.sin(v),
                derivative * np.cos(theta) * np.sin(v) + np.sin(theta) * np.cos(v),
                -derivative * np.sin(theta),
            ),
            axis=-1,
        )
        density = np.stack((1 + 0.4 * np.sin(2 * v), np.cos(3 * v)), axis=-1)
        return n, tangent, density

    v = np.arange(64) * 2 * np.pi / 64
    points, tangents, density = curve(v)
    actual = energy.periodic_green_action(
        points, points, tangents, density, target_tangents=tangents
    )
    for index in (0, 7, 15):

        def integrand(longitude, point=points[index]):
            n, _, rho = curve(longitude)
            G = (2 * np.log(2) - 1 - np.log(np.sum((point - n) ** 2))) / (4 * np.pi)
            return G * rho

        expected, error = quad_vec(
            integrand, 0, 2 * np.pi, points=[v[index]], epsabs=1e-12, epsrel=1e-12
        )
        assert error < 2e-12
        np.testing.assert_allclose(actual[index], expected, atol=2e-12)


def test_mixed_smooth_volume_sheet_energy_retains_cross_terms(energy):
    """Use j_r=mu on |mu|<c and two opposite rings at arbitrary radius.

    The independent solution of radial Ampere is
    b_phi(volume)=r*(c^2-mu^2)/(2*sin(theta)) on |mu|<c, zero outside,
    b_phi(sheets)=I/(2*pi*r*sin(theta)) between the two rings.
    It fixes both self energies and their nonzero cross term, with
    no magnetic projection or use of the Green implementation.
    """
    radius, mu0, total, c = 1.7, 0.42, 0.8, 0.75

    def volume(region, mu, v):
        n, tangent = circle(mu, v)
        density = np.column_stack((np.full_like(v, radius**2 * mu), np.zeros_like(v)))
        return n[None], tangent[None], density[None]

    def sheets(v):
        north, south = circle(mu0, v), circle(-mu0, v)
        density = np.zeros((2, len(v), 2))
        density[:, :, 1] = np.array([total, -total])[:, None] / (2 * np.pi)
        return np.stack((north[0], south[0])), np.stack((north[1], south[1])), density

    expected = np.array(
        [
            [
                np.pi * radius**4 * (5 * c**3 / 3 - c + (1 - c**2) ** 2 * np.arctanh(c)),
                radius**2 * total * (mu0 + (c**2 - 1) * np.arctanh(mu0)),
            ],
            [
                radius**2 * total * (mu0 + (c**2 - 1) * np.arctanh(mu0)),
                total**2 / np.pi * np.arctanh(mu0),
            ],
        ]
    )
    errors = []
    # Split the volume measure at physical sheets, not just its own
    # observation: the volume/sheet potential has a derivative jump.
    bounds = [(-c, -mu0), (-mu0, mu0), (mu0, c)]
    for order, longitudes in ((6, 64), (10, 128)):
        pairings, flux = energy.toroidal_shell_energy(
            volume, sheets, bounds, order=order, longitudes=longitudes
        )
        gram = pairings.sum((0, 1))
        errors.append(np.max(abs(gram - expected)))
        np.testing.assert_allclose(flux.sum(0), 0, atol=2e-14)
    np.testing.assert_allclose(gram, gram.T, atol=2e-8)
    assert errors[-1] < 2e-8
    assert errors[-1] < errors[0] / 10


@pytest.mark.parametrize("radius_fraction", [0.2, 0.75])
def test_shell_curves_match_conserved_current_moments(energy, geometry, radius_fraction):
    """Verify leg signs, the shell measure and sheet/volume axes."""
    radius = INNER + radius_fraction * (OUTER - INNER)
    degree, longitude_degree, order, longitudes = 1, 1, 32, 32
    width, size = 3, 6
    amplitudes = np.eye(3 * size + 2 * width)
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    expected = shell_current_moments(
        geometry,
        basis,
        radius,
        radial_degree=degree,
        longitude_degree=longitude_degree,
        order=order,
        longitudes=longitudes,
        coordinates=amplitudes,
    )[0]
    moments = np.zeros_like(expected)
    z, w = roots_legendre(order)
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    for region in ("closed", "cap"):
        embedding = (
            np.broadcast_to(amplitudes[:size], (2, size, len(amplitudes)))
            if region == "closed"
            else amplitudes[size : 3 * size].reshape(2, size, -1)
        )
        for angle, weight in zip((z + 1) * np.pi / 4, w * np.pi / 4, strict=True):
            points, tangents, density = energy.volume_current_curve(
                geometry[region],
                radius,
                angle,
                v,
                embedding,
                radial_degree=degree,
                longitude_degree=longitude_degree,
            )
            np.testing.assert_allclose(np.sum(points * tangents, axis=-1), 0, atol=1e-14)
            for leg in (0, 1):
                Y = spherical_arrays(points[leg], basis, include_gradient=False)[2]
                moments += weight * (2 * np.pi / longitudes) * Y.T @ density[leg]
    points, _, density = energy.sheet_current_curves(
        geometry["cap"],
        radius,
        v,
        amplitudes[3 * size :].reshape(2, width, -1),
        longitude_degree=longitude_degree,
    )
    for leg in (0, 1):
        Y = spherical_arrays(points[leg], basis, include_gradient=False)[2]
        moments += (2 * np.pi / longitudes) * Y.T @ density[leg]
    norm = radius**2 * 4 * np.pi / (2 * ell + 1)
    np.testing.assert_allclose(moments / norm[:, None], expected, atol=2e-10, rtol=1e-9)


def test_complete_dipole_fac_energy_matches_analytic_magnetic_field(energy, geometry):
    """j=B0 has b_phi=sin(theta)/r^2, across closed and cap charts."""
    radius = 1.25
    closed = np.array([[[1.0], [0.0]], [[1.0], [0.0]]])
    # The cap profile is P(2*s-1)/s. P=(P0+P1)/2=s makes alpha=1.
    cap = np.full((2, 2, 1), 0.5)

    def volume(region, angle, v):
        return energy.volume_current_curve(
            geometry[("closed", "cap")[region]],
            radius,
            angle,
            v,
            closed if region == 0 else cap,
            radial_degree=1,
            longitude_degree=0,
        )

    def sheets(v):
        return energy.sheet_current_curves(
            geometry["cap"], radius, v, np.zeros((2, 1, 1)), longitude_degree=0
        )

    expected = 8 * np.pi / (3 * radius**2)
    errors = []
    for order in (6, 10, 14):
        pairings, flux = energy.toroidal_shell_energy(
            volume, sheets, [(0, np.pi / 2)] * 2, order=order, longitudes=64
        )
        errors.append(abs(pairings.sum() / expected - 1))
        np.testing.assert_allclose(flux.sum(0), 0, atol=1e-14)
    assert errors[-1] < 3e-9
    assert errors[-1] < errors[0] / 100


def test_complete_gap_toroidal_form_matches_dipole_field(energy, geometry):
    """Integrate b_phi=sin(theta)/r^2 with nonzero cross pairings."""
    amplitudes = np.array([1, 0, 0.5, 0.5, 0.5, 0.5, 0, 0])[:, None] * [1.0, -0.3]
    expected = 8 * np.pi / 3 * (1 / INNER - 1 / OUTER) * np.outer([1, -0.3], [1, -0.3])
    errors = []
    for order in (6, 10):
        pairings, flux = energy.current_gap_pairings(
            geometry,
            amplitudes,
            radial_degree=1,
            longitude_degree=0,
            radial_order=8,
            order=order,
            longitudes=32,
        )
        errors.append(np.linalg.norm(pairings.sum((0, 1)) - expected) / np.linalg.norm(expected))
        np.testing.assert_allclose(flux.sum(1), 0, atol=2e-14)
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 5


def test_log_fac_energy_retains_regular_and_sheet_cross_terms(energy, geometry):
    """Integrate the independent axisymmetric solution curl(b)=alpha B0.

    With psi=sin(theta)^2/r, b_phi=F(psi)/(r*sin(theta)) and F'=alpha.
    The closed logarithm has F=0 at psi=1/R; it adds no delta sheet.
    Three columns carry alpha=1, the closed logarithm, and a sheet.
    Their full Gram matrix tests all cross terms, not only positivity.
    """
    from scipy.special import xlogy

    radius = 1.25
    c = np.sqrt(1 - radius / OUTER)
    regular = np.zeros((8, 3))
    regular[:, 0] = [1, 0, 0.5, 0.5, 0.5, 0.5, 0, 0]
    regular[-2:, 2] = 1
    logarithmic = np.array([[0.0, 1.0, 0.0]])

    def integrand(mu):
        psi = (1 - mu**2) / radius
        delta = psi - 1 / OUTER
        Flog = (
            (xlogy(delta, OUTER**2 * delta / (OUTER - INNER)) - psi * np.log1p(OUTER * delta))
            if abs(mu) < c
            else 0.0
        )
        F = np.array([psi, Flog, 1 / OUTER**2 if abs(mu) < c else 0.0])
        return 2 * np.pi * np.outer(F, F) / (1 - mu**2)

    expected, uncertainty = quad_vec(integrand, -1, 1, points=[-c, c], epsabs=2e-12, epsrel=2e-12)
    assert uncertainty < 2e-11
    errors = []
    for order in (6, 10, 14):
        pairs, flux = energy.current_shell_pairings(
            geometry,
            radius,
            regular,
            radial_degree=1,
            longitude_degree=0,
            closed_log_amplitudes=logarithmic,
            order=order,
            longitudes=24,
        )
        gram = pairs.sum((0, 1))
        errors.append(np.linalg.norm(gram - expected) / np.linalg.norm(expected))
        np.testing.assert_allclose(flux.sum(0), 0, atol=2e-14)
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 20
    np.testing.assert_allclose(gram, gram.T, atol=2e-7)
    assert np.all(abs(expected[np.triu_indices(3, 1)]) > 0.01)


def test_closed_degree_five_gap_energy_resolves_radial_oscillation(energy, geometry, monkeypatch):
    """A smooth reference does not resolve every retained FAC mode.

    F'=alpha gives an independent analytic dipole field. Order eight
    misintegrates its squared P5-current field by about ten percent;
    twenty radial points recover it without changing the current.
    """
    from scipy.integrate import quad

    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from closed_polynomial_radial_check import shell_energy

    expected = quad(
        lambda t: 2 * t * shell_energy(OUTER - t * t, 5, order=48),
        0,
        np.sqrt(OUTER - INNER),
        epsabs=1e-13,
        epsrel=1e-11,
    )[0]
    amplitudes = np.zeros((20, 1))
    amplitudes[5] = 1
    errors = []
    for order in (8, 20):
        pairs, flux = energy.current_gap_pairings(
            geometry,
            amplitudes,
            radial_degree=5,
            longitude_degree=0,
            radial_order=order,
            order=18,
            longitudes=24,
        )
        errors.append(abs(pairs.sum() / expected - 1))
        np.testing.assert_allclose(flux.sum(axis=1), 0, atol=2e-13)
    assert errors[0] > 0.08
    assert errors[-1] < 1e-6


@pytest.mark.parametrize("radius", [INNER, 1.25, 1.49])
@pytest.mark.parametrize("longitude_order", [0, 2])
def test_log_fac_moments_match_independent_dipole_integral(geometry, radius, longitude_order):
    """Project j=log((R-u)/(R-a))*B0 directly, without tube measures."""
    basis = SHBasis(4, 4, legendre_method="scipy")
    c = np.sqrt(1 - radius / OUTER)
    v = np.arange(24) * 2 * np.pi / 24
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)

    def integrand(mu):
        n, _ = circle(mu, v)
        _, _, Y, gradient = spherical_arrays(radius * n, basis)
        u = radius / (1 - mu**2)
        j = np.log((OUTER - u) / (OUTER - INNER)) * (3 * n * mu - [0, 0, 1]) / radius**3
        j *= np.cos(longitude_order * v)[:, None]
        value = np.stack(
            (
                Y.T @ np.sum(n * j, axis=1),
                np.einsum("pck,pc->k", gradient, j) / (ell * (ell + 1)),
                np.einsum("pck,pc->k", gradient, np.cross(j, n)) / (ell * (ell + 1)),
            )
        )
        return value * (2 * np.pi / len(v)) / norm

    expected, uncertainty = quad_vec(integrand, -c, c, epsabs=1e-10, epsrel=1e-10)
    assert uncertainty < 1e-9
    errors = []
    log_coordinates = np.zeros((2 * longitude_order + 1, 1))
    log_coordinates[max(0, 2 * longitude_order - 1), 0] = 1
    for order in (12, 24):
        evaluate = boundary_flux_moments if radius == INNER else shell_current_moments
        actual = evaluate(
            geometry,
            basis,
            radius,
            radial_degree=0,
            longitude_degree=0,
            order=order,
            longitudes=24,
            coordinates=np.zeros((5, 1)),
            closed_log_coordinates=log_coordinates,
        )[..., 0]
        if radius == INNER:
            actual = actual / (radius**2 * norm)
            reference = expected[0]
        else:
            reference = expected
        errors.append(np.linalg.norm(actual - reference) / np.linalg.norm(reference))
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 20


def test_closed_log_fac_has_no_upper_endpoint(geometry):
    """The closed family reaches neither upper endpoint."""
    basis = SHBasis(3, 3, legendre_method="scipy")
    actual = boundary_flux_moments(
        geometry,
        basis,
        OUTER,
        radial_degree=0,
        longitude_degree=0,
        order=12,
        longitudes=24,
        coordinates=np.zeros((5, 2)),
        closed_log_coordinates=np.array([[1.0, -2.0]]),
    )
    np.testing.assert_array_equal(actual, 0)


def test_volume_preparation_preserves_saved_current_spaces(monkeypatch):
    """Never rebuild a smaller trial from stale experiment options."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from volume_sources import saved_current_coordinates

    regular = np.arange(24.0).reshape(8, 3)
    raw = np.zeros((15, 2))
    raw[:3] = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    trial = dict(
        current_amplitudes=regular, closed_log_amplitudes=raw, closed_log_longitude_degree=1
    )
    coordinates, log = saved_current_coordinates(trial)
    np.testing.assert_array_equal(coordinates[:, :3], regular)
    np.testing.assert_array_equal(coordinates[:, 3:], 0)
    np.testing.assert_array_equal(log[:, :3], 0)
    np.testing.assert_array_equal(log[:, 3:], raw[:3])
    raw[5, 0] = 1
    with pytest.raises(ValueError, match="only closed Fourier rows"):
        saved_current_coordinates(trial)


@pytest.mark.parametrize("indices", [None, [3, 1], "mixed"])
def test_volume_preparation_contracts_before_source_integration(tmp_path, monkeypatch, indices):
    """A diagnostic subset must retain its exact original field map."""
    import runpy
    import sys

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    reference, geometry_path, output = [
        tmp_path / f"{name}.npz" for name in ("reference", "geometry", "output")
    ]
    regular = np.arange(15.0).reshape(5, 3)
    log = np.zeros((5, 1))
    log[0] = 2
    np.savez(
        reference,
        current_amplitudes=regular,
        closed_log_amplitudes=log,
        current_degree=0,
        current_longitude_degree=0,
        closed_log_longitude_degree=0,
    )
    np.savez(geometry_path, marker=1)
    reference.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                geometry=str(geometry_path),
                provenance={
                    str(geometry_path): hashlib.sha256(geometry_path.read_bytes()).hexdigest()
                },
            )
        )
    )
    driver = runpy.run_path(str(directory / "volume_sources.py"))["main"]
    expected_map = (
        np.array([[1.0, 0.2], [-1.0, 0.0], [0.0, 2.0], [-0.3, 1.0]])
        if isinstance(indices, str)
        else (np.eye(4) if indices is None else np.eye(4)[:, indices])
    )
    expected_regular = np.pad(regular, ((0, 0), (0, 1))) @ expected_map
    expected_log = np.array([[0.0, 0.0, 0.0, 2.0]]) @ expected_map
    observed = []

    def moments(geometry, basis, radius, **kwargs):
        np.testing.assert_array_equal(kwargs["coordinates"], expected_regular)
        np.testing.assert_array_equal(kwargs["closed_log_coordinates"], expected_log)
        observed.append(radius)
        # Factoring sqrt(R-r) makes this a quadratic polynomial.
        result = np.ones((3, basis.coefficient_count, expected_map.shape[1]))
        result[0] *= radius
        result[1:] /= np.sqrt(OUTER - radius)
        return result

    monkeypatch.setitem(driver.__globals__, "shell_current_moments", moments)
    monkeypatch.setitem(driver.__globals__, "load_tube_geometry", lambda p: {})
    argv = [
        "volume_sources.py",
        "--reference",
        str(reference),
        "--geometry",
        str(geometry_path),
        "--degree",
        "1",
        "--radial-order",
        "4",
        "--source-order",
        "6",
        "--longitudes",
        "8",
        "--output",
        str(output),
    ]
    if isinstance(indices, str):
        fields = tmp_path / "mixed-fields.npz"
        np.savez(fields, field_amplitudes=expected_map)
        fields.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(fields.read_bytes()).hexdigest(),
                    reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                )
            )
        )
        argv += ["--field-amplitudes", str(fields)]
    elif indices is not None:
        argv += ["--current-indices", *map(str, indices)]
    monkeypatch.setattr(sys, "argv", argv)
    driver()
    assert len(observed) == 4
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["coordinates"], expected_regular)
        np.testing.assert_array_equal(saved["closed_log_coordinates"], expected_log)
        if indices is not None:
            np.testing.assert_array_equal(saved["field_amplitudes"], expected_map)
        else:
            assert "field_amplitudes" not in saved
        value = cheb.chebval(0.3, saved["coefficients"])
        np.testing.assert_allclose(value[0], OUTER - (OUTER - INNER) * 1.3**2 / 4)
        np.testing.assert_allclose(value[1:], 1)


def test_energy_retains_only_reusable_source_curves(energy):
    """Do not retain order-squared arrays of all current coordinates."""
    alive, peak = [], 0
    order = 6

    def volume(region, mu, v):
        nonlocal peak
        n, tangent = circle(mu, v)
        density = np.full((1, len(v), 2), mu)
        alive.append(weakref.ref(density))
        peak = max(peak, sum(reference() is not None for reference in alive))
        return n[None], tangent[None], density

    def sheets(v):
        n, tangent = circle(0, v)
        return n[None], tangent[None], np.zeros((1, len(v), 2))

    energy.toroidal_shell_energy(volume, sheets, [(-0.8, 0.8)], order=order, longitudes=16)
    assert peak <= order + 2


@pytest.mark.parametrize("continuity", [False, True])
def test_retained_energy_matches_analytic_radial_current(energy, continuity):
    """j_r=A+r*B gives an independent exact radial energy integral."""
    from retained_toroidal_energy import toroidal_gram

    ell = np.array([1, 2, 5])
    rng = np.random.default_rng(382)
    A, B = rng.normal(size=(2, len(ell), 4))
    span = OUTER - INNER
    radial = np.array([OUTER - 3 * span / 8, -span / 2, -span / 8])
    coefficients = np.zeros((6, 3, len(ell), 4))
    coefficients[0, 0] = A
    coefficients[:3, 0] += radial[:, None, None] * B
    for k, degree in enumerate(ell):
        for column in range(4):
            # Independently impose div(j)=0: N*jcf=2*A+3*r*B.
            cf = 3 * B[k, column] * radial
            cf[0] += 2 * A[k, column]
            factored = cheb.chebmul(cf, np.full(2, np.sqrt(span) / 2))
            coefficients[:4, 1, k, column] = factored / (degree * (degree + 1))
    norm = 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
    expected = np.einsum("ki,kj,k->ij", A, A, norm * (OUTER**5 - INNER**5) / 5)
    mixed = np.einsum("ki,kj,k->ij", A, B, norm * (OUTER**6 - INNER**6) / 6)
    expected += mixed + mixed.T
    expected += np.einsum("ki,kj,k->ij", B, B, norm * (OUTER**7 - INNER**7) / 7)
    np.testing.assert_allclose(
        toroidal_gram(coefficients, ell, continuity=continuity), expected, rtol=3e-14, atol=2e-14
    )


def test_retained_energy_matches_existing_continuity_correction(energy):
    """Recover the stored form, including harmonics in both batches."""
    from refine_radial_energy import continuity_energy_correction
    from retained_toroidal_energy import toroidal_gram

    rng = np.random.default_rng(830)
    coefficients = rng.normal(size=(5, 3, 70, 3))
    ell = 1 + np.arange(70) % 7
    original = toroidal_gram(coefficients, ell, continuity=False)
    refined = toroidal_gram(coefficients, ell, continuity=True)
    # Subtracting two full forms loses precision relative to the small
    # correction; assess its roundoff on the unsubtracted energy scale.
    difference = refined - original - continuity_energy_correction(coefficients, ell)
    assert np.linalg.norm(difference) < 3e-14 * np.linalg.norm(refined + original)


@pytest.mark.parametrize("original_order", [4, 8])
def test_retained_energy_disk_preparation(energy, tmp_path, monkeypatch, original_order):
    """Read one saved band unchanged; reject inexact old rules."""
    import retained_toroidal_energy as retained

    ell = np.asarray(SHBasis(2, 2).n)
    coefficients = np.random.default_rng(417).normal(size=(4, 3, len(ell), 3))
    source, history, output = (
        tmp_path / name for name in ("source.npz", "history.npz", "finite.json")
    )
    np.savez_compressed(source, coefficients=coefficients, coordinates=np.eye(3), degree=2)
    np.savez_compressed(history, energy_degree=2)
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    history_digest = hashlib.sha256(history.read_bytes()).hexdigest()
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=history_digest,
                options=dict(sources=str(source), energy_order=original_order),
                provenance={str(source): source_digest},
                radial_current_interpolation="continuity-hermite",
            )
        )
    )
    monkeypatch.setattr(
        "sys.argv",
        ["retained_toroidal_energy", "--history", str(history), "--output", str(output)],
    )
    if original_order < 8:
        with pytest.raises(SystemExit):
            retained.main()
        assert not output.exists()
        assert not output.with_suffix(".npz").exists()
    else:
        retained.main()
        record = json.loads(output.read_text())
        assert record["history_sha256"] == history_digest
        assert record["full_model_accepted"] is False
        with np.load(record["matrix_path"]) as result:
            np.testing.assert_array_equal(result["current_coordinates"], np.eye(3))
            np.testing.assert_allclose(
                result["toroidal_gram"], retained.toroidal_gram(coefficients, ell, continuity=True)
            )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_digest
    assert hashlib.sha256(history.read_bytes()).hexdigest() == history_digest
