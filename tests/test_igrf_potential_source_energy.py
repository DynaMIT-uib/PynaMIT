"""Independent physics of the source form for tied potential energy."""

from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from scipy.integrate import quad
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import solve_triangular
from scipy.special import eval_legendre, roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import boundary_flux_moments

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def energy(monkeypatch):
    """Load the independent CPU source-energy experiment."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import potential_source_energy

    return potential_source_energy


def test_apex_clouds_preserve_mass_mean_and_projected_linear_work(energy, geometry):
    """Exact degree-one work cannot be lost by a radial projection."""
    from apex_width_check import (
        GAP,
        MEANS,
        fejer,
        flux_measure,
        lobe_density,
        projection,
        radial_basis,
    )
    from scipy.special import roots_legendre

    t, w = fejer(16)
    np.testing.assert_allclose(w @ (t[:, None] ** np.arange(15)), 1 / np.arange(1, 16), atol=4e-15)
    z, w = roots_legendre(96)
    for kind, scale in (("cosine", 0.012), ("beta", 2)):
        limits = np.r_[0, MEANS, 1]
        if kind == "cosine":
            limits = np.r_[limits, MEANS - scale / GAP, MEANS + scale / GAP]
        edges = np.unique(limits)
        t = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
        dt = (np.diff(edges)[:, None] * w).ravel() / 2
        source = lobe_density(t, kind, scale)
        np.testing.assert_allclose(dt @ source, 1, atol=5e-13)
        np.testing.assert_allclose((dt * t) @ source, MEANS, atol=5e-13)
        fit = projection(geometry, kind, scale, 7, False, 64)
        measure = flux_measure(geometry, t)
        signed = measure * (radial_basis(t, 7, False) @ fit["radial_coefficients"])
        np.testing.assert_allclose(dt @ signed, 0, atol=2e-12)
        np.testing.assert_allclose(
            (dt * (3 + 2 * t)) @ signed, 2 * (MEANS[1] - MEANS[0]), atol=2e-11
        )


def test_positive_centroid_limit_for_uniform_flux(energy, monkeypatch):
    """Test sharp odd and even centroid bounds under uniform flux."""
    import apex_width_check as audit

    monkeypatch.setattr(audit, "flux_measure", lambda geometry, t: np.ones_like(t))
    for p, target in ((1, 2 / 3), (2, (1 + 1 / np.sqrt(3)) / 2)):
        cert = audit.positive_centroid_limit(None, p)
        np.testing.assert_allclose(
            cert["max_centroid_radius"], INNER + audit.GAP * target, atol=1e-14
        )
    weights = np.array([[0.5, 0], [0.5, 0.5], [0, 0.5]])
    values = np.array([[6, 4], [7, 6], [8, 8]])
    np.testing.assert_allclose(audit.quantile_rms(weights, values), [1, 2])


def test_finite_circuit_is_balanced_and_exact_in_physical_coordinates(energy, geometry):
    """Check both lobes of the analytic FAC off quadrature nodes."""
    from closed_circuit_work import circuit_coordinates

    width = 9
    raw = np.eye(8 * width)
    h = dict(
        current_degree=7,
        current_longitude_degree=4,
        current_amplitudes=raw,
        coordinates=raw,
        lifting=np.zeros((1, len(raw))),
    )
    q, definition = circuit_coordinates(h, geometry)
    t = np.array([0.11, 0.38, 0.64, 0.79, 0.93])
    v = np.array([0.7, 1.7, 3.1, 0.8, 6.2])
    actual = source_profile("closed", INNER + (OUTER - INNER) * t, v, 7, 4) @ q
    expected = (
        t**4
        * (1 - t) ** 2
        * (t - definition["c"])
        * np.cos((v - 0.7) / 2) ** 8
        / definition["normalizer"]
    )
    np.testing.assert_allclose(actual, expected, atol=2e-13)
    np.testing.assert_allclose(definition["return_flux"], -1, atol=1e-13)


def test_projected_circuit_preserves_radial_shape_and_fejer_window(energy, geometry, tmp_path):
    """Check the retained product off-grid, including its first zero."""
    import json

    from closed_circuit_work import circuit_coordinates

    degree, m = 7, 6
    size = (degree + 1) * (2 * m + 1)
    raw = np.eye(size + 5)
    h = dict(
        current_degree=degree,
        current_longitude_degree=m,
        current_amplitudes=raw,
        coordinates=raw,
        lifting=np.zeros((1, len(raw))),
    )
    radial = np.array([-0.1, 0.3, 0.0, 0.6, 0.2, -0.4, 0.1, 0.25])
    v0 = 0.7
    path = tmp_path / "width.json"
    path.write_text(
        json.dumps(
            dict(
                history_sha256="sample",
                input_sha256={"original-reference": "verified-trial"},
                longitude=v0,
                closed_degree=degree,
                closed_longitude_order=m,
                profiles=[
                    dict(
                        profile="beta",
                        scale=1,
                        regular_polynomial=dict(radial_coefficients=radial.tolist()),
                    )
                ],
            )
        )
    )
    q, definition = circuit_coordinates(h, geometry, projection=path, history_sha256="sample")
    t = np.array([0.11, 0.89, 0.97])
    offset = np.array([0.0, 0.12, 2 * np.pi / (m + 1)])
    window = (
        (m + 1)
        / (2 * np.pi)
        * (np.sinc((m + 1) * offset / (2 * np.pi)) / np.sinc(offset / (2 * np.pi))) ** 2
    )
    expected = np.polynomial.legendre.legval(2 * t - 1, radial) * window
    actual = (
        source_profile("closed", INNER + (OUTER - INNER) * t, v0 + offset, degree, m) @ q[:size]
    )
    np.testing.assert_allclose(actual, expected, atol=3e-14)
    np.testing.assert_array_equal(q[size:], 0)
    assert definition["forward_flux"] > 0 > definition["return_flux"]
    with pytest.raises(ValueError, match="same trajectory"):
        circuit_coordinates(h, geometry, projection=path, history_sha256="different")
    repeated, _ = circuit_coordinates(
        h,
        geometry,
        projection=path,
        history_sha256="new",
        reference=("original-reference", "verified-trial"),
    )
    np.testing.assert_array_equal(q, repeated)
    with pytest.raises(ValueError, match="verified reference"):
        circuit_coordinates(
            h,
            geometry,
            projection=path,
            history_sha256="new",
            reference=("original-reference", "different-trial"),
        )


def test_poloidal_source_action_split_matches_magnetic_work(energy):
    """Verify radial kernels and both scalar boundary signs."""
    from circuit_poloidal_tail import poloidal_action
    from closed_circuit_work import magnetic_pairings
    from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M

    ell = np.array([1, 2, 2, 4, 5])
    x, w = roots_legendre(20)
    x, w = (x + 1) / 2, w / 2
    rng = np.random.default_rng(541)
    moments = np.zeros((len(x), 3, len(ell), 3))
    moments[:, 2] = (1 + 0.3 * x[:, None, None] ** 2) * rng.normal(size=(len(ell), 3))[None]
    chi, upper = rng.normal(size=(2, len(ell), 3))
    chi[:, 0] = upper[:, 0] = 0
    direct = magnetic_pairings(ell, x, w, moments, chi, upper)["poloidal_action"]
    split = poloidal_action(ell, x, w, moments[:, 2], chi[:, 1:], upper[:, 1:])
    np.testing.assert_allclose(
        split.sum(axis=(0, 1)) / (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2),
        direct,
        rtol=1e-12,
        atol=1e-13,
    )


def test_optional_nonuniform_schmidt_moments(energy, geometry):
    """Compare scalar, derivative and signed shell source measures."""
    pytest.importorskip("ducc0")
    from circuit_poloidal_tail import schmidt_moments, shell_df
    from scripts.tools.check_igrf_spectral_energy import shell_current_moments

    B = SHBasis(8, 8, min_degree=2, legendre_method="scipy")
    rng = np.random.default_rng(341)
    x = rng.normal(size=(80, 3))
    charges = rng.normal(size=(len(x), 2))
    vectors = rng.normal(size=(len(x), 3, 2))
    _, _, Y, G = spherical_arrays(x, B)
    np.testing.assert_allclose(schmidt_moments(B, x, charges, 1), Y.T @ charges, atol=2e-10)
    np.testing.assert_allclose(
        schmidt_moments(B, x, vectors, 1), np.einsum("pck,pcf->kf", G, vectors), atol=1e-9
    )
    r = (2 * INNER + OUTER) / 3
    reg = rng.normal(size=(3 * 6 + 2 * 3, 2))
    log = rng.normal(size=(3, 2))
    raw = shell_current_moments(
        geometry,
        B,
        r,
        radial_degree=1,
        longitude_degree=1,
        order=24,
        longitudes=48,
        coordinates=reg,
        closed_log_coordinates=log,
    )
    fast = shell_df(geometry, B, r, reg, log, 1, 1, 24, 48, 1)
    np.testing.assert_allclose(fast, raw[2], rtol=1e-10, atol=1e-10)


def test_every_current_poloidal_moment_and_positive_energy_factor(energy, geometry):
    """Test both angular phases and the reflected magnetic energy."""
    from closed_circuit_work import magnetic_pairings
    from poloidal_current_gram import (
        order_moments,
        radial_energy_factor,
        shell_geometry,
        source_embeddings,
    )
    from scripts.tools.check_igrf_spectral_energy import shell_current_moments

    B = SHBasis(8, 8, min_degree=2, legendre_method="scipy")
    rng = np.random.default_rng(771)
    reg = rng.normal(size=(3 * 6 + 2 * 3, 4))
    log = rng.normal(size=(3, 4))
    r = (INNER + 2 * OUTER) / 3
    ref = shell_current_moments(
        geometry,
        B,
        r,
        radial_degree=1,
        longitude_degree=1,
        order=24,
        longitudes=48,
        coordinates=reg,
        closed_log_coordinates=log,
    )[2]
    emb = source_embeddings(reg, log, 1, 1)
    rings = shell_geometry(geometry, r, 1, 1, 24, 48)
    for k in range(9):
        obs = order_moments(rings, r, 2, 8, k, 1, emb)
        for i, ell in enumerate(range(max(2, k), 9)):
            np.testing.assert_allclose(obs[i], ref[(B.n == ell) & (B.m == k)], atol=2e-10)
    x, w = roots_legendre(32)
    x, w = (x + 1) / 2, w / 2
    for ell in (1, 7, 112):
        j = (1 + x[:, None] * np.array([0.2, 0.4])) / x[:, None]
        factor = radial_energy_factor(ell, x, w) @ j
        moments = np.zeros((len(x), 3, 1, 2))
        moments[:, 2, 0] = j
        direct = magnetic_pairings(
            np.array([ell]), x, w, moments, np.zeros((1, 1)), np.zeros((1, 1))
        )
        np.testing.assert_allclose(
            (factor.T @ factor)[0, 1], direct["poloidal_action"][0], rtol=2e-9
        )


def test_current_coordinates_preserve_sources_and_use_exact_polynomial_norm(energy):
    """Coordinate norms change neither energy nor FAC profiles."""
    from energy_conditioning import current_source_factor

    rng = np.random.default_rng(12)
    degree, m = 6, 3
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    coordinates = rng.normal(size=(3 * size + 2 * width, 17))
    factor = current_source_factor(coordinates, degree, m)
    # Separate, finer nodes and full longitude evaluation use the actual
    # current functions, not the factor's separated polynomial rows.
    z, w = roots_legendre(19)
    t, phi = np.broadcast_arrays((z[:, None] + 1) / 2, 2 * np.pi * np.arange(24) / 24)
    weights = np.broadcast_to(w[:, None] / 2 * 2 * np.pi / 24, t.shape).ravel()
    t, phi = t.ravel(), phi.ravel()
    gram = np.zeros((17, 17))
    for region in range(3):
        u = INNER + t * (OUTER - INNER) if region == 0 else OUTER / (1 - t**2)
        values = source_profile(
            "closed" if region == 0 else "cap", u, phi, degree, m, cap_profile="grazing"
        )
        if region:
            # Match the t obtained from u in the physical evaluator;
            # inverting u=R/(1-t^2) loses digits near grazing.
            values *= np.sqrt(1 - OUTER / u)[:, None]
        values = values @ coordinates[region * size : (region + 1) * size]
        gram += values.T @ (weights[:, None] * values)
        amplitudes = rng.normal(size=17)
        recovered = solve_triangular(factor, factor @ amplitudes)
        np.testing.assert_allclose(values @ recovered, values @ amplitudes, atol=2e-13)
    for leg in range(2):
        values = source_profile("sheet", np.full_like(phi, OUTER), phi, degree, m)
        values = values @ coordinates[3 * size + leg * width : 3 * size + (leg + 1) * width]
        gram += values.T @ (weights[:, None] * values)
    np.testing.assert_allclose(factor.T @ factor, gram, rtol=2e-12, atol=2e-12)


def test_dynamic_weak_faraday_pairs_independent_fields_with_physical_area(energy):
    """Analytic surface Faraday fixes signs, metric and batched axes."""
    from dynamic_weak_check import electric_work, normal_rate_pairing

    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    mu, w = roots_legendre(12)
    mu, phi = np.broadcast_arrays(mu[:, None], 2 * np.pi * np.arange(24) / 24)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    points = INNER * n
    weights = np.broadcast_to(INNER**2 * w[:, None] * 2 * np.pi / 24, mu.shape).ravel()
    _, _, Y, G = spherical_arrays(points, basis)
    rng = np.random.default_rng(126)
    tests, rates = rng.normal(size=(2, len(ell), 3))
    current = np.cross(n[..., None], (G @ tests) / INNER, axis=1)
    # curl_S(n cross grad_S Y)=-l(l+1)*Y/a^2.
    electric = np.cross(n[..., None], G @ (INNER * rates / (ell * (ell + 1))[:, None]), axis=1)
    direct_flux = (Y @ tests).T @ (weights[:, None] * (Y @ rates))
    np.testing.assert_allclose(
        normal_rate_pairing(ell, tests, rates), direct_flux, rtol=2e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        electric_work(dict(weights=weights), current, electric),
        direct_flux,
        rtol=2e-13,
        atol=1e-13,
    )


def test_complete_potential_energy_does_not_complete_current_cross_terms(energy):
    """Small global energy changes do not bound individual equations."""
    from experiments.igrf.spectral_energy import magnetic_energy

    ell = np.array([1, 2, 3])
    chi, upper = np.zeros((3, 2)), np.zeros((3, 2))
    chi[2, 0] = 1
    current_normal = np.zeros((2, 3, 1))
    current_normal[0, 2, 0] = 2
    # A large unrelated current self-energy makes a global norm
    # insensitive to this off-diagonal coupling; it is not a filter.
    current_energy = np.array([[1e10]])
    full = magnetic_energy(ell, chi, upper, current_normal, current_energy)
    lower_free = np.diag([INNER * 4 * np.pi * 3 * 4 / 7**2, 0])
    cut = magnetic_energy(
        ell[:2],
        chi[:2],
        upper[:2],
        current_normal[:, :2],
        current_energy,
        lower_free_space_gram=lower_free,
    )
    flux_pairing = INNER**2 * 4 * np.pi / 7 * 2
    np.testing.assert_allclose(full[0, 1], -flux_pairing, atol=2e-15)
    assert cut[0, 1] == 0
    assert np.linalg.norm(full - cut) / np.linalg.norm(full) < 1e-8
    assert abs(cut[0, 1] + flux_pairing) > 1


@pytest.mark.parametrize("radius", [0.8, 2.3])
@pytest.mark.parametrize("angle", [0.2, 0.8, 1.8])
@pytest.mark.parametrize("pole", [-1, 1])
def test_direct_potential_flux_matches_analytic_point_source_cap(energy, radius, angle, pole):
    """Check sources inside/outside without removing singularities."""
    from dynamic_potential_flux import potential_flux_edges

    phi = 2 * np.pi * np.arange(32) / 32
    points = radius * np.column_stack(
        (
            np.sin(angle) * np.cos(phi),
            np.sin(angle) * np.sin(phi),
            np.full_like(phi, np.cos(angle)),
        )
    )
    tangent = (
        radius
        * np.sin(angle)
        * 2
        * np.pi
        / len(phi)
        * np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    )
    charges = np.array([[1.0, -0.3]])
    result = potential_flux_edges(
        points, tangent, np.array([[0.0, 0.0, pole * radius]]), charges, radius=radius
    ).sum(axis=0)
    # Br=-[1/(2 sin(theta/2))-1]/(4*pi*a). Integrate the
    # ordinary surface field over the cap, independently of T.
    s = np.sin(angle / 2)
    c = np.cos(angle / 2)
    expected = radius * (-(s - s * s) if pole == 1 else c - c * c) * charges[0]
    np.testing.assert_allclose(result, expected, rtol=3e-14, atol=1e-15)
    reverse = potential_flux_edges(
        points, -tangent, np.array([[0.0, 0.0, pole * radius]]), charges, radius=radius
    ).sum(axis=0)
    np.testing.assert_allclose(reverse, -expected, rtol=3e-14, atol=1e-15)


def test_exterior_potential_loop_matches_curved_surface_flux(energy):
    """Two radial and two transverse arcs test both Br and tangent B."""
    from closed_ribbon_observer import lower_source_flux
    from scripts.tools.check_igrf_boundary_field import sheet_potential_kernel

    theta = 0.81
    radial = INNER * np.array([1.04, 1.38])
    azimuth = np.array([0.23, 1.24])
    z, w = roots_legendre(16)
    r, phi = [(a + b + (b - a) * z) / 2 for a, b in (radial, azimuth)]
    dr, dphi = [float(np.diff(pair).item()) * w / 2 for pair in (radial, azimuth)]

    def frame(p):
        n = np.stack(
            (np.sin(theta) * np.cos(p), np.sin(theta) * np.sin(p), np.full_like(p, np.cos(theta))),
            axis=-1,
        )
        tangent = np.sin(theta) * np.stack((-np.sin(p), np.cos(p), np.zeros_like(p)), axis=-1)
        return n, tangent

    n, t = frame(phi)
    points, dl = [], []
    for radius, sign in zip(radial, (-1, 1), strict=True):
        points.extend(radius * n)
        dl.extend(sign * radius * t * dphi[:, None])
    for p, sign in zip(azimuth, (1, -1), strict=True):
        direction, _ = frame(p)
        points.extend(r[:, None] * direction)
        dl.extend(sign * dr[:, None] * direction)
    sources = INNER * np.array([[0.6, 0, 0.8], [0, -1, 0]])
    charges = np.array([[0.7, -0.3], [0.2, 1.1]])
    interior = (r[:, None, None] * n).reshape(-1, 3)
    area = ((dr * r)[:, None, None] * (np.cross(n, t) * dphi[:, None])).reshape(-1, 3)
    B = sheet_potential_kernel(interior, sources)[..., :3]
    expected = np.einsum("pc,psc,sf->f", area, B, charges)
    np.testing.assert_allclose(
        lower_source_flux(np.array(points), np.array(dl), sources, charges, INNER),
        expected,
        rtol=2e-12,
    )


def test_exterior_loop_reduces_to_lower_spherical_perimeter(energy):
    """Recover the independent spherical surface kernel."""
    from closed_ribbon_observer import lower_source_flux
    from dynamic_potential_flux import potential_flux_edges

    rng = np.random.default_rng(291)
    points, sources = (rng.normal(size=(count, 3)) for count in (11, 14))
    points *= INNER / np.linalg.norm(points, axis=1)[:, None]
    sources *= INNER / np.linalg.norm(sources, axis=1)[:, None]
    dl = np.cross(points, rng.normal(size=points.shape))
    q = rng.normal(size=(len(sources), 2))
    expected = potential_flux_edges(points, dl, sources, q, radius=INNER).sum(axis=0)
    np.testing.assert_allclose(
        lower_source_flux(points, dl, sources, q, INNER), expected, atol=1e-14
    )


@pytest.mark.parametrize("samples", [31, 32])
@pytest.mark.parametrize("height", [0.0, 0.04])
def test_relative_curve_flux_resolves_footprint_cusp(energy, samples, height):
    """An exact circular source tests the cusp and Fourier weights."""
    from closed_ribbon_observer import lower_curve_flux, lower_source_flux
    from scipy.integrate import quad_vec

    theta, longitude = 0.83, 0.47

    def curve(v):
        return INNER * np.stack(
            (np.sin(theta) * np.cos(v), np.sin(theta) * np.sin(v), np.full_like(v, np.cos(theta))),
            axis=-1,
        )

    def density(v):
        return np.stack((1 + np.sin(3 * v), np.cos(2 * v)), axis=-1)

    points = (1 + height) * curve(np.array([longitude]))
    dl = np.array(
        [[np.cos(theta) * np.cos(longitude), np.cos(theta) * np.sin(longitude), -np.sin(theta)]]
    )

    def integrand(delta):
        v = np.array([longitude + delta])
        return lower_source_flux(points, dl, curve(v), density(v), INNER)

    expected, error = quad_vec(integrand, -np.pi, np.pi, points=[0], epsabs=1e-12, epsrel=1e-12)
    assert error < 1e-11
    v = np.arange(samples) * 2 * np.pi / samples
    actual = lower_curve_flux(
        points,
        dl,
        curve(v)[None],
        (density(v) * 2 * np.pi / samples)[None],
        INNER,
        longitude,
        order=96,
    )
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-10)


@pytest.mark.parametrize("degree", [1, 3])
def test_poloidal_source_pairing_is_the_loaded_magnetic_energy(energy, degree):
    """Two concentric harmonic sheets verify free and upper-image work.

    With B_t=0 at the upper sphere, integral B1.B2 dV equals
    integral J1.A2 dV, including the lower ball. This independent
    sheet calculation checks reciprocity and each analytic coefficient.
    It is not a convergence test for singular IGRF volume sources.
    """
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule
    from scripts.tools.check_igrf_source_solve import spherical_arrays

    mu, w = roots_legendre(40)
    v = np.arange(80) * 2 * np.pi / 80
    mu, v = np.broadcast_arrays(mu[:, None], v)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(v), np.sqrt(1 - mu**2) * np.sin(v), mu), axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(w, 80) * 2 * np.pi / 80
    basis = SHBasis(degree, degree, min_degree=degree, legendre_method="scipy")
    G = spherical_arrays(n, basis)[3][..., 0]
    sheet = np.cross(n, G) * weights[:, None]
    r, s = 1.1, 1.4
    results = []
    for target, source in ((r, s), (s, r)):
        result = np.zeros(2)
        for x, dl in zip(target * n, target * sheet, strict=True):
            result += poloidal_kernel(x, dl, source * n, source * sheet, unit_rule(16)).sum(axis=0)
        results.append(result)
    norm = 4 * np.pi / (2 * degree + 1)
    expected = (
        norm
        / (2 * degree + 1)
        * np.array(
            [
                degree * (degree + 1) * r ** (degree + 1) / s**degree,
                degree**2 * (r * s) ** (degree + 1) / OUTER ** (2 * degree + 1),
            ]
        )
    )
    np.testing.assert_allclose(results, np.broadcast_to(expected, (2, 2)), rtol=2e-8, atol=2e-10)


def test_poloidal_current_kernel_is_reciprocal_without_symmetrizing(energy):
    """Free and image kernels exchange both current elements."""
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule

    rng = np.random.default_rng(437)
    positions = rng.normal(size=(2, 12, 3))
    positions *= rng.uniform(INNER, OUTER, (2, 12, 1)) / np.linalg.norm(
        positions, axis=-1, keepdims=True
    )
    currents = rng.normal(size=positions.shape)
    for (x, y), (Jx, Jy) in zip(
        positions.transpose(1, 0, 2), currents.transpose(1, 0, 2), strict=True
    ):
        forward = poloidal_kernel(x, Jx, y[None], Jy[None], unit_rule(24))
        reverse = poloidal_kernel(y, Jy, x[None], Jx[None], unit_rule(24))
        np.testing.assert_allclose(forward, reverse, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("on_boundary", [False, True])
@pytest.mark.parametrize("panels", [1, 3])
def test_source_cell_rule_covers_the_diagonal_without_removing_volume(
    energy, dimension, on_boundary, panels
):
    """Partitioned coordinates retain area/volume and first moments."""
    from poloidal_source_integral import source_cell_rule

    bounds = np.array([[-0.7, 1.3], [0.2, 0.9], [-0.4, 0.8]])[:dimension]
    centre = bounds[:, 0] if on_boundary else bounds.mean(axis=1)
    moments = np.zeros(dimension + 1)
    for x, w in source_cell_rule(bounds, centre, 4, [panels] * dimension):
        assert np.all(np.linalg.norm(x - centre, axis=1) > 0)
        assert np.all(w > 0)
        moments += np.r_[w.sum(), w @ x]
    volume = np.prod(np.diff(bounds, axis=1))
    np.testing.assert_allclose(moments, volume * np.r_[1, bounds.mean(axis=1)], atol=2e-15)


def test_source_cell_rule_integrates_a_true_inverse_distance_singularity(energy):
    """The square's exact integral is 8*asinh(1), without a core."""
    from poloidal_source_integral import source_cell_rule

    integral = sum(
        w @ (1 / np.linalg.norm(x, axis=1))
        for x, w in source_cell_rule([[-1, 1], [-1, 1]], [0, 0], 16)
    )
    np.testing.assert_allclose(integral, 8 * np.arcsinh(1), atol=2e-14)


@pytest.mark.parametrize("region", ["closed", "cap", "sheet"])
def test_current_cells_preserve_source_measure_and_split_radial_kink(energy, region):
    """The split preserves the source domain and crosses no r=s kink."""
    from poloidal_source_integral import current_cells
    from scripts.tools.check_igrf_tube_field import tube_radius

    label = [1.13, 0.73, 0.42]
    radius = tube_radius("closed", label[0], label[2])[0]
    moments = np.zeros(2)
    for labels, weights in current_cells(region, label, 16, 1):
        a, v, f = labels.T
        assert np.all(weights > 0)
        assert np.all((f > 0) & (f < 1))
        assert np.all((v > label[1] - np.pi) & (v < label[1] + np.pi))
        r = tube_radius("closed" if region == "closed" else "cap", a, f)[0]
        assert np.all(r < radius) or np.all(r > radius)
        moments += [weights.sum(), weights @ f]
    expected = 2 * np.pi if region == "sheet" else np.pi**2
    np.testing.assert_allclose(moments, expected * np.array([1, 0.5]), rtol=2e-8)


def test_poloidal_kernel_radial_jump_is_not_a_point_singularity(energy):
    """Differentiate its exact one-sided radial kernels at r=s.

    With h=1-m.n, A=(m cross J).(dl cross n) and
    B=-((m-n).(dl cross n))*((m-n).(m cross J)), the jump is
    (A/h+B/h**2)/(4*pi*s**2). The upper image is smooth.
    """
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule

    n, m = np.array([0.0, 0.0, 1.0]), np.array([0.8, 0.0, 0.6])
    J = dl = np.array([0.0, 1.0, 0.0])
    s, step = 1.24, 1e-4
    values = np.array(
        [
            poloidal_kernel((s + i * step) * n, dl, (s * m)[None], J[None], unit_rule(24))[0]
            for i in (-2, -1, 0, 1, 2)
        ]
    )
    left = (3 * values[2] - 4 * values[1] + values[0]) / (2 * step)
    right = (-3 * values[2] + 4 * values[3] - values[4]) / (2 * step)
    w, conormal, delta = np.cross(m, J), np.cross(dl, n), m - n
    h = 1 - m @ n
    jump = (w @ conormal / h - (delta @ conormal) * (delta @ w) / h**2) / (4 * np.pi * s**2)
    assert abs(jump) > 0.1
    np.testing.assert_allclose(right - left, [jump, 0], atol=2e-8)


def test_integrated_current_elements_match_force_free_volume_measure(energy, geometry):
    """For alpha=1, dx/df*dI equals B0*dV on both dipole legs."""
    from poloidal_source_integral import current_elements
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    labels = np.array([[0.4, 0.3, 0.2], [0.9, 1.7, 0.6], [1.3, 4.2, 0.4]])
    regular = np.zeros((5, 1))
    regular[0] = 1
    points, tangents, flux = current_elements(
        geometry, "closed", labels, regular, np.zeros((1, 1)), 0, 0
    )
    _, jac = tube_jacobian(geometry["closed"], labels)
    volume = abs(np.linalg.det(jac.transpose(0, 2, 1, 3)))
    expected = dipole(points.reshape(-1, 3))[0].reshape(points.shape) * volume[..., None]
    np.testing.assert_allclose(tangents * flux[..., 0, None], expected, rtol=3e-6, atol=2e-9)


@pytest.mark.parametrize("leg", [0, 1])
def test_current_cell_pairing_matches_split_path_in_si_units(energy, geometry, leg):
    """Nonuniform FAC, logs and sheets retain signs and SI units."""
    from poloidal_ribbon_flux import poloidal_path_flux
    from poloidal_source_integral import closed_point_pairing
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    label = [1.13, 0.73, 0.42]
    labels = np.array([label])
    points, jacobian = tube_jacobian(geometry["closed"], labels)
    dl = np.zeros_like(points)
    dl[:, leg] = jacobian[:, 2, leg]
    rng = np.random.default_rng(731)
    regular, log = rng.normal(size=(24, 2)) * 1e-9, rng.normal(size=(3, 2)) * 1e-9
    reference = poloidal_path_flux(
        geometry,
        label[1],
        points.transpose(1, 0, 2),
        dl.transpose(1, 0, 2),
        labels,
        regular,
        log,
        1,
        1,
        (32, 40, 64, 24),
    ).sum(axis=0)
    errors = []
    for order in (8, 16):
        value = closed_point_pairing(
            geometry, label, leg, regular, log, 1, 1, order=order, image_order=24, panels=2
        )
        errors.append(np.linalg.norm(value - reference))
    assert errors[-1] < errors[0] / 100
    assert errors[-1] / np.linalg.norm(reference) < 3e-7
    np.testing.assert_allclose(value, reference, rtol=0, atol=2e-8)


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_contracted_current_elements_match_full_basis(energy, geometry, region):
    """Early Legendre contraction preserves every current field."""
    from poloidal_source_integral import current_elements
    from scripts.tools.check_igrf_boundary_field import current_flux_density

    degree, m = 12, 4
    size = (degree + 1) * (2 * m + 1)
    rng = np.random.default_rng(539)
    labels = rng.uniform(size=(39, 3)) * [np.pi / 2, 2 * np.pi, 1]
    regular = rng.normal(size=(3 * size + 2 * (2 * m + 1), 3))
    log = rng.normal(size=(2 * m + 1, 3))
    _, _, actual = current_elements(geometry, region, labels, regular, log, degree, m)
    profiles = current_flux_density(
        geometry[region]["boundaries"][INNER],
        labels[:, 0],
        labels[:, 1],
        radial_degree=degree,
        longitude_degree=m,
        cap_profile="grazing",
    )
    if region == "closed":
        logarithm = current_flux_density(
            geometry[region]["boundaries"][INNER],
            labels[:, 0],
            labels[:, 1],
            radial_degree=0,
            longitude_degree=m,
            cap_profile="grazing",
            closed_profile="logarithmic",
        )
        expected = np.repeat((profiles @ regular[:size] + logarithm @ log)[:, None], 2, axis=1)
    else:
        expected = np.einsum(
            "pm,lmk->plk", profiles, regular[size : 3 * size].reshape(2, size, -1)
        )
    np.testing.assert_allclose(actual, expected * np.array([-1, 1])[None, :, None], atol=2e-13)


@pytest.mark.parametrize("volume", [False, True])
def test_coincident_poloidal_source_cells_recover_exact_dipole_potential(energy, volume):
    """A rotating sheet or finite volume has known free/image fields.

    The observer is INSIDE the source support, not on a separated
    concentric shell. Refinement integrates the self contribution;
    no point is displaced and no finite-volume cell is omitted.
    """
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule
    from poloidal_source_integral import source_cell_rule

    radius, theta, phi = 1.24, 0.91, 0.63
    n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    axis, dl = np.array([0.3, -0.4, 0.7]), np.array([0.19, 0.25, -0.31])
    lower, upper = INNER + 0.02, OUTER - 0.02
    bounds = [(0, np.pi), (phi - np.pi, phi + np.pi)]
    centre = [theta, phi]
    if volume:
        bounds.append((lower, upper))
        centre.append(radius)
        expected = np.array(
            [
                ((radius**4 - lower**4) / (4 * radius**2) + radius * (upper - radius)) / 3,
                radius * (upper**4 - lower**4) / (24 * OUTER**3),
            ]
        )
    else:
        expected = np.array([radius / 3, radius**4 / (6 * OUTER**3)])
    expected *= np.cross(axis, n) @ dl
    errors = []
    for order in (8, 16, 24):
        result = np.zeros(2)
        for labels, weights in source_cell_rule(bounds, centre, order):
            t, v = labels[:, :2].T
            r = labels[:, 2] if volume else radius
            m = np.column_stack((np.sin(t) * np.cos(v), np.sin(t) * np.sin(v), np.cos(t)))
            sources = np.asarray(r)[..., None] * m
            current = np.cross(axis, m) * (r**2 * np.sin(t))[:, None]
            result += weights @ poloidal_kernel(radius * n, dl, sources, current, unit_rule(24))
        errors.append(np.max(abs(result - expected)))
    assert errors[-1] < errors[0] / 100
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-10)


def test_closed_ribbon_loop_and_band_components_match_field_flux(energy, geometry):
    """Stokes fixes orientation; split terms must add to total B."""
    from closed_ribbon_band import flux_by_harmonic
    from closed_ribbon_observer import CLOSED_APEX_BOUNDS, ribbon_loop
    from dynamic_ribbon_checks import coordinate_tangent, magnetic_flux_rate, ribbon_surface
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    ends, x, dl, labels = ribbon_loop(geometry, 0.71, (np.array([0.5]),) * 2, 12, with_labels=True)
    traced, _ = tube_jacobian(geometry["closed"], labels)
    np.testing.assert_allclose(x.reshape(2, -1, 3), traced.transpose(1, 0, 2), atol=2e-15)
    b = np.array([0.2, -0.7, 0.5])
    circulation = 0.5 * np.sum(np.cross(b, x) * dl)
    edges = np.r_[CLOSED_APEX_BOUNDS[0], np.mean(CLOSED_APEX_BOUNDS), CLOSED_APEX_BOUNDS[1]]
    joined = 0.0
    for segment in zip(edges[:-1], edges[1:], strict=True):
        _, px, pd = ribbon_loop(geometry, 0.71, (np.array([0.5]),) * 2, 24, apex_bounds=segment)
        joined += 0.5 * np.sum(np.cross(b, px) * pd)
    np.testing.assert_allclose(joined, circulation, atol=1e-10)
    area_flux = 0.0
    basis = SHBasis(3, 3, min_degree=2, legendre_method="scipy")
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(120)
    chi, upper = rng.normal(size=(2, len(ell), 1))
    current = dict(
        basis=basis,
        coefficients=rng.normal(size=(3, 3, len(ell), 1)),
        source="independent-segments",
        current_field="free",
    )
    for leg, (table, tangent) in enumerate(ends):
        points, area = ribbon_surface(
            geometry["closed"], table["labels"], coordinate_tangent(table, tangent), leg, order=12
        )
        area_flux += (-1, 1)[leg] * np.sum(area * b)
        components = flux_by_harmonic(points, area, current, chi, upper, 16)
        total = magnetic_flux_rate(points, area, current, chi, upper, green_order=16)
        np.testing.assert_allclose(components.sum(), total[0], atol=5e-14)
    np.testing.assert_allclose(circulation, area_flux, atol=1e-12)


def test_manufactured_ideal_loop_bundle_preserves_its_return(energy, geometry):
    """An analytic one-form tests orientation and signed averaging."""
    from closed_ribbon_observer import CLOSED_APEX_BOUNDS, ribbon_loop
    from dynamic_ribbon_checks import coordinate_tangent
    from ribbon_width_check import MAGNETIC_TERMS, bundle_work

    # E = sign(leg) f (1+v²) da, with f=0 at the shared apex.
    # The field-line sides have zero voltage. Integrate -dE over
    # each leg analytically; integrate E on its actual footprint.
    angle = np.arcsin(np.sqrt((CLOSED_APEX_BOUNDS - INNER) / (OUTER - INNER)))
    delta = angle[1] - angle[0]
    rows = []
    for v in np.linspace(-0.4, 0.4, 9):
        ends, _, _ = ribbon_loop(geometry, v, (np.array([]),) * 2, 24)
        start, end = [
            sign * (1 + v**2) * coordinate_tangent(t, dl)[:, 0].sum()
            for sign, (t, dl) in zip((-1, 1), ends, strict=True)
        ]
        flux = -2 * delta * (1 + v**2)
        np.testing.assert_allclose(end - start + flux, 0, atol=3e-13)
        # Add a known odd magnetic error: the bundle will cancel it
        # exactly, but the individual physical loops will not.
        parts = dict.fromkeys(MAGNETIC_TERMS, 0.0)
        parts["toroidal_V"] = flux + v
        rows.append(
            dict(
                longitude=v,
                start_V=start,
                end_V=end,
                **parts,
                initial_voltage_difference_V=0.0,
                footprint_transverse_km_per_rad=[1.0, 2.0],
                defect_V=end - start + flux + v,
            )
        )
    obs = bundle_work(rows, 0, 0.8, 0.1)
    np.testing.assert_allclose(obs["voltage_V"], 2 * delta * (1 + 0.4**2 / 3), atol=3e-13)
    np.testing.assert_allclose(obs["bundle_defect_V"], 0, atol=3e-13)
    np.testing.assert_allclose(obs["single_loop_rms_V"], 0.4 / np.sqrt(3), atol=3e-13)
    np.testing.assert_allclose(obs["footprint_transverse_width_km"], [0.8, 1.6])
    with pytest.raises(ValueError, match="exactly one"):
        bundle_work(rows[:-1], 0, 0.8, 0.1)


def test_toroidal_stokes_ribbon_recovers_dipole_fac(energy, geometry):
    """For j=B_dipole, integrate its known azimuthal B independently."""
    from closed_ribbon_observer import ribbon_loop
    from dynamic_ribbon_checks import coordinate_tangent, ribbon_surface
    from toroidal_ribbon_flux import current_ribbon

    # On a cap (P0+P1)/(2*t)=1. The two ends carry the same alpha.
    amplitudes = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0])[:, None]
    flux = current_ribbon(
        geometry, 0.7, amplitudes, None, 1, 0, path_order=16, source_order=16, longitude_order=32
    )
    ends, _, _ = ribbon_loop(geometry, 0.7, (np.array([]),) * 2, 16)
    expected = 0.0
    for leg, (table, dl) in enumerate(ends):
        x, area = ribbon_surface(
            geometry["closed"], table["labels"], coordinate_tangent(table, dl), leg, order=16
        )
        r = np.linalg.norm(x, axis=1)
        b = np.cross([0.0, 0.0, 1.0], x) / r[:, None] ** 3
        expected += (-1, 1)[leg] * np.sum(b * area)
    np.testing.assert_allclose(flux.sum(), expected, rtol=2e-5)
    np.testing.assert_array_equal(flux[2], 0)


def test_shell_poisson_mutual_energy_of_dipole_fac(energy, geometry):
    """For dipole FAC the toroidal field is sin(theta)/r²."""
    from circuit_toroidal_work import shell_poisson_pairing
    from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
    from toroidal_current_gram import shell_gram

    profile = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0])
    amp = profile[:, None] * np.array([1.0, 1.0, -0.3])
    energy_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    expected = (8 * np.pi / 3) * (1 / INNER - 1 / OUTER) * np.array([1.0, -0.3])
    errors = []
    for intervals in (10, 24):
        parts = shell_poisson_pairing(
            geometry, amp, np.zeros((1, 3)), 1, 0, 16, intervals, 2, 12, 6
        )
        errors.append(np.max(np.abs(parts.sum(axis=0) / (energy_unit * expected) - 1)))
        np.testing.assert_array_equal(parts[2], 0)
    assert errors[1] < errors[0] / 8
    assert errors[1] < 1e-5
    r = (INNER + OUTER) / 2
    oriented = np.array([1, 1, -0.3])
    gram = shell_gram(geometry, r, amp, np.zeros((1, 3)), 1, 0, 24, 2, 12, 6)
    np.testing.assert_allclose(
        gram, (8 * np.pi / (3 * r * r)) * np.outer(oriented, oriented), rtol=1e-5
    )
    np.testing.assert_array_equal(gram, gram.T)


def test_toroidal_current_gram_of_two_latitude_sheets(energy, geometry):
    """An axisymmetric pair has B_phi proportional to 1/sin(theta)."""
    from circuit_toroidal_work import sheet_current_curves
    from toroidal_current_gram import shell_gram

    r = (INNER + OUTER) / 2
    v = 2 * np.pi * np.arange(24) / 24
    # Only the two separating sheets carry current. Between them the
    # enclosed poleward current is I; outside them it is zero.
    reg = np.r_[np.zeros(3), 1.0, 1.0][:, None] * np.array([1.0, -0.4])
    n, _, js = sheet_current_curves(
        geometry["cap"], r, v, reg[-2:].reshape(2, 1, -1), longitude_degree=0
    )
    theta = np.sort(np.arccos(n[:, 0, 2]))
    current = 2 * np.pi * js[0].mean(axis=0)
    np.testing.assert_allclose(js.sum(axis=0), 0, atol=1e-12)
    expected = np.outer(current, current) * np.diff(np.log(np.tan(theta / 2)))[0] / (2 * np.pi)
    gram = shell_gram(geometry, r, reg, np.zeros((1, 2)), 0, 0, 28, 2, 24, 8)
    np.testing.assert_allclose(gram, expected, rtol=2e-6)


def test_poloidal_flux_of_rotating_shell_and_fixed_upper_trace(energy):
    """A sin(theta) azimuthal sheet has a pure dipole magnetic field."""
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule
    from return_normal_flux import normal_primitive

    s = (INNER + OUTER) / 2
    z, wz = roots_legendre(64)
    phi = 2 * np.pi * np.arange(128) / 128
    z, phi = np.broadcast_arrays(z[:, None], phi)
    m = np.stack((np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z), axis=-1)
    axis = np.array([0.3, -0.4, 0.7])
    J = np.cross(axis, m) * s**2
    n = np.array([0.36, -0.48, 0.8])
    dl = np.array([0.19, 0.25, -0.31])
    # The regular interior field is uniform. Its coexact A on the
    # sphere is (B cross x)/2, even for an open tangent element.
    surface = normal_primitive(INNER * n, dl, s * m, J, unit_rule(16))
    normal_flux = np.einsum("zvc,z->c", surface, wz) * (2 * np.pi / 128)
    np.testing.assert_allclose(normal_flux, INNER * (np.cross(axis, n) @ dl) / 3, atol=4e-10)
    for r in (0.81 * s, 1.18 * s):
        # Uniform interior B and exterior dipole B. At R the free
        # tangential field is cancelled by a regular l=1 potential.
        kernels = poloidal_kernel(r * n, dl, s * m, J, unit_rule(16))
        flux = np.einsum("zvc,z->c", kernels, wz) * (2 * np.pi / 128)
        expected = (
            (np.cross(axis, n) @ dl)
            / 3
            * np.array([min(r, s**3 / r**2), r * s**3 / (2 * OUTER**3)])
        )
        np.testing.assert_allclose(flux, expected, rtol=1e-8, atol=4e-10)
        radial = poloidal_kernel(r * n, dl, s * m, m, unit_rule(8))
        np.testing.assert_allclose(radial, 0, atol=2e-15)


def test_poloidal_kernel_matches_independent_legendre_series(energy):
    """Check both r<s and r>s kernels for an oblique current element."""
    from numpy.polynomial.legendre import legder, legval
    from poloidal_ribbon_flux import poloidal_kernel, unit_rule

    n = np.array([0.36, -0.48, 0.8])
    m = np.array([0.0, 0.8, 0.6])
    J = np.array([0.4, 0.2, -0.3])
    dl = np.array([-0.2, 0.5, 0.13])
    w = np.cross(m, J)
    xdl = np.cross(dl, n)
    ell = np.arange(1, 241)
    for r, s in ((1.1, 1.38), (1.4, 1.13)):

        def component(coeff):
            p = legder(np.r_[0, coeff / (ell * (ell + 1))])
            return -(
                legval(n @ m, p) * (xdl @ w) + legval(n @ m, legder(p)) * (xdl @ m) * (n @ w)
            ) / (4 * np.pi)

        expected = [
            component((min(r, s) / max(r, s)) ** ell / max(r, s)),
            component((r * s / OUTER**2) ** ell / OUTER * ell / (ell + 1)),
        ]
        actual = poloidal_kernel(r * n, dl, s * m, J, unit_rule(16))
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_current_coordinate_change_preserves_both_cross_directions(energy):
    """Retain potential/current pairings and nonsymmetric Hall work."""
    from energy_conditioning import change_current_coordinates

    rng = np.random.default_rng(41)
    form = rng.normal(size=(9, 9))
    original = form.copy()
    factor = np.array([[2.0, -1.0, 0.4], [0, 0.3, 0.1], [0, 0, 4.0]])
    transform = np.eye(9)
    transform[3:6, 3:6] = np.linalg.inv(factor)
    actual = change_current_coordinates(form, factor, 3)
    np.testing.assert_allclose(actual, transform.T @ form @ transform, atol=1e-14)
    np.testing.assert_array_equal(form, original)
    state, test = rng.normal(size=(2, 9))
    np.testing.assert_allclose(
        test @ actual @ state, (transform @ test) @ form @ (transform @ state)
    )


@pytest.mark.parametrize("spread", [1.0, 1000.0])
def test_current_coordinates_preserve_loaded_steady_and_dynamic_fields(energy, spread):
    """An invertible rebase preserves forcing, Hall work and rates.

    Construct a passive Hall-coupled problem in well-scaled physical
    coordinates. Mix and rescale only the three regular-current axes,
    leaving potential and logarithmic-current axes in place. Recover
    the known fields and rates without filtering or changing a load.
    """
    from energy_conditioning import change_current_coordinates

    rng = np.random.default_rng(108)
    size, current = 8, slice(3, 6)
    L, P, Q = rng.normal(size=(3, size, size))
    H = L.T @ L + np.eye(size)
    D = P.T @ P + np.eye(size) + 2 * (Q - Q.T)
    equilibrium, state = rng.normal(size=(2, size))
    forcing = -D @ equilibrium
    exact_rate = np.linalg.solve(H, -D @ state - forcing)
    # y = C*x is the full change from raw to physical coordinates.
    factor = np.diag([1 / spread, 1, spread]) @ np.array([[1, 0.2, -0.1], [0, 1, 0.4], [0, 0, 1]])
    C = np.eye(size)
    C[current, current] = factor
    raw_H, raw_D, raw_f = C.T @ H @ C, C.T @ D @ C, C.T @ forcing
    new_H = change_current_coordinates(raw_H, factor, current.start)
    new_D = change_current_coordinates(raw_D, factor, current.start)
    new_f = raw_f.copy()
    new_f[current] = solve_triangular(factor.T, new_f[current], lower=True)
    np.testing.assert_allclose(new_H, H, atol=1e-13)
    np.testing.assert_allclose(new_D, D, atol=1e-13)
    np.testing.assert_allclose(new_f, forcing, atol=1e-13)
    assert np.linalg.norm(new_D - new_D.T) > 1
    # Diagonal equilibration changes both test and state axes too.
    scale = np.sqrt(np.diag(new_D))
    solved = np.linalg.solve(new_D / scale[:, None] / scale[None, :], -new_f / scale) / scale
    rate = np.linalg.solve(new_H, -new_D @ state - new_f)
    raw_equilibrium, raw_state, raw_rate = solved.copy(), state.copy(), rate.copy()
    for vector in (raw_equilibrium, raw_state, raw_rate):
        vector[current] = solve_triangular(factor, vector[current])
    # Independent observation rows mix every potential and current.
    observations = rng.normal(size=(13, size))
    raw_observations = observations @ C
    np.testing.assert_allclose(
        raw_observations @ raw_equilibrium, observations @ equilibrium, atol=2e-13
    )
    np.testing.assert_allclose(raw_observations @ raw_rate, observations @ exact_rate, atol=2e-13)
    np.testing.assert_allclose(raw_state @ raw_H @ raw_state, state @ H @ state, atol=2e-13)
    # Energy derivative plus boundary work and drive is unchanged.
    np.testing.assert_allclose(
        raw_state @ raw_H @ raw_rate,
        -raw_state @ raw_D @ raw_state - raw_state @ raw_f,
        atol=2e-13,
    )


def test_energy_uncertainty_distinguishes_quadratic_form_and_raw_reciprocity(energy):
    """Skew error vanishes on one state, not between state and rate."""
    from energy_conditioning import energy_direction_metrics

    form = np.array([[2.0, 0.2], [-0.2, 8.0]])
    original = form.copy()
    difference = np.array([[0.4, 0.0], [0.0, -0.8]])
    result, directions = energy_direction_metrics(form, [difference])
    np.testing.assert_allclose(
        result["refinement_differences"][0]["symmetric_energy_quotient_range"], [-0.1, 0.2]
    )
    assert result["energy_scaled_skew_frobenius_bound"] == pytest.approx(np.sqrt(2) * 0.05)
    assert result["unresolved_coordinates"] == 0
    np.testing.assert_array_equal(form, original)
    probes = directions[0]
    np.testing.assert_allclose(probes.T @ ((form + form.T) / 2) @ probes, np.eye(2))
    np.testing.assert_allclose(probes.T @ difference @ probes, np.diag([-0.1, 0.2]))


def test_energy_balance_does_not_hide_antisymmetric_integration_error(energy):
    """An exact weak solve need not balance its quadratic energy."""
    from energy_conditioning import trajectory_energy_balance
    from scipy.integrate import solve_ivp
    from scripts.tools.check_igrf_loaded import drive_amplitude, trajectory

    H = np.array([[2.0, 0.4], [-0.4, 3.0]])
    D = np.array([[1.0, 0.7], [-0.7, 2.0]])
    f = np.array([0.3, -0.8])
    state, drive = np.array([[1.0, -0.3], [-0.4, 0.8]]), np.array([1.0, 1.2])
    rate = np.linalg.solve(H, -(state @ D.T + drive[:, None] * f).T).T
    original = H.copy()
    result = trajectory_energy_balance(H, D, f, state, rate, drive)
    np.testing.assert_allclose(result["raw_weak_residual_norm"], 0, atol=5e-16)
    assert np.max(result["relative_defect"]) > 0.01
    # Independent centered derivative of the actual quadratic energy.
    dt = 1e-3

    def quadratic(x):
        return np.einsum("ti,ij,tj->t", x, H, x) / 2

    derivative = (quadratic(state + dt * rate) - quadratic(state - dt * rate)) / (2 * dt)
    np.testing.assert_allclose(result["energy_rate"], derivative, atol=2e-13)
    np.testing.assert_allclose(
        result["defect"],
        result["raw_weak_power"] - result["antisymmetric_rate_contribution"],
        atol=5e-16,
    )
    np.testing.assert_array_equal(H, original)
    zero = trajectory_energy_balance(H, D, f, np.zeros_like(state), np.zeros_like(rate), [0, 0])
    np.testing.assert_array_equal(zero["relative_defect"], 0)
    np.testing.assert_array_equal(zero["relative_weak_residual"], 0)
    # A symmetric coordinate METRIC is not a replacement of the raw
    # ODE mass. Keep H in the solve and use its quadratic form only
    # for the invertible energy-coordinate transform.
    rhs = np.linalg.solve(H, -np.column_stack((D, f)))
    times = np.array([0.0, 1.0, 10.0, 20.0])
    states, rates = trajectory(dict(H=(H + H.T) / 2, A=rhs[:, :-1], forcing=rhs[:, -1]), times)
    independent = solve_ivp(
        lambda t, x: np.linalg.solve(H, -D @ x - f * drive_amplitude(t)),
        (times[0], times[-1]),
        np.linalg.solve(D, -f),
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    assert independent.success
    np.testing.assert_allclose(states, independent.y.T, atol=3e-13)
    balance = trajectory_energy_balance(H, D, f, states, rates, drive_amplitude(times))
    assert np.max(balance["relative_weak_residual"]) < 5e-16
    assert np.max(balance["relative_defect"]) > 1e-4


@pytest.mark.parametrize("times", [[0, 1, 5, 20], [0, 0.1, 1.2, 4.7]])
def test_dynamic_history_keeps_raw_mass_and_prescribed_initial_state(energy, times):
    """An adaptive solve independently checks Hall work and timing."""
    from dynamic_history import evolve
    from scipy.integrate import solve_ivp
    from scripts.tools.check_igrf_loaded import drive_amplitude

    H = np.array([[2.0, 0.4], [-0.4, 3.0]])
    D = np.array([[1.0, 0.7], [-0.7, 2.0]])
    f = np.array([0.3, -0.8])
    initial = np.linalg.solve(D, -f) + np.array([0.01, 0.02])
    saved = [a.copy() for a in (H, D, f, initial)]
    state, rate, report = evolve(H, D, f, initial, times)
    solution = solve_ivp(
        lambda t, x: np.linalg.solve(H, -D @ x - f * drive_amplitude(t)),
        (times[0], times[-1]),
        initial,
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    assert solution.success
    np.testing.assert_allclose(state, solution.y.T, atol=3e-13)
    np.testing.assert_allclose(state[0], initial, atol=1e-15)
    np.testing.assert_allclose(
        rate @ H.T + state @ D.T + drive_amplitude(np.array(times))[:, None] * f, 0, atol=5e-16
    )
    assert report["energy_scaled_raw_mass_skew"] > 0.1
    for a, b in zip((H, D, f, initial), saved, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ArithmeticError, match="Unresolved energy"):
        evolve(np.array([[1.0, 4.0], [0.0, 1.0]]), D, f, initial, times)


@pytest.mark.parametrize(
    "times", [[], [1], [0, 0], [0, -1], [0, np.nan], [0, np.inf], [0, -np.inf]]
)
def test_dynamic_history_rejects_invalid_sample_times(energy, times):
    """Nonfinite inputs must not enter the integer-time accelerator."""
    from dynamic_history import evolve

    with pytest.raises(ValueError, match="finite, increasing sample times"):
        evolve(np.eye(1), np.eye(1), np.zeros(1), np.ones(1), times)


@pytest.mark.parametrize("end", [np.nextafter(float(2**63), 0), float(2**63)])
def test_dynamic_history_integer_reuse_does_not_overflow(energy, end):
    """The scalar decay is known even beyond the integer tick range."""
    from dynamic_history import evolve

    times = np.array([0, 1, end])
    state, rate, _ = evolve(np.eye(1), np.eye(1), np.zeros(1), np.ones(1), times)
    np.testing.assert_allclose(state[:, 0], np.exp(-times), atol=1e-15)
    np.testing.assert_allclose(rate, -state, atol=1e-15)


def test_dynamic_history_zero_time_preserves_initial_state(energy):
    """A single initial sample requires no exponential propagation."""
    from dynamic_history import evolve

    state, rate, _ = evolve(np.eye(1), np.eye(1), np.zeros(1), np.ones(1), [0])
    np.testing.assert_array_equal(state, [[1]])
    np.testing.assert_array_equal(rate, [[-1]])


def test_history_comparison_measures_field_not_coordinate_difference(energy):
    """Coordinate scaling and Hall skew must not change norms."""
    from dynamic_comparison import difference_norms

    synthesis = np.array([[1.0, 1.0], [0.0, 1e-4], [0.2, -0.1]])
    form = synthesis.T @ synthesis + np.array([[0.0, 0.7], [-0.7, 0.0]])
    x = np.array([[2.0, 3.0], [0, 0]])
    y = x + np.array([[1.0, -1.0], [0.1, 0.2]])
    actual = difference_norms(x, y, form)
    np.testing.assert_allclose(
        actual["reference_squared_norm"], np.sum((x @ synthesis.T) ** 2, axis=1)
    )
    np.testing.assert_allclose(
        actual["difference_squared_norm"], np.sum(((y - x) @ synthesis.T) ** 2, axis=1)
    )
    assert actual["relative_norm"][1] is None
    scale = np.array([1e3, 0.02])
    changed = difference_norms(x / scale, y / scale, scale[:, None] * form * scale)
    np.testing.assert_allclose(
        changed["difference_squared_norm"], actual["difference_squared_norm"]
    )
    with pytest.raises(ArithmeticError, match="Negative quadratic"):
        difference_norms(x, y, -np.eye(2))


def test_dynamic_observer_exports_states_and_rates_without_projection(
    energy, monkeypatch, tmp_path
):
    """The finer observer must retain the physical history unchanged."""
    import hashlib
    import json
    import sys

    import dynamic_reconstruction

    history, reference, form = [tmp_path / f"{name}.npz" for name in ("history", "steady", "form")]
    states = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 5.0, 7.0]])
    rates = -0.3 * states
    np.savez(history, state=states, rate=rates, times=[0, 1])
    np.savez(
        reference,
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.zeros((2, 1)),
    )
    np.savez(form, energy_degree=64)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    reference.with_suffix(".json").write_text(
        json.dumps(dict(sha256=digest(reference), geometry="geometry.npz"))
    )
    form.with_suffix(".json").write_text(
        json.dumps(dict(options=dict(current_energy="current.npz")))
    )
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(history),
                geometry_sha256="unchanged geometry",
                options=dict(reference=str(reference), energy=str(form)),
                provenance={str(p): digest(p) for p in (reference, form)},
            )
        )
    )
    calls = []
    monkeypatch.setattr(
        dynamic_reconstruction.subprocess, "run", lambda command, check: calls.append(command)
    )
    prefix = tmp_path / "observer"
    monkeypatch.setattr(
        sys, "argv", ["observer", "--history", str(history), "--output-prefix", str(prefix)]
    )
    dynamic_reconstruction.main()
    with np.load(str(prefix) + "-fields.npz") as saved:
        expected = np.column_stack((states.T, rates.T))
        np.testing.assert_array_equal(saved["state_amplitudes"], expected)
        np.testing.assert_array_equal(saved["field_amplitudes"], expected[2:])
    partial = [c for c in calls if "--radial-indices" in c]
    indices = [int(i) for c in partial for i in c[c.index("--radial-indices") + 1 :]]
    assert sorted(indices) == list(range(40))
    assert len(indices) == len(set(indices))
    assert [Path(c[1]).name for c in calls[-3:]] == [
        "volume_sources.py",
        "poloidal_energy.py",
        "energy_band_check.py",
    ]


def test_flux_band_subtracts_particular_upper_trace_before_evaluation(energy):
    """A total upper trace is not the potential correction by itself."""
    from dynamic_flux_check import band_normal_rate

    ell = np.array([2, 4])
    chi = np.arange(8.0).reshape(2, 4) + 1
    boundary = np.arange(32.0).reshape(2, 2, 2, 4) / 13
    total = OUTER * boundary[1, 1]
    band = dict(degrees=ell, lower_jump=chi, upper_total=total, current_boundary=boundary)
    # Total=R*Bcf means the regular correction's prescribed upper
    # potential is zero. The lower jump still induces its reflection.
    n = ell[:, None]
    expected = -n / (2 * n + 1) / INNER * (n * (INNER / OUTER) ** (2 * n + 1) + n + 1) * chi[:, 2:]
    expected += boundary[0, 0, :, 2:]
    np.testing.assert_allclose(band_normal_rate(band, 2), expected, rtol=2e-15)


@pytest.mark.parametrize("ell", [0, 1, 2, 8, 20])
def test_source_kernel_has_exact_physical_eigenvalues(energy, ell):
    """Compose inverse Laplacian and Laplace single layer on a sphere.

    -Delta_S has eigenvalue l(l+1)/a^2 and the single layer a/(2l+1).
    Integrate the real-space kernel independently by Funk--Hecke.
    Chord d=sqrt(2-2*mu) makes its finite cusp a smooth endpoint.
    """
    radius = 1.73
    z, w = roots_legendre(64)
    chord = z + 1
    actual = (
        2
        * np.pi
        * radius**2
        * np.dot(
            w * chord * eval_legendre(ell, 1 - chord**2 / 2),
            energy.potential_source_kernel(chord, radius),
        )
    )
    expected = radius**3 / (ell * (ell + 1) * (2 * ell + 1)) if ell else 0
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-10)
    assert energy.potential_source_kernel(0.0, radius) == radius / (4 * np.pi)


@pytest.mark.parametrize("ell", [0, 1, 2, 8, 20])
def test_regular_ball_kernel_has_exact_dirichlet_energy(energy, ell):
    """Funk--Hecke eigenvalues agree with solid-harmonic energy."""
    radius = 1.73
    actual = (
        2
        * np.pi
        * radius**2
        * quad(
            lambda c: (
                c
                * eval_legendre(ell, 1 - c * c / 2)
                * energy.regular_ball_source_kernel(c, radius)
            ),
            0,
            2,
            epsabs=1e-12,
        )[0]
    )
    expected = radius**3 / (ell * (ell + 1) ** 2) if ell else 0
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-10)
    assert energy.regular_ball_source_kernel(0, radius) == pytest.approx(radius * np.pi / 24)


@pytest.mark.parametrize("half_chord", [0.0, 1e-4, 0.2, 1.0, 2.0, 10.0])
def test_regular_ball_kernel_agrees_with_generating_function(energy, half_chord):
    """Test the real extension used by periodic chord subtraction."""
    t = half_chord
    integral = quad(
        lambda u: -np.log(u) / np.sqrt((1 - u) ** 2 + 4 * t * t * u), 0, 1, epsabs=1e-12
    )[0]
    expected = (integral - 2 * np.log1p(t)) / (4 * np.pi)
    np.testing.assert_allclose(energy.regular_ball_source_kernel(2 * t, 1), expected, atol=2e-12)


def test_regular_ball_curve_energy_keeps_mixed_fields(energy):
    """Two Poisson sources have independent analytic volume energies."""
    radius, longitude = 1.6, np.arange(16) * 2 * np.pi / 16
    e1, e2 = radius**5 * np.pi * np.array([1 / 3, 2 / 45])
    expected = np.array([[e1, e1], [e1, e1 + e2 / 4]])
    errors = []
    for order in (12, 24, 48):
        mu, w = roots_legendre(order)
        mu, v = np.broadcast_arrays(mu[:, None], longitude)
        s = np.sqrt(1 - mu**2)
        n = np.stack((s * np.cos(v), s * np.sin(v), mu), axis=-1)
        tangent = np.stack((-s * np.sin(v), s * np.cos(v), np.zeros_like(mu)), axis=-1)
        rho = np.stack((mu, mu + (3 * mu**2 - 1) / 4), axis=-1)
        charges = w[:, None, None] * (2 * np.pi / len(longitude)) * radius**2 * rho
        gram = energy.source_curve_energy(
            radius * n,
            radius * tangent,
            charges,
            radius=radius,
            order=96,
            kernel=energy.regular_ball_source_kernel,
        )
        errors.append(np.linalg.norm(gram - expected) / np.linalg.norm(expected))
    assert errors[-1] < errors[-2] < errors[0]
    assert errors[-1] < 1e-4


def test_source_energy_matches_analytic_solid_harmonics(energy):
    """Include both harmonic self energies and a nonzero cross term."""
    radius = 1.6
    e1, e2 = radius**5 * 2 * np.pi * np.array([1 / 9, 1 / 75])
    expected = np.array([[e1, e1], [e1, e1 + e2 / 4]])
    errors = []
    for order in (12, 24):
        mu, w = roots_legendre(order)
        v = np.arange(2 * order) * np.pi / order
        mu, v = np.broadcast_arrays(mu[:, None], v)
        n = np.stack((np.sqrt(1 - mu**2) * np.cos(v), np.sqrt(1 - mu**2) * np.sin(v), mu), axis=-1)
        rho = np.stack((mu, mu + (3 * mu**2 - 1) / 4), axis=-1)
        charges = (w[:, None, None] * (np.pi / order) * radius**2 * rho).reshape(-1, 2)
        actual = energy.source_energy(radius * n.reshape(-1, 3), charges, radius=radius)
        errors.append(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        np.testing.assert_allclose(actual, actual.T, atol=2e-14)
    assert errors[-1] < 5e-4
    assert errors[-1] < errors[0] / 6


def test_direct_reflected_flux_is_the_regular_solid_harmonic_field(energy):
    """Use independently integrated fields on the lower sphere."""
    from magnetic_forms import INNER, OUTER, lower_reflected_flux_pairing

    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(216)
    test, chi, upper = (rng.normal(size=(len(ell), count)) for count in (3, 4, 4))
    mu, weights = roots_legendre(12)
    phi = 2 * np.pi * np.arange(24) / 24
    mu, phi = np.broadcast_arrays(mu[:, None], phi)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    Y = spherical_arrays(INNER * n, basis, include_gradient=False)[2]
    irregular_at_upper = (
        ell[:, None] / (2 * ell[:, None] + 1) * (INNER / OUTER) ** (ell[:, None] + 1) * chi
    )
    amplitude = upper - irregular_at_upper
    # Differentiate r^l using a centred difference, independently
    # of the closed-form radial multiplier in the implementation.
    step = 2e-5 * INNER
    field = Y @ (
        ((((INNER + step) / OUTER) ** ell - ((INNER - step) / OUTER) ** ell) / (2 * step))[:, None]
        * amplitude
    )
    measure = np.broadcast_to(INNER**2 * weights[:, None] * 2 * np.pi / 24, mu.shape).ravel()
    expected = (Y @ test).T @ (measure[:, None] * field)
    actual = lower_reflected_flux_pairing(ell, test, chi, upper)
    np.testing.assert_allclose(actual, expected, rtol=3e-8, atol=3e-8)
    # Choosing exactly the lower field's upper trace leaves no
    # regular reflected field, including for mixed test directions.
    np.testing.assert_array_equal(
        lower_reflected_flux_pairing(ell, test, chi, irregular_at_upper), 0
    )


def test_direct_flux_matches_truncated_observer_completion(energy):
    """Keep the former subtract/add identity as a focused control."""
    from dynamic_weak_check import normal_rate_pairing
    from experiments.igrf.spectral_energy import potential_modes
    from magnetic_forms import lower_reflected_flux_pairing

    basis = SHBasis(5, 5)
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(552)
    test = rng.normal(size=(len(ell), 3))
    chi, upper, current_normal = (rng.normal(size=(len(ell), 4)) for _ in range(3))
    # The complete source pairings may contain arbitrary unresolved
    # tails. The identity must not assume a bandlimited current or chi.
    free_source, current_source = (rng.normal(size=(3, 4)) for _ in range(2))
    normal = potential_modes(ell, INNER, chi, upper)[0] + current_normal
    truncated_observer = normal_rate_pairing(ell, test, normal)
    metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    truncated_free = test.T @ (metric[:, None] * chi)
    truncated_current = normal_rate_pairing(ell, test, current_normal)
    completed_observer = (
        truncated_observer - (free_source - truncated_free) + current_source - truncated_current
    )
    direct = -free_source + current_source + lower_reflected_flux_pairing(ell, test, chi, upper)
    np.testing.assert_allclose(direct, completed_observer, rtol=2e-13, atol=2e-13)


def test_source_kernel_keeps_coincident_sources_and_every_cross_term(energy):
    """Retain the finite physical self interaction."""
    points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]) * 2
    charges = np.array([[1.0, 0.0], [-0.2, 0.8], [0.5, -0.3]])
    kernel = energy.potential_source_kernel(
        np.linalg.norm(points[:, None] - points, axis=-1) / 2, 2
    )
    expected = charges.T @ kernel @ charges
    np.testing.assert_allclose(
        energy.source_energy(points, charges, radius=2, batch_size=1), expected
    )
    assert np.linalg.eigvalsh(expected).min() > 0


def test_harmonic_source_cross_energy_matches_solid_fields(energy):
    """Integrate both fields in the ball and infinite exterior.

    The arbitrary source monopole and free scalar gauge contribute no
    field. Higher source harmonics beyond the free field's bandwidth
    are orthogonal to it, not removed from the source's self energy.
    """
    radius = 1.9
    ell = np.array([0, 1, 3, 8])
    rng = np.random.default_rng(274)
    free = rng.normal(size=(4, 2))
    rho = rng.normal(size=(4, 3))
    moments = (radius**2 * 4 * np.pi / (2 * ell + 1))[:, None] * rho
    expected = np.zeros((2, 3))
    for i, degree in enumerate(ell[1:], start=1):
        N = degree * (degree + 1)

        def integrand(r, degree=degree, N=N):
            if r < radius:
                potential = -(degree + 1) / (2 * degree + 1) * (r / radius) ** degree
                br = degree * potential / r
            else:
                potential = degree / (2 * degree + 1) * (radius / r) ** (degree + 1)
                br = -(degree + 1) * potential / r
            return r**2 * (br**2 + N * (potential / r) ** 2)

        ball = quad(integrand, 0, radius, epsabs=1e-12)[0]
        exterior = quad(integrand, radius, np.inf, epsabs=1e-12)[0]
        tied = radius**2 / N * rho[i]
        expected += (ball + exterior) * 4 * np.pi / (2 * degree + 1) * np.outer(free[i], tied)
    actual = energy.harmonic_source_pairing(free, ell, moments, radius=radius)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=3e-13)


@pytest.mark.parametrize("continuous", [False, True])
def test_weak_potential_sources_preserve_mean_and_solid_harmonic_energy(energy, continuous):
    """No second derivatives or pole gradient values are needed.

    Integrate gradients on open Gauss rules, but place the weak source
    on shared endpoint nodes. Analytic dipole fields give independent
    energy and source moments. Include both meridional and periodic
    derivatives, a nonzero cross pairing, and two different panel sizes.
    """
    radius = 1.7
    v = np.arange(64) * 2 * np.pi / 64
    reference = np.array([[1, 0.3], [0.3, 1.09]]) * radius * 8 * np.pi / 9
    errors = []
    for order in (6, 10):
        z, w = roots_legendre(2 * order)
        nodes = -np.cos(np.pi * np.arange(order) / (order - 1))
        interpolate = BarycentricInterpolator(nodes, np.eye(order))
        values, derivatives = interpolate(z), interpolate.derivative(z)
        flux = BarycentricInterpolator(z, np.eye(len(z)))
        points, charges = [], []
        for left, right in zip([0, 0.7, 1.5], [0.7, 1.5, np.pi], strict=True):
            a = ((left + right) / 2 + (right - left) / 2 * z)[:, None]
            normal = np.stack(
                np.broadcast_arrays(np.sin(a) * np.cos(v), np.sin(a) * np.sin(v), np.cos(a)),
                axis=-1,
            )
            ja = radius * np.stack(
                np.broadcast_arrays(np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), -np.sin(a)),
                axis=-1,
            )
            jv = radius * np.stack(
                np.broadcast_arrays(
                    -np.sin(a) * np.sin(v), np.sin(a) * np.cos(v), np.zeros_like(a)
                ),
                axis=-1,
            )
            directions = np.array([[0, 0], [0, 1.0], [1.0, 0.3]])
            gradient = (
                directions
                - normal[..., None] * np.einsum("qvc,cf->qvf", normal, directions)[..., None, :]
            ) / radius
            args = gradient, np.stack((ja, jv), axis=2), w * (right - left) / 2
            charge = (
                energy.poisson_source_quadrature(
                    *args, flux.derivative(z) * 2 / (right - left), flux([-1, 1])
                )
                if continuous
                else energy.weak_poisson_charges(*args, values, derivatives * 2 / (right - left))
            )
            source_nodes = np.r_[z, -1, 1] if continuous else nodes
            a = ((left + right) / 2 + (right - left) / 2 * source_nodes)[:, None]
            x = radius * np.stack(
                np.broadcast_arrays(np.sin(a) * np.cos(v), np.sin(a) * np.sin(v), np.cos(a)),
                axis=-1,
            )
            points.append(x.reshape(-1, 3))
            charges.append(charge.reshape(-1, 2))
        points, charges = np.concatenate(points), np.concatenate(charges)
        np.testing.assert_allclose(charges.sum(axis=0), 0, atol=2e-13)
        gram = energy.source_energy(points, charges, radius=radius)
        errors.append(np.linalg.norm(gram - reference) / np.linalg.norm(reference))
    assert errors[-1] < 0.005
    assert errors[-1] < errors[0] / 2


def test_continuous_poisson_source_retains_panel_endpoint_flux(energy):
    """Independent integration by parts, with nonzero boundary work.

    On a flat periodic chart chi=a^3*cos(3v)/3 and f=a^3*cos(3v).
    The weak integral is 72*pi/35; its volume part is only 2*pi/35.
    Dropping the endpoint traces would therefore fail conspicuously.
    """
    a, w = roots_legendre(6)
    v = np.arange(16) * 2 * np.pi / 16
    gradient = np.zeros((6, 16, 3, 1))
    gradient[..., 0, 0] = a[:, None] ** 2 * np.cos(3 * v)
    gradient[..., 1, 0] = -(a[:, None] ** 3) * np.sin(3 * v)
    jacobian = np.broadcast_to(np.eye(3)[:2], (6, 16, 2, 3))
    polynomial = BarycentricInterpolator(a, np.eye(len(a)))
    charges = energy.poisson_source_quadrature(
        gradient, jacobian, w, polynomial.derivative(a), polynomial([-1, 1])
    )[..., 0]
    test = np.r_[a, -1, 1][:, None] ** 3 * np.cos(3 * v)
    assert np.sum(charges * test) == pytest.approx(72 * np.pi / 35, rel=2e-13)
    assert np.sum(charges[:-2] * test[:-2]) == pytest.approx(2 * np.pi / 35, rel=2e-12)
    assert abs(charges.sum()) < 2e-14


@pytest.mark.parametrize("paired", [None, False, True])
@pytest.mark.parametrize("interface_m", [12, 16])
def test_weighted_sources_match_independent_endpoint_moments(
    energy, geometry, monkeypatch, paired, interface_m
):
    """Check leg signs and measures for both saved current families."""
    rng = np.random.default_rng(73)
    log = np.zeros((25, 3))
    log[:5] = rng.normal(size=(5, 3))
    width = 2 * interface_m + 1
    h = dict(
        coordinates=np.zeros((14 * width, 2)),
        lifting=rng.normal(size=(10 * width, 2)),
        current_amplitudes=np.zeros((14 * width, 2)),
        closed_log_amplitudes=log,
        closed_log_longitude_degree=2,
    )
    if paired is not None:
        h["closed_log_steady_lifting"] = paired
    amplitudes = rng.normal(size=(5, 2))
    monkeypatch.setattr(
        energy, "footprint_transmission_factor", lambda field, x, tangent: np.full(len(x), 0.7)
    )
    points, tangents, charges = energy.lifting_sources(
        h, geometry, dipole, amplitudes, order=32, longitudes=48
    )
    points, charges = points.reshape(-1, 3), charges.reshape(-1, charges.shape[-1])
    basis = SHBasis(4, 4, legendre_method="scipy")
    Y = spherical_arrays(points, basis, include_gradient=False)[2]
    actual = Y.T @ charges
    regular = np.vstack((np.zeros((4 * width, 2)), h["lifting"])) @ amplitudes[:2]
    expected = 0.7 * boundary_flux_moments(
        geometry,
        basis,
        INNER,
        radial_degree=3,
        longitude_degree=interface_m,
        order=32,
        longitudes=48,
        coordinates=regular,
        closed_log_coordinates=log[:5] @ amplitudes[2:] if paired else None,
    )
    np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=3e-11)


@pytest.mark.parametrize("radial_source", ["continuous", "nodal"])
def test_potential_sources_split_added_closed_knots(energy, geometry, monkeypatch, radial_source):
    """A local scalar breakpoint is an integration boundary, not a fit.

    Check the weak Laplacian's harmonic moments independently against
    scalar moments for a C2 potential with an internal breakpoint.
    """
    import weak_potential_energy as weak
    from closed_hodge_check import dual_vectors, meridian

    split = 0.37
    monkeypatch.setattr(weak, "lower_potential_coefficients", lambda *args: None)
    seen = []

    def traces(trial, geometry, table, projection, **kwargs):
        a, v = table["labels"][:, :2].T
        selected = (table["region"] == 0) & (table["leg"] == 0)
        q, dq = meridian(a, "closed")
        scalar = np.zeros((len(a), 1))
        gradient = np.zeros((len(a), 3, 1))
        if np.any(selected):
            seen.append(q.copy())
            x = np.maximum(q - split, 0)
            f = x**3 * (1 - q) ** 3
            df = 3 * x**2 * (1 - q) ** 3 - 3 * x**3 * (1 - q) ** 2
            scalar[selected, 0] = f[selected] * np.cos(2 * v[selected])
            covector = np.column_stack((df * dq * np.cos(2 * v), -2 * f * np.sin(2 * v)))
            dual = dual_vectors(table["surface_jacobian"])[0]
            gradient[selected, :, 0] = np.einsum("pac,pa->pc", dual, covector)[selected]
        return scalar, gradient

    monkeypatch.setattr(weak, "lower_potential_traces", traces)
    trial = dict(lower_interface_intervals=2, lower_closed_knots=[split], projection=None)
    points, _, charges, moments = weak.potential_sources(
        trial,
        geometry,
        np.ones((1, 1)),
        order=12,
        longitudes=16,
        degree=3,
        radial_source=radial_source,
    )
    assert len(seen) == 3
    assert all(q.max() < split or q.min() > split for q in seen)
    basis = SHBasis(3, 3, legendre_method="scipy")
    Y = spherical_arrays(points, basis, include_gradient=False)[2]
    expected = (
        np.asarray(basis.n)[:, None] * (np.asarray(basis.n)[:, None] + 1) / INNER**2 * moments
    )
    np.testing.assert_allclose(Y.T @ charges, expected, atol=2e-12, rtol=2e-7)


@pytest.mark.parametrize(("count", "mode"), [(15, 3), (16, 3), (32, 3), (64, 24), (96, 32)])
@pytest.mark.parametrize("relative", [False, True])
def test_periodic_curve_energy_matches_independent_fourier_integrals(
    energy, count, mode, relative
):
    """Check self/cross terms, both FFT parities and radius factors."""
    radius = 1.7
    latitudes = np.array([-0.35, 0.6])
    v = np.arange(count) * 2 * np.pi / count
    mu = latitudes[:, None] + np.zeros_like(v)
    s = np.sqrt(1 - mu**2)
    points = radius * np.stack((s * np.cos(v), s * np.sin(v), mu), axis=-1)
    tangents = radius * np.stack((-s * np.sin(v), s * np.cos(v), np.zeros_like(mu)), axis=-1)
    charges = np.zeros((2, count, 2))
    charges[0, :, 0] = np.cos(mode * v) * 2 * np.pi / count
    charges[1, :, 1] = 2 * np.cos(mode * v) * 2 * np.pi / count
    expected = np.zeros((2, 2))
    for i, x in enumerate(latitudes):
        for j, y in enumerate(latitudes):

            def integrand(phi, x=x, y=y):
                d2 = (np.sqrt(1 - x * x) - np.sqrt(1 - y * y)) ** 2 + (x - y) ** 2
                d2 += 4 * np.sqrt((1 - x * x) * (1 - y * y)) * np.sin(phi / 2) ** 2
                return energy.potential_source_kernel(np.sqrt(d2), radius) * np.cos(mode * phi)

            value, uncertainty = quad(integrand, 0, np.pi, epsabs=1e-13)
            assert uncertainty < 2e-12
            expected[i, j] = 2 * np.pi * value * (1 + i) * (1 + j)
    integrate = energy.relative_source_curve_energy if relative else energy.source_curve_energy
    order = 128 if relative else 64
    actual = integrate(points, tangents, charges, radius=radius, order=order)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-11)
    cross = integrate(
        points[:1],
        tangents[:1],
        charges[:1, :, :1],
        source_curves=(points[1:], tangents[1:], charges[1:, :, 1:]),
        radius=radius,
        order=order,
    )
    np.testing.assert_allclose(cross, expected[:1, 1:], atol=2e-13, rtol=2e-11)
    separate = integrate(points, tangents, charges, radius=radius, order=order, batch_size=1)
    np.testing.assert_allclose(actual, separate, atol=2e-14, rtol=2e-13)
    if mode > 3:
        # Point-charge energy aliases the kernel even though the
        # source itself is fully resolved by the periodic grid.
        # Integrating the continuous Fourier density removes this
        # error without adding source modes or smoothing the field.
        sampled = energy.source_energy(
            points.reshape(-1, 3), charges.reshape(-1, 2), radius=radius
        )
        assert np.max(abs(np.diag(sampled - expected) / np.diag(expected))) > 0.1


@pytest.mark.parametrize("gap", [0.001, 0.01])
@pytest.mark.parametrize("shear", [-8.0, 8.0])
def test_curve_energy_resolves_sheared_nearby_circles(energy, gap, shear):
    """A shifted near-cusp has independently known Fourier pairings.

    Longitude labels need not be orthogonal to the transverse chart.
    Test cosine/sine cross terms too: a wrong Fourier shift sign can
    pass the cosine-only energy test. No source points are displaced
    by the quadrature; the phase offset defines the actual geometry.
    """
    mu = np.array([0.4, 0.4 + gap])
    phase = np.array([0.0, shear * gap])
    mode = 6

    def integrand(phi):
        s = np.sqrt(1 - mu**2)
        distance = np.sqrt((s[0] - s[1]) ** 2 + gap**2 + 4 * s.prod() * np.sin(phi / 2) ** 2)
        return energy.potential_source_kernel(distance, 1) * np.cos(mode * phi)

    coefficient, uncertainty = quad(integrand, 0, np.pi, epsabs=1e-14, epsrel=1e-12)
    assert uncertainty < 1e-12
    delta = mode * (phase[0] - phase[1])
    expected = (
        2
        * np.pi
        * coefficient
        * np.array([[np.cos(delta), np.sin(delta)], [-np.sin(delta), np.cos(delta)]])
    )
    errors = []
    for count in (64, 128):
        v = np.arange(count) * 2 * np.pi / count
        angle, s = v[None] + phase[:, None], np.sqrt(1 - mu[:, None] ** 2)
        points = np.stack(
            np.broadcast_arrays(s * np.cos(angle), s * np.sin(angle), mu[:, None]), axis=-1
        )
        tangents = np.stack(
            np.broadcast_arrays(-s * np.sin(angle), s * np.cos(angle), np.zeros_like(mu[:, None])),
            axis=-1,
        )
        charges = np.column_stack((np.cos(mode * v), np.sin(mode * v)))[None] * 2 * np.pi / count
        result = energy.source_curve_energy(
            points[:1],
            tangents[:1],
            charges,
            source_curves=(points[1:], tangents[1:], charges),
            radius=1,
            order=160,
        )
        reverse = energy.source_curve_energy(
            points[1:],
            tangents[1:],
            charges,
            source_curves=(points[:1], tangents[:1], charges),
            radius=1,
            order=160,
        )
        np.testing.assert_allclose(result, reverse.T, atol=2e-15)
        errors.append(np.linalg.norm(result - expected) / np.linalg.norm(expected))
    assert errors[0] < 4e-4
    assert errors[1] < errors[0] / 2


@pytest.mark.parametrize("gap", [0.0, 1e-12, 0.001, 0.1])
@pytest.mark.parametrize("sparse", [False, True])
def test_relative_curve_pairing_matches_reparameterized_fourier_identity(energy, gap, sparse):
    """Resolve cusps and close curves by direct integration.

    Unequal nonlinear longitude charts describe the same physical
    circles. The answer is independent of their parametrizations;
    the reference is a separate scalar Fourier integral.
    """
    from scipy.sparse import csr_array
    from source_pairing import relative_curve_pairing

    n, radius, mode = 128, 1.7, 6
    v = np.arange(n) * 2 * np.pi / n
    mu = np.array([0.4, 0.4 + gap])
    angle = v[None] + np.array([0.12, -0.16])[:, None] * np.sin(v) + np.array([0, 0.02])[:, None]
    derivative = 1 + np.array([0.12, -0.16])[:, None] * np.cos(v)
    s = np.sqrt(1 - mu[:, None] ** 2)
    points = radius * np.stack(
        np.broadcast_arrays(s * np.cos(angle), s * np.sin(angle), mu[:, None]), axis=-1
    )
    tangent = radius * np.stack(
        np.broadcast_arrays(
            -s * derivative * np.sin(angle), s * derivative * np.cos(angle), np.zeros_like(angle)
        ),
        axis=-1,
    )
    charge = (
        np.stack((np.cos(mode * angle), np.sin(mode * angle)), axis=-1)
        * derivative[..., None]
        * 2
        * np.pi
        / n
    )
    curves = [
        (
            points[i : i + 1],
            tangent[i : i + 1],
            csr_array(charge[i]) if sparse else charge[i : i + 1],
        )
        for i in (0, 1)
    ]
    value, info = relative_curve_pairing(*curves, radius=radius, rtol=2e-10)

    def integrand(phi):
        d2 = (np.sqrt(1 - mu[0] ** 2) - np.sqrt(1 - mu[1] ** 2)) ** 2 + gap**2
        d2 += 4 * np.sqrt(np.prod(1 - mu**2)) * np.sin(phi / 2) ** 2
        return energy.potential_source_kernel(np.sqrt(d2), radius) * np.cos(mode * phi)

    coefficient = quad(integrand, 0, np.pi, epsabs=1e-13)[0]
    np.testing.assert_allclose(value, 2 * np.pi * coefficient * np.eye(2), atol=2e-10, rtol=2e-8)
    assert info["absolute_error_estimate"] < 2e-10


def test_relative_pairing_preserves_contractions_and_empty_fields(energy, monkeypatch):
    """Preserve bilinearity, including arbitrarily small fields."""
    import source_pairing
    from scipy.sparse import csr_array

    n = 32
    v = np.arange(n) * 2 * np.pi / n
    mu = np.array([0.2, 0.6])[:, None]
    s = np.sqrt(1 - mu**2)
    points = np.stack(np.broadcast_arrays(s * np.cos(v), s * np.sin(v), mu), axis=-1)
    tangents = np.stack(np.broadcast_arrays(-s * np.sin(v), s * np.cos(v), 0 * mu), axis=-1)
    charge = np.stack(np.broadcast_arrays(np.cos(v), mu * np.sin(2 * v)), axis=-1) * 2 * np.pi / n
    curves = points, tangents, charge
    full, _ = source_pairing.relative_curve_pairing(curves, curves, radius=1, rtol=1e-10)
    left, right = np.array([[1, 2e-14], [-0.3, 1e-14]]), np.array([[0.4], [1.2]])
    contracted, _ = source_pairing.relative_curve_pairing(
        (points, tangents, csr_array(charge.reshape(-1, 2) @ left)),
        (points, tangents, charge @ right),
        radius=1,
        rtol=1e-10,
    )
    np.testing.assert_allclose(contracted, left.T @ full @ right, rtol=2e-10, atol=0)

    def forbidden(*args, **kwargs):
        raise AssertionError("An identically empty field needs no quadrature.")

    monkeypatch.setattr(source_pairing, "quad_vec", forbidden)
    zero, info = source_pairing.relative_curve_pairing(
        (points, tangents, np.zeros_like(charge)), curves, radius=1, rtol=1e-10
    )
    np.testing.assert_array_equal(zero, np.zeros((2, 2)))
    assert info["evaluations"] == 0


def test_curve_cross_energy_retains_each_direction_and_field_map(energy):
    """Different geometries and field maps in the cross block.

    A non-axisymmetric chart tests the smooth remainder too. The
    independent zero-padded quadratic form must contain precisely the
    two rectangular directed integrals, not an assumed transpose.
    """
    v = np.arange(24) * 2 * np.pi / 24
    phase = v + 0.13 * np.sin(v)
    speed = 1 + 0.13 * np.cos(v)
    mu = np.array([-0.7, -0.1, 0.65])[:, None] + np.zeros_like(v)
    s = np.sqrt(1 - mu**2)
    points = np.stack((s * np.cos(phase), s * np.sin(phase), mu), axis=-1)
    tangent = speed[None, :, None] * np.stack(
        (-s * np.sin(phase), s * np.cos(phase), np.zeros_like(mu)), axis=-1
    )
    left = np.stack((np.cos(v), np.sin(3 * v)), axis=-1)[None]
    right = (
        np.array([0.7, 1.2])[:, None, None]
        * np.stack((np.sin(v), np.cos(2 * v), np.cos(4 * v)), axis=-1)[None]
    )
    left, right = left * 2 * np.pi / len(v), right * 2 * np.pi / len(v)
    a, b = (points[:1], tangent[:1], left), (points[1:], tangent[1:], right)
    forward = energy.source_curve_energy(*a, source_curves=b, radius=1, order=48)
    reverse = energy.source_curve_energy(*b, source_curves=a, radius=1, order=48)
    charges = np.zeros((3, len(v), 5))
    charges[:1, :, :2], charges[1:, :, 2:] = left, right
    full = energy.source_curve_energy(points, tangent, charges, radius=1, order=48)
    np.testing.assert_allclose(forward, full[:2, 2:], rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(reverse, full[2:, :2], rtol=2e-13, atol=1e-14)
    with pytest.raises(ValueError, match="longitude grid"):
        energy.source_curve_energy(
            *a, source_curves=tuple(x[:, :-1] for x in b), radius=1, order=48
        )


def test_curve_energy_preserves_exact_local_support_and_tiny_fields(energy):
    """Skip local zero blocks, not small nonzero fields."""
    random = np.random.default_rng(604)
    v = np.arange(16) * 2 * np.pi / 16
    mu = np.array([-0.6, -0.1, 0.35, 0.8])[:, None]
    s = np.sqrt(1 - mu**2)
    points = np.stack(np.broadcast_arrays(s * np.cos(v), s * np.sin(v), mu), axis=-1)
    tangent = np.stack(
        np.broadcast_arrays(-s * np.sin(v), s * np.cos(v), np.zeros_like(mu)), axis=-1
    )
    charges = np.zeros((4, 16, 7))
    charges[0, :, [0, 3]] = random.normal(size=(2, 16))
    charges[1, :, [1, 3]] = random.normal(size=(2, 16))
    charges[2, :, [2, 4]] = random.normal(size=(2, 16))
    charges[2, :, 5] = 1e-30 * np.sin(v)
    # Dense invertible mixing checks the equivalent full field space.
    transform = random.normal(size=(7, 7))
    actual = energy.source_curve_energy(points, tangent, charges, radius=1, order=48, batch_size=1)
    from scipy.sparse import csr_array

    sparse = energy.source_curve_energy(
        points, tangent, csr_array(charges.reshape(-1, 7)), radius=1, order=48, batch_size=1
    )
    np.testing.assert_allclose(sparse, actual, rtol=5e-14, atol=2e-13)
    np.testing.assert_allclose(sparse[5], actual[5], rtol=5e-14, atol=1e-45)
    np.testing.assert_allclose(sparse[5, 5], actual[5, 5], rtol=5e-14, atol=1e-75)
    dense = energy.source_curve_energy(
        points, tangent, charges @ transform, radius=1, order=48, batch_size=3
    )
    np.testing.assert_allclose(dense, transform.T @ actual @ transform, rtol=5e-14, atol=2e-13)
    np.testing.assert_array_equal(actual[6], 0)
    assert actual[5, 5] > 0
    scaled = charges.copy()
    scaled[:, :, 5] *= 1e30
    rescaled = energy.source_curve_energy(points, tangent, scaled, radius=1, order=48)
    np.testing.assert_allclose(actual[5, 5] * 1e60, rescaled[5, 5], rtol=3e-14)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("method", ["chord", "relative"])
def test_curve_energy_restart_preserves_completed_pairings(
    energy, tmp_path, monkeypatch, sparse, capsys, method
):
    """Restart after an interruption, but never mix changed sources."""
    import runpy

    run = runpy.run_path(str(Path(energy.__file__).with_name("source_pairing.py")))[
        "curve_pairing"
    ]
    v = np.arange(8) * np.pi / 4
    mu = np.linspace(-0.8, 0.8, 33)[:, None] + np.zeros_like(v)
    s = np.sqrt(1 - mu**2)
    points = np.stack((s * np.cos(v), s * np.sin(v), mu), axis=-1)
    tangents = np.stack((-s * np.sin(v), s * np.cos(v), np.zeros_like(mu)), axis=-1)
    charges = np.stack((mu * np.cos(v), (1 + mu) * np.sin(v)), axis=-1) * np.pi / 4
    targets = points, tangents, charges
    sources = points[:3], tangents[:3], charges[:3] @ np.array([[1.0, 0.3, 0.8], [0.4, -0.2, 0.7]])
    integrate = (
        energy.relative_source_curve_energy if method == "relative" else energy.source_curve_energy
    )
    expected = integrate(*targets, source_curves=sources, radius=1, order=32)
    if sparse:
        from scipy.sparse import csr_array

        targets = (*targets[:2], csr_array(targets[2].reshape(-1, 2)))
        sources = (*sources[:2], csr_array(sources[2].reshape(-1, 3)))
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(len(args[0]))
        if len(calls) == 2:
            raise RuntimeError("test interruption")
        return integrate(*args, **kwargs)

    monkeypatch.setitem(
        run.__globals__,
        "relative_source_curve_energy" if method == "relative" else "source_curve_energy",
        interrupted,
    )
    path = tmp_path / "pairing.npz"
    with pytest.raises(RuntimeError, match="test interruption"):
        run(targets, sources, radius=1, order=32, checkpoint=path, method=method)
    with np.load(path) as saved:
        assert int(saved["next_curve"]) == 32
    actual = run(targets, sources, radius=1, order=32, checkpoint=path, method=method)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
    np.testing.assert_array_equal(
        run(targets, sources, radius=1, order=32, checkpoint=path, method=method), actual
    )
    assert calls == [32, 1, 1]
    changed = (*sources[:2], sources[2] * 1.01)
    with pytest.raises(ValueError, match="Changed curve-energy checkpoint"):
        run(targets, changed, radius=1, order=32, checkpoint=path, method=method)
    with pytest.raises(ValueError, match="Changed curve-energy checkpoint"):
        run(
            targets,
            sources,
            radius=1,
            order=32,
            checkpoint=path,
            method="chord" if method == "relative" else "relative",
        )
    # The same integrator evaluates arbitrary contracted fields.
    U = np.array([[0.5], [-0.3]])
    V = np.array([[1.0, -0.1], [0.3, 0.8], [-0.2, 0.7]])
    left = (*targets[:2], targets[2] @ U)
    right = (*sources[:2], sources[2] @ V)
    value = run(left, right, radius=1, order=32, method=method)
    np.testing.assert_allclose(value, U.T @ actual @ V, atol=2e-14)
    assert "33 / 33" in capsys.readouterr().out


@pytest.mark.parametrize(("all_fields", "prepared"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("state_key", ["reference_state", "steady"])
@pytest.mark.parametrize("native_degree", [0, 1])
@pytest.mark.parametrize("relative", [False, True])
def test_joint_potential_driver_saves_free_and_current_field_maps(
    energy, tmp_path, monkeypatch, all_fields, prepared, state_key, native_degree, relative
):
    """Include cross terms and an exactly zero tied-potential direction.

    Native degree and diagnostic moment degree deliberately differ.
    The moment test cannot accidentally redefine the physical trial.
    Analytic source tests cover the individual integration primitives.
    """
    import hashlib
    import json
    import runpy
    import sys

    directory = Path(energy.__file__).parent
    driver = runpy.run_path(str(directory / "weak_potential_energy.py"))["main"]
    reference, geometry_path, output = [
        tmp_path / f"{name}.npz" for name in ("reference", "geometry", "energy")
    ]
    state = np.array([0.6, -0.2, 0.9, 0.4, 0.7, -0.3])
    np.savez(
        reference,
        trial_upper_interface_start=3,
        trial_lower_potential_degree=native_degree,
        trial_projection=np.zeros((3 * native_degree, 3 * (1 - native_degree))),
        trial_lower_interface_coordinates=np.eye(3 * (1 - native_degree)),
        current_amplitudes=np.zeros((5, 2)),
        closed_log_amplitudes=np.zeros((5, 1)),
        coordinates=np.zeros((5, 1)),
        **({} if prepared else {state_key: state}),
    )
    np.savez(geometry_path, marker=1)
    reference.with_suffix(".json").write_text(
        json.dumps(
            dict(
                geometry=str(geometry_path),
                sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                provenance={
                    str(geometry_path): hashlib.sha256(geometry_path.read_bytes()).hexdigest()
                },
                **(
                    dict(
                        kind="magnetic-fields",
                        reference_sha256="independent-trial",
                        geometry_sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                    )
                    if prepared
                    else {}
                ),
            )
        )
    )
    mu, weights = roots_legendre(3)
    v = np.arange(8) * np.pi / 4
    s = np.sqrt(1 - mu[:, None] ** 2)
    points = INNER * np.stack(
        np.broadcast_arrays(s * np.cos(v), s * np.sin(v), mu[:, None]), axis=-1
    )
    tangents = INNER * np.stack(
        np.broadcast_arrays(-s * np.sin(v), s * np.cos(v), np.zeros((3, 1))), axis=-1
    )
    area = np.repeat(weights, 8) * np.pi / 4 * INNER**2
    Y = spherical_arrays(points.reshape(-1, 3), SHBasis(1, 1), include_gradient=False)[2]
    saved_sources = []

    def free_sources(trial, geometry, amplitudes, **options):
        from scipy.sparse import csr_array

        coeff, regional = driver.__globals__["lower_potential_coefficients"](
            trial, trial["projection"], amplitudes
        )
        scalar = Y @ (coeff if native_degree else regional)
        charges = area[:, None] * 2 / INNER**2 * scalar
        tests = spherical_arrays(
            points.reshape(-1, 3),
            SHBasis(options["degree"], options["degree"]),
            include_gradient=False,
        )[2]
        saved_sources.append(charges.reshape(3, 8, -1))
        return (
            points.reshape(-1, 3),
            tangents.reshape(-1, 3),
            csr_array(charges) if options["sparse"] else charges,
            tests.T @ (area[:, None] * scalar),
        )

    def tied_sources(trial, geometry, field, amplitudes, **options):
        # The second regular current has no tied scalar. Its current
        # still belongs in the full magnetic field, outside this block.
        charges = area[:, None] * (Y[:, [0, 1]] @ amplitudes[[0, 2]])
        saved_sources.append(charges.reshape(3, 8, -1))
        return points, tangents, saved_sources[-1]

    monkeypatch.setitem(driver.__globals__, "potential_sources", free_sources)
    monkeypatch.setitem(driver.__globals__, "lifting_sources", tied_sources)
    monkeypatch.setitem(driver.__globals__, "load_tube_geometry", lambda path: {})
    monkeypatch.setitem(driver.__globals__, "igrf_snapshot", lambda: None)
    args = [
        "weak_potential_energy.py",
        "--fields" if prepared else "--reference",
        str(reference),
        "--order",
        "3",
        "--longitudes",
        "8",
        "--degree",
        "2",
        "--relative-order" if relative else "--kernel-order",
        "32",
        "--tied-source-order",
        "3",
        "--output",
        str(output),
    ]
    args += (
        ["--all-potentials"]
        if all_fields
        else ["--columns", "0", "2", "--current-indices", "1", "2"]
    )
    if state_key == "steady":
        args += ["--state-key", state_key]
    monkeypatch.setattr(sys, "argv", args)
    driver()
    free = np.eye(3) if all_fields else np.column_stack((state[:3], np.eye(3)[:, [0, 2]]))
    tied = (
        np.eye(3)[:, [0, 2]]
        if all_fields
        else np.column_stack((np.r_[state[3:5], 0], [0, 0, state[-1]], np.eye(3)[:, [1, 2]]))
    )
    combined = np.concatenate(saved_sources, axis=-1)
    integrate = energy.relative_source_curve_energy if relative else energy.source_curve_energy
    expected = integrate(points, tangents, combined, radius=INNER, order=32)
    with np.load(output) as saved:
        np.testing.assert_allclose(saved["gram"], expected, atol=2e-14)
        np.testing.assert_array_equal(
            saved["potential_amplitudes"], np.pad(free, ((0, 0), (0, tied.shape[1])))
        )
        np.testing.assert_array_equal(saved["current_amplitudes"], np.pad(tied, ((0, 0), (3, 0))))
        if native_degree:
            np.testing.assert_array_equal(saved["harmonic_cross_free_indices"], np.arange(3))
        else:
            assert "harmonic_cross_free_indices" not in saved
        # Saved traces cover the requested energy degree, even with
        # NO native harmonics. Native-only moments lose cross terms.
        diagnostic = SHBasis(2, 2)
        np.testing.assert_array_equal(saved["tied_moment_degrees"], diagnostic.n)
        Ycheck = spherical_arrays(points.reshape(-1, 3), diagnostic, include_gradient=False)[2]
        np.testing.assert_allclose(
            saved["tied_source_moments"],
            Ycheck.T @ saved_sources[1].reshape(-1, tied.shape[1]),
            atol=1e-14,
        )
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["free_field_count"] == 3
    assert report["tied_field_count"] == tied.shape[1]
    assert not report["dynamic_solve"]


def test_poloidal_current_energy_matches_independent_radial_solution(monkeypatch):
    """A constant l=1 toroidal current has explicit radial integrals."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )
    from experiments.igrf.spectral_energy import poloidal_current_energy

    basis = SHBasis(1, 1, legendre_method="scipy")
    amplitudes = np.array([[1.0, -0.3], [0.2, 0.9], [-0.1, 0.4]])
    coefficients = np.zeros((1, 3, basis.coefficient_count, 2))
    coefficients[0, 2] = amplitudes

    def field(radius):
        regular = -(OUTER - radius) / 3
        irregular = -(radius**4 - INNER**4) / (12 * radius**3)
        return np.array([2 * (regular + irregular), 2 * regular - irregular])

    def integrand(radius):
        br, bcf = field(radius)
        return radius**2 * (br**2 + 2 * bcf**2)

    integral, error = quad(integrand, INNER, OUTER, epsabs=1e-13)
    assert error < 1e-13
    expected = (
        4 * np.pi / 3 * (integral + INNER**3 * field(INNER)[0] ** 2) * (amplitudes.T @ amplitudes)
    )
    gram, traces = poloidal_current_energy(
        basis.n, coefficients[:, 2], source="smooth", radial_order=16, green_order=12
    )
    np.testing.assert_allclose(gram, expected, rtol=3e-13, atol=3e-14)
    for index, radius in enumerate((INNER, OUTER)):
        np.testing.assert_allclose(
            traces[index], field(radius)[:, None, None] * amplitudes, atol=2e-14
        )


def test_zero_tangential_df_current_has_zero_poloidal_energy(monkeypatch):
    """Only j_df generates this part of the magnetic field."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )
    from experiments.igrf.spectral_energy import poloidal_current_energy

    basis = SHBasis(1, 1, legendre_method="scipy")
    coefficients = np.zeros((1, basis.coefficient_count, 1))
    gram, traces = poloidal_current_energy(
        basis.n, coefficients, source="smooth", radial_order=8, green_order=12
    )
    np.testing.assert_array_equal(gram, 0)
    np.testing.assert_array_equal(traces, 0)


@pytest.mark.parametrize("contracted", [False, True])
@pytest.mark.parametrize("state_key", ["reference_state", "steady"])
def test_complete_gap_driver_preserves_radial_measure_and_cross_terms(
    tmp_path, monkeypatch, contracted, state_key
):
    """The command integrates saved sphere forms, not their diagonals.

    Replace expensive source integration with a prescribed r^2 Gram;
    separate analytic current tests cover the physical shell operator.
    This checks the radial Jacobian, saved domain and coordinate maps.
    """
    import hashlib
    import json
    import runpy
    import sys

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    trial, geometry, source = [
        tmp_path / f"{name}.npz" for name in ("trial", "geometry", "source")
    ]
    output = tmp_path / "energy.json"
    coordinates = np.eye(5, 2)
    logarithmic = np.array([[0.0, 1.0]])
    np.savez(trial, current_amplitudes=coordinates[:, :1], **{state_key: np.array([0.7, -0.3])})
    np.savez(geometry, marker=1)
    np.savez(
        source,
        coordinates=coordinates,
        closed_log_coordinates=logarithmic,
        coefficients=np.zeros((1, 3, 3, 2)),
        degree=1,
        min_degree=1,
        current_degree=0,
        current_longitude_degree=0,
        **({"field_amplitudes": np.eye(2)} if contracted else {}),
    )
    hashes = {}
    for path in (trial, geometry, source):
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    source.with_suffix(".json").write_text(
        json.dumps(
            dict(
                options=dict(reference=str(trial), geometry=str(geometry)),
                sha256=hashes[str(source)],
                provenance=hashes,
            )
        )
    )
    driver = runpy.run_path(str(directory / "current_energy_check.py"))["main"]
    mixed = np.array([[2.0, -0.4], [-0.4, 0.8]])

    def sphere(geometry, radius, amplitudes, **options):
        np.testing.assert_array_equal(amplitudes, coordinates)
        np.testing.assert_array_equal(options["closed_log_amplitudes"], logarithmic)
        pairs = np.zeros((2, 2, 2, 2))
        pairs[0, 0] = radius**2 * mixed
        return pairs, np.zeros(2)

    monkeypatch.setitem(driver.__globals__, "load_tube_geometry", lambda path: {})
    monkeypatch.setitem(driver.__globals__, "current_shell_pairings", sphere)
    monkeypatch.setitem(
        driver.__globals__, "shell_current_moments", lambda *args, **kwargs: np.ones((3, 3, 2))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "current_energy_check.py",
            "--sources",
            str(source),
            "--state-key",
            state_key,
            "--radial-order",
            "4",
            "--orders",
            "6",
            "--longitudes",
            "8",
            "--moment-order",
            "8",
            "--all-currents",
            "--output",
            str(output),
        ],
    )
    if contracted:
        with pytest.raises(SystemExit, match="2"):
            driver()
        assert not output.exists()
        return
    driver()
    report = json.loads(output.read_text())
    assert not report["dynamic_solve"]
    assert not report["full_model_accepted"]
    with np.load(report["gap_results"][0]["matrix_path"]) as saved:
        np.testing.assert_allclose(
            saved["current_toroidal_energy"], (OUTER**3 - INNER**3) / 3 * mixed
        )
        np.testing.assert_array_equal(saved["current_coordinates"], coordinates)
        np.testing.assert_array_equal(saved["closed_log_coordinates"], logarithmic)
        assert saved["radial_weights"].sum() == pytest.approx(OUTER - INNER)


def test_energy_spectrum_checks_mixed_directions_without_modifying_form():
    """Positive diagonal entries do not establish positive energy."""
    import runpy

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    check = runpy.run_path(str(directory / "energy_block_convergence.py"))[
        "quadratic_form_spectrum"
    ]
    gram = np.array([[4.0, 5.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    original = gram.copy()
    report = check(gram)
    np.testing.assert_array_equal(gram, original)
    np.testing.assert_allclose(report["scaled_symmetric_eigenvalue_range"], [-1.0, 3.0])
    assert report["negative_eigenvalue_count"] == 1
    assert report["exact_zero_direction_count"] == 1
    assert check(np.zeros((2, 2)))["scaled_symmetric_eigenvalue_range"] is None
    gram[2, 0] = 1.0
    with pytest.raises(ValueError, match="zero-energy"):
        check(gram)


def test_lower_energy_embedding_retains_tied_cross_terms(energy):
    """Embedding inserts upper zeros, not omitted current energy."""
    import runpy

    functions = runpy.run_path(str(Path(energy.__file__).with_name("magnetic_energy.py")))
    ell = np.array([1, 2])
    coefficients = np.array([[2.0, -0.4, 0.3], [0.1, 0.2, -0.7]])
    norm = 4 * np.pi / (2 * ell + 1)
    gram = coefficients.T @ (
        (INNER * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * coefficients
    )
    moments = (norm * ell * (ell + 1))[:, None] * coefficients
    saved = dict(
        gram=gram,
        potential_amplitudes=np.array([[1.0, 0, 0], [0, 1, 0]]),
        current_amplitudes=np.array([[0.0, 0, 0], [0, 0, 1]]),
        source_moments=moments[:, :2],
        tied_source_moments=moments[:, 2:],
    )
    H, chi = functions["embed_lower_energy"](
        saved, ell, lower_count=2, upper_count=1, current_count=2
    )
    indices = [0, 1, 4]
    np.testing.assert_allclose(H[np.ix_(indices, indices)], gram)
    np.testing.assert_allclose(chi[:, indices], coefficients)
    np.testing.assert_array_equal(H[[2, 3]], 0)
    np.testing.assert_array_equal(H[:, [2, 3]], 0)
    for changed, message in (
        (dict(saved, tied_source_moments=moments[:1, 2:]), "trace degree"),
        (dict(saved, tied_moment_degrees=ell[::-1]), "harmonic ordering"),
    ):
        with pytest.raises(ValueError, match=message):
            functions["embed_lower_energy"](
                changed, ell, lower_count=2, upper_count=1, current_count=2
            )
    saved["current_amplitudes"][0, 2] = 0.1
    with pytest.raises(ValueError, match="unit-field"):
        functions["embed_lower_energy"](saved, ell, lower_count=2, upper_count=1, current_count=2)


def test_potential_energy_reuse_changes_only_current_axis_indices(energy):
    """An added FAC has zero tied scalar, not zero magnetic field."""
    from magnetic_energy import align_potential_form

    old = dict(
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(3),
        trial_lower_interface_coordinates=np.eye(2),
        trial_projection=np.zeros((1, 2)),
        coordinates=np.ones((5, 2)),
        lifting=np.arange(6).reshape(3, 2),
        current_amplitudes=np.eye(4),
        closed_log_amplitudes=np.ones((5, 1)),
        closed_log_longitude_degree=np.array(0),
    )
    new = dict(old, current_amplitudes=np.eye(7))
    saved = dict(
        gram=np.arange(25).reshape(5, 5),
        potential_amplitudes=np.column_stack((np.eye(2), np.zeros((2, 3)))),
        current_amplitudes=np.eye(5)[:, [0, 1, 0, 1, 4]],
        source_moments=np.ones((3, 2)),
        tied_source_moments=np.full((3, 3), 2.0),
    )
    saved["current_amplitudes"][:, :2] = 0
    actual = align_potential_form(saved, old, new, lower=True)
    expected = np.zeros((8, 5))
    expected[:2] = saved["current_amplitudes"][:2]
    expected[7] = saved["current_amplitudes"][4]
    np.testing.assert_array_equal(actual["current_amplitudes"], expected)
    for key in saved.keys() - {"current_amplitudes"}:
        np.testing.assert_array_equal(actual[key], saved[key])
    for key in ("lifting", "coordinates", "closed_log_amplitudes", "closed_log_longitude_degree"):
        with pytest.raises(ValueError, match="tied-potential source"):
            align_potential_form(saved, old, dict(new, **{key: old[key] + 1}), lower=True)
    # Equal current arrays do not imply equal scalar fields: this
    # flag determines whether the closed log FAC has a tied potential.
    for before, after in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="tied-potential source"):
            align_potential_form(
                saved,
                dict(old, closed_log_steady_lifting=before),
                dict(new, closed_log_steady_lifting=after),
                lower=True,
            )
    # Historical absence means the same unpaired field, not a new mode.
    unchanged = align_potential_form(
        saved, old, dict(new, closed_log_steady_lifting=False), lower=True
    )
    np.testing.assert_array_equal(unchanged["current_amplitudes"], expected)
    for key in (
        "trial_lower_interface_coordinates",
        "trial_upper_interface_start",
        "trial_projection",
    ):
        with pytest.raises(ValueError, match="identical scalar trial"):
            align_potential_form(saved, old, dict(new, **{key: old[key] + 1}), lower=True)
    independent_upper = dict(new, trial_upper_potential_coordinates=np.eye(7))
    reused = align_potential_form(saved, old, independent_upper, lower=True)
    for key in actual:
        np.testing.assert_array_equal(reused[key], actual[key])
    changed = saved["current_amplitudes"].copy()
    changed[2, 2] = 1
    with pytest.raises(ValueError, match="base/log"):
        align_potential_form(dict(saved, current_amplitudes=changed), old, new, lower=True)
    upper = dict(gram=np.eye(3), upper_coordinates=np.eye(3))
    aligned = align_potential_form(upper, old, new, lower=False)
    for key in upper:
        np.testing.assert_array_equal(aligned[key], upper[key])
    independent_lower = dict(
        new, trial_lower_interface_coordinates=np.eye(9), trial_upper_interface_start=9
    )
    reused = align_potential_form(upper, old, independent_lower, lower=False)
    for key in upper:
        np.testing.assert_array_equal(reused[key], upper[key])
    with pytest.raises(ValueError, match="identical scalar trial"):
        align_potential_form(upper, old, independent_upper, lower=False)


@pytest.mark.parametrize("change", [None, "opt-in", "geometry", "source", "reference", "report"])
def test_potential_reuse_checks_original_evidence_at_file_boundary(energy, tmp_path, change):
    """Equivalent arrays still require verified preparation records."""
    import hashlib
    import json

    from magnetic_energy import load_potential_form

    reference, form, source = (tmp_path / name for name in ("old.npz", "energy.npz", "field.py"))
    old = dict(trial_upper_potential_coordinates=np.eye(2))
    np.savez(reference, **old)
    source.write_text("# The recorded potential-field implementation.\n")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    reference.with_suffix(".json").write_text(
        json.dumps(dict(sha256=digest(reference), geometry="geometry"))
    )
    np.savez(form, gram=np.eye(2), upper_coordinates=np.eye(2))
    form.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(form),
                options=dict(reference=str(reference)),
                provenance={
                    str(reference): digest(reference),
                    str(reference.with_suffix(".json")): digest(reference.with_suffix(".json")),
                    str(source): digest(source),
                    "geometry": "geometry-hash",
                },
            )
        )
    )
    if change == "source":
        source.write_text("# Changed field implementation.\n")
    elif change == "reference":
        np.savez(reference, **old, changed=True)
    elif change == "report":
        reference.with_suffix(".json").write_text(
            reference.with_suffix(".json").read_text() + "\n"
        )
    options = dict(lower=False, reuse=change != "opt-in", provenance={})
    args = (
        form,
        old,
        "new-reference-hash",
        "changed-geometry" if change == "geometry" else "geometry-hash",
    )
    if change is not None:
        with pytest.raises(ValueError):
            load_potential_form(*args, **options)
    else:
        actual, _ = load_potential_form(*args, **options)
        np.testing.assert_array_equal(actual["gram"], np.eye(2))
        assert options["provenance"][str(reference)] == digest(reference)


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("contracted", [False, True])
@pytest.mark.parametrize("explicit_upper", [False, True])
def test_energy_trace_projection_preserves_native_harmonics(
    energy, geometry, lower, contracted, explicit_upper
):
    """Surface gradients reproduce independent known scalars."""
    import runpy

    functions = runpy.run_path(str(Path(energy.__file__).with_name("magnetic_energy.py")))
    coefficients = np.eye(SHBasis(4, 4).coefficient_count)[:, :2]
    degree, longitude = (6, 3) if explicit_upper else (16, 12)
    upper_count = SHBasis(degree, degree).coefficient_count + 4 * (2 * longitude + 1)
    trial = dict(
        lower_potential_harmonics=coefficients,
        lower_potential_harmonic_degree=4,
        upper_interface_start=2,
        lower_interface_intervals=2,
        projection=np.zeros((1, 1)),
        upper_interface_radial_degree=2,
        upper_potential_coordinates=np.eye(upper_count)[:, :2],
    )
    if explicit_upper:
        trial.update(upper_potential_degree=degree, upper_interface_longitude_degree=longitude)
    amplitudes = np.array([[2.0, -0.4, 0.1], [-1.0, 0.2, 0.5]]) if contracted else None
    actual = functions["free_potential_harmonics"](
        trial,
        geometry,
        SHBasis(4, 4, legendre_method="scipy"),
        lower=lower,
        order=20,
        longitudes=48,
        amplitudes=amplitudes,
    )
    np.testing.assert_allclose(
        actual, coefficients if amplitudes is None else coefficients @ amplitudes, atol=2e-10
    )


def test_energy_trace_projection_splits_local_potential_knots(energy, geometry, monkeypatch):
    """Recover the analytic l=1 mode of a C2 piecewise scalar."""
    import magnetic_energy as assembly

    knot = 0.37
    z0 = knot * np.sqrt(1 - INNER / OUTER)

    def traces(h, geometry, table, projection, **kwargs):
        n = table["points"] / INNER
        slope = 3 * np.maximum(n[:, 2] - z0, 0) ** 2
        gradient = slope[:, None] * (np.array([0, 0, 1]) - n[:, 2, None] * n) / INNER
        return None, gradient[..., None]

    monkeypatch.setattr(assembly, "lower_potential_traces", traces)
    trial = dict(
        upper_interface_start=1,
        lower_potential_degree=0,
        lower_interface_intervals=2,
        lower_closed_knots=np.array([knot]),
        projection=None,
    )
    actual = assembly.free_potential_harmonics(
        trial,
        geometry,
        SHBasis(1, 0, legendre_method="scipy"),
        lower=True,
        order=12,
        longitudes=16,
    )
    # Y10=z, so c10=(3/2)*integral_z0^1 z*(z-z0)^3 dz.
    expected = 1.5 * ((1 - z0) ** 5 / 5 + z0 * (1 - z0) ** 4 / 4)
    np.testing.assert_allclose(actual, [[expected]], rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize("lower_pairing_complete", [False, True])
def test_mixed_energy_band_matches_independent_volume_integral(energy, lower_pairing_complete):
    """Integrate div-free fields, not the assembled energy identity."""
    from energy_band_check import magnetic_energy_band

    rng = np.random.default_rng(51)
    ell = np.array([1, 3, 5])
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    chi, upper_free, upper_tied, current = rng.normal(size=(4, 3, 2))
    upper_total = upper_free + upper_tied
    # br=r^2 and bcf=4*r^2/N give div(b)=0 in the gap. Below a,
    # use the regular harmonic continuation of the same normal field.
    boundary = np.empty((2, 2, 3, 2))
    for k, radius in enumerate((INNER, OUTER)):
        boundary[k, 0] = radius**2 * current
        boundary[k, 1] = 4 * radius**2 / N[:, None] * current
    weights = norm * ((1 + 16 / N) * (OUTER**7 - INNER**7) / 7 + INNER**7 / ell)
    current_energy = current.T @ (weights[:, None] * current)
    actual = magnetic_energy_band(
        ell,
        chi,
        upper_free,
        upper_total,
        boundary,
        current_energy,
        lower_pairing_complete=lower_pairing_complete,
    )

    U = upper_total - OUTER * boundary[1, 1]
    irregular = (ell / (2 * ell + 1) * INNER ** (ell + 1))[:, None] * chi
    regular = (U - OUTER ** (-ell - 1)[:, None] * irregular) / OUTER ** ell[:, None]

    def total_field(radius):
        br = ell[:, None] * radius ** (ell - 1)[:, None] * regular
        br -= (ell + 1)[:, None] * radius ** (-ell - 2)[:, None] * irregular
        cf = radius ** (ell - 1)[:, None] * regular + radius ** (-ell - 2)[:, None] * irregular
        return br + radius**2 * current, cf + (4 * radius**2 / N)[:, None] * current

    z, w = roots_legendre(64)
    r, dr = INNER + (OUTER - INNER) * (z + 1) / 2, (OUTER - INNER) * w / 2
    expected = np.zeros((2, 2))
    for radius, weight in zip(r, dr, strict=True):
        br, cf = total_field(radius)
        expected += (
            weight * radius**2 * (br.T @ (norm[:, None] * br) + cf.T @ ((norm * N)[:, None] * cf))
        )
    br, _ = total_field(INNER)
    expected += br.T @ ((INNER**3 * norm / ell)[:, None] * br)
    expected -= chi.T @ ((INNER * norm * N / (2 * ell + 1))[:, None] * chi)
    expected -= upper_free.T @ ((OUTER * norm * ell)[:, None] * upper_free)
    if lower_pairing_complete:
        # This surface term is already present in the all-band source
        # form. The new band must not supply it a second time.
        pairing = chi.T @ ((INNER**4 * norm)[:, None] * current)
        expected += pairing + pairing.T
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)


def test_mixed_energy_band_does_not_count_complete_upper_free_energy_twice(energy):
    """An already source-integrated free upper field needs no tail."""
    from energy_band_check import magnetic_energy_band

    ell = np.array([3, 7])
    upper = np.array([[1.0, 0.2], [0.3, -0.4]])
    actual = magnetic_energy_band(
        ell, np.zeros_like(upper), upper, upper, np.zeros((2, 2, 2, 2)), np.zeros((2, 2))
    )
    np.testing.assert_allclose(actual, 0, atol=2e-15)


@pytest.mark.parametrize("changed", [False, True])
def test_completed_energy_band_verifies_parent_current_preparation(energy, tmp_path, changed):
    """Inherited inputs must be matched through the recorded parent."""
    import hashlib
    import json

    from energy_band_check import current_energy_hash

    parent = tmp_path / "parent.npz"
    np.savez(parent, H=np.eye(2))
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    parent.with_suffix(".json").write_text(
        json.dumps(dict(sha256=digest, provenance={"current.npz": "current hash"}, options={}))
    )
    report = dict(options=dict(base_energy=str(parent)), provenance={str(parent): digest})
    provenance = {}
    if changed:
        np.savez(parent, H=2 * np.eye(2))
        with pytest.raises(ValueError, match="Changed parent"):
            current_energy_hash(report, "current.npz", provenance)
    else:
        assert current_energy_hash(report, "current.npz", provenance) == "current hash"
        assert provenance[str(parent)] == digest
        assert "current.npz" not in report["provenance"]


@pytest.mark.parametrize("metadata_format", ["legacy", "fields", "mixed"])
@pytest.mark.parametrize(
    "changed", [None, "geometry", "trial", "potential", "current", "contents"]
)
def test_energy_comparison_checks_physical_fields(tmp_path, monkeypatch, changed, metadata_format):
    """Compare free/current field maps and the physical geometry."""
    import hashlib
    import json
    import runpy
    import sys

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    sources = [tmp_path / f"block-{i}.npz" for i in range(2)]
    for i, path in enumerate(sources):
        potential, current = np.eye(2), np.eye(2)
        if changed == "potential":
            potential[0, 1] = i
        elif changed == "current":
            current[0, 1] = i
        np.savez(path, gram=np.eye(2), current_amplitudes=current, potential_amplitudes=potential)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        trial = f"trial-{i if changed == 'trial' else 0}"
        geometry = f"geometry-{i if changed == 'geometry' else 0}"
        report = dict(sha256=digest)
        if metadata_format == "fields" or (metadata_format == "mixed" and i == 1):
            # No old solution or field-definition file needs reopening.
            report.update(
                options=dict(reference=None, fields="absent-fields.npz"),
                reference_sha256=trial,
                geometry_sha256=geometry,
            )
        else:
            report.update(
                options=dict(reference="trial", geometry="geometry"),
                provenance=dict(trial=trial, geometry=geometry),
            )
        path.with_suffix(".json").write_text(json.dumps(report))
        if changed == "contents" and i == 1:
            np.savez(
                path,
                gram=2 * np.eye(2),
                current_amplitudes=current,
                potential_amplitudes=potential,
            )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energy_block_convergence.py",
            "--key",
            "gram",
            "--sources",
            *(str(path) for path in sources),
            "--output",
            str(tmp_path / "comparison.json"),
        ],
    )
    main = runpy.run_path(str(directory / "energy_block_convergence.py"))["main"]
    if changed:
        with pytest.raises(SystemExit, match="2"):
            main()
        assert not (tmp_path / "comparison.json").exists()
    else:
        main()
        report = json.loads((tmp_path / "comparison.json").read_text())
        assert report["rows"][1]["relative_matrix_change"] == 0
        assert not report["full_model_accepted"]


def test_complete_energy_driver_reuses_traces_and_keeps_current_pairings(
    energy, tmp_path, monkeypatch
):
    """A new upper self form must not replace any current cross term."""
    import hashlib
    import json
    import runpy
    import sys

    main = runpy.run_path(str(Path(energy.__file__).with_name("magnetic_energy.py")))["main"]
    reference, geometry_path, lower_path, current_path, upper_path = (
        tmp_path / f"{name}.npz" for name in ("trial", "geometry", "lower", "current", "upper")
    )
    np.savez(geometry_path, marker=1)
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    coordinates = np.eye(2)
    np.savez(
        reference,
        current_amplitudes=coordinates,
        coordinates=np.zeros((350, 2)),
        closed_log_amplitudes=np.zeros((5, 0)),
        closed_log_longitude_degree=0,
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.eye(1),
    )
    reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    reference.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=reference_hash,
                geometry=str(geometry_path),
                provenance={str(geometry_path): geometry_hash},
            )
        )
    )
    ell = np.asarray(SHBasis(1, 1).n)
    norm = 4 * np.pi / (2 * ell + 1)
    chi = np.array([[1.0, 0, 0.1, 0], [0, 1, 0, 0.2], [0, 0, 0, 0]])
    metric = INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    moments = (norm * ell * (ell + 1))[:, None] * chi
    np.savez(
        lower_path,
        gram=chi.T @ (metric[:, None] * chi),
        potential_amplitudes=np.column_stack((np.eye(2), np.zeros((2, 2)))),
        current_amplitudes=np.column_stack((np.zeros((2, 2)), np.eye(2))),
        source_moments=moments[:, :2],
        tied_source_moments=moments[:, 2:],
    )
    lower_hash = hashlib.sha256(lower_path.read_bytes()).hexdigest()
    lower_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=lower_hash,
                options=dict(reference=str(reference), all_potentials=True, degree=1),
                provenance={
                    str(reference): reference_hash,
                    str(reference.with_suffix(".json")): hashlib.sha256(
                        reference.with_suffix(".json").read_bytes()
                    ).hexdigest(),
                    str(geometry_path): geometry_hash,
                },
            )
        )
    )
    # Independent solenoidal current field: Br=r^2, Bcf=2*r^2.
    amplitudes = np.eye(3)[:, :2]
    boundary = np.stack(
        [np.array([r * r * amplitudes, 2 * r * r * amplitudes]) for r in (INNER, OUTER)]
    )
    J = np.eye(2) * norm[0] * (INNER**7 + 9 * (OUTER**7 - INNER**7) / 7)
    np.savez(
        current_path,
        current_coordinates=coordinates,
        closed_log_coordinates=np.zeros((1, 2)),
        bands=[[1, 1]],
        band_0_boundary=boundary,
        current_energy=J,
    )
    current_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(current_path.read_bytes()).hexdigest(),
                reference_sha256=reference_hash,
                geometry_sha256=geometry_hash,
                options=dict(reference=str(reference)),
                provenance={
                    str(reference): reference_hash,
                    str(reference.with_suffix(".json")): hashlib.sha256(
                        reference.with_suffix(".json").read_bytes()
                    ).hexdigest(),
                    str(geometry_path): geometry_hash,
                },
            )
        )
    )
    free_upper = np.array([[0.0], [0.0], [1.0]])
    upper_metric = OUTER * norm[0]
    np.savez(upper_path, gram=np.array([[1.2 * upper_metric]]), upper_coordinates=np.eye(1))
    upper_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(upper_path.read_bytes()).hexdigest(),
                reference_sha256=reference_hash,
                geometry_sha256=geometry_hash,
                options=dict(reference=str(reference)),
                provenance={
                    str(reference): reference_hash,
                    str(reference.with_suffix(".json")): hashlib.sha256(
                        reference.with_suffix(".json").read_bytes()
                    ).hexdigest(),
                    str(geometry_path): geometry_hash,
                },
            )
        )
    )
    monkeypatch.setitem(main.__globals__, "load_tube_geometry", lambda _: {})
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(main.__globals__, "free_potential_harmonics", lambda *a, **k: free_upper)
    monkeypatch.setitem(
        main.__globals__, "potential_source_moments", lambda *a, **k: (None, np.zeros((3, 25)))
    )
    original, replaced = tmp_path / "baseline.npz", tmp_path / "replaced.npz"
    base = [
        "magnetic_energy.py",
        "--reference",
        str(reference),
        "--lower-energy",
        str(lower_path),
        "--current-energy",
        str(current_path),
        "--degree",
        "1",
        "--order",
        "4",
        "--source-order",
        "4",
        "--longitudes",
        "8",
    ]
    monkeypatch.setattr(sys, "argv", [*base, "--output", str(original)])
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base,
            "--lower-traces",
            str(original),
            "--upper-free-energy",
            str(upper_path),
            "--output",
            str(replaced),
        ],
    )
    main()
    with np.load(original) as a, np.load(replaced) as b:
        np.testing.assert_array_equal(a["lower_jump"], b["lower_jump"])
        np.testing.assert_array_equal(a["upper_trace"], b["upper_trace"])
        np.testing.assert_allclose(a["upper_trace"][:, 3:], -OUTER * boundary[1, 1])
        difference = b["H"] - a["H"]
        expected = np.zeros((5, 5))
        expected[2, 2] = 0.2 * upper_metric
        np.testing.assert_allclose(difference, expected, atol=1e-14)


@pytest.mark.parametrize("overlap", [False, True])
def test_poloidal_band_driver_checks_sources_and_exact_field_embedding(
    tmp_path, monkeypatch, overlap
):
    """Separate new harmonic energy from interpolation/source errors."""
    import hashlib
    import json
    import runpy
    import sys

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    driver = runpy.run_path(str(directory / "poloidal_energy.py"))["main"]
    source, previous, geometry_path, output = [
        tmp_path / f"{name}.npz" for name in ("source", "previous", "geometry", "energy")
    ]
    np.savez(geometry_path, marker=1)
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    amplitudes = np.eye(2)[:, [1]]
    np.savez(
        previous,
        current_energy=np.diag([3.0, 4.0]),
        current_coordinates=np.eye(2),
        closed_log_coordinates=np.array([[0.0, 2.0]]),
        bands=[[1, 2 if overlap else 1]],
    )
    previous.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                reference_sha256="unchanged trial",
                geometry_sha256=geometry_hash,
            )
        )
    )
    np.savez(
        source,
        coordinates=amplitudes,
        closed_log_coordinates=np.array([[2.0]]),
        field_amplitudes=amplitudes,
        min_degree=2,
        degree=2,
        coefficients=np.ones((1, 3, 5, 1)),
        current_degree=0,
        current_longitude_degree=0,
    )
    source.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                options=dict(
                    reference="trial", geometry=str(geometry_path), source_order=6, longitudes=8
                ),
                provenance={"trial": "unchanged trial", str(geometry_path): geometry_hash},
            )
        )
    )
    orders = []

    def moments(geometry, basis, radius, **options):
        np.testing.assert_array_equal(options["coordinates"], amplitudes)
        np.testing.assert_array_equal(options["closed_log_coordinates"], [[2.0]])
        orders.append(options["order"])
        result = np.ones((3, basis.coefficient_count, 1))
        result[1:] /= np.sqrt(OUTER - radius)
        return result

    monkeypatch.setitem(driver.__globals__, "shell_current_moments", moments)
    monkeypatch.setitem(driver.__globals__, "load_tube_geometry", lambda path: {})
    monkeypatch.setitem(
        driver.__globals__,
        "poloidal_current_energy",
        lambda *a, **kw: (np.array([[0.2]]), np.zeros((2, 2, 5, 1))),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "poloidal_energy.py",
            "--sources",
            str(source),
            "--radial-order",
            "4",
            "--green-order",
            "8",
            "--reference-current-field",
            str(previous),
            "--check-radii",
            "1.1",
            "1.25",
            "--check-source-order",
            "8",
            "--output",
            str(output),
        ],
    )
    if overlap:
        with pytest.raises(SystemExit, match="2"):
            driver()
        assert not output.exists()
        return
    driver()
    assert orders == [6, 8, 6, 8]
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["field_amplitudes"], amplitudes)
        np.testing.assert_allclose(saved["refined_current_energy"], [[4.2]])
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["current_band_increment"]["added_self_energy_fraction"] == pytest.approx(
        [0.2 / 4.2]
    )
    for check in report["rows"][0]["source_checks"]:
        np.testing.assert_allclose(check["relative_interpolation_error"], 0)
        np.testing.assert_allclose(check["relative_source_order_change"], 0)
