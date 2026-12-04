"""Endpoint fluxes, grazing sources and boundary kernels."""

import numpy as np
import pytest
from kompe.math import backend_context
from scipy.special import eval_legendre, lpmv
from scripts.tools.check_igrf_boundary_field import (
    _endpoint_series,
    curl_free_sheet_kernel,
    curl_free_sheet_potential,
    endpoint_coordinates,
    endpoint_current_field,
    endpoint_rule,
    endpoint_sources,
    prepare_endpoint_geometry,
    radial_current_kernel,
    sheet_potential_kernel,
)
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import radial_return_field
from scripts.tools.check_igrf_volume_field import ray_volume_rule

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("repeats", [11, 1025])
def test_endpoint_series_reuses_angles_without_changing_the_polynomial(repeats):
    """Compare grouped and direct tensor-polynomial evaluations."""
    from numpy.polynomial import chebyshev as cheb

    rng = np.random.default_rng(391)
    coefficients = rng.normal(size=(7, 8, 7)) + 1j * rng.normal(size=(7, 8, 7))
    orders = np.fft.fftfreq(8, 1 / 8)
    angle = np.repeat([0.0, 0.3, 0.7, np.pi / 2], repeats)
    longitude = rng.uniform(0, 2 * np.pi, len(angle))
    expected = np.einsum(
        "pk,kvc,pv->pc",
        cheb.chebvander(4 * angle / np.pi - 1, 6),
        coefficients,
        np.exp(1j * longitude[:, None] * orders),
    ).real
    np.testing.assert_allclose(
        _endpoint_series(coefficients, orders, angle, longitude), expected, rtol=2e-13, atol=5e-14
    )


@pytest.mark.parametrize("radius", [INNER, OUTER, 2.3])
def test_cf_scalar_green_gradient_is_the_current_kernel(radius):
    """Differentiate the scalar, including its radius scaling."""
    points = np.array([[1.0, 0.3, -0.2], [0.2, -0.4, 1.0]])
    points *= radius / np.linalg.norm(points, axis=-1)[:, None]
    sources = np.array([[-0.2, 0.4, 0.9], [0.5, 0.5, -0.7]])
    step = radius * 1e-5
    actual = np.stack(
        [
            (
                curl_free_sheet_potential(points + step * e, sources)
                - curl_free_sheet_potential(points - step * e, sources)
            )
            / (2 * step)
            for e in np.eye(3)
        ],
        axis=-1,
    )
    expected = curl_free_sheet_kernel(points, sources, radius=radius)
    np.testing.assert_allclose(actual, expected, atol=2e-11 / radius, rtol=2e-9)


@pytest.mark.parametrize("angle", [0.23, 1.1])
@pytest.mark.parametrize("longitude_order", [None, 23])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("source_logarithm", [False, True])
def test_logarithmic_endpoint_weights_match_an_exact_rectangle_integral(
    angle, longitude_order, graded, source_logarithm
):
    """Integrate -log(distance) at an undisplaced corner singularity."""
    q, weights, correction = endpoint_rule(
        angle,
        0.7,
        order=16,
        logarithmic=True,
        longitude_order=longitude_order,
        angle_breakpoints=[0.02, 0.12, 0.4, 0.9, 1.4] if graded else (),
        source_logarithm=source_logarithm,
    )
    distance = np.linalg.norm(q - np.array([angle, 0.7]), axis=-1)

    def primitive(a, b):
        return (
            a * b * np.log(np.hypot(a, b))
            - 1.5 * a * b
            + 0.5 * a * a * np.arctan(b / a)
            + 0.5 * b * b * np.arctan(a / b)
        )

    exact = -2 * (primitive(angle, np.pi) + primitive(np.pi / 2 - angle, np.pi))
    ordinary = -np.log(distance) @ weights
    corrected = ordinary + correction.sum()
    assert abs(corrected - exact) < 2e-12
    if not graded:
        assert abs(ordinary - exact) > 1e-7


@pytest.mark.parametrize("angle", [0.3, 1.54, np.pi / 2])
def test_closed_log_source_grading_integrates_its_endpoint_without_a_cutoff(angle):
    """The exact source moment is integral_0^1 log(1-rho) drho=-1.

    rho=sin(angle)^2, so d(rho)=sin(2*angle) dangle. The new
    quadrature changes its integration coordinates, not that density
    or the full closed-source interval. No Green field is used here.
    """
    errors = []
    for order in (16, 32):
        q, weights = endpoint_rule(
            angle, 0.7, order=order, normal_coordinate="sin", source_logarithm=True
        )
        density = np.sin(2 * q[:, 0]) * 2 * np.log(np.cos(q[:, 0]))
        errors.append(abs(density @ weights + 2 * np.pi))
        np.testing.assert_allclose(weights.sum(), np.pi**2, rtol=0, atol=3e-13)
    assert errors[1] < errors[0] / 100
    assert errors[1] < 3e-10


@pytest.mark.parametrize("radius", [INNER, OUTER, 2.3])
def test_cf_surface_kernel_preserves_radius_and_inverse_laplacian(radius):
    """For flux density n_x, K_cf=grad_Omega(n_x)/(2*r)."""
    from scipy.special import roots_legendre

    mu, w = roots_legendre(20)
    longitude = np.arange(48) * 2 * np.pi / 48
    z, v = np.broadcast_arrays(mu[:, None], longitude)
    n = np.stack(
        (np.sqrt(1 - z * z) * np.cos(v), np.sqrt(1 - z * z) * np.sin(v), z), axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(w, 48) * 2 * np.pi / 48
    kernel = curl_free_sheet_kernel([[0, 0, radius]], radius * n, radius=radius)[0]
    actual = np.einsum("pc,p,p->c", kernel, n[:, 0], weights)
    np.testing.assert_allclose(actual, [1 / (2 * radius), 0, 0], atol=2e-15)


def test_potential_kernel_is_the_untruncated_secs_field_and_its_scalar_gradient():
    """Independent SECS formula, units and scalar-potential sign."""
    from kompe.constants import MU0
    from kompe.secs.kernels import magnetic_field_matrices

    points = np.array([[1.17, 0.2, -0.31], [-0.5, 0.4, 1.25]])
    poles = np.array([[0.2, 0.3, 0.9], [-0.4, 0.8, -0.2]])
    poles *= INNER / np.linalg.norm(poles, axis=-1)[:, None]
    r = np.linalg.norm(points, axis=-1)
    lat, lon = (
        np.rad2deg(np.arcsin(points[:, 2] / r)),
        np.rad2deg(np.arctan2(points[:, 1], points[:, 0])),
    )
    plat, plon = (
        np.rad2deg(np.arcsin(poles[:, 2] / INNER)),
        np.rad2deg(np.arctan2(poles[:, 1], poles[:, 0])),
    )
    with backend_context("numpy"):
        east, north, radial = magnetic_field_matrices(lat, lon, r, plat, plon, source_radius=INNER)
    n = points / r[:, None]
    ep = np.stack((-np.sin(np.deg2rad(lon)), np.cos(np.deg2rad(lon)), np.zeros(2)), axis=-1)
    en = np.cross(n, ep)
    expected = (
        -(
            ep[:, None] * east[..., None]
            + en[:, None] * north[..., None]
            + n[:, None] * radial[..., None]
        )
        / MU0
    )
    actual = sheet_potential_kernel(points, poles)
    np.testing.assert_allclose(actual[..., :3], expected, rtol=2e-14, atol=2e-16)
    step = 1e-5
    gradient = np.stack(
        [
            (
                sheet_potential_kernel(points + step * e, poles)[..., 3]
                - sheet_potential_kernel(points - step * e, poles)[..., 3]
            )
            / (2 * step)
            for e in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(actual[..., :3], gradient, rtol=2e-9, atol=2e-11)


def test_potential_kernel_explicit_gap_trace_has_the_required_current_jump():
    """No displaced sphere or regularization in a one-sided trace."""
    from kompe.constants import MU0
    from kompe.secs.kernels import magnetic_field_matrices
    from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel

    points = np.array([[INNER, 0, 0]])
    poles = np.array([[0, INNER, 0]])
    with backend_context("numpy"):
        e, n, r = magnetic_field_matrices([0], [0], INNER, [0], [90], source_radius=INNER)
    # Kompe explicitly returns the BELOW trace at the source radius.
    below = -np.stack((r, e, n), axis=-1) / MU0
    above = sheet_potential_kernel(points, poles, inner_trace=True)[..., :3]
    Kcf = curl_free_sheet_kernel(points, poles)
    np.testing.assert_allclose(above - below, Kcf, atol=2e-16)


@pytest.mark.parametrize("radius", [INNER, OUTER])
def test_rotated_boundary_points_do_not_become_out_of_domain_by_norm_roundoff(radius):
    """Integrate at sphere points; reject genuinely outside points."""
    normal = np.array([0.23, -0.51, 0.81])
    normal /= np.linalg.norm(normal)
    point = radius * normal
    y, w = ray_volume_rule(point, order=24, longitudes=48)
    volume = np.sum(
        4 * np.pi * np.linalg.norm(w, axis=-1) * np.linalg.norm(y - point, axis=-1) ** 2
    )
    np.testing.assert_allclose(volume, 4 * np.pi / 3 * (OUTER**3 - INNER**3), rtol=2e-11)
    outside = (radius + (-1 if radius == INNER else 1) * 1e-8) * normal
    with pytest.raises(ValueError, match="between the two spheres"):
        ray_volume_rule(outside, order=8, longitudes=16)


@pytest.mark.parametrize("angle", [0, 0.031, 0.8, np.pi / 2])
@pytest.mark.parametrize("normal_coordinate", ["angle", "sin", "cos"])
@pytest.mark.parametrize("longitude_order", [None, 19])
@pytest.mark.parametrize("graded", [False, True])
def test_endpoint_rule_preserves_the_complete_source_rectangle(
    angle, normal_coordinate, longitude_order, graded
):
    """Retain source area across kernel splits and periodic seams."""
    labels, weights = endpoint_rule(
        angle,
        1.37,
        order=12,
        normal_coordinate=normal_coordinate,
        longitude_order=longitude_order,
        angle_breakpoints=[0.001, 0.003, 0.01, 0.08, 0.3, 0.9, 1.5] if graded else (),
    )
    np.testing.assert_allclose(weights.sum(), np.pi**2, atol=2e-14)
    np.testing.assert_allclose(weights @ labels[:, 0], np.pi**3 / 4, atol=3e-14)
    np.testing.assert_allclose(weights @ labels[:, 1], 1.37 * np.pi**2, atol=3e-14)
    assert np.all(weights > 0)
    assert np.all(np.linalg.norm(labels - [angle, 1.37], axis=-1) > 0)


@pytest.mark.parametrize("normal_coordinate", ["angle", "sin", "cos"])
@pytest.mark.parametrize("extent", [0.04, 0.7, np.pi])
def test_endpoint_rule_integrates_a_local_source_rectangle(normal_coordinate, extent):
    """Retain the integration domain across periodic seams."""
    labels, weights = endpoint_rule(
        0.4,
        6.2,
        order=12,
        normal_coordinate=normal_coordinate,
        angle_bounds=(0.1, 0.8),
        longitude_extent=extent,
    )
    area = 2 * extent * 0.7
    np.testing.assert_allclose(weights.sum(), area, atol=2e-14)
    np.testing.assert_allclose(weights @ labels[:, 0], area * 0.45, atol=2e-14)
    np.testing.assert_allclose(weights @ labels[:, 1], area * 6.2, atol=3e-14)
    assert np.all(abs(labels[:, 1] - 6.2) < extent)


def test_relative_endpoint_rule_preserves_sub_ulp_offsets_and_weights():
    """Local Duffy nodes keep their offsets before adding the origin."""
    label = np.array([2e-7, 0.2])
    options = dict(order=16, normal_coordinate="cos", angle_bounds=(0, 3e-7))
    absolute, weights = endpoint_rule(*label, **options)
    offsets, relative_weights = endpoint_rule(*label, **options, relative=True)
    np.testing.assert_array_equal(offsets + label, absolute)
    np.testing.assert_array_equal(relative_weights, weights)
    rounded = absolute[:, 1] == label[1]
    assert np.any(rounded)
    assert np.all(offsets[rounded, 1] != 0)


@pytest.mark.parametrize("normal_coordinate", ["angle", "sin", "cos"])
def test_endpoint_rule_retains_source_moments_across_spline_panels(normal_coordinate):
    """Panel subdivision changes quadrature, not the source domain."""
    moments = np.zeros(3)
    edges = np.array([0.0, 0.13, 0.55, 0.96, np.pi / 2])
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        labels, weights = endpoint_rule(
            np.clip(0.37, left, right),
            1.37,
            order=12,
            normal_coordinate=normal_coordinate,
            angle_bounds=(left, right),
        )
        assert np.all((labels[:, 0] > left) & (labels[:, 0] < right))
        assert np.all(weights > 0)
        moments += weights @ np.column_stack((np.ones(len(labels)), labels))
    np.testing.assert_allclose(moments, [np.pi**2, np.pi**3 / 4, 1.37 * np.pi**2], atol=3e-14)


def test_endpoint_kernel_matches_the_independently_tested_sheet_returns():
    """Keep the current direction, kernel and 4*pi consistent."""
    lower = INNER * np.array([[1, 0, 0], [0, 1, 0]])
    upper = OUTER * np.array([[0, 0, 1], [1, 0, 0]])
    point = np.array([1.2, 0.1, 0.3])
    actual = radial_current_kernel(point, lower, INNER) + radial_current_kernel(
        point, upper, OUTER
    )
    np.testing.assert_allclose(
        actual, radial_return_field(point[None], lower, upper)[:, 0] / (4 * np.pi)
    )


@pytest.mark.parametrize(("radius", "region"), [(INNER, "closed"), (INNER, "cap"), (OUTER, "cap")])
def test_prepared_dipole_endpoints_and_signed_flux_match_exact_geometry(radius, region):
    """Check actual traced positions and flux, not magnetic fitting."""
    with backend_context("numpy"):
        geometry = prepare_endpoint_geometry(dipole, radius, region, degree=20, longitudes=8)
        angle = np.array([0.017, 0.139, 0.51, 0.942, 1.53])
        longitude = np.array([0.13, 1.23, 2.87, 3.95, 6.01])
        x, flux = endpoint_sources(
            geometry, angle, longitude, radial_degree=2, longitude_degree=2, cap_profile="grazing"
        )
    u, du = endpoint_coordinates(region, angle)
    mu = np.sqrt(1 - radius / u)
    reference = radius * np.stack(
        (np.sqrt(radius / u) * np.cos(longitude), np.sqrt(radius / u) * np.sin(longitude), mu),
        axis=-1,
    )
    np.testing.assert_allclose(x[:, 0], reference, atol=3e-9, rtol=2e-9)
    reference[:, 2] *= -1
    np.testing.assert_allclose(x[:, 1], reference, atol=3e-9, rtol=2e-9)
    alpha = source_profile(region, u, longitude, 2, 2, cap_profile="grazing")
    expected = du[:, None] * alpha / u[:, None] ** 2
    np.testing.assert_allclose(flux[:, 0], expected, atol=3e-10, rtol=2e-9)
    np.testing.assert_allclose(flux[:, 1], -expected, atol=3e-10, rtol=2e-9)


def test_grazing_flux_is_finite_without_capping_alpha_or_losing_polar_sources():
    """Cancel the Jacobian singularity algebraically, including zero."""
    with backend_context("numpy"):
        geometry = prepare_endpoint_geometry(dipole, OUTER, "cap", degree=12, longitudes=8)
        labels, weights = endpoint_rule(0, 0.43, order=12)
        _, flux = endpoint_sources(
            geometry,
            labels[:, 0],
            labels[:, 1],
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )
        _, limit = endpoint_sources(
            geometry,
            [0, 1e-12, 0.5],
            [0.2, 0.2, 0.2],
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )
    np.testing.assert_allclose(
        weights @ flux[..., 0], np.array([1, -1]) * 4 * np.pi / OUTER, rtol=2e-9
    )
    np.testing.assert_allclose(limit[:2, 0, 0], 2 / OUTER, rtol=2e-9)


@pytest.mark.parametrize("radius", [INNER, OUTER])
def test_boundary_endpoint_field_converges_to_exact_dipole_continuation(radius):
    """Evaluate on the source sphere, not at an offset probe."""
    angle, longitude = 0.511, 0.37
    u, _ = endpoint_coordinates("cap", angle)
    n = np.array(
        [
            np.sqrt(radius / u) * np.cos(longitude),
            np.sqrt(radius / u) * np.sin(longitude),
            np.sqrt(1 - radius / u),
        ]
    )
    point = radius * n
    expected = np.cross([0, 0, 1], point) * (
        2 / (3 * radius**3) if radius == INNER else 1 / (3 * radius**3)
    )
    with backend_context("numpy"):
        geometries = [prepare_endpoint_geometry(dipole, radius, "cap", degree=20, longitudes=8)]
        if radius == INNER:
            geometries.append(
                prepare_endpoint_geometry(dipole, radius, "closed", degree=20, longitudes=8)
            )
        errors = []
        # The graded upper rule reaches the geometry error at order
        # eight. Start lower to test convergence before that floor.
        for order in (4, 8, 16):
            B = sum(
                endpoint_current_field(
                    g,
                    point,
                    angle=angle if g["region"] == "cap" else np.pi / 2,
                    longitude=longitude,
                    order=order,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="bounded",
                ).sum(axis=1)[:, 0]
                for g in geometries
            )
            errors.append(np.linalg.norm(B - expected) / np.linalg.norm(expected))
    assert errors[-1] < 2e-9
    assert errors[-1] < errors[0] / 100


def test_grazing_upper_endpoint_field_matches_an_independent_legendre_solution():
    """Solve the interior solid-harmonic problem for jr=2*sign(mu)/R^3.

    The off-sphere series converges geometrically; this reference does
    not use source quadrature, traced geometry or the radial kernel.
    """
    r, mu, longitude = 1.25, 0.37, 0.81
    n = np.array(
        [np.sqrt(1 - mu**2) * np.cos(longitude), np.sqrt(1 - mu**2) * np.sin(longitude), mu]
    )
    point = r * n
    ell = np.arange(1, 161, 2)
    density = 2 / OUTER**3 * (eval_legendre(ell - 1, 0) - eval_legendre(ell + 1, 0))
    b_phi = -np.sum(
        OUTER * density * (r / OUTER) ** ell * lpmv(1, ell, mu) / ((2 * ell + 1) * (ell + 1))
    )
    expected = b_phi * np.array([-np.sin(longitude), np.cos(longitude), 0])
    with backend_context("numpy"):
        geometry = prepare_endpoint_geometry(dipole, OUTER, "cap", degree=20, longitudes=8)
        actual = endpoint_current_field(
            geometry,
            point,
            angle=np.arcsin(mu),
            longitude=longitude,
            order=32,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        ).sum(axis=1)[:, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=2e-8)


def test_igrf_endpoint_geometry_refines_against_independent_field_line_intersections():
    """Resolve geometry separately from magnetic quadrature."""
    angles = np.array([0.013, 0.137, 0.511, 0.942, 1.5])
    longitude = np.array([0.11, 1.3, 2.7, 4.3, 5.1])
    u, du = endpoint_coordinates("cap", angles)
    with backend_context("numpy"):
        field = igrf_snapshot()
        x, B, area = apex_sphere_samples(field, u, longitude, OUTER)
        expected_flux = ((x * B).sum(-1) * OUTER * area * du / np.sin(angles)).T
        errors = []
        for degree, count in ((8, 16), (16, 32), (24, 48)):
            geometry = prepare_endpoint_geometry(
                field, OUTER, "cap", degree=degree, longitudes=count
            )
            computed, flux = endpoint_sources(
                geometry,
                angles,
                longitude,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
            )
            errors.append(np.max(abs(computed - x.transpose(1, 0, 2))))
        np.testing.assert_allclose(flux[..., 0], expected_flux, atol=1e-8, rtol=2e-8)
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 100
