"""Independent upper Hodge controls and stable sample-factor replay."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def upper_hodge(monkeypatch):
    """Import the scientific diagnostic without executing its CLI."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("upper_hodge_check")


@pytest.mark.parametrize("incidence", [0, 1e-14, -0.2, 0.7, -1, 1])
def test_factor_recovery_matches_tangential_affine_load(upper_hodge, incidence):
    """Recover E even at grazing, with no impedance inverse."""
    rng = np.random.default_rng(579)
    n = np.array([[0.0, 0.0, 1.0]])
    b = np.array([[np.sqrt(1 - incidence**2), 0.0, incidence]])
    g = rng.normal(size=(1, 3, 7))
    g[:, 2] = 0
    drive = np.cross(rng.normal(size=(1, 3)), b)
    rate, weight = np.array([0.31]), np.array([2.4])
    F, d = upper_hodge.upper_work_factor(n, b, rate, weight, g, drive)
    states = rng.normal(size=(7, 2))
    electric = upper_hodge.factor_electric(
        n, b, rate, weight, (F @ states + d[:, None]).reshape(1, 3, 2)
    )
    current, t = g @ states, b - incidence * n
    expected = (
        rate[:, None, None]
        * (
            current
            - t[..., None] * np.einsum("pc,pck->pk", t, current)[:, None] / (1 + abs(incidence))
        )
        + (drive - n * np.sum(n * drive, axis=1)[:, None])[..., None]
    )
    np.testing.assert_allclose(electric, expected, rtol=2e-14, atol=1e-15)


def test_whole_sphere_hodge_recovers_both_manufactured_parts(upper_hodge):
    """Check signs, radius and Schmidt normalization independently."""
    radius, degree = 1.7, 12
    z, w = roots_legendre(24)
    phi = np.arange(64) * 2 * np.pi / 64
    z, phi = np.broadcast_arrays(z[:, None], phi)
    s = np.sqrt(1 - z * z)
    points = radius * np.stack((s * np.cos(phi), s * np.sin(phi), z), axis=-1).reshape(-1, 3)
    weights = np.broadcast_to(w[:, None] * 2 * np.pi * radius**2 / 64, z.shape).ravel()
    basis = upper_hodge.SHBasis(degree, degree, legendre_method="scipy")
    rng = np.random.default_rng(761)
    coefficients = rng.normal(size=(basis.coefficient_count, 4))
    coefficients[np.asarray(basis.n) > 8] = 0
    cf, df = upper_hodge.harmonic_fields(points, basis, coefficients, degree)
    _, found, control = upper_hodge.harmonic_hodge(
        dict(points=points, weights=weights), cf + df, degree
    )
    np.testing.assert_allclose(found, coefficients, rtol=2e-12, atol=2e-13)
    assert np.max(control["maximum_normalized_error"]) < 1e-12
    got_cf, got_df = upper_hodge.harmonic_fields(points, basis, found, degree)
    np.testing.assert_allclose(got_cf, cf, rtol=2e-11, atol=1e-12)
    np.testing.assert_allclose(got_df, df, rtol=2e-11, atol=1e-12)


def test_local_meridional_interpolation_preserves_polynomials(upper_hodge):
    """Interpolation is an explicit observation approximation."""
    from upper_chart_hodge import interpolate_meridian

    nodes = (roots_legendre(30)[0] + 1) / 2
    target = np.linspace(nodes[0], nodes[-1], 71)
    values = np.stack((nodes**3, 2 * nodes - 4), axis=-1)[:, None, None]
    got = interpolate_meridian(nodes, values, target, 6)[:, 0, 0]
    np.testing.assert_allclose(got, np.stack((target**3, 2 * target - 4), axis=-1), atol=2e-14)


def test_native_coordinate_avoids_grazing_interpolation_amplification(upper_hodge):
    """Bound sample-error amplification on the actual observer mesh."""
    from upper_chart_hodge import interpolate_meridian, sampling_coordinate, splines

    nodes = (roots_legendre(96)[0] + 1) / 2
    angle = np.arcsin(np.sin(np.pi * nodes / 2) ** 2)
    np.testing.assert_allclose(sampling_coordinate(angle), nodes, atol=2e-13)
    edges = np.unique(splines(128).t)
    q = (
        (edges[1:, None] + edges[:-1, None]) / 2
        + np.diff(edges)[:, None] * roots_legendre(12)[0] / 2
    ).ravel()
    weights = interpolate_meridian(
        sampling_coordinate(angle), np.eye(96), sampling_coordinate(q * np.pi / 2), 16
    )
    assert np.max(abs(weights).sum(axis=1)) < 7
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-14)


def test_two_cap_hodge_recovers_a_global_gradient_and_rotation(upper_hodge, geometry):
    """Use analytic Cartesian fields across the joined seam."""
    import upper_chart_hodge as chart

    table = upper_hodge.chart_quadrature(
        geometry, "upper", order=48, longitudes=32, coordinate="endpoint_mu"
    )
    n = table["points"] / chart.OUTER
    axis = np.array([0.3, -0.4, 0.7])
    gradient = (axis - n * (n @ axis)[:, None]) / chart.OUTER
    electric = np.stack((gradient, np.cross(n, gradient)), axis=-1)
    intervals, m = 48, 4
    coefficients = chart.surface_poisson(
        chart.chart_samples(geometry, table, electric, intervals, 10, 12),
        intervals,
        m,
        32,
        source="electric",
        charts=chart.CHARTS,
    )
    # Independent off-grid points include both sides of the seam.
    a = np.array([1e-4, 0.13, 0.6, 1.1])
    v = np.array([0.2, 2.4, 3.0, 5.1])
    labels = np.column_stack((np.tile(a, 2), np.tile(v, 2), np.zeros(8)))
    leg = np.repeat([0, 1], 4)
    x, J = chart.tube_jacobian(geometry["cap"], labels)
    observation = dict(
        points=x[np.arange(8), leg],
        labels=labels,
        region=np.ones(8),
        leg=leg,
        surface_jacobian=J[np.arange(8), :2, leg],
    )
    _, cf, df = chart.hodge_fields(
        coefficients,
        observation,
        intervals,
        m,
        charts=chart.CHARTS,
        coordinate=chart.meridian,
        radius=chart.OUTER,
    )
    n = observation["points"] / chart.OUTER
    expected = (axis - n * (n @ axis)[:, None]) / chart.OUTER
    np.testing.assert_allclose(cf[..., 0], expected, rtol=3e-5, atol=1e-7)
    np.testing.assert_allclose(df[..., 1], np.cross(n, expected), rtol=3e-5, atol=1e-7)
    np.testing.assert_allclose(df[..., 0], 0, atol=1e-10)
    np.testing.assert_allclose(cf[..., 1], 0, atol=1e-10)


def test_cap_mapping_tests_remove_only_the_constant_voltage_gauge(upper_hodge, geometry):
    """Mean-free current tests detect a nonconstant voltage mismatch."""
    import upper_chart_hodge as chart

    k, m = 6, 2
    basis = chart.splines(k)
    n = len(basis.c) - 1
    lower = np.zeros((4 * n + 1, 2 * m + 1, 1))
    upper = np.zeros((2 * n + 1, 2 * m + 1, 1))
    # The Greville coordinates reproduce a linear scalar exactly.
    q = np.array([np.mean(basis.t[i + 1 : i + 4]) for i in range(n + 1)])
    upper[: n + 1, 1, 0] = (1 - q)[::-1]
    upper[n:, 1, 0] = 1 - q
    work, norm = chart.cap_mapping_moments(geometry, (lower, k, m), (upper, k, m), 8, 2, 32, 8)
    assert np.all(norm > 0)
    assert np.max(abs(work) / norm[..., None, None]) > 1e-3
    upper[:, 0] += 3.7
    shifted, same_norm = chart.cap_mapping_moments(
        geometry, (lower, k, m), (upper, k, m), 8, 2, 32, 8
    )
    np.testing.assert_allclose(shifted, work, rtol=2e-12, atol=2e-13)
    np.testing.assert_array_equal(same_norm, norm)
    constant = np.zeros_like(upper)
    constant[:, 0] = 3.7
    zero, _ = chart.cap_mapping_moments(geometry, (lower, k, m), (constant, k, m), 8, 2, 32, 8)
    np.testing.assert_allclose(zero / norm[..., None, None], 0, atol=1e-13)


def test_cf_longitude_bands_partition_the_physical_voltage(upper_hodge, geometry):
    """Separate Fourier orders without replacing the physical metric."""
    import upper_chart_hodge as chart
    from boundary_error_budget import patch_grid

    endpoint, tangent, incidence, _ = patch_grid(
        geometry, 1, [1.5125, 1.575], (0.4, 0.6), (np.array([]), np.array([])), order=8
    )
    endpoint["tangent"] = tangent * incidence[:, :1]
    upper = dict(labels=endpoint["labels"].copy(), leg=endpoint["leg"], region=endpoint["region"])
    upper["labels"][:, 2] = 0
    x, J = chart.tube_jacobian(geometry["cap"], upper["labels"])
    rows, leg = np.arange(len(x)), upper["leg"]
    upper.update(points=x[rows, leg], surface_jacobian=J[rows, :2, leg])
    # Shared chart edge vectors transported to the upper sphere.
    dual, _ = chart.dual_vectors(endpoint["surface_jacobian"])
    components = np.einsum("pdc,pc->pd", dual, endpoint["tangent"])
    endpoint["upper_tangent"] = np.einsum("pd,pdc->pc", components, upper["surface_jacobian"])
    k, m = 4, 5
    nodes = len(chart.splines(k).c) - 1
    lower = np.zeros((4 * nodes + 1, 2 * m + 1, 1))
    higher = np.zeros((2 * nodes + 1, 2 * m + 1, 1))
    lower[:, 2, 0], higher[:, m + 5, 0] = 0.7, -1.3
    bands = chart.cf_longitude_bands(
        (lower, k, m), (higher, k, m), endpoint, upper, [(0, 1), (2, 3), (4, 5)]
    )
    all_modes = chart.cf_longitude_bands((lower, k, m), (higher, k, m), endpoint, upper, [(0, m)])
    np.testing.assert_array_equal(bands[0], 0)
    np.testing.assert_allclose(bands.sum(axis=0), all_modes[0], rtol=1e-13, atol=1e-12)
    # On each constant-angle edge the integral is the scalar difference.
    v0, v1 = 0.4, 0.6
    scale = chart.MAGNETIC_SCALE_T * chart.REFERENCE_RADIUS_M**2
    expected = scale * (
        -1.3 * (np.sin(5 * v1) - np.sin(5 * v0)) - 0.7 * (np.cos(2 * v1) - np.cos(2 * v0))
    )
    np.testing.assert_allclose(abs(all_modes[0, 2:, 0]), abs(expected), rtol=1e-12)
