"""Test individual moments against the joint physical functional."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def stability(monkeypatch):
    """Load the standalone observer without starting an IGRF solve."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("cap_mapping_stability")


def test_radial_potential_gradient_matches_analytic_chart_derivatives(stability):
    """The omitted tests have the declared physical surface gradient."""
    from numpy.polynomial.legendre import legvander
    from upper_radial_tests import radial_gradients

    a = np.array([0.0, 0.03, 0.7, 1.2])
    v = np.array([0.2, 1.1, 3.0, 5.7])
    ja = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)))
    jv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a)))
    dual = np.stack((ja, jv / np.cos(a[:, None]) ** 2), axis=1)
    degree, order = 8, 5

    def scalar(angle, longitude):
        mu = np.sin(angle)
        return (mu**2 * np.cos(angle) ** order * np.sin(order * longitude))[:, None] * legvander(
            2 * mu - 1, degree - 2
        )

    gradient = radial_gradients(a, v, dual, degree, order, True)
    h = 1e-25
    np.testing.assert_allclose(
        np.einsum("pc,pck->pk", ja, gradient), scalar(a + 1j * h, v).imag / h, atol=2e-14
    )
    np.testing.assert_allclose(
        np.einsum("pc,pck->pk", jv, gradient), scalar(a, v + 1j * h).imag / h, atol=2e-14
    )
    np.testing.assert_array_equal(gradient[0], 0)


def test_conditioned_test_detects_hidden_polynomial_moment(stability):
    """Two nearly equal functions can hide an order-one functional."""
    x, w = roots_legendre(24)
    source = np.column_stack((np.ones_like(x), 1 + 1e-7 * x))
    values = np.column_stack((x, 3 * x))
    ordinary, stable, transform, checks = stability.conditioned_moments(source, w, values)
    assert np.max(abs(ordinary)) < 2e-7
    np.testing.assert_allclose(
        np.linalg.norm(stable, axis=0), np.sqrt(2 / 3) * np.array([1, 3]), rtol=2e-9
    )
    np.testing.assert_allclose((source @ transform).T @ (w[:, None] * values), stable, atol=2e-8)
    assert checks["scaled_source_condition"] > 1e7
    assert checks["orthogonality_error"] < 1e-14


def test_full_rank_coordinate_change_preserves_maximum_moment(stability):
    """No physics or resolved source direction is discarded by QR."""
    x, w = roots_legendre(24)
    source = np.column_stack((x, x * x - 1 / 3, x**3))
    values = np.column_stack((np.exp(x), np.cos(3 * x)))
    change = np.array([[2.0, 1.0, 0.0], [0.0, 0.3, 1.0], [1.0, 0.0, 1.0]])
    a = stability.conditioned_moments(source, w, values)[1]
    b = stability.conditioned_moments(source @ change, w, values)[1]
    np.testing.assert_allclose(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0), rtol=2e-14)


def test_zero_source_is_not_silently_discarded(stability):
    """The diagnostic must not turn rank loss into regularization."""
    with pytest.raises(ValueError, match="zero norm"):
        stability.conditioned_moments(np.zeros((4, 1)), np.ones(4), np.ones((4, 2)))


def test_small_factor_error_can_fake_stationarity_in_a_cancelling_space():
    """A tiny column error can drive a nonphysical correction."""
    epsilon = 1e-7
    physical = np.array([[1.0, 1.0], [0.0, epsilon], [0.0, 0.0]])
    sampled = physical.copy()
    sampled[2, 1] = 0.02 * epsilon
    conservative = np.array([0.0, 0.0, 1.0])
    correction = np.linalg.lstsq(sampled, -conservative, rcond=None)[0]
    numerical = sampled @ correction
    reconstructed = physical @ correction
    assert abs(numerical @ (conservative + numerical)) < 1e-16
    assert reconstructed @ conservative == 0
    assert reconstructed @ (conservative + reconstructed) > 3e-4
    assert np.linalg.norm(sampled - physical) / np.linalg.norm(physical) < 2e-9


def test_combined_cap_sources_preserve_fields_and_leg_signs(stability, monkeypatch):
    """Clenshaw contraction equals column quadrature on a sphere."""
    import cap_source_cancellation as audit
    from numpy.polynomial.legendre import legvander
    from scripts.tools import check_igrf_boundary_field as boundary

    def sources(
        geometry,
        angle,
        longitude,
        *,
        radial_degree,
        longitude_degree,
        cap_profile,
        closed_profile="polynomial",
    ):
        x = np.column_stack(
            (np.cos(angle) * np.cos(longitude), np.cos(angle) * np.sin(longitude), np.sin(angle))
        )
        positions = audit.OUTER * np.stack((x, x * [1, 1, -1]), axis=1)
        fourier = audit.source_profile(
            "cap", audit.OUTER / np.cos(angle) ** 2, longitude, 0, longitude_degree
        )
        density = (
            legvander(2 * np.sin(angle) - 1, radial_degree)[:, :, None] * fourier[:, None]
        ).reshape(len(angle), -1)
        return positions, density[:, None] * np.array([1, -1])[None, :, None]

    monkeypatch.setattr(audit, "endpoint_sources", sources)
    monkeypatch.setattr(boundary, "endpoint_sources", sources)
    a, v = 0.4, 1.2
    points = sources(
        {},
        np.array([a]),
        np.array([v]),
        radial_degree=0,
        longitude_degree=0,
        cap_profile="grazing",
    )[0][0]
    coefficients = np.random.default_rng(72).normal(size=(7, 2, 7, 4))
    actual = audit.combined_cap_current(
        {}, points, coefficients, a, v, (12, 12), quadrature=boundary.upper_current_rule
    )
    columns = boundary.endpoint_sheet_current(
        dict(radius=audit.OUTER, region="cap"),
        points,
        angle=a,
        longitude=v,
        order=12,
        radial_degree=6,
        longitude_degree=3,
        cap_profile="grazing",
    )
    expected = np.einsum(
        "bclm,lmf->bcf", columns, coefficients.transpose(1, 0, 2, 3).reshape(2, -1, 4)
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=1e-14)


@pytest.mark.parametrize("angle", [1e-5, 0.3, 1.2, np.pi / 2 - 1e-5])
def test_upper_current_panels_preserve_measure_and_period(stability, angle):
    """Source grading integrates one complete chart without clipping."""
    from scripts.tools.check_igrf_boundary_field import upper_current_rule

    q, w = upper_current_rule(angle, 1.7, order=12, longitude_order=24)
    assert np.all(w > 0)
    assert np.all((q[:, 0] > 0) & (q[:, 0] < np.pi / 2))
    np.testing.assert_allclose(w.sum(), np.pi**2, rtol=2e-15)
    for p in (1, 2, 5):
        expected = 2 * np.pi * (np.pi / 2) ** (p + 1) / (p + 1)
        np.testing.assert_allclose(w @ q[:, 0] ** p, expected, rtol=3e-15)
    np.testing.assert_allclose(w @ np.cos(7 * q[:, 1]), 0, atol=2e-12)
    np.testing.assert_allclose(w @ np.sin(7 * q[:, 1]), 0, atol=2e-12)


@pytest.mark.parametrize("angle", [0.0, 0.003, np.pi / 2 - 0.00446, np.pi / 2 - 0.000345])
def test_upper_current_rule_recovers_spherical_harmonic_inverse(stability, monkeypatch, angle):
    """Independent l=1 inverse tests actual near-seam/pole Green fields.

    For jr=n.axis, -Delta_S psi=jr gives psi=R^2*jr/2.
    Therefore K=grad_S psi=R*(axis-n*(n.axis))/2 exactly.
    No numerical field, factor matrix or Hodge fit supplies the answer.
    """
    from scripts.tools import check_igrf_boundary_field as boundary
    from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel, upper_current_rule

    radius, longitude = boundary.OUTER, 1.178
    axis = np.array([0.3, -0.4, 0.7])
    n = np.array(
        [np.cos(angle) * np.cos(longitude), np.cos(angle) * np.sin(longitude), np.sin(angle)]
    )
    q, w = upper_current_rule(angle, longitude, order=16, longitude_order=64)
    a, v = q.T
    x = radius * np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)))
    x = np.stack((x, x * [1, 1, -1]), axis=1)
    flux = radius * np.cos(a)[:, None] * (x @ axis)
    kernel = curl_free_sheet_kernel(n[None] * radius, x.reshape(-1, 3), radius=radius)
    actual = np.einsum("plc,pl,p->c", kernel.reshape(-1, 2, 3), flux, w)
    expected = radius / 2 * (axis - n * (n @ axis))
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-13)

    def physical_sources(geometry, angle, longitude, **options):
        x = radius * np.column_stack(
            (np.cos(angle) * np.cos(longitude), np.cos(angle) * np.sin(longitude), np.sin(angle))
        )
        x = np.stack((x, x * [1, 1, -1]), axis=1)
        return x, (radius * np.cos(angle)[:, None] * (x @ axis))[..., None]

    monkeypatch.setattr(boundary, "endpoint_sources", physical_sources)
    # Check the shared caller too: testing the standalone rule alone
    # did not prevent production from retaining the stretched rule.
    columns = boundary.endpoint_sheet_current(
        dict(radius=radius, region="cap"),
        n * radius,
        angle=angle,
        longitude=longitude,
        order=32,
        radial_degree=0,
        longitude_degree=0,
        cap_profile="grazing",
    )
    np.testing.assert_allclose(columns.sum(axis=1)[:, 0], expected, rtol=2e-12, atol=1e-13)


@pytest.mark.parametrize("with_sheet", [False, True])
@pytest.mark.parametrize("degree,intervals", [(3, (24, 48)), (7, (8, 16))])
def test_upper_current_poisson_recovers_independent_physical_sources(
    stability, monkeypatch, with_sheet, degree, intervals
):
    """A degree-one field plus an optional equatorial line source.

    The volume inverse is analytic. The line inverse uses the exact
    spherical Green kernel on a smooth, separated observation path.
    It verifies both leg orientations and the rotated sheet source.
    """
    import upper_current_poisson as audit
    from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel

    R, axis = audit.OUTER, np.array([0.3, -0.4, 0.7])

    def geometry(_, labels):
        a, v = labels[:, :2].T
        n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)))
        da = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)))
        dv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a)))
        x = R * np.stack((n, n * [1, 1, -1]), axis=1)
        J = R * np.stack((da, dv, np.zeros_like(da)), axis=1)
        return x, np.stack((J, J * [1, 1, -1]), axis=2)

    def flux(_, a, v, **options):
        return (
            R**2
            * np.cos(a)
            * np.column_stack((np.ones_like(v), np.cos(a) * np.cos(v), np.cos(a) * np.sin(v)))
        )

    def lines(_, degree, nv):
        v = np.arange(nv) * 2 * np.pi / nv
        x = R * np.column_stack((np.cos(v), np.sin(v), np.zeros(nv)))
        div, curl = np.zeros((nv, 3)), np.zeros((nv, 3))
        div[:, 0] = np.cos(v) * 2 * np.pi / nv
        curl[:, 0] = 0.7 * np.sin(v) * 2 * np.pi / nv
        return x, div, curl

    monkeypatch.setattr(audit, "tube_jacobian", geometry)
    monkeypatch.setattr(audit, "current_flux_density", flux)
    monkeypatch.setattr(audit, "grazing_line_sources", lines)
    raw = np.zeros((24, 1))
    for leg in (0, 1):
        coeff = raw[(1 + leg) * 6 : (2 + leg) * 6].reshape(2, 3)
        coeff[:, 0] = axis[2] / 2
        coeff[0, 1:] = (1 - 2 * leg) * axis[:2]
    if with_sheet:
        raw[18, 0] = 1
    g = {"cap": {"boundaries": {R: {}}}}
    a, v = np.array([0.2, 0.5, 0.9, 1.2]), np.array([0.3, 1.4, 3.7, 5.0])
    labels = np.column_stack((np.tile(a, 2), np.tile(v, 2), np.zeros(8)))
    legs = np.repeat([0, 1], 4)
    x, J = geometry(None, labels)
    table = dict(
        points=x[np.arange(8), legs],
        surface_jacobian=J[np.arange(8), :2, legs],
        labels=labels,
        leg=legs,
        region=np.ones(8, dtype=int),
    )
    n = table["points"] / R
    expected = -R / 2 * (axis - n * (n @ axis)[:, None])
    if with_sheet:
        positions, div, curl = lines(None, 1, 256)
        K = curl_free_sheet_kernel(table["points"], positions, radius=R)
        expected -= np.einsum("plc,l->pc", K, div[:, 0])
        expected -= np.cross(n, np.einsum("plc,l->pc", K, curl[:, 0]))
    errors = []
    for k in intervals:
        C, net, _ = audit.current_potentials(
            g, raw, 1, 1, (k, 3, 16, degree + 3), spline_degree=degree
        )
        _, cf, df = audit.hodge_fields(
            C, table, k, 3, charts=audit.CHARTS, coordinate=audit.meridian, radius=R, degree=degree
        )
        errors.append(np.linalg.norm((-cf - df)[..., 0] - expected))
        np.testing.assert_allclose(net, 0, atol=2e-14)
    assert errors[1] < errors[0] / 3
    np.testing.assert_allclose((-cf - df)[..., 0], expected, rtol=3e-5, atol=1e-6)


@pytest.mark.parametrize("degree", [8, 32])
def test_shared_upper_rule_resolves_oscillatory_current(stability, monkeypatch, degree):
    """Y_ll has a known inverse, even at the largest current order."""
    from scripts.tools import check_igrf_boundary_field as boundary

    R, a, v = boundary.OUTER, 0.003, 0.73

    def sources(geometry, angle, longitude, **options):
        c, s = np.cos(angle), np.sin(angle)
        n = np.column_stack((c * np.cos(longitude), c * np.sin(longitude), s))
        x = R * np.stack((n, n * [1, 1, -1]), axis=1)
        Y = c**degree * np.cos(degree * longitude)
        flux = np.broadcast_to((R**2 * c * Y)[:, None, None], (len(angle), 2, 1))
        return x, flux

    monkeypatch.setattr(boundary, "endpoint_sources", sources)
    n = np.array([np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)])
    north = np.array([-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)])
    east = np.array([-np.sin(v), np.cos(v), 0.0])
    expected = (
        -R
        * np.cos(a) ** (degree - 1)
        / (degree + 1)
        * (np.sin(a) * np.cos(degree * v) * north + np.sin(degree * v) * east)
    )
    value = boundary.endpoint_sheet_current(
        dict(radius=R, region="cap"),
        R * n,
        angle=a,
        longitude=v,
        order=32,
        radial_degree=degree,
        longitude_degree=degree,
        cap_profile="grazing",
    ).sum(axis=1)[:, 0]
    np.testing.assert_allclose(value, expected, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("conservative_drive", (False, True))
@pytest.mark.parametrize("degree", (3, 5, 7))
def test_weighted_upper_closure_recovers_a_physical_potential(
    stability, monkeypatch, conservative_drive, degree
):
    """Force with g=n cross grad(U), not an assembled matrix product."""
    import upper_chart_closure as audit

    radius, k, m, nv = audit.OUTER, 8, 3, 24

    def geometry(_, labels):
        a, v = labels[:, :2].T
        n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)))
        da = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)))
        dv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a)))
        x = radius * np.stack((n, n * [1, 1, -1]), axis=1)
        J = radius * np.stack((da, dv, np.zeros_like(da)), axis=1)
        return x, np.stack((J, J * [1, 1, -1]), axis=2)

    def field(x):
        # Test anisotropic impedance separately from a nonzero drive:
        # for radial B, -100*(z cross n) cross B is a surface gradient.
        return x / radius + [0, 0, 0 if conservative_drive else 0.3], None

    monkeypatch.setattr(audit, "tube_jacobian", geometry)
    n = len(audit.splines(k, degree).c) - 1
    U = np.zeros((2 * n + 1, 2 * m + 1, 1))
    U[n + 4, 1, 0] = 1
    U[5, 2, 0] = -0.4
    C = np.concatenate((np.zeros_like(U), -U), axis=-1)
    samples = audit.impedance_samples(
        {"cap": {}},
        field,
        (C, k, m),
        (k, m, nv, 12),
        drive_scale=int(conservative_drive),
        current_degree=degree,
        potential_degree=degree,
    )
    actual = audit.surface_poisson(
        samples, k, m, nv, source="electric", charts=audit.CHARTS, degree=degree
    )
    np.testing.assert_allclose(actual[..., :1], U, atol=4e-13, rtol=2e-12)


def test_upper_path_refinement_preserves_oriented_physical_edges(stability, monkeypatch):
    """An analytic gradient gives the same four endpoint differences."""
    import upper_chart_closure as audit

    R = audit.OUTER

    def geometry(_, table):
        a, v = table["labels"][:, :2].T
        n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)))
        da = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)))
        dv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a)))
        return dict(table, points=R * n, surface_jacobian=R * np.stack((da, dv), axis=1))

    monkeypatch.setattr(audit, "upper_geometry", geometry)
    lo, hi, left, right = 0.1, 0.4, 0.3, 0.6
    labels = np.array(
        [
            [(lo + hi) / 2, left, 0],
            [(lo + hi) / 2, right, 0],
            [lo, (left + right) / 2, 0],
            [hi, (left + right) / 2, 0],
        ]
    )
    endpoint = geometry(
        None, dict(labels=labels, leg=np.zeros(4, dtype=int), region=np.ones(4, dtype=int))
    )
    endpoint["upper_tangent"] = (
        endpoint["surface_jacobian"][np.arange(4), [0, 0, 1, 1]]
        * np.array([1, -1, -1, 1])[:, None]
    )
    table = audit.path_quadrature(None, endpoint, 16, 32, 8)
    axis = np.array([0.3, -0.4, 0.7])
    n = table["points"] / R
    E = (axis - n * (n @ axis)[:, None]) / R
    volts = audit.edge_voltages(table, E, upper=True) / (
        audit.MAGNETIC_SCALE_T * audit.REFERENCE_RADIUS_M**2
    )
    corners = geometry(
        None, dict(labels=np.array([[lo, left, 0], [hi, left, 0], [lo, right, 0], [hi, right, 0]]))
    )
    value = corners["points"] @ axis / R
    expected = np.array(
        [value[1] - value[0], value[2] - value[3], value[0] - value[2], value[3] - value[1]]
    )
    np.testing.assert_allclose(volts, expected, rtol=2e-14, atol=2e-15)
    assert abs(volts.sum()) < 2e-15


def test_upper_closure_uses_only_currents_with_an_upper_trace(stability, monkeypatch, tmp_path):
    """Closed logarithmic coordinates follow the upper-source block."""
    import json
    import sys

    import steady_check
    import upper_chart_closure as audit
    import upper_current_poisson

    h = dict(
        steady=np.arange(7.0),
        current_amplitudes=np.arange(10.0).reshape(5, 2),
        current_degree=0,
        current_longitude_degree=0,
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.ones(3),
        trial_upper_spline_degree=5,
    )
    state, geometry = tmp_path / "steady.npz", tmp_path / "geometry.npz"
    np.savez(state, **h)
    np.savez(geometry, unused=True)
    report = dict(
        sha256=audit.digest(state),
        geometry=str(geometry),
        physical_upper_work_rule=[2, 1, 8, 6],
        upper_inverse_degree=7,
    )
    state.with_suffix(".json").write_text(json.dumps(report))
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            dict(checks_complete=True, dynamic_solve=False, reference_sha256=report["sha256"])
        )
    )
    monkeypatch.setattr(steady_check, "read_steady", lambda path: (h, None, report))

    def current_potentials(geometry, raw, degree, longitude, rule, *, spline_degree):
        np.testing.assert_array_equal(raw, h["current_amplitudes"] @ h["steady"][4:6, None])
        assert spline_degree == 7
        raise RuntimeError("source reached")

    monkeypatch.setattr(upper_current_poisson, "current_potentials", current_potentials)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upper_chart_closure",
            "--steady",
            str(state),
            "--validation",
            str(validation),
            "--rule",
            "2",
            "1",
            "8",
            "6",
            "--output",
            str(tmp_path / "check.json"),
        ],
    )
    with pytest.raises(RuntimeError, match="source reached"):
        audit.main()


def test_upper_source_work_retains_cf_df_and_sheet_terms(stability, monkeypatch):
    """Sphere integrals independently check signs, gauges and axes."""
    import upper_source_work as work
    from scipy.integrate import quad

    radius = work.OUTER
    k, m, nv = 8, 1, 32
    basis = work.splines(k)
    count = len(basis.c)
    greville = np.array([np.mean(basis.t[i + 1 : i + 4]) for i in range(count)])
    radial = 1 - np.linalg.solve(basis(greville), greville**2)
    potentials = np.zeros((2 * count - 1, 3, 4))
    potentials[:count, 0, 0] = -greville[::-1]
    potentials[count - 1 :, 0, 0] = greville
    potentials[:, 0, 1] = 2 * potentials[:, 0, 0]
    potentials[:count, 1, 2] = radial[::-1]
    potentials[count - 1 :, 1, 2] = radial
    potentials[:, 1, 3] = -3 * potentials[:, 1, 2]

    def geometry(_, labels):
        a, v = labels[:, :2].T
        x = np.empty((len(a), 2, 3))
        J = np.zeros((len(a), 3, 2, 3))
        for leg, sign in enumerate((1, -1)):
            x[:, leg] = radius * np.column_stack(
                (np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), sign * np.sin(a))
            )
            J[:, 0, leg] = radius * np.column_stack(
                (-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), sign * np.cos(a))
            )
            J[:, 1, leg] = radius * np.column_stack(
                (-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a))
            )
        return x, J

    def free_potential(_, __, table):
        a, v = table["labels"][:, :2].T
        q = 2 * a / np.pi
        dual = work.dual_vectors(table["surface_jacobian"])[0]
        gradient = dual[:, 0] * (-4 * q / np.pi * np.cos(v))[:, None]
        gradient += dual[:, 1] * (-(1 - q * q) * np.sin(v))[:, None]
        return ((1 - q * q) * np.cos(v))[:, None], gradient[..., None]

    def flux(_, a, v, **kwargs):
        return (radius**2 * np.cos(a))[:, None]

    def line_sources(_, degree, longitudes):
        v = 2 * np.pi * np.arange(longitudes) / longitudes
        density = np.full((longitudes, 1), 2 * radius**2 * 2 * np.pi / longitudes)
        x = radius * np.column_stack((np.cos(v), np.sin(v), np.zeros_like(v)))
        return x, density, np.cos(v)[:, None] * density

    monkeypatch.setattr(work, "tube_jacobian", geometry)
    monkeypatch.setattr(work, "upper_potential_traces", free_potential)
    monkeypatch.setattr(work, "current_flux_density", flux)
    monkeypatch.setattr(work, "grazing_line_sources", line_sources)
    h = dict(
        steady=np.zeros(3),
        trial_upper_interface_start=np.array(0),
        trial_upper_potential_coordinates=np.eye(1),
        current_degree=np.array(0),
        current_longitude_degree=np.array(0),
        current_amplitudes=np.array([[0.0, 0.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]),
    )
    result, _ = work.upper_source_work(
        h, {"cap": {"boundaries": {radius: None}}}, potentials, (k, m, nv, 8)
    )
    energy = (
        2
        * np.pi
        * quad(
            lambda a: (
                (8 * a / np.pi**2) ** 2 * np.cos(a) + (1 - (2 * a / np.pi) ** 2) ** 2 / np.cos(a)
            ),
            0,
            np.pi / 2,
        )[0]
    )
    cf = 4 * np.pi * radius**2 * (1 - 2 / np.pi)
    expected = np.array(
        [[-energy, 3 * energy], [-cf, -2 * cf], [-2 * np.pi * radius**2, 6 * np.pi * radius**2]]
    )
    np.testing.assert_allclose(result, expected, rtol=3e-13, atol=1e-12)
    shifted = potentials.copy()
    shifted[:, 0] += np.array([2.0, -1.0, 0.7, -3.0])
    repeated, _ = work.upper_source_work(
        h, {"cap": {"boundaries": {radius: None}}}, shifted, (k, m, nv, 8)
    )
    np.testing.assert_allclose(repeated, result, rtol=3e-13, atol=1e-12)


def test_compact_curl_test_requires_resolved_window_quadrature(stability):
    """A split rule distinguishes conservative and rotational E."""
    from upper_curl_localization import compact_gradient

    left, right, order = 0.1, 0.35, 3
    z, w = roots_legendre(32)
    a, v = np.broadcast_arrays(
        (left + (z[:, None] + 1) * (right - left) / 2), 2 * np.pi * np.arange(32)[None] / 32
    )
    weights = (w[:, None] * (right - left) / 2 * np.cos(a) * 2 * np.pi / 32).ravel()
    a, v = a.ravel(), v.ravel()
    n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), np.sin(a)))
    ja = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), np.cos(a)))
    jv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros_like(a)))
    dual = np.stack((ja, jv / np.cos(a[:, None]) ** 2), axis=1)
    gradient = compact_gradient(a, v, dual, left, right, order, False)
    phi = np.exp(np.sin(a))
    electric = dual[:, 0] * (phi * np.cos(a) * np.sin(order * v))[:, None]
    electric += dual[:, 1] * (order * phi * np.cos(order * v))[:, None]
    test = -np.cross(n, gradient)
    assert abs(np.einsum("pc,pc,p->", test, electric, weights)) < 1e-13
    rotational = np.cross(n, gradient)
    norm = np.einsum("pc,pc,p->", gradient, gradient, weights)
    np.testing.assert_allclose(
        np.einsum("pc,pc,p->", test, rotational, weights), -norm, rtol=3e-14
    )


def test_mapping_samples_preserve_endpoint_coordinates_and_state_axes(stability):
    """Compare both cap legs with explicit scalar functions."""
    k, m, nv = 6, 2, 24
    basis = stability.splines(k)
    n = len(basis.c) - 1
    q = np.array([np.mean(basis.t[i + 1 : i + 4]) for i in range(n + 1)])
    lower = np.zeros((4 * n + 1, 2 * m + 1, 2))
    upper = np.zeros((2 * n + 1, 2 * m + 1, 2))
    lower[:, 0, 0], lower[:, 1, 0], lower[:, 4, 1] = 2.3, 0.7, 0.4
    upper[:, 0, 0], upper[:, 4, 1] = 5.0, -0.3
    upper[: n + 1, 1, 0], upper[n:, 1, 0] = (1 - q)[::-1], 1 - q
    mu, v, weights, delta = stability.mapping_samples((lower, k, m), (upper, k, m), nv, 6)
    a = 2.7 + (0.3 - 2 * np.arcsin(mu[:, None]) / np.pi) * np.cos(v)
    b = np.broadcast_to(-0.7 * np.sin(2 * v), a.shape)
    expected = np.stack((a, b, a, b), axis=-1).reshape(-1, 4)
    np.testing.assert_allclose(delta, expected, atol=3e-15)
    assert np.all(weights > 0)
    np.testing.assert_allclose(weights.sum(), 2 * np.pi)
