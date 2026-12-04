"""Independent global Helmholtz and closed-voltage controls."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.special import eval_legendre, roots_legendre

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def hodge(monkeypatch):
    """Load the surface observer, not the MIT evolution system."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "closed_hodge_check.py"))


def test_sheet_gradients_on_forward_and_reversed_charts(hodge):
    """The scalar q*cos(v) has two known coordinate derivatives."""
    from circuit_sheet_work import chart_gradients

    basis = hodge["splines"](5)
    v = np.array([0.12, 1.4, 3.7])
    V, Vv = hodge["fourier"](v, 1)
    # The B-spline coefficients of q are its Greville abscissae.
    count = len(basis.c)
    linear = np.array([np.mean(basis.t[i + 1 : i + 1 + basis.k]) for i in range(count)])
    dual = np.broadcast_to([[0.5, 0.1, 0.0], [0.2, 0.9, 0.3]], (len(v), 2, 3))
    q = 0.64
    for i, chart in enumerate(hodge["CHARTS"]):
        C = np.zeros((4 * (count - 1) + 1, 3, 1))
        start = i * (count - 1)
        C[start : start + count, 1, 0] = linear[::-1] if i < 2 else linear
        actual = chart_gradients(C, chart, basis, q, dual, V, Vv)
        expected = dual[:, 0] * np.cos(v)[:, None] - dual[:, 1] * (q * np.sin(v))[:, None]
        np.testing.assert_allclose(actual[:, :, 0], expected, atol=3e-15)


def test_hodge_fields_on_mixed_points_keep_scalar_gradient_and_orientation(hodge, geometry):
    """Analytic q*cos(v), q*sin(v) on both closed legs, off-grid."""
    from patch_grid import surface_coordinates

    intervals, m = 6, 1
    basis = hodge["splines"](intervals)
    n = len(basis.c) - 1
    linear = np.array([np.mean(basis.t[i + 1 : i + 4]) for i in range(n + 1)])
    C = np.zeros((4 * n + 1, 3, 2))
    tables = []
    for leg in (0, 1):
        patch = hodge["CHARTS"].index(("closed", leg))
        radial = linear[::-1] if patch < 2 else linear
        C[patch * n : patch * n + n + 1, 1, 0] = radial
        C[patch * n : patch * n + n + 1, 2, 1] = radial
        tables.append(
            surface_coordinates(
                geometry, leg, np.array([1.13, 1.31, 1.47]), np.array([0.2, 1.4, 4.6])
            )[0]
        )
    table = {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
    values, cf, df = hodge["hodge_fields"](C, table, intervals, m)
    a, v = table["labels"][:, :2].T
    q, dq = hodge["meridian"](a, "closed")
    dual = hodge["dual_vectors"](table["surface_jacobian"])[0]
    expected_cf = dual[:, 0] * (dq * np.cos(v))[:, None] - dual[:, 1] * (q * np.sin(v))[:, None]
    stream = dual[:, 0] * (dq * np.sin(v))[:, None] + dual[:, 1] * (q * np.cos(v))[:, None]
    expected_df = np.cross(table["points"] / hodge["INNER"], stream)
    np.testing.assert_allclose(
        values, q[:, None] * np.column_stack((np.cos(v), np.sin(v))), atol=2e-15
    )
    np.testing.assert_allclose(cf[..., 0], expected_cf, atol=3e-14)
    np.testing.assert_allclose(df[..., 0], expected_df, atol=3e-14)


def test_hodge_reader_rejects_a_different_spline_degree(hodge):
    """Do not reinterpret a higher-degree checkpoint as cubic."""
    basis = hodge["splines"](8, 7)
    C = np.zeros((4 * (len(basis.c) - 1) + 1, 5, 2))
    with pytest.raises(ValueError, match="spline degree"):
        hodge["hodge_fields"](C, {}, 8, 2)


def test_electrode_pair_has_the_prescribed_sources_and_no_rotated_work(hodge):
    """A gradient gives its endpoint difference; a rotation vanishes."""
    from return_surface_fields import INNER, electrode_work

    z, w = roots_legendre(24)
    z, v = np.broadcast_arrays(z[:, None], np.arange(32) * 2 * np.pi / 32)
    n = np.stack(
        (np.sqrt(1 - z * z) * np.cos(v), np.sqrt(1 - z * z) * np.sin(v), z), axis=-1
    ).reshape(-1, 3)
    W = INNER**2 * np.repeat(w, 32) * (2 * np.pi / 32)
    axis = np.array([0.3, 0.4, 0.7])
    # p(x)=n.axis, plus a rotated gradient and a normal component.
    fields = np.stack((axis / INNER + 2 * n, np.cross(n, axis) / INNER), axis=-1)
    p = electrode_work(np.array([[0, 0, -1], [0, 0, 1]]), n, fields, W)
    np.testing.assert_allclose(p[1] - p[0], [2 * axis[2], 0], atol=2e-13)


def test_return_surface_work_splits_local_potential_knots(hodge, geometry, monkeypatch):
    """The return observer integrates every physical scalar panel."""
    import return_surface_fields as observer

    rule, fields = (3, 1, 8, 4), np.zeros((1, 2))
    basis = hodge["splines"](rule[0])
    C = np.zeros((4 * (len(basis.c) - 1) + 1, 3, 5))
    monkeypatch.setattr(observer, "sheet_current_potentials", lambda *args: (C,))
    monkeypatch.setattr(observer, "lower_potential_coefficients", lambda *args: None)
    monkeypatch.setattr(observer, "igrf_snapshot", lambda: None)
    monkeypatch.setattr(observer, "boundary_electric", lambda field, x, K, **kwargs: (K, K, None))
    samples = {0: [], 1: []}

    def traces(trial, geometry, table, projection, **kwargs):
        if table["region"][0] == 0:
            samples[int(table["leg"][0])].append(
                hodge["meridian"](table["labels"][0, 0], "closed")[0]
            )
        return None, np.zeros((len(table["points"]), 3, 2))

    monkeypatch.setattr(observer, "lower_potential_traces", traces)
    h = dict(
        trial_lower_interface_intervals=2,
        trial_lower_closed_knots=[0.37],
        trial_upper_interface_start=1,
        trial_projection=None,
    )
    edges = np.array([1.3, 1.4])
    electric, magnetic = observer.footprint_sources(h, geometry, fields, edges, 0.7, rule, 2, 4)
    np.testing.assert_array_equal(electric, 0)
    np.testing.assert_array_equal(magnetic, 0)
    u = edges.mean() + np.diff(edges)[0] / 2 * roots_legendre(2)[0]
    observed_q = hodge["meridian"](
        np.arcsin(np.sqrt((np.r_[edges, u] - hodge["INNER"]) / (hodge["OUTER"] - hodge["INNER"]))),
        "closed",
    )[0]
    knots = np.unique(np.r_[basis.t, [0, 0.5, 1, 0.37], observed_q])
    angle = np.arcsin(
        knots
        * np.sqrt(hodge["INNER"] / (hodge["OUTER"] - (hodge["OUTER"] - hodge["INNER"]) * knots**2))
    )
    a = (
        (angle[1:] + angle[:-1])[:, None] + np.diff(angle)[:, None] * roots_legendre(rule[3])[0]
    ).ravel() / 2
    expected = hodge["meridian"](a, "closed")[0]
    for points in samples.values():
        np.testing.assert_allclose(points, expected, atol=1e-15)


@pytest.mark.parametrize("degree", [3, 5, 7])
def test_line_flux_produces_the_prescribed_derivative_jumps(hodge, degree):
    """Two opposite lines give an exact piecewise-linear scalar."""
    intervals, m, nv = 4, 2, 16
    basis = hodge["splines"](intervals, degree)
    edges = np.unique(basis.t)
    z, w = roots_legendre(degree + 3)
    dual = np.broadcast_to(np.eye(3)[:2], (nv, 2, 3))
    samples = []
    for chart in hodge["CHARTS"]:
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            for q, dq in zip((a + b + (b - a) * z) / 2, (b - a) * w / 2, strict=True):
                samples.append(
                    (chart, q, dual, None, np.full(nv, dq * 2 * np.pi / nv), np.zeros((nv, 1)))
                )
    # In the pole-to-pole meridian coordinate s in [0,4], -psi''
    # is delta(s-1)-delta(s-2). The first two charts run backwards.
    charge = np.full((nv, 1), 2 * np.pi / nv)
    lines = [(hodge["CHARTS"][0], 0.0, charge), (hodge["CHARTS"][1], 0.0, -charge)]
    coeff = hodge["surface_poisson"](
        samples, intervals, m, nv, source="current_flux", line_sources=lines, degree=degree
    )
    n = len(basis.c) - 1
    for j in range(4):
        c = coeff[j * n : j * n + n + 1, 0, 0]
        qq = np.linspace(0, 1, 21)
        s = j + (1 - qq if j < 2 else qq)
        np.testing.assert_allclose(
            basis(qq) @ (c[::-1] if j < 2 else c), -np.clip(s - 1, 0, 1), atol=2e-13
        )
    np.testing.assert_allclose(coeff[:, 1:], 0, atol=1e-13)
    gram = hodge["surface_poisson"](
        samples,
        intervals,
        m,
        nv,
        source="current_flux",
        line_sources=lines,
        degree=degree,
        current_gram=True,
    )
    # |grad psi|=1 on exactly one chart of area 2*pi. The factorized
    # energy route must use the same spline bandwidth as the inverse.
    np.testing.assert_allclose(gram, [[2 * np.pi]], atol=3e-12)


def test_global_hodge_recovers_independent_potentials_on_sheared_charts(hodge):
    """Test metric, orientation, poles and all three joined traces."""
    intervals, m, nv = 4, 3, 32
    edges = np.unique(hodge["splines"](intervals).t)
    z, w = roots_legendre(12)
    v = 2 * np.pi * np.arange(nv) / nv

    def scalar(s):
        return np.stack(
            [s * (1 - s) * np.cos(v) + 3 * s * s - 2 * s**3, s * (1 - s) * (s - 0.2) * np.sin(v)],
            axis=-1,
        )

    def samples():
        for k, chart in enumerate(hodge["CHARTS"]):
            direction = -1 if k < 2 else 1
            for lo, hi in zip(edges[:-1], edges[1:], strict=True):
                for q, dq in zip((lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2, strict=True):
                    s = (k + (1 - q if k < 2 else q)) / 4
                    latitude = np.pi * (s - 0.5)
                    longitude = v + 0.2 * np.sin(2 * np.pi * s)
                    shear = 0.4 * np.pi * np.cos(2 * np.pi * s)
                    c, sn = np.cos(latitude), np.sin(latitude)
                    er = np.stack(
                        (c * np.cos(longitude), c * np.sin(longitude), sn + 0 * v), axis=-1
                    )
                    north = np.stack(
                        (-sn * np.cos(longitude), -sn * np.sin(longitude), c + 0 * v), axis=-1
                    )
                    east = np.stack((-np.sin(longitude), np.cos(longitude), 0 * v), axis=-1)
                    J = np.stack(
                        (direction * (np.pi * north + shear * c * east) / 4, c * east), axis=1
                    )
                    dual, area = hodge["dual_vectors"](J)
                    ds = np.stack(
                        (
                            (1 - 2 * s) * np.cos(v) + 6 * s * (1 - s),
                            ((1 - 2 * s) * (s - 0.2) + s * (1 - s)) * np.sin(v),
                        ),
                        axis=-1,
                    )
                    dv = np.stack(
                        (-s * (1 - s) * np.sin(v), s * (1 - s) * (s - 0.2) * np.cos(v)), axis=-1
                    )
                    grad = (
                        north[..., None] * (ds - shear * dv)[:, None, :] / np.pi
                        + east[..., None] * dv[:, None, :] / c
                    )
                    E = np.stack((grad[..., 0], np.cross(er, grad[..., 1])), axis=-1)
                    yield chart, q, dual, er, area * dq * (2 * np.pi / nv), E + er[..., None] * 0.7

    coeff = hodge["surface_poisson"](samples(), intervals, m, nv, source="electric")
    basis = hodge["splines"](intervals)
    n = len(basis.c) - 1
    V = hodge["fourier"](v, m)[0]
    for k in range(4):
        for q in [0.09, 0.57, 0.94]:
            s = (k + (1 - q if k < 2 else q)) / 4
            local = coeff[k * n : (k + 1) * n + 1]
            result = V @ np.einsum("k,kmf->mf", basis(q), local[::-1] if k < 2 else local)
            expected = scalar(s)
            np.testing.assert_allclose(result[:, [0, 3]], expected, atol=3e-12)
            np.testing.assert_allclose(result[:, [1, 2]], 0, atol=3e-12)


def test_flux_weighted_voltage_reports_correct_legendre_and_fourier_mode(hodge):
    """A nonuniform tube flux mixes raw voltage, not its test labels."""
    x, w = roots_legendre(22)
    v = 2 * np.pi * np.arange(64) / 64
    flux = 1 + 0.2 * x[:, None] * np.cos(v)
    voltage = eval_legendre(8, x)[:, None] * np.sin(7 * v) / flux
    c = hodge["voltage_moments"](x, w[:, None] * flux, voltage[..., None], 15)
    expected = np.zeros_like(c)
    expected[8, 7, 0] = -0.5j
    np.testing.assert_allclose(c, expected, atol=2e-14)


@pytest.mark.parametrize("longitudes", [60, 61])
@pytest.mark.parametrize("degree", [3, 7])
def test_voltage_band_summary_includes_high_order_and_counts_nyquist_once(
    hodge, monkeypatch, longitudes, degree
):
    """Order 30 must not disappear at the old order-28 cutoff."""
    check = hodge["closed_voltage_check"]
    monkeypatch.setitem(
        check.__globals__,
        "current_flux_density",
        lambda boundary, a, v, **kw: np.ones((a.size, 1)),
    )
    intervals, m = 4, 30
    n = len(hodge["splines"](intervals, degree).c) - 1
    coefficients = np.zeros((4 * n + 1, 2 * m + 1, 2))
    coefficients[2 * n + 1 : 3 * n, m, 0] = 1 / hodge["UNIT"]
    geometry = {"closed": {"boundaries": {hodge["INNER"]: None}}}
    modal, summary = check(coefficients, geometry, intervals, m, longitudes, 12, degree=degree)
    multiplicity = 1 if longitudes == 2 * m else 2
    expected = np.sqrt(multiplicity * np.sum(abs(modal[:, m, 0]) ** 2 / (2 * np.arange(41) + 1)))
    reported = np.sqrt(sum(v[0] ** 2 for v in summary["flux_times_voltage_bands_V"].values()))
    assert expected > 0.1
    assert reported == pytest.approx(expected, rel=2e-13)
    assert summary["observed_longitude_degree"] == longitudes // 2


@pytest.mark.parametrize(
    ("retained_degree", "retained_order", "degree", "order"),
    [(15, 28, 16, 1), (15, 28, 1, 29), (24, 36, 25, 1), (24, 36, 1, 37)],
)
def test_mapping_observer_detects_each_first_omitted_direction(
    hodge, retained_degree, retained_order, degree, order
):
    """Zero retained work need not imply zero voltage on a ribbon.

    A nonuniform flux weights the current tests. Prescribe a voltage
    whose weighted moments sit just outside either physical cutoff;
    an observer that reused those cutoffs would miss it completely.
    """
    x, w = roots_legendre(40)
    v = 2 * np.pi * np.arange(96) / 96
    flux = 1 + 0.2 * x[:, None] * np.cos(v)
    voltage = eval_legendre(degree, x)[:, None] * np.cos(order * v) / flux
    modal = hodge["voltage_moments"](x, w[:, None] * flux, voltage[..., None], 32)
    np.testing.assert_allclose(modal[: retained_degree + 1, : retained_order + 1], 0, atol=4e-13)
    expected = np.zeros_like(modal)
    expected[degree, order, 0] = 0.5
    np.testing.assert_allclose(modal, expected, atol=4e-13)
    # For a scalar-gradient field the closed ribbon measures this
    # endpoint voltage difference despite every retained row being zero.
    endpoints = np.array([0.71, 0.93])
    scalar = eval_legendre(degree, endpoints) / (1 + 0.2 * endpoints)
    assert abs(np.diff(scalar)[0]) > 1e-3


def test_radial_voltage_gradient_undoes_varying_flux_before_differentiating(hodge):
    """For |F|=12/u^2 the derivative includes the product-rule term."""
    boundary = dict(coefficients=np.zeros((3, 1, 7)), orders=np.array([0]))
    boundary["coefficients"][0, 0, 6] = 12
    v = 2 * np.pi * np.arange(96) / 96
    modal = np.zeros((41, 34, 1), dtype=complex)
    modal[6, 7, 0] = 0.5
    inner, outer = hodge["INNER"], hodge["OUTER"]
    u = (inner + 3 * outer) / 4
    terms = hodge["radial_band_gradients"](modal, boundary, 2.3, u, v)

    def voltage(radius):
        x = (2 * radius - inner - outer) / (outer - inner)
        return 2.3 * radius**2 / 12 * eval_legendre(6, x) * np.cos(7 * v)

    step = 2e-6
    expected = -(voltage(u + step) - voltage(u - step)) / (2 * step)
    np.testing.assert_allclose(terms[:, 0, 1], expected, atol=2e-8)
    np.testing.assert_array_equal(terms[:, 0, [0, 2, 3, 4]], 0)
