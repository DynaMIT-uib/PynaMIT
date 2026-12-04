"""Source work is the adjoint of physical current reconstruction."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("order", [4, 6, 10])
def test_closed_log_product_rule_has_exact_singular_moments(monkeypatch, order):
    """Integrate delta**p log(delta) without sampling its endpoint."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from circuit_sheet_work import lower_source_rule
    from scipy.special import roots_legendre

    a, weights, logs = lower_source_rule(
        dict(lower_interface_intervals=2), ("closed", 0), 8, order
    )
    z, _ = roots_legendre(order)
    span = weights[-order:].sum()
    delta = span * (1 - z) / 2
    # Remove only the analytic log(sinc(delta)) contribution. The
    # remainder is the exact product rule for 2 log(delta).
    singular_weights = logs[-order:] - 2 * weights[-order:] * np.log(np.sinc(delta / np.pi))
    for p in range(order):
        actual = singular_weights @ (delta / span) ** p
        expected = 2 * span * (np.log(span) / (p + 1) - 1 / (p + 1) ** 2)
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(
        logs[:-order], 2 * weights[:-order] * np.log(np.cos(a[:-order])), rtol=2e-15
    )
    assert np.all(a < np.pi / 2)


def test_product_rule_preserves_regular_source_nodes_and_weights(monkeypatch):
    """Only known logarithmic source moments get different weights."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from circuit_sheet_work import lower_source_rule

    for region in ("closed", "cap"):
        a, weights, logs = lower_source_rule(dict(lower_interface_intervals=4), (region, 0), 8, 6)
        assert np.all(weights > 0)
        np.testing.assert_allclose(weights.sum(), np.pi / 2, rtol=2e-15)
        if region == "cap":
            np.testing.assert_array_equal(logs, 0)
        else:
            assert np.max(abs(logs[-6:] - 2 * weights[-6:] * np.log(np.cos(a[-6:])))) > 1e-6


@pytest.mark.parametrize("degree,intervals", [(3, (8, 16, 32, 64)), (5, (8, 16)), (7, (8, 16))])
def test_lower_source_inverse_recovers_constant_alpha_dipole(
    monkeypatch, geometry, degree, intervals
):
    """Constant alpha gives j_r=2*n_z/a**3 and an exact l=1 current."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    import circuit_sheet_work as observer
    from closed_hodge_check import hodge_fields
    from scripts.tools.check_igrf_currents import INNER
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    monkeypatch.setattr(observer, "igrf_snapshot", lambda: dipole)
    raw = np.zeros((14, 1))
    raw[0] = 1  # Closed alpha=1.
    raw[[4, 5, 8, 9]] = 0.5  # (P0+P1)/(2*sin(angle))=1 on each cap.
    h = dict(
        current_amplitudes=raw,
        current_degree=3,
        current_longitude_degree=0,
        coordinates=raw,
        lifting=np.zeros((10, 1)),
        closed_log_amplitudes=np.zeros((5, 1)),
        closed_log_longitude_degree=0,
        closed_log_steady_lifting=False,
        steady=np.zeros(2),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=4,
    )
    labels = np.array([[a, 0.7, 1] for a in (0.1, 0.7, 1.1)])
    tables = []
    for region, leg in observer.CHARTS:
        x, J = tube_jacobian(geometry[region], labels)
        tables.append(
            dict(
                points=x[:, leg],
                surface_jacobian=J[:, :2, leg],
                labels=labels,
                region=np.full(len(labels), int(region == "cap")),
                leg=np.full(len(labels), leg),
            )
        )
    table = {key: np.concatenate([t[key] for t in tables]) for key in tables[0]}
    n = table["points"] / INNER
    expected = (np.array([0, 0, 1]) - n * n[:, 2, None]) / INNER**2
    errors = []
    for k in intervals:
        C, charge, _, _ = observer.sheet_current_potentials(
            h, geometry, np.array([[1.0], [0.0]]), k, 0, 8, 10, qtest=np.zeros(2), degree=degree
        )
        _, cf, df = hodge_fields(C[..., 1:], table, k, 0, degree=degree)
        np.testing.assert_allclose(charge, 0, atol=3e-14)
        np.testing.assert_array_equal(df, 0)
        errors.append(np.linalg.norm(cf[..., 0] - expected) / np.linalg.norm(expected))
    assert np.all(np.asarray(errors[1:]) < np.asarray(errors[:-1]) / 3)
    assert errors[-1] < 2e-6


@pytest.mark.parametrize("paired_log", [False, True])
@pytest.mark.parametrize("interface_m", [12, 16])
@pytest.mark.parametrize("degree", [3, 5, 7])
def test_source_work_reciprocity_keeps_lines_logs_transmission_and_gauge(
    monkeypatch, geometry, paired_log, interface_m, degree
):
    """Both Hodge parts agree with explicitly reconstructed currents."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    source = importlib.import_module("sheet_source_work")
    observer = importlib.import_module("circuit_sheet_work")
    monkeypatch.setattr(source, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(observer, "igrf_snapshot", lambda: dipole)
    rng = np.random.default_rng(882)
    width = 2 * interface_m + 1
    raw = rng.normal(size=(14 * width, 2))
    logs = np.zeros((15, 2))
    logs[:3] = rng.normal(size=(3, 2))
    h = dict(
        current_amplitudes=raw,
        current_degree=3,
        current_longitude_degree=interface_m,
        coordinates=raw,
        lifting=rng.normal(size=(10 * width, 2)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=1,
        closed_log_steady_lifting=np.array(paired_log),
        steady=np.zeros(4),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=4,
    )
    rule = (6, interface_m + 4, 2 * (interface_m + 4) + 8, degree + 3)
    C, _, rows, _ = observer.sheet_current_potentials(
        h, geometry, np.eye(4), *rule, qtest=np.zeros(4), degree=degree
    )
    if paired_log:
        assert np.max(abs(C[..., -2:])) > 1e-8
    else:
        np.testing.assert_array_equal(C[..., -2:], 0)
    basis = source.splines(rule[0], degree)
    V, Vv = observer.fourier(2 * np.pi * np.arange(rule[2]) / rule[2], rule[1])
    pairs, explicit = [], np.zeros((4, 2))
    for chart, q, dual, n, W, _ in rows:
        # Independent smooth tangential and rotational manufactured E.
        axis = np.array([0.3, -0.2, 0.7])
        electric = np.stack((axis - n * (n @ axis)[:, None], np.cross(n, axis)), axis=-1)
        gradients = observer.chart_gradients(C, chart, basis, q, dual, V, Vv)
        current = gradients[..., 1:5] + np.cross(n[..., None], gradients[..., 5:], axis=1)
        explicit += np.einsum("pci,pcj,p->ij", current, electric, W)
        pairs.append((chart, q, dual, n, W, electric))
    potentials = observer.surface_poisson(pairs, *rule[:3], source="electric", degree=degree)
    actual = source.current_work_moments(h, geometry, potentials, rule, degree=degree)
    np.testing.assert_allclose(actual, explicit, atol=3e-12, rtol=3e-11)
    if not paired_log:
        rotational = potentials.copy()
        rotational[..., :2] = 0
        np.testing.assert_array_equal(
            source.current_work_moments(h, geometry, rotational, rule, degree=degree)[2:], 0
        )
    shifted = potentials.copy()
    shifted[:, 0] += [0.9, -0.4, 1.3, -2.1]
    np.testing.assert_allclose(
        source.current_work_moments(h, geometry, shifted, rule, degree=degree),
        actual,
        atol=3e-12,
        rtol=3e-11,
    )


def test_closed_knot_extension_keeps_scalar_gradient_and_work_consistent(monkeypatch, geometry):
    """Retain every old field and the same zero endpoint traces."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from experiments.igrf.boundary_geometry import (
        lower_potential_traces,
        lower_surface_jacobian,
        potential_work_moments,
        regional_traces,
    )
    from potential_refinement import refine_regional_trial
    from scipy.sparse import eye_array
    from scripts.tools.check_igrf_interface_potential import regional_refinement_traces
    from steady_check import INNER, chart_quadrature

    table = chart_quadrature(geometry, "inner", order=5, longitudes=8)
    options = dict(
        logarithmic=True,
        shared_footprints=True,
        hermite_traces=True,
        radial_intervals=4,
        longitude_degree=2,
    )
    raw = regional_traces(table, geometry, 5, **options)[0]
    trial = dict(
        lower_potential_degree=0,
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=2,
        lower_interface_logarithmic=True,
        lower_interface_shared_footprints=True,
        lower_interface_hermite_traces=True,
        lower_interface_coordinates=np.eye(raw.shape[1]),
        projection=np.empty((0, raw.shape[1])),
        upper_interface_start=raw.shape[1],
    )
    rng = np.random.default_rng(715)
    for knots in ([0.875], [0.875, 0.9375], [0.875, 0.9375, 0.125, 0.375, 0.625]):
        fine = refine_regional_trial(trial, knots)
        values, gradients = lower_potential_traces(fine, geometry, table, fine["projection"])
        old_values, old_gradients = lower_potential_traces(
            trial, geometry, table, trial["projection"]
        )
        old = old_values.shape[1]
        np.testing.assert_allclose(values[:, :old], old_values, atol=2e-14)
        np.testing.assert_allclose(gradients[..., :old], old_gradients, atol=2e-13)
        width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
        previous = len(trial.get("lower_closed_knots", [])) * width
        total = len(knots) * width
        added = np.r_[previous:total, total + previous : 2 * total]
        new_value, new_gradient = regional_refinement_traces(
            table["labels"],
            table["region"],
            table["leg"],
            lower_surface_jacobian(geometry, table),
            knots=knots,
            radial_degree=5,
            radial_intervals=4,
            longitude_degree=2,
            spline_coefficients=fine["lower_closed_spline_coefficients"],
        )
        np.testing.assert_array_equal(values[:, old:], new_value[:, added])
        np.testing.assert_array_equal(gradients[..., old:], new_gradient[..., added])
        np.testing.assert_array_equal(values[table["region"] == 1, old:], 0)
        np.testing.assert_array_equal(gradients[table["region"] == 1, :, old:], 0)
        scalar, _ = lower_potential_traces(
            fine, geometry, table, fine["projection"], include_gradient=False
        )
        np.testing.assert_array_equal(scalar, values)
        E = rng.normal(size=table["points"].shape)
        tests = np.cross(table["points"][..., None] / INNER, gradients, axis=1)
        expected = np.einsum("pci,pc,p->i", tests, E, table["weights"])
        np.testing.assert_allclose(
            potential_work_moments(fine, geometry, table, fine["projection"], E, lower=True),
            expected,
            atol=3e-14,
        )
        # The work audit may integrate raw coordinates before applying
        # the conditioning map once; no physical work term changes.
        raw_trial = dict(fine, lower_interface_coordinates=eye_array(values.shape[1]))
        raw_work = potential_work_moments(
            raw_trial, geometry, table, fine["projection"], E, lower=True
        )
        np.testing.assert_allclose(
            fine["lower_interface_coordinates"].T @ raw_work, expected, atol=3e-14
        )
        # Later extensions must preserve the old conditioning too.
        fine["lower_interface_coordinates"] *= np.linspace(0.3, 2, values.shape[1])
        trial = fine


def test_broad_closed_refinement_is_complete_and_well_conditioned(monkeypatch):
    """A broad mesh must not use nearly dependent sequential splines."""
    from scipy.interpolate import BSpline

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from potential_refinement import refine_regional_trial
    from scripts.tools.check_igrf_interface_potential import closed_refinement_splines

    old = np.array(
        [
            0.96875,
            0.984375,
            0.9921875,
            0.99609375,
            0.998046875,
            0.953125,
            0.9765625,
            0.98828125,
            0.9453125,
            0.9609375,
            0.97265625,
            0.98046875,
            0.986328125,
            0.990234375,
        ]
    )
    knots = np.r_[old, (np.arange(15) + 0.5) / 16]
    trial = dict(
        lower_closed_knots=old,
        lower_interface_order=5,
        lower_interface_intervals=16,
        lower_interface_longitude_degree=0,
        lower_interface_coordinates=np.eye(29),
        projection=np.empty((0, 29)),
        upper_interface_start=29,
    )
    fine = refine_regional_trial(trial, knots)
    native = BSpline(np.r_[np.zeros(5), np.linspace(0, 1, 17), np.ones(5)], np.eye(21), 5)
    for knot in knots:
        native = native.insert_knot(knot)
    legacy = []
    for j, spline in enumerate(closed_refinement_splines(knots, 5, 16)):
        for knot in knots[j + 1 :]:
            spline = spline.insert_knot(knot)
        legacy.append(spline.c)
    legacy = np.column_stack(legacy)
    old_map = np.column_stack((native.c[:, 2:-2], legacy))[2:-2]
    C = fine["lower_closed_spline_coefficients"]
    new_map = np.column_stack((native.c[:, 2:-2], C))[2:-2]
    assert np.linalg.cond(old_map) > 1e12  # Reproduce the actual defect.
    assert np.linalg.cond(new_map) < 2e3
    assert new_map.shape == (46, 46)  # No mode or equation was removed.
    np.testing.assert_array_equal(C[:, : len(old)], legacy[:, : len(old)])
    np.testing.assert_array_equal(C[np.r_[0:2, len(C) - 2 : len(C)]], 0)
    # Recover every fine spline by a full solve, with no rank cutoff.
    inverse = np.linalg.solve(new_map, np.eye(len(new_map)))
    np.testing.assert_allclose(new_map @ inverse, np.eye(len(new_map)), atol=2e-13)
    np.testing.assert_array_equal(fine["lower_closed_refinement_counts"], np.r_[np.arange(15), 29])


def test_closed_source_work_detects_only_conjugate_potential_difference(monkeypatch, geometry):
    """A mapped electrostatic potential does no work on a closed FAC.

    Prescribe identical scalar traces on the two closed legs, not an
    electric field computed by the model. Conserved signed FAC fluxes
    cancel their work. Reversing one trace must break that balance.
    This checks both regular and logarithmic currents independently
    of the magnetic evolution or a numerical surface-Poisson solve.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    source = importlib.import_module("sheet_source_work")
    monkeypatch.setattr(source, "igrf_snapshot", lambda: dipole)
    rng = np.random.default_rng(295)
    raw = np.zeros((350, 2))
    raw[:100] = rng.normal(size=(100, 2))
    logs = np.zeros((15, 2))
    logs[:3] = rng.normal(size=(3, 2))
    h = dict(
        current_amplitudes=raw,
        current_degree=3,
        current_longitude_degree=12,
        coordinates=raw,
        lifting=np.zeros((250, 2)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=1,
        trial_lower_interface_intervals=4,
    )
    rule = (6, 16, 40, 6)
    n = len(source.splines(rule[0]).c) - 1
    value = rng.normal(size=(n + 1, 2 * rule[1] + 1))
    value[[0, -1]] = 0  # Join the zero cap traces and the equator.
    potentials = np.zeros((4 * n + 1, value.shape[1], 2))
    potentials[n : 2 * n + 1, :, 0] = value[::-1]
    potentials[2 * n : 3 * n + 1, :, 0] = value
    actual = source.current_work_moments(h, geometry, potentials, rule)
    np.testing.assert_allclose(actual, 0, atol=2e-12)
    potentials[n : 2 * n + 1, :, 0] *= -1
    mismatch = source.current_work_moments(h, geometry, potentials, rule)
    assert np.all(np.abs(mismatch) > 1e-5)
