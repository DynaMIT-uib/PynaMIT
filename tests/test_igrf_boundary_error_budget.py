"""Diagnostics must preserve circulation and prescribed forcing."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def budget(monkeypatch):
    """Import the diagnostic with its scientific helpers."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("boundary_error_budget")


def test_coupled_interface_observer_keeps_signed_sheet_balance(budget, geometry, monkeypatch):
    """Analytic dipole traces distinguish a sheet jump from a defect.

    E is one smooth Cartesian surface gradient. K and g have prescribed
    normal jumps, with different lower/upper divergence signs.
    Finite-distance observations need not be zero even for these exact
    interface conditions; the distances and approach trend are explicit.
    """
    check = importlib.import_module("coupled_interface_check")
    basis = check.CurrentBasis(
        geometry, closed=(3, 2), cap=(3, 2), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    primitive = np.zeros(basis.primitive_count)
    sigma = np.array([0.3, -0.2])
    for leg in (0, 1):
        primitive[basis.slices[f"sheet{leg}"].start] = sigma[leg]
    saved = dict(amplitudes=primitive[basis.keep])

    def analytic(saved, options, table, field, *, upper):
        x = table["points"]
        radius = check.OUTER if upper else check.INNER
        n = x / radius
        v = table["labels"][:, 1]
        sine = np.linalg.norm(n[:, :2], axis=1)
        e_theta = np.column_stack((n[:, 2] * np.cos(v), n[:, 2] * np.sin(v), -sine))
        # Unit-dipole transported flux per unit apex radius is 1/u^2.
        flux = 1 / check.OUTER**2
        if upper:
            strength = table["leg"] * flux * (sigma[0] - sigma[1]) / check.OUTER
        else:
            length = check.INNER * np.sqrt(check.INNER / check.OUTER)
            strength = table["region"] * flux * sigma[table["leg"]] / length
        current = strength[:, None] * e_theta
        gradient = np.column_stack((x[:, 2], np.zeros(len(x)), x[:, 0]))
        electric = gradient - n * np.sum(n * gradient, axis=1)[:, None]
        return current, electric

    monkeypatch.setattr(check, "fields", analytic)
    angles, nv = np.array([0.08, 0.04, 0.02, 0.01]), 32
    rows, arrays = check.interface_traces(
        saved, {}, geometry, basis, None, angles=angles, longitudes=nv
    )
    v = np.arange(nv) * 2 * np.pi / nv
    for row in rows:
        key = row["boundary"]
        upper = key == "upper"
        table, _ = check.paired_table(geometry, angles, v, lower=not upper)
        shape = (2, len(angles), nv, 3) if upper else (2, 2, len(angles), nv, 3)
        x = table["points"].reshape(shape)
        if not upper:
            x = x[:, int(key[-1])]
        expected = -np.sin(v) * (x[1, ..., 2] - x[0, ..., 2])
        unit = check.MAGNETIC_SCALE_T * check.REFERENCE_RADIUS_M
        np.testing.assert_allclose(
            arrays[key + "_electric_difference_V_per_m"], unit * expected, atol=3e-11
        )
        defect = arrays[key + "_current_defect_A_per_m"]
        assert np.all(defect < 0) if upper else np.all(defect > 0)
        assert max(abs(defect[-1])) < max(abs(defect[0])) / (40 if upper else 300)
        assert row["max_distance_m"][-1] < row["min_distance_m"][0]
        assert row["max_E_difference_V_per_m"][-1] > 0


@pytest.mark.parametrize("upper", [False, True])
def test_cached_boundary_hodge_recovers_gradient_and_rotation(
    budget, geometry, monkeypatch, upper
):
    """Separate analytic CF/DF fields without imposing zero curl."""
    check = importlib.import_module("coupled_voltage_check")
    axis_cf, axis_df = np.array([0.2, -0.4, 0.8]), np.array([-0.1, 0.3, 0.2])

    def exact(points):
        radius = np.linalg.norm(points, axis=1)
        normal = points / radius[:, None]
        cf = (axis_cf - normal * (normal @ axis_cf)[:, None]) / radius[:, None]
        gradient_df = (axis_df - normal * (normal @ axis_df)[:, None]) / radius[:, None]
        return cf, np.cross(normal, gradient_df)

    def load(field, points, magnetic, **kwargs):
        cf, df = exact(points)
        return magnetic, (cf + df)[..., None], np.zeros_like(points)

    monkeypatch.setattr(check, "boundary_electric", load)
    errors = []
    for k in (4, 8):
        options, saved = {}, {}
        for name, charts in (("lower", check.CHARTS), ("upper", check.UPPER_CHARTS)):
            nodes = len(charts) * (len(check.splines(k, 5).c) - 1) + 1
            options[name + "_source"], options[name + "_scalar"] = [k, 2, 16, 10, 5], [k, 2, 5]
            saved[name + "_source"] = np.zeros((nodes, 5, 2))
            saved[name + "_scalar"] = np.zeros((nodes, 5, 1))
        coefficients, summary = check.electric_hodge(
            saved,
            options,
            {"lower_interface_intervals": 4},
            geometry,
            None,
            [k, 2, 16, 10, 5],
            upper=upper,
        )
        table, tangent, _, _ = check.patch_grid(
            geometry, 0, [1.5125, 1.575], (0.4, 0.7), (np.array([]), np.array([])), order=13
        )
        if upper:
            table, _ = check.map_upper(geometry, table, tangent)
        geometry_options = (
            dict(charts=check.UPPER_CHARTS, coordinate=check.upper_meridian, radius=check.OUTER)
            if upper
            else {}
        )
        _, cf, df = check.hodge_fields(coefficients, table, k, 2, degree=5, **geometry_options)
        expected_cf, expected_df = exact(table["points"])
        errors.append(
            max(np.max(abs(cf[..., 0] - expected_cf)), np.max(abs(df[..., 0] - expected_df)))
        )
        assert summary["relative_sampled_reconstruction"] < 2e-3
    assert errors[1] < errors[0] / 8
    assert errors[1] < 2e-5


@pytest.mark.parametrize("coordinate", ["sine", "angle"])
def test_voltage_work_partition_matches_physical_current_pairings(budget, geometry, coordinate):
    """Retain signs, both Hodge parts, source means and every FAC."""
    from tests.test_igrf_current_projection import dipole

    check = importlib.import_module("coupled_voltage_check")
    basis = check.CurrentBasis(
        geometry,
        closed=(3, 2),
        cap=(3, 2),
        log_order=2,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    trial, rule = {"lower_interface_intervals": 4}, [4, 4, 20, 12, 5]
    coefficients, expected = [], np.zeros((basis.count, 2))
    rng = np.random.default_rng(742)
    for upper in (False, True):
        coordinates = basis.coordinates(primitive=True)
        boundary = (
            check.upper_current(geometry, coordinates, rule[:4], degree=5)
            if upper
            else check.lower_current(
                {"trial_lower_interface_intervals": 4},
                geometry,
                coordinates,
                dipole,
                rule[:4],
                degree=5,
            )
        )
        boundary.transform(basis.embedding)
        form = boundary.form
        form.factor()
        C = rng.normal(size=(*form.shape, 2))
        C.reshape(-1, 2)[form.fixed] = 0
        coefficients.append(C)
        current = boundary.current(np.eye(basis.count))[0]
        electric = np.concatenate(
            (form.gradient(C[..., :1]), form.gradient(C[..., 1:], rotated=True)), axis=-1
        )
        expected += np.einsum("qvci,qvcf,qv->if", current, electric, form.weights)
    actual, groups = check.current_work_parts(
        coefficients, [rule, rule], trial, geometry, dipole, basis
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=3e-12)
    assert set(groups) == set(basis.shapes)
    # Independent additive electric-potential gauges do not alter work.
    for C in coefficients:
        C[:, 0] += [0.7, -1.3]
    shifted, _ = check.current_work_parts(
        coefficients, [rule, rule], trial, geometry, dipole, basis
    )
    np.testing.assert_allclose(shifted, actual, rtol=2e-11, atol=3e-12)


def test_global_endpoint_potentials_keep_one_shared_cap_gauge(budget, geometry):
    """Detect a wrong upper voltage, though both surface curls vanish.

    Phi=cos(2*longitude)/u is constant on dipole field lines. Its
    bounded-flux-weighted cap RMS is 1/(sqrt(6)*R_upper), giving an
    independent reference when only the upper voltage is rescaled.
    """
    check = importlib.import_module("coupled_voltage_check")
    errors = []
    for k in (4, 8):
        rule, coefficients = [k, 2, 64, 8, 5], []
        basis = check.splines(k, 5)
        count = len(basis.c)
        q = np.array([basis.t[i + 1 : i + 6].mean() for i in range(count)])
        for upper, charts in enumerate((check.CHARTS, check.UPPER_CHARTS)):
            C = np.zeros((len(charts) * (count - 1) + 1, 5, 2))
            for patch, (region, _) in enumerate(charts):
                value = (
                    np.cos(np.pi * q / 2) ** 2 / check.OUTER
                    if upper
                    else (
                        (1 - q) ** 2 / check.OUTER
                        if region == "cap"
                        else 1 / check.INNER
                        - (check.OUTER - check.INNER) / (check.INNER * check.OUTER) * q**2
                    )
                )
                block = np.linalg.solve(basis(q), -value / check.UNIT)
                if patch < len(charts) // 2:
                    block = block[::-1]
                C[patch * (count - 1) : patch * (count - 1) + count, 2, 0] = block
            coefficients.append(C)
        result = check.potential_compatibility(
            coefficients, [rule, rule], geometry, order=8, longitudes=64
        )
        assert result["closed"]["weighted_rms_V"] < 1e-14
        errors.append(result["cap"]["combined_rms_V"])
    assert errors[1] < errors[0] / 20
    assert errors[1] < 2e-6

    coefficients[1] *= 0.75
    result = check.potential_compatibility(
        coefficients, [rule, rule], geometry, order=8, longitudes=64
    )
    expected = 0.25 / (np.sqrt(6) * check.OUTER)
    assert result["cap"]["combined_rms_V"] == pytest.approx(expected, rel=3e-6)
    for leg in result["separating_trace"]["cap"]:
        assert leg["weighted_rms_V"] == pytest.approx(0.25 / (np.sqrt(2) * check.OUTER))

    # Independent sphere gauges change one common cap offset only.
    for C, gauge in zip(coefficients, (3.0, 7.0), strict=True):
        C[:, 0, 0] += gauge / check.UNIT
    shifted = check.potential_compatibility(
        coefficients, [rule, rule], geometry, order=8, longitudes=64
    )
    assert shifted["cap"]["combined_rms_V"] == pytest.approx(expected, rel=3e-6)
    assert shifted["closed"]["weighted_rms_V"] < 1e-14
    assert shifted["cap"]["common_gauge_offset_V"] == pytest.approx(-4.0, abs=1e-12)


@pytest.mark.parametrize("bounds", [[1.425, 1.4875], [1.5125, 1.575], [1.4875, 1.5125]])
def test_edge_partition_preserves_the_complete_patch(budget, geometry, bounds):
    """Use continuous apex radius across the chart-angle jump."""
    table, tangent, incidence, _ = budget.patch_grid(
        geometry, 0, bounds, (0.4, 0.6), (np.array([]), np.array([])), order=6
    )
    table["tangent"] = tangent * incidence[:, :1]
    rng = np.random.default_rng(704)
    electric = rng.normal(size=(len(tangent), 3, 2, 3))
    edges = budget.edge_voltages(table, electric)
    np.testing.assert_allclose(
        edges.sum(axis=0),
        budget.UNIT * np.einsum("pcij,pc->ij", electric, table["tangent"]),
        rtol=0,
        atol=2e-14 * np.max(abs(edges)),
    )


def test_ribbon_decomposition_keeps_reconstruction_error_and_signs(budget, geometry):
    """Keep cancellation separate from convergence."""
    table, tangent, incidence, _ = budget.patch_grid(
        geometry, 1, [1.5125, 1.575], (0.4, 0.6), (np.array([]), np.array([])), order=6
    )
    table["tangent"] = tangent * incidence[:, :1]
    table["upper_tangent"] = 2 * table["tangent"]
    rng = np.random.default_rng(512)
    cf, df, error, upper = rng.normal(size=(4, len(tangent), 3, 2))
    table.update(electric=cf + df - error, upper_electric=upper)
    result = budget.ribbon_components(table, cf, df)
    terms = [
        np.asarray(result[key])
        for key in ("upper_minus_lower_cf_V", "minus_lower_df_V", "lower_reconstruction_error_V")
    ]
    np.testing.assert_allclose(sum(terms), result["ribbon_V"], rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(terms[2], budget.edge_voltages(table, error), rtol=1e-14)

    upper_cf, upper_df = rng.normal(size=(2, len(tangent), 3, 2))
    complete = budget.ribbon_components(table, cf, df, upper_hodge=(upper_cf, upper_df))
    terms = [
        np.asarray(complete[key])
        for key in (
            "cf_endpoint_difference_V",
            "minus_lower_df_V",
            "plus_upper_df_V",
            "lower_reconstruction_error_V",
            "upper_reconstruction_error_V",
        )
    ]
    np.testing.assert_allclose(sum(terms), complete["ribbon_V"], rtol=1e-14, atol=1e-12)


@pytest.mark.parametrize("changed", [None, "state", "audit"])
@pytest.mark.parametrize("degree", [3, 7])
def test_endpoint_attribution_uses_exact_states_and_paired_hodge_fields(
    budget, geometry, monkeypatch, tmp_path, changed, degree
):
    """Keep CF/DF and source contributions distinct in both fields."""
    from closed_hodge_check import splines
    from steady_work import small_trial

    from tests.test_igrf_current_projection import dipole

    h = small_trial(geometry, 1)
    rng = np.random.default_rng(512)
    states = rng.normal(size=(len(h["steady"]), 2))
    h["steady"] = states[:, -1]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    table, tangent, incidence, _ = budget.patch_grid(
        geometry, 1, [1.5125, 1.575], (0.4, 0.6), (np.array([]), np.array([])), order=4
    )
    table["tangent"] = tangent * incidence[:, :1]
    free = budget.potential_boundary_modes(
        trial,
        geometry,
        table,
        trial["projection"],
        lower=True,
        amplitudes=states[: int(trial["upper_interface_start"])],
    )
    rest = rng.normal(size=free.shape)
    current = free + rest
    _, electric, _ = budget.boundary_electric(
        dipole, table["points"], current, sheet_current=current
    )
    table.update(
        current=current,
        electric=electric,
        upper_electric=2 * electric,
        upper_tangent=table["tangent"] / 2,
    )
    observation = tmp_path / "endpoints.npz"
    np.savez(observation, **table)
    state = tmp_path / "state.npz"
    np.savez(state, **h)
    state.with_suffix(".json").write_text("{}")
    state_batch = tmp_path / "states.npz"
    np.savez(state_batch, states=states)
    geom = tmp_path / "geometry.npz"
    np.savez(geom, unused=True)
    rule = [4, 2, 12, 6]
    shape = (4 * (len(splines(rule[0], degree).c) - 1) + 1, 2 * rule[1] + 1, 2)
    coefficients = rng.normal(size=(*shape, 2))
    report = dict(
        sha256=budget.digest(state),
        geometry=str(geom),
        physical_work_rule=rule,
        lower_inverse_degree=degree,
        work_checkpoints={},
    )
    for column, key in enumerate(("seed_work_checkpoint", "final_work_checkpoint")):
        path = tmp_path / (key + ".npz")
        np.savez(path, state=states[:, column], driven=True, potentials=coefficients[..., column])
        report[key] = str(path)
        report["work_checkpoints"][str(path)] = budget.digest(path)
    monkeypatch.setattr(budget, "read_steady", lambda path: (h, geometry, report))
    monkeypatch.setattr(budget, "igrf_snapshot", lambda: dipole)
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            dict(
                checks_complete=True,
                dynamic_solve=False,
                options=dict(steady=str(state)),
                states=str(state_batch),
                states_sha256=budget.digest(state_batch),
                reference_sha256=report["sha256"],
                provenance={},
                cases=["seed", "final"],
                observations=[dict(path=str(observation), sha256=budget.digest(observation))],
            )
        )
    )
    if changed is not None:
        path = state_batch if changed == "state" else Path(report["seed_work_checkpoint"])
        np.savez(path, changed=True)
        with pytest.raises(ValueError, match="Changed"):
            budget.endpoint_attribution(validation, tmp_path / "report.json")
        return
    output = tmp_path / "report.json"
    budget.endpoint_attribution(validation, output)
    result = json.loads(output.read_text())["checks"][0]
    np.testing.assert_allclose(result["ribbon_V"], 0, atol=1e-12)
    combined = np.concatenate([coefficients[..., 0], coefficients[..., 1]], axis=-1)
    _, cf, df = budget.hodge_fields(combined[..., [0, 2, 1, 3]], table, *rule[:2], degree=degree)
    np.testing.assert_allclose(result["minus_lower_df_V"], -budget.edge_voltages(table, df))
    _, e_free, _ = budget.boundary_electric(dipole, table["points"], free, sheet_current=free)
    np.testing.assert_allclose(
        result["lower_free_potential_edges_V"], budget.edge_voltages(table, e_free)
    )
    np.testing.assert_allclose(
        np.asarray(result["lower_free_potential_edges_V"])
        + result["lower_remaining_current_edges_V"],
        result["lower_edges_V"],
        rtol=1e-13,
    )


def test_late_iterate_differences_preserve_affine_forcing(budget, tmp_path):
    """Response columns carry no extra copy of the prescribed drive."""
    rng = np.random.default_rng(93)
    directions = rng.normal(size=(5, 3))
    seed = rng.normal(size=5)
    coefficients = [[], [0.7], [0.8, -0.2], [0.9, -0.3, 0.1]]
    paths = {}
    for i in range(3):
        path = tmp_path / f"direction-{i + 1}.npz"
        np.savez(path, state=directions[:, i])
        paths[str(path)] = budget.digest(path)
    report = dict(
        history=[dict(correction_coefficients=c) for c in coefficients],
        final_work_checkpoint=str(tmp_path / "final-audit.npz"),
        work_checkpoints=paths,
    )
    final = seed + directions @ coefficients[-1]
    values = budget.iterate_differences(report, final, [1, 2])
    A = rng.normal(size=(4, 5))
    drive = rng.normal(size=4)
    fields = A @ values + drive[:, None] * [1, 0, 0]
    for column, step in enumerate([1, 2], 1):
        previous = seed + directions[:, :step] @ coefficients[step]
        np.testing.assert_allclose(values[:, column] + final, previous, atol=2e-15)
        np.testing.assert_allclose(fields[:, 0] + fields[:, column], A @ previous + drive)


def test_lower_inverse_control_keeps_saved_degree_and_response(budget, monkeypatch, tmp_path):
    """Retain the degree-seven inverse in the observer."""
    import sys

    import lower_current_inverse_check as audit

    states = np.arange(14.0).reshape(7, 2)
    h = dict(
        steady=states[:, 1],
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.ones(3),
    )
    state, geometry = tmp_path / "steady.npz", tmp_path / "geometry.npz"
    np.savez(state, **h)
    np.savez(geometry, unused=True)
    report = dict(sha256=budget.digest(state), geometry=str(geometry), lower_inverse_degree=7)
    state.with_suffix(".json").write_text(json.dumps(report))
    batch = tmp_path / "states.npz"
    np.savez(batch, states=states)
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            dict(
                checks_complete=True,
                dynamic_solve=False,
                reference_sha256=report["sha256"],
                options=dict(steady=str(state)),
                states=str(batch),
                states_sha256=budget.digest(batch),
                observations=[],
            )
        )
    )
    monkeypatch.setattr(audit, "read_steady", lambda path: (h, None, report))
    monkeypatch.setattr(audit, "igrf_snapshot", lambda: None)

    def source_inverse(h, geometry, observed, *rule, qtest, degree):
        assert degree == 7
        np.testing.assert_array_equal(observed[:, :2], states)
        np.testing.assert_array_equal(observed[:, 2], states[:, 1] - states[:, 0])
        np.testing.assert_array_equal(qtest, np.zeros(3))
        raise RuntimeError("source reached")

    monkeypatch.setattr(audit, "sheet_current_potentials", source_inverse)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lower_current_inverse_check",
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


def test_saved_direction_changes_are_rejected(budget, tmp_path):
    """The error budget must belong to the saved numerical solve."""
    path = tmp_path / "direction-1.npz"
    np.savez(path, state=np.ones(2))
    report = dict(
        history=[dict(correction_coefficients=[1.0])],
        final_work_checkpoint=str(tmp_path / "final-audit.npz"),
        work_checkpoints={str(path): "changed"},
    )
    with pytest.raises(ValueError, match="Changed saved solver direction"):
        budget.iterate_differences(report, np.ones(2), [0])


def test_cap_radial_tests_use_the_hodge_coordinate_derivative(budget):
    """d/dq=(cos(a)/sin(a)) d/d(sin(a)), not d/da."""
    from cap_radial_closure import cap_test_derivatives
    from scipy.interpolate import BSpline

    intervals, degree = 16, 5
    knots = np.r_[np.zeros(degree + 1), np.arange(1, intervals) / intervals, np.ones(degree + 1)]
    spline = BSpline(knots, np.eye(intervals + degree), degree)
    a, step = 0.3, 1e-6
    q = 1 - np.cos(a)
    values = [spline(np.sqrt(2 * s - s * s))[4:-2] for s in (q - step, q + step)]
    np.testing.assert_allclose(
        cap_test_derivatives(a, intervals, degree),
        (values[1] - values[0]) / (2 * step),
        rtol=2e-7,
        atol=1e-7,
    )


def test_cap_tests_annihilate_a_gradient_and_detect_a_rotated_gradient(budget, geometry):
    """Faraday tests are independent of the solved boundary matrix."""
    from cap_radial_closure import cap_test_work
    from closed_hodge_check import splines

    k, m, nv = 8, 2, 24
    n = len(splines(k).c)
    coefficients = np.zeros((4 * (n - 1) + 1, 2 * m + 1, 2))
    # A nonconstant axisymmetric stream on both caps; no fitted E.
    coefficients[:, 0, 1] = np.sin(np.linspace(0, 2 * np.pi, len(coefficients)))
    coefficients[:, 1, 0] = np.cos(np.linspace(0, np.pi, len(coefficients)))
    trial = dict(
        lower_interface_intervals=4, lower_interface_order=5, lower_closed_knots=np.array([])
    )
    work, norm, power, offsets = cap_test_work(
        trial, geometry, coefficients, (k, m, nv, 6), [4, 8], 6
    )
    assert np.all(norm > 0) and np.all(power > 0)
    normalized = work / np.sqrt(norm[..., None] * power[:, None, :])
    assert np.max(abs(normalized[..., 0])) < 1e-6
    assert np.max(abs(normalized[..., 1])) > 0.05
    assert np.max(abs(normalized)) <= 1 + 1e-12
    np.testing.assert_array_equal(offsets, [0, 3, 10])


def test_cap_physical_gradient_control_keeps_the_trial_unchanged(budget, geometry):
    """Test a Cartesian scalar, not a solved Hodge field."""
    from cap_radial_closure import cap_test_work
    from closed_hodge_check import splines
    from steady_check import INNER

    k, m, nv = 8, 2, 24
    coefficients = np.zeros((4 * (len(splines(k).c) - 1) + 1, 2 * m + 1, 2))
    trial = dict(
        lower_interface_intervals=4, lower_interface_order=5, lower_closed_knots=np.array([])
    )

    def gradient(chart, q, dual, table):
        n = table["points"] / INNER
        return np.array([1.0, 0.0, 0.0]) - n * n[:, :1]

    work, norm, power, _ = cap_test_work(
        trial, geometry, coefficients, (k, m, nv, 6), [4, 8], 6, load=gradient
    )
    normalized = work[..., 1] / np.sqrt(norm * power[:, 1, None])
    assert np.max(abs(normalized)) < 1e-12
    assert trial["lower_interface_intervals"] == 4


@pytest.mark.parametrize("changed", [False, True])
def test_replay_uses_verified_saved_fields(budget, geometry, tmp_path, changed):
    """Correct reductions without altering the physical evidence."""
    table, tangent, incidence, _ = budget.patch_grid(
        geometry, 0, [1.4875, 1.5125], (0.4, 0.6), (np.array([]), np.array([])), order=4
    )
    table["tangent"] = tangent * incidence[:, :1]
    electric = np.random.default_rng(91).normal(size=(len(tangent), 3, 1))
    observation, fields = tmp_path / "path.npz", tmp_path / "fields.npz"
    np.savez(observation, **table, electric=electric)
    np.savez(fields, cf=electric, df=np.zeros_like(electric))
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            dict(observations=[dict(path=str(observation), sha256=budget.digest(observation))])
        )
    )
    report = tmp_path / "original.json"
    original = dict(
        complete=True,
        options=dict(validation=str(validation)),
        provenance={str(validation): budget.digest(validation)},
        checks=[
            dict(
                name="hodge-crossing",
                observation=str(observation),
                arrays=str(fields),
                sha256=budget.digest(fields),
                direct_loop_V=999,
            )
        ],
    )
    report.write_text(json.dumps(original))
    if changed:
        np.savez(fields, cf=2 * electric, df=np.zeros_like(electric))
    output = tmp_path / "corrected.json"
    if changed:
        with pytest.raises(ValueError, match="Changed saved fields"):
            budget.replay_hodge_summaries(report, output)
        assert not output.exists()
    else:
        budget.replay_hodge_summaries(report, output)
        replay = json.loads(output.read_text())
        expected = budget.UNIT * np.einsum("pc,pc->", electric[..., 0], table["tangent"])
        assert replay["checks"][0]["direct_loop_V"] == pytest.approx(expected)
        assert replay["checks"][0]["hodge_loop_V"] == pytest.approx(expected)
        assert replay["summary_replay"]["input_sha256"] == budget.digest(report)
        assert json.loads(report.read_text()) == original
