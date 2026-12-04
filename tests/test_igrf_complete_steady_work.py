"""Full work assembly versus independent source-adjoint action."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def work(monkeypatch):
    """Use the analytic dipole for isolated numerical contracts."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.import_module("steady_work")
    for name in ("steady_work", "circuit_sheet_work", "sheet_source_work"):
        monkeypatch.setattr(importlib.import_module(name), "igrf_snapshot", lambda: dipole)
    return module


def test_small_trial_retains_nested_current_spaces_and_exact_balance(work, geometry):
    """Refinement retains every old FAC and sheet direction."""
    previous = None
    for level in (1, 2, 3):
        h = work.small_trial(geometry, level)
        Q = h["coordinates"]
        np.testing.assert_allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=2e-15)
        if previous is not None:
            np.testing.assert_allclose(Q @ (Q.T @ previous), previous, atol=2e-14)
        # The raw layout is not a second physical truncation.
        assert Q.shape[0] == 350
        assert np.any(Q[:100]) and np.any(Q[100:300]) and np.any(Q[300:])
        previous = Q


@pytest.mark.parametrize("degree", [3, 7])
@pytest.mark.parametrize("joined", [False, True])
def test_upper_source_action_preserves_physical_power_and_reciprocity(
    work, geometry, monkeypatch, degree, joined
):
    """Compare source-adjoint work to direct g_test.E surface integrals.

    Keep free potentials, cap FACs and both sheet traces in separate
    columns. The expected cross powers use physical currents, not the
    computed work vector or a preassembled Gram matrix.
    """
    import upper_source_work as upper

    monkeypatch.setattr(upper, "igrf_snapshot", lambda: dipole)
    h = work.small_trial(geometry, 1, longitude_degree=1)
    if joined:
        from joined_steady_prepare import rebuild_trial

        h, _ = rebuild_trial(h, geometry, intervals=2, degree=3, longitude=2)
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    states = np.random.default_rng(616).normal(size=(len(h["steady"]), 4))
    states[:lower] = 0
    states[first:, :2] = 0
    states[:first, 2:] = 0
    # Closed logarithmic FACs have no upper boundary trace.
    states[first + h["current_amplitudes"].shape[1] :] = 0
    physical, poisson = upper.boundary_electric, upper.surface_poisson
    current, integrals = [], []

    def record_current(*args, **kwargs):
        result = physical(*args, **kwargs)
        current.append(result[0])
        return result

    def integrate(samples, *args, **kwargs):
        direct = np.zeros((4, 4))

        def measured():
            for row in samples:
                _, _, _, _, weights, E = row
                direct[:] += np.einsum("pci,pcj,p->ij", current.pop(), E, weights)
                yield row

        result = poisson(measured(), *args, **kwargs)
        integrals.append(direct)
        return result

    monkeypatch.setattr(upper, "boundary_electric", record_current)
    monkeypatch.setattr(upper, "surface_poisson", integrate)
    rule = (4, 4, 24, 10)
    homogeneous, loss, forcing, _, _ = upper.upper_boundary_work(
        h, geometry, states, rule, degree=degree, driven=False
    )
    gram = states.T @ homogeneous
    np.testing.assert_allclose(gram, integrals[-1], rtol=3e-11, atol=3e-12)
    np.testing.assert_allclose(gram, gram.T, rtol=3e-11, atol=3e-12)
    np.testing.assert_allclose(np.diag(gram), loss, rtol=3e-11, atol=3e-12)
    np.testing.assert_array_equal(forcing, 0)
    assert np.min(np.linalg.eigvalsh(gram)) > 0
    driven, loss, forcing, _, _ = upper.upper_boundary_work(
        h, geometry, states, rule, degree=degree, driven=True
    )
    np.testing.assert_allclose(states.T @ driven, integrals[-1], rtol=3e-11, atol=3e-12)
    np.testing.assert_allclose(np.diag(states.T @ driven), loss + forcing, rtol=3e-11, atol=3e-12)
    # The affine drive is identical in every column, not state-scaled.
    delta = driven - homogeneous
    np.testing.assert_allclose(delta, np.broadcast_to(delta[:, :1], delta.shape), atol=3e-12)


@pytest.mark.parametrize("iterations", [2, 5])
def test_affine_residual_minimization_preserves_equations_and_forcing(work, iterations):
    """Recycle iterates without changing the physical operator."""
    from steady_work_refinement import minimum_residual_state

    rng = np.random.default_rng(716)
    A = rng.normal(size=(4, 4)) + 5 * np.eye(4)  # Nonsymmetric work.
    forcing = rng.normal(size=4)
    states = np.vstack((rng.normal(size=(4, iterations)), np.zeros(iterations)))
    physical = A @ states[:4] + forcing[:, None]
    scale = np.sqrt(np.diag(A))
    state, predicted, weights = minimum_residual_state(states, physical, scale)
    assert state[-1] == 0  # Omitted coordinates remain zero, not fixed rows.
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(A @ state[:4] + forcing, predicted, atol=2e-14)
    np.testing.assert_allclose(states @ weights, state, atol=2e-14)
    assert np.linalg.norm(predicted / scale) <= min(
        np.linalg.norm(physical / scale[:, None], axis=0)
    )
    if iterations == 5:
        np.testing.assert_allclose(state[:4], np.linalg.solve(A, -forcing), atol=2e-14)


def test_residual_minimization_handles_a_noncontractive_preconditioner(work):
    """A poor search-direction matrix must not dictate convergence.

    The fixed correction diverges although the physical work is
    coercive. Recycle physical residuals without changing that work,
    its drive, or the retained space; independently check the answer.
    """
    from steady_work_refinement import minimum_residual_state

    A = np.diag([2.0, 3.0, 4.0, 5.0])
    A += np.diag([0.4, -0.2, 0.3], 1) - np.diag([0.4, -0.2, 0.3], -1)
    forcing = np.array([1.0, -2.0, 0.5, 3.0])
    scale = np.sqrt(np.diag(A))
    states = [np.zeros(4)]
    residuals = [forcing]
    for _ in range(2):
        states.append(states[-1] - residuals[-1])  # Identity preconditioner.
        residuals.append(A @ states[-1] + forcing)
    assert np.linalg.norm(residuals[-1]) > np.linalg.norm(residuals[0])
    for step in range(3):
        state, predicted, _ = minimum_residual_state(
            np.column_stack(states), np.column_stack(residuals), scale
        )
        if step < 2:
            states.append(state - predicted)
            residuals.append(A @ states[-1] + forcing)
    np.testing.assert_allclose(A @ state + forcing, 0, atol=1e-13)
    np.testing.assert_allclose(state, np.linalg.solve(A, -forcing), atol=1e-13)


def test_recycled_physical_work_replaces_upper_form_and_drive_exactly(work):
    """Reusing lower work retains Hall terms and every new upper row."""
    from steady_work_refinement import minimum_residual_state

    rng = np.random.default_rng(818)
    kept = np.array([0, 1, 3, 4, 5])
    old_upper, upper = np.array([1, 3, 4]), np.array([1, 2, 4, 5])
    lower = np.diag([2.0, 3.0, 4.0, 5.0, 6.0])
    lower[1, 3], lower[3, 1] = 0.4, -0.4
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(4, 4))
    A, B = A.T @ A, B.T @ B
    old_drive, drive = rng.normal(size=3), rng.normal(size=4)
    old_states = rng.normal(size=(5, 4))
    old_work = lower @ old_states
    old_work[old_upper] += A @ old_states[old_upper] + old_drive[:, None]
    states, recycled = np.zeros((6, 4)), np.zeros((6, 4))
    states[kept], recycled[kept] = old_states, old_work
    recycled[kept[old_upper]] -= A @ states[kept[old_upper]] + old_drive[:, None]
    recycled[upper] += B @ states[upper] + drive[:, None]
    complete, forcing = np.zeros((6, 6)), np.zeros(6)
    complete[np.ix_(kept, kept)] = lower
    complete[np.ix_(upper, upper)] += B
    forcing[upper] = drive
    np.testing.assert_allclose(recycled, complete @ states + forcing[:, None], atol=2e-14)
    state, predicted, _ = minimum_residual_state(states, recycled, np.sqrt(np.diag(complete)))
    np.testing.assert_allclose(predicted, complete @ state + forcing, atol=2e-14)
    assert state[2] == 0  # Reuse alone adds no new coordinate response.


@pytest.mark.parametrize("loop_oriented", [False, True])
@pytest.mark.parametrize("inverse_degree", [3, 7])
def test_hodge_gradient_ribbon_uses_scalar_endpoints(
    work, geometry, loop_oriented, inverse_degree
):
    """Gradient quadrature agrees with its exact scalar integral."""
    from closed_hodge_check import UNIT, hodge_fields, splines
    from patch_grid import patch_grid
    from steady_closure_check import gradient_edge_voltages

    k, m = 5, 3
    knots = np.unique(splines(k, inverse_degree).t)
    nodes = 4 * (len(splines(k, inverse_degree).c) - 1) + 1
    coefficients = np.random.default_rng(28).normal(size=(nodes, 2 * m + 1, 2))
    bounds, longitude = [1.2, 1.43], [0.62, 0.81]
    exact = gradient_edge_voltages(
        coefficients,
        geometry,
        bounds,
        longitude,
        k,
        m,
        inverse_degree=inverse_degree,
        loop_oriented=loop_oriented,
    )
    for leg in (0, 1):
        table, dl, signs, _ = patch_grid(
            geometry, leg, bounds, longitude, (knots[1:-1], knots[1:-1]), order=20
        )
        cf = hodge_fields(coefficients, table, k, m, degree=inverse_degree)[1][..., 0]
        a, v = table["labels"][:, :2].T
        masks = v == v.min(), v == v.max(), a == a.min(), a == a.max()
        orientation = signs[:, 0] if loop_oriented else np.ones(len(cf))
        actual = [
            UNIT * np.einsum("pc,pc,p->", cf[mask], dl[mask], orientation[mask]) for mask in masks
        ]
        np.testing.assert_allclose(actual, exact[leg], rtol=1e-12, atol=1e-11 * UNIT)
        loop = exact[leg] if loop_oriented else exact[leg] * [1, -1, -1, 1]
        np.testing.assert_allclose(loop.sum(), 0, atol=1e-15 * UNIT)


def test_hodge_check_reuses_closed_edges_without_other_patch_points(work, geometry):
    """The shared-strip loop equals the independently built loop."""
    from patch_grid import patch_grid
    from steady_closure_check import closed_patch_fields

    edges, longitude = [1.425, 1.4875, 1.5125, 1.575], [0.5, 0.7]
    knots = (np.array([0.9375]), np.array([0.5]))
    table, dl, incidence, patches = patch_grid(geometry, 0, edges, longitude, knots, order=4)
    electric = table["points"] ** 2
    selected = closed_patch_fields(dict(table, tangent=dl, incidence=incidence, electric=electric))
    direct, direct_dl, direct_signs, _ = patch_grid(
        geometry, 0, edges[:2], longitude, knots, order=4
    )
    np.testing.assert_array_equal(selected["points"], direct["points"])
    np.testing.assert_array_equal(selected["electric"], direct["points"] ** 2)
    np.testing.assert_array_equal(selected["tangent"], direct_dl * direct_signs[:, :1])
    with pytest.raises(ValueError, match="exactly one"):
        closed_patch_fields(
            dict(table, tangent=dl, incidence=np.repeat(incidence, 2, axis=1), electric=electric)
        )


@pytest.mark.parametrize("kind", ["lower", "complete", "refinement", "final-audit"])
def test_hodge_reader_uses_hash_checked_final_work_state(work, tmp_path, kind):
    """Reusing final work cannot select an old iterate."""
    import json

    from steady_closure_check import read_work_hodge

    path = tmp_path / "work.json"
    state, potential = np.arange(3.0), np.arange(12.0).reshape(3, 2, 2)
    rule = [8, 4, 16, 4]
    if kind in ("refinement", "final-audit"):
        path.with_suffix(".parts").mkdir()
        saved = path.with_suffix(".parts") / (
            "step-2.npz" if kind == "refinement" else "final-audit.npz"
        )
        np.savez(saved, state=state, potentials=potential)
        report = dict(
            sha256="state-hash",
            history=[dict(step=0), dict(step=1), dict(step=2)],
            physical_work_rule=rule,
            work_checkpoints={str(saved): work.digest(saved)},
        )
        if kind == "final-audit":
            report["final_work_checkpoint"] = str(saved)
            # An older iterate must not override the explicit audit.
            old = saved.with_name("step-2.npz")
            np.savez(old, state=state + 1, potentials=-potential)
            report["work_checkpoints"][str(old)] = work.digest(old)
    else:
        saved = path.with_suffix(".npz")
        np.savez(saved, state=state, potentials=potential)
        report = (
            dict(
                steady_sha256="state-hash",
                complete_work_action=True,
                sha256=work.digest(saved),
                options=dict(lower_rule=rule),
            )
            if kind == "complete"
            else dict(steady_sha256="state-hash", arrays_sha256=work.digest(saved), rule=rule)
        )
    path.write_text(json.dumps(report))
    fields, actual_path = read_work_hodge(path, state, "state-hash")
    assert actual_path == saved
    assert list(fields[:4]) == rule
    np.testing.assert_array_equal(fields[4], potential)
    with pytest.raises(ValueError, match="identical state"):
        read_work_hodge(path, state, "different-hash")
    if kind != "lower":
        with pytest.raises(AssertionError):
            read_work_hodge(path, state + 1, "state-hash")
    np.savez(saved, state=state, potentials=potential + 1)
    with pytest.raises(ValueError, match="Changed electric Hodge"):
        read_work_hodge(path, state, "state-hash")


def test_hodge_reader_keeps_batched_cf_df_pair_with_exact_state(work, tmp_path):
    """CF columns precede all DF columns; fields are not interleaved."""
    import json

    from steady_closure_check import read_work_hodge

    path, saved = tmp_path / "work.json", tmp_path / "final-audit.npz"
    states = np.arange(12.0).reshape(4, 3)
    potentials = np.arange(36.0).reshape(3, 2, 6)
    np.savez(saved, states=states, potentials=potentials)
    report = dict(
        sha256="state-hash",
        final_work_checkpoint=str(saved),
        physical_work_rule=[8, 4, 16, 4],
        work_checkpoints={str(saved): work.digest(saved)},
    )
    path.write_text(json.dumps(report))
    for field in range(3):
        actual, _ = read_work_hodge(path, states[:, field], "state-hash")
        np.testing.assert_array_equal(actual[4], potentials[..., [field, 3 + field]])
    with pytest.raises(ValueError, match="one exact state"):
        read_work_hodge(path, states[:, 0] + 0.5, "state-hash")
    np.savez(saved, states=np.repeat(states[:, :1], 3, axis=1), potentials=potentials)
    report["work_checkpoints"][str(saved)] = work.digest(saved)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="one exact state"):
        read_work_hodge(path, states[:, 0], "state-hash")


@pytest.mark.parametrize("longitude_count", [5, 6])
@pytest.mark.parametrize("inverse_degree", [3, 7])
def test_closure_report_counts_the_last_fourier_bin_correctly(
    work, tmp_path, monkeypatch, longitude_count, inverse_degree
):
    """The highest positive frequency has a partner on odd grids."""
    import json
    import sys

    import steady_closure_check as observer

    steady, paths, audit, mesh = [
        tmp_path / n for n in ("steady.npz", "paths.json", "audit.json", "mesh.npz")
    ]
    h = dict(steady=np.ones(2), trial_lower_interface_longitude_degree=np.array(1))
    np.savez(steady, **h)
    steady.with_suffix(".json").write_text("{}")
    np.savez(mesh, marker=1)
    audit.write_text(json.dumps(dict(lower_inverse_degree=inverse_degree)))
    stored = dict(states=np.ones((2, 1)))
    for leg in (0, 1):
        prefix = f"closed-v0.7-leg{leg}_"
        stored[prefix + "labels"] = np.array([[0.2, 0.6, 1], [0.4, 0.8, 1]])
        stored[prefix + "tangent"] = np.ones((2, 3))
        stored[prefix + "electric"] = np.zeros((2, 3, 1))
    np.savez(paths.with_suffix(".npz"), **stored)
    paths.write_text(
        json.dumps(
            dict(
                steady_sha256=["state-hash"],
                arrays_sha256=work.digest(paths.with_suffix(".npz")),
                cases=[str(steady)],
                paths=dict(longitudes=[0.7]),
            )
        )
    )
    monkeypatch.setattr(
        observer, "read_steady", lambda p: (h, {}, dict(sha256="state-hash", geometry=str(mesh)))
    )
    monkeypatch.setattr(observer, "embed_state", lambda old, new: old["steady"])
    coeff = np.zeros((5, 5, 2))
    monkeypatch.setattr(
        observer, "read_work_hodge", lambda *a: ((1, 2, longitude_count, 3, coeff), audit)
    )
    modal = np.zeros((3, longitude_count // 2 + 1, 1), complex)
    modal[0, -1, 0] = 1

    def voltage_check(*args, degree):
        assert degree == inverse_degree
        return modal, {}

    def fields(*args, degree):
        assert degree == inverse_degree
        return None, np.zeros((2, 3, 2)), np.zeros((2, 3, 2))

    def edge_voltages(*args, **kwargs):
        assert kwargs["inverse_degree"] == inverse_degree
        return np.zeros((2, 4))

    monkeypatch.setattr(observer, "closed_voltage_check", voltage_check)
    monkeypatch.setattr(observer, "hodge_fields", fields)
    monkeypatch.setattr(observer, "gradient_edge_voltages", edge_voltages)
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "steady_closure_check",
            "--steady",
            str(steady),
            "--paths",
            str(paths),
            "--work-reports",
            str(audit),
            "--output",
            str(output),
        ],
    )
    observer.main()
    record = json.loads(output.read_text())["records"][0]
    assert record["inverse_degree"] == inverse_degree
    result = record["closed_voltage"]
    power = np.array(result["flux_times_voltage_Fourier_rms_V"]) ** 2
    np.testing.assert_array_equal(power[:-1], 0)
    assert power[-1] == pytest.approx(1 if longitude_count % 2 == 0 else 2)


@pytest.mark.parametrize("representation", ["dense", "sample-factor", "source-inverse"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("same_space", [False, True])
def test_steady_validation_keeps_final_state_cross_work_and_missed_target(
    work, tmp_path, monkeypatch, representation, batched, same_space
):
    """Keep the exact states and every cross-work term."""
    import json
    import sys

    import steady_validation as observer

    direct_power = representation != "dense"
    parent, steady, coordinates, upper, audit, mesh = [
        tmp_path / name
        for name in (
            "parent.npz",
            "state.npz",
            "coordinates.npz",
            "upper.npz",
            "audit.npz",
            "mesh.npz",
        )
    ]
    state = np.array([0.2, -0.4, 0.7, 0.5])
    old_state = np.array([0.1, 0.3, -0.2])
    kept, added = np.array([0, 2, 3]), np.array([1])
    if same_space:
        old_state = np.array([0.1, 0.2, 0.3, -0.2])
        kept, added = np.arange(4), np.array([], dtype=int)
    metadata = dict(
        trial_marker=np.array(7),
        trial_upper_interface_start=np.array(1),
        trial_upper_potential_coordinates=np.ones(1),
    )
    h = dict(steady=state, **metadata)
    np.savez(steady, **h)
    np.savez(parent, steady=old_state)
    parent.with_suffix(".json").write_text("{}")
    transfer = (
        dict(retained=kept, added_current=added) if direct_power else dict(kept=kept, added=added)
    )
    np.savez(coordinates, **h, **transfer)
    np.savez(mesh, marker=1)
    indices = np.array([1, 2, 3])
    D = np.array([[2.0, -0.5, 0.2], [-0.5, 3.0, 0.1], [0.2, 0.1, 1.5]])
    f = np.array([0.3, -0.7, -0.2])
    lower_D = 1.3 * np.eye(4)
    lower_D[0, 2], lower_D[2, 0] = 0.8, -0.8  # Nondissipative Hall pair.
    lower_loss = state @ lower_D @ state
    physical_work = lower_D @ state
    physical_work[indices] += D @ state[indices] + f
    potential = np.arange(12.0).reshape(3, 2, 2)
    np.savez(upper, indices=indices, D=D, f=f)
    np.savez(
        audit,
        state=state,
        work=physical_work,
        power=[lower_loss],
        charge=[0, 0, 0],
        potentials=potential,
        **(
            dict(upper_power=state[indices] @ D @ state[indices], drive_power=f @ state[indices])
            if direct_power
            else {}
        ),
    )
    report = dict(
        geometry=str(mesh),
        sha256=work.digest(steady),
        final_work_checkpoint=str(audit),
        work_checkpoints={str(audit): work.digest(audit)},
        physical_work_rule=[4, 2, 8, 3],
        upper_work=str(upper),
        provenance={str(p): work.digest(p) for p in (parent, coordinates, upper)},
        work_converged=False,
        history=[dict(physical_relative_residual=1.2e-11)],
    )
    if direct_power:
        report["upper_work_representation"] = representation
        del report["upper_work"]  # The observer must not need a dense Gram.
    if same_space:
        report["lower_inverse_degree"] = 7
    steady.with_suffix(".json").write_text(json.dumps(report))
    other = tmp_path / "comparison.npz"
    if batched:
        np.savez(other, **h)
        other.with_suffix(".json").write_text(json.dumps(report))
    monkeypatch.setattr(
        observer,
        "read_steady",
        lambda p: (
            (h, {}, report)
            if p in (steady, other)
            else (dict(steady=old_state, **metadata), {}, {})
        ),
    )

    def voltage(coefficients, geometry, *rule, degree):
        np.testing.assert_array_equal(coefficients, potential)
        assert rule == (4, 2, 8, 3)
        assert degree == (7 if same_space else 3)
        return np.zeros((3, 2, 1)), dict(marker="final-audit")

    def paths(trial, geometry, states, parts, **options):
        np.testing.assert_array_equal(states[:, -1], state)
        if batched:
            assert states.shape[1] == 3
            np.testing.assert_array_equal(states[:, 1], state)
        np.testing.assert_array_equal(states[kept, 0], old_state)
        np.testing.assert_array_equal(states[added, 0], 0)
        assert options["source_order"] == 32
        return [dict(marker="same-state")], []

    monkeypatch.setattr(observer, "closed_voltage_check", voltage)
    monkeypatch.setattr(observer, "physical_path_checks", paths)
    trace_calls = []

    def traces(trial, geometry, amplitudes, *, lower, degrees, order, longitudes):
        assert trial["upper_interface_start"] == 1
        assert degrees == [24, 48, 72] and order == 12 and longitudes == 256
        selected = slice(0, 1) if lower else slice(1, 2)
        np.testing.assert_array_equal(amplitudes[:, -1], state[selected])
        expected_seed = np.zeros_like(state)
        expected_seed[kept] = old_state
        np.testing.assert_array_equal(amplitudes[:, 0], expected_seed[selected])
        assert amplitudes.shape[1] == (3 if batched else 2)
        trace_calls.append(lower)
        return dict(marker="same-state-free-traces"), amplitudes, amplitudes

    monkeypatch.setattr(observer, "boundary_trace_check", traces)
    output = tmp_path / "validation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "steady_validation",
            "--steady",
            str(steady),
            "--parent",
            str(parent),
            *([] if same_space else ["--coordinates", str(coordinates)]),
            *(["--comparisons", str(other)] if batched else []),
            "--output",
            str(output),
        ],
    )
    observer.main()
    result = json.loads(output.read_text())
    assert result["options"]["steady"] == str(steady)
    assert result["reference_sha256"] == report["sha256"]
    saved_states = Path(result["states"])
    assert result["states_sha256"] == work.digest(saved_states)
    with np.load(saved_states) as saved:
        np.testing.assert_array_equal(saved["states"][:, -1], state)
    assert not output.with_name(output.stem + "-comparison.json").exists()
    power = result["steady_power"]
    unit = observer.MAGNETIC_SCALE_T**2 * observer.REFERENCE_RADIUS_M**3 / observer.MU0
    assert power["lower_dissipation_W"] == pytest.approx(unit * lower_loss)
    assert power["upper_dissipation_W"] == pytest.approx(
        unit * (state[indices] @ D @ state[indices])
    )
    assert power["drive_power_W"] == pytest.approx(unit * (f @ state[indices]))
    assert abs(power["lower_source_reciprocity_relative"]) < 1e-15
    assert result["checks_complete"]
    assert trace_calls == [True, False]
    assert result["free_potential_continuation"]["lower"]["marker"] == "same-state-free-traces"
    trace_path = output.with_suffix(".parts") / "free-potential-traces.npz"
    assert result["provenance"][str(trace_path)] == work.digest(trace_path)
    with np.load(trace_path) as saved:
        np.testing.assert_array_equal(saved["upper_gradient_projection"][:, -1], state[1:2])
    assert not result["work_converged"] and not result["full_model_accepted"]
    assert result["work_relative_residual"] == 1.2e-11
    assert result["mapping_spectrum"]["marker"] == "final-audit"
    assert len(result["comparison_power"]) == int(batched)
    if batched:
        assert result["comparison_power"][0]["power"] == result["steady_power"]


@pytest.mark.parametrize("changed_space", [False, True])
def test_upper_observer_keeps_state_separate_from_work_norm(
    work, geometry, monkeypatch, tmp_path, changed_space
):
    """A metric reference cannot replace the physical state or space."""
    import json
    import sys

    import upper_closure_check as observer

    h = work.small_trial(geometry, 1)
    h["steady"] = np.arange(len(h["steady"]), dtype=float)
    other = {k: v.copy() for k, v in h.items()}
    other["steady"] *= 2
    if changed_space:
        other["coordinates"][0, 0] += 1
    source, norm, mesh, output = (
        tmp_path / name for name in ("state.npz", "norm.npz", "mesh.npz", "check.json")
    )
    np.savez(source, **h)  # No matrix belongs to this physical state.
    np.savez(norm, **other, D=np.eye(len(h["steady"])), f=np.ones(len(h["steady"])))
    np.savez(mesh, marker=1)
    for p in (source, norm):
        p.with_suffix(".json").write_text("{}")
    parent = dict(
        geometry=str(mesh), sha256=work.digest(source), provenance={str(mesh): work.digest(mesh)}
    )
    monkeypatch.setattr(
        observer, "read_steady", lambda p: (h if p == source else other, geometry, parent)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upper",
            "--steady",
            str(source),
            "--norm-reference",
            str(norm),
            "--prepare-only",
            "--output",
            str(output),
        ],
    )
    if changed_space:
        with pytest.raises(AssertionError):
            observer.main()
    else:
        observer.main()
        with np.load(output.with_suffix(".npz")) as saved:
            np.testing.assert_array_equal(saved["states"], h["steady"][:, None])
        report = json.loads(output.read_text())
        assert report["solves"] == []
        assert report["options"]["norm_reference"] == str(norm)
        assert report["provenance"][str(norm)] == work.digest(norm)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--cases", "upper-degree:1"])
    with pytest.raises(SystemExit, match="2"):
        observer.main()


def test_upper_faraday_observer_reads_final_state_without_historical_checkpoint(
    work, geometry, monkeypatch, tmp_path
):
    """Omitted-test diagnostics use the supplied final state."""
    import json
    import sys

    import upper_faraday_tests as observer

    h = work.small_trial(geometry, 1)
    h["steady"] = np.random.default_rng(929).normal(size=len(h["steady"]))
    source, mesh, reference, output = (
        tmp_path / name for name in ("state.npz", "mesh.npz", "voltage.json", "tests.json")
    )
    np.savez(source, **h)
    np.savez(mesh, marker=1)
    source.with_suffix(".json").write_text("{}")
    reference.write_text("{}")
    np.savez(reference.with_suffix(".npz"), marker=1)
    parent = dict(
        geometry=str(mesh), sha256=work.digest(source), provenance={str(mesh): work.digest(mesh)}
    )
    monkeypatch.setattr(observer, "read_steady", lambda p: (h, geometry, parent))
    monkeypatch.setattr(observer, "read_reference", lambda *a: None)
    monkeypatch.setattr(observer, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(
        observer,
        "reference_fields",
        lambda table, refs: (None, np.zeros((len(table["points"]), 3, 1))),
    )
    monkeypatch.setattr(
        observer,
        "upper_current_fields",
        lambda geometry, table, trial, **kw: np.zeros((len(table["points"]), 3, 1)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upper-tests",
            "--steady",
            str(source),
            "--voltage",
            str(reference),
            "--test-space",
            "5",
            "2",
            "3",
            "--rule",
            "4",
            "9",
            "4",
            "--workers",
            "1",
            "--output",
            str(output),
        ],
    )
    observer.main()
    report = json.loads(output.read_text())
    assert report["columns"] == ["independent_gradient_control", "steady"]
    assert report["preparation"]["options"]["interface_checkpoint"] is None
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_array_equal(saved["states"], h["steady"][:, None])
        np.testing.assert_array_equal(saved["work"][:, 0], 0)
        assert saved["work"].shape[1] == 2
        assert len(saved["power"]) == 1


def test_sheet_ribbon_splits_local_potential_knots(work, geometry, monkeypatch):
    """A piecewise scalar gradient has its analytic endpoint voltage."""
    import circuit_sheet_work as sheet
    from closed_hodge_check import UNIT, dual_vectors, meridian, splines

    bounds = sheet.CLOSED_APEX_BOUNDS
    angles = np.arcsin(np.sqrt((bounds - sheet.INNER) / (sheet.OUTER - sheet.INNER)))
    q = meridian(angles, "closed")[0]
    knot = q[0] + 0.41 * np.diff(q)[0]
    state = dict(
        trial_lower_interface_intervals=4,
        trial_lower_closed_knots=np.array([knot]),
        trial_projection=np.empty((0, 1)),
        trial_upper_interface_start=1,
    )
    C = np.zeros((4 * (len(splines(4).c) - 1) + 1, 5, 3))
    monkeypatch.setattr(sheet, "sheet_current_potentials", lambda *a, **k: (C,))
    monkeypatch.setattr(sheet, "lower_potential_coefficients", lambda *a: None)

    def gradient(h, geometry, table, *args, **kwargs):
        q, dq = meridian(table["labels"][:, 0], "closed")
        gq = dual_vectors(table["surface_jacobian"])[0][:, 0] * dq[:, None]
        E = 3 * np.maximum(q - knot, 0)[:, None] ** 2 * gq
        native = -np.cross(table["points"] / sheet.INNER, E)
        return None, native[..., None]

    monkeypatch.setattr(sheet, "lower_potential_traces", gradient)
    monkeypatch.setattr(sheet, "boundary_electric", lambda f, p, K, **kw: (K, K, np.zeros_like(K)))
    actual = (
        sheet.ribbon_voltages(state, geometry, np.zeros((1, 1)), np.array([0.7, 4.6]), 4, 2, 8, 6)
        / UNIT
    )
    expected = (q[1] - knot) ** 3
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-14)
    # The same order cannot integrate across the unsplit kink.
    unsplit = (
        sheet.ribbon_voltages(
            dict(state, trial_lower_closed_knots=np.array([])),
            geometry,
            np.zeros((1, 1)),
            np.array([0.7, 4.6]),
            4,
            2,
            8,
            6,
        )
        / UNIT
    )
    assert np.max(abs(unsplit / expected - 1)) > 1e-6


def test_complete_lower_work_matches_all_source_adjoint_rows(work, geometry):
    """Exercise logs, both sheets, Hall and potentials together."""
    h = work.small_trial(geometry, 1)
    rule = (4, 12, 28, 4)
    rng = np.random.default_rng(984)
    states = rng.normal(size=(len(h["steady"]), 3))
    direct = np.zeros_like(states)
    for table, K in work.lower_loads(h, geometry, rule):
        E = work.boundary_electric(dipole, table["points"], K @ states, sheet_current=K @ states)[
            1
        ]
        direct += np.einsum("pci,pcj,p->ij", K, E, table["weights"])
    adjoint, power, _, _ = work.lower_source_work(h, geometry, states, rule)
    np.testing.assert_allclose(adjoint, direct, rtol=3e-10, atol=3e-12)
    np.testing.assert_allclose(power, np.sum(states * direct, axis=0), rtol=3e-10, atol=3e-12)


def test_complete_upper_work_uses_declared_cap_space_and_single_field_evaluation(
    work, geometry, monkeypatch
):
    """The refined cap is not the original order-twelve space."""
    h = work.small_trial(geometry, 1)
    h["cap_longitude_degree"] = np.array(20)
    count = len(h["steady"])
    first = int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[1]
    calls = []

    def currents(geometry, table, trial, *, order, cap_longitude_degree):
        assert cap_longitude_degree == 20
        calls.append(len(table["points"]))
        return np.broadcast_to(
            np.array([1.0, -2.0, 0.5])[None, :, None],
            (len(table["points"]), 3, h["current_amplitudes"].shape[1]),
        )

    monkeypatch.setattr(work, "upper_current_fields", currents)
    monkeypatch.setattr(
        work, "lower_source_work", lambda h, g, x, r: (np.zeros_like(x), None, None, None)
    )
    rules = (3, 4, 3)
    samples = list(work.upper_loads(h, geometry, rules))
    assert len(calls) == rules[1]
    D, f = np.zeros((count, count)), np.zeros(count)
    for table, B in samples:
        np.testing.assert_array_equal(B[..., : int(h["trial_upper_interface_start"])], 0)
        np.testing.assert_array_equal(B[..., first + h["current_amplitudes"].shape[1] :], 0)
        load, E, drive = work.boundary_electric(dipole, table["points"], B)
        D += np.einsum("pci,pcj,p->ij", load, E, table["weights"])
        f += np.einsum("pci,pc,p->i", load, drive, table["weights"])
    states = np.random.default_rng(734).normal(size=(count, 3))
    actual = work.work_action(h, geometry, states, (4, 8, 20, 4), rules)
    assert len(calls) == 2 * rules[1]
    np.testing.assert_allclose(actual, D @ states + f[:, None], rtol=3e-13, atol=3e-13)
    indices, upper_D, upper_f = work.assemble_upper_work(h, geometry, rules)
    assert len(calls) == 3 * rules[1]
    np.testing.assert_allclose(upper_D, D[np.ix_(indices, indices)], rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(upper_f, f[indices], rtol=3e-13, atol=3e-13)
    omitted = np.setdiff1d(np.arange(count), indices)
    np.testing.assert_array_equal(D[omitted], 0)
    np.testing.assert_array_equal(D[:, omitted], 0)
    parallel = work.assemble_upper_work(h, geometry, rules, workers=2)
    for actual, expected in zip(parallel, (indices, upper_D, upper_f), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_work_action_skips_zero_lower_sources_but_keeps_upper_drive(work, monkeypatch):
    """An affine zero-state check does not need a lower inverse."""
    states = np.zeros((3, 5))
    states[:, 1:3] = np.arange(6).reshape(3, 2)
    calls = []

    def lower(h, geometry, x, rule):
        calls.append(x)
        return 2 * x, None, None, None

    monkeypatch.setattr(work, "lower_source_work", lower)
    monkeypatch.setattr(work, "upper_loads", lambda *args: [])
    actual = work.work_action({}, None, states, (), ())
    np.testing.assert_array_equal(actual, 2 * states)
    assert len(calls) == 1 and calls[0].shape[1] == 2
    calls.clear()
    np.testing.assert_array_equal(work.work_action({}, None, np.zeros((3, 1)), (), ()), 0)
    assert not calls


@pytest.mark.parametrize("reuse_upper", [False, True])
def test_complete_state_work_does_not_require_or_invent_an_operator(
    work, monkeypatch, tmp_path, reuse_upper
):
    """Check every row from a physical-state checkpoint."""
    import json
    import sys

    from steady_check import read_steady

    source, mesh, output = (tmp_path / name for name in ("state.npz", "geometry.npz", "audit.npz"))
    state = np.array([0.2, -0.7, 1.3])
    np.savez(source, steady=state)  # Deliberately no D or f.
    source.with_suffix(".json").write_text("{}")
    np.savez(mesh, marker=1)
    parent = dict(
        sha256=work.digest(source), geometry=str(mesh), provenance={str(mesh): work.digest(mesh)}
    )
    monkeypatch.setattr(
        sys.modules[read_steady.__module__],
        "read_steady",
        lambda p: (dict(steady=state), None, parent),
    )
    monkeypatch.setattr(work, "load_tube_geometry", lambda p: None)
    D, f = np.arange(9.0).reshape(3, 3), np.array([0.0, 0.2, 0.3])
    indices, upper_D = np.array([1, 2]), np.array([[0.4, 0.1], [0.1, 0.7]])
    lower_D = D.copy()
    lower_D[np.ix_(indices, indices)] -= upper_D
    monkeypatch.setattr(
        work, "lower_source_work", lambda h, g, x, r: (lower_D @ x, [0.0], [0.0], [0.0])
    )
    upper_calls = []

    def assemble(h, g, r, **kw):
        upper_calls.append(r)
        return indices, upper_D, f[indices]

    monkeypatch.setattr(work, "assemble_upper_work", assemble)
    if reuse_upper:
        parts = source.with_suffix(".parts")
        parts.mkdir()
        upper_path = parts / "upper-work.npz"
        np.savez(upper_path, indices=indices, D=upper_D, f=f[indices])
        parent.update(
            physical_upper_work_rule=[4, 16, 4], upper_work_sha256=work.digest(upper_path)
        )
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "work",
            "--geometry",
            str(mesh),
            "--steady",
            str(source),
            "--state-only",
            "--lower-rule",
            "4",
            "12",
            "28",
            "4",
            "--upper-rule",
            "4",
            "16",
            "4",
            "--output",
            str(output),
            *(["--reuse-upper-work"] if reuse_upper else []),
        ],
    )
    work.main()
    with np.load(output) as saved:
        assert "D" not in saved  # Only the small, explicitly upper block is cached.
        np.testing.assert_allclose(saved["work"], D @ state + f, rtol=2e-15, atol=0)
        np.testing.assert_array_equal(saved["forcing"], f)
        np.testing.assert_array_equal(saved["upper_D"], upper_D)
        np.testing.assert_array_equal(saved["upper_indices"], indices)
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["complete_work_action"] and not report["full_model_accepted"]
    assert report["steady_sha256"] == work.digest(source)
    assert bool(upper_calls) is not reuse_upper
    assert bool(report["reused_upper_form"]) is reuse_upper
    if reuse_upper:
        output.unlink()
        output.with_suffix(".json").unlink()
        # Reject a different rule before the expensive lower inverse.
        parent["physical_upper_work_rule"] = [6, 16, 4]
        with pytest.raises(SystemExit):
            work.main()
        parent["physical_upper_work_rule"] = [4, 16, 4]
        parent["upper_work_sha256"] = "changed"
        with pytest.raises(SystemExit):
            work.main()


def test_work_refinement_uses_physical_rows_and_rechecks_final_state(work):
    """All unknowns respond; other rows retain their declared form."""
    from steady_work_refinement import refined_states

    rng = np.random.default_rng(126)
    A = rng.normal(size=(6, 6))
    D = A.T @ A + 3 * np.eye(6) + A - A.T
    actual = D + 0.001 * rng.normal(size=(6, 6))
    rows = np.array([0, 2, 5])
    f = rng.normal(size=6)
    start = np.linalg.solve(D, -f)
    evaluated = []

    def physical(x):
        evaluated.append(x.copy())
        return actual @ x

    history = list(refined_states(D, f, start, rows, physical, actual @ start, 3))
    mixed = D.copy()
    mixed[rows] = actual[rows]
    expected = np.linalg.solve(mixed, -f)
    np.testing.assert_allclose(history[-1][0], expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(evaluated[-1], history[-1][0])
    for x, _, residual in history:
        np.testing.assert_allclose(residual, mixed @ x + f, atol=1e-15)
    assert np.linalg.norm(history[-1][2]) < np.linalg.norm(history[0][2]) * 1e-9


@pytest.mark.parametrize(("complete", "cached"), [(False, False), (True, False), (True, True)])
def test_work_refinement_saves_physical_state_without_old_operator(
    work, monkeypatch, tmp_path, complete, cached
):
    """The new fields cannot be mistaken for an old-matrix solution."""
    import json
    import sys

    import steady_work_refinement as refinement

    rng = np.random.default_rng(812)
    A = rng.normal(size=(6, 6))
    D = A.T @ A + 2 * np.eye(6) + A - A.T
    actual = D + 1e-4 * rng.normal(size=(6, 6))
    f = np.array([0.0, 0.0, 2.0, 0.0, -1.0, 0.0])
    state = np.linalg.solve(D, -f)
    h = dict(
        steady=state, trial_upper_interface_start=2, trial_upper_potential_coordinates=np.eye(1)
    )
    initial = tmp_path / "initial.npz"
    np.savez(initial, **h, D=D, f=f)
    initial.with_suffix(".json").write_text("{}")
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, placeholder=[])
    parent = dict(
        sha256=refinement.digest(initial),
        geometry=str(geometry),
        provenance={str(geometry): refinement.digest(geometry)},
    )
    check = tmp_path / "work.json"
    audit = actual @ state
    upper_indices = np.array([2, 4])
    upper_D = np.array([[0.3, -0.1], [-0.1, 0.5]])
    forcing = f.copy()
    if complete:
        forcing[upper_indices] += [0.01, -0.02]
        np.savez(
            check.with_suffix(".npz"),
            state=state,
            work=audit + forcing,
            forcing=forcing,
            **(
                dict(upper_indices=upper_indices, upper_D=upper_D, upper_f=forcing[upper_indices])
                if cached
                else {}
            ),
        )
    else:
        np.savez(
            check.with_suffix(".npz"),
            tested=[3, 5],
            lower_potential_work=audit[:2],
            lower_work=audit[3:],
        )
    check.write_text(
        json.dumps(
            dict(
                options=dict(
                    steady=str(initial), lower_rule=[4, 12, 28, 4], upper_rule=[4, 16, 4]
                ),
                steady_sha256=parent["sha256"],
                **{
                    ("sha256" if complete else "arrays_sha256"): refinement.digest(
                        check.with_suffix(".npz")
                    )
                },
                complete_work_action=complete,
                rule=[4, 12, 28, 4],
                provenance={},
            )
        )
    )
    monkeypatch.setattr(refinement, "read_steady", lambda p: (h, None, parent))
    calls = []

    def physical(h, geometry, states, rule):
        calls.append(states.copy())
        values = actual @ states
        if complete:
            values[upper_indices] -= upper_D @ states[upper_indices]
        return values, np.ones(states.shape[1]), np.zeros((1, 1, 2)), np.zeros(1)

    monkeypatch.setattr(refinement, "lower_source_work", physical)
    upper_calls = []

    def upper(h, g, rule):
        upper_calls.append(rule)
        return upper_indices, upper_D, forcing[upper_indices]

    monkeypatch.setattr(refinement, "assemble_upper_work", upper)
    output = tmp_path / "refined.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        ["refine", "--work-check", str(check), "--iterations", "2", "--output", str(output)]
        + (["--preconditioner", str(initial)] if complete else []),
    )
    refinement.main()
    mixed = actual.copy() if complete else D.copy()
    if not complete:
        mixed[[0, 1, 3, 5]] = actual[[0, 1, 3, 5]]
    with np.load(output) as saved:
        assert "D" not in saved and "f" not in saved
        np.testing.assert_allclose(
            saved["steady"], np.linalg.solve(mixed, -forcing), rtol=1e-9, atol=1e-10
        )
    report = json.loads(output.with_suffix(".json").read_text())
    assert not report["full_model_accepted"]
    assert not report["complete_work_reassembly"]
    assert report["complete_work_action"] == complete
    # A state-only export has no inherited assembly rule. Record the
    # actual physical quadrature, never require an unrelated old one.
    assert "work_rule" not in report
    assert report["physical_work_rule"] == [4, 12, 28, 4]
    assert report["physical_upper_work_rule"] == ([4, 16, 4] if complete else None)
    assert len(report["history"]) == 3
    assert len(calls) == 2
    # Completed physical-work checkpoints can resume the exact sequence.
    output.unlink()
    output.with_suffix(".json").unlink()
    calls.clear()
    refinement.main()
    assert len(upper_calls) == int(complete and not cached)
    assert not calls


def test_outer_work_quadrature_keeps_the_identical_source_inverse(work, geometry, monkeypatch):
    """Changing work nodes preserves the current reconstruction."""
    h = work.small_trial(geometry, 1)
    original = work.sheet_current_potentials
    inverses = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        inverses.append(result[0].copy())
        return result

    monkeypatch.setattr(work, "sheet_current_potentials", record)
    rule = (4, 12, 28, 4)
    old = list(work.lower_loads(h, geometry, rule))
    same = list(work.lower_loads(h, geometry, rule, work_rule=(28, 4)))
    for (table, K), (new_table, new_K) in zip(old, same, strict=True):
        np.testing.assert_array_equal(new_table["points"], table["points"])
        np.testing.assert_allclose(new_K, K, rtol=3e-15, atol=1e-15)
    finer = list(work.lower_loads(h, geometry, rule, work_rule=(40, 6)))
    assert sum(len(t["points"]) for t, _ in finer) > sum(len(t["points"]) for t, _ in old)
    for C in inverses[1:]:
        np.testing.assert_array_equal(C, inverses[0])


@pytest.mark.parametrize("already_refined", [False, True])
@pytest.mark.parametrize("degree", [3, 7])
@pytest.mark.parametrize("region", ["closed", "cap"])
def test_lower_curl_isolation_preserves_raw_coordinates_and_cancels_free_current(
    work, geometry, monkeypatch, already_refined, degree, region
):
    """With no source current, cancel the load exactly off-grid."""
    isolation = importlib.import_module("lower_curl_isolation")
    from patch_grid import surface_coordinates
    from potential_refinement import refine_regional_trial
    from steady_spatial_check import coupled_steady_state

    monkeypatch.setattr(isolation, "igrf_snapshot", lambda: dipole)
    h = work.small_trial(geometry, 1, longitude_degree=1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if already_refined:
        original_lower = int(trial["upper_interface_start"])
        trial = refine_regional_trial(trial, [0.63], region=region)
        h.update({"trial_" + k: v for k, v in trial.items()})
        h["steady"] = np.r_[
            np.zeros(int(trial["upper_interface_start"])), h["steady"][original_lower:]
        ]
    lower = int(trial["upper_interface_start"])
    scales = np.linspace(0.2, 2, lower)
    trial["lower_interface_coordinates"] *= scales
    h["steady"][:lower] = np.random.default_rng(157).normal(size=lower)
    fine = refine_regional_trial(
        trial, [0.63, 0.875] if already_refined else [0.875], region=region
    )
    A, r, _, charge = isolation.lower_curl_work(
        h, geometry, fine, (4, 12, 28, 4), (32, 5), inverse_degree=degree
    )
    raw = fine["lower_interface_coordinates"][:, :lower] @ h["steady"][:lower]
    np.testing.assert_allclose(r, A @ raw, rtol=2e-13, atol=2e-14)
    np.testing.assert_array_equal(charge, 0)
    assert np.linalg.norm(A - A.T) > 0.01
    correction, residual = coupled_steady_state(A, r)
    assert residual < 2e-14
    for leg in (0, 1):
        table = surface_coordinates(
            geometry, leg, np.array([1.13, 1.37, 1.48]), np.array([0.2, 2.1, 4.6])
        )[0]
        G = isolation.regional_gradients(fine, geometry, table)
        current = np.cross(table["points"] / isolation.INNER, G @ (raw + correction))
        np.testing.assert_allclose(current, 0, atol=2e-12)


@pytest.mark.parametrize("degree", [3, 7])
def test_lower_block_elimination_restores_work_without_changing_sources(
    work, geometry, monkeypatch, degree
):
    """Eliminate lower potentials in the actual coupled work action.

    This restores lower Faraday work, not the FAC induction equations:
    their cross-work changes and must still be solved. Hall asymmetry,
    refined scalar coordinates and every current source remain intact.
    """
    isolation = importlib.import_module("lower_curl_isolation")
    from balanced_steady_solve import lower_potential_inverse
    from potential_refinement import refine_regional_trial

    monkeypatch.setattr(isolation, "igrf_snapshot", lambda: dipole)
    h = work.small_trial(geometry, 1, longitude_degree=1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    old_lower = int(trial["upper_interface_start"])
    trial = refine_regional_trial(trial, [0.17, 0.43], region="cap")
    lower = int(trial["upper_interface_start"])
    trial["lower_interface_coordinates"] *= np.linspace(0.3, 2.0, lower)
    h.update({"trial_" + k: v for k, v in trial.items()})
    h["steady"] = np.random.default_rng(113).normal(size=len(h["steady"]) + lower - old_lower)
    rule = (4, 12, 28, 4)
    A, raw_work, _, _ = isolation.lower_curl_work(
        h, geometry, trial, rule, rule[2:], inverse_degree=degree
    )
    before = work.lower_source_work(h, geometry, h["steady"][:, None], rule, degree=degree)[0]
    C = trial["lower_interface_coordinates"]
    np.testing.assert_allclose(before[:lower, 0], C.T @ raw_work, rtol=3e-12, atol=2e-12)
    assert np.linalg.norm(A - A.T) > 0.01
    solve = lower_potential_inverse(A, C)
    state = h["steady"].copy()
    state[:lower] += solve(-before[:lower, 0])
    np.testing.assert_array_equal(state[lower:], h["steady"][lower:])
    after = work.lower_source_work(h, geometry, state[:, None], rule, degree=degree)[0]
    assert np.linalg.norm(after[:lower]) < 3e-12 * np.linalg.norm(before[:lower])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    assert np.linalg.norm(after[first:] - before[first:]) > 0.01 * np.linalg.norm(before[first:])


@pytest.mark.parametrize("apex_bounds", [[1.13, 1.48], [1.55, 1.72], [1.42, 1.62]])
def test_added_potential_paths_split_knots_and_preserve_current_continuity(
    work, geometry, monkeypatch, apex_bounds
):
    """Refine path integration without changing the physical sources."""
    isolation = importlib.import_module("lower_curl_isolation")
    from potential_refinement import refine_regional_trial

    monkeypatch.setattr(isolation, "igrf_snapshot", lambda: dipole)
    h = work.small_trial(geometry, 1, longitude_degree=1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    fine = refine_regional_trial(trial, [0.875, 0.9375])
    dc = np.zeros((len(fine["lower_interface_coordinates"]), 1))
    dc[-12:, 0] = np.linspace(-1, 1, 12) * 1e-5
    a = isolation.potential_path_integrals(geometry, fine, dc, apex_bounds, [0.2, 0.7], 12)
    b = isolation.potential_path_integrals(geometry, fine, dc, apex_bounds, [0.2, 0.7], 24)
    np.testing.assert_allclose(a[0], b[0], rtol=2e-10, atol=1e-13)
    np.testing.assert_allclose(b[1], 0, atol=1e-11)


def test_lower_curl_control_checks_the_completed_state_and_crossing_paths(
    work, geometry, monkeypatch, tmp_path
):
    """Cancel a manufactured free current through the control CLI."""
    import json
    import sys

    isolation = importlib.import_module("lower_curl_isolation")
    from patch_grid import patch_grid

    monkeypatch.setattr(isolation, "igrf_snapshot", lambda: dipole)
    h = work.small_trial(geometry, 1, longitude_degree=1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    h["steady"][:lower] = np.random.default_rng(226).normal(size=lower) * 1e-5
    raw = trial["lower_interface_coordinates"] @ h["steady"][:lower]
    state_path, geometry_path = tmp_path / "state.npz", tmp_path / "geometry.npz"
    np.savez(state_path, steady=h["steady"])
    np.savez(geometry_path, original_geometry=True)
    parent = dict(
        sha256=isolation.digest(state_path),
        geometry=str(geometry_path),
        physical_work_rule=[4, 12, 28, 4],
        lower_inverse_degree=7,
    )
    state_path.with_suffix(".json").write_text(json.dumps(parent))
    monkeypatch.setattr(isolation, "read_steady", lambda path: (h, geometry, parent))
    rows, current_scales = [], []
    for leg in (0, 1):
        table, dl, incidence, _ = patch_grid(
            geometry, leg, [1.42, 1.62], [0.2, 0.7], (np.array([]), np.array([])), order=96
        )
        K = np.cross(
            table["points"] / isolation.INNER,
            isolation.regional_gradients(trial, geometry, table) @ raw,
        )
        E = isolation.boundary_electric(
            dipole, table["points"], K[..., None], sheet_current=K[..., None]
        )[1]
        current_scales.append(
            isolation.MAGNETIC_SCALE_T
            * isolation.REFERENCE_RADIUS_M
            / isolation.MU0
            * np.abs(
                np.einsum("pc,pc->p", K, np.cross(dl, table["points"] / isolation.INNER))
            ).sum()
        )
        path = tmp_path / f"crossing-leg{leg}.npz"
        np.savez(
            path,
            **table,
            tangent=dl * incidence[:, :1],
            electric=np.concatenate((np.zeros_like(E), E), axis=-1),
        )
        rows.append(dict(path=str(path), sha256=isolation.digest(path)))
    validation, output = tmp_path / "validation.json", tmp_path / "control.json"
    validation.write_text(
        json.dumps(
            dict(
                options=dict(steady=str(state_path)),
                checks_complete=True,
                dynamic_solve=False,
                reference_sha256=parent["sha256"],
                observations=rows,
            )
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lower-curl",
            "--validation",
            str(validation),
            "--work-rule",
            "32",
            "5",
            "--output",
            str(output),
        ],
    )
    isolation.main()
    result = json.loads(output.read_text())
    assert result["complete"] and not result["coupled_solve"]
    assert result["inverse_degree"] == 7
    assert len(result["checks"]) == 2
    for check in result["checks"]:
        assert abs(check["corrected_loop_V"]) < 1e-11
        # Independent rules on the physical apex coordinate converge
        # algebraically across the cap's half-integer powers. They
        # must not be mistaken for a failure to cancel the exact field.
        coarse, fine = check["knot_split_controls"]
        assert abs(fine["corrected_loop_V"]) < abs(coarse["corrected_loop_V"]) / 10
        assert abs(fine["corrected_loop_V"]) < np.linalg.norm(check["original_edges_V"]) * 1e-8
        assert (
            abs(fine["current_outflow_correction_A"])
            < abs(coarse["current_outflow_correction_A"]) / 10
        )
        assert abs(fine["current_outflow_correction_A"]) < current_scales[check["leg"]] * 1e-8


@pytest.mark.parametrize("permutation", [np.arange(6), [0, 1, 2, 4, 3, 5]])
def test_coordinated_refinement_solves_every_retained_equation(work, permutation):
    """Block elimination equals each full nonsymmetric solve."""
    control = importlib.import_module("coordinated_steady_check")
    from steady_spatial_check import coupled_steady_state

    h = dict(
        trial_lower_closed_knots=np.array([0.3, 0.7]),
        trial_lower_interface_longitude_degree=0,
        trial_upper_interface_start=6,
        trial_lower_interface_coordinates=np.eye(6)[:, permutation] * np.linspace(0.2, 2, 6),
        trial_upper_potential_coordinates=np.eye(1),
        current_degree=2,
        current_longitude_degree=0,
        current_amplitudes=np.eye(3),
        steady=np.zeros(10),
    )
    rng = np.random.default_rng(41)
    B = rng.normal(size=(10, 10))
    D = B.T @ B + np.eye(10) + 0.3 * (B - B.T)
    f = rng.normal(size=10)
    states, cases = control.nested_states(h, D, f, [0, 2], [0, 1, 2])
    for x, case in zip(states.T, cases, strict=True):
        k = len(case["knots"])
        raw = np.r_[:2, 2 + np.arange(k), 4 + np.arange(k)]
        lower = np.flatnonzero(np.any(h["trial_lower_interface_coordinates"][raw] != 0, axis=0))
        keep = np.r_[lower, 6 : 8 + case["closed_degree"]]
        expected, _ = coupled_steady_state(D[np.ix_(keep, keep)], f[keep])
        np.testing.assert_allclose(x[keep], expected, rtol=3e-14, atol=2e-15)
        np.testing.assert_array_equal(x[np.setdiff1d(np.arange(10), keep)], 0)
        assert case["retained_relative_residual"] < 2e-14


def test_balanced_refinement_uses_physical_work_in_every_subspace(work, tmp_path):
    """No inherited equation or fitted observation drives refinement."""
    control = importlib.import_module("coordinated_steady_check")
    rng = np.random.default_rng(728)
    A = rng.normal(size=(9, 9))
    D = A.T @ A + 4 * np.eye(9) + A - A.T
    physical = D + 0.01 * rng.normal(size=(9, 9))
    forcing = rng.normal(size=9)
    active = [np.arange(9), np.array([0, 1, 3, 6, 8]), np.array([0, 2, 5, 7, 8])]
    cases = [dict(retained_indices=i.tolist()) for i in active]
    initial = np.zeros((9, len(active)))
    for j, i in enumerate(active):
        initial[i, j] = np.linalg.solve(D[np.ix_(i, i)], -forcing[i])
    unchanged = initial.copy()
    observed = []

    def evaluate(x):
        observed.append(x.copy())
        return physical @ x + forcing[:, None], np.sum(x**2, axis=0), x[None], x.sum(axis=0)

    states, history = control.refine_nested_states(
        D, forcing, initial, cases, evaluate, iterations=4, parts=tmp_path
    )
    assert len(observed) == 5 and len(history) == 5
    for step, x in enumerate(observed):
        with np.load(tmp_path / f"physical-work-{step}.npz") as saved:
            np.testing.assert_array_equal(saved["states"], x)
            np.testing.assert_array_equal(saved["potentials"], x[None])
            np.testing.assert_array_equal(saved["power"], np.sum(x**2, axis=0))
            np.testing.assert_array_equal(saved["charge"], x.sum(axis=0))
    np.testing.assert_array_equal(initial, unchanged)
    for j, i in enumerate(active):
        expected = np.linalg.solve(physical[np.ix_(i, i)], -forcing[i])
        np.testing.assert_allclose(states[i, j], expected, rtol=2e-11, atol=1e-13)
        omitted = np.setdiff1d(np.arange(9), i)
        np.testing.assert_array_equal(states[omitted, j], 0)
        if len(omitted):
            assert np.linalg.norm((physical @ states[:, j] + forcing)[omitted]) > 0.1
    assert max(history[-1]["relative_work_residuals"]) < 1e-12
    observed.clear()
    resumed, repeated = control.refine_nested_states(
        D, forcing, initial, cases, evaluate, iterations=4, parts=tmp_path
    )
    assert not observed and repeated == history
    np.testing.assert_array_equal(states, resumed)


def test_coordinated_refinement_crosses_current_degree_longitude_and_potential(work):
    """All eight subspaces solve every retained equation."""
    control = importlib.import_module("coordinated_steady_check")
    h = dict(
        trial_lower_closed_knots=np.array([0.3, 0.7]),
        trial_lower_interface_longitude_degree=0,
        trial_upper_interface_start=6,
        trial_lower_interface_coordinates=np.eye(6),
        trial_upper_potential_coordinates=np.eye(1),
        current_degree=2,
        current_longitude_degree=2,
        current_amplitudes=np.eye(16),
        steady=np.zeros(23),
    )
    rng = np.random.default_rng(719)
    A = rng.normal(size=(23, 23))
    D = A.T @ A + np.eye(23) + A - A.T
    f = rng.normal(size=23)
    states, cases = control.nested_states(h, D, f, [1, 2], [1, 2], longitude_degrees=[1, 2])
    assert len(cases) == 8
    for state, case in zip(states.T, cases, strict=True):
        count, degree, order = (
            len(case["knots"]),
            case["closed_degree"],
            case["closed_longitude_degree"],
        )
        lower = np.r_[:2, 2 + np.arange(count), 4 + np.arange(count)]
        closed = (5 * np.arange(degree + 1)[:, None] + np.arange(2 * order + 1)).ravel()
        keep = np.r_[lower, 6, 7 + closed, 22]
        np.testing.assert_array_equal(np.sort(case["retained_indices"]), keep)
        np.testing.assert_allclose(
            state[keep], np.linalg.solve(D[np.ix_(keep, keep)], -f[keep]), rtol=4e-13, atol=3e-15
        )
        np.testing.assert_array_equal(state[np.setdiff1d(np.arange(23), keep)], 0)
    h["current_amplitudes"][0, 4] = 1
    with pytest.raises(ValueError, match="mixed"):
        control.nested_states(h, D, f, [2], [2], longitude_degrees=[1])


def test_work_residual_norm_is_invariant_under_overlapping_coordinates(work):
    """Weak columns must not hide an error in their independent span."""
    condition = importlib.import_module("coupled_current_condition_check")
    rng = np.random.default_rng(155)
    A = rng.normal(size=(7, 7))
    D = A.T @ A + np.eye(7) + 0.2 * (A - A.T)
    state, residual = rng.normal(size=(2, 7))
    S = np.eye(7) + 0.1 * rng.normal(size=(7, 7))
    S[:, 1] = S[:, 0] + 0.1 * S[:, 1]
    norm, z = condition.residual_dual_norm(D, residual, np.arange(7), state)
    changed, zz = condition.residual_dual_norm(
        S.T @ D @ S, S.T @ residual, np.arange(7), np.linalg.solve(S, state)
    )
    np.testing.assert_allclose(changed, norm, rtol=2e-12)
    np.testing.assert_allclose(S @ zz, z, rtol=3e-11, atol=2e-12)


@pytest.mark.parametrize("power", [1, 2])
def test_local_faraday_distinguishes_a_harmonic_tail_from_local_curl(work, power):
    """Nonzero DF field need not imply nonzero curl in this cell.

    On a flat periodic strip, psi=q has zero curl and psi=q**2
    has curl(E)=2. Local weak moments equal -integral eta*curl(E),
    not a measure of the field magnitude. No boundary term remains.
    """
    local = importlib.import_module("local_curl_check")
    from closed_hodge_check import fourier
    from scipy.special import roots_legendre

    intervals, nv, degree = 16, 12, 3
    left, right = 0.75, 0.8125
    z, w = roots_legendre(8)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, degree)
    dual = np.broadcast_to(np.eye(3)[:2], (nv, 2, 3))
    moments = np.zeros(2 * (2 * degree + 1))
    samples = []
    v = 2 * np.pi * np.arange(nv) / nv
    for t, weight in zip(z, w, strict=True):
        q = (left + right + (right - left) * t) / 2
        G = local.cell_test_gradients(q, dual, V, Vv, intervals)
        moments += (
            G[:, 0].sum(axis=0)
            * (power * q ** (power - 1))
            * (weight * (right - left) / 2 * (2 * np.pi / nv))
        )
        # E = n cross grad(psi) + grad(q*cos(v)). The second term
        # is nonzero but must contribute no local weak curl.
        E = np.column_stack((np.cos(v), power * q ** (power - 1) - q * np.sin(v), np.zeros(nv)))
        W = np.full(nv, weight * (right - left) / 2 * (2 * np.pi / nv))
        samples.append((("closed", 0), q, dual, W, np.cross(E, [0, 0, 1])))
    expected = np.zeros_like(moments)
    if power == 2:
        expected[0] = -2 * np.pi * (right - left) / 15
    # Mapping q back to a cell coordinate magnifies its rounding by 16.
    np.testing.assert_allclose(moments, expected, atol=1e-14)
    gram, direct = local.local_curl_moments(samples, intervals, degree, nv)
    np.testing.assert_allclose(direct[0, int(left * intervals)], expected, atol=1e-14)
    np.linalg.cholesky(gram[0, int(left * intervals)])
    for q in (left, right):
        np.testing.assert_array_equal(local.cell_test_gradients(q, dual, V, Vv, intervals), 0)


def test_local_faraday_uses_spherical_metric_and_area(work):
    """On a unit sphere, psi=z**2 has surface Laplacian 2-6*z**2."""
    local = importlib.import_module("local_curl_check")
    from closed_hodge_check import fourier
    from scipy.special import roots_legendre

    intervals, nv, degree = 16, 16, 3
    left, right = 0.75, 0.8125
    z, w = roots_legendre(16)
    v = 2 * np.pi * np.arange(nv) / nv
    V = fourier(v, degree)[0]
    samples, expected = [], np.zeros(2 * (2 * degree + 1))
    for xi, weight in zip(z, w, strict=True):
        q = (left + right + (right - left) * xi) / 2
        theta = 0.3 + q
        s, c = np.sin(theta), np.cos(theta)
        n = np.column_stack((s * np.cos(v), s * np.sin(v), np.full(nv, c)))
        et = np.column_stack((c * np.cos(v), c * np.sin(v), np.full(nv, -s)))
        ep = np.column_stack((-np.sin(v), np.cos(v), np.zeros(nv)))
        dual = np.stack((et, ep / s), axis=1)
        # Add grad(x); the curl-free term must vanish in the test.
        E = -2 * c * s * ep + np.array([1, 0, 0]) - n * n[:, :1]
        W = np.full(nv, s * weight * (right - left) / 2 * (2 * np.pi / nv))
        samples.append((("closed", 0), q, dual, W, np.cross(E, n)))
        t = (q - left) / (right - left)
        beta = t**2 * (1 - t) ** 2
        eta = (np.array([beta, beta * (2 * t - 1)])[None, :, None] * V[:, None]).reshape(nv, -1)
        expected -= eta.T @ (W * (2 - 6 * c**2))
    _, moments = local.local_curl_moments(samples, intervals, degree, nv)
    np.testing.assert_allclose(moments[0, int(left * intervals)], expected, atol=1e-14)


def test_complete_work_includes_both_boundaries_drive_and_hall_directions(work, monkeypatch):
    """No inherited block, symmetry replacement or missing drive."""
    rng = np.random.default_rng(422)
    points = rng.normal(size=(11, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    K = np.cross(points[..., None], rng.normal(size=(11, 3, 4)), axis=1)
    B = rng.normal(size=(11, 3, 4))
    table = dict(points=points, weights=rng.uniform(0.2, 1, 11))
    monkeypatch.setattr(work, "lower_loads", lambda *args: [(table, K)])
    monkeypatch.setattr(work, "upper_loads", lambda *args: [(table, B)])
    actual = work.assemble_work(dict(steady=np.zeros(4)), None, (), ())
    expected, forcing = np.zeros((4, 4)), np.zeros(4)
    for field, lower in ((K, True), (B, False)):
        load, E, drive = work.boundary_electric(
            dipole, points, field, sheet_current=field if lower else None
        )
        for i in range(4):
            forcing[i] += np.sum(table["weights"] * np.sum(load[..., i] * drive, axis=1))
            for j in range(4):
                expected[i, j] += np.sum(
                    table["weights"] * np.sum(load[..., i] * E[..., j], axis=1)
                )
    np.testing.assert_allclose(actual["D"], expected, rtol=3e-15, atol=2e-15)
    np.testing.assert_allclose(actual["f"], forcing, rtol=3e-15, atol=2e-20)
    assert np.linalg.norm(actual["D"] - actual["D"].T) > 0.01


@pytest.mark.parametrize("use_work_audit", [False, True])
def test_coordinated_checks_keep_identical_results_with_parallel_paths(
    work, geometry, monkeypatch, tmp_path, use_work_audit
):
    """Scheduling does not change paths, fields or signed checks."""
    import json
    import sys

    check = importlib.import_module("coordinated_steady_check")
    source, mesh = tmp_path / "steady.npz", tmp_path / "geometry.npz"
    np.savez(source, D=4 * np.eye(1), f=np.zeros(1))
    np.savez(mesh, marker=1)
    source.with_suffix(".json").write_text("{}")
    h = dict(
        steady=np.zeros(1),
        trial_lower_interface_intervals=4,
        trial_lower_closed_knots=np.array([0.875]),
        cap_longitude_degree=1,
    )
    parent = dict(
        sha256=check.digest(source), geometry=str(mesh), provenance={str(mesh): check.digest(mesh)}
    )
    monkeypatch.setattr(check, "read_steady", lambda path: (h, geometry, parent))
    monkeypatch.setattr(check, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(
        check,
        "nested_states",
        lambda *args, **kwargs: (
            np.array([[1.0, 2.0]]),
            [dict(name=n, retained_indices=[0], retained_relative_residual=0.0) for n in "ab"],
        ),
    )
    extra_args = []
    if use_work_audit:
        audit = tmp_path / "audit.json"
        np.savez(
            audit.with_suffix(".npz"),
            upper_indices=np.array([0]),
            upper_D=np.eye(1),
            upper_f=np.array([2.0]),
            forcing=np.array([2.0]),
        )
        audit.write_text(
            json.dumps(
                dict(
                    complete_work_action=True,
                    steady_sha256=parent["sha256"],
                    sha256=check.digest(audit.with_suffix(".npz")),
                    options=dict(steady=str(source), lower_rule=[4, 2, 8, 4]),
                    provenance={},
                )
            )
        )
        monkeypatch.setattr(
            importlib.import_module("sheet_source_work"),
            "lower_source_work",
            lambda h, g, x, rule: (3 * x, x.sum(axis=0), x[None], x.sum(axis=0)),
        )
        extra_args = ["--work-audit", str(audit)]

    prepared = []

    def fields(h, geometry, field, table, *, amplitudes, **kwargs):
        if kwargs.get("lower"):
            prepared.append(tuple(np.unique(table["leg"])))
        n = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
        K = np.cross(n, [0.2, 0.4, 0.7])[..., None] * amplitudes
        E = np.cross(K, n[..., None], axis=1)
        return K, E, None

    def upper(h, geometry, field, table, *, amplitudes, **kwargs):
        E = fields(h, geometry, field, table, amplitudes=amplitudes)[1]
        return dict(points=table["points"], tangent=table["tangent"], electric=E)

    monkeypatch.setattr(check, "boundary_values", fields)
    monkeypatch.setattr(check, "upper_endpoint_samples", upper)
    monkeypatch.setattr(check, "normal_current_flux", lambda *a, **kw: np.array([0.1, -0.02]))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(key, "1")
    reports = []
    for workers in (1, 4):
        output = tmp_path / f"workers{workers}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "coordinated_steady_check",
                "--steady",
                str(source),
                "--degrees",
                "1",
                "--knot-counts",
                "1",
                "--longitudes",
                "0.7",
                "4.6",
                "--perimeter-order",
                "4",
                "--source-order",
                "4",
                "--flux-order",
                "4",
                "--workers",
                str(workers),
                "--output",
                str(output),
                *extra_args,
            ],
        )
        check.main()
        reports.append(json.loads(output.read_text()))
        assert reports[-1]["inherited_work"] is not use_work_audit
        if use_work_audit:
            # Lower work 3*x plus upper x+2: the drive enters once.
            with np.load(reports[-1]["states"]) as saved:
                np.testing.assert_array_equal(saved["states"], [[-0.5, -0.5]])
            assert reports[-1]["physical_work_history"][-1]["relative_work_residuals"] == [0, 0]
    assert reports[0]["rows"] == reports[1]["rows"]
    for a, b in zip(reports[0]["observations"], reports[1]["observations"], strict=True):
        with np.load(a["path"]) as first, np.load(b["path"]) as second:
            for key in first.files:
                np.testing.assert_array_equal(first[key], second[key])
    assert prepared == [(0, 1)] * 12  # Six paired paths per run.
    parts = tmp_path / "workers1.parts"
    (parts / "cap-v0-leg1.npz").unlink()
    prepared.clear()
    with np.load(reports[0]["states"]) as saved:
        states = saved["states"]
    rows, _ = check.physical_path_checks(
        h,
        geometry,
        states,
        parts,
        longitudes=[0.7, 4.6],
        perimeter_order=4,
        source_order=4,
        flux_order=4,
        workers=1,
    )
    assert rows == reports[0]["rows"]
    assert prepared == [(1,)]  # Resume only the missing endpoint.


def test_fixed_path_checks_vanish_for_a_mapped_scalar_potential(work, geometry, monkeypatch):
    """Both endpoint laws are probed in their own tangent frames."""
    checks = importlib.import_module("steady_work_checks")
    source = importlib.import_module("sources")
    from scripts.tools.check_igrf_currents import INNER, OUTER

    def electric(h, geometry, field, table, **kwargs):
        # Phi=1e-7*(u/2+cos(v)) is one scalar on each field line.
        a, v = table["labels"][:, :2].T
        cap = table["region"] == 1
        du = np.where(
            cap,
            2 * OUTER * np.sin(a) / np.cos(a) ** 3,
            2 * (OUTER - INNER) * np.sin(a) * np.cos(a),
        )
        derivative = 1e-7 * np.column_stack((du / 2, -np.sin(v)))
        J = table["surface_jacobian"]
        covariant = np.linalg.solve(J @ J.swapaxes(1, 2), derivative[..., None])[..., 0]
        E = -np.einsum("pac,pa->pc", J, covariant)
        if kwargs.get("amplitudes") is not None:
            E = np.repeat(E[..., None], kwargs["amplitudes"].shape[1], axis=-1)
        return None, E, None

    monkeypatch.setattr(checks, "boundary_values", electric)
    monkeypatch.setattr(source, "boundary_values", electric)
    rows, arrays = checks.fixed_path_checks(
        dict(cap_longitude_degree=12, trial_lower_interface_intervals=8, steady=np.zeros(1)),
        geometry,
        perimeter_order=12,
        source_order=2,
    )
    assert {row["kind"] for row in rows} == {"lower_loop", "closed_ribbon", "cap_ribbon"}
    assert len(rows) == 32
    for row in rows:
        assert abs(row.get("defect_V", row.get("ribbon_defect_V"))) < 1e-11
    assert arrays  # Keep the actual points, tangents and fields.


def test_voltage_reference_patch_flux_matches_independent_spherical_divergence(
    work, geometry, monkeypatch
):
    """K=grad_S(n_z), j_r=2*n_z/a**2: retain both leg orientations."""
    from patch_grid import patch_area

    check = importlib.import_module("steady_current_comparison")
    monkeypatch.setattr(check, "igrf_snapshot", lambda: dipole)

    def fields(field, geometry, state, table, space, **kwargs):
        n = table["points"] / check.INNER
        K = (np.array([0.0, 0.0, 1.0]) - n * n[:, 2, None]) / check.INNER
        return np.zeros_like(K), K

    def flux(h, geometry, leg, bounds, vbounds, order):
        table, dS = patch_area(
            geometry, leg, bounds, vbounds, (np.array([]), np.array([])), order=24
        )
        n = table["points"] / check.INNER
        current = np.sum(2 * n[:, 2] / check.INNER**2 * np.einsum("pc,pc->p", n, dS))
        return np.array([current * h["steady"][0], 0.0])

    monkeypatch.setattr(check, "solved_fields", fields)
    monkeypatch.setattr(check, "normal_current_flux", flux)
    h = dict(trial_lower_interface_intervals=4, trial_lower_closed_knots=np.array([0.875]))
    refs = [dict(space=dict(intervals=i)) for i in (4, 8)]
    rows = check.resolved_patch_currents(h, geometry, np.array([[1.0, 2.0]]), refs, [None, None])
    assert len(rows) == 12
    assert {row["region"] for row in rows} == {"closed", "cap", "crossing"}
    for row in rows:
        np.testing.assert_allclose(
            row["magnetic_A"], row["reference_A"] * np.array([1, 2]), rtol=2e-12
        )
        np.testing.assert_allclose(row["reference_order12_A"], row["reference_A"], rtol=2e-12)


def test_voltage_reference_crossing_patch_retains_a_separating_sheet(work, geometry, monkeypatch):
    """b=H(psi-psi_sep)*grad(phi) gives a sheet FAC and no volume FAC.

    The physical lower current is n cross b. Its perimeter flux must
    recover the sheet, with opposite radial signs in the two legs.
    This exercises a jump, not just a smooth divergence theorem.
    """
    check = importlib.import_module("steady_current_comparison")
    monkeypatch.setattr(check, "igrf_snapshot", lambda: dipole)

    def fields(field, geometry, state, table, space, **kwargs):
        x = table["points"]
        grad_phi = np.column_stack((-x[:, 1], x[:, 0], np.zeros(len(x))))
        grad_phi /= np.sum(x[:, :2] ** 2, axis=1)[:, None]
        b = grad_phi * (table["region"] == 0)[:, None]
        return np.zeros_like(b), np.cross(x / check.INNER, b)

    def flux(h, geometry, leg, bounds, vbounds, order):
        # n.(du cross dv) has sign -(1-2*leg). The outward radial
        # sheet current is (1-2*leg)*delta_phi, in audit units.
        sheet = -(vbounds[1] - vbounds[0]) if bounds[0] < check.OUTER < bounds[1] else 0.0
        return np.array([0.0, sheet * h["steady"][0]])

    monkeypatch.setattr(check, "solved_fields", fields)
    monkeypatch.setattr(check, "normal_current_flux", flux)
    h = dict(trial_lower_interface_intervals=4, trial_lower_closed_knots=np.array([0.875]))
    refs = [dict(space=dict(intervals=i)) for i in (4, 8)]
    rows = check.resolved_patch_currents(h, geometry, np.array([[1.0, 2.0]]), refs, [None, None])
    unit = check.MAGNETIC_SCALE_T * check.REFERENCE_RADIUS_M / check.MU0
    for row in rows:
        expected = unit * (1 - 2 * row["leg"]) * np.pi / 24 if row["region"] == "crossing" else 0
        np.testing.assert_allclose(row["reference_A"], expected, rtol=2e-12, atol=unit * 2e-14)
        np.testing.assert_allclose(row["magnetic_volume_A"], 0)
        np.testing.assert_allclose(
            row["magnetic_sheet_A"], expected * np.array([1, 2]), atol=1e-12
        )
        np.testing.assert_allclose(row["magnetic_A"], row["magnetic_sheet_A"], atol=1e-12)


@pytest.mark.parametrize("profile", ["uniform", "linear", "logarithmic"])
def test_closed_cell_current_sources_match_independent_perimeter_flux(
    work, geometry, monkeypatch, profile
):
    """curl(F(psi)*grad(phi))=F'(psi)*B; check both radial leg signs."""
    check = importlib.import_module("closed_current_approximation")
    monkeypatch.setattr(check, "igrf_snapshot", lambda: dipole)

    def fields(field, geometry, state, table, space, **kwargs):
        x = table["points"]
        rho2 = np.sum(x[:, :2] ** 2, axis=1)
        psi = rho2 / np.linalg.norm(x, axis=1) ** 3
        F = psi
        if profile == "linear":
            F = (2 * np.log(psi) - (check.INNER + check.OUTER) * psi) / (check.OUTER - check.INNER)
        elif profile == "logarithmic":
            F = psi * np.log((check.OUTER - 1 / psi) / (check.OUTER - check.INNER))
            F -= np.log(check.OUTER * psi - 1) / check.OUTER
        b = F[:, None] / rho2[:, None] * np.column_stack((-x[:, 1], x[:, 0], np.zeros(len(x))))
        K = np.cross(x / check.INNER, b)
        return np.zeros_like(K), K

    monkeypatch.setattr(check, "solved_fields", fields)
    angles = np.array([0.1, 0.3, 0.8, 1.45])
    reference = check.reference_cell_currents(geometry, None, {}, angles, 12, order=32)
    modes = check.current_cell_modes(geometry, angles, 12, 3, 2, 1, order=32)
    column = {"uniform": 0, "linear": 5, "logarithmic": 20}[profile]
    np.testing.assert_allclose(reference[0], modes[..., column], atol=2e-12, rtol=1e-10)
    np.testing.assert_allclose(reference[1], -modes[..., column], atol=2e-12, rtol=1e-10)


def test_closed_current_approximation_retains_modes_and_detects_unresolved_currents(work):
    """Retain every supplied mode without replacing a physical solve."""
    check = importlib.import_module("closed_current_approximation")
    rng = np.random.default_rng(376)
    modes = rng.normal(size=(10, 12, 14))
    coefficients = rng.normal(size=(14, 2))
    target = modes @ coefficients
    recovered, error, ratio = check.fit_cell_currents(modes, target)
    np.testing.assert_allclose(recovered, coefficients, atol=3e-15)
    np.testing.assert_allclose(error, 0, atol=1e-14)
    assert ratio > 0
    _, unresolved, _ = check.fit_cell_currents(modes[..., :8], target)
    assert np.linalg.norm(unresolved) > 0.1 * np.linalg.norm(target)


def test_high_degree_current_cells_match_independent_patch_integration(work, geometry):
    """Check the diagnostic's modal ordering on both physical legs."""
    check = importlib.import_module("closed_current_approximation")
    degree, m, lm, nv = 24, 4, 2, 12
    size, width, log_width = (degree + 1) * (2 * m + 1), 2 * m + 1, 2 * lm + 1
    coefficients = np.random.default_rng(418).normal(size=size + log_width)
    raw = np.zeros((3 * size + 2 * width, 1))
    raw[:size, 0] = coefficients[:size]
    h = dict(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_amplitudes=raw,
        current_degree=degree,
        current_longitude_degree=m,
        closed_log_amplitudes=np.vstack((np.eye(log_width), np.zeros((4 * log_width, log_width)))),
        closed_log_longitude_degree=lm,
        steady=np.r_[1.0, coefficients[size:]],
    )
    angles = np.array([1.1, 1.4])
    modes = check.current_cell_modes(geometry, angles, nv, degree, m, lm, order=48)
    currents = (modes @ coefficients)[0]
    bounds = check.INNER + (check.OUTER - check.INNER) * np.sin(angles) ** 2
    for j in (1, 4):
        vbounds = 2 * np.pi / nv * np.array([j, j + 1])
        for leg in (0, 1):
            table, du, dv = check.surface_coordinates(
                geometry, leg, [np.mean(bounds)], [np.mean(vbounds)]
            )
            orientation = np.sign(np.sum(table["points"] * np.cross(du, dv)))
            actual = (
                orientation
                * check.normal_current_flux(h, geometry, leg, bounds, vbounds, order=48).sum()
            )
            np.testing.assert_allclose(actual, (1 - 2 * leg) * currents[j], rtol=2e-12, atol=1e-13)


def test_closed_current_approximation_enlarges_both_source_axes(work, tmp_path, monkeypatch):
    """A finer trial must preserve the saved current field."""
    import json
    import sys

    check = importlib.import_module("closed_current_approximation")
    raw = np.zeros((24, 1))  # Three degree-one/Fourier-one regions and two sheets.
    raw[:6, 0] = np.arange(1, 7)
    h = dict(
        steady=np.array([2.0, 3.0]),
        trial_upper_interface_start=np.array(0),
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_degree=np.array(1),
        current_longitude_degree=np.array(1),
        current_amplitudes=raw,
        closed_log_longitude_degree=np.array(0),
        closed_log_amplitudes=np.array([[4.0], [0], [0], [0], [0]]),
    )
    source, mesh = tmp_path / "state.npz", tmp_path / "geometry.npz"
    np.savez(source, **h)
    np.savez(mesh, marker=1)
    parent = dict(geometry=str(mesh), provenance={str(mesh): check.digest(mesh)})
    source.with_suffix(".json").write_text(json.dumps(parent))
    monkeypatch.setattr(check, "read_steady", lambda path: (h, None, parent))

    # Larger meridional AND Fourier axes, with the original coefficients
    # evaluated directly rather than through the embedding.
    modes = np.random.default_rng(274).normal(size=(4, 8, 21))
    expected = modes[..., [0, 1, 2, 5, 6, 7]] @ (2 * np.arange(1, 7))
    expected += 12 * modes[..., -1]
    monkeypatch.setattr(check, "current_cell_modes", lambda *a, **kw: modes)
    monkeypatch.setattr(
        check, "reference_cell_currents", lambda *a, **kw: np.array([expected, -expected])
    )
    references = [tmp_path / f"ref{i}.json" for i in range(2)]
    for path in references:
        np.savez(path.with_suffix(".npz"), state=np.zeros(1))
        path.write_text(
            json.dumps(
                dict(
                    options=dict(case="benchmark", geometry_evaluation="polynomial"),
                    space=dict(intervals=16),
                    sha256=check.digest(path.with_suffix(".npz")),
                    geometry_sha256=check.digest(mesh),
                )
            )
        )
    output = tmp_path / "approximation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "approximation",
            "--steady",
            str(source),
            "--voltage",
            *map(str, references),
            "--degrees",
            "1",
            "3",
            "--longitude-degree",
            "2",
            "--cells",
            "16",
            "--longitudes",
            "8",
            "--output",
            str(output),
        ],
    )
    check.main()
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(saved["magnetic"], expected, rtol=3e-15, atol=2e-14)
    report = json.loads(output.read_text())
    assert report["magnetic_error_rms_A"] < 1e-13 * report["reference_rms_A"]
    assert all(
        max(row["error_rms_A"]) < 1e-13 * report["reference_rms_A"] for row in report["rows"]
    )


@pytest.mark.parametrize("coordinated", [False, "report", "checkpoint"])
def test_current_comparison_reads_saved_states_and_padded_logs(
    work, tmp_path, monkeypatch, coordinated
):
    """Raw padding is not an extra logarithmic degree of freedom."""
    import json
    import sys

    check = importlib.import_module("steady_current_comparison")
    approximation = importlib.import_module("closed_current_approximation")
    h = dict(
        steady=np.array([1.0, 2.0, 3.0]),
        trial_upper_interface_start=np.array(0),
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_degree=np.array(0),
        current_longitude_degree=np.array(0),
        current_amplitudes=np.array([[1.0, 2.0], [0, 0], [0, 0], [0, 0], [0, 0]]),
        closed_log_longitude_degree=np.array(0),
        closed_log_amplitudes=np.array([[1.0], [0], [0], [0], [0]]),
    )
    source, mesh = tmp_path / "state.npz", tmp_path / "geometry.npz"
    np.savez(source, **h)
    np.savez(mesh, marker=1)
    parent = dict(
        sha256=check.digest(source), geometry=str(mesh), provenance={str(mesh): check.digest(mesh)}
    )
    source.with_suffix(".json").write_text(json.dumps(parent))
    monkeypatch.setattr(check, "read_steady", lambda path: (h, None, parent))
    monkeypatch.setattr(check, "patch_currents", lambda *a: ([], {}))
    monkeypatch.setattr(check, "resolved_patch_currents", lambda *a: [])
    monkeypatch.setattr(
        approximation, "current_cell_modes", lambda *a, **kw: np.array([[[2.0, 1.0]]])
    )
    refs = [tmp_path / f"ref{i}.json" for i in range(2)]
    basis = Path(check.voltage.potential_traces.__code__.co_filename)
    for p in refs:
        np.savez(p.with_suffix(".npz"), state=np.zeros(1))
        p.write_text(
            json.dumps(
                dict(
                    options=dict(geometry_evaluation="polynomial", case="benchmark"),
                    space={},  # The physical reference evaluation is mocked above.
                    provenance={str(basis): check.digest(basis)},
                    geometry_sha256=check.digest(mesh),
                    sha256=check.digest(p.with_suffix(".npz")),
                )
            )
        )
    cells = tmp_path / "cells.json"
    reference = np.array([[[[5.0]], [[-5.0]]], [[[6.0]], [[-6.0]]]])
    np.savez(cells.with_suffix(".npz"), angles=[0.1, 0.3], reference=reference)
    cells.write_text(
        json.dumps(
            dict(
                sha256=check.digest(cells.with_suffix(".npz")),
                options=dict(voltage=[str(p) for p in refs], longitudes=1, order=4),
                provenance={str(p): check.digest(p) for p in [mesh, *refs]},
                reference_rms_A=6.0,
                reference_change_rms_A=1.0,
                endpoint_mismatch_rms_A=[0.0, 0.0],
                apex_bounds=[1.1, 1.4],
            )
        )
    )
    args = ["--steady", str(source)]
    if coordinated:
        batch, states = tmp_path / "batch.json", tmp_path / "batch.npz"
        np.savez(states, states=h["steady"][:, None], cases=json.dumps([dict(name="case")]))
        batch.write_text(
            json.dumps(
                dict(
                    options=dict(steady=str(source)),
                    reference_sha256=parent["sha256"],
                    states=str(states),
                    states_sha256=check.digest(states),
                    cases=[dict(name="case")],
                )
            )
        )
        args = ["--coordinated", str(batch)]
        if coordinated == "checkpoint":
            manifest = dict(
                options=dict(steady=str(source)), provenance={str(source): check.digest(source)}
            )
            (states.parent / "inputs.json").write_text(json.dumps(manifest))
            args = ["--coordinated", str(states)]
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            *args,
            "--voltage",
            *map(str, refs),
            "--cell-reference",
            str(cells),
            "--output",
            str(output),
        ],
    )
    check.main()
    result = json.loads(output.read_text())
    unit = check.MAGNETIC_SCALE_T * check.REFERENCE_RADIUS_M / check.MU0
    # Source current 2*(1+2*2)+3=13, minus reference current 6.
    np.testing.assert_allclose(result["finite_cells"]["error_rms_A"], [7 * unit])


def test_closed_log_control_resolves_other_currents_and_reports_omitted_equations(work):
    """A retained solve cannot relabel nonzero omitted work as zero."""
    control = importlib.import_module("steady_closed_log_control")
    h = dict(
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.eye(1),
        current_amplitudes=np.eye(3),
        closed_log_amplitudes=np.eye(2),
    )
    rng = np.random.default_rng(837)
    A = rng.normal(size=(8, 8))
    D = A.T @ A + 2 * np.eye(8) + A - A.T
    f = rng.normal(size=8)
    x, report = control.regular_closed_state(h, D, f)
    np.testing.assert_allclose(D[:6] @ x + f[:6], 0, atol=2e-15)
    np.testing.assert_array_equal(x[6:], 0)
    assert report["omitted_relative_residual"] > 0.01
    assert report["retained_coordinates"] == 6
    assert report["omitted_coordinates"] == 2


def test_batched_study_embedding_preserves_physical_potentials(work, geometry):
    """Batching changes coordinates, not observed fields or states."""
    checks = importlib.import_module("steady_work_checks")
    rng = np.random.default_rng(742)
    fine = work.small_trial(geometry, 3)
    for level in (1, 2, 3):
        coarse = work.small_trial(geometry, level)
        coarse["steady"] = rng.normal(size=len(coarse["steady"]))
        x = checks.embed_state(coarse, fine)
        c, f = (
            {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
            for h in (coarse, fine)
        )
        lc, lf = (int(t["upper_interface_start"]) for t in (c, f))
        uc, uf = (t["upper_potential_coordinates"].shape[1] for t in (c, f))
        for lower in (True, False):
            table = work.chart_quadrature(
                geometry, "inner" if lower else "upper", order=9, longitudes=15
            )
            amplitudes = (
                (coarse["steady"][:lc], x[:lf])
                if lower
                else (coarse["steady"][lc : lc + uc], x[lf : lf + uf])
            )
            expected, actual = [
                work.potential_boundary_modes(
                    t, geometry, table, t["projection"], lower=lower, amplitudes=a[:, None]
                )
                for t, a in zip((c, f), amplitudes, strict=True)
            ]
            np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-10)


@pytest.mark.parametrize("changed", ["current", "upper", "knots"])
def test_small_study_embedding_requires_transfer_for_other_refinements(work, geometry, changed):
    """Require exact transfers for refined physical coordinates."""
    checks = importlib.import_module("steady_work_checks")
    coarse = work.small_trial(geometry, 1)
    fine = work.small_trial(geometry, 2)
    if changed == "current":
        fine["current_amplitudes"] = np.column_stack(
            (fine["current_amplitudes"], fine["current_amplitudes"][:, 0])
        )
    elif changed == "upper":
        fine["trial_upper_potential_coordinates"][0, 0] = 2
    else:
        fine["trial_lower_closed_knots"] = np.array([0.4])
    with pytest.raises(ValueError, match="exact transfer"):
        checks.embed_state(coarse, fine)
    # A state in unchanged coordinates is already represented exactly.
    batch = np.ones((len(fine["steady"]), 2))
    actual = checks.embed_state(dict(fine, steady=batch), fine)
    np.testing.assert_array_equal(actual, batch)
    assert not np.shares_memory(actual, batch)


def test_coupled_longitude_refinement_embeds_current_and_both_potentials(work, geometry):
    """Longitude refinement changes physical spaces, not quadrature."""
    from steady_work_checks import embed_state

    fine = work.small_trial(geometry, 1, longitude_degree=6)
    coarse = work.small_trial(geometry, 1, longitude_degree=2)
    rng = np.random.default_rng(914)
    coarse["steady"] = rng.normal(size=(len(coarse["steady"]), 2))
    actual = embed_state(coarse, fine)
    lc, lf = (int(t["trial_upper_interface_start"]) for t in (coarse, fine))
    uc, uf = (len(t["trial_upper_potential_coordinates"]) for t in (coarse, fine))
    nc, nf = (t["coordinates"].shape[1] for t in (coarse, fine))
    np.testing.assert_allclose(
        fine["coordinates"] @ actual[lf + uf : lf + uf + nf],
        coarse["coordinates"] @ coarse["steady"][lc + uc : lc + uc + nc],
        atol=2e-14,
    )
    np.testing.assert_array_equal(actual[lf + uf + nf : lf + uf + nf + 5], coarse["steady"][-5:])
    for lower in (True, False):
        table = work.chart_quadrature(
            geometry, "inner" if lower else "upper", order=5, longitudes=17
        )
        values = []
        for state, x in ((coarse, coarse["steady"]), (fine, actual)):
            trial = {
                k.removeprefix("trial_"): v for k, v in state.items() if k.startswith("trial_")
            }
            lower_count = int(trial["upper_interface_start"])
            upper_count = len(trial["upper_potential_coordinates"])
            values.append(
                work.potential_boundary_modes(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    lower=lower,
                    amplitudes=x[:lower_count]
                    if lower
                    else x[lower_count : lower_count + upper_count],
                )
            )
        np.testing.assert_allclose(values[1], values[0], rtol=3e-12, atol=3e-12)
