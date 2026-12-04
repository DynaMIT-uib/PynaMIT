"""Keep polynomial and logarithmic currents in the same diagnostics."""

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def steady_checks(monkeypatch):
    """Load the boundary sources without running a diagnostic CLI."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/sources.py"
    )
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("steady_log_check_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def state():
    """Keep free potentials and both current families distinct."""
    current = np.zeros((5, 3))
    current[:3] = np.eye(3)
    logarithmic = np.zeros((15, 3))
    logarithmic[:3] = np.eye(3)
    lifting = np.zeros((250, 1))
    lifting[0] = 1
    return dict(
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.zeros((1, 1)),
        trial_projection=np.zeros((1, 2)),
        coordinates=np.zeros((350, 1)),
        current_amplitudes=current,
        current_degree=np.array(0),
        current_longitude_degree=np.array(0),
        lifting=lifting,
        closed_log_amplitudes=logarithmic,
        closed_log_longitude_degree=np.array(1),
        steady=np.array([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0]),
    )


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "family", ["polynomial", "logarithmic", "paired_logarithmic", "paired_potential"]
)
def test_boundary_values_keeps_both_source_families(
    steady_checks, state, monkeypatch, lower, direct, batch, family
):
    """Probe physical load assembly with independent linear source maps.

    The real resistance/impedance law remains in use. Only the costly
    spatial maps are manufactured. Distinct coordinate counts and
    nonzero cap-side log Green fields catch omitted or mis-sliced
    currents in both direct and saved-scalar evaluation.
    """
    logarithmic, paired = (
        family in ("logarithmic", "paired_logarithmic"),
        family == "paired_potential",
    )
    if family == "paired_logarithmic":
        state.update(
            closed_log_steady_lifting=True, lower_source_representation=np.array("direct-green")
        )
    if not logarithmic:
        state.pop("closed_log_amplitudes")
        state["steady"] = state["steady"][:6]
    if paired:
        state["lower_current_potential_indices"] = np.array([0, 2])
        state["steady"] = np.r_[state["steady"], [17.0, 23.0]]
    rng = np.random.default_rng(7319)
    normal = np.array([[1.0, 0, 1], [0, 1.0, -1], [1.0, 1, 1]])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    table = dict(
        points=(INNER if lower else OUTER) * normal,
        labels=np.array([[0.4, 0.7, 1], [0.6, 1.1, 1], [1.2, 2.3, 1]]),
        region=np.array([0, 1, 0]),
        leg=np.array([0, 1, 1]),
        surface_jacobian=np.zeros((3, 2, 3)),
    )
    maps = {}
    for name, size in (
        ("current", 3),
        ("lifting", 1),
        ("log", 3),
        ("lower", 2),
        ("upper", 1),
        ("log_lifting", 3),
    ):
        values = rng.normal(size=(3, 3, size))
        maps[name] = values - normal[..., None] * np.einsum("pc,pck->pk", normal, values)[:, None]
    values = state["steady"][:, None]
    if batch:
        values = np.column_stack((state["steady"], rng.normal(size=(len(values), 2))))
    width = values.shape[1]
    old = values[3:6]
    added = values[6:] if logarithmic else np.zeros((3, width))
    potential_amplitudes = np.zeros((3, width))
    if paired:
        potential_amplitudes[[0, 2]] = values[6:]

    def scalar_source(h, source, *, kind, amplitudes):
        return (kind, amplitudes), None, {}

    def scalar_gradient(scalar, grid, table, jacobian, **kwargs):
        kind, amplitudes = scalar
        return maps[kind] @ amplitudes

    def direct_current(geometry, table, raw, **options):
        if options.get("closed_profile") == "logarithmic":
            np.testing.assert_array_equal(raw, state["closed_log_amplitudes"] @ added)
            kind, amplitudes = "log", raw[:3]
        elif options.get("source_weight") is not None:
            assert raw.shape == (350, width)
            kind, amplitudes = "lifting", raw[100:101]
        else:
            expected = (
                potential_amplitudes
                if paired and np.array_equal(raw[:3], potential_amplitudes)
                else old
            )
            np.testing.assert_array_equal(raw, state["current_amplitudes"] @ expected)
            kind, amplitudes = "current", raw[:3]
        return np.zeros((len(table["points"]), 1)), maps[kind] @ amplitudes

    def upper_current(geometry, table, trial, *, amplitudes, **options):
        np.testing.assert_array_equal(amplitudes, old)
        return maps["current"] @ amplitudes

    def potential(trial, geometry, table, projection, *, lower, amplitudes):
        return maps["lower" if lower else "upper"] @ amplitudes

    def added_current(h, geometry, table, *, amplitudes):
        np.testing.assert_array_equal(amplitudes, added)
        return np.zeros((len(table["points"]), 1)), maps["log"] @ amplitudes

    def paired_log_fields(geometry, table, trial, *, amplitudes, **kwargs):
        np.testing.assert_array_equal(amplitudes, added)
        return dict(
            current_gradients=maps["log"] @ amplitudes,
            lifting_gradients=maps["log_lifting"] @ amplitudes,
        )

    monkeypatch.setattr(steady_checks, "lower_scalar_source", scalar_source)
    monkeypatch.setattr(steady_checks, "interpolate_lower_potential_gradient", scalar_gradient)
    monkeypatch.setattr(steady_checks, "lower_current_potential", direct_current)
    monkeypatch.setattr(steady_checks, "upper_current_fields", upper_current)
    monkeypatch.setattr(steady_checks, "potential_boundary_modes", potential)
    monkeypatch.setattr(
        importlib.import_module("closed_log_sources"), "evaluate_closed_log_sources", added_current
    )
    monkeypatch.setattr(steady_checks, "closed_log_scalar_fields", paired_log_fields)
    actual = steady_checks.boundary_values(
        state,
        {},
        dipole,
        table,
        lower=lower,
        source_order=12,
        cap_m=0,
        direct_lower=direct,
        amplitudes=values if batch else None,
        drive_scale=np.array([1.0, 1.5, -0.2]) if batch else 1,
        lower_sources={
            "current": scalar_source(state, {}, kind="current", amplitudes=old),
            "lifting": scalar_source(state, {}, kind="lifting", amplitudes=old[:1]),
        },
    )
    components = [maps["current"] @ old]
    if lower:
        components[0] += maps["log"] @ added
        components.append(np.cross(normal[..., None], maps["lifting"] @ old[:1], axis=1))
        if family == "paired_logarithmic":
            components[1] += np.cross(normal[..., None], maps["log_lifting"] @ added, axis=1)
        if paired:
            components.append(
                np.cross(normal[..., None], maps["current"] @ potential_amplitudes, axis=1)
            )
    free = values[:2] if lower else values[2:3]
    components.append(maps["lower" if lower else "upper"] @ free)
    fields = np.concatenate(components, axis=-1)
    load, electric, drive = steady_checks.boundary_electric(
        dipole, table["points"], fields, sheet_current=fields if lower else None
    )
    if batch:
        # Compare each column with the original single-field load law,
        # not another batched reshape/sum implementation.
        for i, scale in enumerate([1.0, 1.5, -0.2]):
            selected = fields[..., i::width]
            K, E, drive = steady_checks.boundary_electric(
                dipole, table["points"], selected, sheet_current=selected if lower else None
            )
            np.testing.assert_allclose(actual[0][..., i], K.sum(axis=-1))
            np.testing.assert_allclose(actual[1][..., i], E.sum(axis=-1) + scale * drive)
            np.testing.assert_allclose(
                actual[2][..., i], np.concatenate((E, scale * drive[..., None]), axis=-1)
            )
    else:
        np.testing.assert_allclose(actual[0], load.sum(axis=-1))
        np.testing.assert_allclose(actual[1], electric.sum(axis=-1) + drive)
        np.testing.assert_allclose(
            actual[2], np.concatenate((electric, drive[..., None]), axis=-1)
        )


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("logarithmic", [False, True])
def test_radial_current_uses_shared_closed_log_and_independent_cap_currents(
    steady_checks, state, upper, logarithmic
):
    """Compare alpha*Br with the independent dipole tube labels."""
    if not logarithmic:
        state.pop("closed_log_amplitudes")
        state["steady"] = state["steady"][:6]
    a = np.array([0.4, 0.4, 0.6, 0.6])
    v = np.array([0.7, 0.7, 1.3, 1.3])
    region = np.ones(4, dtype=int) if upper else np.array([0, 0, 1, 1])
    leg = np.array([0, 1, 0, 1])
    u = np.where(region == 0, INNER + (OUTER - INNER) * np.sin(a) ** 2, OUTER / np.cos(a) ** 2)
    radius = OUTER if upper else INNER
    sintheta = np.sqrt(radius / u)
    costheta = (1 - 2 * leg) * np.sqrt(1 - radius / u)
    points = radius * np.stack((sintheta * np.cos(v), sintheta * np.sin(v), costheta), axis=1)
    table = dict(points=points, labels=np.c_[a, v, np.ones(4)], region=region, leg=leg)
    alpha = np.where(region == 0, 7.0, np.where(leg == 0, 11.0, 13.0) / np.sin(a))
    if logarithmic:
        closed = region == 0
        alpha[closed] += (17 + 19 * np.cos(v[closed]) + 23 * np.sin(v[closed])) * np.log(
            (OUTER - u[closed]) / (OUTER - INNER)
        )
    expected = alpha * 2 * costheta / radius**3
    np.testing.assert_allclose(steady_checks.radial_current(state, dipole, table), expected)


@pytest.mark.parametrize("independent_scale", [0.1, 0.001])
def test_full_current_complement_uses_physical_norm_and_retains_hall(independent_scale):
    """Residuals use the independent load, not its raw norm."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/coupled_current_condition_check.py"
    )
    spec = importlib.util.spec_from_file_location("coupled_current_condition_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    s = independent_scale
    loads = np.array([[1.0, 0, 2, 0.5], [0, 1.0, -1, 3], [0, 0, s, 0], [0, 0, 0, 2 * s]])
    resistance = np.eye(4)
    resistance[0, 1], resistance[1, 0] = 0.7, -0.7
    drive = np.array([1.0, -0.7, 0.3, -0.4])
    D, f = loads.T @ resistance @ loads, loads.T @ drive
    parent = np.linalg.solve(D[:2, :2], -f[:2])
    state = np.linalg.solve(D, -f)
    report = module.current_complement_metrics(D, f, state, parent)
    expected_fraction = np.array([s**2 / (5 + s**2), 4 * s**2 / (9.25 + 4 * s**2)])
    np.testing.assert_allclose(
        report["independent_squared_norm_fraction"], expected_fraction, rtol=1e-8
    )
    # Projecting off the first two physical directions leaves precisely
    # s*e_2 and 2s*e_3. The Hall part does not enter their squared norm.
    np.testing.assert_allclose(
        report["old_state_complement_test_work"], [0.3 * s, -0.8 * s], atol=2e-15
    )
    np.testing.assert_allclose(
        report["old_state_complement_dual_relative_work"], 0.5 / np.linalg.norm(parent), rtol=1e-8
    )
    assert report["old_coordinate_count"] == report["added_coordinate_count"] == 2
    assert report["algebraic_steady_residual_norm"] < 3e-12
    assert report["independent_block_solve_relative_residual"] < 3e-12
    assert report["independent_block_solve_load_difference"] < 1e-8


@pytest.mark.parametrize("family", ["closed_log_amplitudes", "lower_current_potential_indices"])
def test_log_enrichment_rejects_unsupported_tail_before_loading_sources(
    family, tmp_path, monkeypatch, capsys
):
    """Do not reinterpret independent potentials as FAC amplitudes."""
    import runpy
    import sys

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "log_current_solve.py"))["main"]
    monkeypatch.setitem(
        main.__globals__, "read_steady", lambda path: ({family: np.ones(1)}, {}, {})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "log_current_solve",
            "--steady",
            "unused-parent.npz",
            "--sources",
            "must-not-load.npz",
            "--output",
            str(tmp_path / "result.npz"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "without extra state families" in capsys.readouterr().err
