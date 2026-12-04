"""Independent boundary targets and complete reference-work pairings."""

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def comparison(monkeypatch):
    """Use an analytic dipole in both independent calculations."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    for name in (
        "steady_reference_comparison",
        "sheet_source_work",
        "circuit_sheet_work",
        "steady_work",
    ):
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "igrf_snapshot", lambda: dipole)
    return importlib.import_module("steady_reference_comparison")


@pytest.mark.parametrize("region,lower", [("closed", True), ("cap", True), ("cap", False)])
def test_contracted_reference_keeps_tangential_covectors(comparison, geometry, region, lower):
    """Surface gradients agree with ideal E, without a B_r inverse."""
    from steady_voltage import endpoint_table

    rng = np.random.default_rng(912)
    table = endpoint_table(geometry, region, 1, np.array([[0.21, 0.4, lower], [0.9, 2.1, lower]]))
    refs, expected = [], []
    for m in (2, 3):
        space = dict(intervals=2, longitude_degree=m, radial_degree=5)
        _, da, dv = comparison.voltage.potential_traces(table, **space)
        state = rng.normal(size=da.shape[1])
        refs.append(dict(state=state, space=space))
        expected.append(
            comparison.voltage.electric_modes(dipole, table, geometry, **space) @ state
        )
    _, E = comparison.reference_fields(table, refs)
    n = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
    expected = np.stack(expected, axis=-1)
    expected -= n[..., None] * np.einsum("pc,pcf->pf", n, expected)[:, None]
    np.testing.assert_allclose(E, expected, atol=1e-14, rtol=2e-13)
    np.testing.assert_allclose(np.einsum("pc,pcf->pf", n, E), 0, atol=3e-14)


@pytest.mark.parametrize("lower", [True, False])
def test_work_columns_and_electric_error_keep_full_forward_load(comparison, lower):
    """Tangential work retains Hall without an inverse-load norm."""
    rng = np.random.default_rng(53)
    n = np.array([[0.6, 0, 0.8], [0.3, 0.4, -np.sqrt(0.75)]])
    table = dict(
        points=(comparison.INNER if lower else comparison.OUTER) * n, weights=np.array([0.3, 0.7])
    )
    all_K = rng.normal(size=(2, 3, 5))
    all_K -= n[..., None] * np.einsum("pc,pcj->pj", n, all_K)[:, None]
    _, E, drive = comparison.boundary_electric(
        dipole,
        table["points"],
        np.cross(n[..., None], all_K, axis=1),
        sheet_current=all_K if lower else None,
    )
    references = E[..., :3] + drive[..., None]
    references -= n[..., None] * np.einsum("pc,pci->pi", n, references)[:, None]
    work_fields, stats = comparison.load_comparison(
        dipole, table, references, all_K[..., 3:], lower=lower
    )
    np.testing.assert_allclose(work_fields[..., :3], references)
    actual = E[..., 3:] + drive[..., None]
    actual -= n[..., None] * np.einsum("pc,pci->pi", n, actual)[:, None]
    np.testing.assert_allclose(work_fields[..., 3:], actual)
    delta_E = actual[..., :, None] - references[..., None, :]
    expected = np.einsum("pcij,pcij,p->ij", delta_E, delta_E, table["weights"])
    np.testing.assert_allclose(stats["error_squared"], expected, atol=1e-13, rtol=2e-13)
    # Removing the normal component changes neither K.E nor g.E.
    np.testing.assert_allclose(
        np.einsum("pci,pcj->pij", all_K, work_fields[..., 3:]),
        np.einsum("pci,pcj->pij", all_K, E[..., 3:] + drive[..., None]),
        atol=2e-13,
    )


def test_lower_source_adjoint_matches_all_explicit_current_tests(comparison, geometry):
    """Include volume, sheet and tied-potential terms in every row."""
    from steady_work import lower_loads, small_trial

    h = small_trial(geometry, 1)
    rng = np.random.default_rng(712)
    state = 1e-4 * rng.normal(size=(len(h["steady"]), 1))
    space = dict(intervals=2, longitude_degree=3, radial_degree=5)
    count = (3 * (space["intervals"] + space["radial_degree"] - 1) - 2) * 7 - 1
    refs = [dict(space=space, state=1e-5 * rng.normal(size=count))]
    rule = [4, 12, 32, 6]
    result, budget, extra = comparison.lower_comparison(
        h, geometry, refs, state, rule, inverse_degree=3
    )
    direct = np.zeros_like(result)
    for table, maps in lower_loads(h, geometry, rule):
        _, Eref = comparison.reference_fields(table, refs)
        E, _ = comparison.load_comparison(dipole, table, Eref, maps @ state, lower=True)
        direct += np.einsum("pci,pcj,p->ij", maps, E, table["weights"])
    np.testing.assert_allclose(result, direct, rtol=2e-10, atol=2e-13)
    assert set(budget) == {"cap-0", "cap-1", "closed-0", "closed-1"}
    assert all(row["error_squared"][0, 0] > 0 for row in budget.values())
    # Shared closed-line voltages annihilate paired closed sources.
    source = extra["source_work_by_chart"]
    closed = [comparison.CHARTS.index(("closed", leg)) for leg in (0, 1)]
    np.testing.assert_allclose(source[closed].sum(axis=0), 0, atol=3e-14)
    assert np.linalg.norm(source[4:, :, 0]) > 1e-6


@pytest.mark.parametrize("inverse_degree", [3, 5, 7])
def test_reference_comparison_uses_the_declared_source_inverse(
    comparison, geometry, inverse_degree
):
    """Match reconstruction, electric inverse and adjoint degrees."""
    from sheet_source_work import lower_source_work
    from steady_work import small_trial

    h = small_trial(geometry, 1, longitude_degree=1)
    state = 1e-5 * np.random.default_rng(931).normal(size=(len(h["steady"]), 2))
    space = dict(intervals=2, longitude_degree=2, radial_degree=5)
    count = (3 * (2 + 5 - 1) - 2) * 5 - 1
    refs = [dict(space=space, state=np.zeros(count))]
    rule = (4, 12, 32, 10)
    actual, _, extra = comparison.lower_comparison(
        h, geometry, refs, state, rule, inverse_degree=inverse_degree
    )
    expected, _, potentials, charge = lower_source_work(
        h, geometry, state, rule, degree=inverse_degree
    )
    np.testing.assert_allclose(actual[:, 1:], expected, rtol=3e-12, atol=2e-18)
    # Each Hodge component contains the reference, then both states.
    state_potentials = extra["potentials"][..., [1, 2, 4, 5]]
    np.testing.assert_allclose(state_potentials, potentials, rtol=3e-12, atol=2e-18)
    np.testing.assert_array_equal(extra["charge"], charge)


def test_upper_comparison_splits_magnetic_and_reference_knots(comparison, monkeypatch):
    """Resolve both scalar spaces in the same physical integral."""
    h = dict(trial_upper_spline_intervals=4, trial_upper_spline_degree=5)
    refs = [dict(space=dict(intervals=3))]

    def check(geometry, domain, **rule):
        assert domain == "upper" and rule["coordinate"] == "endpoint_mu"
        q = np.arange(1, 3) / 3
        magnetic_knots = np.sin(np.pi / 2 * np.arange(1, 4) / 4) ** 2
        expected = np.union1d(np.sin(np.pi / 2 * magnetic_knots), np.sqrt(q * (2 - q)))
        np.testing.assert_allclose(rule["radial_breakpoints"], expected, atol=2e-16)
        raise RuntimeError("checked physical knots")

    monkeypatch.setattr(comparison, "chart_quadrature", check)
    with pytest.raises(RuntimeError, match="checked physical knots"):
        comparison.upper_comparison(h, {}, refs, np.empty((0, 1)), (12, 24, 32))


def test_upper_comparison_keeps_every_physical_column(comparison, geometry, monkeypatch, tmp_path):
    """Compact upper work equals the full physical contraction."""
    from experiments.igrf.boundary_geometry import potential_boundary_modes
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[1]
    rng = np.random.default_rng(513)
    space = dict(intervals=2, longitude_degree=2, radial_degree=5)
    count = (3 * (space["intervals"] + space["radial_degree"] - 1) - 2) * 5 - 1
    refs = [dict(space=space, state=1e-5 * rng.normal(size=count))]
    states = 1e-4 * rng.normal(size=(len(h["steady"]), 2))
    saved_tables = []
    quadrature = comparison.chart_quadrature

    def record(*args, **kwargs):
        table = quadrature(*args, **kwargs)
        saved_tables.append(table)
        return table

    monkeypatch.setattr(comparison, "chart_quadrature", record)
    actual, budget, _ = comparison.upper_comparison(
        h, geometry, refs, states, [16, 16, 24], workers=2, checkpoint=tmp_path
    )
    table = saved_tables[0]
    _, jacobian = comparison.tube_jacobian(geometry["cap"], table["labels"])
    table["surface_jacobian"] = jacobian[np.arange(len(jacobian)), :2, table["leg"]]
    B = np.zeros((len(table["points"]), 3, len(h["steady"])))
    B[..., lower:first] = potential_boundary_modes(
        trial, geometry, table, trial["projection"], lower=False
    )
    base_count = h["current_amplitudes"].shape[1]
    B[..., first : first + base_count] = comparison.upper_current_fields(
        geometry, table, h, order=24, cap_longitude_degree=int(h["cap_longitude_degree"])
    )
    loads = -np.cross(table["points"][..., None] / comparison.OUTER, B, axis=1)
    _, Eref = comparison.reference_fields(table, refs)
    E, _ = comparison.load_comparison(dipole, table, Eref, loads @ states, lower=False)
    expected = np.einsum("pci,pcj,p->ij", loads, E, table["weights"])
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-13)
    assert set(budget) == {"cap-0", "cap-1"}
    # A common field-line voltage must annihilate the COMPLETE
    # transported current, independently of either equilibrium solve.
    _, _, extra = comparison.lower_comparison(
        h, geometry, refs, states, [8, 8, 24, 8], inverse_degree=3
    )
    transported = extra["transport_work"][:, 0]
    defect = np.linalg.norm(actual[:, 0] + transported)
    assert defect < 0.01 * np.linalg.norm(transported)
    # Leaving out the line measure must fail this identity, rather
    # than be mistaken for a quadrature or formulation discrepancy.
    no_sheet = transported.copy()
    no_sheet[first:] -= extra["source_work_by_chart"][4:, :, 0].sum(axis=0)
    assert np.linalg.norm(actual[:, 0] + no_sheet) > 100 * defect

    def no_rebuild(*args, **kwargs):
        raise AssertionError("A verified checkpoint must not rebuild Green fields.")

    monkeypatch.setattr(comparison, "upper_current_fields", no_rebuild)
    replay, repeated, _ = comparison.upper_comparison(
        h, geometry, refs, states, [16, 16, 24], checkpoint=tmp_path
    )
    np.testing.assert_array_equal(replay, actual)
    for key in budget:
        for name in budget[key]:
            np.testing.assert_array_equal(repeated[key][name], budget[key][name])


@pytest.mark.parametrize("bounds", [(1.15, 1.3), (1.55, 1.7)])
def test_reference_path_corners_keep_the_physical_orientation(comparison, geometry, bounds):
    """Exact scalar differences agree with both signs of each arc."""
    from patch_grid import patch_grid
    from steady_reference_paths import UNIT, exact_arc_voltage

    table, dl, incidence, _ = patch_grid(
        geometry, 0, bounds, (0.3, 0.6), (np.array([0.5]), np.array([0.5])), order=16
    )
    table["tangent"] = dl * incidence[:, :1]
    space = dict(intervals=2, longitude_degree=2, radial_degree=5)
    count = (3 * (2 + 5 - 1) - 2) * 5 - 1
    refs = [dict(space=space, state=1e-9 * np.random.default_rng(27).normal(size=count))]
    _, E = comparison.reference_fields(table, refs)
    a, v = table["labels"][:, :2].T
    masks = (v == v.min(), v == v.max(), a == a.min(), a == a.max())
    for edge, mask in enumerate(masks):
        observed = UNIT * np.einsum("pci,pc->i", E[mask], table["tangent"][mask])
        exact = exact_arc_voltage(table, mask, int(edge >= 2), refs)
        np.testing.assert_allclose(observed, exact, atol=1e-10, rtol=1e-9)


def test_upper_potential_gradient_work_converges_without_green_fields(comparison, geometry):
    """Scalar gradients do zero work on divergence-free upper loads."""
    from steady_reference_potential_work import potential_work
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    space = dict(intervals=2, longitude_degree=2, radial_degree=5)
    count = (3 * (2 + 5 - 1) - 2) * 5 - 1
    reference = dict(space=space, state=1e-5 * np.random.default_rng(95).normal(size=count))
    coarse = potential_work(
        h, geometry, reference, 4, 16, split_reference=True, coordinate="angle"
    )
    fine = potential_work(h, geometry, reference, 48, 16, split_reference=False)
    # An exact whole-sphere identity, not a prior numerical answer.
    # The endpoint change of variables resolves the logarithmic traces.
    assert np.linalg.norm(fine) < 1e-10
    assert np.linalg.norm(fine) < 0.001 * np.linalg.norm(coarse)


def test_tangential_reference_needs_no_normal_extension_at_grazing(comparison, geometry):
    """Evaluate the covector at B_r=0 without any shifted point."""
    from steady_voltage import endpoint_table

    table = endpoint_table(geometry, "closed", 1, np.array([[0.0, 0.7, 1.0]]))
    space = dict(intervals=2, longitude_degree=2, radial_degree=5)
    values, da, dv = comparison.voltage.potential_traces(table, **space)
    state = np.random.default_rng(72).normal(size=values.shape[1])
    phi, E = comparison.reference_fields(table, [dict(space=space, state=state)])
    np.testing.assert_allclose(phi[:, 0], values @ state, atol=2e-14)
    np.testing.assert_allclose(
        table["surface_jacobian"] @ E,
        -np.stack((da @ state, dv @ state), axis=1)[..., None],
        atol=2e-14,
    )
    assert np.all(np.isfinite(E))


@pytest.mark.parametrize("current_basis", [True, False])
def test_saved_voltage_requires_the_same_coefficient_basis(comparison, tmp_path, current_basis):
    """Matching sizes do not establish the same coefficient basis."""
    from steady_voltage import read_reference

    path = tmp_path / "reference.json"
    arrays = path.with_suffix(".npz")
    state = np.arange(20, dtype=float)
    np.savez_compressed(arrays, state=state)
    basis = Path(comparison.voltage.potential_traces.__code__.co_filename)
    report = dict(
        options=dict(case="benchmark", geometry_evaluation="polynomial"),
        space=dict(intervals=1, longitude_degree=1, radial_degree=3),
        geometry_sha256="test-geometry",
        sha256=hashlib.sha256(arrays.read_bytes()).hexdigest(),
        provenance={
            "/archive/experiments/igrf/steady_voltage.py": hashlib.sha256(
                basis.read_bytes()
            ).hexdigest()
            if current_basis
            else "old-basis"
        },
    )
    path.write_text(json.dumps(report))
    if current_basis:
        reference = read_reference(path, "test-geometry")
        np.testing.assert_array_equal(reference["state"], state)
        assert reference["space"] == report["space"]
    else:
        with pytest.raises(ValueError, match="basis"):
            read_reference(path, "test-geometry")
