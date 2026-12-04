"""Error budgets must not reward cancellation or rescaling."""

from copy import deepcopy

import numpy as np
import pytest
from scripts.tools.check_endpoint_acceptance import endpoint_acceptance

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def report(order, magnetic, curl):
    """Two endpoints and two samples of both total states."""
    shape = (2, 1, 2, 2)
    return dict(
        completed=True,
        balance="instantaneous",
        checkpoint="unchanged.npz",
        source_metadata={"model": "fixed"},
        samples=[{"time": 0, "side": "left"}, {"time": 0, "side": "right"}],
        states=["reference", "response", "correction"],
        field_evaluation={"current_layers": {"flux_order": order}, "derivative_step": 1e-4},
        endpoint_normals=dict(
            indices=[5],
            theta_deg=[[30], [45]],
            phi_deg=[17],
            radii_m=[[1], [2]],
            closed=[False],
            magnetic_units="T/s",
            normal_axes=["endpoint", "ribbon", "sample", "total_state"],
            normal_magnetic=np.broadcast_to(magnetic, shape).tolist(),
            normal_curl=np.broadcast_to(curl, shape).tolist(),
        ),
    )


def test_endpoint_budget_keeps_pilot_scale_and_all_samples():
    """Large refined fields must not relax the frozen budget."""
    pilot = report(4, [1, 2], [-1, -2])
    # Large resolved fields must not enlarge the budget.
    path = [
        report(q, [10, 20], [-10 + error, -20])
        for q, error in zip((8, 16, 32), (8e-4, 7.9e-4, 7.85e-4), strict=True)
    ]
    result = endpoint_acceptance(pilot, [path])
    assert result["comparison_kind"] == "fixed_history_diagnostic"
    np.testing.assert_array_equal(result["frozen_scale"], [[[1, 2, 2]], [[1, 2, 2]]])
    assert np.asarray(result["passed"]).shape == (2, 1, 2, 3)
    assert result["all_measurements_pass"]
    assert result["maximum_uncertainty_fraction"] == pytest.approx(1e-5)
    assert result["maximum_residual_fraction"] == pytest.approx(7.85e-4)


def test_cancelling_physical_side_errors_do_not_pass():
    """Perfect cancellation is insufficient when each side changes."""
    pilot = report(4, 1, -1)
    path = [
        report(q, value, -value) for q, value in zip((8, 16, 32), (1.02, 1.01, 1), strict=True)
    ]
    result = endpoint_acceptance(pilot, [path])
    assert result["maximum_residual_fraction"] == 0
    assert result["maximum_uncertainty_fraction"] == pytest.approx(0.02)
    assert not result["all_measurements_pass"]


def test_focused_endpoint_reuses_matching_probes_from_larger_reports():
    """Reusing a named probe must not become an all-probe claim."""
    pilot = report(4, 1, -1)
    path = [
        report(q, 1, -1 + error) for q, error in zip((8, 16, 32), (3e-5, 1e-5, 0), strict=True)
    ]
    expected = endpoint_acceptance(pilot, [path])
    for old in path[:2]:
        row = old["endpoint_normals"]
        row["indices"] = [1, 5]
        for name, axis in (
            ("theta_deg", 1),
            ("phi_deg", 0),
            ("radii_m", 1),
            ("closed", 0),
            ("normal_magnetic", 1),
            ("normal_curl", 1),
        ):
            values = np.asarray(row[name])
            row[name] = np.concatenate((values, values), axis=axis).tolist()
        row["normal_curl"][0][0][0][0] = 1e6  # Not part of the named pair-5 check.
    actual = endpoint_acceptance(pilot, [path])
    assert actual == expected
    assert actual["indices"] == [5]
    assert not actual["full_model_accepted"]
    path[0]["endpoint_normals"]["theta_deg"][0][1] += 1
    with pytest.raises(ValueError, match="physical endpoint probes"):
        endpoint_acceptance(pilot, [path])


def test_independent_errors_are_summed_at_one_common_final_evaluation():
    """Individually small errors can exhaust the combined allowance."""
    pilot = report(4, 1, -1)
    path = [
        report(q, 1 + error, -1) for q, error in zip((8, 16, 32), (9e-5, 3e-5, 0), strict=True)
    ]
    second = [deepcopy(path[-1]) for _ in range(3)]
    for row, step, error in zip(second, (4e-4, 2e-4, 1e-4), (9e-5, 3e-5, 0), strict=True):
        row["field_evaluation"]["derivative_step"] = step
        row["endpoint_normals"]["normal_curl"] = np.full((2, 1, 2, 2), -1 + error).tolist()
    result = endpoint_acceptance(pilot, [path, second])
    assert result["maximum_uncertainty_fraction"] == pytest.approx(1.2e-4)
    assert not result["all_measurements_pass"]  # Exceeds uncertainty allowance alone.


@pytest.mark.parametrize(
    "defect",
    ["trajectory", "probes", "two_controls", "units", "levels", "samples", "coarsening", "states"],
)
def test_mismatched_refinements_are_rejected(defect):
    """Different experiments cannot supply refinement evidence."""
    pilot = report(4, 1, -1)
    path = [report(q, 1, -1) for q in (8, 16, 32)]
    if defect == "trajectory":
        path[1]["checkpoint"] = "different.npz"
    elif defect == "probes":
        path[1]["endpoint_normals"]["theta_deg"][0][0] = 31
    elif defect == "two_controls":
        path[1]["field_evaluation"]["derivative_step"] /= 2
    elif defect == "units":
        path[1]["endpoint_normals"]["magnetic_units"] = "T"
    elif defect == "samples":
        path[1]["samples"][0]["side"] = "right"
    elif defect == "coarsening":
        path.reverse()
    elif defect == "states":
        pilot["states"].reverse()
        for row in path:
            row["states"].reverse()
    else:
        path = path[:2]
    with pytest.raises(ValueError):
        endpoint_acceptance(pilot, [path])


def test_zero_pilot_does_not_get_an_artificial_floor():
    """An undefined scale is not evidence for a passing measurement."""
    pilot = report(4, 0, 0)
    with pytest.raises(ValueError, match="absolute budget"):
        endpoint_acceptance(pilot, [[report(q, 0, 0) for q in (8, 16, 32)]])


def test_finished_endpoint_terms_do_not_claim_an_unfinished_volume_audit():
    """Complete endpoint arrays do not complete their parent audit."""
    pilot = report(4, 1, -1)
    path = [report(q, 1, -1) for q in (8, 16, 32)]
    path[-1]["completed"] = False
    with pytest.raises(ValueError, match="completed"):
        endpoint_acceptance(pilot, [path])
    result = endpoint_acceptance(pilot, [path], endpoints_only=True)
    assert result["all_measurements_pass"]
    assert not result["source_reports_complete"]
    assert not result["full_model_accepted"]
    assert not path[-1]["completed"]
    del path[-1]["endpoint_normals"]["normal_curl"]
    with pytest.raises(ValueError, match="both physical|Both physical"):
        endpoint_acceptance(pilot, [path], endpoints_only=True)
    path[-1]["endpoint_normals"]["normal_curl"] = np.ones((2, 1, 1, 2)).tolist()
    with pytest.raises(ValueError, match="finite physical"):
        endpoint_acceptance(pilot, [path], endpoints_only=True)


def test_surface_normal_check_ignores_unused_ribbon_controls():
    """Unused integration defaults are not a surface refinement."""
    pilot = report(4, 1, -1)
    path = [report(q, 1, -1) for q in (8, 16, 32)]
    for row, intervals in zip(path, (12, 48, 192), strict=True):
        row["field_evaluation"]["theta_intervals"] = intervals
        row["field_evaluation"]["ribbon_order_per_interval"] = intervals // 4
    assert endpoint_acceptance(pilot, [path])["all_measurements_pass"]
    for row in path:
        row["field_evaluation"]["current_layers"]["flux_order"] = 32
    with pytest.raises(ValueError, match="exactly one"):
        endpoint_acceptance(pilot, [path])


def test_mapped_electric_budget_keeps_vector_norms_and_total_scales():
    """Transport must match the independently evaluated endpoint law."""
    pilot = report(4, 1, -1)
    pilot["endpoints"] = pilot.pop("endpoint_normals")
    vector = np.broadcast_to(np.array([1, 2]), (3, 1, 2, 2)).copy()
    pilot["endpoints"].update(
        electric_axes=["component", "ribbon", "sample", "total_state"],
        electric_units="V/m",
        mapped_electric=vector.tolist(),
        required_electric=vector.tolist(),
    )
    path = []
    for q, error in zip((8, 16, 32), (8e-4, 7.9e-4, 7.85e-4), strict=True):
        row = deepcopy(pilot)
        row["field_evaluation"]["theta_intervals"] = q
        row["field_evaluation"]["derivative_step"] = 1 / q  # Unused by mapped E.
        row["endpoints"]["mapped_electric"] = (10 * vector + error).tolist()
        row["endpoints"]["required_electric"] = (10 * vector).tolist()
        path.append(row)
    result = endpoint_acceptance(pilot, [path], equation="mapped_electric")
    np.testing.assert_allclose(result["frozen_scale"], np.sqrt(3) * np.array([[1, 2, 2]]))
    assert np.asarray(result["passed"]).shape == (1, 2, 3)
    assert np.asarray(result["residual"]).shape == (3, 1, 2, 3)
    assert result["all_measurements_pass"]
    assert result["maximum_residual_fraction"] == pytest.approx(7.85e-4)
    assert result["maximum_uncertainty_fraction"] == pytest.approx(1e-5)
    # The shared defect cancels in the correction but fails both totals.
    for row in path:
        row["endpoints"]["mapped_electric"] = (10 * vector + 0.01).tolist()
    result = endpoint_acceptance(pilot, [path], equation="mapped_electric")
    assert not result["all_measurements_pass"]
    assert np.asarray(result["passed"])[..., 2].all()
    # Cancelling physical-side errors cannot erase their uncertainties.
    for row, error in zip(path, (0.02, 0.01, 0), strict=True):
        row["endpoints"]["mapped_electric"] = (vector + error).tolist()
        row["endpoints"]["required_electric"] = (vector + error).tolist()
    result = endpoint_acceptance(pilot, [path], equation="mapped_electric")
    assert result["maximum_residual_fraction"] == 0
    assert result["maximum_uncertainty_fraction"] == pytest.approx(0.02)
    assert not result["all_measurements_pass"]


def test_mapped_electric_cannot_use_unused_derivatives_as_refinement():
    """Only controls used by the actual endpoint comparison count."""
    pilot = report(4, 1, -1)
    pilot["endpoints"] = pilot.pop("endpoint_normals")
    pilot["endpoints"].update(
        electric_axes=["component", "ribbon", "sample", "total_state"],
        electric_units="V/m",
        mapped_electric=np.ones((3, 1, 2, 2)).tolist(),
        required_electric=np.ones((3, 1, 2, 2)).tolist(),
    )
    path = [deepcopy(pilot) for _ in range(3)]
    for row, step in zip(path, (0.004, 0.002, 0.001), strict=True):
        row["field_evaluation"]["derivative_step"] = step
    with pytest.raises(ValueError, match="exactly one"):
        endpoint_acceptance(pilot, [path], equation="mapped_electric")
    for row, order in zip(path, (8, 16, 32), strict=True):
        row["field_evaluation"]["theta_intervals"] = order
    wrong = deepcopy(path)
    wrong[1]["endpoints"]["electric_units"] = "V"
    with pytest.raises(ValueError, match="units"):
        endpoint_acceptance(pilot, [wrong], equation="mapped_electric")
    wrong = deepcopy(path)
    wrong[1]["endpoints"]["mapped_electric"][0][0][0][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        endpoint_acceptance(pilot, [wrong], equation="mapped_electric")
