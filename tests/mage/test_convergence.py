"""Convergence comparisons retain the physical experiment and scales."""

import json
import sys
from copy import deepcopy

import numpy as np
import pytest
from scripts.tools.check_lifted_volume_controls import main as compare_lifted_volume
from scripts.tools.check_mage_convergence import (
    boundary_patch_convergence,
    dynamic_convergence,
    magnetic_convergence,
    volume_acceptance,
    volume_convergence,
)

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


@pytest.mark.parametrize("invalid", [None, "source", "settings", "final", "scale"])
def test_lifted_volume_controls_preserve_budget_and_common_evaluator(
    tmp_path, monkeypatch, invalid
):
    """A zero residual must not conceal changing equation sides."""
    vector = np.ones((3, 1, 2, 2))
    reports = []
    for order, amplitude in zip((8, 12, 16), (1.02, 1.01, 1.0), strict=True):
        reports.append(
            dict(
                completed=True,
                volume_equations="faraday",
                states=["reference", "response"],
                samples=["left", "right"],
                sources=[dict(path="fixed.py", sha256="unchanged")],
                lift_degree=32,
                state_upper_degree=8,
                quadratic_cusp=True,
                current_source_order=24,
                newton_relative_tolerance=1e-8,
                continuation_degree=16,
                upper_trace_continuation_degree=32,
                volume_reconstruction=dict(
                    current_field=dict(
                        flux_order=24, surface_order=32, image_order=16, image_degree=16
                    ),
                    potential_degree=32,
                    lower_image_degree=16,
                    current_coordinate_count=3,
                    ribbon_order_per_interval=order,
                    theta_intervals=4,
                ),
                volume=[
                    dict(
                        theta_deg=[40],
                        phi_deg=[17],
                        radii_m=[1.5],
                        derivative_step=0.001,
                        magnetic_rate_T_per_s=(amplitude * vector).tolist(),
                        curl_E_T_per_s=(-amplitude * vector).tolist(),
                        curl_B_rate_T_per_s_m=vector.tolist(),
                        ampere_source_T_per_s_m=vector.tolist(),
                        div_B_rate_T_per_s_m=np.zeros_like(vector[0]).tolist(),
                        parallel_electric_V_m=np.zeros_like(vector[0]).tolist(),
                    )
                ],
            )
        )
    reference = deepcopy(reports[-1])
    budget = dict(
        volume_acceptance=dict(
            samples=reference["samples"],
            theta_deg=[40],
            phi_deg=[17],
            radii_m=[1.5],
            equations={
                name: dict(frozen_scale=[[1.0, 1.0, 1.0]])
                for name in ("faraday", "ampere", "divergence", "ideality")
            },
        )
    )
    if invalid == "source":
        reports[0]["sources"][0]["sha256"] = "changed"
    elif invalid == "settings":
        reports[0]["volume_reconstruction"]["current_field"]["flux_order"] = 16
    elif invalid == "final":
        reports[-1]["volume"][0]["curl_E_T_per_s"][0][0][0][0] += 1e-9
    elif invalid == "scale":
        budget["volume_acceptance"]["equations"]["faraday"]["frozen_scale"][0][0] = 0
    paths = [tmp_path / f"level{i}.json" for i in range(3)]
    reference_path, budget_path, output = (
        tmp_path / name for name in ("reference.json", "budget.json", "result.json")
    )
    for path, data in zip(
        [reference_path, budget_path, *paths], [reference, budget, *reports], strict=True
    ):
        path.write_text(json.dumps(data))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_lifted_volume_controls",
            str(reference_path),
            "--refinement",
            "ribbon_order_per_interval",
            *map(str, paths),
            "--budget",
            str(budget_path),
            "--output",
            str(output),
        ],
    )
    if invalid is not None:
        with pytest.raises(ValueError):
            compare_lifted_volume()
        assert not output.exists()
        return
    compare_lifted_volume()
    result = json.loads(output.read_text())
    assert not result["full_model_accepted"]
    faraday = result["combined"]["faraday"]
    np.testing.assert_array_equal(faraday["final_residual_fraction"], 0)
    np.testing.assert_allclose(
        faraday["combined_uncertainty_fraction"],
        np.broadcast_to([0.02 * np.sqrt(3), 0.02 * np.sqrt(3), 0.0], (1, 2, 3)),
    )
    assert not faraday["all_measurements_pass"]
    assert result["combined"]["ampere"]["all_measurements_pass"]


def test_volume_convergence_keeps_shared_defects_and_independent_controls():
    """Subtracting the totals must not hide their common error."""
    vector = np.ones((3, 2, 3, 2))
    # The second probe/load is deliberately much weaker than the first.
    vector[:, 1, :, 1] *= 1e-6
    reports = []
    for order, error in zip((16, 32, 48), (0.03, 0.003, 0.0003), strict=True):
        reports.append(
            dict(
                completed=True,
                balance="instantaneous",
                checkpoint="same.npz",
                source_metadata={},
                samples=[0, 1, 2],
                states=["reference", "response", "correction"],
                field_evaluation=dict(current_layers=dict(flux_order=order)),
                volume=dict(
                    theta_deg=[30, 60],
                    phi_deg=[17, 73],
                    radii_m=[1.1, 1.2],
                    magnetic_rate_T_per_s=vector.tolist(),
                    curl_E_T_per_s=(-(1 - error) * vector).tolist(),
                    curl_B_rate_T_per_s_m=vector.tolist(),
                    ampere_source_T_per_s_m=vector.tolist(),
                    electric_field_V_m=vector.tolist(),
                    div_B_rate_T_per_s_m=np.zeros_like(vector[0]).tolist(),
                    parallel_electric_V_m=np.zeros_like(vector[0]).tolist(),
                ),
            )
        )
    result = volume_convergence(reports)
    assert result["comparison_kind"] == "fixed_history_diagnostic"
    faraday = result["equations"]["faraday"]
    np.testing.assert_allclose(
        faraday["residual_fraction"],
        np.broadcast_to(np.array([0.03, 0.003, 0.0003])[:, None, None, None], (3, 2, 3, 3))
        * np.array([[1, 1, 0], [1, 1, 1 - 1e-6]])[None, :, None, :],
    )
    assert faraday["maximum_uncertainty_fraction"] == pytest.approx(0.027)
    assert not faraday["passes_this_control"]  # Small final residual alone is insufficient.
    assert result["equations"]["ampere"]["passes_this_control"]
    assert not result["full_model_accepted"]
    # Different sides can change at different levels: preserve both
    # uncertainties even when their sum (the residual) barely changes.
    independent = deepcopy(reports)
    for report, rate, curl in zip(
        independent, (1.0, 1.01, 1.01), (-1.0, -1.0, -1.01), strict=True
    ):
        report["volume"]["magnetic_rate_T_per_s"] = (rate * vector).tolist()
        report["volume"]["curl_E_T_per_s"] = (curl * vector).tolist()
    faraday = volume_convergence(independent)["equations"]["faraday"]
    assert faraday["maximum_residual_fraction"] == 0
    assert faraday["maximum_uncertainty_fraction"] == pytest.approx(0.02)
    # Older increments remain in the report but do not replace the
    # contract's two final diagnostic increments.
    finest = deepcopy(independent[-1])
    finest["field_evaluation"]["current_layers"]["flux_order"] = 64
    faraday = volume_convergence([*independent, finest])["equations"]["faraday"]
    assert faraday["maximum_uncertainty_fraction"] == pytest.approx(0.01)
    wrong = deepcopy(reports)
    wrong[1]["samples"] = [0, 2, 2]
    with pytest.raises(ValueError, match="same history"):
        volume_convergence(wrong)
    wrong = deepcopy(reports)
    wrong[1]["field_evaluation"]["derivative_step"] = 1e-4
    with pytest.raises(ValueError, match="same evaluation controls"):
        volume_convergence(wrong)
    wrong = deepcopy(reports)
    for i, report in enumerate(wrong):
        report["field_evaluation"]["derivative_step"] = 1e-3 / (i + 1)
    with pytest.raises(ValueError, match="exactly one"):
        volume_convergence(wrong)
    wrong = deepcopy(reports)
    wrong[2]["volume"]["theta_deg"][0] = 31
    with pytest.raises(ValueError, match="same physical volume"):
        volume_convergence(wrong)
    wrong = deepcopy(reports)
    wrong[1]["volume"]["ampere_source_T_per_s_m"][0][0][0][0] *= 2
    with pytest.raises(ValueError, match="physical source current"):
        volume_convergence(wrong)


def test_volume_acceptance_combines_controls_without_rescaling_or_cancellation():
    """Separately acceptable controls can fail their combined budget."""
    vector = np.ones((3, 1, 2, 2))
    final = dict(
        completed=True,
        balance="instantaneous",
        checkpoint="same.npz",
        source_metadata={},
        samples=[0, 1],
        states=["reference", "response", "correction"],
        field_evaluation=dict(flux_order=48, derivative_step=1e-4),
        volume=dict(
            theta_deg=[45],
            phi_deg=[17],
            radii_m=[1.2],
            magnetic_rate_T_per_s=(10 * vector).tolist(),
            curl_E_T_per_s=(-10 * vector).tolist(),
            curl_B_rate_T_per_s_m=vector.tolist(),
            ampere_source_T_per_s_m=vector.tolist(),
            electric_field_V_m=vector.tolist(),
            div_B_rate_T_per_s_m=np.zeros_like(vector[0]).tolist(),
            parallel_electric_V_m=np.zeros_like(vector[0]).tolist(),
        ),
    )
    pilot = deepcopy(final)
    pilot["volume"]["magnetic_rate_T_per_s"] = vector.tolist()
    pilot["volume"]["curl_E_T_per_s"] = (-vector).tolist()
    paths = []
    for control, levels, field, sign in (
        ("flux_order", [16, 32, 48], "magnetic_rate_T_per_s", 1),
        ("derivative_step", [4e-4, 2e-4, 1e-4], "curl_E_T_per_s", -1),
    ):
        path = []
        for level, error in zip(levels, (9e-5, 3e-5, 0), strict=True):
            row = deepcopy(final)
            row["field_evaluation"][control] = level
            row["volume"][field] = (sign * (10 + error) * vector).tolist()
            path.append(row)
        paths.append(path)
    result = volume_acceptance(pilot, paths)
    faraday = result["equations"]["faraday"]
    assert result["states"] == ["reference", "response", "correction"]
    np.testing.assert_allclose(faraday["frozen_scale"], np.full((1, 3), np.sqrt(3)))
    assert faraday["maximum_residual_fraction"] == 0
    assert faraday["maximum_uncertainty_fraction"] == pytest.approx(1.2e-4)
    assert not faraday["all_measurements_pass"]
    assert all(c["equations"]["faraday"]["passes_this_control"] for c in result["refinements"])
    assert not result["full_model_accepted"]
    with pytest.raises(ValueError, match="distinct controls"):
        volume_acceptance(pilot, [paths[0], paths[0]])
    wrong = deepcopy(paths)
    for row in wrong[1]:
        row["field_evaluation"]["flux_order"] = 64
    with pytest.raises(ValueError, match="same final evaluation"):
        volume_acceptance(pilot, wrong)
    wrong = deepcopy(paths)
    wrong[1][-1]["volume"]["electric_field_V_m"][0][0][0][0] += 1e-6
    with pytest.raises(ValueError, match="same final evaluation"):
        volume_acceptance(pilot, wrong)
    wrong_pilot = deepcopy(pilot)
    wrong_pilot["samples"] = [1, 2]
    with pytest.raises(ValueError, match="same history"):
        volume_acceptance(wrong_pilot, paths)


def test_magnetic_refinement_keeps_source_and_both_total_scales():
    """A common error must not disappear by subtracting the totals."""
    source = np.ones((3, 1, 2, 2))
    metadata = dict(checkpoint="same.npz", source_metadata={}, samples=[0, 1], states=["a", "b"])
    geometry = dict(theta_deg=[45], phi_deg=[17], radii_m=[1.3])
    pilot = dict(
        **metadata,
        volume=dict(
            **geometry,
            ampere_source_T_per_s_m=source.tolist(),
            magnetic_rate_T_per_s=source.tolist(),
            curl_B_rate_T_per_s_m=(2 * source).tolist(),
        ),
    )
    reports = []
    for error in (0.01, 0.001, 0.0001):
        reports.append(
            dict(
                **metadata,
                completed=True,
                balance="instantaneous",
                field_evaluation={},
                magnetic_only=dict(
                    theta_deg=[45],
                    phi_deg=[17],
                    radius_m=[1.3],
                    field_T_per_s=(10 * source[:, :, None]).tolist(),
                    curl_T_per_s_m=((1 + error) * source[:, :, None]).tolist(),
                    source_T_per_s_m=source[:, :, None].tolist(),
                    divergence_T_per_s_m=np.zeros((1, 1, 2, 2)).tolist(),
                ),
            )
        )
    result = magnetic_convergence(pilot, reports)
    for level, expected in zip(result["levels"], (0.01, 0.001, 0.0001), strict=True):
        np.testing.assert_allclose(level["ampere_fraction"], [[expected, expected]])
    wrong = deepcopy(reports)
    wrong[1]["magnetic_only"]["source_T_per_s_m"] = (2 * source[:, :, None]).tolist()
    with pytest.raises(ValueError, match="source-current"):
        magnetic_convergence(pilot, wrong)
    wrong = deepcopy(reports)
    wrong[1]["checkpoint"] = "another.npz"
    with pytest.raises(ValueError, match="same dynamic history"):
        magnetic_convergence(pilot, wrong)


def test_dynamic_comparison_checks_rates_and_refitted_inputs(tmp_path):
    """Compare complete time histories, not their steady endpoints."""
    times = np.array([0, 0.5, 1.0])
    samples = [
        dict(history_index=i, time_seconds=float(t), input_interval_index=0, rate_side=side)
        for i, (t, side) in enumerate(zip(times, ("right", "interior", "left"), strict=True))
    ]
    reports, checkpoints = [], []
    for degree in (1, 2, 3):
        state = np.exp(-times[None, :, None] * np.array([1, 2]))
        rate = -state * np.array([1, 2])
        data = dict(times=times)
        data.update({"input/time_seconds": np.array([0, 1]), "input/values": np.ones(2)})
        for name, value in (
            ("reference", state[..., 0]),
            ("response", state[..., 1]),
            ("reference_rate", rate[..., 0]),
            ("response_rate", rate[..., 1]),
            ("A0", np.array([[-1.0]])),
            ("A1", np.array([[-2.0]])),
            ("forcing", np.zeros((1, 2))),
        ):
            data[f"{degree}/{name}"] = value
        path = tmp_path / f"D{degree}.npz"
        np.savez(path, **data)
        checkpoints.append(data)
        reports.append(
            dict(
                checkpoint=str(path),
                completed=True,
                balance="instantaneous",
                samples=samples,
                source_metadata=dict(
                    native={},
                    input_degree=1,
                    input_order=1,
                    sheet_conductance_S={},
                    initialization="own-equilibrium",
                    current_degree=1,
                    longitude_order=1,
                    settings=dict(inner_degree=degree),
                ),
                endpoint_normals=dict(
                    indices=[0],
                    theta_deg=[[30], [40]],
                    phi_deg=[17],
                    radii_m=[[1], [2]],
                    closed=[False],
                    normal_magnetic=np.broadcast_to(rate, (2, 1, 3, 2)).tolist(),
                    boundary_electric=np.full((2, 3, 1, 3, 2), 1 + 10.0**-degree).tolist(),
                ),
            )
        )
    result = dynamic_convergence(reports)
    for level in result["levels"]:
        np.testing.assert_array_equal(level["saved_ode_rate_residual_fraction"], 0)
    assert np.max(result["levels"][2]["electric_change_fraction"]) == pytest.approx(0.009 / 1.1)
    checkpoints[1]["input/values"][0] = 2
    np.savez(reports[1]["checkpoint"], **checkpoints[1])
    with pytest.raises(ValueError, match="must not refit"):
        dynamic_convergence(reports)


def test_boundary_flux_scales_preserve_short_time_and_steady_defects():
    """An O(t) electric defect must survive an O(t²) magnetic change."""
    times = np.array([0.0, 1e-6, 1.0])
    rates = np.ones((2, 1, 3, 2)) * np.array([2.0, 4.0])
    geometry = dict(
        indices=[7],
        theta_deg=[[40], [140]],
        phi_deg=[17],
        radii_m=[[1], [1]],
        half_width_degrees=0.5,
        axes=["endpoint", "ribbon", "sample", "total_state"],
    )
    pilot = dict(
        completed=True,
        checkpoint="same.npz",
        source_metadata={},
        states=["reference", "response", "correction"],
        field_evaluation={},
        balance="instantaneous",
        samples=[{}] * 3,
        endpoint_loops=dict(
            **geometry,
            units="Wb/s",
            checks=[
                dict(
                    quadrature_order=q,
                    magnetic_flux=rates.tolist(),
                    electric_circulation=(-rates).tolist(),
                )
                for q in (8, 16, 32)
            ],
        ),
    )
    replay = deepcopy(pilot)
    replay.update(balance="time-integrated", samples=[dict(offset_seconds=t) for t in times])
    replay["endpoint_loops"]["units"] = "Wb"
    flux = rates * times[None, None, :, None] ** 2
    circulation = -flux + 0.01 * times[None, None, :, None]
    for check in replay["endpoint_loops"]["checks"]:
        check.update(magnetic_flux=flux.tolist(), electric_circulation=circulation.tolist())
    result = boundary_patch_convergence([pilot, replay])["results"][-1]
    assert result["maximum_residual_fraction"] == pytest.approx(0.005)
    assert result["maximum_quadrature_change_fraction"] == 0
    assert np.asarray(result["residual"])[0, 0, 1, 0] == pytest.approx(1e-8)
    replay["endpoint_loops"]["checks"][0]["electric_circulation"][0][0][0][0] = 1
    with pytest.raises(ValueError, match="zero-duration"):
        boundary_patch_convergence([pilot, replay])
