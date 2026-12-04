"""Combine independent source and ribbon increments on the closed line.

This is a finite-offset diagnostic, not limiting-interface or full-model
acceptance. Keep the original frozen sheet scales and add uncertainty
from the separate magnetic contributions before their cancellation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Compare the same dynamic totals with independent controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tangential", action="store_true", help="Check both E_theta and E_phi.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path("docs/validation")
    output = args.output or root / "mage_separator_split_budget_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [root / f"mage_separator_current_ribbons_F{q}_2026-10-11.json" for q in (64, 96, 128)]
    reports = [json.loads(p.read_text()) for p in paths]
    final = reports[-1]
    intermediate_path = root / "mage_separator_current_ribbons_F128_Q10_2026-10-11.json"
    intermediate = json.loads(intermediate_path.read_text())
    for report in (*reports, intermediate):
        assert report["completed"]
        for key in (
            "samples",
            "states",
            "axes",
            "surface_order",
            "image_order",
            "image_degree",
            "theta_intervals",
            "flux_labels",
            "phi_deg",
            "theta_deg",
            "sources",
            "transported_V_m",
            "required_V_m",
            "potential_inductive_V_m",
        ):
            assert report[key] == final[key], key
    assert final["states"] == ["reference", "response"]
    assert final["phi_deg"] == [0, 15]
    assert [r["flux_order"] for r in reports] == [64, 96, 128]
    assert [c["ribbon_order"] for c in final["checks"]] == [8, 12, 16]
    assert intermediate["flux_order"] == 128
    assert [c["ribbon_order"] for c in intermediate["checks"]] == [10]

    def field_states(values):
        values = np.asarray(values)[slice(1, 3) if args.tangential else 2]
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    current_checks = [final["checks"][0], intermediate["checks"][0], *final["checks"][1:]]
    current_levels = np.stack([field_states(c["current_inductive_V_m"]) for c in current_checks])
    source_levels = np.stack(
        [
            field_states(
                next(c for c in report["checks"] if c["ribbon_order"] == 16)[
                    "current_inductive_V_m"
                ]
            )
            for report in reports
        ]
    )
    np.testing.assert_array_equal(current_levels[-1], source_levels[-1])
    current_increment = np.diff(current_levels, axis=0)
    coarse_current_increment = np.diff(current_levels[[0, 2, 3]], axis=0)
    source_increment = np.diff(source_levels, axis=0)
    potential_paths = [
        root / "mage_lifted_separator_potential_Q12_2026-10-11.json",
        *(root / f"mage_lifted_separator_offset001_Q{q}_2026-10-11.json" for q in (16, 20)),
        root / "mage_lifted_separator_potential_Q24_2026-10-11.json",
    ]
    potentials = [json.loads(p.read_text()) for p in potential_paths]
    for report in potentials:
        assert report["completed"] and report["samples"] == final["samples"]
        archived = {s["path"]: s["sha256"] for s in report["sources"]}
        for item in final["sources"]:
            if "/src/" in item["path"] and item["path"] in archived:
                assert item["sha256"] == archived[item["path"]], item["path"]
    potential_levels = np.stack(
        [
            field_states(
                np.asarray(
                    report["ribbon_potential"]["inductive_V_m"]
                    if "ribbon_potential" in report
                    else report["mapped_electric"]["potential_inductive_V_m"]
                )[:, -2:]
            )
            for report in potentials
        ]
    )
    np.testing.assert_array_equal(
        potential_levels[-2], field_states(final["potential_inductive_V_m"])
    )
    potential_increment = np.diff(potential_levels, axis=0)
    uncertainties = np.stack(
        [
            abs(increment).max(axis=0)
            for increment in (current_increment[-2:], source_increment, potential_increment[-2:])
        ]
    )
    uncertainty = uncertainties.sum(axis=0)
    # Replace only the replayed potential contribution, not the state
    # or any fitted residual. Form both totals before their correction.
    refined_potential = np.asarray(potentials[-1]["ribbon_potential"]["inductive_V_m"])[:, -2:]
    full_residual = (
        np.asarray(final["transported_V_m"])
        + refined_potential
        + final["checks"][-1]["current_inductive_V_m"]
        - final["required_V_m"]
    )
    residual = field_states(full_residual)
    pilot_path = root / "mage_observables_prepared_2026-10-07.json"
    pilot = json.loads(pilot_path.read_text())
    row = [r for r in pilot["checks"] if r["half_width_degrees"] == 2][-1]
    assert pilot["fields"][3] == "E_phi"
    assert pilot["fields"][2] == "E_theta"
    with np.load(pilot_path.with_suffix(".npz")) as saved:
        scale = saved["2.0/phase_scale"][slice(2, 4) if args.tangential else 3, 1]
        scale = scale[..., [row["phases"].index(m) for m in (6, -6)], :]
    assert scale.shape == ((2, 2, 3) if args.tangential else (2, 3)) and np.all(scale > 0)
    passed = (abs(residual) + uncertainty <= 0.001 * scale[..., None, :]) & (
        uncertainty <= 0.0001 * scale[..., None, :]
    )
    coarse_uncertainty = abs(coarse_current_increment).max(axis=0) + uncertainties[1:].sum(axis=0)
    coarse_passed = (abs(residual) + coarse_uncertainty <= 0.001 * scale[..., None, :]) & (
        coarse_uncertainty <= 0.0001 * scale[..., None, :]
    )
    theta = np.deg2rad(final["theta_deg"][1])[:, None, None]
    h_r, h_theta = 2 * np.cos(theta), np.sin(theta)
    norm = np.hypot(h_r, h_theta)
    # The sheet law and ribbon reconstruction both impose ideality.
    # Checking it catches component/assembly mistakes; it is not an
    # independent third endpoint equation. E_theta fixes E_r away from
    # grazing, so the two surface components give the full vector here.
    ideality = {}
    for name, value in (
        ("required", final["required_V_m"]),
        ("transported", final["transported_V_m"]),
        ("potential_induction", refined_potential),
        ("current_induction", final["checks"][-1]["current_inductive_V_m"]),
        ("residual", full_residual),
    ):
        value = np.asarray(value)
        ideality[name] = float(np.max(abs((h_r * value[0] + h_theta * value[1]) / norm)))
    result = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=final["samples"],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        fields=["E_theta", "E_phi"] if args.tangential else ["E_phi"],
        axes=(["component"] if args.tangential else []) + ["phase", "sample", "state"],
        source_orders=[64, 96, 128],
        current_ribbon_orders=[c["ribbon_order"] for c in current_checks],
        uncertainty_current_ribbon_orders=[10, 12, 16],
        coarse_current_comparison=dict(
            orders=[8, 12, 16],
            uncertainty_V_m=coarse_uncertainty.tolist(),
            scoped_control_passed=coarse_passed.tolist(),
            all_scoped_measurements_pass=bool(coarse_passed.all()),
        ),
        potential_ribbon_orders=[12, 16, 20, 24],
        uncertainty_potential_ribbon_orders=[16, 20, 24],
        refined_potential_V_m=field_states(refined_potential).tolist(),
        potential_replay_V_m=(potential_levels[-1] - potential_levels[-2]).tolist(),
        frozen_sheet_scale_V_m=scale.tolist(),
        residual_V_m=residual.tolist(),
        current_ribbon_increments_V_m=current_increment.tolist(),
        current_source_increments_V_m=source_increment.tolist(),
        potential_ribbon_increments_V_m=potential_increment.tolist(),
        uncertainty_V_m=uncertainty.tolist(),
        scoped_control_passed=passed.tolist(),
        all_scoped_measurements_pass=bool(passed.all()),
        maximum_uncertainty_fraction=float((uncertainty / scale[..., None, :]).max()),
        maximum_residual_plus_uncertainty_fraction=float(
            ((abs(residual) + uncertainty) / scale[..., None, :]).max()
        ),
        maximum_residual_longitude_amplitude_V_m=np.linalg.norm(residual, axis=-3)
        .max(axis=-2)
        .tolist(),
        maximum_ideal_direction_component_V_m=ideality,
        qualifications=[
            "Only this fixed-offset closed line is checked, not cap endpoints or the separator limit.",
            "The source/field kernels and saved trajectory are unchanged; potential/current quadratures differ deliberately.",
            "Sheet-rule spot checks remain separate, not uniform ribbon error bounds.",
            "Potential truncation, current images and independent state refinement at these probes remain unqualified.",
            "Both component errors are added before assessing the small cancelling residual.",
            "The additional intermediate ribbon rule retains the original 8/12/16 comparison and leaves the finest evaluator unchanged.",
        ],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                *paths,
                intermediate_path,
                *potential_paths,
                pilot_path,
                pilot_path.with_suffix(".npz"),
                Path(__file__),
            )
        ],
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("Scoped control pass:", result["all_scoped_measurements_pass"])
    print("Maximum uncertainty/scale:", result["maximum_uncertainty_fraction"])
    print(
        "Maximum residual+uncertainty/scale:", result["maximum_residual_plus_uncertainty_fraction"]
    )
    print("Residual amplitudes:", result["maximum_residual_longitude_amplitude_V_m"])


if __name__ == "__main__":
    main()
