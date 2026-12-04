"""Compare magnetic reconstruction and re-solved dynamic MAGE histories.

Consume signed physical measurements from check_mage_gap_history. Freeze
each probe/load scale before taking refinement differences. Keep the two
total solutions separate, including all times and both sides of input
knots. A converged evaluator is not a converged evolution, and neither
alone establishes the full validation contract.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_endpoint_acceptance import field_evaluation_settings
from scripts.tools.check_mage_footprints import history_samples


def volume_convergence(reports, *, pilot=None):
    """Check full volume Faraday on one unchanged dynamic history.

    Each path changes one evaluation control, not the state or forcing.
    Keep Ampere, divergence and ideality alongside Faraday; report each
    total, point and rate side. Scales are frozen from the pilot (by
    default the first report). The correction uses the larger total
    scale, never recomputed to dilute a weak or short-time discrepancy.
    The result qualifies only this path and these probes, not the model.
    """
    if len(reports) < 3:
        raise ValueError("Use at least three levels of one evaluation control.")
    first = reports[0]
    pilot = first if pilot is None else pilot
    if first["states"] != ["reference", "response", "correction"]:
        raise ValueError("Retain the declared reference, response and correction order.")
    configurations = [field_evaluation_settings(report) for report in reports]
    if any(config.keys() != configurations[0].keys() for config in configurations):
        raise ValueError("Declare the same evaluation controls at every level.")
    varied = [
        key
        for key in configurations[0]
        if any(config[key] != configurations[0][key] for config in configurations[1:])
    ]
    if len(varied) != 1:
        raise ValueError("Refine exactly one evaluation control per comparison.")
    control = varied[0]
    levels = np.asarray([config[control] for config in configurations], dtype=float)
    decreasing = control == "derivative_step" or control.endswith("tolerance")
    if not np.all(np.diff(levels) < 0 if decreasing else np.diff(levels) > 0):
        raise ValueError("Increase orders/degrees or decrease steps/tolerances.")
    measurements = []
    fields = []
    for report in [pilot, *reports]:
        if not report["completed"] or report["balance"] != "instantaneous":
            raise ValueError("Use completed instantaneous volume audits.")
        if any(
            report[key] != first[key]
            for key in ("checkpoint", "source_metadata", "samples", "states")
        ):
            raise ValueError("Keep the same history, loads, samples and rate sides.")
        row = report["volume"]
        if any(row[key] != first["volume"][key] for key in ("theta_deg", "phi_deg", "radii_m")):
            raise ValueError("Keep the same physical volume probes.")
        rate, curl_E, curl_B, source, E = (
            np.asarray(row[key], dtype=float)
            for key in (
                "magnetic_rate_T_per_s",
                "curl_E_T_per_s",
                "curl_B_rate_T_per_s_m",
                "ampere_source_T_per_s_m",
                "electric_field_V_m",
            )
        )
        expected = (3, len(row["radii_m"]), len(report["samples"]), 2)
        if any(
            value.shape != expected or not np.isfinite(value).all()
            for value in (rate, curl_E, curl_B, source, E)
        ):
            raise ValueError("Retain finite vectors at every probe, sample and both totals.")
        if not np.array_equal(source, first["volume"]["ampere_source_T_per_s_m"]):
            raise ValueError("Field refinement must not change the physical source current.")
        divergence = np.asarray(row["div_B_rate_T_per_s_m"])
        parallel = np.asarray(row["parallel_electric_V_m"])
        if any(
            value.shape != expected[1:] or not np.isfinite(value).all()
            for value in (divergence, parallel)
        ):
            raise ValueError("Retain finite scalar defects at every probe, sample and total.")
        rate, curl_E, curl_B, source, E, divergence, parallel = (
            np.concatenate((value, value[..., 1:] - value[..., :1]), axis=-1)
            for value in (rate, curl_E, curl_B, source, E, divergence, parallel)
        )
        # Every equation has explicit physical sides. Vector component
        # norms precede time maxima; no averaging over probes or loads.
        measurements.append(
            dict(
                faraday=np.stack((rate, curl_E)),
                ampere=np.stack((curl_B, -source)),
                divergence=np.stack((divergence[None], np.zeros_like(divergence[None]))),
                ideality=np.stack((parallel[None], np.zeros_like(parallel[None]))),
            )
        )
        fields.append((rate, E))
    initial, initial_fields = measurements.pop(0), fields.pop(0)
    scale = {
        name: np.linalg.norm(initial[name][..., :2], axis=1).max(axis=(0, 2))
        for name in ("faraday", "ampere")
    }
    magnetic_scale, electric_scale = (
        np.linalg.norm(value[..., :2], axis=0).max(axis=1) for value in initial_fields
    )
    scale["divergence"] = magnetic_scale / np.asarray(first["volume"]["radii_m"])[:, None]
    scale["ideality"] = electric_scale
    scale = {
        name: np.concatenate((value, value.max(axis=-1, keepdims=True)), axis=-1)
        for name, value in scale.items()
    }
    magnetic_scale, electric_scale = (
        np.concatenate((value, value.max(axis=-1, keepdims=True)), axis=-1)
        for value in (magnetic_scale, electric_scale)
    )
    if any(np.any(value <= 0) for value in scale.values()):
        raise ValueError("Zero physical channels need an explicit absolute budget, not a floor.")
    equations = {}
    units = dict(faraday="T/s", ampere="T/s/m", divergence="T/s/m", ideality="V/m")
    for name in scale:
        terms = np.stack([level[name] for level in measurements])
        residual = np.linalg.norm(terms.sum(axis=1), axis=1)
        increments = np.linalg.norm(np.diff(terms, axis=0), axis=2)
        # Each physical side retains its own larger final increment;
        # their maxima need not occur at the same refinement level.
        uncertainty = increments[-2:].max(axis=0).sum(axis=0)
        denominator = scale[name][:, None, :]
        equations[name] = dict(
            units=units[name],
            scale_axes=["probe", "state"],
            frozen_scale=scale[name].tolist(),
            residual_fraction=(residual / denominator).tolist(),
            increment_axes=["refinement_step", "physical_side", "probe", "sample", "state"],
            physical_side_increment_fraction=(increments / denominator).tolist(),
            estimated_uncertainty_fraction=(uncertainty / denominator).tolist(),
            maximum_residual_fraction=float((residual[-1] / denominator).max()),
            maximum_uncertainty_fraction=float((uncertainty / denominator).max()),
            passes_this_control=bool(
                np.all(
                    (residual[-1] + uncertainty <= 0.001 * denominator)
                    & (uncertainty <= 0.0001 * denominator)
                )
            ),
        )
    return dict(
        comparison_kind="fixed_history_diagnostic",
        scope="Fixed-history volume probes and this evaluation control only; not full model acceptance or convergence of the state space.",
        full_model_accepted=False,
        control=control,
        levels=levels.tolist(),
        samples=first["samples"],
        states=["reference", "response", "correction"],
        axes=["probe", "sample", "state"],
        theta_deg=first["volume"]["theta_deg"],
        phi_deg=first["volume"]["phi_deg"],
        radii_m=first["volume"]["radii_m"],
        equations=equations,
        observable_changes=dict(
            axes=["refinement_step", "probe", "state"],
            magnetic_rate_fraction=(
                np.linalg.norm(np.diff([value[0] for value in fields], axis=0), axis=1)
                / magnetic_scale[None, :, None, :]
            )
            .max(axis=2)
            .tolist(),
            electric_fraction=(
                np.linalg.norm(np.diff([value[1] for value in fields], axis=0), axis=1)
                / electric_scale[None, :, None, :]
            )
            .max(axis=2)
            .tolist(),
        ),
    )


def volume_acceptance(pilot, refinements):
    """Combine diagnostic uncertainties at one common evaluation.

    Each path qualifies one control with at least three levels. Preserve
    the pilot's physical scales and all rate sides, and reject mixing
    final evaluators or counting a control twice. Missing controls
    remain unqualified: this is not the reconstruction/release gate.
    """
    if not refinements or any(len(path) < 3 for path in refinements):
        raise ValueError("Supply at least three levels for each independent refinement.")
    final = refinements[0][-1]
    comparisons, controls = [], []
    for path in refinements:
        comparison = volume_convergence(path, pilot=pilot)
        if comparison["control"] in controls:
            raise ValueError("Refine distinct controls; do not count an uncertainty twice.")
        if (
            field_evaluation_settings(path[-1]) != field_evaluation_settings(final)
            or path[-1]["volume"] != final["volume"]
        ):
            raise ValueError("Independent refinements must share the same final evaluation.")
        comparisons.append(comparison)
        controls.append(comparison["control"])
    equations = {}
    for name, first in comparisons[0]["equations"].items():
        residual = np.asarray(first["residual_fraction"][-1])
        uncertainty = sum(
            np.asarray(result["equations"][name]["estimated_uncertainty_fraction"])
            for result in comparisons
        )
        passed = (residual + uncertainty <= 0.001) & (uncertainty <= 0.0001)
        equations[name] = dict(
            units=first["units"],
            scale_axes=first["scale_axes"],
            frozen_scale=first["frozen_scale"],
            final_residual_fraction=residual.tolist(),
            combined_uncertainty_fraction=uncertainty.tolist(),
            passed=passed.tolist(),
            all_measurements_pass=bool(passed.all()),
            maximum_residual_fraction=float(residual.max()),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
        )
    return dict(
        comparison_kind="fixed_history_diagnostic",
        scope="Fixed volume probes, history and listed controls only; missing controls, boundary/interface laws and state-space convergence remain unqualified.",
        full_model_accepted=False,
        states=comparisons[0]["states"],
        axes=comparisons[0]["axes"],
        samples=final["samples"],
        theta_deg=final["volume"]["theta_deg"],
        phi_deg=final["volume"]["phi_deg"],
        radii_m=final["volume"]["radii_m"],
        final_evaluation=field_evaluation_settings(final),
        refinements=comparisons,
        equations=equations,
    )


def magnetic_convergence(pilot, reports):
    """Differentiate physical Bdot and compare with the same mu0*jdot.

    Both reconstructions use the identical current coefficients. The
    source is unprojected and independent of magnetic evaluation; do
    not replace it with the measured curl or its harmonic projection.
    """
    volume = pilot["volume"]
    source = np.asarray(volume["ampere_source_T_per_s_m"])
    magnetic = np.asarray(volume["magnetic_rate_T_per_s"])
    current_scale = np.linalg.norm(source, axis=0).max(axis=1)
    field_scale = np.linalg.norm(magnetic, axis=0).max(axis=1)
    if np.any(current_scale == 0) or np.any(field_scale == 0):
        raise ValueError("Zero channels need an explicit absolute scale.")
    levels, previous = [], None
    for report in reports:
        if not report["completed"] or report["balance"] != "instantaneous":
            raise ValueError("Use completed instantaneous magnetic audits.")
        for key in ("checkpoint", "source_metadata", "samples", "states"):
            if report[key] != pilot[key]:
                raise ValueError("Magnetic refinement must keep the same dynamic history.")
        row = report["magnetic_only"]
        for key in ("theta_deg", "phi_deg"):
            if row[key] != volume[key]:
                raise ValueError("Keep the fixed physical probes.")
        if row["radius_m"] != volume["radii_m"]:
            raise ValueError("Keep the fixed physical radii.")
        fields = np.asarray(row["field_T_per_s"]).sum(axis=2)
        curl = np.asarray(row["curl_T_per_s_m"]).sum(axis=2)
        divergence = np.asarray(row["divergence_T_per_s_m"]).sum(axis=1)
        measured_source = np.asarray(row["source_T_per_s_m"]).sum(axis=2)
        if fields.shape != magnetic.shape or not np.isfinite(fields).all():
            raise ValueError("Retain all components, probes, times and both totals.")
        source_error = np.linalg.norm(measured_source - source, axis=0)
        if np.any(source_error > 1e-12 * current_scale[:, None]):
            raise ValueError("The two source-current evaluations must agree.")
        evaluation = report["field_evaluation"]
        level = dict(
            evaluation=evaluation,
            ampere_fraction=(np.linalg.norm(curl - source, axis=0) / current_scale[:, None])
            .max(axis=1)
            .tolist(),
            divergence_fraction=(abs(divergence) / current_scale[:, None]).max(axis=1).tolist(),
            magnetic_change_fraction=None,
            ampere_change_fraction=None,
        )
        if previous is not None:
            level["magnetic_change_fraction"] = (
                (np.linalg.norm(fields - previous[0], axis=0) / field_scale[:, None])
                .max(axis=1)
                .tolist()
            )
            level["ampere_change_fraction"] = (
                (np.linalg.norm(curl - previous[1], axis=0) / current_scale[:, None])
                .max(axis=1)
                .tolist()
            )
        levels.append(level)
        previous = fields, curl
    return dict(
        comparison_kind="fixed_history_diagnostic",
        meaning="Fixed-history evaluation convergence, not re-solved evolution or full Faraday.",
        states=["reference", "response"],
        sample_count=len(pilot["samples"]),
        theta_deg=volume["theta_deg"],
        phi_deg=volume["phi_deg"],
        radii_m=volume["radii_m"],
        source_scale_T_s_m=current_scale.tolist(),
        field_scale_T_s=field_scale.tolist(),
        harmonic_ampere_fraction=(
            np.linalg.norm(np.asarray(volume["curl_B_rate_T_per_s_m"]) - source, axis=0)
            / current_scale[:, None]
        )
        .max(axis=1)
        .tolist(),
        levels=levels,
    )


def dynamic_convergence(reports):
    """Compare E and Brdot after re-solving each state space."""
    first = reports[0]
    baseline = first["endpoint_normals"]
    physical = (
        "native",
        "input_degree",
        "input_order",
        "sheet_conductance_S",
        "initialization",
        "current_degree",
        "longitude_order",
    )
    values = []
    for report in reports:
        if not report["completed"] or report["balance"] != "instantaneous":
            raise ValueError("Use completed instantaneous endpoint audits.")
        if report["samples"] != first["samples"] or any(
            report["source_metadata"][key] != first["source_metadata"][key] for key in physical
        ):
            raise ValueError("Keep the physical inputs, loads, initialization and samples.")
        row = report["endpoint_normals"]
        for key in ("indices", "theta_deg", "phi_deg", "radii_m", "closed"):
            if row[key] != baseline[key]:
                raise ValueError("Compare the same physical endpoints.")
        values.append((np.asarray(row["boundary_electric"]), np.asarray(row["normal_magnetic"])))
    electric_scale = np.linalg.norm(values[0][0], axis=1).max(axis=2)
    change_scale = np.linalg.norm(values[0][0] - values[0][0][..., :1, :], axis=1).max(axis=2)
    rate_scale = abs(values[0][1]).max(axis=2)
    if np.any(electric_scale == 0) or np.any(rate_scale == 0):
        raise ValueError("Zero channels need an explicit absolute scale.")
    levels, input_arrays = [], None
    for i, (report, (electric, rate)) in enumerate(zip(reports, values, strict=True)):
        level = dict(
            checkpoint=report["checkpoint"],
            degree=report["source_metadata"]["settings"]["inner_degree"],
            electric_change_fraction=None,
            electric_transient_change_fraction=None,
            normal_rate_change_fraction=None,
        )
        if i:
            level["electric_change_fraction"] = (
                (np.linalg.norm(electric - values[i - 1][0], axis=1) / electric_scale[:, :, None])
                .max(axis=2)
                .tolist()
            )
            level["normal_rate_change_fraction"] = (
                (abs(rate - values[i - 1][1]) / rate_scale[:, :, None]).max(axis=2).tolist()
            )
            change = electric - electric[..., :1, :]
            previous = values[i - 1][0] - values[i - 1][0][..., :1, :]
            numerator = np.linalg.norm(change - previous, axis=1).max(axis=2)
            # A constant channel has no relative transient scale.
            # Keep its dimensional difference instead of a floor.
            level["electric_transient_change_V_m"] = numerator.tolist()
            if np.all(change_scale > 0):
                level["electric_transient_change_fraction"] = (numerator / change_scale).tolist()
        # Check saved physical rates against A*x+f at EVERY rate side.
        # This does not establish temporal convergence by itself.
        with np.load(report["checkpoint"]) as saved:
            inputs = {name: saved[name] for name in saved.files if name.startswith("input/")}
            if input_arrays is None:
                input_arrays = inputs
            elif inputs.keys() != input_arrays.keys() or any(
                not np.array_equal(value, input_arrays[name]) for name, value in inputs.items()
            ):
                raise ValueError("A refinement must not refit the prescribed inputs.")
            key = str(level["degree"]) + "/"
            samples, states, rates = history_samples(saved, key)
            if samples != report["samples"]:
                raise ValueError("The report must include the complete saved history.")
            intervals = [sample["input_interval_index"] for sample in samples]
            forcing = saved[key + "forcing"][:, intervals]
            residual = np.stack(
                [
                    saved[key + f"A{load}"] @ states[..., load] + forcing - rates[..., load]
                    for load in range(2)
                ],
                axis=-1,
            )
            scale = np.linalg.norm(rates, axis=0).max(axis=0)
            level["saved_ode_rate_residual_fraction"] = (
                (np.linalg.norm(residual, axis=0) / scale).max(axis=0).tolist()
            )
        levels.append(level)
    return dict(
        meaning="Nested closed-state re-solves; cap/current/upper spaces remain fixed. Not every model-resolution direction.",
        sample_count=len(first["samples"]),
        states=["reference", "response"],
        electric_scale_V_m=electric_scale.tolist(),
        electric_transient_scale_V_m=change_scale.tolist(),
        normal_rate_scale_T_s=rate_scale.tolist(),
        levels=levels,
    )


def boundary_patch_convergence(reports):
    """Compare physical flux and circulation, with fixed local scales.

    The first report is an instantaneous history. Its coarsest patch
    quadrature freezes a peak rate for each endpoint and total. For a
    time-integrated replay the corresponding flux scale is duration
    times that rate, not the possibly vanishing instantaneous change.
    Zero-duration integrals are checked exactly. Retain the dimensional
    residual too; normalization must not remove a steady-state defect.
    This qualifies neither the field cutoff nor all boundary equations.
    """
    pilot = reports[0]
    if pilot["balance"] != "instantaneous":
        raise ValueError("Freeze patch scales from an instantaneous history.")
    geometry = pilot["endpoint_loops"]
    first = geometry["checks"][0]
    source = np.asarray([first[k] for k in ("magnetic_flux", "electric_circulation")])
    scale = abs(source).max(axis=(0, 3))
    if np.any(scale <= 0):
        raise ValueError("A zero physical scale needs an explicit absolute budget.")
    results = []
    for report in reports:
        if not report["completed"] or any(
            report[k] != pilot[k] for k in ("checkpoint", "source_metadata", "states")
        ):
            raise ValueError("Keep the same completed model history and both totals.")
        row = report["endpoint_loops"]
        for key in ("indices", "theta_deg", "phi_deg", "radii_m", "half_width_degrees", "axes"):
            if row[key] != geometry[key]:
                raise ValueError("Refine the same physical boundary patches.")
        terms = np.asarray(
            [
                [check[k] for k in ("magnetic_flux", "electric_circulation")]
                for check in row["checks"]
            ]
        )
        orders = [check["quadrature_order"] for check in row["checks"]]
        if np.any(np.diff(orders) <= 0) or not np.isfinite(terms).all():
            raise ValueError("Use finite physical terms at increasing quadrature orders.")
        if report["balance"] == "time-integrated":
            if row["units"] != "Wb":
                raise ValueError("Integrated boundary flux must be in Wb.")
            durations = np.array([s["offset_seconds"] for s in report["samples"]])
            if (
                durations[0] != 0
                or np.any(np.diff(durations) <= 0)
                or np.any(terms[..., 0, :] != 0)
            ):
                raise ValueError("The zero-duration flux and circulation must both be zero.")
            active = slice(1, None)
            denominator = scale[:, :, None] * durations[None, None, 1:, None]
        elif report["balance"] == "instantaneous":
            if row["units"] != "Wb/s":
                raise ValueError("Instantaneous boundary flux must be in Wb/s.")
            active = slice(None)
            denominator = scale[:, :, None]
        else:
            raise ValueError("Use instantaneous rates or time-integrated changes.")
        residual = terms[-1].sum(axis=0)
        result = dict(
            balance=report["balance"],
            units=row["units"],
            samples=report["samples"],
            field_evaluation=report["field_evaluation"],
            quadrature_orders=orders,
            residual=residual.tolist(),
            maximum_residual_fraction=float((abs(residual[..., active, :]) / denominator).max()),
            maximum_quadrature_change_fraction=None,
        )
        if len(orders) >= 3:
            uncertainty = abs(np.diff(terms, axis=0)).max(axis=0).sum(axis=0)
            result["quadrature_change"] = uncertainty.tolist()
            result["maximum_quadrature_change_fraction"] = float(
                (uncertainty[..., active, :] / denominator).max()
            )
        results.append(result)
    return dict(
        meaning="Fixed finite-area flux/circulation check, not pointwise or full model acceptance.",
        scale_Wb_s=scale.tolist(),
        indices=geometry["indices"],
        half_width_degrees=geometry["half_width_degrees"],
        states=["reference", "response"],
        results=results,
    )


def main():
    """Save signed-measurement comparisons and their source hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, nargs="?")
    parser.add_argument("--magnetic", type=Path, nargs="+")
    parser.add_argument("--dynamic", type=Path, nargs="+")
    parser.add_argument("--boundary-patches", type=Path, nargs="+")
    parser.add_argument(
        "--volume", type=Path, nargs="+", help="One volume control, at least three levels."
    )
    parser.add_argument(
        "--volume-refinement",
        type=Path,
        nargs="+",
        action="append",
        help="Repeat for independent controls ending at the same evaluation; requires a pilot.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (
        args.magnetic
        or args.dynamic
        or args.boundary_patches
        or args.volume
        or args.volume_refinement
    ):
        parser.error("Supply at least one family of convergence reports.")
    if bool(args.pilot) != bool(args.magnetic or args.volume_refinement):
        parser.error("Magnetic and combined volume comparisons require a pilot report.")
    report, paths = dict(full_model_accepted=False), []
    if args.volume:
        report["volume"] = volume_convergence(
            [json.loads(path.read_text()) for path in args.volume]
        )
        paths += args.volume
    if args.volume_refinement:
        report["volume_acceptance"] = volume_acceptance(
            json.loads(args.pilot.read_text()),
            [[json.loads(path.read_text()) for path in group] for group in args.volume_refinement],
        )
        paths += [args.pilot, *[p for group in args.volume_refinement for p in group]]
    if args.magnetic:
        report["magnetic"] = magnetic_convergence(
            json.loads(args.pilot.read_text()),
            [json.loads(path.read_text()) for path in args.magnetic],
        )
        paths += [args.pilot, *args.magnetic]
    if args.dynamic:
        report["dynamic"] = dynamic_convergence(
            [json.loads(path.read_text()) for path in args.dynamic]
        )
        paths += args.dynamic
    if args.boundary_patches:
        report["boundary_patches"] = boundary_patch_convergence(
            [json.loads(path.read_text()) for path in args.boundary_patches]
        )
        paths += args.boundary_patches
    report["sources"] = [
        dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for path in dict.fromkeys(paths)
    ]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, equation in report.get("volume", {}).get("equations", {}).items():
        print(
            name,
            equation["maximum_residual_fraction"],
            equation["maximum_uncertainty_fraction"],
            equation["passes_this_control"],
        )
    for name, equation in report.get("volume_acceptance", {}).get("equations", {}).items():
        print(
            name,
            equation["maximum_residual_fraction"],
            equation["maximum_uncertainty_fraction"],
            equation["all_measurements_pass"],
        )
    for kind in ("magnetic", "dynamic"):
        for level in report.get(kind, {}).get("levels", []):
            print(kind, {key: value for key, value in level.items() if key != "evaluation"})
    for result in report.get("boundary_patches", {}).get("results", []):
        print(
            "boundary_patches",
            result["balance"],
            result["maximum_residual_fraction"],
            result["maximum_quadrature_change_fraction"],
        )


if __name__ == "__main__":
    main()
