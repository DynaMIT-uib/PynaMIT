"""Observe a completed physical-work solve and its exact parent state.

Compare fixed physical paths, current continuity and endpoint ribbons.
Reuse the final audit's electric Hodge fields and boundary power, not
an earlier iterate. The upper operator is read explicitly from that
solve. A missed iteration target remains visible; it does not prevent
measuring the physical error. No magnetic-energy or dynamic acceptance
is implied by a steady boundary-power balance. Compare each state's
free boundary scalars with their harmonic continuation on a separately
integrated rule; their small energy tails do not certify FAC energy.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import closed_voltage_check
from coordinated_steady_check import physical_path_checks
from kompe.constants import MU0
from lower_work_fields import digest
from potential_trace_check import boundary_trace_check
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import read_steady
from steady_closure_check import read_work_hodge


def boundary_power(h, report, audit_path):
    """Boundary energy balance of this exact final-audit state.

    Source-inverse and sample-factor solves save physical powers
    before any Gram matrix is formed. Historical reports name theirs.
    Neither representation supplies a volume magnetic-energy check.
    """
    paths = [audit_path]
    with np.load(audit_path) as saved:
        np.testing.assert_array_equal(saved["state"], h["steady"])
        work, power, charge = (saved[k] for k in ("work", "power", "charge"))
        if report.get("upper_work_representation") in ("sample-factor", "source-inverse"):
            upper_loss, drive = float(saved["upper_power"]), float(saved["drive_power"])
        else:
            upper_path = Path(report["upper_work"])
            if digest(upper_path) != report["provenance"][str(upper_path)]:
                raise ValueError("Changed upper boundary work.")
            with np.load(upper_path) as upper:
                x = h["steady"][upper["indices"]]
                upper_loss, drive = float(x @ upper["D"] @ x), float(upper["f"] @ x)
            paths.append(upper_path)
    lower_loss = float(power[0])
    unit = MAGNETIC_SCALE_T**2 * REFERENCE_RADIUS_M**3 / MU0
    return dict(
        lower_dissipation_W=unit * lower_loss,
        upper_dissipation_W=unit * upper_loss,
        drive_power_W=unit * drive,
        net_relative_to_total_dissipation=(lower_loss + upper_loss + drive)
        / (lower_loss + upper_loss),
        lower_source_reciprocity_relative=float(
            (h["steady"] @ work - upper_loss - drive - lower_loss) / lower_loss
        ),
        charge=charge.tolist(),
    ), paths


def main():
    """Keep final fields, physical checks and provenance together."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument(
        "--coordinates",
        type=Path,
        help="Nested coordinate transfer; omit only for identical physical spaces.",
    )
    parser.add_argument("--comparisons", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    state_path = args.output.with_name(args.output.stem + "-states.npz")
    if any(p.exists() for p in (args.output, parts, state_path)):
        parser.error("Preserve completed observations; choose a fresh output.")
    if args.workers < 1:
        parser.error("Use at least one worker.")
    h, geometry, report = read_steady(args.steady)
    old, _, _ = read_steady(args.parent)
    if digest(args.parent) != report["provenance"][str(args.parent)]:
        raise ValueError("Changed parent state.")
    if args.coordinates is None:
        if set(old) != set(h):
            raise ValueError(
                "Compare identical physical spaces or supply their coordinate transfer."
            )
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], old[key], err_msg=key)
        if h["steady"].shape != old["steady"].shape:
            raise ValueError("The parent must have the same number of coefficients.")
        seed = old["steady"]
    else:
        # The producer owns this exact nested coordinate transfer.
        if digest(args.coordinates) != report["provenance"][str(args.coordinates)]:
            raise ValueError("Changed nested coordinates.")
        with np.load(args.coordinates) as saved:
            if "retained" in saved:
                kept = saved["retained"]
                added = np.concatenate([saved[k] for k in saved.files if k.startswith("added_")])
            else:
                kept, added = saved["kept"], saved["added"]
            for key in h:
                if key != "steady":
                    np.testing.assert_array_equal(h[key], saved[key], err_msg=key)
        np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(h["steady"])))
        if len(kept) != len(old["steady"]):
            raise ValueError("The nested transfer must cover every parent coordinate.")
        seed = np.zeros_like(h["steady"])
        seed[kept] = old["steady"]
    states = [seed]
    cases = [dict(name=args.parent.stem)]
    comparison_paths, comparison_power = [], []
    for path in args.comparisons:
        other, _, other_report = read_steady(path)
        if set(other) != set(h):
            raise ValueError("Compare states in the identical prepared trial.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(other[key], h[key], err_msg=key)
        _, other_audit = read_work_hodge(
            path.with_suffix(".json"), other["steady"], other_report["sha256"]
        )
        power, dependencies = boundary_power(other, other_report, other_audit)
        states.append(other["steady"])
        cases.append(dict(name=path.stem))
        comparison_power.append(
            dict(
                name=path.stem,
                power=power,
                work_converged=other_report["work_converged"],
                work_relative_residual=other_report["history"][-1]["physical_relative_residual"],
            )
        )
        comparison_paths += [path, path.with_suffix(".json"), *dependencies]
    states = np.column_stack((*states, h["steady"]))
    cases.append(dict(name=args.steady.stem))
    hodge, audit_path = read_work_hodge(
        args.steady.with_suffix(".json"), h["steady"], report["sha256"]
    )
    power_check, power_paths = boundary_power(h, report, audit_path)
    k, m, nv, order, potentials = hodge
    inverse_degree = report.get("lower_inverse_degree", 3)
    modal, spectrum = closed_voltage_check(
        potentials, geometry, k, m, nv, order, degree=inverse_degree
    )
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.parent,
        args.parent.with_suffix(".json"),
        *([args.coordinates] if args.coordinates is not None else []),
        *power_paths,
        *comparison_paths,
        Path(report["geometry"]),
        Path(__file__),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in (
            "closed_hodge_check",
            "coordinated_steady_check",
            "sources",
            "steady_closure_check",
            "steady_ribbon_checks",
            "steady_patch_checks",
            "potential_space_check",
            "patch_grid",
            "steady_check",
            "potential_trace_check",
            "magnetic_energy",
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    parts.mkdir()
    np.savez_compressed(state_path, states=states)
    np.savez_compressed(parts / "mapping-spectrum.npz", modal=modal)
    provenance[str(state_path)] = digest(state_path)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        checks_complete=False,
        # One report supplies both state provenance and observations
        # to the independent voltage/current comparison tools.
        options=dict(steady=str(args.steady)),
        states=str(state_path),
        states_sha256=provenance[str(state_path)],
        reference_sha256=report["sha256"],
        work_converged=report["work_converged"],
        work_relative_residual=report["history"][-1]["physical_relative_residual"],
        cases=cases,
        steady_power=power_check,
        comparison_power=comparison_power,
        mapping_spectrum=spectrum,
        lower_inverse_degree=inverse_degree,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        perimeter_order=12,
        source_order=32,
        flux_order=48,
        potential_trace_rule=dict(degrees=[24, 48, 72], order=12, longitudes=256),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Final-state power and mapping", power_check, spectrum, flush=True)
    started = perf_counter()
    checks, observations = physical_path_checks(
        h,
        geometry,
        states,
        parts,
        longitudes=[0.7, 4.6],
        perimeter_order=12,
        source_order=32,
        flux_order=48,
        workers=args.workers,
    )
    result.update(checks=checks, observations=observations, free_potential_continuation={})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    trace_arrays = {}
    for name, selected in (("lower", slice(0, lower)), ("upper", slice(lower, first))):
        trace, gradient, scalar = boundary_trace_check(
            trial,
            geometry,
            states[selected],
            lower=name == "lower",
            **result["potential_trace_rule"],
        )
        result["free_potential_continuation"][name] = trace
        trace_arrays[name + "_gradient_projection"] = gradient
        trace_arrays[name + "_scalar_projection"] = scalar
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Free potential continuation", name, trace, flush=True)
    trace_path = parts / "free-potential-traces.npz"
    np.savez_compressed(trace_path, **trace_arrays)
    provenance[str(trace_path)] = digest(trace_path)
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed physical observation input: {p}")
    result.update(checks_complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed independent steady validation", args.output, flush=True)


if __name__ == "__main__":
    main()
