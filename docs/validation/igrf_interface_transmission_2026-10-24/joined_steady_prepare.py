"""Prepare one geometry and a nonoverlapping upper potential space.

Rebalance the transported sources on the NEW geometry using only the
bounded constant-alpha direction. Residues and independent sheet
amplitudes are unchanged. Regenerate their tied potential liftings.
The lower regional scalar functions retain their nodal coordinates,
but their physical traces and every work/energy integral use the new
geometry. No old operator, factorization or energy is inherited.

The upper potential has one continuous spline/Fourier trace. Its pole
conditions and one gauge remove coordinate singularities, not physical
fields. A weighted boundary Poisson solve initializes this potential
at fixed currents. The full potential remains an independent state;
this initialization is not a replacement for coupled evolution.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import surface_poisson
from experiments.igrf.surface_scalar import upper_spline_size
from interface_current_refinement import current_rows
from lower_work_fields import digest
from potential_refinement import refine_regional_trial
from scipy.sparse import csc_array
from scipy.sparse.linalg import spsolve
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import current_flux_balance
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import igrf_snapshot, read_steady
from upper_chart_closure import impedance_samples
from upper_chart_hodge import CHARTS
from upper_current_poisson import current_potentials


def refined_lower_guess(h, parent, closure_path):
    """Embed a verified lower control as a coupled initial guess.

    Knot insertion keeps the original fields and interface traces.
    Convert the saved raw correction to state coordinates without a fit.
    Upper, regular-current and sheet-current amplitudes are retained.
    The coupled solve must restore their disturbed equations.
    """
    closure = json.loads(closure_path.read_text())
    if not closure["complete"] or closure["steady_sha256"] != parent["sha256"]:
        raise ValueError("Use a completed lower control of this exact parent state.")
    geometry = Path(parent["geometry"])
    refiner = Path(refine_regional_trial.__code__.co_filename)
    correction = closure_path.with_suffix(".parts") / "correction.npz"
    for path, expected in (
        (geometry, closure["provenance"][str(geometry)]),
        (refiner, closure["provenance"][str(refiner)]),
        (correction, closure["checkpoints"][str(correction)]),
    ):
        if digest(path) != expected:
            raise ValueError(f"Changed lower-control input: {path}")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    region, knots = closure["options"]["region"], closure["options"]["knots"]
    fine = refine_regional_trial(
        trial, np.r_[trial.get(f"lower_{region}_knots", []), knots], region=region
    )
    lower, count = int(trial["upper_interface_start"]), int(fine["upper_interface_start"])
    coordinates = fine["lower_interface_coordinates"]
    if coordinates.shape != (count, count):
        raise ValueError("This lower correction requires square regional scalar coordinates.")
    state = np.r_[h["steady"][:lower], np.zeros(count - lower), h["steady"][lower:]]
    with np.load(correction) as saved:
        state[:count] += spsolve(csc_array(coordinates), saved["correction"])
    result = dict(h, **{"trial_" + k: v for k, v in fine.items()}, steady=state)
    return result, [closure_path, correction, refiner]


def rebuild_trial(h, geometry, *, intervals, degree, longitude):
    """Rebuild physical source families on the new chart."""
    if int(h["trial_lower_potential_degree"]) != 0 or h["trial_projection"].size:
        raise ValueError(
            "Rebuild the lower harmonic projection before changing this trial's geometry."
        )
    if min(intervals, degree) < 1 or longitude < 0:
        raise ValueError("Use positive spline sizes and nonnegative longitude degree.")
    fine = dict(h)
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    width = 2 * M + 1
    carrier_width = h["coordinates"].shape[0] // 14
    balance = current_flux_balance(
        geometry, radial_degree=3, longitude_degree=(carrier_width - 1) // 2
    )
    Q = h["coordinates"].copy()
    correction = balance @ Q / (balance[4 * carrier_width] + balance[5 * carrier_width])
    Q[4 * carrier_width] -= correction
    Q[5 * carrier_width] -= correction
    lifting = Q[4 * carrier_width :].copy()
    lifting[: 8 * carrier_width] = cap_residue_lifting(
        lifting[: 8 * carrier_width].reshape(2, 4, carrier_width, -1)
    ).reshape(8 * carrier_width, -1)
    raw = h["current_amplitudes"].copy()
    carrier_rows = current_rows(3, carrier_width, P, width)
    base = Q.shape[1]
    np.testing.assert_array_equal(raw[carrier_rows, :base], h["coordinates"])
    raw[np.ix_(carrier_rows, np.arange(base))] = Q

    cap = h["cap_coordinates"].copy()
    cap_P, cap_M = int(h["cap_degree"]), int(h["cap_longitude_degree"])
    cap_width, cap_size = 2 * cap_M + 1, len(cap)
    full_cap_balance = current_flux_balance(geometry, radial_degree=cap_P, longitude_degree=cap_M)
    cap_balance = full_cap_balance[cap_size : 2 * cap_size]
    correction = cap_balance @ cap / (cap_balance[0] + cap_balance[cap_width])
    cap[0] -= correction
    cap[cap_width] -= correction
    start = raw.shape[1] - 2 * cap.shape[1]
    cap_rows = np.arange((P + 1) * width).reshape(P + 1, width)[: cap_P + 1, :cap_width].ravel()
    for leg in (0, 1):
        rows = (leg + 1) * (P + 1) * width + cap_rows
        columns = start + leg * cap.shape[1] + np.arange(cap.shape[1])
        np.testing.assert_array_equal(raw[np.ix_(rows, columns)], h["cap_coordinates"])
        raw[np.ix_(rows, columns)] = cap
    total_balance = current_flux_balance(geometry, radial_degree=P, longitude_degree=M)
    imbalance = total_balance @ raw
    normalization = np.linalg.norm(total_balance) * np.linalg.norm(raw, axis=0)
    relative_balance = float(np.max(np.abs(imbalance) / normalization))
    if relative_balance > 1e-12:
        raise ArithmeticError("The rebuilt current coordinates do not conserve total current.")

    lower = int(h["trial_upper_interface_start"])
    old_upper = h["trial_upper_potential_coordinates"].shape[-1]
    count = upper_spline_size(intervals, degree, longitude)
    for key in ("trial_upper_potential_degree", "trial_upper_interface_radial_degree"):
        fine.pop(key, None)
    fine.update(
        coordinates=Q,
        lifting=lifting,
        current_amplitudes=raw,
        cap_coordinates=cap,
        cap_balance=cap_balance,
        trial_upper_spline_intervals=np.array(intervals),
        trial_upper_spline_degree=np.array(degree),
        trial_upper_interface_longitude_degree=np.array(longitude),
        # A diagonal identity uses Kompe's vector-backed LinearMap.
        trial_upper_potential_coordinates=np.ones(count),
        steady=np.r_[h["steady"][:lower], np.zeros(count), h["steady"][lower + old_upper :]],
    )
    return fine, dict(
        maximum_relative_net_current=relative_balance,
        carrier_coordinate_change=float(np.linalg.norm(Q - h["coordinates"])),
        cap_coordinate_change=float(np.linalg.norm(cap - h["cap_coordinates"])),
        upper_coordinates=count,
    )


def equilibrate_upper(h, geometry, states, current_rule, *, inverse_degree=7, driven=True):
    """Solve only the upper boundary equation; retain all other states.

    This is a steady block solve, not a dynamical constraint. A batched
    homogeneous action uses driven=False; the affine drive is otherwise
    added once to each complete field, never to a correction direction.
    """
    lower = int(h["trial_upper_interface_start"])
    count = h["trial_upper_potential_coordinates"].shape[-1]
    first = lower + count
    intervals, degree, m = (
        int(h[k])
        for k in (
            "trial_upper_spline_intervals",
            "trial_upper_spline_degree",
            "trial_upper_interface_longitude_degree",
        )
    )
    k, current_m, nv, order = current_rule
    raw = h["current_amplitudes"] @ states[first : first + h["current_amplitudes"].shape[1]]
    C, charge, _ = current_potentials(
        geometry,
        raw,
        int(h["current_degree"]),
        int(h["current_longitude_degree"]),
        current_rule,
        spline_degree=inverse_degree,
    )
    rule = (intervals, m, nv, order)
    U = surface_poisson(
        impedance_samples(
            geometry,
            igrf_snapshot(),
            (C, k, current_m),
            rule,
            drive_scale=int(driven),
            current_degree=inverse_degree,
            potential_degree=degree,
        ),
        intervals,
        m,
        nv,
        source="electric",
        charts=CHARTS,
        degree=degree,
    )[..., : states.shape[1]]
    width = 2 * m + 1
    result = states.copy()
    result[lower:first] = U.reshape(-1, states.shape[1])[width : (len(U) - 1) * width + 1]
    return result, charge


def main():
    """Save the consistent geometry and its initial guess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=24)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--longitude", type=int, default=36)
    parser.add_argument("--current-rule", type=int, nargs=4, default=[192, 72, 160, 12])
    parser.add_argument("--inverse-degree", type=int, default=7)
    parser.add_argument("--initialize-upper", action="store_true")
    parser.add_argument(
        "--lower-closure", type=Path, help="Completed nested lower-potential control to embed."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous preparations; choose a fresh output.")
    started = perf_counter()
    h, _, parent = read_steady(args.steady)
    geometry = load_tube_geometry(args.geometry)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.geometry,
        Path(__file__),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    paths += [
        Path(__file__).with_name(n + ".py")
        for n in (
            "closed_hodge_check",
            "upper_chart_closure",
            "upper_current_poisson",
            "steady_check",
        )
    ]
    if args.lower_closure is not None:
        if digest(args.geometry) != digest(Path(parent["geometry"])):
            parser.error("A lower closure can only be reused on its verified geometry.")
        h, lower_paths = refined_lower_guess(h, parent, args.lower_closure)
        paths.extend(lower_paths)
    provenance = {str(p): digest(p) for p in paths}
    fine, checks = rebuild_trial(
        h, geometry, intervals=args.intervals, degree=args.degree, longitude=args.longitude
    )
    if args.initialize_upper:
        state, charge = equilibrate_upper(
            fine,
            geometry,
            fine["steady"][:, None],
            args.current_rule,
            inverse_degree=args.inverse_degree,
        )
        fine["steady"] = state[:, 0]
        checks["upper_source_charge"] = charge.tolist()
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed preparation source: {p}")
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, **fine)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                preparation_only=True,
                full_model_accepted=False,
                dynamic_solve=False,
                state_role="initial guess, not a coupled equilibrium",
                geometry=str(args.geometry),
                parent=str(args.steady),
                parent_sha256=parent["sha256"],
                provenance=provenance,
                sha256=digest(arrays),
                checks=checks,
                upper_initialized=args.initialize_upper,
                lower_closure=str(args.lower_closure) if args.lower_closure is not None else None,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                inherited_work=False,
                inherited_energy=False,
                executed_source=Path(__file__).read_text(),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(checks, flush=True)


if __name__ == "__main__":
    main()
