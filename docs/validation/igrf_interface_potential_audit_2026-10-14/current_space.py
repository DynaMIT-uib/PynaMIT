"""Compare closed-FAC and lower-harmonic trial resolution.

Restrict one complete energy/work assembly to declared nested spaces,
re-solve from each space's steady state, then embed into the SAME
physical coordinates for independent field/current/energy checks.
Regional lower potentials, upper potentials, the original balanced
currents and both separating sheets are always retained. Optional
native harmonics and extra closed/cap Legendre degrees are the only
changed fields. All cross terms are retained; no residual chooses a
mode or changes a load.

This is a resolution control, not a proposed deletion from the model.
The older raw-coordinate driver is preserved in
energy-longitude-sources.tar.gz with its historical experiments.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import energy_check


def retained_closed_coordinates(h, options, degree):
    """Select nested closed currents, preserving every other field."""
    maximum, m = options["closed_degree"], options["closed_longitude_degree"]
    if not 3 <= degree <= maximum:
        raise ValueError("Choose 3 <= degree <= the saved closed-FAC degree.")
    radial = np.broadcast_to(np.arange(maximum + 1)[:, None], (maximum + 1, 2 * m + 1))
    extra = np.ones_like(radial, dtype=bool)
    # Original degree-3, longitude-12 FACs live in source coordinates.
    extra[:4, :25] = False
    first = (
        int(h["trial_upper_interface_start"])
        + len(h["trial_upper_potential_coordinates"])
        + h["coordinates"].shape[1]
    )
    keep = np.ones(len(h["D"]), dtype=bool)
    keep[first + np.flatnonzero(radial[extra] > degree)] = False
    return np.flatnonzero(keep)


def retained_native_coordinates(h, degree):
    """Select independent lower harmonics; leave regional fields intact.

    The regional overlap subtraction is unchanged. Thus this is the
    declared native trial degree, not a cutoff of the total scalar
    field or its magnetic continuation.
    """
    maximum = int(h["trial_lower_potential_degree"])
    if not 12 <= degree <= maximum:
        raise ValueError("Choose 12 <= native degree <= the saved native degree.")
    ell = np.asarray(SHBasis(maximum, maximum, legendre_method="scipy").n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    return np.r_[np.flatnonzero(ell[ordering] <= degree), np.arange(len(ell), len(h["D"]))]


def retained_cap_coordinates(h, options, degree):
    """Retain nested bounded cap profiles on both legs, including means.

    Each added profile has its own mean subtraction into the original
    balanced space. Keeping its whole column preserves that balance;
    no component of the base cap currents or the sheets is removed.
    """
    maximum, width = options["cap_degree"], 2 * options["cap_longitude_degree"] + 1
    if not 3 <= degree <= maximum:
        raise ValueError("Choose 3 <= cap degree <= the saved cap degree.")
    count = (maximum - 3) * width
    first = len(h["D"]) - 2 * count
    return np.r_[
        np.arange(first),
        first + np.arange((degree - 3) * width),
        first + count + np.arange((degree - 3) * width),
    ]


def main():
    """Re-solve one declared trial subspace; retain its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--native-degree", type=int)
    parser.add_argument("--cap-degree", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed resolution control.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("History differs from its report.")
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Steady trial differs from the saved history.")
    steady = json.loads(steady_path.read_text())
    h = dict(np.load(args.history))
    if "evolved_coordinates" in h:
        parser.error("Choose the full parent assembly, not an already restricted history.")
    kept = retained_closed_coordinates(h, steady["options"], args.degree)
    omitted_closed = len(h["H"]) - len(kept)
    omitted_cap = 0
    if args.cap_degree is not None:
        cap = retained_cap_coordinates(h, steady["options"], args.cap_degree)
        omitted_cap = len(h["H"]) - len(cap)
        kept = np.intersect1d(kept, cap)
        h["cap_trial_radial_degree"] = np.array(args.cap_degree)
    if args.native_degree is not None:
        kept = np.intersect1d(kept, retained_native_coordinates(h, args.native_degree))
        h["native_trial_degree"] = np.array(args.native_degree)
    if len(kept) == len(h["H"]):
        parser.error("Choose a smaller current or native-potential space.")
    H, D, f = h["H"][np.ix_(kept, kept)], h["D"][np.ix_(kept, kept)], h["f"][kept]
    resolution = energy_resolution(H)
    if not resolution["numerically_resolved"]:
        raise ArithmeticError("Reduced energy is unresolved; no trajectory was evolved.")
    evolution = np.linalg.solve(H, -np.column_stack((D, f)))
    state, rate = trajectory(dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"])
    h["state"], h["rate"] = np.zeros_like(h["state"]), np.zeros_like(h["rate"])
    h["state"][:, kept], h["rate"][:, kept] = state, rate
    h["evolved_coordinates"] = kept
    h["current_trial_radial_degree"] = np.array(args.degree)
    np.savez_compressed(destination, **h)
    paths = [
        Path(__file__),
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        Path("scripts/tools/check_igrf_loaded.py"),
    ]
    # Retain physical assembly inputs, not a predecessor's diagnostic
    # values or timing. Its complete report is linked in provenance.
    assembly = {
        key: report[key]
        for key in (
            "options",
            "energy_bands",
            "radial_current_interpolation",
            "lower_energy_representation",
        )
    }
    result = dict(
        **assembly,
        scope=__doc__,
        full_model_accepted=False,
        independent_dynamic_boundary_validation=False,
        energy_resolution=resolution,
        current_resolution=dict(
            parent=str(args.history),
            closed_degree=args.degree,
            evolved_coordinates=len(kept),
            omitted_closed_modes=omitted_closed,
            lower_native_degree=(
                args.native_degree
                if args.native_degree is not None
                else int(h["trial_lower_potential_degree"])
            ),
            cap_degree=args.cap_degree,
            omitted_cap_modes=omitted_cap,
            omitted_native_modes=len(h["H"]) - len(kept) - omitted_closed - omitted_cap,
            retained="Regional lower potentials, all upper potentials, base currents and sheets.",
        ),
        algebraic_energy=energy_check(h, h["state"], h["rate"], h["times"]),
        provenance=report["provenance"]
        | {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Re-solved closed-FAC degree",
        args.degree,
        "native degree",
        result["current_resolution"]["lower_native_degree"],
        "on",
        len(kept),
        "coordinates",
        flush=True,
    )


if __name__ == "__main__":
    main()
