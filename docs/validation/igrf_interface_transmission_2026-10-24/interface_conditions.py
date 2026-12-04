"""Independent interface limits of the saved direct-source steady state.

Check the free scalar's C1 traces separately from the complete physical
electric transmission and FAC/sheet current balance. A finite-distance
jump is not a discontinuity: the approach to the same interface matters.
No state is re-solved, no trace is extrapolated, and no small distance
is interpreted as a sheet thickness. These checks do not validate the
gap volume equation, magnetic energy, or a dynamic history.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check import paired_table
from experiments.igrf.boundary_geometry import lower_potential_traces
from steady_check import igrf_snapshot, interface_checks, read_steady


def main():
    """Check the state and retain exact inputs in the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--order", type=int, default=32)
    parser.add_argument("--longitudes", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    started = perf_counter()
    h, geometry, report = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    angles = np.array([0.015, 0.0075, 0.00375, 0.001875])
    longitude = np.arange(args.longitudes) * 2 * np.pi / args.longitudes
    table, jac = paired_table(geometry, angles, longitude, lower=True)
    table["surface_jacobian"] = jac[:, :2]
    value, gradient = lower_potential_traces(trial, geometry, table, trial["projection"])
    value = value.reshape(2, 2, len(angles), len(longitude), -1)
    gradient = gradient.reshape(2, 2, len(angles), len(longitude), 3, -1)
    # Use one fixed scale for the whole approach, never the shrinking
    # value of a bubble that vanishes at the interface by construction.
    scalar_scale = float(np.max(abs(value)))
    gradient_scale = float(np.max(abs(gradient)))
    conformity = dict(
        angles=angles.tolist(),
        scalar_scale=scalar_scale,
        gradient_scale=gradient_scale,
        relative_scalar_jump=(
            np.max(abs(value[1] - value[0]), axis=(0, 2, 3)) / scalar_scale
        ).tolist(),
        relative_gradient_jump=(
            np.max(abs(gradient[1] - gradient[0]), axis=(0, 2, 3, 4)) / gradient_scale
        ).tolist(),
    )
    print("Free-potential conformity", json.dumps(conformity), flush=True)
    rows = interface_checks(
        h,
        geometry,
        igrf_snapshot(),
        angles=angles,
        longitudes=args.longitudes,
        source_order=args.order,
        cap_m=int(h["cap_longitude_degree"]),
    )
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(report["geometry"]),
        Path(__file__),
        Path(__file__).with_name("check.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                steady_sha256=report["sha256"],
                source_order=args.order,
                longitudes=args.longitudes,
                free_potential=conformity,
                rows=rows,
                seconds=perf_counter() - started,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
