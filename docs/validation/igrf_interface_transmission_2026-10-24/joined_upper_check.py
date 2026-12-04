"""Check the prepared upper space before a new coupled solve.

Separate potential and current contributions, evaluate their physical
work together and independently, and test the initialized upper block.
This is a conditioning/assembly control at fixed currents, not evidence
that both boundaries, ribbons or dynamic magnetic energy have converged.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from lower_work_fields import digest
from steady_check import read_steady
from upper_source_work import upper_boundary_work


def main():
    """Save fresh actions, with no reuse of old work or field caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--rule", type=int, nargs=4, default=[192, 72, 160, 12])
    parser.add_argument("--inverse-degree", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a new output.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    if "trial_upper_spline_intervals" not in h:
        parser.error("Supply the joined upper-potential preparation.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    paths += list(Path("experiments/igrf").glob("*.py"))
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    paths += [
        Path(__file__).with_name(n + ".py")
        for n in (
            "upper_source_work",
            "upper_current_poisson",
            "upper_current_integrity",
            "closed_hodge_check",
            "upper_chart_hodge",
            "circuit_sheet_work",
            "steady_check",
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].size
    states = np.repeat(h["steady"][:, None], 4, axis=1)
    states[:first, 1] = 0  # Currents only.
    states[first:, 2] = 0  # Potentials only.
    states[:, 3] = 0  # Affine drive only.
    work, power, drive, electric, charge = upper_boundary_work(
        h, geometry, states, args.rule, degree=args.inverse_degree
    )
    print("Batched physical upper action complete", perf_counter() - started, flush=True)
    fresh, fresh_power, fresh_drive, _, _ = upper_boundary_work(
        h, geometry, states[:, :1], args.rule, degree=args.inverse_degree
    )
    reference = (
        np.linalg.norm(work[:, 1]) + np.linalg.norm(work[:, 2]) + np.linalg.norm(work[:, 3])
    )
    upper_reference = sum(np.linalg.norm(work[lower:first, j]) for j in (1, 2, 3))
    checks = dict(
        relative_superposition_error=float(
            np.linalg.norm(work[:, 0] - work[:, 1] - work[:, 2] + work[:, 3]) / reference
        ),
        relative_fresh_action_error=float(np.linalg.norm(fresh[:, 0] - work[:, 0]) / reference),
        relative_upper_equilibrium_error=float(
            np.linalg.norm(fresh[lower:first, 0]) / upper_reference
        ),
        relative_power_identity_error=float(
            np.linalg.norm(np.sum(states * work, axis=0) - power - drive)
            / (np.linalg.norm(power) + np.linalg.norm(drive))
        ),
        upper_source_charge=charge.tolist(),
    )
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed active check input: {p}")
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays,
        states=states,
        work=work,
        power=power,
        drive=drive,
        electric=electric,
        fresh_work=fresh,
        fresh_power=fresh_power,
        fresh_drive=fresh_drive,
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                fixed_currents=True,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                geometry=parent["geometry"],
                reference_sha256=parent["sha256"],
                checks=checks,
                provenance=provenance,
                sha256=digest(arrays),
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
