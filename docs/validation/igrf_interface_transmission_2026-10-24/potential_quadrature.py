"""Check boundary-work quadrature before expensive FAC preparation.

Keep the physical lower-potential space fixed and integrate its full
Pedersen/Hall work. These fields need no Green source integrals. A
large discrepancy here cannot be attributed to FAC reconstruction.
This diagnostic neither replaces blocks of a coupled solve nor accepts
its quadrature: current and cross work still need their own checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
)
from scipy.linalg import cho_factor, cho_solve
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady


def potential_work(h, geometry, *, order, longitudes):
    """Integrate the same free sheet currents at a different rule."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    D = np.zeros((count, count))
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints={
            region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
        },
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    field = igrf_snapshot()
    for index in range(longitudes):
        table = {k: v[membership == index] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
    return D


def potential_action_error(D, reference, amplitudes):
    """Measure quadrature error on one actual potential field.

    The reference Pedersen form G=sym(reference) defines both the field
    norm and its dual equation norm. Hall work remains in D-reference.
    These ratios are invariant under invertible potential coordinates.
    They concern the free-potential contribution only, not cancellation
    with FAC, transmission or upper-boundary terms in the full system.
    """
    G = (reference + reference.T) / 2
    power = float(amplitudes @ G @ amplitudes)
    if power <= 0:
        raise ValueError("Use a nonzero potential field with positive dissipation.")
    defect = (D - reference) @ amplitudes
    dual_squared = float(defect @ cho_solve(cho_factor(G), defect))
    return dict(
        reference_potential_dissipation=power,
        signed_relative_power_error=float(amplitudes @ defect / power),
        relative_dual_equation_error=float(np.sqrt(dual_squared / power)),
    )


def potential_work_action(h, geometry, amplitudes, *, order, longitudes):
    """Integrate D*x directly, without assembling a quadratic matrix.

    This gives the full Hall-sensitive residual on every potential
    test for one fixed physical field. It is not a power-only check.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints={
            region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
        },
    )
    result = np.zeros(int(trial["upper_interface_start"]))
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    field = igrf_snapshot()
    for index in range(longitudes):
        table = {k: v[membership == index] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        K = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True, amplitudes=amplitudes[:, None]
        )
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
        result += potential_work_moments(
            trial, geometry, table, trial["projection"], E, lower=True
        )
    return result


def main():
    """Compare integration rules on an unchanged potential space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--state", type=Path, help="Also test work action on this unchanged potential field"
    )
    parser.add_argument("--rules", nargs="+", required=True, help="order:longitude-count pairs")
    parser.add_argument(
        "--action-only",
        action="store_true",
        help="Check all test moments on --state without forming another dense matrix.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action_only and args.state is None:
        parser.error("--action-only requires --state.")
    if args.output.exists():
        parser.error("Refusing to overwrite quadrature evidence.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if any(len(rule) != 2 or min(rule) < 2 for rule in rules):
        parser.error("Each rule needs an order and longitude count of at least two.")
    h, geometry, parent = read_steady(args.steady)
    count = int(h["trial_upper_interface_start"])
    with np.load(args.steady) as saved:
        reference = saved["D"][:count, :count]
    state, state_metadata = None, None
    if args.state is not None:
        tested, _, state_metadata = read_steady(args.state)
        for key in h:
            if key.startswith("trial_"):
                np.testing.assert_array_equal(tested[key], h[key])
        if state_metadata["geometry"] != parent["geometry"]:
            parser.error("The state and work reference must use the same geometry.")
        state = tested["steady"][:count]
    scale = np.sqrt(np.diag(reference))
    rows, previous = [], None
    for order, longitudes in rules:
        started = perf_counter()
        if args.action_only:
            action = potential_work_action(h, geometry, state, order=order, longitudes=longitudes)
            defect = action - reference @ state
            G = (reference + reference.T) / 2
            power = float(state @ G @ state)
            if power <= 0:
                raise ValueError("Use a nonzero potential field with positive dissipation.")
            dual = float(defect @ cho_solve(cho_factor(G), defect))
            row = dict(
                order=order,
                longitudes=longitudes,
                action_only=True,
                fixed_potential_action=dict(
                    reference_potential_dissipation=power,
                    signed_relative_power_error=float(state @ defect / power),
                    relative_dual_equation_error=float(np.sqrt(dual / power)),
                ),
                elapsed_seconds=perf_counter() - started,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        D = potential_work(h, geometry, order=order, longitudes=longitudes)
        difference = D - reference
        row = dict(
            order=order,
            longitudes=longitudes,
            relative_reference_difference=float(
                np.linalg.norm(difference) / np.linalg.norm(reference)
            ),
            maximum_normalized_entry_difference=float(
                np.max(abs(difference / scale[:, None] / scale[None, :]))
            ),
            maximum_relative_diagonal_difference=float(
                np.max(abs(np.diag(difference) / np.diag(reference)))
            ),
            relative_previous_difference=None
            if previous is None
            else float(np.linalg.norm(D - previous) / np.linalg.norm(D)),
            elapsed_seconds=perf_counter() - started,
        )
        if state is not None:
            row["fixed_potential_action"] = potential_action_error(D, reference, state)
        rows.append(row)
        previous = D
        print(json.dumps(row), flush=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.state is not None:
        paths += [args.state, args.state.with_suffix(".json")]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                solved=False,
                reference_sha256=parent["sha256"],
                state_sha256=None if state_metadata is None else state_metadata["sha256"],
                rows=rows,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
