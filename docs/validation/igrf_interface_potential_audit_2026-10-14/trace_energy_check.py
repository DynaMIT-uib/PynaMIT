"""Integrate complete magnetic fields on one fixed dynamic trajectory.

This independent volume calculation checks the boundary-trace energy
assembly. Sum particular and potential fields BEFORE taking products,
so every cross term remains. Harmonic/radial refinements evaluate the
same saved states and ODE rates; they do not re-fit or re-solve them.
Cutoff increments are not bounds on the remaining harmonic tail.
Also check the squared volume norm of the magnetic rate. A small
energy increment of b need not resolve the spatial structure of db/dt;
this norm is distinct from the energy derivative integral(b dot db/dt).
An independent boundary report can close the energy budget with its
reintegrated work, instead of only the work used to evolve the state.

With --lower-energy-checks, also replace the finite lower free-space
form by complete scalar Green integrals from the identical trajectory.
Keep the finite-volume and completed results separate: neither
certifies the omitted upper/current tail.

With --toroidal-rule, independently integrate the full current-source
form instead of the finite harmonic toroidal field. Potential/poloidal
fields and all their cross terms retain the separate volume calculation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.energy_checks import (
    complete_lower_energy_results,
    independent_energy_balances,
    magnetic_volume_gram,
)
from experiments.igrf.spectral_energy import contracted_current_sources
from experiments.igrf.toroidal_energy import history_current_pairings, saved_current_pairings
from kompe import SHBasis
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Check full energy and its time derivative, including the ball."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--green-order", type=int, default=72)
    toroidal = parser.add_mutually_exclusive_group()
    toroidal.add_argument(
        "--toroidal-rule",
        type=int,
        nargs=3,
        metavar=("RADIAL", "SOURCE", "LONGITUDES"),
        help="Integrate complete source toroidal energy independently at this rule.",
    )
    toroidal.add_argument(
        "--toroidal-source-energy",
        type=Path,
        help="Reuse a complete geometry integral, contracting only this trajectory's amplitudes.",
    )
    parser.add_argument(
        "--boundary-checks",
        type=Path,
        help="Also close the budget with independent boundary work from this exact trajectory.",
    )
    parser.add_argument(
        "--lower-energy-checks",
        type=Path,
        nargs="+",
        default=[],
        help="Combine these same-trajectory surface checks with the full-cutoff volume integral.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite energy evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    h = dict(np.load(args.history))
    if "times" not in h or not report["energy_resolution"]["numerically_resolved"]:
        parser.error("This energy assembly has no resolved dynamic trajectory.")
    boundary_report = None
    if args.boundary_checks is not None:
        boundary_report = json.loads(args.boundary_checks.read_text())
        # Validate the trajectory before expensive volume integration.
        independent_energy_balances(report["sha256"], h["times"], [], boundary_report)
    source_path = Path(report["options"]["sources"])
    if (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
        != report["provenance"][str(source_path)]
    ):
        parser.error("Current preparation differs from the evolved history.")
    potential = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    nt = len(h["times"])
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    full_current = contracted_current_sources(report, amplitudes, int(h["energy_degree"]))
    toroidal_gram, toroidal_diagnostics = None, None
    if args.toroidal_rule is not None or args.toroidal_source_energy is not None:
        current_amplitudes = amplitudes[-h["current_energy"].shape[0] :]
        if args.toroidal_source_energy is not None:
            pairings, flux = saved_current_pairings(
                report, current_amplitudes, args.toroidal_source_energy
            )
        else:
            radial_order, source_order, longitudes = args.toroidal_rule
            pairings, flux = history_current_pairings(
                report,
                current_amplitudes,
                radial_order=radial_order,
                order=source_order,
                longitudes=longitudes,
            )
        directed = pairings.sum((0, 1))
        toroidal_gram = (directed + directed.T) / 2
        toroidal_diagnostics = dict(
            source_pairings=pairings.tolist(),
            flux=flux.tolist(),
            reciprocity_difference=(directed - directed.T).tolist(),
        )
        print(
            "Evaluated complete source toroidal energy",
            args.toroidal_source_energy or args.toroidal_rule,
            flush=True,
        )
    full, coefficients = full_current["basis"], full_current["coefficients"]
    chi, U = h["lower_jump"] @ amplitudes, h["upper_trace"] @ amplitudes
    reference = energy_check(h, h["state"], h["rate"], h["times"])
    assembled_rate_norm = np.einsum("ti,ij,tj->t", h["rate"], h["H"], h["rate"])
    work = np.array(reference["loss"]) + reference["drive_work"]
    rows = []
    for degree in args.degrees:
        if degree > int(h["energy_degree"]):
            parser.error("Requested cutoff exceeds the saved continuation.")
        basis = SHBasis(degree, degree, legendre_method="scipy")
        current = dict(
            basis=basis,
            source="independent-segments",
            current_field="free",
            coefficients=coefficients[:, :, np.asarray(full.n) <= degree],
        )
        selected = np.asarray(potential.n) <= degree
        for order in args.orders:
            gram = magnetic_volume_gram(
                current,
                chi[selected],
                U[selected],
                order=order,
                green_order=args.green_order,
                toroidal_gram=toroidal_gram,
            )
            energy = np.diag(gram)[:nt] / 2
            rate = np.diag(gram[:nt, nt:])
            rate_norm = np.diag(gram)[nt:]
            rows.append(
                dict(
                    degree=degree,
                    order=order,
                    energy=energy.tolist(),
                    energy_rate=rate.tolist(),
                    magnetic_rate_squared_norm=rate_norm.tolist(),
                    relative_energy_change_from_assembly=(
                        (energy - reference["energy"]) / reference["energy"]
                    ).tolist(),
                    energy_balance_defect=(rate + work).tolist(),
                    relative_balance_defect=(
                        abs(rate + work)
                        / (
                            abs(rate)
                            + abs(np.array(reference["loss"]))
                            + abs(np.array(reference["drive_work"]))
                        )
                    ).tolist(),
                )
            )
            print("Integrated complete trajectory energy", degree, order, rows[-1], flush=True)
    paths = [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("current_toroidal_energy.py"),
        args.history,
        args.history.with_suffix(".json"),
        source_path,
        *[Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])],
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/energy_checks.py"),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/toroidal_energy.py"),
    ]
    if args.toroidal_source_energy is not None:
        paths.extend(
            (
                args.toroidal_source_energy,
                Path(json.loads(args.toroidal_source_energy.read_text())["matrix_path"]),
            )
        )
    independent = []
    if boundary_report is not None:
        independent = independent_energy_balances(
            report["sha256"], h["times"], rows, boundary_report
        )
        paths.append(args.boundary_checks)
    complete, complete_balances = [], []
    for path in args.lower_energy_checks:
        lower_report = json.loads(path.read_text())
        combined = complete_lower_energy_results(
            h,
            report["sha256"],
            dict(history_sha256=report["sha256"], times=h["times"].tolist(), results=rows),
            lower_report,
        )
        complete.extend(combined)
        if boundary_report is not None:
            for row in combined:
                complete_balances.extend(
                    dict(
                        balance,
                        source_order=row["source_order"],
                        observation_order=row["observation_order"],
                    )
                    for balance in independent_energy_balances(
                        report["sha256"], h["times"], [row], boundary_report
                    )
                )
        paths.append(path)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=report["sha256"],
                times=h["times"].tolist(),
                assembled_magnetic_rate_squared_norm=assembled_rate_norm.tolist(),
                results=rows,
                toroidal_energy_representation="source-green"
                if toroidal_gram is not None
                else "retained-harmonic",
                toroidal_source_integrals=toroidal_diagnostics,
                complete_lower_energy_results=complete,
                complete_lower_energy_balances=complete_balances,
                boundary_work_scope="Saved work matrix; this calculation does not refine boundary/source quadrature.",
                independent_boundary_balances=independent,
                independent_boundary_work_scope=None
                if boundary_report is None
                else boundary_report["boundary_work_scope"],
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                | dict(lower_energy_checks=[str(p) for p in args.lower_energy_checks]),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
