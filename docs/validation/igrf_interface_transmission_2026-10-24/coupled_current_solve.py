"""Steady solve with all FACs, sheets and both boundary scalars free.

Eliminate the two scalar equations with cached boundary-load factors,
then solve the complete current work system. Every action reconstructs
both boundary currents from their physical sources. Orthogonal current
polynomials and a complete longitude-block inverse avoid the historical
border factors. The cap-coordinate option explicitly changes its trial
space, not the boundary laws or any prescribed forcing.

This uses joined spline/Fourier free scalars, not the parent's native
potential coordinates. The source currents and tied interface terms
are unchanged. Scalar/source approximation and independent interface,
ribbon and magnetic continuation checks remain validation requirements.
It is a steady diagnostic, not a dynamic or full-model acceptance.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_current import equilibrate_boundary
from check_blas_concurrency import verify_worker_environment
from coupled_work import prepare_boundary
from current_basis import CurrentBasis
from current_preconditioning import current_schur_inverse
from lower_work_fields import digest
from scipy.sparse.linalg import LinearOperator, gmres
from steady_check import igrf_snapshot, read_steady


def main():
    """Prepare once, solve all currents, and save the complete state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--initial-solve",
        type=Path,
        help="Seed from a saved solution on the same geometry; stable current spaces may be refined.",
    )
    parser.add_argument("--closed", type=int, nargs=2, required=True, metavar=("DEGREE", "ORDER"))
    parser.add_argument(
        "--cap",
        type=int,
        nargs=2,
        metavar=("DEGREE", "ORDER"),
        help="Defaults to the preparation.",
    )
    parser.add_argument(
        "--cap-coordinate",
        choices=("sine", "angle"),
        default="sine",
        help="Sine retains the archived polar restriction; angle allows general geographic polar jets.",
    )
    parser.add_argument(
        "--log-order",
        type=int,
        help="Closed logarithmic longitude order; defaults to preparation.",
    )
    parser.add_argument(
        "--lower-source",
        type=int,
        nargs=5,
        default=[192, 64, 192, 16, 7],
        metavar=("INTERVALS", "ORDER", "LONGITUDES", "QUADRATURE", "DEGREE"),
    )
    parser.add_argument(
        "--upper-source",
        type=int,
        nargs=5,
        default=[192, 72, 192, 18, 7],
        metavar=("INTERVALS", "ORDER", "LONGITUDES", "QUADRATURE", "DEGREE"),
    )
    parser.add_argument(
        "--lower-scalar",
        type=int,
        nargs=3,
        default=[96, 56, 5],
        metavar=("INTERVALS", "ORDER", "DEGREE"),
    )
    parser.add_argument(
        "--upper-scalar",
        type=int,
        nargs=3,
        default=[96, 36, 5],
        metavar=("INTERVALS", "ORDER", "DEGREE"),
    )
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--restart", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or args.output.with_suffix(".npz").exists() or parts.exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    for source, scalar in (
        (args.lower_source, args.lower_scalar),
        (args.upper_source, args.upper_scalar),
    ):
        if source[0] % scalar[0] or source[1] < scalar[1] or 2 * source[1] >= source[2]:
            parser.error("Resolve scalar knots and longitude modes in the source rule.")
    if max(args.closed[1], 0) > args.lower_source[1]:
        parser.error("Resolve the closed-current longitude modes.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    basis_options = dict(
        closed=tuple(args.closed),
        cap=tuple(args.cap or (int(h["cap_degree"]), int(h["cap_longitude_degree"]))),
        log_order=(
            int(h["closed_log_longitude_degree"]) if args.log_order is None else args.log_order
        ),
        paired_log=bool(h["closed_log_steady_lifting"]),
        cap_coordinate=args.cap_coordinate,
    )
    if basis_options["cap"][1] > min(args.lower_source[1], args.upper_source[1]):
        parser.error("Resolve cap and sheet longitude modes on both boundaries.")
    basis = CurrentBasis(geometry, **basis_options)
    refined_cap_log = basis.cap != (
        int(h["cap_degree"]),
        int(h["cap_longitude_degree"]),
    ) or basis.log_order != int(h["closed_log_longitude_degree"])
    coordinates = basis.coordinates(primitive=True)
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in (
            "boundary_current",
            "coupled_work",
            "surface_form",
            "current_basis",
            "current_preconditioning",
            "closed_local_sources",
            "lower_surface_closure",
            "circuit_sheet_work",
            "closed_hodge_check",
            "volume_sources",
            "upper_current_integrity",
            "upper_chart_hodge",
            "steady_check",
        )
    ]
    paths += [
        Path(name)
        for name in (
            "experiments/igrf/surface_scalar.py",
            "scripts/tools/check_igrf_boundary_field.py",
            "scripts/tools/check_igrf_tube_field.py",
            "scripts/tools/check_igrf_source_solve.py",
            "scripts/tools/check_igrf_loaded.py",
            "scripts/tools/check_igrf_sheet_field.py",
            "src/pynamit/simulation/electrodynamics/ionospheric_closure.py",
        )
    ]
    provenance = {str(path): digest(path) for path in paths}
    balance_change = np.zeros(basis.primitive_count)
    cap_projection = None
    if args.initial_solve:
        previous = json.loads(args.initial_solve.read_text())
        stable_seed = previous.get("coordinate_system") == "orthogonal-fac-v1"
        if not stable_seed and refined_cap_log:
            parser.error("Use a stable current seed when refining cap or logarithmic modes.")
        keys = (
            ("steady",)
            if stable_seed
            else (
                "steady",
                "closed",
                "lower_source",
                "upper_source",
                "lower_scalar",
                "upper_scalar",
            )
        )
        for key in keys:
            if previous["options"][key] != options[key]:
                parser.error("Restart currents must use identical physical spaces: " + key)
        for path in (args.steady, Path(parent["geometry"])):
            if previous["provenance"].get(str(path)) != provenance[str(path)]:
                parser.error("Changed physical seed input: " + str(path))
        seed_path = args.initial_solve.with_suffix(".npz")
        if digest(seed_path) != previous["sha256"]:
            parser.error("Changed initial solved state.")
        with np.load(seed_path) as checkpoint:
            if stable_seed:
                previous_basis = CurrentBasis(geometry, **previous["current_basis"])
                initial, balance_change, cap_projection = basis.project(
                    checkpoint["amplitudes"], previous_basis
                )
            else:
                initial, balance_change = basis.project_saved(
                    h, checkpoint["amplitudes"], added_closed=checkpoint["added_closed_indices"]
                )
        if initial.shape != (basis.count,):
            parser.error("Restart amplitudes must retain every current coordinate.")
        provenance.update({str(p): digest(p) for p in (args.initial_solve, seed_path)})
    else:
        if refined_cap_log:
            parser.error("Use a stable current seed when refining cap or logarithmic modes.")
        first = int(h["trial_upper_interface_start"])
        first += h["trial_upper_potential_coordinates"].shape[-1]
        initial, balance_change = basis.project_saved(h, h["steady"][first:])
    parts.mkdir()
    (parts / "inputs.json").write_text(
        json.dumps(
            dict(options=options, provenance=provenance, initial_cap_projection=cap_projection),
            indent=2,
        )
        + "\n"
    )
    if cap_projection is not None:
        print("Projected cap seed", cap_projection, flush=True)
    field, boundaries, scalars, tensors, drives = igrf_snapshot(), [], [], [], []
    for upper, (source_rule, scalar_rule) in enumerate(
        ((args.lower_source, args.lower_scalar), (args.upper_source, args.upper_scalar))
    ):
        boundary, scalar, tensor, drive = prepare_boundary(
            h,
            geometry,
            coordinates,
            field,
            upper=upper,
            source_rule=source_rule,
            scalar_rule=scalar_rule,
        )
        boundaries.append(boundary)
        scalars.append(scalar)
        tensors.append(tensor)
        drives.append(drive)
        print("Factored boundary", upper, perf_counter() - started, flush=True)
    inverse, scale, conditions = current_schur_inverse(basis, boundaries, tensors)
    for boundary in boundaries:
        boundary.transform(basis.embedding)
    del coordinates
    actions, history = 0, []

    def physical(alpha, *, driven, save=False):
        work = np.zeros((basis.count, 1))
        saved, powers = {}, []
        for name, boundary, scalar, tensor, drive in zip(
            ("lower", "upper"), boundaries, scalars, tensors, drives, strict=True
        ):
            J, E, psi, chi, charge = equilibrate_boundary(
                boundary, scalar, tensor, alpha, drive=drive if driven else None
            )
            work += boundary.work(E)
            if save:
                scalar_work = scalar.gradient_work(E, rotated=True).reshape(-1)
                scalar_work[scalar.fixed] = 0
                saved.update(
                    {
                        name + "_source": psi,
                        name + "_scalar": chi,
                        name + "_source_charge": charge,
                        name + "_scalar_work": scalar_work,
                    }
                )
                weight = boundary.form.weights
                loss = float(np.einsum("qvcf,qvcf,qv->", J, tensor @ J, weight))
                drive_work = (
                    0.0
                    if drive is None or not driven
                    else float(np.einsum("qvcf,qvc,qv->", J, drive, weight))
                )
                powers.append(dict(boundary=name, load_power=loss, drive_work=drive_work))
        return work[:, 0], saved, powers

    forcing, _, _ = physical(np.zeros(basis.count), driven=True)
    norm = np.linalg.norm(forcing / scale)
    if norm == 0:
        raise ValueError("This driven diagnostic requires nonzero current forcing.")
    # Geometry/coefficients are already cached; release dense native
    # scalar-coordinate maps before repeated current actions.
    del h, geometry

    def action(value):
        nonlocal actions
        result = physical(value / scale, driven=False)[0] / scale
        actions += 1
        if actions % 10 == 0:
            print("Complete current actions", actions, perf_counter() - started, flush=True)
        return result

    operator = LinearOperator((len(scale), len(scale)), matvec=action, dtype=float)
    seed = scale * initial

    def checkpoint(correction):
        value = seed + inverse @ correction
        residual, saved, powers = physical(value / scale, driven=True, save=True)
        row = dict(
            cycle=len(history) + 1,
            actions=actions,
            relative_work=float(np.linalg.norm(residual / scale) / norm),
            seconds=perf_counter() - started,
        )
        history.append(row)
        np.savez_compressed(
            parts / f"cycle-{len(history):02d}.npz",
            amplitudes=value / scale,
            scaled_residual=residual / scale,
            **saved,
        )
        (parts / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print("Complete current cycle", row, flush=True)

    print(
        "Prepared full current solve",
        dict(
            count=len(scale),
            max_inverse_condition=max(conditions),
            seconds=perf_counter() - started,
        ),
        flush=True,
    )
    # Right preconditioning minimizes the checked work residual, not
    # its image under the approximate inverse. Solve for a correction
    # to the preserved seed, with the original forcing-based tolerance.
    correction, info = gmres(
        operator @ inverse,
        -forcing / scale - operator @ seed,
        rtol=0,
        atol=args.tolerance * norm,
        restart=args.restart,
        maxiter=args.cycles,
        callback=checkpoint,
        callback_type="x",
    )
    value = seed + inverse @ correction
    alpha = value / scale
    residual, saved, powers = physical(alpha, driven=True, save=True)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        amplitudes=alpha,
        scale=scale,
        forcing=forcing,
        residual=residual,
        initial_balance_change=balance_change,
        **saved,
    )
    for name, sha in provenance.items():
        if digest(Path(name)) != sha:
            raise ValueError("Changed coupled-solve input: " + name)
    report = dict(
        scope=__doc__,
        options=options,
        provenance=provenance,
        sha256=digest(args.output.with_suffix(".npz")),
        geometry=parent["geometry"],
        parent_state_sha256=parent["sha256"],
        coordinate_system="orthogonal-fac-v1",
        current_basis=basis_options,
        initial_cap_projection=cap_projection,
        all_currents_free=True,
        both_boundary_scalars_free=True,
        dynamic_solve=False,
        full_model_accepted=False,
        count=len(alpha),
        solver_info=int(info),
        relative_work=float(np.linalg.norm(residual / scale) / norm),
        raw_relative_work=float(np.linalg.norm(residual) / np.linalg.norm(forcing)),
        history=history,
        actions=actions,
        powers=powers,
        preconditioner_conditions=conditions,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Completed coupled current solve",
        {k: report[k] for k in ("solver_info", "relative_work", "elapsed_seconds")},
        flush=True,
    )


if __name__ == "__main__":
    main()
