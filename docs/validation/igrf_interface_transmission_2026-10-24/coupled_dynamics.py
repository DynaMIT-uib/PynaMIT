"""Full-state response from a verified coupled steady solution.

Prepare H and W on (FAC/sheets, lower free scalar, upper free scalar).
Keep the physical spaces and boundary laws of the saved steady solve.
Numerical energy controls are explicit in one JSON file. Check the
reconstructed steady work before applying a step in the upper drive.

Inverse-work response directions avoid repeatedly solving H systems.
Each completed H product is saved separately for later time refinement.
The saved trajectory includes both independent potentials and their
rates. Temporal residuals and physical boundary power are checked on
that trajectory; independent magnetic/ribbon/interface checks remain
mandatory. This driver alone never declares full model acceptance.

Large prepared geometry/metrics are read-only, disk-backed scratch.
The temporary directory is removed on normal exit or Python exception;
source, input evidence and direction/trajectory checkpoints remain.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from coupled_energy import assemble_energy
from coupled_time import projected_response, response_directions
from coupled_work import assemble_work, prepare_boundary, solve_boundary_work
from current_basis import CurrentBasis
from current_preconditioning import current_schur_inverse
from experiments.igrf.current_harmonics import radial_current_operator, shell_current_operator
from experiments.igrf.spectral_energy import radial_energy_blocks
from fractional_igrf_check import sphere_form
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import shell_toroidal_form
from steady_check import igrf_snapshot


def prepare_energy(geometry, coordinates, boundaries, scalars, controls, storage):
    """Cache fixed integrals while retaining every state direction."""
    from scipy.special import roots_legendre

    started = perf_counter()
    tor = controls["toroidal"]
    z, w = roots_legendre(tor["radial_order"])
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    T = []
    for i, (radius, weight) in enumerate(
        zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True)
    ):
        energy, source = shell_toroidal_form(
            geometry,
            coordinates,
            radius,
            (tor["intervals"], tor["m"], tor["longitudes"], tor["order"]),
            degree=tor["degree"],
            poisson_rtol=tor["rtol"],
            metric_path=storage / f"toroidal-metric-{i:03d}.npy",
        )
        T.append(weight * energy)
        del source
        if i % 8 == 0 or i + 1 == len(t):
            print("Toroidal preparation", i + 1, len(t), perf_counter() - started, flush=True)
            if shutil.disk_usage(storage).free < 3 * 2**30:
                raise OSError("Less than 3 GiB remain; stop before exhausting scratch storage.")
    toroidal = sum(T[1:], T[0])
    pol = controls["poloidal"]
    harmonics = SHBasis(pol["degree"], pol["degree"], legendre_method="scipy")
    nr = pol["radial_order"]
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    shells = []
    for i, radius in enumerate(OUTER - t**2):
        shell, _ = shell_current_operator(
            geometry,
            harmonics,
            radius,
            coordinates,
            order=pol["source_order"],
            longitudes=pol["longitudes"],
            method=pol["method"],
            storage=storage / f"poloidal-source-{i:03d}",
        )
        shells.append(shell)
        if i % 8 == 0 or i + 1 == nr:
            print("Poloidal preparation", i + 1, nr, perf_counter() - started, flush=True)
            if shutil.disk_usage(storage).free < 3 * 2**30:
                raise OSError("Less than 3 GiB remain; stop before exhausting scratch storage.")
    currents = radial_current_operator(shells)
    blocks = radial_energy_blocks(
        np.unique(harmonics.n),
        nr,
        green_order=pol["green_order"],
        energy_order=pol["energy_order"],
    )
    auxiliary, projections = [], []
    for upper, boundary in enumerate(boundaries):
        for key, forms in (("scalar_self", auxiliary), ("scalar_projection", projections)):
            rule = controls[key]
            forms.append(
                sphere_form(
                    geometry,
                    upper=bool(upper),
                    intervals=rule["intervals"],
                    m=(boundary.form.width - 1) // 2,
                    degree=boundary.form.degree,
                    order=rule["order"],
                    longitudes=rule["longitudes"],
                )
            )
    H, Q = assemble_energy(
        boundaries,
        scalars,
        auxiliary,
        projections,
        harmonics,
        currents,
        blocks,
        toroidal=toroidal,
        resolvent_order=controls["scalar_self"]["resolvent_order"],
        rtol=controls["scalar_self"]["rtol"],
        harmonic_method=pol["method"],
    )
    print("Complete mass prepared", H.shape, perf_counter() - started, flush=True)
    return H, Q


def boundary_observations(boundaries, scalars, tensors, drives, states, rates, drive_scale):
    """Physical fields/power, not a pairing with the assembled W."""
    nc, nt = boundaries[0].count, states.shape[1]
    offset, arrays, powers = nc, {}, []
    for name, boundary, scalar, R, drive in zip(
        ("lower", "upper"), boundaries, scalars, tensors, drives, strict=True
    ):
        free = np.setdiff1d(np.arange(np.prod(scalar.shape)), scalar.fixed)
        chi = np.zeros((np.prod(scalar.shape), 2 * nt))
        chi[free] = np.c_[states[offset : offset + len(free)], rates[offset : offset + len(free)]]
        chi = chi.reshape(*scalar.shape, 2 * nt)
        source, charge, power = [], [], []
        for j in range(nt):
            columns = np.array([j, nt + j])
            J, psi, net = boundary.current(np.c_[states[:nc, j], rates[:nc, j]])
            J += scalar.gradient(chi[..., columns], rotated=True)
            E = R @ J[..., :1]
            if drive is not None:
                E += drive_scale * drive[..., None]
            power.append(
                float(np.einsum("qvc,qvc,qv->", J[..., 0], E[..., 0], boundary.form.weights))
            )
            source.append(psi.reshape(*boundary.form.shape, 2, 2))
            charge.append(net)
        arrays[name + "_source"] = np.stack(source, axis=-1)
        arrays[name + "_charge"] = np.stack(charge, axis=-1)
        arrays[name + "_scalar"] = chi[..., :nt]
        arrays[name + "_scalar_rate"] = chi[..., nt:]
        powers.append(power)
        offset += len(free)
    return arrays, np.asarray(powers)


def main():
    """Preserve evidence with explicit numerical controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dimension", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if (args.output.exists() and not args.resume) or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a new output.")
    if parts.exists() != args.resume or args.dimension < 1:
        parser.error("Use positive dimension and --resume only with existing partial evidence.")
    controls = json.loads(args.controls.read_text())
    times, multiplier = np.asarray(controls["times"]), controls["drive_scale"]
    if times[0] != 0 or np.any(np.diff(times) <= 0) or multiplier == 1:
        parser.error("Use increasing times starting at zero and a nonzero drive change.")
    if shutil.disk_usage(parts.parent).free < controls["scratch_budget_gib"] * 2**30:
        parser.error("Insufficient free space for the explicitly budgeted scratch preparation.")
    provenance = {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    if (
        hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        != report["provenance"][str(geometry_path)]
    ):
        raise ValueError("The physical geometry has changed since the steady solve.")
    # Split at the preparation's actual source breakpoints, not a new
    # set inferred from the scalar coefficient count.
    preparation_path = Path(report["options"]["steady"])
    preparation_hash = hashlib.sha256(preparation_path.read_bytes()).hexdigest()
    if preparation_hash != report["provenance"][str(preparation_path)]:
        raise ValueError("Changed lower-source quadrature preparation.")
    provenance[str(preparation_path)] = preparation_hash
    with np.load(preparation_path) as preparation:
        lower_source_geometry = {
            key: preparation[key]
            for key in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if key in preparation
        }
    # Capture the complete experimental numerical source tree, not
    # unrelated results or old source archives. Resume requires it
    # unchanged; no dynamically selected implementation is imported.
    sources = list(Path(__file__).parent.glob("*.py"))
    sources += list(Path("experiments/igrf").glob("*.py"))
    sources += list(Path("scripts/tools").glob("check_igrf_*.py"))
    sources += [
        Path("src/pynamit/simulation/electrodynamics/ionospheric_closure.py"),
        geometry_path,
        args.controls,
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    manifest = dict(solve=str(args.solve), controls=controls, provenance=provenance)
    units = dict(
        time="s",
        reference_radius_m=REFERENCE_RADIUS_M,
        magnetic_scale_T=MAGNETIC_SCALE_T,
        mass="Integral of dimensionless |b|^2 over gap plus lower ball; no 1/2 or mu0 factor",
        energy_rate_and_power="Multiply by magnetic_scale_T^2 * reference_radius_m^3 / mu0 for watts",
    )
    if args.resume:
        if json.loads((parts / "inputs.json").read_text()) != manifest:
            raise ValueError("Changed physical input, numerical source or controls.")
    else:
        parts.mkdir()
        (parts / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    started = perf_counter()
    geometry = load_tube_geometry(geometry_path)
    basis = CurrentBasis(geometry, **report["current_basis"])
    primitive = basis.coordinates(primitive=True)
    boundaries, scalars, tensors, drives = [], [], [], []
    options, field = report["options"], igrf_snapshot()
    for upper, name in enumerate(("lower", "upper")):
        b, s, R, drive = prepare_boundary(
            lower_source_geometry,
            geometry,
            primitive,
            field,
            upper=bool(upper),
            source_rule=options[name + "_source"],
            scalar_rule=options[name + "_scalar"],
        )
        boundaries.append(b)
        scalars.append(s)
        tensors.append(R)
        drives.append(drive)
        print("Prepared boundary", name, perf_counter() - started, flush=True)
    current_inverse, current_scale, conditions = current_schur_inverse(basis, boundaries, tensors)
    for boundary in boundaries:
        boundary.transform(basis.embedding)
    del primitive
    W, forcing, inverse, scale = assemble_work(
        boundaries, scalars, tensors, drives, current_inverse, current_scale
    )
    seed = np.concatenate(
        [
            saved["amplitudes"],
            *(
                saved[name + "_scalar"].ravel()[np.setdiff1d(np.arange(np.prod(s.shape)), s.fixed)]
                for name, s in zip(("lower", "upper"), scalars, strict=True)
            ),
        ]
    )
    steady_residual = W @ seed + forcing
    forcing_norm = np.linalg.norm(forcing / scale)
    steady_error = np.linalg.norm(steady_residual / scale) / forcing_norm
    baseline = dict(
        relative_steady_work=float(steady_error),
        current_count=basis.count,
        state_count=len(seed),
        max_current_preconditioner_condition=max(conditions),
        seconds=perf_counter() - started,
    )
    attempt = len(list(parts.glob("steady-reconstruction-*.json")))
    (parts / f"steady-reconstruction-{attempt:02d}.json").write_text(
        json.dumps(baseline, indent=2) + "\n"
    )
    print("Verified steady reconstruction", baseline, flush=True)
    if steady_error > controls["steady_tolerance"]:
        raise ArithmeticError(
            "The rebuilt full boundary work does not match the saved steady solution."
        )
    work_history_path = parts / "work-solves.json"
    solve_history = (
        json.loads(work_history_path.read_text())
        if args.resume and work_history_path.exists()
        else []
    )

    def solve_work(rhs):
        before, iterations = perf_counter(), 0

        def progress(error):
            nonlocal iterations
            iterations += 1
            if iterations == 1 or iterations % 10 == 0:
                row = dict(
                    solve=len(solve_history) + 1,
                    status="running",
                    iterations=iterations,
                    iterative_relative_residual=error,
                    seconds=perf_counter() - before,
                )
                (parts / "work-progress.json").write_text(json.dumps(row, indent=2) + "\n")
                print("Work inverse progress", row, flush=True)

        value, row = solve_boundary_work(
            W, inverse, scale, rhs, **controls["work_solver"], callback=progress
        )
        row["seconds"] = perf_counter() - before
        solve_history.append(row)
        work_history_path.write_text(json.dumps(solve_history, indent=2) + "\n")
        (parts / "work-progress.json").write_text(
            json.dumps(
                dict(
                    row, solve=len(solve_history), status="failed" if row["info"] else "finished"
                ),
                indent=2,
            )
            + "\n"
        )
        print(
            "Full work inverse",
            {k: v for k, v in row.items() if k != "iterative_residuals"},
            flush=True,
        )
        if row["info"]:
            raise ArithmeticError("Full-state boundary-work solve failed its recomputed residual.")
        return value

    initial = (1 - multiplier) * seed
    history, prepared = [], None
    if args.resume:
        columns = []
        for path in sorted(parts.glob("direction-*.npz")):
            row = json.loads(path.with_suffix(".json").read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Changed response direction: " + str(path))
            with np.load(path) as values:
                columns.append([values[k] for k in ("V", "HV", "WV")])
            history.append(row)
        if columns:
            prepared = tuple(np.column_stack(x) for x in zip(*columns, strict=True))
        if len(history) >= args.dimension:
            raise ValueError("Choose a larger dimension for continuation.")
    with TemporaryDirectory(prefix="operators-", dir=parts) as scratch:
        H, _ = prepare_energy(
            geometry, basis.coordinates(), boundaries, scalars, controls["energy"], Path(scratch)
        )
        for V, HV, WV in response_directions(
            H, W, solve_work, initial, scale, args.dimension, prepared=prepared
        ):
            dimension = V.shape[1]
            path = parts / f"direction-{dimension:03d}.npz"
            np.savez_compressed(path, V=V[:, -1], HV=HV[:, -1], WV=WV[:, -1])
            displacement, rates, defect, mass, work, magnetic_work = projected_response(
                V, HV, WV, initial, scale, times
            )
            states = multiplier * seed[:, None] + displacement
            defect += multiplier * steady_residual[:, None]
            errors = np.linalg.norm(defect / scale[:, None], axis=0) / (
                abs(1 - multiplier) * forcing_norm
            )
            row = dict(
                dimension=dimension,
                relative_temporal_residual=errors.tolist(),
                mass_reciprocity=float(np.linalg.norm(mass - mass.T) / np.linalg.norm(mass)),
                minimum_energy_eigenvalue=float(np.linalg.eigvalsh((mass + mass.T) / 2).min()),
                seconds=perf_counter() - started,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            path.with_suffix(".json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            history.append(row)
            print("Full-state temporal control", row, flush=True)
            if dimension % controls["save_every"] == 0 or dimension == args.dimension:
                arrays, power = boundary_observations(
                    boundaries, scalars, tensors, drives, states, rates, multiplier
                )
                energy_rate = np.sum(states * magnetic_work, axis=0)
                checkpoint = parts / f"trajectory-{dimension:03d}.npz"
                np.savez_compressed(
                    checkpoint,
                    times=times,
                    state=states,
                    rate=rates,
                    amplitudes=states[: basis.count],
                    amplitude_rates=rates[: basis.count],
                    boundary_power=power,
                    energy_rate=energy_rate,
                    **arrays,
                )
                check = dict(
                    row,
                    sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    geometry=report["geometry"],
                    current_basis=report["current_basis"],
                    options=options,
                    controls=controls,
                    units=units,
                    state_order=["FAC/sheets", "lower free scalar", "upper free scalar"],
                    source_axes="node, Fourier, CF/DF, value/rate, time",
                    boundary_power=power.tolist(),
                    energy_rate=energy_rate.tolist(),
                    signed_energy_balance=(energy_rate + power.sum(axis=0)).tolist(),
                    provenance=provenance,
                    full_model_accepted=False,
                )
                checkpoint.with_suffix(".json").write_text(
                    json.dumps(check, indent=2, allow_nan=False) + "\n"
                )
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Source or input changed during the calculation: " + path)
    result = dict(
        scope=__doc__,
        steady=baseline,
        history=history,
        work_solves=solve_history,
        controls=controls,
        units=units,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
    )
    # Immutable completion records preserve earlier refinements. The
    # requested output is only the latest summary of this same run.
    completed = parts / f"completed-{len(history):03d}.json"
    with completed.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
