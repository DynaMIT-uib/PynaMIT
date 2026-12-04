"""Compare joined Poisson energy with independent current harmonics.

Use the identical physical current directions, geometry and radii
from a completed current_energy_resolution control. Save the full
mixed Gram, charge, independently integrated field energy and timings.
Alternatively integrate through the gap with --radial-order. Each
completed sphere is checkpointed; --resume checks the same inputs
and source hashes before reusing it. This covers all toroidal mixed
terms of the supplied current directions, not poloidal/potential
energy or total dynamic acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from scipy.sparse import csc_array
from scipy.sparse.linalg import cg
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import shell_current_source
from surface_form import poisson_operators


def main():
    """Keep the source fixed and expose Poisson trial errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--poisson-tolerance", type=float)
    radii = parser.add_mutually_exclusive_group()
    radii.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2])
    radii.add_argument("--radial-order", type=int)
    radii.add_argument("--radii", type=float, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.poisson_tolerance is not None and (
        not np.isfinite(args.poisson_tolerance) or args.poisson_tolerance <= 0
    ):
        parser.error("Use a positive finite Poisson tolerance.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a new output.")
    parts = args.output.with_suffix(".parts")
    if parts.exists() != args.resume:
        parser.error("Use --resume only with an existing partial control.")
    reference = json.loads(args.reference.read_text())
    state_path = Path(reference["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    if (
        hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        != state["provenance"][str(geometry_path)]
    ):
        parser.error("Changed geometry.")
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **reference["current_basis"])
    inputs = [args.reference, state_path, geometry_path]
    first = args.reference.with_suffix(".parts") / "shell-00.npz"
    if hashlib.sha256(first.read_bytes()).hexdigest() != reference["checkpoints"][str(first)]:
        parser.error("Changed current directions.")
    inputs.append(first)
    with np.load(first) as saved:
        amplitudes = saved["amplitudes"]
    maps = current.coordinates()
    maps = dict(
        maps,
        **{
            key: csc_array(maps[key] @ amplitudes) for key in ("regular", "logarithmic", "lifting")
        },
    )
    sources = [
        Path(__file__),
        Path(shell_current_source.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
    ]
    sources += [
        Path(__file__).parent / name
        for name in (
            "surface_form.py",
            "boundary_current.py",
            "closed_hodge_check.py",
            "circuit_sheet_work.py",
        )
    ]
    sources += [
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("experiments/igrf/surface_scalar.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs + sources}
    options = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"
    }
    manifest = dict(options=options, provenance=provenance)
    if args.resume:
        if json.loads((parts / "inputs.json").read_text()) != manifest:
            parser.error("Inputs, source code or integration settings changed.")
    else:
        parts.mkdir()
        (parts / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = [(i, reference["results"][i]) for i in args.indices]
    weights = None
    if args.radii is not None:
        rows = list(enumerate(dict(radius=r) for r in args.radii))
    if args.radial_order is not None:
        if args.radial_order < 1:
            parser.error("The radial integration order must be positive.")
        z, w = roots_legendre(args.radial_order)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        weights = np.sqrt(OUTER - INNER) * t * w
        rows = list(enumerate(dict(radius=r) for r in OUTER - t**2))
    started, results, grams = perf_counter(), [], []
    for index, row in rows:
        checkpoint = parts / f"shell-{index:03d}.json"
        if checkpoint.exists():
            result = json.loads(checkpoint.read_text())
            path = checkpoint.with_suffix(".npz")
            if hashlib.sha256(path.read_bytes()).hexdigest() != result["sha256"]:
                raise ValueError("Changed shell checkpoint: " + str(path))
            with np.load(path) as saved:
                grams.append(saved["gram"])
            results.append(result)
            print("Reused shell", index, flush=True)
            continue
        radius = row["radius"]
        before = perf_counter()
        rule = args.intervals, args.m, args.longitudes, args.order
        iterative = args.poisson_tolerance is not None
        source = shell_current_source(geometry, maps, radius, rule)
        if iterative:
            operator, preconditioner, storage = poisson_operators(source.form)
        else:
            source.form.factor()
            storage = dict(factor_bytes=source.form.factorization.nbytes)
        preparation = perf_counter() - before
        identity = np.eye(amplitudes.shape[1])
        before = perf_counter()
        rhs, charge = source.source_rhs(identity)
        counts, residuals = [], []
        if iterative:
            loads = rhs[..., : len(identity)].reshape(-1, len(identity)).copy()
            loads[source.form.fixed] = 0
            potentials = []
            for load in loads.T:
                count = []
                value, info = cg(
                    operator,
                    load,
                    M=preconditioner,
                    rtol=args.poisson_tolerance,
                    atol=0,
                    maxiter=120,
                    callback=lambda x, c=count: c.append(None),
                )
                if info != 0:
                    raise ArithmeticError(f"Surface Poisson CG failed: info={info}")
                counts.append(len(count))
                residuals.append(
                    float(np.linalg.norm(operator @ value - load) / np.linalg.norm(load))
                )
                potentials.append(value)
            potential = np.column_stack(potentials).reshape(*source.form.shape, len(identity))
        else:
            potential = source.form.solve(rhs[..., : len(identity)])
        gram = source.source_adjoint(
            np.concatenate((potential, np.zeros_like(potential)), axis=-1)
        )
        action_seconds = perf_counter() - before
        gradient = source.form.gradient(potential)
        physical = np.einsum(
            "qvcf,qvcg,qv->fg", gradient, gradient, source.form.weights, optimize=True
        )
        scale = np.sqrt(np.diag(physical))
        result = dict(
            index=index,
            radius=radius,
            preparation_seconds=preparation,
            action_seconds=action_seconds,
            scalar_shape=source.form.shape,
            factor_bytes=storage["factor_bytes"],
            iterative_storage=storage if iterative else None,
            poisson_iterations=counts,
            recomputed_poisson_relative_residuals=residuals,
            quadrature_points=source.form.weights.size,
            area_relative_error=float(source.form.weights.sum() / (4 * np.pi * radius**2) - 1),
            charge=charge.tolist(),
            energy_diagonal=np.diag(gram).tolist(),
            physical_field_gram_relative_difference=float(
                np.linalg.norm(physical - gram) / np.linalg.norm(gram)
            ),
            field_work_unit_diagonal_maximum_difference=float(
                np.max(abs((physical - gram) / scale[:, None] / scale[None, :]))
            ),
            raw_relative_asymmetry=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        )
        if "energy_diagonal" in row:
            result["harmonic_deficits"] = (
                1 - np.asarray(row["energy_diagonal"]) / np.diag(gram)
            ).tolist()
        path = checkpoint.with_suffix(".npz")
        np.savez_compressed(path, gram=gram, physical_gram=physical)
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        results.append(result)
        grams.append(gram)
        print(
            f"Completed shell {index}: r={radius:.12g}, "
            f"preparation={preparation:.1f}s, action={action_seconds:.1f}s, "
            f"field/work error={result['physical_field_gram_relative_difference']:.3g}",
            flush=True,
        )
        del source, rhs, potential, gradient
        if iterative:
            del operator, preconditioner
    for p, expected in provenance.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed input: " + p)
    integrated = {} if weights is None else dict(gap_gram=np.einsum("r,rij->ij", weights, grams))
    np.savez_compressed(
        args.output.with_suffix(".npz"), grams=grams, amplitudes=amplitudes, **integrated
    )
    report = dict(
        scope=__doc__,
        options=options,
        results=results,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        state_sha256=reference["state_sha256"],
        probes=reference["probes"],
        radial_weights=None if weights is None else weights.tolist(),
        toroidal_gap_energy_diagonal=(
            None if weights is None else np.diag(integrated["gap_gram"]).tolist()
        ),
        elapsed_seconds=perf_counter() - started,
        full_current_energy=False,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
