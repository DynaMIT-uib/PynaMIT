"""Test surface Poisson without the large band factor.

The exact quadrature action uses FFTs for the existing real Fourier
trial. Longitude-averaged diagonal metric terms supply a preconditioner,
not an approximate physical operator. Compare with the direct factor
before considering this experimental path for full-gap energy actions.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg
from surface_form import poisson_operators


def main():
    """Compare physical source directions with the direct inverse."""
    from current_basis import CurrentBasis
    from scipy.sparse import csc_array
    from scripts.tools.check_igrf_tube_field import load_tube_geometry
    from shell_current import shell_current_source

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--probes", type=int, nargs="+", default=[1, 9, 11, 17])
    parser.add_argument("--intervals", type=int, default=192)
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--longitudes", type=int, default=288)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--maxiter", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a new output.")
    reference = json.loads(args.reference.read_text())
    state_path = Path(reference["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    first = args.reference.with_suffix(".parts") / "shell-00.npz"
    for path, expected in (
        (geometry_path, state["provenance"][str(geometry_path)]),
        (first, reference["checkpoints"][str(first)]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Changed validation input: " + str(path))
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **reference["current_basis"])
    with np.load(first) as saved:
        amplitudes = saved["amplitudes"][:, args.probes]
    maps = current.coordinates()
    maps = dict(
        maps, **{k: csc_array(maps[k] @ amplitudes) for k in ("regular", "logarithmic", "lifting")}
    )
    before = perf_counter()
    source = shell_current_source(
        geometry,
        maps,
        reference["results"][args.index]["radius"],
        (args.intervals, args.m, args.longitudes, args.order),
    )
    source.form.factor()
    direct_preparation = perf_counter() - before
    form = source.form
    rhs = source.source_rhs(np.eye(len(args.probes)))[0][..., : len(args.probes)]
    rhs = rhs.reshape(-1, len(args.probes))
    rhs[form.fixed] = 0
    before = perf_counter()
    direct = form.solve(rhs).reshape(rhs.shape)
    direct_seconds = perf_counter() - before
    before = perf_counter()
    A, M, storage = poisson_operators(form)
    iterative_preparation = perf_counter() - before
    before = perf_counter()
    exact_action = A @ direct
    action_seconds = perf_counter() - before
    results, solutions = [], []
    for i, probe in enumerate(args.probes):
        residuals = []
        before = perf_counter()
        solved, info = cg(
            A,
            rhs[:, i],
            M=M,
            rtol=args.rtol,
            atol=0,
            maxiter=args.maxiter,
            callback=lambda x, counts=residuals: counts.append(None),
        )
        elapsed = perf_counter() - before
        residual = A @ solved - rhs[:, i]
        error = solved - direct[:, i]
        result = dict(
            probe=probe,
            info=info,
            iterations=len(residuals),
            seconds=elapsed,
            residual=float(np.linalg.norm(residual) / np.linalg.norm(rhs[:, i])),
            relative_energy_error=float(
                np.sqrt((error @ (A @ error)) / (direct[:, i] @ exact_action[:, i]))
            ),
            source_energy_difference=float(rhs[:, i] @ error / (rhs[:, i] @ direct[:, i])),
        )
        print(json.dumps(result), flush=True)
        results.append(result)
        solutions.append(solved)
    inputs = [
        args.reference,
        state_path,
        geometry_path,
        first,
        Path(__file__),
        Path(shell_current_source.__code__.co_filename),
        Path(form.__class__.__init__.__code__.co_filename),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        direct=direct,
        iterative=np.column_stack(solutions),
        rhs=rhs,
        direct_action=exact_action,
    )
    report = dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        state_sha256=reference["state_sha256"],
        direct_preparation_seconds=direct_preparation,
        direct_solve_seconds=direct_seconds,
        direct_factor_bytes=form.factorization.nbytes,
        iterative_preparation_seconds=iterative_preparation,
        exact_action_seconds=action_seconds,
        direct_equation_relative_residual=float(
            np.linalg.norm(exact_action - rhs) / np.linalg.norm(rhs)
        ),
        storage=storage,
        results=results,
        adopted=False,
        full_model_accepted=False,
    )
    report["sha256"] = hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
