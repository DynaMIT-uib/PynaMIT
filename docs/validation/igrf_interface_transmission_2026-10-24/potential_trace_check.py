"""Compare the actual boundary potentials with their SH continuation.

Keep the saved physical fields fixed. Vary harmonic cutoff separately
from integration accuracy. Scalar moments independently check the
gradient projection; reconstructed tangential fields measure its tail.
The spherical continuation and Green energy identity are not a claim
that a finite SH expansion equals the unprojected boundary field.

This control covers free lower/upper potentials, not current-tied
potentials, FAC energy or a new coupled trajectory.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    upper_potential_traces,
)
from experiments.igrf.surface_scalar import splines
from kompe import SHBasis
from kompe.math import as_linear_map
from lower_work_fields import digest
from magnetic_energy import free_potential_harmonics, potential_trace_quadrature
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def boundary_trace_check(trial, geometry, amplitudes, *, lower, degrees, order, longitudes):
    """Check projection against values and finer field quadrature.

    The unresolved H1 norm bounds the omitted free magnetic energy:
    a/(2L+3) for a lower jump, R/(L+2) for an upper regular potential.
    These are bounds only when the moments and H1 integral are accurate;
    the report therefore retains the signed tail and separate rules.
    No negative numerical tail is clipped or turned into an acceptance.
    """
    basis = SHBasis(max(degrees), max(degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    projected = free_potential_harmonics(
        trial,
        geometry,
        basis,
        lower=lower,
        order=order,
        longitudes=longitudes,
        amplitudes=amplitudes,
    )
    if lower:
        coordinates = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    else:
        coordinates = as_linear_map(trial["upper_potential_coordinates"]) @ amplitudes
    radius = INNER if lower else OUTER
    rule = potential_trace_quadrature(
        trial, geometry, max(degrees), lower=lower, order=order + 2, longitudes=longitudes + 16
    )
    scalar_moments = np.zeros_like(projected)
    gradient_gram = np.zeros((amplitudes.shape[1],) * 2)
    differences = np.zeros((len(degrees), amplitudes.shape[1]))
    for start in range(0, len(rule["points"]), 128):
        table = {k: v[start : start + 128] for k, v in rule.items()}
        if lower:
            scalar, gradient = lower_potential_traces(
                trial, geometry, table, trial["projection"], coefficients=coordinates
            )
        else:
            scalar, gradient = upper_potential_traces(trial, geometry, table)
            scalar, gradient = scalar @ coordinates, gradient @ coordinates
        _, _, Y, G = spherical_arrays(table["points"], basis)
        weights = table["weights"]
        scalar_moments += Y.T @ (weights[:, None] * scalar)
        gradient_gram += np.einsum("pci,pcj,p->ij", gradient, gradient, weights)
        for i, degree in enumerate(degrees):
            selected = ell <= degree
            residual = gradient - G[..., selected] @ projected[selected] / radius
            differences[i] += np.einsum("pci,pci,p->i", residual, residual, weights)
    scalar_projection = scalar_moments / (radius**2 * norm[:, None])
    measure = norm * ell * (ell + 1)
    projection_difference = np.sqrt(
        np.sum(measure[:, None] * (scalar_projection - projected) ** 2, axis=0)
        / np.diag(gradient_gram)
    )
    rows = []
    for i, degree in enumerate(degrees):
        selected = ell <= degree
        C, n, N = projected[selected], ell[selected], norm[selected]
        h1_resolved = C.T @ ((n * (n + 1) * N)[:, None] * C)
        h1_tail = gradient_gram - h1_resolved
        multiplier = INNER * n * (n + 1) / (2 * n + 1) if lower else OUTER * n
        gram = C.T @ ((N * multiplier)[:, None] * C)
        bound = INNER / (2 * degree + 3) if lower else OUTER / (degree + 2)
        rows.append(
            dict(
                degree=degree,
                tangential_relative_l2_error=np.sqrt(
                    differences[i] / np.diag(gradient_gram)
                ).tolist(),
                gradient_tail_fraction=(np.diag(h1_tail) / np.diag(gradient_gram)).tolist(),
                free_magnetic_gram=gram.tolist(),
                conditional_energy_tail_bound_relative_to_retained=(
                    bound * np.diag(h1_tail) / np.diag(gram)
                ).tolist(),
            )
        )
    return (
        dict(
            projection_order=order,
            projection_longitudes=longitudes,
            observation_order=order + 2,
            observation_longitudes=longitudes + 16,
            scalar_vs_gradient_projection_relative=projection_difference.tolist(),
            native_gradient_gram=gradient_gram.tolist(),
            records=rows,
        ),
        projected,
        scalar_projection,
    )


def main():
    """Measure continuation error without changing the saved field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--degrees", nargs="+", type=int, default=[24, 48, 72])
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--boundary", choices=["both", "lower", "upper"], default="both")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    started = perf_counter()
    parent = json.loads(args.steady.with_suffix(".json").read_text())
    geometry_path = Path(parent["geometry"])
    if (
        digest(args.steady) != parent["sha256"]
        or digest(geometry_path) != parent["provenance"][str(geometry_path)]
    ):
        raise ValueError("Changed saved state or geometry.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(free_potential_harmonics.__code__.co_filename),
        Path(lower_potential_traces.__code__.co_filename),
        Path(splines.__code__.co_filename),
        Path(chart_quadrature.__code__.co_filename),
        Path(load_tube_geometry.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in paths}
    executed_source = Path(__file__).read_text()
    geometry = load_tube_geometry(geometry_path)
    with np.load(args.steady) as saved:
        # The upper-only check needs no lower coordinate matrix or FAC
        # arrays. Read only the physical trace being tested.
        names = [k for k in saved.files if k.startswith("trial_")]
        if args.boundary == "upper":
            names = [k for k in names if k.startswith("trial_upper_")]
        trial = {k.removeprefix("trial_"): saved[k] for k in names}
        state = saved["steady"]
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    results, arrays = {}, {}
    for name, selected in (("lower", slice(0, lower)), ("upper", slice(lower, first))):
        if args.boundary not in ("both", name):
            continue
        report, gradient, scalar = boundary_trace_check(
            trial,
            geometry,
            state[selected, None],
            lower=name == "lower",
            degrees=args.degrees,
            order=args.order,
            longitudes=args.longitudes,
        )
        results[name] = report
        arrays[name + "_gradient_projection"] = gradient
        arrays[name + "_scalar_projection"] = scalar
        print(name, json.dumps(report), "seconds", perf_counter() - started, flush=True)
    arrays["degrees"] = np.asarray(SHBasis(max(args.degrees), max(args.degrees)).n)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed trace-check input: {path}")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                changes_solution=False,
                state_sha256=parent["sha256"],
                geometry=parent["geometry"],
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                results=results,
                elapsed_seconds=perf_counter() - started,
                provenance=provenance,
                sha256=digest(args.output.with_suffix(".npz")),
                executed_source=executed_source,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
