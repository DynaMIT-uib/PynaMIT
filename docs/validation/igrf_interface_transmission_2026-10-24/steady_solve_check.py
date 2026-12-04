"""Separate linear-solve arithmetic from physical closure errors.

Re-solve the SAME full Hall-coupled D x = -f after invertible diagonal
equilibration. Compare coefficients, the physical dissipation norm and
direct boundary fields. Do not regularize, discard modes, change the
saved state or interpret its algebraic residual as a Faraday check.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs
from scripts.tools.check_igrf_tube_field import tube_jacobian
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady


def main():
    """Check one solved state without replacing it or its operators."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--reverse-order",
        action="store_true",
        help="Reverse equations and unknowns together to test factorization sensitivity.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite numerical evidence.")
    h, geometry, parent = read_steady(args.steady)
    if "steady" not in h or str(h.get("lower_source_representation", "")) != "direct-green":
        parser.error("Use a solved direct-source state, not a basis checkpoint.")
    started = perf_counter()
    with np.load(args.steady) as saved:
        D, f = saved["D"], saved["f"]
    state = h["steady"]
    scale = np.sqrt(np.diag(D))
    scaled_D = D / scale[:, None] / scale[None, :]
    matrix = scaled_D[::-1, ::-1] if args.reverse_order else scaled_D
    rhs = (-f / scale)[::-1] if args.reverse_order else -f / scale
    factor, pivots = lu_factor(matrix)
    solution = lu_solve((factor, pivots), rhs)
    equilibrated = (solution[::-1] if args.reverse_order else solution) / scale
    reciprocal_condition, info = get_lapack_funcs("gecon", (scaled_D,))(
        factor, np.linalg.norm(scaled_D, 1)
    )
    if info != 0:
        raise ArithmeticError(f"LAPACK condition estimate failed: {info}")
    change = equilibrated - state
    dissipation = float(state @ D @ state)
    change_dissipation = float(change @ D @ change)
    if dissipation <= 0 or change_dissipation < 0:
        raise ArithmeticError("Nonpositive physical dissipation; do not clip its norm.")
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=parent["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        method="s=sqrt(diag(D)); solve (D/s[:,None]/s[None,:]) y=-f/s; restore coordinate order; x=y/s",
        scaled_reciprocal_condition_estimate=float(reciprocal_condition),
        relative_coefficient_change=float(np.linalg.norm(change) / np.linalg.norm(state)),
        relative_dissipation_norm_change=float(np.sqrt(change_dissipation / dissipation)),
        original_relative_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        equilibrated_relative_residual=float(
            np.linalg.norm(D @ equilibrated + f) / np.linalg.norm(f)
        ),
        boundary_probes=[],
    )
    print(
        "Arithmetic comparison",
        {k: v for k, v in report.items() if k.startswith("relative_")},
        flush=True,
    )
    field = igrf_snapshot()
    # Use fixed probes from the boundary audit, including the earlier
    # near-grazing stress location. This compares coefficient-to-field
    # evaluations, not source or spatial-representation convergence.
    for lower in (True, False):
        blocks = []
        for region, angles in (("closed", [0.35, 1.54]), ("cap", [0.00375, 0.4, 1.1])):
            if region == "closed" and not lower:
                continue
            angle, longitude = np.meshgrid(angles, [0.7, 2.7, 4.6], indexing="ij")
            labels = np.column_stack(
                (angle.ravel(), longitude.ravel(), np.full(angle.size, lower))
            )
            points, _ = tube_jacobian(geometry[region], labels)
            for leg in (0, 1):
                blocks.append(
                    dict(
                        points=points[:, leg],
                        labels=labels,
                        region=np.full(len(labels), int(region == "cap")),
                        leg=np.full(len(labels), leg),
                    )
                )
        table = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        K, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=lower,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
        )
        delta_K, _, parts = boundary_values(
            dict(h, steady=change),
            geometry,
            field,
            table,
            lower=lower,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
        )
        # The fixed drive is unchanged, so it is NOT part of delta E.
        # Sum homogeneous components directly rather than subtracting
        # two fields that both contain the much larger drive.
        delta_E = parts[..., :-1].sum(axis=-1)
        for index in range(len(E)):
            norm_E, norm_K = np.linalg.norm(E[index]), np.linalg.norm(K[index])
            report["boundary_probes"].append(
                dict(
                    lower=lower,
                    region=int(table["region"][index]),
                    leg=int(table["leg"][index]),
                    angle=float(table["labels"][index, 0]),
                    longitude=float(table["labels"][index, 1]),
                    electric=E[index].tolist(),
                    electric_change=delta_E[index].tolist(),
                    relative_electric_change=float(np.linalg.norm(delta_E[index]) / norm_E)
                    if norm_E
                    else None,
                    relative_load_change=float(np.linalg.norm(delta_K[index]) / norm_K)
                    if norm_K
                    else None,
                )
            )
        print("Direct field comparison complete", "lower" if lower else "upper", flush=True)
    root = Path(__file__).parent
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        root / "steady_check.py",
        root / "sources.py",
        *[Path("experiments/igrf/boundary_geometry.py")],
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    report["provenance"] = {}
    for path in paths:
        with path.open("rb") as stream:
            report["provenance"][str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    report["elapsed_seconds"] = perf_counter() - started
    report["executed_source"] = Path(__file__).read_text()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved arithmetic check", args.output, flush=True)


if __name__ == "__main__":
    main()
