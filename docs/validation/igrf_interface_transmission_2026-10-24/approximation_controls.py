"""Separate work quadrature from approximation in the synthetic audit.

Keep the finest saved trial and analytic inputs unchanged. Reintegrate
both the potential block and forcing, then re-solve and repeat the same
independent checks. This does not re-solve the physical FAC benchmark.
Save matrix and forcing changes separately: changing only one is not
a consistent control. Existing baseline evidence is read-only.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from approximation_check import check, exact_fields, meridians, resistance
from experiments.igrf.boundary_geometry import potential_boundary_modes
from scipy.linalg import cho_factor, cho_solve, solve
from steady_check import boundary_electric, igrf_snapshot, read_steady


def main():
    """Reintegrate unchanged nonpolynomial manufactured inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--rules", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    baseline = json.loads(args.baseline.read_text())
    last = baseline["rows"][-1]
    state = Path(last["state"])
    matrix_path = args.baseline.with_name(f"{args.baseline.stem}-n{last['intervals']}.npz")
    for path in (state, matrix_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != baseline["provenance"][str(path)]:
            parser.error(f"Changed baseline input: {path}")
    h, geometry, _ = read_steady(state)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    with np.load(matrix_path) as saved:
        D0, rhs0, c0 = (saved[k] for k in ("matrix", "forcing", "coefficients"))
    G = (D0 + D0.T) / 2
    factor = cho_factor(G)
    power = np.einsum("ik,ij,jk->k", c0, G, c0)
    field, rows, paths = igrf_snapshot(), [], []
    for rule in args.rules:
        started = perf_counter()
        order, longitudes = map(int, rule.split(":"))
        result = args.output.with_name(f"{args.output.stem}-q{order}-n{longitudes}.npz")
        if result.exists():
            parser.error(f"Evidence exists: {result}")
        D, rhs = np.zeros_like(D0), np.zeros_like(rhs0)
        for index, table in enumerate(
            meridians(trial, geometry, order=order, longitudes=longitudes)
        ):
            K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
            target = np.einsum(
                "pcd,pdk->pck", resistance(field, table["points"]), exact_fields(table)[1]
            )
            D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
            rhs += np.einsum("pci,pck,p->ik", K, target, table["weights"], optimize=True)
            if (index + 1) % 16 == 0:
                print("Approximation quadrature", rule, index + 1, flush=True)
        scale = np.sqrt(np.diag(D))
        coefficients = (
            solve(D / scale[:, None] / scale[None], rhs / scale[:, None]) / scale[:, None]
        )
        errors = {}
        for name, defect in (
            ("matrix_action", (D - D0) @ c0),
            ("forcing", rhs - rhs0),
            ("combined_equation", (D - D0) @ c0 - (rhs - rhs0)),
        ):
            errors[name] = np.sqrt(
                np.einsum("ik,ik->k", defect, cho_solve(factor, defect)) / power
            ).tolist()
        row = dict(
            order=order,
            longitudes=longitudes,
            relative_dual_errors=errors,
            **check(trial, geometry, coefficients),
        )
        row["seconds"] = perf_counter() - started
        np.savez_compressed(result, matrix=D, forcing=rhs, coefficients=coefficients)
        paths.append(result)
        rows.append(row)
        print("Quadrature result", json.dumps(row, allow_nan=False), flush=True)
    paths += [
        args.baseline,
        matrix_path,
        Path(__file__),
        Path(__file__).with_name("approximation_check.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = dict(baseline["provenance"])
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                baseline=str(args.baseline),
                state=str(state),
                rows=rows,
                provenance=provenance,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
