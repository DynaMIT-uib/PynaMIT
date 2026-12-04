"""Re-evaluate failed current samples without changing their state.

Read the original nonfinite work samples, retain their exact labels and
geometry, and vary only source quadrature. The stable same-chart Green
displacement changes arithmetic, not source points, weights or physics.
This diagnoses the preparation failure, not the full boundary solve.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady


def main():
    """Check failed checkpoint fields at several source orders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[16, 24, 32])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state, geometry, report = read_steady(args.steady)
    state["steady"][: int(state["trial_upper_interface_start"])] = 0
    field, rows, inputs = igrf_snapshot(), [], []
    started = perf_counter()
    for path in sorted(args.parts.glob("lower-*.npz")):
        with np.load(path) as saved:
            invalid = ~np.isfinite(saved["electric"]).all(axis=1)
            if not np.any(invalid):
                continue
            table = {
                k: saved[k][invalid]
                for k in ("points", "labels", "weights", "region", "leg", "surface_jacobian")
            }
        inputs.append(path)
        samples = []
        for order in args.orders:
            print(path.name, "source order", order, flush=True)
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                _, electric, components = boundary_values(
                    state,
                    geometry,
                    field,
                    table,
                    lower=True,
                    source_order=order,
                    cap_m=int(state["cap_longitude_degree"]),
                )
            if not np.isfinite(electric).all() or not np.isfinite(components).all():
                raise FloatingPointError(f"Nonfinite corrected samples in {path}")
            samples.append(
                dict(order=order, electric=electric.tolist(), components=components.tolist())
            )
        finest = np.asarray(samples[-1]["electric"])
        for sample in samples:
            sample["relative_change_from_finest"] = float(
                np.linalg.norm(np.asarray(sample["electric"]) - finest) / np.linalg.norm(finest)
            )
        row = dict(
            checkpoint=str(path),
            labels=table["labels"].tolist(),
            regions=table["region"].tolist(),
            legs=table["leg"].tolist(),
            samples=samples,
        )
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise ValueError("No nonfinite work samples found in the supplied checkpoints.")
    paths = [
        *inputs,
        args.parts / "inputs.json",
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                steady_sha256=report["sha256"],
                geometry_sha256=report["provenance"][report["geometry"]],
                free_lower_potential_zero=True,
                seconds=perf_counter() - started,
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
