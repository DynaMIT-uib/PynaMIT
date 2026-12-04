"""Check upper potential-test work against an exact scalar gradient.

The full-sphere integral of (n cross grad chi).grad Phi is zero.
This checks work quadrature without an equilibrium solve, a magnetic
Green integral, or the normal electric extension at grazing. Compare
reference-knot-split rules with the saved upper assembly's original
endpoint-mu rule. No physical trial or magnetic field is changed.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from lower_work_fields import digest
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import OUTER, read_steady
from steady_voltage import read_reference, voltage


def potential_work(
    h, geometry, reference, order, nv, *, split_reference, coordinate="endpoint_mu"
):
    """Integrate the tangential one-form without using B_r inverse."""
    intervals = reference["space"]["intervals"]
    knots = np.arange(1, intervals) / intervals
    angles = np.arccos(1 - knots)
    breaks = 2 * angles / np.pi if coordinate == "angle" else np.sin(angles)
    table = chart_quadrature(
        geometry,
        "upper",
        order=order,
        longitudes=nv,
        coordinate=coordinate,
        radial_breakpoints={"cap": breaks} if split_reference else (),
    )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    work = np.zeros(trial["upper_potential_coordinates"].shape[-1])
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    for j in range(nv):
        sample = {k: v[membership == j] for k, v in table.items()}
        _, J = tube_jacobian(geometry["cap"], sample["labels"])
        J = J[np.arange(len(J)), :2, sample["leg"]]
        _, da, dv = voltage.potential_traces(sample, **reference["space"])
        covector = np.column_stack((da @ reference["state"], dv @ reference["state"]))
        electric = -np.einsum(
            "pac,pa->pc", J, np.linalg.solve(J @ J.transpose(0, 2, 1), covector[..., None])[..., 0]
        )
        B = potential_boundary_modes(trial, geometry, sample, trial["projection"], lower=False)
        load = -np.cross(sample["points"][..., None] / OUTER, B, axis=1)
        work += np.einsum("pci,pc,p->i", load, electric, sample["weights"])
    return work


def main():
    """Control integration, not resolution or physical boundary laws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--longitudes", type=int, default=160)
    parser.add_argument("--coordinate", choices=("angle", "endpoint_mu"), default="endpoint_mu")
    parser.add_argument("--split-reference", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    data = args.voltage.with_suffix(".npz")
    reference = read_reference(args.voltage, parent["provenance"][parent["geometry"]])
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.voltage,
        data,
        Path(parent["geometry"]),
        Path(__file__),
        Path(potential_boundary_modes.__code__.co_filename),
        Path(voltage.potential_traces.__code__.co_filename),
        Path(read_reference.__code__.co_filename),
        Path(chart_quadrature.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in paths}
    results, arrays = [], {}
    for order in args.orders:
        started = perf_counter()
        work = potential_work(
            h,
            geometry,
            reference,
            order,
            args.longitudes,
            split_reference=args.split_reference,
            coordinate=args.coordinate,
        )
        key = f"{args.coordinate}-{'split' if args.split_reference else 'whole'}-{order}-{args.longitudes}"
        arrays[key] = work
        row = dict(
            rule=key,
            norm=float(np.linalg.norm(work)),
            maximum=float(abs(work).max()),
            elapsed_seconds=perf_counter() - started,
        )
        results.append(row)
        print(json.dumps(row), flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed work-control input: {path}")
    data = args.output.with_suffix(".npz")
    np.savez_compressed(data, **arrays)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        steady_sha256=parent["sha256"],
        results=results,
        sha256=digest(data),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
