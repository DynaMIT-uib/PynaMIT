"""Test IGRF near-footprint quadrature without a trajectory fit.

On a sphere of radius a, the Newton single layer maps Y_lm to
a*Y_lm/(2*l+1). Check l=0,1,2 at the closest observation on every
longitude, on both legs and both sides of the separating footprint.
This probes geometry and quadrature, not acceptance of the model.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_source_solve import chart_quadrature
from surface_energy import surface_green_action


def densities(table):
    """Constant, three dipoles and one quadrupole, in Cartesian axes."""
    n = table["points"] / INNER
    return np.column_stack((np.ones(len(n)), n, n[:, 0] * n[:, 1]))


def main():
    """Check all longitudes with the history's source panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--near-order", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed quadrature control.")
    started = time.monotonic()
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Changed trajectory input.")
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady-trial input.")
    steady = json.loads(steady_path.read_text())
    path = Path(steady["options"]["geometry"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
        parser.error("Changed geometry.")
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        path,
        Path(__file__),
        Path(__file__).with_name("surface_energy.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {}
    for p in paths:
        with p.open("rb") as stream:
            provenance[str(p)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(path) as data:
        geometry = {
            r: dict(
                region=r,
                **{k: data[f"{r}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for r in ("closed", "cap")
        }
    with np.load(args.history) as h:
        intervals = int(h["trial_lower_interface_intervals"])
        breaks = h["lower_source_breakpoints"]
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=intervals,
        radial_breakpoints=breaks,
    )
    indices = []
    for region in (0, 1):
        for leg in (0, 1):
            for longitude in np.unique(rule["labels"][:, 1]):
                rows = np.flatnonzero(
                    (rule["region"] == region)
                    & (rule["leg"] == leg)
                    & (rule["labels"][:, 1] == longitude)
                )
                select = np.argmin if region else np.argmax
                indices.append(rows[select(rule["labels"][rows, 0])])
    values = densities(rule)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        action = surface_green_action(
            geometry,
            rule,
            values,
            None,
            densities,
            intervals=intervals,
            order=args.near_order,
            observation_indices=indices,
            radial_breakpoints=breaks,
            kind="single-layer",
        )
    exact = values[indices] * (INNER / np.array([1, 3, 3, 3, 5]))
    error = np.linalg.norm(action - exact, axis=1) / np.linalg.norm(exact, axis=1)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        indices=np.asarray(indices).tolist(),
        labels=rule["labels"][indices].tolist(),
        action=action.tolist(),
        exact=exact.tolist(),
        relative_errors=error.tolist(),
        maximum_relative_error=float(error.max()),
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", args.output, "max relative error", error.max(), flush=True)


if __name__ == "__main__":
    main()
