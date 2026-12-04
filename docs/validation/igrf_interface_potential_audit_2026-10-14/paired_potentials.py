"""Pair bounded cap FAC and potentials using one scalar Green basis.

For each new bounded cap profile, K_cf=grad(chi) carries its endpoint
current and n cross grad(chi) supplies an independent lower potential
load. Its upper scalar trace is zero. Thus no FAC, boundary condition,
or singular transmission residue is changed by a potential amplitude.
Remove overlap with the old free potentials and normalize the residual
in the Pedersen work metric; keep every direction, with no rank filter.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import boundary_modes
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature


def main():
    """Add paired potential directions and check the steady solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-order", type=int, default=24)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed calculation.")
    report = json.loads(args.steady.read_text())
    options = report["options"]
    paths = [
        args.steady,
        args.steady.with_suffix(".npz"),
        *[
            Path(options[k])
            for k in (
                "reference",
                "geometry",
                "lower",
                "closed_current_sources",
                "cap_current_sources",
            )
        ],
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if provenance[str(paths[1])] != report["sha256"]:
        parser.error("Steady arrays differ from their report.")
    for p in paths[2:]:
        if provenance[str(p)] != report["provenance"][str(p)]:
            parser.error(f"Changed input: {p}")
    old, h = dict(np.load(paths[1])), dict(np.load(options["reference"]))
    h.update(
        {
            k.removeprefix("trial_"): v
            for k, v in old.items()
            if k.startswith("trial_") and k != "trial_projection"
        }
    )
    if "paired_lower_coordinates" in h:
        parser.error("Start from a state without the paired potentials.")
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    source = dict(np.load(options["lower"]))
    work = chart_quadrature(
        geometry,
        "inner",
        order=options["lower_order"],
        longitudes=options["lower_longitudes"],
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    for k in ("sheet_current", "footprint_potential"):
        work[k] = interpolate_lower_sources(source[k], source, work)
    for path, key in (
        (options["closed_current_sources"], "closed_current"),
        (options["cap_current_sources"], "cap_current"),
    ):
        with np.load(path) as data:
            prefix = "inner_" if key == "cap_current" else ""
            for k in ("points", "labels", "region", "leg", "weights"):
                np.testing.assert_array_equal(data[prefix + k], source[k])
            work[key] = interpolate_lower_sources(data[prefix + key], source, work)
    field = igrf_snapshot()
    lower_count, count = int(h["upper_interface_start"]), len(old["state"])
    free_count = lower_count + len(h["upper_potential_coordinates"])
    active = np.r_[np.arange(lower_count), np.arange(free_count, count)]
    size = work["cap_current"].shape[-1]
    cross = np.zeros((lower_count, size))
    # The old free-potential metric has only lower work. Hall terms
    # cancel in its symmetric part. This projection changes basis,
    # not the span of old plus new physical potential fields.
    for first in range(0, len(work["points"]), 256):
        table = {k: v[first : first + 256] for k, v in work.items()}
        K = boundary_modes(
            h,
            geometry,
            table,
            old["trial_projection"],
            old["coordinates"],
            old["lifting"],
            lower=True,
            closed_degree=options["closed_degree"],
            closed_longitude_degree=options["closed_longitude_degree"],
        )
        K = K[..., :lower_count]
        paired = np.cross(
            table["points"] / INNER, table["cap_current"].transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        _, Ep, _ = boundary_electric(field, table["points"], paired, sheet_current=paired)
        w = table["weights"]
        cross += (
            np.einsum("pci,pcj,p->ij", K, Ep, w, optimize=True)
            + np.einsum("pci,pcj,p->ij", E, paired, w, optimize=True)
        ) / 2
    metric = (old["D"][:lower_count, :lower_count] + old["D"][:lower_count, :lower_count].T) / 2
    projection = cho_solve(cho_factor(metric), cross)
    D = np.zeros((count + size, count + size))
    D[:count, :count] = old["D"]
    f = np.r_[old["f"], np.zeros(size)]
    new = np.arange(count, count + size)
    for first in range(0, len(work["points"]), 256):
        table = {k: v[first : first + 256] for k, v in work.items()}
        K = boundary_modes(
            h,
            geometry,
            table,
            old["trial_projection"],
            old["coordinates"],
            old["lifting"],
            lower=True,
            closed_degree=options["closed_degree"],
            closed_longitude_degree=options["closed_longitude_degree"],
        )
        paired = np.cross(
            table["points"] / INNER, table["cap_current"].transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        paired -= K[..., :lower_count] @ projection
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        _, Ep, _ = boundary_electric(field, table["points"], paired, sheet_current=paired)
        w = table["weights"]
        D[np.ix_(active, new)] += np.einsum("pci,pcj,p->ij", K, Ep, w, optimize=True)
        D[np.ix_(new, active)] += np.einsum("pci,pcj,p->ij", paired, E, w, optimize=True)
        D[np.ix_(new, new)] += np.einsum("pci,pcj,p->ij", paired, Ep, w, optimize=True)
    # Normalize the physically evaluated residual, not a small
    # difference of two large Gram matrices. No mode is discarded.
    gram = (D[count:, count:] + D[count:, count:].T) / 2
    R = cholesky(gram, lower=False)
    C = solve_triangular(R, np.eye(size))
    D[:count, count:] = D[:count, count:] @ C
    D[count:, :count] = C.T @ D[count:, :count]
    D[count:, count:] = C.T @ D[count:, count:] @ C
    minimum = float(np.linalg.eigvalsh((D + D.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Paired boundary work is not passive: {minimum}")
    state = np.linalg.solve(D, -f)
    h.update(paired_lower_projection=projection, paired_lower_coordinates=C)
    arrays = dict(
        old,
        D=D,
        f=f,
        state=state,
        trial_paired_lower_projection=projection,
        trial_paired_lower_coordinates=C,
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    print(
        "Paired potentials", size, "residual coordinate condition", np.linalg.cond(R), flush=True
    )
    checks = steady_checks(
        h,
        geometry,
        old["trial_projection"],
        old["coordinates"],
        old["lifting"],
        state,
        source_order=args.probe_order,
        step=2e-4,
        closed_degree=options["closed_degree"],
        closed_longitude_degree=options["closed_longitude_degree"],
        cap_coordinates=old["cap_coordinates"],
        cap_longitude_degree=options["cap_longitude_degree"],
        cap_legs=(0, 1),
        lines=(("closed", 0.8, 1.3), ("closed", 1.3, 2.4), ("cap", 0.15, 1.7), ("cap", 0.4, 0.7)),
    )
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                dynamic_validation=False,
                options=dict(options, paired_potential_count=size),
                checks=checks,
                minimum_symmetric_work_eigenvalue=minimum,
                residual_coordinate_condition=float(np.linalg.cond(R)),
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                provenance=dict(
                    report["provenance"],
                    **{str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
