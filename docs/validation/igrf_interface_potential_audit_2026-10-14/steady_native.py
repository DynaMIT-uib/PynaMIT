"""Enlarge lower potentials while retaining every FAC and sheet.

Insert exact harmonics in the existing scalar-jump coordinates. The
regional functions, their overlap subtraction and all existing work
entries stay unchanged; their coordinates need not be re-fitted. New
harmonics have zero upper scalar trace, so only lower work is added.
Both Hall cross directions are evaluated. No potential is identified
with a current amplitude, and no measured residual enters the solve.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import boundary_modes
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)


def extend_lower_harmonics(trial, coordinate_count, degree):
    """Insert native harmonics without altering any existing field."""
    ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    kept = ell <= int(trial["lower_potential_degree"])
    extra = np.flatnonzero(~kept[ordering])
    size = coordinate_count + len(extra)
    old_indices = np.r_[np.flatnonzero(kept[ordering]), np.arange(len(ell), size)]
    projection = np.zeros((len(ell), trial["projection"].shape[1]))
    projection[kept] = trial["projection"]
    enlarged = dict(
        trial,
        projection=projection,
        lower_potential_degree=np.array(degree),
        upper_interface_start=np.array(int(trial["upper_interface_start"]) + len(extra)),
    )
    return enlarged, old_indices, extra


def main():
    """Re-solve the enlarged potentials with the same FAC space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--probe-order", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed potential refinement.")
    report = json.loads(args.steady.read_text())
    options = report["options"]
    paths = [args.steady, args.steady.with_suffix(".npz")]
    if hashlib.sha256(paths[1].read_bytes()).hexdigest() != report["sha256"]:
        parser.error("Steady state differs from its report.")
    old = dict(np.load(paths[1]))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    if args.degree <= int(h["lower_potential_degree"]):
        parser.error("Choose a larger native potential degree.")
    if options.get("paired_potential_count"):
        parser.error("The rejected paired-potential trial is not supported.")
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed input: {path}")
        paths.append(path)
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
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    enlarged, old_indices, extra = extend_lower_harmonics(h, len(old["state"]), args.degree)
    size = len(old["state"]) + len(extra)
    D, f = np.zeros((size, size)), np.zeros(size)
    D[np.ix_(old_indices, old_indices)] = old["D"]
    f[old_indices] = old["f"]
    lc = int(h["upper_interface_start"])
    first = lc + len(h["upper_potential_coordinates"])
    active = np.r_[np.arange(lc), np.arange(first, len(old["state"]))]
    work = chart_quadrature(
        geometry,
        "inner",
        order=options["lower_order"],
        longitudes=options["lower_longitudes"],
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    source = dict(np.load(options["lower"]))
    for key in ("sheet_current", "footprint_potential"):
        work[key] = interpolate_lower_sources(source[key], source, work)
    with np.load(options["closed_current_sources"]) as data:
        work["closed_current"] = interpolate_lower_sources(data["closed_current"], source, work)
    with np.load(options["cap_current_sources"]) as data:
        work["cap_current"] = interpolate_lower_sources(data["inner_cap_current"], source, work)
    field = igrf_snapshot()
    for start in range(0, len(work["points"]), 256):
        table = {k: v[start : start + 256] for k, v in work.items()}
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
        _, n, _, G = spherical_arrays(table["points"], basis)
        indices = ordering[extra]
        new_K = -np.cross(
            n,
            (
                G[..., indices] * ((2 * ell[indices] + 1) / (ell[indices] * (ell[indices] + 1)))
            ).transpose(2, 0, 1),
        ).transpose(1, 2, 0)
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        _, new_E, _ = boundary_electric(field, table["points"], new_K, sheet_current=new_K)
        w = table["weights"]
        D[np.ix_(old_indices[active], extra)] += np.einsum(
            "pci,pcj,p->ij", K, new_E, w, optimize=True
        )
        D[np.ix_(extra, old_indices[active])] += np.einsum(
            "pci,pcj,p->ij", new_K, E, w, optimize=True
        )
        D[np.ix_(extra, extra)] += np.einsum("pci,pcj,p->ij", new_K, new_E, w, optimize=True)
    np.testing.assert_array_equal(D[np.ix_(old_indices, old_indices)], old["D"])
    minimum = float(np.linalg.eigvalsh((D + D.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Enlarged potential work is not passive: {minimum}")
    state = np.linalg.solve(D, -f)
    h = enlarged
    projection = h["projection"]
    saved = dict(
        old,
        D=D,
        f=f,
        state=state,
        trial_projection=projection,
        trial_lower_potential_degree=h["lower_potential_degree"],
        trial_upper_interface_start=h["upper_interface_start"],
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    print("Re-solved", len(extra), "new native lower potentials; coordinates", size, flush=True)
    checks = steady_checks(
        h,
        geometry,
        projection,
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
        lines=(
            ("closed", 0.35, 0.4),
            ("closed", 0.8, 1.3),
            ("closed", 1.3, 2.4),
            ("cap", 0.15, 1.7),
            ("cap", 0.4, 0.7),
        ),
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
                options=options,
                native_degree=args.degree,
                additional_potential_count=len(extra),
                relative_algebraic_residual=float(
                    np.linalg.norm(D @ state + f) / np.linalg.norm(f)
                ),
                minimum_symmetric_work_eigenvalue=minimum,
                checks=checks,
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


if __name__ == "__main__":
    main()
