"""Refine only closed FAC in the steady IGRF boundary problem.

Additional Legendre or Fourier modes change the spatial current trial,
not the field equations, loads, quadrature, or independent potentials.
Each closed tube has zero net current and no upper endpoint; no new
constraint, upper work, or cap transmission lifting is introduced.
The old-to-new and new-to-old Hall pairings are computed separately.
This is a steady control, with no energy or dynamic acceptance claim.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import boundary_modes, closed_current_modes
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature


def main():
    """Prepare source maps or solve a nested closed-current trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--longitude-degree", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--steady", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.degree < 3 or args.longitude_degree < 12:
        parser.error("This nested control retains all p3/m12 closed currents.")
    radial, longitude = np.broadcast_arrays(
        np.arange(args.degree + 1)[:, None],
        np.r_[0, np.repeat(np.arange(1, args.longitude_degree + 1), 2)][None],
    )
    added = (radial > 3) | (longitude > 12)
    radial, longitude = radial[added], longitude[added]
    extra_size = len(radial)
    geometry = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            geometry[region]["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=data[f"{region}_orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for radius, name in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
    digest = hashlib.sha256(args.geometry.read_bytes()).hexdigest()
    if args.prepare:
        if args.sources.exists():
            parser.error("Refusing to overwrite prepared currents.")
        samples = chart_quadrature(
            geometry, "inner", order=24, longitudes=64, coordinate="dipole_mu"
        )
        values = np.empty((len(samples["points"]), 3, extra_size))
        longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
        for i in range(len(longitudes)):
            rows = membership == i
            table = {k: v[rows] for k, v in samples.items()}
            values[rows] = closed_current_modes(
                geometry,
                table,
                args.degree,
                source_order=args.source_order,
                longitude_degree=args.longitude_degree,
            )
            print("Prepared additional closed FAC", i + 1, "/", len(longitudes), flush=True)
        np.savez_compressed(
            args.sources,
            **samples,
            closed_current=values,
            geometry_hash=digest,
            degree=args.degree,
            longitude_degree=args.longitude_degree,
            source_order=args.source_order,
        )
        return
    if args.steady is None or args.output is None:
        parser.error("A re-solve requires --steady and --output.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed control.")
    report = json.loads(args.steady.read_text())
    if report["provenance"].get(str(args.geometry)) != digest:
        parser.error("The steady solve uses different geometry.")
    options = report["options"]
    old_degree = options.get("closed_degree", 3)
    old_m = options.get("closed_longitude_degree", 12)
    if args.degree < old_degree or args.longitude_degree < old_m:
        parser.error("A nested refinement must retain every existing closed FAC mode.")
    if (args.degree, args.longitude_degree) == (old_degree, old_m):
        parser.error("Choose a larger closed FAC space.")
    if options.get("paired_potential_count"):
        parser.error("The rejected paired-potential control is not a physical scalar trial.")
    h = dict(np.load(options["reference"]))
    old = dict(np.load(args.steady.with_suffix(".npz")))
    h.update(
        {
            k.removeprefix("trial_"): v
            for k, v in old.items()
            if k.startswith("trial_") and k != "trial_projection"
        }
    )
    if (
        report["sha256"]
        != hashlib.sha256(args.steady.with_suffix(".npz").read_bytes()).hexdigest()
    ):
        parser.error("Steady arrays do not match their report.")
    source = dict(np.load(options["lower"]))
    extra = dict(np.load(args.sources))
    if (
        str(extra["geometry_hash"]) != digest
        or int(extra["degree"]) != args.degree
        or int(extra.get("longitude_degree", 12)) != args.longitude_degree
        or int(extra["source_order"]) != args.source_order
    ):
        parser.error("Additional current preparation has different inputs.")
    for key in ("points", "labels", "region", "leg", "weights"):
        # The geometry hash and labels identify the same rule. Batched
        # polynomial contractions can differ at machine roundoff.
        tolerance = (
            64 * np.finfo(float).eps * np.max(abs(source[key]))
            if key in ("points", "weights")
            else 0
        )
        np.testing.assert_allclose(extra[key], source[key], atol=tolerance, rtol=0)
    if "trial_projection" in old:
        projection = old["trial_projection"]
    else:
        # Earlier steady records used the unchanged reference trial.
        with np.load(options["harmonics"]) as data:
            basis = SHBasis(int(data["degree"]), int(data["degree"]), legendre_method="scipy")
            projection = data["coefficients"][
                np.asarray(basis.n) <= int(h["lower_potential_degree"])
            ]
    work = chart_quadrature(
        geometry,
        "inner",
        order=options["lower_order"],
        longitudes=options["lower_longitudes"],
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    for key in ("sheet_current", "footprint_potential"):
        work[key] = interpolate_lower_sources(source[key], source, work)
    work["closed_current"] = interpolate_lower_sources(extra["closed_current"], source, work)
    previous_size = len(old["state"])
    lower_count = int(h["upper_interface_start"])
    free_count = lower_count + len(h["upper_potential_coordinates"])
    first_closed = free_count + old["coordinates"].shape[1]
    retained = (radial <= old_degree) & (longitude <= old_m)
    old_closed_count = int(retained.sum())
    cap_count = previous_size - first_closed - old_closed_count
    # Canonical order is free potentials, original balanced currents,
    # extra closed FAC, extra cap FAC. Embed the old matrix exactly;
    # append no duplicate modes and keep both Hall cross directions.
    old_indices = np.r_[
        np.arange(first_closed),
        first_closed + np.flatnonzero(retained),
        first_closed + extra_size + np.arange(cap_count),
    ]
    new = first_closed + np.flatnonzero(~retained)
    size = first_closed + extra_size + cap_count
    D, f = np.zeros((size, size)), np.zeros(size)
    D[np.ix_(old_indices, old_indices)] = old["D"]
    f[old_indices] = old["f"]
    cap_coordinates = old.get("cap_coordinates")
    cap_m = options.get("cap_longitude_degree", 2)
    paths = []
    if "closed_current_sources" in options:
        paths.append(Path(options["closed_current_sources"]))
        with np.load(paths[-1]) as previous:
            old_values = previous["closed_current"]
        np.testing.assert_allclose(
            extra["closed_current"][..., retained],
            old_values,
            atol=256 * np.finfo(float).eps * np.max(abs(old_values)),
            rtol=0,
        )
    if cap_count:
        paths.append(Path(options["cap_current_sources"]))
        with np.load(paths[-1]) as cap:
            for key in ("points", "labels", "region", "leg", "weights"):
                np.testing.assert_array_equal(cap["inner_" + key], source[key])
            work["cap_current"] = interpolate_lower_sources(cap["inner_cap_current"], source, work)
    active = np.r_[np.arange(lower_count), np.arange(free_count, size)]
    old_active = active[~np.isin(active, new)]
    added_columns = np.flatnonzero(np.isin(active, new))
    retained_columns = np.flatnonzero(~np.isin(active, new))
    field = igrf_snapshot()
    for first in range(0, len(work["points"]), 256):
        table = {k: v[first : first + 256] for k, v in work.items()}
        K = boundary_modes(
            h,
            geometry,
            table,
            projection,
            old["coordinates"],
            old["lifting"],
            lower=True,
            closed_degree=args.degree,
            closed_longitude_degree=args.longitude_degree,
        )
        extra_K, K = K[..., added_columns], K[..., retained_columns]
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        _, extra_E, _ = boundary_electric(field, table["points"], extra_K, sheet_current=extra_K)
        w = table["weights"]
        D[np.ix_(old_active, new)] += np.einsum("pci,pcj,p->ij", K, extra_E, w, optimize=True)
        D[np.ix_(new, old_active)] += np.einsum("pci,pcj,p->ij", extra_K, E, w, optimize=True)
        D[np.ix_(new, new)] += np.einsum("pci,pcj,p->ij", extra_K, extra_E, w, optimize=True)
    np.testing.assert_array_equal(D[np.ix_(old_indices, old_indices)], old["D"])
    results, arrays = [], dict(old, D=D, f=f)
    levels = [(old_degree, old_m)]
    levels += [
        (degree, args.longitude_degree)
        for degree in range(old_degree, args.degree + 1)
        if (degree, args.longitude_degree) != levels[0]
    ]
    for degree, longitude_degree in levels:
        selected = np.r_[
            np.arange(first_closed),
            first_closed + np.flatnonzero((radial <= degree) & (longitude <= longitude_degree)),
            first_closed + extra_size + np.arange(cap_count),
        ]
        current_D = D[np.ix_(selected, selected)]
        minimum = float(np.linalg.eigvalsh((current_D + current_D.T) / 2)[0])
        if minimum <= 0:
            raise ArithmeticError(f"Enriched steady work is not passive: {minimum}")
        state = np.linalg.solve(current_D, -f[selected])
        if (degree, longitude_degree) == (old_degree, old_m):
            np.testing.assert_allclose(state, old["state"], atol=1e-13, rtol=1e-10)
        arrays[f"state_p{degree}_m{longitude_degree}"] = state
        checks = steady_checks(
            h,
            geometry,
            projection,
            old["coordinates"],
            old["lifting"],
            state,
            source_order=24,
            step=2e-4,
            closed_degree=degree,
            closed_longitude_degree=longitude_degree,
            cap_coordinates=cap_coordinates,
            cap_longitude_degree=cap_m,
            cap_legs=(0, 1),
            lines=(
                ("closed", 0.35, 0.4),
                ("closed", 0.8, 1.3),
                ("closed", 1.3, 2.4),
                ("cap", 0.15, 1.7),
                ("cap", 0.4, 0.7),
            ),
        )
        results.append(
            dict(
                degree=degree,
                longitude_degree=longitude_degree,
                minimum_symmetric_work_eigenvalue=minimum,
                checks=checks,
            )
        )
    arrays["state"] = state
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        args.steady,
        args.steady.with_suffix(".npz"),
        args.geometry,
        args.sources,
        Path(options["lower"]),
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
                options=dict(
                    options,
                    closed_current_sources=str(args.sources),
                    closed_degree=args.degree,
                    closed_longitude_degree=args.longitude_degree,
                ),
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                results=results,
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
