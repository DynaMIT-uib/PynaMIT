"""Isolate bounded radial cap-FAC resolution in the steady IGRF solve.

The new profiles retain the original grazing residues and all existing
current/potential freedom. Mean removal is a basis change inside the
global zero-net-current space, not a new physical constraint. Both
endpoints and both Hall cross-work directions use the same new currents.
No magnetic energy or dynamic validation is inferred from this test.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import (
    boundary_modes,
    cap_current_coordinates,
    cap_current_modes,
)
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_sources,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature


def main():
    """Prepare cap loads or re-solve nested steady current spaces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check a completed enriched state without re-solving.",
    )
    parser.add_argument("--probe-order", type=int, default=24)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--longitude-degree", type=int, default=2)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.degree < 4 or not 0 <= args.longitude_degree <= 12:
        parser.error("Add radial degrees >=4 within the existing angular space.")
    report = json.loads(args.steady.read_text())
    options = report["options"]
    if args.prepare and args.verify:
        parser.error("Choose preparation or verification, not both.")
    if "cap_current_sources" in options and not args.verify:
        parser.error("Start from a trial without extra cap currents.")
    if args.verify and (
        options.get("cap_current_sources") != str(args.sources)
        or options.get("cap_degree") != args.degree
        or options.get("cap_longitude_degree") != args.longitude_degree
    ):
        parser.error("Verification must use the completed state's cap trial.")
    paths = [
        args.steady,
        args.steady.with_suffix(".npz"),
        *[Path(options[k]) for k in ("reference", "geometry", "lower", "upper")],
    ]
    if "closed_current_sources" in options:
        paths.append(Path(options["closed_current_sources"]))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path in paths[2:]:
        if provenance[str(path)] != report["provenance"][str(path)]:
            parser.error(f"Changed input: {path}")
    if provenance[str(paths[1])] != report["sha256"]:
        parser.error("The steady state differs from its report.")
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for radius, name in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    T, balance = cap_current_coordinates(geometry, args.degree, args.longitude_degree)
    geometry_hash = provenance[options["geometry"]]
    if args.prepare:
        if args.sources.exists():
            parser.error("Refusing to overwrite prepared cap currents.")
        saved = dict(
            coordinates=T,
            balance=balance,
            geometry_hash=geometry_hash,
            source_order=args.source_order,
            degree=args.degree,
            longitude_degree=args.longitude_degree,
        )
        for lower, domain in ((True, "inner"), (False, "upper")):
            samples = chart_quadrature(
                geometry, domain, order=24, longitudes=64, coordinate="dipole_mu"
            )
            values = np.empty((len(samples["points"]), 3, 2 * T.shape[1]))
            longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
            for i in range(len(longitudes)):
                rows = membership == i
                table = {k: v[rows] for k, v in samples.items()}
                values[rows] = cap_current_modes(
                    geometry,
                    table,
                    T,
                    source_order=args.source_order,
                    longitude_degree=args.longitude_degree,
                    lower=lower,
                )
                print("Prepared bounded cap FAC", domain, i + 1, "/", len(longitudes), flush=True)
            saved.update(
                {domain + "_" + k: v for k, v in dict(samples, cap_current=values).items()}
            )
        np.savez_compressed(args.sources, **saved)
        return
    if args.output is None:
        parser.error("A re-solve requires --output.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed control.")
    prepared = dict(np.load(args.sources))
    if (
        str(prepared["geometry_hash"]) != geometry_hash
        or int(prepared["source_order"]) != args.source_order
        or int(prepared["degree"]) != args.degree
        or int(prepared["longitude_degree"]) != args.longitude_degree
    ):
        parser.error("Prepared cap currents use different inputs.")
    np.testing.assert_allclose(prepared["coordinates"], T, atol=1e-14, rtol=0)
    old, h = dict(np.load(paths[1])), dict(np.load(options["reference"]))
    h.update(
        {
            k.removeprefix("trial_"): v
            for k, v in old.items()
            if k.startswith("trial_") and k != "trial_projection"
        }
    )
    closed_degree, closed_m = (
        options.get("closed_degree", 3),
        options.get("closed_longitude_degree", 12),
    )
    if args.verify:
        np.testing.assert_allclose(old["cap_coordinates"], T, atol=1e-14, rtol=0)
        checks = steady_checks(
            h,
            geometry,
            old["trial_projection"],
            old["coordinates"],
            old["lifting"],
            old["state"],
            source_order=args.probe_order,
            step=2e-4,
            closed_degree=closed_degree,
            closed_longitude_degree=closed_m,
            cap_coordinates=T,
            cap_longitude_degree=args.longitude_degree,
            cap_legs=(0, 1),
            lines=(
                ("closed", 0.8, 1.3),
                ("closed", 1.3, 2.4),
                ("cap", 0.15, 1.7),
                ("cap", 0.4, 0.7),
            ),
        )
        paths += [
            args.sources,
            Path(__file__),
            Path(__file__).with_name("steady_geometry.py"),
            *Path("scripts/tools").glob("check_igrf_*.py"),
            Path("experiments/igrf/boundary_checks.py"),
            Path("experiments/igrf/boundary_geometry.py"),
        ]
        args.output.write_text(
            json.dumps(
                dict(
                    scope="Independent direct checks of one fixed steady state; no new solve or dynamic claim.",
                    full_model_accepted=False,
                    dynamic_validation=False,
                    steady=str(args.steady),
                    state_sha256=report["sha256"],
                    source_order=args.probe_order,
                    checks=checks,
                    provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                ),
                indent=2,
            )
            + "\n"
        )
        print("Verified", args.output, flush=True)
        return
    previous_size, extra_size = len(old["state"]), 2 * T.shape[1]
    lower_count = int(h["upper_interface_start"])
    free_count = lower_count + len(h["upper_potential_coordinates"])
    D = np.zeros((previous_size + extra_size, previous_size + extra_size))
    D[:previous_size, :previous_size] = old["D"]
    f = np.r_[old["f"], np.zeros(extra_size)]
    new = np.arange(previous_size, len(D))
    field = igrf_snapshot()
    for lower, domain, source_path in (
        (True, "inner", options["lower"]),
        (False, "upper", options["upper"]),
    ):
        source = dict(np.load(source_path))
        extra = {
            k.removeprefix(domain + "_"): v
            for k, v in prepared.items()
            if k.startswith(domain + "_")
        }
        for key in ("points", "labels", "region", "leg", "weights"):
            np.testing.assert_array_equal(extra[key], source[key])
        order = options["lower_order" if lower else "upper_order"]
        nv = options["lower_longitudes" if lower else "upper_longitudes"]
        work = chart_quadrature(
            geometry,
            domain,
            order=order,
            longitudes=nv,
            coordinate="endpoint_mu",
            radial_intervals=int(h["lower_interface_intervals"]) if lower else None,
        )
        if lower:
            for key in ("sheet_current", "footprint_potential"):
                work[key] = interpolate_lower_sources(source[key], source, work)
            extra_values = interpolate_lower_sources(extra["cap_current"], source, work)
            if "closed_current_sources" in options:
                with np.load(options["closed_current_sources"]) as closed:
                    work["closed_current"] = interpolate_lower_sources(
                        closed["closed_current"], source, work
                    )
            active = np.r_[np.arange(lower_count), np.arange(free_count, previous_size)]
        else:
            q, ns = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
            mu = np.sin(work["labels"][: order * nv : nv, 0])
            work["source_field"] = interpolate_upper_sources(
                upper_boundary_source_field(source).reshape(2, q, ns, 3, -1), mu, nv
            ).reshape(len(work["points"]), 3, -1)
            extra_values = interpolate_upper_sources(
                extra["cap_current"].reshape(2, q, ns, 3, -1), mu, nv
            ).reshape(len(work["points"]), 3, -1)
            active = np.r_[
                np.arange(lower_count, free_count), np.arange(free_count, previous_size)
            ]
        for first in range(0, len(work["points"]), 256):
            table = {k: v[first : first + 256] for k, v in work.items()}
            modes = boundary_modes(
                h,
                geometry,
                table,
                old["trial_projection"],
                old["coordinates"],
                old["lifting"],
                lower=lower,
                closed_degree=closed_degree,
                closed_longitude_degree=closed_m,
            )
            extra_modes = extra_values[first : first + 256]
            load, E, _ = boundary_electric(
                field, table["points"], modes, sheet_current=modes if lower else None
            )
            extra_load, extra_E, drive = boundary_electric(
                field, table["points"], extra_modes, sheet_current=extra_modes if lower else None
            )
            w = table["weights"]
            D[np.ix_(active, new)] += np.einsum("pci,pcj,p->ij", load, extra_E, w, optimize=True)
            D[np.ix_(new, active)] += np.einsum("pci,pcj,p->ij", extra_load, E, w, optimize=True)
            D[np.ix_(new, new)] += np.einsum(
                "pci,pcj,p->ij", extra_load, extra_E, w, optimize=True
            )
            f[new] += np.einsum("pci,pc,p->i", extra_load, drive, w, optimize=True)
        print("Assembled additional cap work", domain, flush=True)
    arrays, results = dict(old, D=D, f=f, cap_coordinates=T), []
    width = 2 * args.longitude_degree + 1
    for degree in range(3, args.degree + 1):
        per_leg = (degree - 3) * width
        columns = np.r_[np.arange(per_leg), T.shape[1] + np.arange(per_leg)]
        selected = np.r_[np.arange(previous_size), previous_size + columns]
        current_D = D[np.ix_(selected, selected)]
        minimum = float(np.linalg.eigvalsh((current_D + current_D.T) / 2)[0])
        if minimum <= 0:
            raise ArithmeticError(f"Enriched steady work is not passive: {minimum}")
        state = np.linalg.solve(current_D, -f[selected])
        if degree == 3:
            np.testing.assert_allclose(state, old["state"], atol=1e-13, rtol=1e-10)
        arrays[f"state_cap_p{degree}"] = state
        checks = steady_checks(
            h,
            geometry,
            old["trial_projection"],
            old["coordinates"],
            old["lifting"],
            state,
            source_order=args.probe_order,
            step=2e-4,
            closed_degree=closed_degree,
            closed_longitude_degree=closed_m,
            cap_coordinates=T[:, :per_leg] if per_leg else None,
            cap_longitude_degree=args.longitude_degree,
            cap_legs=(0, 1),
            lines=(
                ("closed", 0.8, 1.3),
                ("closed", 1.3, 2.4),
                ("cap", 0.15, 1.7),
                ("cap", 0.4, 0.7),
            ),
        )
        results.append(
            dict(degree=degree, minimum_symmetric_work_eigenvalue=minimum, checks=checks)
        )
    arrays["state"] = state
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    paths += [
        args.sources,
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
                additional_current_count=extra_size,
                current_balance_relative_defect=float(
                    np.linalg.norm(balance @ T) / (np.linalg.norm(balance) * np.linalg.norm(T))
                ),
                options=dict(
                    options,
                    cap_current_sources=str(args.sources),
                    cap_degree=args.degree,
                    cap_longitude_degree=args.longitude_degree,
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
