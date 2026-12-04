"""Assemble both boundary laws afresh on one conforming source trial.

Lower K = grad(psi) + n cross grad(chi) uses the physical source
potentials. Upper g = -n cross b uses direct fields at the work nodes.
Every Hall cross direction, all FACs and sheets, and the imposed drive
enter the same bilinear form D. No old D, f, H or state is retained.
The saved steady solution is a boundary control, not a dynamic solve.
With --steady, retain that exact physical trial but rebuild BOTH laws
from direct Green sources at the work points. The older --lower/--upper
route reproduces the interpolated-source controls; it is not the new
representation.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from experiments.igrf.scalar_sources import lower_footprint_derivatives, lower_scalar_source
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_potential_gradient,
    lower_potential_endpoints,
    source_hermite_breaks,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    footprint_transmission_factor,
)
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian


def direct_boundary_work(
    h, geometry, *, lower_order, upper_order, longitudes, source_order, checkpoint=None, workers=1
):
    """Integrate physical boundary work without a source interpolant.

    The trial contains only potentials and transported currents. Green
    integration determines psi, grad(psi), chi and grad(chi) directly
    at each work node. Both Hall cross directions use those same fields.
    Cached source samples belong to this quadrature, never define the
    field between its nodes, and are not a new state or a scalar fit.
    """
    from sources import closed_log_scalar_fields, lower_scalar_fields, upper_current_fields

    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc, uc = int(trial["upper_interface_start"]), trial["upper_potential_coordinates"].shape[-1]
    currents, base = h["current_amplitudes"].shape[1], h["coordinates"].shape[1]
    logarithms = h["closed_log_amplitudes"].shape[1] if "closed_log_amplitudes" in h else 0
    if logarithms and not h["closed_log_steady_lifting"]:
        raise ValueError("The direct log-current assembly requires the saved tied potential.")
    currents += logarithms
    D, f = np.zeros((lc + uc + currents, lc + uc + currents)), np.zeros(lc + uc + currents)
    field, started = igrf_snapshot(), perf_counter()
    for lower, order in ((True, lower_order), (False, upper_order)):
        boundary = "lower" if lower else "upper"
        rule = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=order,
            longitudes=longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]) if lower else 1,
            radial_breakpoints={
                region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
            }
            if lower
            else (),
        )
        active = np.r_[
            np.arange(lc) if lower else lc + np.arange(uc), lc + uc + np.arange(currents)
        ]
        block, drive_work = np.zeros((len(active), len(active))), np.zeros(len(active))
        _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)

        def source_samples(
            index, membership=membership, rule=rule, boundary=boundary, lower=lower
        ):
            rows = membership == index
            table = {k: v[rows] for k, v in rule.items()}
            path = None if checkpoint is None else checkpoint / f"{boundary}-{index:03d}.npz"
            if path is not None and path.exists():
                with np.load(path) as saved:
                    for key, value in table.items():
                        np.testing.assert_array_equal(saved[key], value)
                    sources = {key: saved[key] for key in saved.files if key not in table}
            else:
                sources = (
                    lower_scalar_fields(geometry, table, h, field=field, order=source_order)
                    if lower
                    else dict(
                        current_field=upper_current_fields(
                            geometry,
                            table,
                            h,
                            order=source_order,
                            cap_longitude_degree=int(h["cap_longitude_degree"]),
                        )
                    )
                )
                if lower and logarithms:
                    fields = closed_log_scalar_fields(
                        geometry, table, h, field=field, order=source_order
                    )
                    sources["log_current"] = fields["current_gradients"] + np.cross(
                        table["points"][..., None] / INNER, fields["lifting_gradients"], axis=1
                    )
                if path is not None:
                    pending = path.with_suffix(".pending.npz")
                    np.savez_compressed(pending, **table, **sources)
                    pending.replace(path)
            return table, sources

        # Prepare a bounded batch concurrently, but accumulate work in
        # the same longitude order. Neither a large queue of field
        # arrays nor a different floating-point reduction is needed.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, longitudes, workers):
                indices = range(start, min(start + workers, longitudes))
                for index, (table, sources) in zip(
                    indices, pool.map(source_samples, indices), strict=True
                ):
                    if lower:
                        current = sources["current_gradients"].copy()
                        current[..., :base] += np.cross(
                            table["points"][..., None] / INNER,
                            sources["lifting_gradients"],
                            axis=1,
                        )
                        if logarithms:
                            current = np.concatenate((current, sources["log_current"]), axis=-1)
                        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
                    else:
                        current = sources["current_field"]
                        if logarithms:
                            # Closed FACs have no upper endpoint load.
                            # Their poloidal magnetic field is retained
                            # in H and its compensating upper potential.
                            current = np.concatenate(
                                (current, np.zeros((*current.shape[:2], logarithms))), axis=-1
                            )
                    free = potential_boundary_modes(
                        trial, geometry, table, trial["projection"], lower=lower
                    )
                    modes = np.concatenate((free, current), axis=-1)
                    load, electric, drive = boundary_electric(
                        field, table["points"], modes, sheet_current=modes if lower else None
                    )
                    block += np.einsum(
                        "pci,pcj,p->ij", load, electric, table["weights"], optimize=True
                    )
                    drive_work += np.einsum(
                        "pci,pc,p->i", load, drive, table["weights"], optimize=True
                    )
                    print(
                        "Direct work",
                        boundary,
                        index + 1,
                        "/",
                        longitudes,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
        D[np.ix_(active, active)] += block
        f[active] += drive_work
    return D, f


def direct_steady_solve(args):
    """Keep the trial, discard its sampled surrogate and solve."""
    from scipy.linalg import cho_factor
    from steady_check import read_steady

    h, geometry, parent = read_steady(args.steady)
    if "lower_current_potential_indices" in h:
        raise ValueError(
            "This direct assembly does not use the older extra source-potentials trial."
        )
    # A changed representation cannot inherit old scalar maps, energy
    # or a trajectory. Only the declared magnetic trial is retained.
    keys = (
        "coordinates",
        "lifting",
        "cap_coordinates",
        "cap_degree",
        "cap_longitude_degree",
        "current_amplitudes",
        "current_degree",
        "current_longitude_degree",
        "balance",
        "cap_balance",
        "closed_log_amplitudes",
        "closed_log_longitude_degree",
        "closed_log_steady_lifting",
    )
    h = {k: v for k, v in h.items() if k in keys or k.startswith("trial_")}
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(options=options, provenance=provenance)
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    metadata = directory / "inputs.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != manifest:
            raise ValueError("Checkpoint inputs changed; use a fresh output path.")
    elif any(directory.iterdir()):
        raise ValueError("Checkpoint files exist without a manifest.")
    else:
        metadata.write_text(json.dumps(manifest, indent=2) + "\n")
    started = perf_counter()
    D, f = direct_boundary_work(
        h,
        geometry,
        lower_order=args.lower_order,
        upper_order=args.upper_order,
        longitudes=args.longitudes,
        source_order=args.source_order,
        checkpoint=directory,
        workers=args.workers,
    )
    # Keep the complete assembly for inspection even if positivity or
    # the subsequent solve fails. It is not an accepted state.
    np.savez_compressed(args.output.with_suffix(".work.npz"), D=D, f=f)
    scale = np.sqrt(np.diag(D))
    cho_factor((D + D.T) / (2 * scale[:, None] * scale[None, :]))
    steady = np.linalg.solve(D, -f)
    h.update(D=D, f=f, steady=steady, lower_source_representation=np.array("direct-green"))
    np.savez_compressed(args.output, **h)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options=options,
        geometry=parent["geometry"],
        physical_options=dict(
            parent.get("physical_options", {}), cap_longitude_degree=int(h["cap_longitude_degree"])
        ),
        parent_steady_sha256=parent["sha256"],
        dimension=len(steady),
        lower_source_representation="direct-green",
        scaled_symmetric_work_cholesky=True,
        relative_steady_residual=float(np.linalg.norm(D @ steady + f) / np.linalg.norm(f)),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Saved direct-source steady solve; independent validation still required",
        args.output,
        flush=True,
    )


def lower_scalar_maps(source, geometry, *, kinds=("current", "lifting"), footprint_side=None):
    """Prepare the supplied physical scalars, without dummy fields."""
    if any(kind not in ("current", "lifting") for kind in kinds):
        raise ValueError("Choose current and/or lifting scalar sources.")
    result = {"lower_source_" + key: source[key] for key in ("points", "labels", "region", "leg")}
    result["lower_source_cap_coordinate"] = np.array("angle")
    order = len(source["points"]) // (4 * len(np.unique(source["labels"][:, 1])))
    nodes = (roots_legendre(order)[0] + 1) / 2
    result["lower_source_breakpoints"] = nodes[source_hermite_breaks(order)]
    angle_tangent = np.empty_like(source["points"])
    dmu = np.empty(len(source["points"]))
    for region in ("closed", "cap"):
        rows = source["region"] == int(region == "cap")
        a = source["labels"][rows, 0]
        J = tube_jacobian(geometry[region], source["labels"][rows])[1]
        angle_tangent[rows] = J[np.arange(len(J)), 0, source["leg"][rows]]
        dmu[rows] = np.cos(a)
        if region == "closed":
            dmu[rows] *= INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
    field = igrf_snapshot() if "lifting" in kinds else None
    for kind in kinds:
        values, gradients = source[kind + "_values"], source[kind + "_gradients"]
        slopes = np.einsum("pc,pcf->pf", angle_tangent, gradients) / dmu[:, None]
        endpoints = lower_potential_endpoints(
            values,
            source,
            mu_derivatives=slopes,
            cap_coordinate="angle",
            footprint_side=footprint_side,
        )
        if kind == "current":
            m = int(source["current_longitude_degree"])
            sheet = source["current_amplitudes"][-2 * (2 * m + 1) :].reshape(2, 2 * m + 1, -1)
        else:
            width = source["lifting"].shape[0] // 10
            sheet = source["lifting"][-2 * width :].reshape(2, width, -1)
        traces = lower_footprint_derivatives(
            geometry,
            source,
            gradients,
            endpoints,
            sheet,
            source_weight=(lambda x, xv: footprint_transmission_factor(field, x, xv))
            if kind == "lifting"
            else None,
            footprint_side=footprint_side,
        )
        result.update(
            {
                f"lower_{kind}_values": values,
                f"lower_{kind}_slopes": slopes,
                f"lower_{kind}_endpoints": endpoints,
                f"lower_{kind}_footprint_derivatives": traces,
            }
        )
    if "lifting" in kinds:
        result["lower_lifting_interpolation"] = np.array("conforming-piecewise-hermite")
    return result


def main():
    """Prepare an inspectable boundary form before magnetic energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steady", type=Path, help="Rebuild this trial with direct Green sources."
    )
    parser.add_argument("--lower", type=Path)
    parser.add_argument("--upper", type=Path)
    parser.add_argument("--lower-order", type=int, default=16)
    parser.add_argument("--lower-longitudes", type=int, default=128)
    parser.add_argument(
        "--longitudes", type=int, default=128, help="Both direct-source work boundaries."
    )
    parser.add_argument("--upper-order", type=int, default=48)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--workers", type=int, default=1, help="Concurrent direct-source longitude batches."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite a boundary assembly.")
    if args.steady is not None:
        if args.lower is not None or args.upper is not None:
            parser.error(
                "Use --steady for direct sources OR --lower/--upper for saved interpolation."
            )
        if (
            min(args.lower_order, args.upper_order, args.source_order) < 2
            or args.longitudes < 2
            or args.workers < 1
        ):
            parser.error("Use integration orders and a longitude count of at least two.")
        direct_steady_solve(args)
        return
    if args.lower is None or args.upper is None:
        parser.error("Supply --steady or both --lower and --upper.")
    started = perf_counter()
    reports, paths = [], [Path(__file__)]
    for path in (args.lower, args.upper):
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
                parser.error(f"Changed boundary source: {path}")
        reports.append(report)
        paths.extend((path, path.with_suffix(".json")))
    for key in ("geometry", "reference"):
        name = reports[0]["options"][key]
        if name != reports[1]["options"][key]:
            parser.error("Both boundaries must use the same geometry and trial.")
        path = Path(name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if any(r["provenance"][name] != digest for r in reports):
            parser.error(f"Changed physical input: {path}")
        paths.append(path)
    if [r["options"]["boundary"] for r in reports] != ["lower", "upper"]:
        parser.error("Supply one lower scalar source and one upper direct source.")
    source, upper = dict(np.load(args.lower)), dict(np.load(args.upper))
    # Older source arrays keep these degrees only in their reports.
    # Preserve that explicit trial, never infer its Fourier family
    # from a row count shared by several radial/longitude combinations.
    for key in ("cap_degree", "cap_longitude_degree"):
        degree = reports[0]["physical_options"][key]
        if degree != reports[1]["physical_options"][key]:
            parser.error("Both boundaries must use the same cap radial/Fourier degrees.")
        for data in (source, upper):
            if key in data and int(data[key]) != degree:
                parser.error(f"Saved {key} disagrees with the source report.")
            data[key] = np.array(degree)
    expected_rows = (int(source["cap_degree"]) + 1) * (2 * int(source["cap_longitude_degree"]) + 1)
    if any(len(data["cap_coordinates"]) != expected_rows for data in (source, upper)):
        parser.error("Cap coordinate rows do not match their radial/Fourier degrees.")
    keys = [k for k in source if k.startswith("trial_")]
    keys += [
        "coordinates",
        "lifting",
        "cap_coordinates",
        "cap_degree",
        "cap_longitude_degree",
        "current_amplitudes",
        "current_degree",
        "current_longitude_degree",
    ]
    for key in keys:
        np.testing.assert_array_equal(source[key], upper[key])
    h = {k: source[k] for k in keys}
    trial = {k.removeprefix("trial_"): source[k] for k in keys if k.startswith("trial_")}
    geometry_path = Path(reports[0]["options"]["geometry"])
    geometry = load_tube_geometry(geometry_path)
    h.update(lower_scalar_maps(source, geometry))
    for kind in ("current", "lifting"):
        del source[kind + "_gradients"]
    lc = int(trial["upper_interface_start"])
    uc = trial["upper_potential_coordinates"].shape[-1]
    first = lc + uc
    current_count = h["current_amplitudes"].shape[1]
    count = first + current_count
    D, f = np.zeros((count, count)), np.zeros(count)
    field = igrf_snapshot()
    lower = chart_quadrature(
        geometry,
        "inner",
        order=args.lower_order,
        longitudes=args.lower_longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=dict(
            closed=np.r_[h["lower_source_breakpoints"], trial.get("lower_closed_knots", ())],
            cap=np.r_[h["lower_source_breakpoints"], trial.get("lower_cap_knots", ())],
        ),
    )
    scalar, grid, interpolation = lower_scalar_source(h, source)
    cf_scalar, _, cf_interpolation = lower_scalar_source(h, source, kind="current")
    for is_lower, rule in ((True, lower), (False, upper)):
        active = np.r_[
            np.arange(lc) if is_lower else lc + np.arange(uc), first + np.arange(current_count)
        ]
        block, drive_work = np.zeros((len(active), len(active))), np.zeros(len(active))
        for start in range(0, len(rule["points"]), 256):
            part = slice(start, start + 256)
            table = {k: rule[k][part] for k in ("points", "labels", "region", "leg", "weights")}
            if is_lower:
                jacobian = lower_surface_jacobian(geometry, table)
                table["surface_jacobian"] = jacobian
                currents = interpolate_lower_potential_gradient(
                    cf_scalar, grid, table, jacobian, **cf_interpolation
                )
                gradient = interpolate_lower_potential_gradient(
                    scalar, grid, table, jacobian, **interpolation
                )
                currents[..., : h["coordinates"].shape[1]] += np.cross(
                    table["points"] / INNER, gradient.transpose(2, 0, 1)
                ).transpose(1, 2, 0)
            else:
                # No interpolation: these ARE the prepared work nodes.
                currents = upper["current_field"][part]
            free = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=is_lower
            )
            modes = np.concatenate((free, currents), axis=-1)
            load, electric, drive = boundary_electric(
                field, table["points"], modes, sheet_current=modes if is_lower else None
            )
            block += np.einsum("pci,pcj,p->ij", load, electric, table["weights"], optimize=True)
            drive_work += np.einsum("pci,pc,p->i", load, drive, table["weights"], optimize=True)
            if start % 4096 == 0:
                print(
                    "Boundary work",
                    "lower" if is_lower else "upper",
                    start,
                    "/",
                    len(rule["points"]),
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
        D[np.ix_(active, active)] += block
        f[active] += drive_work
    minimum = float(np.linalg.eigvalsh((D + D.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"The unmodified boundary work is not passive: {minimum}")
    steady = np.linalg.solve(D, -f)
    h.update(D=D, f=f, steady=steady)
    np.savez_compressed(args.output, **h)
    paths += [
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                dynamic_solve=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                geometry=str(geometry_path),
                physical_options=reports[0]["physical_options"],
                dimension=count,
                minimum_symmetric_work_eigenvalue=minimum,
                relative_steady_residual=float(np.linalg.norm(D @ steady + f) / np.linalg.norm(f)),
                sha256=digest,
                provenance=provenance,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved fresh boundary work; magnetic energy still required", args.output, flush=True)


if __name__ == "__main__":
    main()
