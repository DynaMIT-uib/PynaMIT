"""Isolate the lower potential equation with every current held fixed.

Use the same FAC, sheet and upper-potential coefficients as the parent.
Only solve the refined lower-potential block. Then change that block's
quadrature, keeping its current forcing unchanged. The latter is an
error-isolation control, NOT a consistent replacement coupled solve.
With --source-order, also recompute the complete fixed-current forcing
on that SAME split rule and solve the consistent lower equation.
This still holds currents fixed; it does not solve their equations.

Reuse the parent's independently evaluated source fields at its probes.
Linearity permits adding the exact change in free-potential E and curl,
without redoing Green integrals. Reports and states are hash matched.
No residual is fitted, mode dropped or physical equation modified.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
)
from potential_quadrature import potential_work
from scipy.linalg import solve
from sources import boundary_values
from steady_check import (
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    read_steady,
    tube_jacobian,
)


def fixed_current_forcing(
    parent, refined, geometry, *, order, longitudes, source_order, checkpoint, workers
):
    """Integrate test K against source E, not an old cross-work matrix.

    Set only the parent's free lower potential to zero. This retains
    all transported FACs, sheets, their weighted liftings and drive.
    Contract its source amplitudes BEFORE the Green integrals. Save
    the physical electric fields rather than dense current operators;
    all potential tests can reuse these samples on this exact rule.
    Accumulation remains in longitude order, independent of workers.
    """
    source = dict(parent, steady=parent["steady"].copy())
    source["steady"][: int(parent["trial_upper_interface_start"])] = 0
    trial = {k.removeprefix("trial_"): v for k, v in refined.items() if k.startswith("trial_")}
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    field = igrf_snapshot()

    def longitude_work(index):
        table = {k: v[membership == index] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        path = checkpoint / f"lower-{index:03d}.npz"
        if path.exists():
            with np.load(path) as saved:
                for key in ("points", "labels", "weights", "region", "leg"):
                    np.testing.assert_array_equal(table[key], saved[key])
                electric = saved["electric"]
                components = saved["components"]
        else:
            print("Preparing fixed-current longitude", index + 1, flush=True)
            _, electric, components = boundary_values(
                source,
                geometry,
                field,
                table,
                lower=True,
                source_order=source_order,
                cap_m=int(parent["cap_longitude_degree"]),
            )
        finite = np.isfinite(electric).all(axis=1) & np.isfinite(components).reshape(
            len(electric), -1
        ).all(axis=1)
        if not np.all(finite):
            raise FloatingPointError(
                f"Nonfinite lower-current fields at longitude {index}: "
                f"labels={table['labels'][~finite].tolist()}, "
                f"regions={table['region'][~finite].tolist()}, "
                f"legs={table['leg'][~finite].tolist()}"
            )
        if not path.exists():
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(pending, **table, electric=electric, components=components)
            pending.replace(path)
        return potential_work_moments(
            trial, geometry, table, trial["projection"], electric, lower=True
        )

    forcing = np.zeros(int(trial["upper_interface_start"]))
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, longitudes, workers):
            indices = range(start, min(start + workers, longitudes))
            for index, work in zip(indices, pool.map(longitude_work, indices), strict=True):
                forcing += work
                print(
                    "Fixed-current work",
                    index + 1,
                    "/",
                    longitudes,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    return forcing


def changed_potential_probes(parent, refined, geometry, free, probes):
    """Add only the changed potential to independent parent fields."""
    old_count = int(parent["trial_upper_interface_start"])
    field, result = igrf_snapshot(), []
    for row in probes:
        if row["kind"] != "boundary" or not row["lower"]:
            continue
        step, leg, region = row["step"], row["leg"], row["region"]
        labels = np.array([row["angle"], row["longitude"], 1.0]) + np.vstack(
            (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
        )
        x, J = tube_jacobian(geometry[region], labels)
        table = dict(
            points=x[:, leg],
            labels=labels,
            region=np.full(len(labels), int(region == "cap")),
            leg=np.full(len(labels), leg),
            surface_jacobian=J[:, :2, leg],
        )
        electric = []
        for h, amplitudes in ((parent, parent["steady"][:old_count]), (refined, free)):
            trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
            K = potential_boundary_modes(
                trial,
                geometry,
                table,
                trial["projection"],
                lower=True,
                amplitudes=amplitudes[:, None],
            )
            electric.append(
                boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
            )
        change = electric[1] - electric[0]
        curl = row["curl"] + surface_curl_at_probe(table["points"], J[:, :, leg], change, step)
        E = np.asarray(row["electric"]) + change[0]
        result.append(
            dict(
                region=region,
                leg=leg,
                angle=row["angle"],
                longitude=row["longitude"],
                step=step,
                electric=E.tolist(),
                curl=float(curl),
                parent_relative_curl=row["relative_curl"],
                relative_curl=float(abs(curl) * np.linalg.norm(x[0, leg]) / np.linalg.norm(E)),
            )
        )
    return result


def main():
    """Distinguish potential-block errors from current re-solving."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--probes", type=Path, nargs="+", required=True)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument(
        "--source-order",
        type=int,
        help="Also reintegrate the fixed-current forcing on the split rule",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh diagnostic path.")
    if min(args.order, args.longitudes, args.workers) < 1 or (
        args.source_order is not None and args.source_order < 2
    ):
        parser.error("Use positive quadrature and worker counts, with source order >= 2.")
    parent, geometry, before = read_steady(args.parent)
    refined, _, after = read_steady(args.refined)
    if (
        after["parent_steady_sha256"] != before["sha256"]
        or after["geometry"] != before["geometry"]
    ):
        parser.error("Use a refinement of this exact parent and geometry.")
    for key in (
        "current_amplitudes",
        "coordinates",
        "lifting",
        "closed_log_amplitudes",
        "trial_upper_potential_coordinates",
    ):
        np.testing.assert_array_equal(parent[key], refined[key])
    old_count = int(parent["trial_upper_interface_start"])
    count = int(refined["trial_upper_interface_start"])
    with np.load(args.refined) as saved:
        block = saved["D"][:count, :count]
        forcing = saved["f"][:count] + saved["D"][:count, count:] @ parent["steady"][old_count:]
    probes = []
    for path in args.probes:
        report = json.loads(path.read_text())
        if report["steady_sha256"] != before["sha256"]:
            parser.error("Probe fields must belong to the exact parent state.")
        if args.source_order is not None:
            # A state hash alone does not identify its evaluated fields.
            # Refresh probes after changing Green quadrature or geometry
            # arithmetic, rather than adding a new potential to old E.
            for source, digest in report["provenance"].items():
                source = Path(source)
                if (
                    source.suffix == ".py"
                    and hashlib.sha256(source.read_bytes()).hexdigest() != digest
                ):
                    parser.error(
                        f"Probe evaluation changed ({source}); refresh {path} before re-solving."
                    )
        probes.extend(report["results"])
    consistent_forcing = None
    if args.source_order is not None:
        if str(parent.get("lower_source_representation", "")) != "direct-green":
            parser.error("Consistent source work requires the direct Green state.")
        checkpoint = args.output.with_suffix(".parts")
        checkpoint.mkdir(exist_ok=True)
        dependencies = [
            Path(__file__),
            Path(__file__).with_name("steady_check.py"),
            Path(__file__).with_name("sources.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/scalar_sources.py"),
            *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        ]
        manifest = dict(
            parent_sha256=before["sha256"],
            refined_sha256=after["sha256"],
            order=args.order,
            longitudes=args.longitudes,
            source_order=args.source_order,
            geometry_sha256=after["provenance"][after["geometry"]],
            provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies},
        )
        manifest_path = checkpoint / "inputs.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                parser.error("Changed inputs for the saved fixed-current source fields.")
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        consistent_forcing = fixed_current_forcing(
            parent,
            refined,
            geometry,
            order=args.order,
            longitudes=args.longitudes,
            source_order=args.source_order,
            checkpoint=checkpoint,
            workers=args.workers,
        )
    rows = []
    rules = ["inherited", "split-at-refined-knots"]
    if consistent_forcing is not None:
        rules.append("consistent-split-work")
    for rule in rules:
        if rule == "split-at-refined-knots":
            block = potential_work(refined, geometry, order=args.order, longitudes=args.longitudes)
        if rule == "consistent-split-work":
            forcing = consistent_forcing
        free = solve(block, -forcing)
        row = dict(
            rule=rule,
            block_relative_residual=float(
                np.linalg.norm(block @ free + forcing) / np.linalg.norm(forcing)
            ),
            probes=changed_potential_probes(parent, refined, geometry, free, probes),
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    if consistent_forcing is not None:
        np.savez_compressed(
            args.output.with_suffix(".npz"),
            potential_block=block,
            current_forcing=forcing,
            lower_potential=free,
        )
    paths = [
        args.parent,
        args.parent.with_suffix(".json"),
        args.refined,
        args.refined.with_suffix(".json"),
        Path(after["geometry"]),
        *args.probes,
        Path(__file__),
        Path(__file__).with_name("potential_quadrature.py"),
        Path(__file__).with_name("steady_check.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if consistent_forcing is not None:
        paths += [manifest_path, args.output.with_suffix(".npz")]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                coupled_solution=False,
                options={
                    k: [str(p) for p in v]
                    if k == "probes"
                    else str(v)
                    if isinstance(v, Path)
                    else v
                    for k, v in vars(args).items()
                },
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
