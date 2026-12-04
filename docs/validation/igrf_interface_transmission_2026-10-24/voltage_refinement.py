"""Resolve the steady current defect by nested longitude refinement.

Hold radial space, physical geometry, loads and forcing fixed. Prepare
one traced boundary rule, assemble its largest Fourier space, and solve
principal subspaces without projection or coefficient truncation of a
previous solution. An independently coarsened longitude rule checks
integration separately. Currents, not automatically curl-free voltages,
are the independent physical acceptance diagnostic.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import steady_voltage as reference
from quadrature_convergence import (
    equatorial_current_residue,
    patch_checks,
    probe_changes,
    work_changes,
)
from scipy.linalg import cho_factor, lu_factor, lu_solve


def longitude_columns(space, degree):
    """Embed a lower Fourier degree without changing the gauge."""
    radial_count = 3 * (space["intervals"] + space["radial_degree"] - 1) - 2
    width = 2 * space["longitude_degree"] + 1
    columns = (np.arange(radial_count)[:, None] * width + np.arange(2 * degree + 1)).ravel()
    return columns[1:] - 1


def residue_spectrum(residue, degree):
    """Resolve the grazing-current numerator into longitude modes.

    Parseval weights account for the real Fourier representation.
    This is error power, not physical magnetic energy.
    """
    coefficients = np.fft.rfft(residue) / len(residue)
    power = 2 * abs(coefficients) ** 2
    power[0] /= 2
    if len(residue) % 2 == 0:
        power[-1] /= 2
    return dict(
        mean_square=float(power.sum()),
        power_by_mode=power.tolist(),
        outside_space_fraction=float(power[degree + 1 :].sum() / power.sum())
        if power.sum()
        else 0.0,
    )


def main():
    """Save reusable geometry, solved states and independent checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[6, 9, 12, 18])
    parser.add_argument("--radial-degree", type=int)
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--longitudes", type=int, default=96)
    parser.add_argument("--quadrature", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.degrees != sorted(set(args.degrees)) or min(args.degrees) < 2:
        parser.error("Supply increasing distinct longitude degrees, each at least two.")
    if args.radial_degree is not None and args.radial_degree < 2:
        parser.error("The closed-equator derivative requires radial degree at least two.")
    if args.longitudes % 2 or args.longitudes // 2 <= 2 * max(args.degrees) or args.order < 1:
        parser.error("Both full and half longitude rules must resolve the largest space.")
    stem = args.output.with_suffix("")
    if any(Path(str(stem) + s).exists() for s in (".json", ".states.npz", ".progress.json")):
        parser.error("Refusing to overwrite validation evidence.")
    baseline = json.loads(args.reference.read_text())
    if (
        baseline["options"]["case"] != "benchmark"
        or baseline["options"]["geometry_evaluation"] != "traced"
    ):
        parser.error("Use an original-forcing, traced-geometry reference.")
    geometry_path = Path(baseline["options"]["geometry"])
    if hashlib.sha256(geometry_path.read_bytes()).hexdigest() != baseline["geometry_sha256"]:
        parser.error("The supplied geometry differs from the reference.")
    started = perf_counter()
    field = reference.igrf_snapshot()
    geometry = reference.load_tube_geometry(geometry_path)
    mapping = reference.traced_tube_map(field)
    space = dict(baseline["space"], longitude_degree=max(args.degrees))
    if args.radial_degree is not None:
        space["radial_degree"] = args.radial_degree
    sources = [
        Path(__file__),
        Path(reference.__file__),
        Path(reference.voltage.__file__),
        Path(__file__).with_name("field_line_geometry.py"),
        Path(__file__).with_name("quadrature_convergence.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
        Path("scripts/tools/check_igrf_currents.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    baseline_state_path = args.reference.with_suffix(".npz")
    if hashlib.sha256(baseline_state_path.read_bytes()).hexdigest() != baseline["sha256"]:
        parser.error("The reference state differs from its saved report.")
    with np.load(baseline_state_path) as saved:
        residue = equatorial_current_residue(
            field, saved["state"], baseline["space"], longitudes=256
        )
    baseline_diagnostic = dict(
        reference=str(args.reference),
        equatorial_residue=residue,
        residue_spectrum=residue_spectrum(
            residue["residue"], baseline["space"]["longitude_degree"]
        ),
    )
    Path(str(stem) + ".progress.json").write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                complete=False,
                phase="preparing geometry",
                baseline=baseline_diagnostic,
                runs=[],
            ),
            indent=2,
        )
        + "\n"
    )
    metadata = dict(
        geometry_sha256=baseline["geometry_sha256"],
        intervals=space["intervals"],
        order=args.order,
        longitudes=args.longitudes,
        quadrature_recipe_sha256=hashlib.sha256(
            inspect.getsource(reference.voltage.boundary_quadrature).encode()
        ).hexdigest(),
        source_hashes=hashes,
    )
    # Geometry is independent of voltage degree, solves and diagnostics.
    # Changing this driver need not retrace identical field lines. Check
    # the original rule and every geometry source before reusing it.
    geometry_sources = [
        Path(__file__).with_name("field_line_geometry.py"),
        *(
            Path("scripts/tools") / f"check_igrf_{name}.py"
            for name in ("source_solve", "mapping", "currents", "tube_field")
        ),
    ]
    keys = ("points", "labels", "weights", "region", "leg", "surface_jacobian")
    if args.quadrature:
        with np.load(args.quadrature) as saved:
            previous = json.loads(str(saved["metadata"]))
            if any(
                previous.get(k) != metadata[k] for k in metadata if k != "source_hashes"
            ) or any(
                previous["source_hashes"].get(str(p)) != hashes[str(p)] for p in geometry_sources
            ):
                parser.error("Prepared quadrature must match geometry, rule and sources exactly.")
            tables = {
                lower: {k: saved[f"{int(lower)}_{k}"] for k in keys} for lower in (True, False)
            }
        quadrature_path = args.quadrature
    else:
        quadrature_path = Path(str(stem) + ".quadrature.npz")
        if quadrature_path.exists():
            parser.error("Refusing to overwrite prepared geometry.")
        tables = reference.voltage.boundary_quadrature(
            geometry,
            intervals=space["intervals"],
            order=args.order,
            longitudes=args.longitudes,
            endpoint_map=mapping,
        )
        np.savez_compressed(
            quadrature_path,
            metadata=np.array(json.dumps(metadata)),
            **{f"{int(lower)}_{k}": v for lower, t in tables.items() for k, v in t.items()},
        )
    print("Saved/reused physical boundary geometry", quadrature_path, flush=True)
    systems, states, arrays = {}, {}, {}
    for count in (args.longitudes // 2, args.longitudes):
        stride = args.longitudes // count
        selected = {}
        for lower, table in tables.items():
            longitude_index = np.rint(
                table["labels"][:, 1] * args.longitudes / (2 * np.pi)
            ).astype(int)
            rows = longitude_index % stride == 0
            selected[lower] = {k: v[rows] for k, v in table.items()}
            selected[lower]["weights"] *= stride
        A, rhs = reference.voltage.assemble(
            field,
            geometry,
            **space,
            order=args.order,
            longitudes=count,
            endpoint_map=mapping,
            quadrature=selected,
        )
        arrays[f"A_n{count}"], arrays[f"rhs_n{count}"] = A, rhs
        for degree in args.degrees:
            columns = longitude_columns(space, degree)
            matrix, forcing = A[np.ix_(columns, columns)], rhs[columns]
            scale = np.sqrt(np.diag(matrix))
            scaled = matrix / scale[:, None] / scale[None]
            cho_factor((scaled + scaled.T) / 2)
            state = lu_solve(lu_factor(scaled), forcing / scale) / scale
            systems[count, degree] = dict(A=matrix, rhs=forcing, state=state)
            states[count, degree] = state
            arrays[f"state_m{degree}_n{count}"] = state
            print(
                "Solved",
                count,
                "longitudes, degree",
                degree,
                "coordinates",
                len(state),
                flush=True,
            )
    state_path = Path(str(stem) + ".states.npz")
    np.savez_compressed(state_path, **arrays)

    # Cache endpoint VALUES for repeated diagnostic point sets, not ODE
    # trajectories. No state-dependent values are cached.
    samples = {}

    def sampled_map(region, labels):
        key = (region["region"], labels.shape, labels.tobytes())
        if key not in samples:
            samples[key] = mapping(region, labels)
        return samples[key]

    records = []
    for (count, degree), state in states.items():
        current_space = dict(space, longitude_degree=degree)
        probes = []
        for region, lower, leg in dict.fromkeys(
            (r["region"], r["lower"], r["leg"]) for r in baseline["probes"]
        ):
            rows = [
                r
                for r in baseline["probes"]
                if (r["region"], r["lower"], r["leg"]) == (region, lower, leg)
            ]
            labels = np.array([[r["angle"], r["longitude"], float(lower)] for r in rows])
            table = reference.endpoint_table(
                geometry, region, leg, labels, endpoint_map=sampled_map
            )
            E, K = reference.solved_fields(
                field,
                geometry,
                state,
                table,
                current_space,
                lower=lower,
                drive=reference.voltage.benchmark_drive,
                endpoint_map=sampled_map,
            )
            probes.extend(
                dict(r, electric=e.tolist(), current=k.tolist())
                for r, e, k in zip(rows, E, K, strict=True)
            )
        residue = equatorial_current_residue(field, state, current_space, longitudes=256)
        system = systems[count, degree]
        record = dict(
            longitude_degree=degree,
            longitudes=count,
            coordinates=len(state),
            relative_algebraic_residual=float(
                np.linalg.norm(system["A"] @ state - system["rhs"]) / np.linalg.norm(system["rhs"])
            ),
            probes=probes,
            equatorial_residue=residue,
            residue_spectrum=residue_spectrum(residue["residue"], degree),
            current_patches=[
                r
                for q in (12, 24)
                for r in reference.current_patch_checks(
                    field,
                    geometry,
                    state,
                    current_space,
                    order=q,
                    drive=reference.voltage.benchmark_drive,
                    endpoint_map=sampled_map,
                )
            ],
            current_continuity=[
                r
                for step in (2e-4, 1e-4)
                for r in reference.voltage.current_continuity_checks(
                    field, geometry, state, **current_space, step=step, endpoint_map=sampled_map
                )
            ],
            junction_currents=reference.voltage.junction_current_checks(
                field, geometry, state, **current_space, endpoint_map=sampled_map
            ),
        )
        record["patch_summary"] = patch_checks(record["current_patches"])
        records.append(record)
        Path(str(stem) + ".progress.json").write_text(
            json.dumps(
                dict(
                    full_model_accepted=False,
                    complete=False,
                    baseline=baseline_diagnostic,
                    runs=records,
                ),
                indent=2,
            )
            + "\n"
        )
        print(
            "Checked",
            count,
            degree,
            "max patch",
            record["patch_summary"]["maximum_normalized_current_defect"],
            "equatorial RMS",
            residue["relative_rms"],
            flush=True,
        )
    quadrature = []
    for degree in args.degrees:
        old, new = [r for r in records if r["longitude_degree"] == degree]
        quadrature.append(
            dict(
                longitude_degree=degree,
                work=work_changes(
                    systems[args.longitudes // 2, degree], systems[args.longitudes, degree]
                ),
                probes=probe_changes(old["probes"], new["probes"]),
                maximum_signed_patch_change=max(
                    abs(a["signed_defect"] - b["signed_defect"])
                    for a, b in zip(
                        old["patch_summary"]["patches"],
                        new["patch_summary"]["patches"],
                        strict=True,
                    )
                ),
            )
        )
    fine = [r for r in records if r["longitudes"] == args.longitudes]
    refinement = []
    for old, new in zip(fine[:-1], fine[1:], strict=True):
        system = systems[args.longitudes, new["longitude_degree"]]
        x = np.zeros_like(system["state"])
        columns = longitude_columns(
            dict(space, longitude_degree=new["longitude_degree"]), old["longitude_degree"]
        )
        x[columns] = states[args.longitudes, old["longitude_degree"]]
        dx = x - system["state"]
        A = system["A"]  # x.T A x equals the symmetric work form.
        refinement.append(
            dict(
                coarse_degree=old["longitude_degree"],
                fine_degree=new["longitude_degree"],
                relative_state_work_norm=float(
                    np.sqrt((dx @ A @ dx) / (system["state"] @ A @ system["state"]))
                ),
                probes=probe_changes(old["probes"], new["probes"]),
            )
        )
    for p in sources:
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p)]:
            raise RuntimeError(f"Numerical source changed during calculation: {p}")
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete=True,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        space=space,
        voltage_representation="cap-angle splines with zero grazing slope; closed-equator splines unchanged",
        baseline=baseline_diagnostic,
        runs=records,
        quadrature_comparisons=quadrature,
        spatial_refinements=refinement,
        elapsed_seconds=perf_counter() - started,
        provenance=dict(
            hashes,
            **{
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (args.reference, geometry_path, quadrature_path, state_path)
            },
        ),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
