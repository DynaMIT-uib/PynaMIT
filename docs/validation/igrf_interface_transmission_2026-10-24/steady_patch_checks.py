"""Independent patch Faraday and current balances of one steady state.

Evaluate the saved lower potential, FACs and sheets together. No parent
currents, corrected potential or retained matrix rows supply the fields.
Shared edges join one-sided and interface-crossing patches exactly.
At steady state the magnetic-flux rate vanishes, so Faraday requires
zero electric circulation. Current continuity independently includes
both volume FAC and the separating sheet's line measure.

These are lower-boundary checks, not upper mapping, dynamic Faraday or
energy acceptance. All coordinates and quadrature controls are saved.
The longitude width is an explicit physical diagnostic scale, not
inferred from the solution's Fourier degree. Hold it fixed in a
convergence comparison.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe.constants import MU0
from patch_grid import patch_grid
from potential_space_check import normal_current_flux
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady


def patch_balances(points, tangent, electric, current, flux):
    """Oriented balances in SI and relative to this patch's own fields.

    tangent includes signed line weights. The flux axes are
    (rule, volume/sheet).
    The boundary orientation follows the (apex radius, longitude) chart,
    not an outward radial normal on both hemispheres. Its current
    balance is integral K.(dl cross n) + oriented integral j_r dS = 0.
    Zero fields have no relative scale: report None, not a small floor.
    """
    normal = points / INNER
    horizontal = electric - normal * np.einsum("pc,pc->p", normal, electric)[:, None]
    lengths = np.linalg.norm(tangent, axis=1)
    perimeter = lengths.sum()
    electric_rms = np.sqrt(np.einsum("pc,pc,p->", horizontal, horizontal, lengths) / perimeter)
    current_rms = np.sqrt(np.einsum("pc,pc,p->", current, current, lengths) / perimeter)
    circulation = np.einsum("pc,pc->", electric, tangent)
    outflow = np.einsum("pc,pc->", current, np.cross(tangent, normal))
    balance = outflow + flux.sum(axis=1)
    electric_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M
    current_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    return dict(
        perimeter_m=float(perimeter * REFERENCE_RADIUS_M),
        tangential_electric_rms_V_per_m=float(electric_rms * electric_unit),
        sheet_current_rms_A_per_m=float(current_rms * MAGNETIC_SCALE_T / MU0),
        circulation_V=float(circulation * electric_unit * REFERENCE_RADIUS_M),
        normalized_circulation=float(circulation / (perimeter * electric_rms))
        if electric_rms != 0
        else None,
        oriented_current_outflow_A=float(outflow * current_unit),
        volume_sheet_flux_A=(flux * current_unit).tolist(),
        current_balance_A=(balance * current_unit).tolist(),
        normalized_current_balance=(balance / (perimeter * current_rms)).tolist()
        if current_rms != 0
        else None,
    )


def main():
    """Check a solved state and retain reusable perimeter fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.7, 4.6])
    parser.add_argument(
        "--longitude-width",
        type=float,
        required=True,
        help="Patch width in apex longitude (radians); keep fixed across states.",
    )
    parser.add_argument(
        "--offsets", type=float, nargs="+", default=[-0.075, -0.0125, 0.025, 0.075]
    )
    parser.add_argument("--rules", nargs="+", default=["12:24", "24:24", "24:32"])
    parser.add_argument("--flux-orders", type=int, nargs="+", default=[24, 48])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report; preserve preceding equation checks.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if (
        args.workers < 1
        or not 0 < args.longitude_width < 2 * np.pi
        or min(args.flux_orders) < 2
        or any(len(rule) != 2 or min(rule) < 2 for rule in rules)
    ):
        parser.error("Use positive workers, orders >= 2 and a longitude width in (0, 2pi).")
    h, geometry, parent = read_steady(args.steady)
    if "steady" not in h:
        parser.error("A basis/reference checkpoint is not a solved steady state.")
    if str(h.get("lower_source_representation", "")) != "direct-green":
        parser.error("These checks require a direct-source steady solution.")
    intervals = int(h["trial_lower_interface_intervals"])
    native = np.arange(1, intervals) / intervals
    knots = (
        np.union1d(native, h.get("trial_lower_closed_knots", [])),
        np.union1d(native, h.get("trial_lower_cap_knots", ())),
    )
    longitude_width = args.longitude_width
    apex_edges = OUTER + np.asarray(args.offsets)
    # Validate physical patch bounds before starting Green integrals.
    patch_grid(geometry, 0, apex_edges, (0.0, longitude_width), knots, order=2)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(name)
            for name in (
                "patch_grid.py",
                "potential_space_check.py",
                "steady_check.py",
                "sources.py",
            )
        ],
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    signature = dict(options=options, longitude_width=longitude_width, provenance=provenance)
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = directory / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Saved patch fields belong to different inputs or numerical code.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
        (directory / "executed_script.py").write_text(Path(__file__).read_text())
    field = igrf_snapshot()

    def calculate(job):
        vi, leg, order, source_order = job
        started = perf_counter()
        longitude = args.longitudes[vi]
        bounds = (longitude - longitude_width / 2, longitude + longitude_width / 2)
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, apex_edges, bounds, knots, order=order
        )
        path = directory / f"v{vi}-leg{leg}-q{order}-s{source_order}.npz"
        if path.exists():
            with np.load(path) as saved:
                for key, value in table.items():
                    np.testing.assert_array_equal(saved[key], value)
                np.testing.assert_array_equal(saved["tangent"], tangent)
                np.testing.assert_array_equal(saved["incidence"], incidence)
                electric, current, fluxes = saved["electric"], saved["current"], saved["fluxes"]
        else:
            print("Preparing steady patch strip", path.name, "points", len(tangent), flush=True)
            current, electric, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=source_order,
                cap_m=int(h["cap_longitude_degree"]),
            )
            fluxes = np.array(
                [
                    [
                        normal_current_flux(h, geometry, leg, apex_edges[[i, j]], bounds, order=q)
                        for q in args.flux_orders
                    ]
                    for i, j in patches
                ]
            )
            if not all(np.isfinite(value).all() for value in (current, electric, fluxes)):
                raise FloatingPointError(f"Nonfinite physical fields: {path}")
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                **table,
                tangent=tangent,
                incidence=incidence,
                patches=patches,
                electric=electric,
                current=current,
                fluxes=fluxes,
            )
            pending.replace(path)
        rows = []
        for column, (i, j) in enumerate(patches):
            selected = incidence[:, column] != 0
            dl = tangent[selected] * incidence[selected, column, None]
            rows.append(
                dict(
                    longitude=longitude,
                    leg=leg,
                    apex_offsets=[args.offsets[i], args.offsets[j]],
                    cell_indices=[int(i), int(j)],
                    perimeter_order=order,
                    source_order=source_order,
                    flux_orders=args.flux_orders,
                    **patch_balances(
                        table["points"][selected],
                        dl,
                        electric[selected],
                        current[selected],
                        fluxes[column],
                    ),
                )
            )
        print(
            "Completed steady patch strip",
            path.name,
            round(perf_counter() - started, 1),
            flush=True,
        )
        return dict(
            rows=rows,
            field_file=str(path),
            field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            seconds=perf_counter() - started,
        )

    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=parent["sha256"],
        **signature,
        strips=[],
    )
    jobs = [
        (vi, leg, order, source)
        for order, source in rules
        for vi in range(len(args.longitudes))
        for leg in (0, 1)
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(calculate, jobs):
            output["strips"].append(result)
            args.output.with_suffix(".progress.json").write_text(
                json.dumps(output, indent=2, allow_nan=False) + "\n"
            )
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
