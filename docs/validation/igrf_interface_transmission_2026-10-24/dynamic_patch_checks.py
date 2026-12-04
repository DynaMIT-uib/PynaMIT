"""Independent lower Faraday and current balances on one IGRF history.

Electric circulation uses the physical load law and direct source
fields. Magnetic-flux rate uses the saved ODE rates and independent
harmonic magnetic reconstruction, not electric derivatives. The flux
quadrature is inside the patches, separate from their perimeter nodes.
Both ordinary FAC and the separating-sheet line measure enter current
continuity. No field, state, or residual is fitted by this check.

An alternative --energy reconstructs the same physical trial at a
different harmonic cutoff WITHOUT changing the trajectory. This tests
field evaluation separately from re-solving the ODE with refined H.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from kompe.constants import MU0
from patch_grid import patch_area, patch_grid, potential_knots
from potential_space_check import normal_current_flux
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady


def faraday_balance(points, tangent, electric, magnetic_flux_rate):
    """Oriented loop balance; E has axes (point,Cartesian,time).

    Keep perimeter-field and net-induction scales distinct: a large
    nearly conservative field can have a small net circulation.
    """
    normal = points / INNER
    horizontal = electric - normal[..., None] * np.einsum("pc,pct->pt", normal, electric)[:, None]
    ds = np.linalg.norm(tangent, axis=1)
    scale = np.sqrt(ds.sum() * np.einsum("pct,pct,p->t", horizontal, horizontal, ds))
    circulation = np.einsum("pc,pct->t", tangent, electric)
    defect = circulation + magnetic_flux_rate
    normalization = np.maximum(scale, abs(magnetic_flux_rate))
    induction_scale = np.maximum(abs(circulation), abs(magnetic_flux_rate))
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    return dict(
        circulation_V=(circulation * unit).tolist(),
        magnetic_flux_rate_V=(magnetic_flux_rate * unit).tolist(),
        faraday_defect_V=(defect * unit).tolist(),
        normalization_V=(normalization * unit).tolist(),
        normalized_faraday_defect=[
            float(d / s) if s else None for d, s in zip(defect, normalization, strict=True)
        ],
        induction_term_scale_V=(induction_scale * unit).tolist(),
        relative_induction_defect=[
            float(d / s) if s else None for d, s in zip(defect, induction_scale, strict=True)
        ],
    )


def main():
    """Evaluate all supplied sample times without time differencing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--energy", type=Path)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument(
        "--longitude-width",
        type=float,
        default=np.pi / 24,
        help="Fixed patch width in apex longitude (radians), independent of trial resolution.",
    )
    parser.add_argument(
        "--offsets", type=float, nargs="+", default=[-0.075, -0.0125, 0.025, 0.075]
    )
    parser.add_argument("--rules", nargs="+", default=["12:24", "24:32"])
    parser.add_argument("--flux-order", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.longitude_width < 2 * np.pi:
        parser.error("Use a finite longitude width between zero and 2*pi.")
    thread_environment = verify_worker_environment(args.workers)
    if args.output.exists():
        parser.error("Use a fresh report; preserve preceding equation checks.")
    started, provenance = perf_counter(), {}
    history = json.loads(args.history.with_suffix(".json").read_text())
    reference = Path(history["options"]["reference"])
    energy_path = args.energy or Path(history["options"]["energy"])
    h, geometry, parent = read_steady(reference)
    energy_report = json.loads(energy_path.with_suffix(".json").read_text())
    for path, digest in (
        (args.history, history["sha256"]),
        (energy_path, energy_report["sha256"]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"Changed input: {path}")
    if (
        history["reference_sha256"] != parent["sha256"]
        or energy_report["reference_sha256"] != parent["sha256"]
        or energy_report["geometry_sha256"] != history["geometry_sha256"]
    ):
        parser.error("History and magnetic reconstruction must use the same physical trial.")
    with np.load(args.history) as saved:
        states, rates, times = saved["state"], saved["rate"], saved["times"]
    with np.load(energy_path) as energy:
        degree = int(energy["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        currents = energy["current_normal"].shape[-1]
        normal_rate = (
            potential_modes(
                np.asarray(basis.n),
                INNER,
                energy["lower_jump"] @ rates.T,
                energy["upper_trace"] @ rates.T,
            )[0]
            + energy["current_normal"][0] @ rates[:, -currents:].T
        )
    field, drive = igrf_snapshot(), drive_amplitude(times)
    knots = potential_knots(h)
    edges = OUTER + np.asarray(args.offsets)
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if args.workers < 1 or any(len(rule) != 2 or min(rule) < 2 for rule in rules):
        parser.error("Use positive workers and perimeter:source orders >= 2.")
    rows = []
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=False)

    def calculate(job):
        order, source, longitude, leg = job
        bounds = (longitude - args.longitude_width / 2, longitude + args.longitude_width / 2)
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, edges, bounds, knots, order=order
        )
        print("Preparing dynamic patch strip", job, "points", len(tangent), flush=True)
        current, electric, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=source,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states.T,
            drive_scale=drive,
        )
        path = directory / f"v{longitude:g}-leg{leg}-q{order}-s{source}.npz"
        np.savez_compressed(
            path,
            **table,
            tangent=tangent,
            incidence=incidence,
            patches=patches,
            electric=electric,
            current=current,
        )
        result = []
        for column, (i, j) in enumerate(patches):
            inside, area = patch_area(
                geometry, leg, edges[[i, j]], bounds, knots, order=args.flux_order
            )
            Y = spherical_arrays(inside["points"], basis, include_gradient=False)[2]
            oriented_area = np.einsum("pc,pc->p", inside["points"] / INNER, area)
            flux_rate = (oriented_area @ Y) @ normal_rate
            active = incidence[:, column] != 0
            dl = tangent[active] * incidence[active, column, None]
            values = faraday_balance(table["points"][active], dl, electric[active], flux_rate)
            normal = table["points"][active] / INNER
            outflow = np.einsum("pc,pct->t", np.cross(dl, normal), current[active])
            flux = np.array(
                [
                    normal_current_flux(
                        dict(h, steady=x),
                        geometry,
                        leg,
                        edges[[i, j]],
                        bounds,
                        order=args.flux_order,
                    )
                    for x in states
                ]
            )
            ds = np.linalg.norm(dl, axis=1)
            scale = np.sqrt(
                ds.sum() * np.einsum("pct,pct,p->t", current[active], current[active], ds)
            )
            balance = outflow + flux.sum(axis=1)
            result.append(
                dict(
                    longitude=longitude,
                    longitude_bounds=list(bounds),
                    leg=leg,
                    apex_bounds=edges[[i, j]].tolist(),
                    perimeter_order=order,
                    source_order=source,
                    flux_order=args.flux_order,
                    **values,
                    current_balance_A=(
                        balance * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
                    ).tolist(),
                    normalized_current_balance=[
                        float(d / s) if s else None for d, s in zip(balance, scale, strict=True)
                    ],
                )
            )
        path.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            "Checked dynamic patch strip",
            job,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
        return result, path

    jobs = [
        (order, source, v, leg)
        for order, source in rules
        for v in args.longitudes
        for leg in (0, 1)
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result, path in pool.map(calculate, jobs):
            rows.extend(result)
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (
        args.history,
        args.history.with_suffix(".json"),
        reference,
        reference.with_suffix(".json"),
        energy_path,
        energy_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("patch_grid.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path(__file__).with_name("potential_space_check.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=True,
        history_sha256=history["sha256"],
        reference_sha256=parent["sha256"],
        times=times.tolist(),
        reconstruction_degree=degree,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows,
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        thread_environment=thread_environment,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
