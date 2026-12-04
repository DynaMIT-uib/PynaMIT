"""Re-solve nested energy quadratures on the same boundary equations.

Source preparation is reusable across current and energy cutoffs. The
fine energy metric is then evaluated on each saved trajectory, not on
a different solution. Algebraic energy balance is reported separately
from this independent quadrature comparison.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import regular_cap_coordinates
from scripts.tools.check_igrf_source_solve import current_coordinates, energy_check
from scripts.tools.check_igrf_spectral_energy import (
    magnetic_energy,
    potential_source_moments,
    prepare_energy_currents,
)


def main():
    """Prepare sources, or integrate and audit complete histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--degree", type=int, default=48)
    parser.add_argument("--radial-order", type=int, default=32)
    parser.add_argument("--source-order", type=int, default=80)
    parser.add_argument("--source-longitudes", type=int, default=128)
    parser.add_argument("--longitude-degree", type=int, default=12)
    parser.add_argument("--solve-longitude", type=int, default=8)
    parser.add_argument("--normal-degree", type=int, default=12)
    parser.add_argument("--upper-degree", type=int, default=12)
    parser.add_argument("--energy-degrees", type=int, nargs="+", default=[24, 32, 48])
    parser.add_argument("--energy-order", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed energy experiment.")
    if (
        not args.normal_degree <= args.upper_degree <= min(args.energy_degrees)
        or max(args.energy_degrees) > args.degree
    ):
        parser.error("Energy harmonics must cover both nested potential spaces.")
    started = perf_counter()
    driver = Path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
    helpers = runpy.run_path(str(driver))
    geometry = {}
    with np.load(args.geometry) as data:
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
    field = igrf_snapshot()
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    paths = [Path(__file__), driver, args.geometry, *Path("scripts/tools").glob("check_igrf_*.py")]
    paths += [p for p in (args.prepared, args.maps) if p is not None]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    signature = np.array(
        [
            args.degree,
            args.radial_order,
            args.source_order,
            args.source_longitudes,
            args.longitude_degree,
        ]
    )
    with backend_context("numpy"):
        basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
        if args.prepared:
            prepared = dict(np.load(args.prepared))
            np.testing.assert_array_equal(prepared["options"], signature)
        else:
            Q, _ = current_coordinates(
                geometry, radial_degree=3, longitude_degree=args.longitude_degree
            )
            currents = prepare_energy_currents(
                geometry,
                basis,
                Q,
                radial_order=args.radial_order,
                radial_degree=3,
                longitude_degree=args.longitude_degree,
                order=args.source_order,
                longitudes=args.source_longitudes,
            )
            lower, upper = potential_source_moments(
                field,
                geometry,
                basis,
                radial_degree=3,
                longitude_degree=args.longitude_degree,
                order=args.source_order,
                longitudes=args.source_longitudes,
            )
            prepared = dict(
                options=signature,
                coefficients=currents["coefficients"],
                coordinates=Q,
                lower_moments=lower,
                upper_moments=upper,
            )
            np.savez_compressed(args.output.with_suffix(".sources.npz"), **prepared)
        report = dict(options=options, provenance=provenance, full_model_accepted=False)
        if args.maps is not None:
            m = args.solve_longitude
            Q, _ = current_coordinates(geometry, radial_degree=3, longitude_degree=m)
            raw, potential = helpers["source_indices"](
                3, 3, longitude_degree=m, maximum_longitude=args.longitude_degree
            )
            transform = prepared["coordinates"][raw].T @ Q
            coefficients = prepared["coefficients"] @ transform
            lower, upper = (
                prepared["lower_moments"][:, potential],
                prepared["upper_moments"][:, : 2 * m + 1],
            )
            normal = SHBasis(args.normal_degree, args.normal_degree, legendre_method="scipy")
            upper_basis = SHBasis(args.upper_degree, args.upper_degree, legendre_method="scipy")
            smooth = normal.coefficient_count + upper_basis.coefficient_count
            count = smooth + lower.shape[1]
            size = count + Q.shape[1]
            T = np.zeros((size, smooth + Q.shape[1]))
            T[:smooth, :smooth] = np.eye(smooth)
            T[smooth:count, smooth:] = Q[-lower.shape[1] :]
            T[count:, smooth:] = np.eye(Q.shape[1])
            T = regular_cap_coordinates(T, count, radial_degree=3, longitude_degree=m)
            maps = dict(np.load(args.maps))
            source_maximum = int(maps["options"][-1])
            source_rows, potential_rows = helpers["source_indices"](
                3, 3, longitude_degree=m, maximum_longitude=source_maximum
            )
            D, f = np.zeros((size, size)), np.zeros(size)
            for domain in ("inner", "upper"):
                table = {
                    k.removeprefix(domain + "_"): v
                    for k, v in maps.items()
                    if k.startswith(domain + "_")
                }
                table["footprint_potential"] = table["footprint_potential"][..., potential_rows]
                key = "sheet_current" if domain == "inner" else "magnetic"
                table[key] = table[key][..., source_rows]
                g, E, drive = helpers["load_arrays"](
                    field, table, Q, normal, upper_basis, lower=domain == "inner"
                )
                D += np.einsum("pci,pcj,p->ij", g, E, table["weights"], optimize=True)
                f += np.einsum("pci,pc,p->i", g, drive, table["weights"], optimize=True)
            times = np.array([0, 1, 5, 20, 60.0])
            metrics, histories, checks = [], [], []
            for degree in args.energy_degrees:
                keep = np.asarray(basis.n) <= degree
                current = dict(
                    basis=SHBasis(degree, degree, legendre_method="scipy"),
                    source="independent-segments",
                    current_field="free",
                    coefficients=coefficients[:, :, keep],
                    current_coordinates=Q,
                )
                H, ball = magnetic_energy(
                    current,
                    args.normal_degree,
                    lower[keep],
                    upper[keep],
                    order=args.energy_order,
                    upper_degree=args.upper_degree,
                )
                metrics.append(H)
                reduced = T.T @ H @ T
                minimum = float(np.linalg.eigvalsh(reduced)[0])
                print(f"Energy degree {degree}: minimum eigenvalue {minimum:.6g}", flush=True)
                if minimum <= 0:
                    raise ArithmeticError(
                        "Energy quadrature is not positive; no shift is allowed."
                    )
                evolution = np.linalg.solve(reduced, -np.column_stack((T.T @ D @ T, T.T @ f)))
                state, rate = trajectory(
                    dict(H=reduced, A=evolution[:, :-1], forcing=evolution[:, -1]), times
                )
                state, rate = state @ T.T, rate @ T.T
                lifting = np.zeros((2 * m + 1, size))
                lifting[:, count:] = Q[-2 * (2 * m + 1) : -(2 * m + 1)] - Q[-(2 * m + 1) :]
                history = dict(
                    H=H,
                    H_ball=ball,
                    D=D,
                    f=f,
                    state=state,
                    rate=rate,
                    times=times,
                    coordinates=Q,
                    evolution_coordinates=T,
                    upper_grazing_lifting=lifting,
                    normal_degree=np.array(args.normal_degree),
                    upper_degree=np.array(args.upper_degree),
                    radial_degree=np.array(3),
                    longitude_degree=np.array(m),
                )
                np.savez_compressed(
                    args.output.with_name(args.output.stem + f"-l{degree}.npz"), **history
                )
                histories.append(history)
                checks.append(
                    dict(
                        degree=degree,
                        minimum_energy_eigenvalue=minimum,
                        algebraic_energy=energy_check(history, state, rate, times),
                    )
                )
            for history, check in zip(histories, checks, strict=True):
                check["finest_energy_on_same_trajectory"] = energy_check(
                    dict(history, H=metrics[-1]), history["state"], history["rate"], times
                )
            report["histories"] = checks
        report["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
