"""Overintegrate upper work in fixed magnetic coordinates.

The expensive Green source traces have their own interpolation order.
Only those traces are interpolated, separately on each cap. Geometry,
native and interface potentials, impedance and drive are evaluated at
the work nodes. All work blocks and cross terms use the SAME rule.
Magnetic energy, current constraints and lower work remain unchanged.

This separates work quadrature from source interpolation and spatial
approximation. Neither an excellent algebraic budget nor convergence
of the interpolant certifies the underlying Green source integration.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import interpolate_upper_sources
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    potential_field_array,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def integrate_work(field, geometry, table, sources, history, *, batch_size=256):
    """Integrate g_i . Z g_j and g_i . drive in saved coordinates."""
    lower = SHBasis(12, 12, legendre_method="scipy")
    upper = SHBasis(16, 16, legendre_method="scipy")
    start = int(history["upper_interface_start"])
    size = history["H"].shape[0]
    D, f = np.zeros((size, size)), np.zeros(size)
    for begin in range(0, len(table["points"]), batch_size):
        part = slice(begin, begin + batch_size)
        x, labels, legs = (table[k][part] for k in ("points", "labels", "leg"))
        _, jac = tube_jacobian(geometry, labels)
        jac = jac[np.arange(len(x)), :, legs]
        _, gradient = enriched_potential_traces(
            x,
            labels,
            legs,
            jac,
            upper,
            interface_order=int(history["upper_interface_radial_degree"]),
            longitude_degree=int(history["upper_interface_longitude_degree"]),
        )
        smooth = (
            potential_field_array(x, lower) @ history["reference_embedding"][: 2 * start, :start]
        )
        B = np.concatenate(
            (
                smooth,
                gradient @ history["upper_potential_coordinates"],
                sources[part, :, :250],
                sources[part, :, 250:] @ history["coordinates"],
            ),
            axis=-1,
        )
        g, E, drive = boundary_electric(field, x, B)
        weights = table["weights"][part]
        D += np.einsum("pci,pcj,p->ij", g, E, weights, optimize=True)
        f += np.einsum("pci,pc,p->i", g, drive, weights, optimize=True)
    return D, f


def main():
    """Re-solve fixed spaces with separate numerical controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--source-order",
        type=int,
        choices=(16, 24),
        default=24,
        help="Prepared source-grid order, not the order of its Green integrals",
    )
    parser.add_argument(
        "--rules", nargs="+", required=True, help="ORDER:LONGITUDES:dipole_mu|endpoint_mu"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    source_path = root / "upper-q24-budget.npz"
    maps_path = previous / "matched-mu16-lower12.maps.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    driver_path = root.parent / "igrf_ribbon_audit_2026-10-14/current_control.py"
    maps, fine_sources = dict(np.load(maps_path)), dict(np.load(source_path))
    with np.load(geometry_path) as data:
        geometry = dict(
            region="cap",
            **{k: data[f"cap_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
    source_table = (
        fine_sources
        if args.source_order == 24
        else {k.removeprefix("upper_"): v for k, v in maps.items() if k.startswith("upper_")}
    )
    ns = 64 if args.source_order == 24 else 48
    source_values = np.concatenate(
        (source_table["footprint_potential"][:, :3], source_table["magnetic"]), axis=-1
    ).reshape(2, args.source_order, ns, 3, 600)
    direct_values = np.concatenate(
        (fine_sources["footprint_potential"][:, :3], fine_sources["magnetic"]), axis=-1
    )
    field = igrf_snapshot()
    load_arrays = runpy.run_path(str(driver_path))["load_arrays"]
    inner = {k.removeprefix("inner_"): v for k, v in maps.items() if k.startswith("inner_")}
    paths = [
        Path(__file__),
        geometry_path,
        source_path,
        maps_path,
        driver_path,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "history"
        },
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        histories=[],
    )
    histories, lower_work = {}, {}
    for path in args.history:
        h = dict(np.load(path))
        if str(h["upper_potential_space"]) != "enriched":
            parser.error("This control requires the enriched potential space.")
        p = int(h["upper_interface_radial_degree"])
        if p in histories:
            parser.error("Use one history for each interface order.")
        g, E, drive = load_arrays(
            field,
            inner,
            h["coordinates"],
            SHBasis(12, 12, legendre_method="scipy"),
            SHBasis(16, 16, legendre_method="scipy"),
            lower=True,
        )
        g, E = g @ h["reference_embedding"], E @ h["reference_embedding"]
        Dl = np.einsum("pci,pcj,p->ij", g, E, inner["weights"], optimize=True)
        fl = np.einsum("pci,pc,p->i", g, drive, inner["weights"], optimize=True)
        # Check the embedding and all cross terms against the saved
        # direct rule before changing interpolation or quadrature.
        Du, fu = integrate_work(field, geometry, fine_sources, direct_values, h)
        np.testing.assert_allclose(Dl + Du, h["D"], rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(fl + fu, h["f"], rtol=2e-10, atol=1e-16)
        histories[p], lower_work[p] = h, (Dl, fl)
        print("Verified direct work and fixed coordinates", p, flush=True)
    for rule in args.rules:
        q, nv, coordinate = rule.split(":")
        q, nv = int(q), int(nv)
        started = perf_counter()
        table = chart_quadrature(
            {"cap": geometry}, "upper", order=q, longitudes=nv, coordinate=coordinate
        )
        mu = np.sin(table["labels"][: q * nv : nv, 0])
        values = interpolate_upper_sources(source_values, mu, nv).reshape(-1, 3, 600)
        for p, h in histories.items():
            Du, fu = integrate_work(field, geometry, table, values, h)
            Dl, fl = lower_work[p]
            D, f = Dl + Du, fl + fu
            T = h["evolution_coordinates"]
            H = T.T @ h["H"] @ T
            evolution = np.linalg.solve(H, -np.column_stack((T.T @ D @ T, T.T @ f)))
            state, rate = trajectory(
                dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"]
            )
            updated = dict(
                h,
                D=D,
                f=f,
                state=state @ T.T,
                rate=rate @ T.T,
                work_source_order=np.array(args.source_order),
                work_order=np.array(q),
                work_longitudes=np.array(nv),
                work_coordinate=np.array(coordinate),
            )
            destination = args.output.with_name(
                args.output.stem + f"-{coordinate}-q{q}-n{nv}-p{p}.npz"
            )
            if destination.exists():
                raise FileExistsError(destination)
            np.savez_compressed(destination, **updated)
            row = dict(
                history=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                interface_order=p,
                work_order=q,
                work_longitudes=nv,
                work_coordinate=coordinate,
                source_order=args.source_order,
                discrete_energy=energy_check(
                    updated, updated["state"], updated["rate"], updated["times"]
                ),
                old_work_on_same_trajectory=energy_check(
                    h, updated["state"], updated["rate"], updated["times"]
                ),
                elapsed_seconds=perf_counter() - started,
            )
            report["histories"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(rule, "p", p, "saved", round(row["elapsed_seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
