"""Reintegrate the lower load in exactly the same magnetic coordinates.

Change quadrature, not the potential/current space, source interpolant,
energy, upper load, or physical boundary conditions. Reassemble every
lower resistance pairing together. The preceding rule is explicit and
must reproduce the saved free-lower rows before it can be replaced.
No new QR normalization, filtering, or residual correction is applied.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import regional_traces
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    spherical_arrays,
)


def lower_work(h, sources, geometry, projection, *, order, longitudes):
    """Integral K_i dot R K_j, with all lower sources on one rule."""
    work = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    # Only the tangential load is used, not the source magnetic field
    # or scalar gauge. Keep n cross outside Cartesian interpolation.
    gradient = interpolate_lower_sources(sources["footprint_potential"][:, 4:7], sources, work)
    current = interpolate_lower_sources(sources["sheet_current"], sources, work)
    basis = SHBasis(
        int(h["lower_potential_degree"]), int(h["lower_potential_degree"]), legendre_method="scipy"
    )
    ell = np.asarray(basis.n)
    ordered = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    start = int(h["upper_interface_start"])
    stop = start + h["upper_interface_coefficients"].shape[1]
    rows = np.r_[np.arange(start), np.arange(stop, len(h["H"]))]
    D = np.zeros((len(rows), len(rows)))
    field = igrf_snapshot()
    for first in range(0, len(work["points"]), 256):
        part = slice(first, first + 256)
        table = {k: v[part] for k, v in work.items()}
        _, n, _, G = spherical_arrays(table["points"], basis)
        smooth = -G * ((2 * ell + 1) / (ell * (ell + 1)))
        _, regional = regional_traces(
            table,
            geometry,
            int(h["lower_interface_order"]),
            logarithmic=bool(h["lower_interface_logarithmic"]),
            shared_footprints=bool(h["lower_interface_shared_footprints"]),
            radial_intervals=int(h["lower_interface_intervals"]),
        )
        # Subtract the retained component BEFORE QR normalization,
        # exactly as in the original assembly. Expanding the two large
        # terms separately loses accuracy in near-overlapping columns.
        regional = (regional - G @ projection / INNER) @ h["lower_interface_coordinates"]
        jumps = np.concatenate((smooth[..., ordered], regional, gradient[part]), axis=-1)
        K = np.concatenate(
            (
                np.cross(n, jumps.transpose(2, 0, 1)).transpose(1, 2, 0),
                current[part] @ h["coordinates"],
            ),
            axis=-1,
        )
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
    return rows, D


def main():
    """Control work integration without changing the evolved space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--harmonics", type=Path, required=True)
    parser.add_argument("--previous-order", type=int, required=True)
    parser.add_argument("--previous-longitudes", type=int, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    source_path = root / "lower-direct-q24.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    h, sources = (dict(np.load(p)) for p in (args.history, source_path))
    with np.load(args.harmonics) as prepared:
        basis = SHBasis(int(prepared["degree"]), int(prepared["degree"]), legendre_method="scipy")
        projection = prepared["coefficients"][
            np.asarray(basis.n) <= int(h["lower_potential_degree"])
        ]
        np.testing.assert_array_equal(
            projection @ h["lower_interface_coordinates"], h["lower_interface_projection"]
        )
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    rows, old = lower_work(
        h,
        sources,
        geometry,
        projection,
        order=args.previous_order,
        longitudes=args.previous_longitudes,
    )
    D = h["D"].copy()
    D[np.ix_(rows, rows)] -= old
    start = int(h["upper_interface_start"])
    # Zero upper scalar trace means these modes do no upper work.
    mismatch = float(np.max(abs(D[:start])))
    np.testing.assert_allclose(D[:start], 0, rtol=0, atol=3e-13)
    print("Reproduced preceding lower work; maximum free-row error", mismatch, flush=True)
    _, new = lower_work(
        h, sources, geometry, projection, order=args.order, longitudes=args.longitudes
    )
    D[np.ix_(rows, rows)] += new
    T = h["evolution_coordinates"]
    H, Dr, f = T.T @ h["H"] @ T, T.T @ D @ T, T.T @ h["f"]
    minimum = float(np.linalg.eigvalsh((Dr + Dr.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Lower-work refinement lost passivity: {minimum}")
    evolution = np.linalg.solve(H, -np.column_stack((Dr, f)))
    state, rate = trajectory(dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"])
    saved = dict(
        h,
        D=D,
        state=state @ T.T,
        rate=rate @ T.T,
        lower_work_order=args.order,
        lower_work_longitudes=args.longitudes,
    )
    np.savez_compressed(destination, **saved)
    changes = {}
    for key in ("state", "rate"):
        difference = saved[key] - h[key]
        changes[key + "_relative_energy_norm"] = float(
            np.sqrt(
                np.einsum("ti,ij,tj->", difference, h["H"], difference)
                / np.einsum("ti,ij,tj->", saved[key], h["H"], saved[key])
            )
        )
    paths = [
        Path(__file__),
        args.history,
        args.harmonics,
        source_path,
        geometry_path,
        root / "lower_enrichment.py",
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                preceding_free_row_max_error=mismatch,
                minimum_symmetric_work_eigenvalue=minimum,
                changes=changes,
                energy=energy_check(saved, saved["state"], saved["rate"], saved["times"]),
                refined_work_on_preceding_history=energy_check(
                    saved, h["state"], h["rate"], h["times"]
                ),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved", destination, changes, flush=True)


if __name__ == "__main__":
    main()
