"""Qualify the whole current-energy operator, not a few histories.

Refine the positive volume quadrature and optionally the harmonic Green
table of the SAME volume/paired/grazing current space. Generalized
eigenvalues measure the energy ratio in every represented direction.
They are diagnostics: no eigenvalue is truncated, clipped or used as a
regularizer, and this command does not re-solve the saved evolution.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scipy.linalg import eigvalsh
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    poloidal_field_interpolator,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main(argv=None):
    """Compare saved current directions with a refined energy Gram."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--table", type=Path, help="Default: the checkpoint's volume table.")
    parser.add_argument(
        "--degree",
        type=int,
        help="Truncate this table, retaining its radial nodes and source quadrature.",
    )
    parser.add_argument(
        "--panels",
        type=int,
        required=True,
        help="Radial panels for energy quadrature, not the Green-field table.",
    )
    parser.add_argument(
        "--radial-stride",
        type=int,
        default=1,
        help="Use every kth table node to isolate radial interpolation error.",
    )
    parser.add_argument("--angular-order", type=int, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON report and sibling NPZ.")
    args = parser.parse_args(argv)
    if args.output.suffix != ".json":
        parser.error("Use a .json report path; the matrix is saved beside it as .npz.")
    if min(args.panels, args.angular_order, args.radial_order, args.radial_stride) < 1:
        parser.error("Use positive energy quadrature orders.")
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        settings, native = meta["settings"], meta["native"]
        if any(name in saved for name in ("state_embedding", "current_embedding")):
            raise NotImplementedError("Use the untransformed current coordinates.")
        key = str(settings["inner_degree"]) + "/"
        nu, nv = saved[key + "Pu"].shape[1], saved[key + "Pv"].shape[1]
        original = saved[key + "H"][nu:-nv, nu:-nv].copy()
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    if args.table is None:
        args.table = Path(meta["table"])
    with backend_context("numpy"):
        currents = DipoleCurrentBasis(
            meta["current_degree"],
            meta["longitude_order"],
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
        )
        with np.load(args.table) as table:
            if bool(table["boundary_only"]):
                raise ValueError("Energy requires a volume table, not boundary traces alone.")
            for name, expected in (
                ("inner_radius", a),
                ("outer_radius", R),
                ("dipole_moment", M),
                ("current_degree", currents.degree),
                ("max_order", currents.max_order),
                ("current_coordinates", currents.coordinate_convention),
            ):
                if table[name] != expected:
                    raise ValueError(f"The refined table must preserve {name}.")
            full_basis = SHBasis(int(table["degree"]), currents.max_order)
            degree = full_basis.max_degree if args.degree is None else args.degree
            if not max(1, currents.max_order) <= degree <= full_basis.max_degree:
                parser.error(
                    "The energy field degree must resolve all phases and fit in the table."
                )
            basis = SHBasis(degree, currents.max_order)
            keep = full_basis.n <= degree
            if (table["radii"].size - 1) % args.radial_stride:
                parser.error("The radial stride must retain both boundaries exactly.")
            radii = table["radii"][:: args.radial_stride]
            poloidal = poloidal_field_interpolator(
                basis,
                radii,
                table["radial"][:: args.radial_stride, keep],
                table["tangential"][:: args.radial_stride, keep],
            )
            source_order = int(table["source_order"])
            field_settings = {
                name: table[name].item()
                for name in ("degree", "panels", "green_order", "source_order", "green_quadrature")
            }
            field_settings["effective_source_order"] = max(
                source_order,
                (full_basis.max_degree + currents.max_order + 2 * currents.degree + 3) // 2,
            )
        g = settings["grazing_order"]
        grazing = (
            np.r_[np.arange(g + 1), -np.arange(1, g + 1)] if g is not None else np.array([], int)
        )
        edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.panels + 1))) / 2
        refined = np.asarray(
            continuous_current_energy(
                currents,
                basis,
                poloidal,
                edges,
                source_order=source_order,
                angular_order=args.angular_order,
                radial_order=args.radial_order,
                grazing_orders=grazing,
            )
        )
    # Preserve the Gram itself. Symmetric roundoff is removed only in
    # the eigensolver input; it is not an energy correction.
    eigenvalues = eigvalsh((original + original.T) / 2, (refined + refined.T) / 2)
    paths = {"checkpoint": args.checkpoint, "table": args.table}
    hashes = {}
    for name, path in paths.items():
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        meaning="Saved energy divided by refined energy in EVERY current-space direction; evaluation only, not a re-solved or validated trajectory.",
        checkpoint=str(args.checkpoint),
        table=str(args.table),
        sha256=hashes,
        current_coordinates=currents.coordinate_convention,
        current_degree=currents.degree,
        max_order=currents.max_order,
        grazing_orders=grazing.tolist(),
        current_count=original.shape[0],
        field_settings=field_settings,
        evaluated_field_degree=basis.max_degree,
        evaluated_radial_panels=radii.size - 1,
        energy_quadrature=dict(
            panels=args.panels, angular=args.angular_order, radial=args.radial_order
        ),
        relative_energy_eigenvalues=eigenvalues.tolist(),
        maximum_relative_energy_change=float(abs(eigenvalues - 1).max()),
        elapsed_seconds=perf_counter() - started,
    )
    np.savez(args.output.with_suffix(".npz"), H=refined, metadata_json=json.dumps(report))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Relative energy range",
        eigenvalues[[0, -1]],
        "seconds",
        report["elapsed_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
