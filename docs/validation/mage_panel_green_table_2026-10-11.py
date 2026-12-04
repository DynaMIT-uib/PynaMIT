"""Prepare a compact native Green table by panel accumulation.

One real Fourier phase suffices for the radial energy Gram. Keep its
actual harmonic/current indices explicit. The second phase is obtained
by the existing exact Fourier symmetry, not by dropping a physical
mode. Geometry and source integration are unchanged; explicit degree
arguments also permit a larger current space for combined refinement.
This is an experimental geometry table, not a new simulation history.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.basis import BasisSubset
from kompe.math import as_linear_map
from scripts.tools.check_gap_reconstruction import (
    dipole_current_log_coefficients,
    poloidal_green_table,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Prepare all regular-current modes of the actual m=6 sector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, required=True)
    parser.add_argument("--quadrature-order", type=int, required=True)
    parser.add_argument("--current-degree", type=int, default=32)
    parser.add_argument("--degree", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    parent = Path("simulation/validation-gap-2026-10-07/current32-sector6-field512-P512.npz")
    with np.load(parent) as saved:
        a, R, M = (float(saved[k]) for k in ("inner_radius", "outer_radius", "dipole_moment"))
        source_order = int(saved["source_order"])
    currents = DipoleCurrentBasis(
        args.current_degree, 6, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    basis = SHBasis(args.degree, 6)
    phase = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    phase = phase[np.argmax(abs(currents.embedding.to_matrix()), axis=0)]
    indices = np.flatnonzero(phase == 6)
    coefficients = np.zeros((currents.coefficient_count, len(indices)))
    coefficients[indices, np.arange(len(indices))] = 1
    coordinates = as_linear_map(coefficients)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    harmonic_indices = np.flatnonzero(signed == -6)
    selected_basis = BasisSubset(basis, harmonic_indices)
    nodes = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.panels + 1))) / 2
    sampled, last = 0, 0.0
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        panels=args.panels,
        panel_quadrature_order=args.quadrature_order,
        source_order=source_order,
        degree=args.degree,
        current_degree=args.current_degree,
        fourier_order=6,
        source_radii_expected=args.panels * args.quadrature_order,
        sources=[],
    )
    for p in (
        Path(__file__),
        parent,
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
    ):
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )

    def source(r):
        nonlocal sampled, last
        value = (
            currents.projection_operator(
                basis, r, component="divergence_free", quadrature_order=source_order
            )
            @ coordinates
        ).to_array()[:, harmonic_indices]
        sampled += len(r)
        elapsed = perf_counter() - started
        if elapsed - last >= 30:
            report["progress"] = dict(source_radii=sampled, elapsed_seconds=elapsed)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(report["progress"], flush=True)
            last = elapsed
        return value

    def logarithm(r):
        return dipole_current_log_coefficients(currents, basis, r, coefficients=coefficients)[
            :, harmonic_indices
        ]

    args.output.write_text(json.dumps(report, indent=2) + "\n")
    radial, tangential = poloidal_green_table(
        selected_basis,
        source,
        nodes,
        quadrature_order=args.quadrature_order,
        logarithmic_coefficients=logarithm,
    )
    report.update(completed=True, elapsed_seconds=perf_counter() - started, source_radii=sampled)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        radial=radial,
        tangential=tangential,
        radii=nodes,
        current_indices=indices,
        harmonic_indices=harmonic_indices,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        degree=args.degree,
        max_order=6,
        current_degree=args.current_degree,
        current_coordinates=currents.coordinate_convention,
        source_order=source_order,
        panels=args.panels,
        green_order=args.quadrature_order,
        green_quadrature="panel-apex-log-moments",
        metadata_json=json.dumps(report),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Completed", args.output, report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
