"""Reproject the same upper potential and re-solve with matching energy.

This changes only numerical harmonic integration. Boundary traces, FAC,
loads and evolved coordinates are fixed. Green's identity reassembles
every upper-potential energy pairing with the gap AND lower ball. The
old projection must reproduce the stored matrix before its replacement.
No matrix shift, modal deletion or fitted electric correction is used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    potential_energy_pairings,
    potential_harmonics,
)
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import chart_quadrature, energy_check
from scripts.tools.check_igrf_spectral_energy import energy_modes
from scripts.tools.check_igrf_tube_field import tube_jacobian


def upper_energy(h, sources, coefficients):
    """Complete regular-potential energy from the outer normal trace."""
    degree = int(h["energy_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    keep = np.asarray(SHBasis(48, 48, legendre_method="scipy").n) <= degree
    currents = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=sources["coefficients"][:, :, keep],
        current_coordinates=h["coordinates"],
    )
    normal = (
        energy_modes(
            currents,
            12,
            OUTER,
            sources["lower_moments"][keep],
            sources["upper_moments"][keep],
            upper_degree=16,
        )[0]
        @ h["reference_embedding"]
    )
    normal += ell[:, None] / OUTER * h["boundary_correction_coefficients"]
    # Added lower potentials have zero upper scalar trace, but NOT zero
    # upper normal field. Include their energy cross terms too.
    lower_count = int(h["lower_potential_degree"]) * (int(h["lower_potential_degree"]) + 2)
    added = np.flatnonzero((ell > 12) & (ell <= int(h["lower_potential_degree"])))
    factor = (2 * ell + 1) / (ell + 1) * (INNER / OUTER) ** (ell + 2)
    normal[added, 168 + np.arange(len(added))] = factor[added]
    lower_basis = SHBasis(
        int(h["lower_interface_degree"]), int(h["lower_interface_degree"]), legendre_method="scipy"
    )
    jump = h["lower_interface_coefficients"][np.asarray(lower_basis.n) <= degree]
    q = -ell[:, None] * (ell[:, None] + 1) / (INNER * (2 * ell[:, None] + 1)) * jump
    start = int(h["upper_interface_start"])
    normal[:, lower_count:start] = factor[:, None] * q
    rows = slice(start, start + coefficients.shape[1])
    np.testing.assert_array_equal(normal[:, rows], 0)
    full_basis = SHBasis(
        int(h["upper_interface_degree"]), int(h["upper_interface_degree"]), legendre_method="scipy"
    )
    C = coefficients[np.asarray(full_basis.n) <= degree]
    self_energy, cross = potential_energy_pairings(C, basis, normal)
    H = h["H"].copy()
    H[rows, :], H[:, rows], H[rows, rows] = cross, cross.T, self_energy
    return H


def main():
    """Refine projection, holding physical space and work fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    source_path = root.parent / "igrf_work_resolution_audit_2026-10-14/energy-fine-l48.sources.npz"
    h, sources = (dict(np.load(p)) for p in (args.history, source_path))
    with np.load(geometry_path) as data:
        geometry = dict(
            region="cap",
            **{k: data[f"cap_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
    H0 = upper_energy(h, sources, h["upper_interface_coefficients"])
    np.testing.assert_allclose(H0, h["H"], atol=2e-15, rtol=0)
    degree = int(h["upper_interface_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    smooth = SHBasis(16, 16, legendre_method="scipy")
    rule = chart_quadrature(
        {"cap": geometry},
        "upper",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
    )
    C = np.zeros_like(h["upper_interface_coefficients"])
    for begin in range(0, len(rule["points"]), 256):
        table = {k: v[begin : begin + 256] for k, v in rule.items()}
        _, J = tube_jacobian(geometry, table["labels"])
        _, gradient = enriched_potential_traces(
            table["points"],
            table["labels"],
            table["leg"],
            J[np.arange(len(J)), :, table["leg"]],
            smooth,
            interface_order=int(h["upper_interface_radial_degree"]),
            longitude_degree=12,
        )
        # Project the actual normalized trace. Inconsistent treatment of
        # overlapping raw shapes amplifies their quadrature errors.
        gradient = gradient @ h["upper_potential_coordinates"]
        C += potential_harmonics(table["points"], table["weights"], gradient, basis)
    print("Prepared upper gradient projection", C.shape, flush=True)
    H = upper_energy(h, sources, C)
    T = h["evolution_coordinates"]
    Hr, Dr, fr = T.T @ H @ T, T.T @ h["D"] @ T, T.T @ h["f"]
    resolution = energy_resolution(Hr)
    if not resolution["numerically_resolved"]:
        raise ArithmeticError(f"Upper projection leaves unresolved energy: {resolution}")
    evolution = np.linalg.solve(Hr, -np.column_stack((Dr, fr)))
    state, rate = trajectory(dict(H=Hr, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"])
    saved = dict(
        h,
        H=H,
        upper_interface_coefficients=C,
        state=state @ T.T,
        rate=rate @ T.T,
        upper_harmonic_projection=np.array("gradient same-rule normalized trace"),
    )
    np.savez_compressed(destination, **saved)
    paths = [
        Path(__file__),
        args.history,
        geometry_path,
        source_path,
        Path("scripts/tools/check_igrf_interface_potential.py"),
    ]
    energy = energy_check(saved, saved["state"], saved["rate"], saved["times"])
    old_on_new = energy_check(dict(saved, H=h["H"]), saved["state"], saved["rate"], saved["times"])
    changes = {}
    for key in ("state", "rate"):
        difference = saved[key] - h[key]
        denominator = np.einsum("ti,ij,tj->", saved[key], H, saved[key])
        changes[key + "_relative_energy_norm"] = float(
            np.sqrt(np.einsum("ti,ij,tj->", difference, H, difference) / denominator)
        )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        history=str(destination),
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        options=dict(order=args.order, longitudes=args.longitudes),
        energy_resolution=resolution,
        changes=changes,
        algebraic_energy=energy,
        preceding_projection_energy_on_same_history=old_on_new,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", destination, changes, flush=True)


if __name__ == "__main__":
    main()
