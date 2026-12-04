"""Locate current-field integration error along the near-separator line.

Refine flux-sheet quadrature without any potential field or ribbon
integration. Keep the actual rates, both totals and both hemispheres.
This is a targeted field diagnostic, not an endpoint or model pass.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SphericalGrid
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Retain signed fields and isolate source quadrature errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flux-orders", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--surface-order", type=int, default=160)
    parser.add_argument("--apex-probes-only", action="store_true")
    args = parser.parse_args()
    root = Path("docs/validation")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extension = root / "mage_lifted_quadratic_E5120_2026-10-08.npz"
    data, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    _, rates, _ = upper_history_extension(extension, history, samples, degree=192)
    native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    current_rate = rates[U : U + J, :, :2]
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    flux = a / R * 1.001
    foot = np.rad2deg(np.arcsin(np.sqrt(flux)))
    north = np.array([85.0, 89.5] if args.apex_probes_only else [foot + 0.01, 70.0, 85.0, 89.5])
    theta = np.repeat(np.r_[north, 180 - north], 2)
    grid = SphericalGrid(theta=theta, phi=np.tile([0, 15], 2 * len(north)))
    radii = a * np.sin(np.deg2rad(theta)) ** 2 / flux
    fields = []
    for order in args.flux_orders:
        evaluate = prepare_current_layer_field(
            currents,
            grazing_orders=currents.orders,
            current_indices=data["current_indices"],
            flux_order=order,
            surface_order=args.surface_order,
            image_order=64,
            image_degree=64,
        )
        fields.append(np.asarray(evaluate(grid, radii)(current_rate)))
        print("Flux order", order, "seconds", perf_counter() - started, flush=True)
    values = np.stack(fields)
    values = np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)
    increments = np.diff(values, axis=0)
    sources += [
        extension,
        Path(__file__),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
    ]
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        flux_orders=args.flux_orders,
        surface_order=args.surface_order,
        flux_label=flux,
        samples=samples,
        states=["reference", "response", "correction"],
        theta_deg=theta.tolist(),
        phi_deg=np.asarray(grid.phi).tolist(),
        radii_m=radii.tolist(),
        axes=["quadrature", "component", "probe", "sample", "state"],
        current_magnetic_rate_T_s=values.tolist(),
        increments_T_s=increments.tolist(),
        maximum_vector_increments_by_probe_T_s=np.linalg.norm(increments, axis=1)
        .max(axis=2)
        .tolist(),
        elapsed_seconds=perf_counter() - started,
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(sources)
        ],
    )
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
