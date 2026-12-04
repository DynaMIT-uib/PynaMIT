"""Separate current-source and potential quadrature on one native line.

Reuse the potential contribution and boundary laws from a named replay.
Integrate the same current rate independently at chosen source and
ribbon orders. The default retains the original closed-line experiment;
--all-connections includes both cap families in the selected replay.
This is linear decomposition, not a corrected state or a fitted or
subtracted model residual. Potential convergence is checked separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_gap_impedance import _ribbon_field_values
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)


def main():
    """Keep both phases, total histories and signed contributions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flux-order", type=int, default=128)
    parser.add_argument("--ribbon-orders", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--theta-intervals", type=int, default=8)
    parser.add_argument("--upper-extension", type=Path, required=True)
    parser.add_argument("--point-indices", type=int, nargs="+")
    parser.add_argument("--surface-order", type=int, default=160)
    parser.add_argument("--image-order", type=int, default=64)
    parser.add_argument("--image-degree", type=int, default=64)
    parser.add_argument(
        "--replay",
        type=Path,
        default=Path("docs/validation/mage_lifted_separator_offset001_Q20_2026-10-11.json"),
    )
    parser.add_argument("--all-connections", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    root = Path("docs/validation")
    started = perf_counter()
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extension = args.upper_extension
    replay_path = args.replay
    replay = json.loads(replay_path.read_text())
    assert replay["completed"] and replay["separator_offsets"] is not None
    assert replay["state_upper_degree"] == 192 and replay["quadratic_cusp"]
    assert replay["states"] == ["reference", "response"]
    history_source = dict(
        path=str(extension.resolve()), sha256=hashlib.sha256(extension.read_bytes()).hexdigest()
    )
    if history_source not in replay["sources"]:
        raise ValueError("The potential replay must use this exact upper-extension history.")
    data, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    _, rates, _ = upper_history_extension(extension, history, samples, degree=192)
    assert samples == replay["samples"]
    native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    current_rate = rates[U : U + J, :, :2]
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    field = prepare_current_layer_field(
        currents,
        grazing_orders=currents.orders,
        current_indices=data["current_indices"],
        flux_order=args.flux_order,
        surface_order=args.surface_order,
        image_order=args.image_order,
        image_degree=args.image_degree,
        cache_size=1024,
    )
    closed = np.asarray(replay["closed"])
    keep = np.flatnonzero(np.ones_like(closed) if args.all_connections else closed)
    if args.point_indices is not None:
        keep = np.asarray(args.point_indices)
        if np.any((keep < 0) | (keep >= len(closed))) or len(np.unique(keep)) != len(keep):
            parser.error("Point indices must select distinct probes from the potential replay.")
    flux = np.asarray(replay["ribbon_flux_labels"])[keep]
    phi = np.asarray(replay["phi_deg"])[keep]
    start, end = np.asarray(replay["theta_deg"])[:, keep]
    sources += [
        extension,
        replay_path,
        Path(__file__),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_gap_impedance.py"),
        Path("scripts/tools/check_lifted_endpoints.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
        Path("src/pynamit/simulation/electrodynamics/field_line_induction.py"),
    ]
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response"],
        axes=["component", "phase", "sample", "state"],
        flux_order=args.flux_order,
        surface_order=args.surface_order,
        image_order=args.image_order,
        image_degree=args.image_degree,
        theta_intervals=args.theta_intervals,
        flux_labels=flux.tolist(),
        phi_deg=phi.tolist(),
        theta_deg=np.stack((start, end)).tolist(),
        closed=closed[keep].tolist(),
        separator_offsets=replay["separator_offsets"],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(sources)
        ],
        checks=[],
    )
    for key in ("transported_V_m", "required_V_m"):
        report[key] = np.asarray(replay["electric_endpoints"][key])[:, keep].tolist()
    potential = (
        replay["ribbon_potential"]["inductive_V_m"]
        if "ribbon_potential" in replay
        else replay["mapped_electric"]["potential_inductive_V_m"]
    )
    report["potential_inductive_V_m"] = np.asarray(potential)[:, keep].tolist()
    sampled = 0
    last_update = 0

    arrays = dict(current_indices=data["current_indices"])

    def magnetic_operator(grid, radii):
        nonlocal sampled, last_update
        value = field(grid, radii).to_array()
        sampled += grid.size
        elapsed = perf_counter() - started
        if elapsed - last_update >= 60:
            last_update = elapsed
            report["progress"] = dict(sampled_points=sampled, elapsed_seconds=elapsed)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(report["progress"], flush=True)
        return value

    for order in args.ribbon_orders:
        ribbon = dipole_ribbon_quadrature(
            M / a * flux,
            phi,
            start,
            end,
            dipole_moment=M,
            quadrature_order=order,
            theta_breaks=np.linspace(0, 180, args.theta_intervals + 1)[1:-1],
        )
        _, induction = ribbon_electric_field_operators(ribbon)
        integral = np.asarray(induction(_ribbon_field_values(magnetic_operator, ribbon)))
        arrays[f"Q{order}/current_ribbon_array"] = integral
        current = np.einsum("cpj,jsl->cpsl", integral, current_rate)
        residual = (
            np.asarray(report["transported_V_m"])
            + report["potential_inductive_V_m"]
            + current
            - report["required_V_m"]
        )
        # Adjacent entries retain the two real m=6 phases on each line.
        amplitude = np.linalg.norm(residual[2].reshape(-1, 2, len(samples), 2), axis=1)
        report["checks"].append(
            dict(
                ribbon_order=order,
                current_inductive_V_m=current.tolist(),
                residual_V_m=residual.tolist(),
                maximum_phi_longitude_amplitude_V_m=amplitude.max(axis=(0, 1)).tolist(),
                elapsed_seconds=perf_counter() - started,
            )
        )
        print(report["checks"][-1]["maximum_phi_longitude_amplitude_V_m"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
        )
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
