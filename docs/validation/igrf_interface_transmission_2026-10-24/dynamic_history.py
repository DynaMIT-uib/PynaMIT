"""Evolve the matched direct-source IGRF trial from equilibrium.

Keep H*xdot = -D*x - f*a(t), including all FACs, sheets and potential
coordinates. The prescribed reference rises smoothly from a=1 to 1.5
with a twenty-second timescale. The saved steady solution is the actual
initial condition; no projection, reset or new exterior state enters.

Source QR and energy coordinates are invertible changes of variables.
The symmetric part of H defines the coordinate metric, NOT a repaired
ODE mass. Retain the raw mass and report its antisymmetric contribution
to the energy balance. Matrix checks are not independent physical
validation: boundaries, current reconstruction and Faraday still need
evaluation on this exact trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from energy_conditioning import (
    change_current_coordinates,
    current_source_factor,
    trajectory_energy_balance,
)
from scipy.linalg import cholesky, eigvalsh, expm, solve, solve_triangular
from scripts.tools.check_igrf_loaded import drive_amplitude


def evolve(H, D, f, initial, times):
    """Exact affine evolution in resolved quadratic-energy coordinates.

    S=(H+H.T)/2=L*L.T, z=L.T*x. Both test and state axes transform:
    (L^-1 H L^-T)*zdot = -(L^-1 D L^-T)*z - L^-1 f*a(t).
    The known drive has two scalar exponential coefficients. They are
    evaluation devices, not extra physical degrees of freedom.
    """
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or not np.all(np.isfinite(times))
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Use finite, increasing sample times starting at zero.")
    scale = np.sqrt(np.diag(H))
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ArithmeticError("Nonpositive or nonfinite magnetic self energy.")
    metric = (H + H.T) / 2
    values = eigvalsh(metric / scale[:, None] / scale)
    threshold = len(H) * np.finfo(H.dtype).eps * values[-1]
    if values[0] <= threshold:
        raise ArithmeticError(f"Unresolved energy: minimum {values[0]}, roundoff {threshold}.")
    L = cholesky(metric, lower=True)
    mass = solve_triangular(L, solve_triangular(L, H, lower=True).T, lower=True).T
    work = solve_triangular(L, solve_triangular(L, D, lower=True).T, lower=True).T
    force = solve_triangular(L, f, lower=True)
    rhs = solve(mass, -np.column_stack((work, force)))
    size = len(initial)
    generator = np.zeros((size + 2, size + 2))
    generator[:size, :size] = rhs[:, :size]
    generator[:size, -2], generator[:size, -1] = 1.5 * rhs[:, -1], -0.5 * rhs[:, -1]
    generator[-1, -1] = -1 / 20
    z0 = np.r_[L.T @ initial, 1, 1]
    print("Energy coordinates resolved; evaluating matrix exponential", size, flush=True)
    # Integer-time reuse is only an optimization. Larger finite times
    # use the direct exponential without overflowing the tick counter.
    if times[-1] < 2**63 and np.all(times == np.floor(times)):
        ticks = times.astype(np.int64)
        interval = np.gcd.reduce(ticks)
        z = np.tile(z0, (len(times), 1))
        if interval:
            power, ticks = expm(generator * interval), ticks // interval
            while np.any(ticks):
                odd = ticks % 2 == 1
                z[odd] = z[odd] @ power.T
                ticks //= 2
                if np.any(ticks):
                    power = power @ power
    else:
        z = np.array([expm(generator * t) @ z0 for t in times])
    state = solve_triangular(L.T, z[:, :size].T).T
    rate = solve_triangular(
        L.T, (z[:, :size] @ rhs[:, :size].T + drive_amplitude(times)[:, None] * rhs[:, -1]).T
    ).T
    return (
        state,
        rate,
        dict(
            scaled_energy_eigenvalue_range=[float(values[0]), float(values[-1])],
            roundoff_rank_threshold=float(threshold),
            energy_scaled_raw_mass_skew=float(np.linalg.norm(mass - mass.T) / 2),
        ),
    )


def main():
    """Read matching work/energy and retain the exact evolved inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--times", type=float, nargs="+", default=[0, 1, 5, 20, 60])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; preserve preceding histories.")
    started, provenance, reports = perf_counter(), {}, {}
    for path in (args.reference, args.energy):
        reports[path] = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reports[path]["sha256"]:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    parent, energy_report = reports[args.reference], reports[args.energy]
    if parent.get("preconditioner_only", False):
        parser.error(
            "A numerical preconditioner is not the physical boundary-work operator; "
            "do not use it to evolve the model."
        )
    if parent.get("interface_balance_scope") == "steady-only":
        parser.error(
            "A steady-only interface trial cannot be evolved: restore the independent "
            "logarithmic potentials and assemble matching work and magnetic energy."
        )
    geometry = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry.read_bytes()).hexdigest()
    if (
        energy_report["reference_sha256"] != parent["sha256"]
        or geometry_hash != parent["provenance"][str(geometry)]
        or energy_report["geometry_sha256"] != geometry_hash
    ):
        parser.error("Work, energy and geometry must describe the identical physical trial.")
    with np.load(args.reference) as h:
        D, f, initial = h["D"], h["f"], h["steady"]
        first = (
            int(h["trial_upper_interface_start"])
            + h["trial_upper_potential_coordinates"].shape[-1]
        )
        factor = current_source_factor(
            h["current_amplitudes"], int(h["current_degree"]), int(h["current_longitude_degree"])
        )
    with np.load(args.energy) as h:
        H = h["H"]
    current = slice(first, first + len(factor))
    force, start = f.copy(), initial.copy()
    force[current] = solve_triangular(factor.T, force[current], lower=True)
    start[current] = factor @ start[current]
    conditioned_H = change_current_coordinates(H, factor, first)
    conditioned_D = change_current_coordinates(D, factor, first)
    state, rate, resolution = evolve(conditioned_H, conditioned_D, force, start, args.times)
    balance = trajectory_energy_balance(
        conditioned_H, conditioned_D, force, state, rate, drive_amplitude(np.asarray(args.times))
    )
    state[:, current] = solve_triangular(factor, state[:, current].T).T
    rate[:, current] = solve_triangular(factor, rate[:, current].T).T
    raw_balance = trajectory_energy_balance(
        H, D, f, state, rate, drive_amplitude(np.asarray(args.times))
    )
    np.savez_compressed(args.output, state=state, rate=rate, times=args.times)
    for path in (
        geometry,
        Path(__file__),
        Path(__file__).with_name("energy_conditioning.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=True,
        independent_dynamic_checks_complete=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        reference_sha256=parent["sha256"],
        geometry_sha256=geometry_hash,
        coordinate_count=len(initial),
        resolution=resolution,
        initial_relative_coordinate_difference=float(
            np.linalg.norm(state[0] - initial) / np.linalg.norm(initial)
        ),
        conditioned_energy_balance={k: v.tolist() for k, v in balance.items()},
        original_coordinate_energy_balance={k: v.tolist() for k, v in raw_balance.items()},
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Saved dynamic trajectory", args.output, "seconds", result["elapsed_seconds"], flush=True
    )


if __name__ == "__main__":
    main()
