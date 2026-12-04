"""Native replay with longitude-dependent conductance and a sheet drive.

Reuse the pilot's magnetic energy, upper load and incoming data. Only
the lower work changes. Integrate the reciprocal sinusoidal conductance
analytically in longitude, retaining coupling BETWEEN every Fourier
order; never apply the axisymmetric block solve to this problem.

Case 2 uses 1+0.4*cos(theta)+0.2*sin(theta)*cos(phi). Case 3 adds
Ef=1e-3*sin²(pi*(t-t0)/(t1-t0))*sin(theta)*e_phi, sampled at the
unchanged input knots and held on each interval. This is a synthetic
sheet drive, not native wind. Both start at their own steady state.

This replay prepares G5 cases; it does not validate their spatial
equations. State/field/latitude/longitude refinements remain necessary.
All dense quadrature, factorization and file I/O here are CPU audits.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import longitude_components
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def reciprocal_longitude_products(m, n, A, B):
    """Mean cos(m phi)cos(n phi)/f and sin(m phi)sin(n phi)/f.

    f=A+B*cos(phi), A>|B|. Its cosine moments are
    C_k=q**abs(k)/sqrt(A²-B²), q=-B/(A+sqrt(A²-B²)).
    Mixed sine/cosine moments vanish by parity. This includes B=0
    without division by B and integrates all reciprocal-field tails.
    """
    A, B = np.broadcast_arrays(A, B)
    if np.any(A <= abs(B)):
        raise ValueError("The conductance factor must be strictly positive.")
    root = np.sqrt(A**2 - B**2)
    q = -B / (A + root)
    difference, total = q ** abs(m - n) / root, q ** (m + n) / root
    return (difference + total) / 2, (difference - total) / 2


def lower_work_change(K, resistance, signed, theta, weights):
    """Integrate the declared load change and unit sheet-drive work.

    K is the physical meridian current map (theta/phi,point,state).
    resistance is the uniform response's horizontal forward tensor.
    weights include the full 2*pi longitude integral and physical area.
    Return delta W=-int Ktest·(Rnew-Rold)K and F=-int Ktest·Ef,
    retaining the nonsymmetric Hall work and all cross-order blocks.
    """
    groups, cosine, sine = longitude_components(K, signed)
    E_cos = [np.einsum("cdp,dpj->cpj", resistance, G) for G in cosine]
    E_sin = [np.einsum("cdp,dpj->cpj", resistance, G) for G in sine]
    A, B = 1 + 0.4 * np.cos(theta), 0.2 * np.sin(theta)
    work = np.zeros((len(signed), len(signed)))
    for m, rows in enumerate(groups):
        for n, cols in enumerate(groups):
            new = reciprocal_longitude_products(m, n, A, B)
            old = reciprocal_longitude_products(m, n, A, 0)
            block = -np.einsum(
                "cpi,cpj,p->ij", cosine[m], E_cos[n], weights * (new[0] - old[0]), optimize=True
            )
            block -= np.einsum(
                "cpi,cpj,p->ij", sine[m], E_sin[n], weights * (new[1] - old[1]), optimize=True
            )
            work[np.ix_(rows, cols)] = block
    drive = np.zeros(len(signed))
    drive[groups[0]] = -np.einsum("pi,p->i", cosine[0][1], weights * np.sin(theta))
    return work, drive


def main():
    """Save native total histories with their explicit sheet drive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--work-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.work_order < 1:
        parser.error("Use a positive latitude quadrature order.")
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        s, native = meta["settings"], meta["native"]
        if (
            s["conductance_contrast"] != [0.4, 0.0]
            or s["trace_space"] != "regional"
            or s["outer_trace_space"] != "equatorial"
            or meta["initialization"] != "own-equilibrium"
            or any(name in saved for name in ("closed_embedding", "state_embedding"))
        ):
            raise NotImplementedError("Use the unchanged regional, axisymmetric native pilot.")
        key = f"{s['inner_degree']}/"
        H, A = saved[key + "H"], saved[key + "A1"]
        forcing = saved[key + "forcing"]
        times, input_times = saved["times"], saved["input/time_seconds"]
        nv = saved[key + "Pv"].shape[1]
        reference = saved[key + "reference"]
        samples, _, parent_rates = history_samples(saved, key)
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = meta["longitude_order"]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    g = s["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    signed = regional_state_orders(
        currents,
        s["inner_degree"],
        s["cap_degree"],
        SHBasis(s["outer_degree"], m),
        grazing,
        equatorial=True,
        signed=True,
    )[:-nv]
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(max(1, m), m),
        s["inner_degree"],
        cap_degree=s["cap_degree"],
        inner_radius=a,
        outer_radius=R,
        energy_degree=max(1, m),
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    table_path = Path(meta["inner_boundary_refinement"]["table"])
    with np.load(table_path) as table:
        field = prepare_current_boundary_field(
            currents,
            SHBasis(int(table["degree"]), m),
            table["tangential"],
            quadrature_order=meta["boundary_source_order"],
            grazing_orders=grazing,
            singularities=True,
        )
    grid = dipole_boundary_grid(
        currents,
        args.work_order,
        1,
        closed_coordinate="sine" if s["closed_coordinates"] == "sine-graded" else "cosine",
    )
    change = np.zeros((len(signed), len(signed)))
    sheet_drive = np.zeros(H.shape[0])
    for first in range(0, grid.size, 128):
        part = slice(first, first + 128)
        points = SphericalGrid(theta=grid.theta[part], phi=0)
        B, G = field(points, a).to_array(), gradient(points)
        K = np.concatenate((np.stack((G[1], -G[0])), np.stack((-B[2], B[1]))), axis=-1) / MU0
        theta = np.deg2rad(points.theta)
        direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        direction *= np.sign(M) / np.linalg.norm(direction, axis=0)
        resistance = np.asarray(
            perpendicular_resistance_tensor(
                *conductance_to_resistance(*meta["sheet_conductance_S"]["response"]), direction
            )
        )[1:, 1:]
        dW, F = lower_work_change(K, resistance, signed, theta, a**2 * grid.area_weights[part])
        change += dW
        sheet_drive[:-nv] += F
        if first == 0 or first // 128 % 8 == 0 or first + 128 >= grid.size:
            print(
                "Lower work", first + points.size, grid.size, perf_counter() - started, flush=True
            )
    work = H @ A
    work[:-nv, :-nv] += change
    print("Factoring unchanged magnetic energy", perf_counter() - started, flush=True)
    L = cholesky(H, lower=True)
    generator = solve_triangular(L, work, lower=True)
    generator = solve_triangular(L, generator.T, lower=True).T
    incoming = solve_triangular(L, H @ forcing, lower=True)
    sheet_forcing = solve_triangular(L, sheet_drive, lower=True)
    initial = solve(generator, -incoming[:, 0])
    amplitude = 1e-3 * np.sin(np.pi * (input_times - input_times[0]) / np.ptp(input_times)) ** 2
    history_index = np.array([sample["history_index"] for sample in samples])
    interval = np.array([sample["input_interval_index"] for sample in samples])
    arrays = dict(
        times=times,
        input_times=input_times,
        reference=reference,
        reference_rate=parent_rates[..., 0],
        sheet_drive_amplitude_V_m=amplitude,
        lower_work_change=change,
        unit_sheet_drive_work=sheet_drive,
    )
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        source_metadata=meta,
        work_order=args.work_order,
        conductance_contrast=[0.4, 0.2],
        coordinates=H.shape[0],
        rate_samples=samples,
        cases={},
        remaining=[
            "latitude and state-longitude refinement",
            "physical field/equation audits including Ef",
            "full model acceptance",
        ],
    )
    for name, drive in (
        ("longitude", incoming),
        ("sheet_drive", incoming + sheet_forcing[:, None] * amplitude),
    ):
        print("Evolving", name, perf_counter() - started, flush=True)
        y = np.asarray(
            evolve_gap_history(as_linear_map(generator), input_times, drive, initial, times)
        )
        rates = generator @ y[:, history_index] + drive[:, interval]
        arrays[name] = solve_triangular(L.T, y, lower=False)
        arrays[name + "_rate"] = solve_triangular(L.T, rates, lower=False)
        energy = 0.5 * np.sum(y**2, axis=0)
        left = H @ arrays[name + "_rate"]
        physical_forcing = H @ forcing[:, interval]
        if name == "sheet_drive":
            physical_forcing += sheet_drive[:, None] * amplitude[interval]
        right = work @ arrays[name][:, history_index] + physical_forcing
        report["cases"][name] = dict(
            magnetic_energy_J=energy.tolist(),
            projected_equation_relative_residual=float(
                np.linalg.norm(left - right) / max(np.linalg.norm(left), np.linalg.norm(right))
            ),
            meaning="Algebraic solve check only; not independent spatial equation validation.",
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["sources"] = []
    for path in (args.checkpoint, table_path, Path(__file__)):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
