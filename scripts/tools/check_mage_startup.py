"""Resolve a held-input interval without changing the native model.

Replay a selected held-input interval of a regional checkpoint at
explicit positive offsets. Use its saved generators, metric, forcing
and initial states; no reassembly, refitting, ramp or projection of the
initial state. Report electric jumps and magnetic/sheet-current
continuity for both totals. Save exponential time integrals for an
independent spatial Faraday audit. This is a time-resolution diagnostic,
not a physical prediction on timescales shorter than the neglected
gap propagation time.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.linalg import cholesky, expm, solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import (
    potential_trace_operators,
    prepare_current_layer_field,
)
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def held_startup(operators, metric, forcing, initial, offsets):
    """Apply the saved affine equations at specified offsets, on CPU.

    Operators have (load,coordinate,coordinate); initial has
    (coordinate,load). Return states, rates, changes from the initial
    state and time integrals, each shaped (coordinate,time,load).
    Split only exactly disconnected matrix blocks, not small couplings.
    Cholesky coordinates use the physical energy norm. For z'=Gz+d,
    w=Gz0+d, two auxiliary exponential columns give
    delta_z=t*phi1(tG)*w and integral(delta_z)=t²*phi2(tG)*w.
    Thus even a singular G needs no inverse or time quadrature, and
    small changes are not differences of nearly equal full states.
    No eigenvalue selection, tolerance truncation or damping is added.
    """
    graph = csr_matrix(np.any(operators != 0, axis=0))
    count, labels = connected_components(graph, directed=False)
    state = np.empty((initial.shape[0], len(offsets), initial.shape[1]))
    rate = np.empty_like(state)
    change, integral = np.empty_like(state), np.empty_like(state)
    for block in range(count):
        ids = np.flatnonzero(labels == block)
        print("Startup block", block, "coordinates", ids.size, flush=True)
        L = cholesky(metric[np.ix_(ids, ids)], lower=True)
        for load, A in enumerate(operators):
            A = A[np.ix_(ids, ids)]
            G = solve_triangular(L, (L.T @ A).T, lower=True).T
            # Form the initial derivative in saved coordinates first:
            # transforming two nearly cancelling terms separately loses
            # accuracy near the reference equilibrium.
            initial_rate = L.T @ (A @ initial[ids, load] + forcing[ids])
            # This is a coordinate scale for the constant affine state,
            # not a regularizer or a relative-error denominator.
            scale = np.linalg.norm(initial_rate)
            if scale == 0:
                state[ids, :, load] = initial[ids, load, None]
                rate[ids, :, load] = 0
                change[ids, :, load] = 0
                integral[ids, :, load] = initial[ids, load, None] * offsets
                continue
            augmented = np.zeros((ids.size + 2, ids.size + 2))
            augmented[:-2, :-2], augmented[:-2, -2] = G, initial_rate / scale
            augmented[-2, -1] = 1
            # Dense scaling-and-squaring is appropriate for these saved
            # stiff blocks. A Taylor action takes prohibitively many
            # steps for their fastest resolved modes.
            columns = np.stack(
                [
                    np.zeros((ids.size, 2)) if t == 0 else scale * expm(t * augmented)[:-2, -2:]
                    for t in offsets
                ],
                axis=1,
            )
            delta = solve_triangular(L.T, columns[..., 0], lower=False)
            change[ids, :, load] = delta
            state[ids, :, load] = initial[ids, load, None] + delta
            integral[ids, :, load] = initial[ids, load, None] * offsets + solve_triangular(
                L.T, columns[..., 1], lower=False
            )
            rate[ids, :, load] = solve_triangular(
                L.T, initial_rate[:, None] + G @ columns[..., 0], lower=False
            )
    return state, rate, change, integral


def main():
    """Replay from the saved state at a selected input knot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offsets", type=float, nargs="+", required=True)
    parser.add_argument("--interval-index", type=int, default=0)
    args = parser.parse_args()
    offsets = np.asarray(args.offsets)
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        s, native = meta["settings"], meta["native"]
        key = str(s["inner_degree"]) + "/"
        inputs = saved["input/time_seconds"]
        interval = args.interval_index
        if not 0 <= interval < inputs.size - 1:
            parser.error("Select an existing held-input interval.")
        start = np.searchsorted(saved["times"], inputs[interval])
        if start == saved["times"].size or saved["times"][start] != inputs[interval]:
            parser.error("The checkpoint must contain the state at the selected input knot.")
        if (
            not np.isfinite(offsets).all()
            or offsets[0] != 0
            or np.any(np.diff(offsets) <= 0)
            or offsets[-1] > inputs[interval + 1] - inputs[interval]
        ):
            parser.error("Offsets must start at zero and increase within the selected interval.")
        if s["trace_space"] != "regional" or any(
            name in saved for name in ("state_embedding", "current_embedding", "inner_log/P")
        ):
            raise NotImplementedError("Use the untransformed regional checkpoint ordering.")
        if meta["model_assumptions"]["neutral_wind"] != "Zero in the reference and response":
            raise NotImplementedError("This audit implements the saved zero-wind sheet law.")
        operators = np.stack((saved[key + "A0"], saved[key + "A1"]))
        initial = np.stack(
            (saved[key + "reference"][:, start], saved[key + "response"][:, start]), axis=-1
        )
        states, rates, changes, integrals = held_startup(
            operators, saved[key + "H"], saved[key + "forcing"][:, interval], initial, offsets
        )
        # Dense affine replay and the original evolution are separate
        # implementations. Compare at any identical saved timestamps;
        # never move an input event to make two output clocks agree.
        requested = inputs[interval] + offsets
        matched = np.flatnonzero(np.isin(requested, saved["times"]))
        columns = np.searchsorted(saved["times"], requested[matched])
        original = np.stack(
            (saved[key + "reference"][:, columns], saved[key + "response"][:, columns]), axis=-1
        )
        difference = states[:, matched] - original
        original_change = original - initial[:, None]
        H = saved[key + "H"]
        error_energy, change_energy = (
            np.sum(value * (H @ value.reshape(value.shape[0], -1)).reshape(value.shape), axis=0)
            for value in (difference, original_change)
        )
        agreement = dict(
            meaning="Independent dense affine replay versus saved evolution; metric norms of state differences, not a physics residual.",
            offsets_seconds=offsets[matched].tolist(),
            axes=["time", "total_state"],
            difference_squared_norm_J=error_energy.tolist(),
            change_squared_norm_J=change_energy.tolist(),
            relative_to_change=[
                [
                    None if d == 0 else float(np.sqrt(e / d))
                    for e, d in zip(row, scale, strict=True)
                ]
                for row, scale in zip(error_energy, change_energy, strict=True)
            ],
        )
        Pu, Pv = saved[key + "Pu"], saved[key + "Pv"]
        closed_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        nu, nv = Pu.shape[1], Pv.shape[1]
    # These small arrays allow independent spatial quadratures without
    # repeating time integration or creating another large assembly.
    np.savez(
        args.output.with_suffix(".npz"),
        source_metadata_json=json.dumps(meta),
        input_interval_index=interval,
        initial=initial,
        offsets=offsets,
        states=states,
        rates=rates,
        changes=changes,
        integrals=integrals,
    )
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m, g = meta["longitude_order"], s["grazing_order"]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    k, nj = currents.coefficient_count, len(currents.orders)
    _, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(max(1, m), m),
        s["inner_degree"],
        cap_degree=s["cap_degree"],
        cap_coordinates=s.get("cap_coordinates", "integrated"),
        closed_coordinates=s.get("closed_coordinates", "integrated"),
        inner_radius=a,
        outer_radius=R,
        energy_degree=max(1, m),
        quadrature_order=8,
        closed_embedding=closed_embedding,
    )
    phi = np.arange(0.0, 360.0, 2.0)
    current = states[nu:-nv]
    jump = footprint_electric_jumps(
        np.einsum("hpn,nsl->hpsl", jumps, states[:nu]),
        current[k : k + nj],
        current[k + nj :],
        phases=currents.orders,
        grazing_orders=np.r_[np.arange(g + 1), -np.arange(1, g + 1)],
        radius_ratio=a / R,
        dipole_moment=M,
        conductances=[meta["sheet_conductance_S"][n] for n in ("reference", "response")],
        contrast=s["conductance_contrast"],
        phi=phi,
    )
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    report = dict(
        checkpoint=str(args.checkpoint.resolve()),
        source_metadata=meta,
        initial_time_seconds=float(inputs[interval]),
        input_interval_index=interval,
        offsets_seconds=offsets.tolist(),
        axes=["hemisphere", "longitude", "time", "state"],
        hemispheres=["north", "south"],
        states=["reference", "response", "correction"],
        phi_deg=phi.tolist(),
        E_phi_jump_V_m=jump.tolist(),
        rms_over_longitude_V_m=np.sqrt(np.mean(jump**2, axis=1)).tolist(),
        max_abs_over_longitude_V_m=abs(jump).max(axis=1).tolist(),
        coordinate_rate_norm=np.linalg.norm(rates, axis=0).tolist(),
        saved_history_agreement=agreement,
        meaning="Same initial state and held forcing; dense affine exponential, no load ramp.",
    )
    # Fixed inner-sphere probes from the native ribbon audit. B and K
    # are fixed linear maps of state, independent of sheet resistance.
    fc = a / R
    flux = np.r_[fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])]
    theta = np.rad2deg(np.arcsin(np.sqrt(flux)))
    theta[3:6] = 180 - theta[3:6]
    points = SphericalGrid(
        theta=np.r_[theta, 180 - theta[6:]],
        phi=[17, 133, 243, 47, 183, 303, 43, 157, 277, 43, 157, 277],
    )
    reconstruction = meta.get("current_reconstruction", {"method": "harmonic"})
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    boundary_method = meta.get("current_boundary_field", reconstruction["method"])
    if boundary_method == "layers":
        current_field = prepare_current_layer_field(
            currents,
            grazing_orders=grazing,
            **{key: value for key, value in reconstruction.items() if key != "method"},
        )
    elif boundary_method == "harmonic":
        boundary_table = (
            meta["inner_boundary_refinement"]["table"]
            if "inner_boundary_refinement" in meta
            else s["boundary_table"]
        )
        if boundary_table is None:
            raise ValueError("The harmonic startup audit requires the saved boundary Green table.")
        with np.load(boundary_table) as table:
            current_field = prepare_current_boundary_field(
                currents,
                SHBasis(int(table["degree"]), m),
                table["tangential"],
                quadrature_order=meta.get("boundary_source_order", meta["current_source_order"]),
                grazing_orders=grazing,
                singularities=True,
            )
    else:
        raise ValueError("Unknown saved current reconstruction.")
    # Append the initial right rate to check delta B/t and delta K/t
    # against finite-discretization limits, without differentiation.
    coordinates = np.concatenate((changes, rates[:, :1]), axis=1).reshape(states.shape[0], -1)
    basis = SHBasis(s["continuation"], m)
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    q = normal(np.stack((Pu @ coordinates[:nu], Pv @ coordinates[-nv:])))[0]
    magnetic_jump = (
        current_field(points, a)(coordinates[nu:-nv])[1:] - gradient(points) @ coordinates[:nu]
    )
    K = np.stack((-magnetic_jump[1], magnetic_jump[0])) / MU0
    Br = basis.scalar_evaluation_operator(points)(q)
    Bh = basis.surface_gradient_operator(points)(q / basis.n[:, None]) + magnetic_jump
    B = np.concatenate((Br[None], Bh)).reshape(3, points.size, offsets.size + 1, 2)
    K = K.reshape(2, points.size, offsets.size + 1, 2)
    report["continuity"] = dict(
        theta_deg=points.theta.tolist(),
        phi_deg=points.phi.tolist(),
        axes=["component", "point", "time", "total_state"],
        magnetic_components=["r", "theta", "phi"],
        sheet_current_components=["theta", "phi"],
        states=["reference", "response"],
        magnetic_change_T=B[:, :, :-1].tolist(),
        sheet_current_change_A_m=K[:, :, :-1].tolist(),
        magnetic_initial_right_rate_T_s=B[:, :, -1].tolist(),
        sheet_current_initial_right_rate_A_m_s=K[:, :, -1].tolist(),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Startup replay saved", perf_counter() - started, flush=True)


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
