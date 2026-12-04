"""Re-solve nested magnetic spaces using one fixed native assembly.

This isolates state truncation from quadrature and input errors. For an
exact coordinate injection P, retain Hs=P.T H P, Ws=P.T H A P and
Fs=P.T H f. Restricting A alone is generally NOT Galerkin reduction.
Both loads start at their own equilibrium and use the unchanged native
holding convention. No eigenmode removal, regularization or input fit.

The upper cutoff removes ordinary SH modes while retaining the parent's
two singular profiles per longitude phase unchanged. These are nested
trial spaces, not newly orthogonalized singular-profile bases.
This checks magnetic-energy-norm histories and rates, not every resolved
electric/current observable or the full model acceptance contract.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import as_linear_map, backend_context
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_reconstruction import regional_state_orders

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.workflows.mage.gap import evolve_gap_history


def coordinate_degrees(currents, inner_degree, cap_degree, outer_basis, grazing_orders):
    """Label truncations in the parent's physical ordering."""
    phases = currents.orders
    width = inner_degree + 1 + 2 * (cap_degree + 1)
    nu = sum(width + (1 if m == 0 else 2) for m in phases)
    nc = currents.coefficient_count + len(phases) + len(grazing_orders)
    nv = outer_basis.coefficient_count + 2 * len(phases)
    degrees = {
        name: np.zeros(nu + nc + nv, dtype=int) for name in ("current", "closed", "cap", "upper")
    }
    start = 0
    for phase in phases:
        first = start + (1 if phase == 0 else 2)
        degrees["closed"][first : first + inner_degree + 1] = np.arange(inner_degree + 1)
        first += inner_degree + 1
        degrees["cap"][first : first + 2 * (cap_degree + 1)] = np.tile(
            np.arange(cap_degree + 1), 2
        )
        start += width + (1 if phase == 0 else 2)
    raw_degree = np.broadcast_to(np.arange(currents.degree + 1), currents.raw_shape).ravel()
    embedding = np.asarray(currents.embedding.to_matrix())
    degrees["current"][nu : nu + currents.coefficient_count] = np.max(
        np.where(embedding != 0, raw_degree[:, None], 0), axis=0
    )
    degrees["upper"][nu + nc : nu + nc + outer_basis.coefficient_count] = outer_basis.n
    return degrees


def replay_subspace(H, A, forcing, input_times, times, active):
    """Reassemble and evolve one exact coordinate subspace on the CPU.

    Return its physical coefficients, reduced generator and forcing.
    H is the full magnetic metric. A and forcing act in the parent
    coordinates; all three arguments refer to one invariant Fourier
    block. The metric projection retains coupling through H before
    taking the selected rows and columns. Cholesky changes coordinates
    invertibly, not the retained physics or the tolerance.
    """
    block = np.ix_(active, active)
    metric = H[block]
    work = (H @ A)[block]
    drive = (H @ forcing)[active]
    L = cholesky(metric, lower=True)
    generator = solve_triangular(L, work, lower=True)
    generator = solve_triangular(L, generator.T, lower=True).T
    drive = solve_triangular(L, drive, lower=True)
    initial = solve(generator, -drive[:, 0])
    values = evolve_gap_history(as_linear_map(generator), input_times, drive, initial, times)
    return (
        solve_triangular(L.T, values, lower=False),
        solve_triangular(L.T, generator @ L.T, lower=False),
        solve_triangular(L.T, drive, lower=False),
    )


def magnetic_energy(H, values):
    """Return both total energies and their difference in joules.

    values has axes (coordinate,time,reference/response). The last
    output is U_response-U_reference, not the energy of delta b.
    H is the physical magnetic metric, including the lower region.
    """
    columns = values.reshape(values.shape[0], -1)
    energy = 0.5 * np.sum(columns * (H @ columns), axis=0).reshape(values.shape[1:])
    return np.concatenate((energy, energy[..., 1:] - energy[..., :1]), axis=-1)


def main():
    """Save independent current, cap and upper-space re-solves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--current-degrees", type=int, nargs="+", default=[16, 20, 24])
    parser.add_argument("--cap-degrees", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--upper-degrees", type=int, nargs="+", default=[96, 144, 192])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        settings, native = meta["settings"], meta["native"]
        if (
            settings["trace_space"] != "regional"
            or settings["outer_trace_space"] != "equatorial"
            or settings["conductance_contrast"][1] != 0
            or meta["initialization"] != "own-equilibrium"
            or any(name in saved for name in ("closed_embedding", "state_embedding"))
        ):
            raise NotImplementedError(
                "Use the untransformed, axisymmetric, own-equilibrium pilot."
            )
        key = str(settings["inner_degree"]) + "/"
        times, inputs = saved["times"], saved["input/time_seconds"]
        H, forcing = saved[key + "H"], saved[key + "forcing"]
        A = [saved[key + f"A{i}"] for i in range(2)]
        original = np.stack([saved[key + name] for name in ("reference", "response")], axis=-1)
        samples, _, original_rate = history_samples(saved, key)
    currents = DipoleCurrentBasis(
        meta["current_degree"],
        meta["longitude_order"],
        inner_radius=native["inner_radius_m"],
        outer_radius=native["outer_radius_m"],
        dipole_moment=native["dipole_moment_T_m3"],
    )
    outer = SHBasis(settings["outer_degree"], meta["longitude_order"])
    g = settings["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    labels = regional_state_orders(
        currents, settings["inner_degree"], settings["cap_degree"], outer, grazing, equatorial=True
    )
    degree_labels = coordinate_degrees(
        currents, settings["inner_degree"], settings["cap_degree"], outer, grazing
    )
    off_block = labels[:, None] != labels
    if any(np.any(matrix[off_block]) for matrix in A):
        raise ValueError("The saved generators must preserve their exact Fourier blocks.")
    # Axisymmetric magnetic energy has analytic Fourier orthogonality.
    # The saved quadrature has roundoff between those blocks; retain
    # the FULL H for error norms and check the reduced equations below.
    # This is the parent's assembly symmetry check, not mode selection.
    scale = np.sqrt(np.diag(H))
    normalized = H / scale[:, None] / scale[None, :]
    symmetry_error = float(np.linalg.norm(normalized[off_block]) / np.linalg.norm(normalized))
    if symmetry_error > 1e-10:
        raise ValueError("The magnetic metric does not have the declared Fourier symmetry.")
    blocks = [np.flatnonzero(labels == m) for m in range(currents.max_order + 1)]

    def energy_norm(values):
        """Use the parent's physical metric, including tails."""
        columns = values.reshape(values.shape[0], -1)
        return np.sqrt(np.sum(columns * (H @ columns), axis=0)).reshape(values.shape[1:])

    def totals_and_correction(values):
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    state_scale = energy_norm(original).max(axis=0)
    rate_scale = energy_norm(original_rate).max(axis=0)
    state_scale, rate_scale = (np.r_[scale, scale.max()] for scale in (state_scale, rate_scale))
    original_energy = magnetic_energy(H, original)
    energy_scale = original_energy[:, :2].max(axis=0)
    energy_scale = np.r_[energy_scale, energy_scale.max()]
    if np.any(state_scale <= 0) or np.any(rate_scale <= 0):
        raise ValueError("Zero histories require a declared absolute comparison budget.")
    report = dict(
        scope=__doc__,
        completed=False,
        full_model_accepted=False,
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_metadata=meta,
        energy_fourier_symmetry_relative_error=symmetry_error,
        times_seconds=times.tolist(),
        rate_samples=samples,
        state_order=["reference", "response", "correction"],
        state_scale_sqrt_J=state_scale.tolist(),
        rate_scale_sqrt_J_per_s=rate_scale.tolist(),
        energy_scale_J=energy_scale.tolist(),
        energy_meaning="U=x.T H x/2; correction means U_response-U_reference, not U(delta x).",
        scale_meaning="Frozen parent peaks of sqrt(x.T H x); correction uses the larger total scale.",
        levels={},
    )
    history_index = np.array([sample["history_index"] for sample in samples])
    interval = np.array([sample["input_interval_index"] for sample in samples])
    arrays = dict(times=times, original=original, original_rate=original_rate)
    for role in ("current", "cap", "upper"):
        levels = np.asarray(getattr(args, role + "_degrees"))
        maximum = degree_labels[role].max()
        if (
            len(levels) < 3
            or levels[0] < 0
            or np.any(np.diff(levels) <= 0)
            or levels[-1] != maximum
        ):
            parser.error(f"Use at least three increasing {role} degrees ending at {maximum}.")
        previous, previous_rate, previous_energy = None, None, None
        report["levels"][role] = []
        for degree in levels:
            active = degree_labels[role] <= degree
            if degree == maximum:
                values, rates = original, original_rate
            else:
                values, rates = np.zeros_like(original), np.zeros_like(original_rate)
                for m, ids in enumerate(blocks):
                    selected = np.flatnonzero(active[ids])
                    for load in range(2):
                        history, generator, drive = replay_subspace(
                            H[np.ix_(ids, ids)],
                            A[load][np.ix_(ids, ids)],
                            forcing[ids],
                            inputs,
                            times,
                            selected,
                        )
                        values[ids[selected], :, load] = history
                        rates[ids[selected], :, load] = (
                            generator @ history[:, history_index] + drive[:, interval]
                        )
                    print(role, degree, "|m|", m, "seconds", perf_counter() - started, flush=True)
            energy = magnetic_energy(H, values)
            row = dict(
                degree=int(degree),
                coordinates=int(active.sum()),
                state_difference_from_parent_fraction=(
                    energy_norm(totals_and_correction(values - original)) / state_scale
                )
                .max(axis=0)
                .tolist(),
                magnetic_energy_J=energy.tolist(),
                energy_difference_from_parent_fraction=(
                    abs(energy - original_energy).max(axis=0) / energy_scale
                ).tolist(),
                rate_difference_from_parent_fraction=(
                    energy_norm(totals_and_correction(rates - original_rate)) / rate_scale
                )
                .max(axis=0)
                .tolist(),
            )
            residuals = []
            for load in range(2):
                left = (H @ rates[..., load])[active]
                right = (H @ (A[load] @ values[:, history_index, load] + forcing[:, interval]))[
                    active
                ]
                numerator = np.linalg.norm((left - right) / scale[active, None], axis=0).max()
                denominator = max(
                    np.linalg.norm(side / scale[active, None], axis=0).max()
                    for side in (left, right)
                )
                residuals.append(float(numerator / denominator))
            row["full_projected_equation_relative_error"] = residuals
            if previous is not None:
                row["energy_increment_fraction"] = (
                    abs(energy - previous_energy).max(axis=0) / energy_scale
                ).tolist()
                row["state_increment_fraction"] = (
                    (energy_norm(totals_and_correction(values - previous)) / state_scale)
                    .max(axis=0)
                    .tolist()
                )
                row["rate_increment_fraction"] = (
                    (energy_norm(totals_and_correction(rates - previous_rate)) / rate_scale)
                    .max(axis=0)
                    .tolist()
                )
            previous, previous_rate = values, rates
            previous_energy = energy
            report["levels"][role].append(row)
            arrays[f"{role}/{degree}/state"], arrays[f"{role}/{degree}/rate"] = values, rates
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
