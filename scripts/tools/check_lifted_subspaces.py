"""Nested Galerkin re-solves of the quadratic-enriched history.

Refine current, closed, cap and upper degrees jointly or separately.
Keep the same
profile functions, both sheet families and both quadratic cusp states.
Use the parent's full energy factor: selecting rows of its ODE generator
would be a different problem. Each load starts in its own equilibrium.
Energy-norm changes and exact single-sector footprint-jump amplitudes
are diagnostics, not a replacement for the finite-area release contract.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_mage_current_sector import evolve_energy_subspace
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_mage_subspaces import coordinate_degrees
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Compare one common parent reconstruction on all rate sides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", type=Path)
    parser.add_argument(
        "--levels",
        type=int,
        nargs=4,
        action="append",
        metavar=("CURRENT", "CLOSED", "CAP", "UPPER"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    levels = np.asarray(args.levels or [[24, 64, 32, 128], [28, 96, 48, 160], [32, 128, 64, 192]])
    if (
        levels.shape != (3, 4)
        or np.any(levels < 0)
        or np.any(np.diff(levels, axis=0) < 0)
        or np.any(~np.any(np.diff(levels, axis=0) > 0, axis=1))
        or not np.array_equal(levels[-1], [32, 128, 64, 192])
    ):
        parser.error("Use three nested levels ending at the saved 32/128/64/192 parent.")
    geometry = Path("docs/validation/mage_corrected_sector6_2026-10-07.npz")
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    if settings["conductance_contrast"][1] != 0:
        raise ValueError("A single invariant sector requires axisymmetric loads.")
    with np.load(args.system) as saved:
        system_meta = json.loads(str(saved["metadata_json"]))
        if system_meta["saved_system_convention"] != "H=K K.T; z=K.T x; z_dot=A_energy z+f_energy":
            raise ValueError("Use the saved physical energy factor and energy-coordinate ODE.")
        np.testing.assert_array_equal(saved["D192/extra_degree"], [-1, -1])
        np.testing.assert_array_equal(saved["D192/extra_order"], [6, -6])
        K, W, F = (saved["D192/energy_" + key] for key in ("factor", "generators", "forcing"))
        times, inputs = saved["times"], saved["input/time_seconds"]
        parent = np.concatenate((saved["D192/base_state"], saved["D192/extra_state"]))
        parent_rate = np.concatenate((saved["D192/base_rate"], saved["D192/extra_rate"]))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    degrees = coordinate_degrees(currents, 128, 64, SHBasis(192, 6), currents.orders)
    degrees = {name: np.r_[values[data["selected"]], 0, 0] for name, values in degrees.items()}
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    uids, jids = data["inner_indices"], data["current_indices"]
    _, _, _, jumps, _ = regional_potential_traces(
        SHBasis(6, 6),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=6,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    report = dict(
        completed=False,
        full_model_accepted=False,
        comparison_kind="re_solved_state_space",
        scope=__doc__,
        degree_axes=["current", "closed", "cap", "upper"],
        levels=levels.tolist(),
        refined_families=[
            name
            for name, varied in zip(
                ("current", "closed", "cap", "upper"),
                np.any(np.diff(levels, axis=0) != 0, axis=0),
                strict=True,
            )
            if varied
        ],
        states=["reference", "response"],
        cases=[],
        sources=[],
    )
    for path in (
        args.system,
        geometry,
        Path(__file__),
        Path("scripts/tools/check_mage_current_sector.py"),
        Path("scripts/tools/check_mage_subspaces.py"),
        Path("scripts/tools/check_mage_gap_history.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    arrays, histories, rates = {}, [], []
    for cutoffs in levels:
        keep = np.logical_and.reduce(
            [
                degrees[name] <= value
                for name, value in zip(report["degree_axes"], cutoffs, strict=True)
            ]
        )
        active = np.flatnonzero(keep)
        values, generators, forcing = evolve_energy_subspace(K, W, F, active, inputs, times)
        interval = np.minimum(np.searchsorted(inputs, times, side="right") - 1, len(inputs) - 2)
        checkpoint = dict(times=times, **{"input/time_seconds": inputs})
        drive = np.zeros((len(K), len(inputs)))
        drive[active] = forcing
        checkpoint["forcing"] = drive
        for load, name in enumerate(report["states"]):
            state, rate = np.zeros((2, len(K), len(times)))
            state[active] = values[..., load]
            rate[active] = generators[load] @ values[..., load] + forcing[:, interval]
            checkpoint[name], checkpoint[name + "_rate"] = state, rate
        samples, state, rate = history_samples(checkpoint, "")
        assert samples == system_meta["samples"]
        histories.append(state)
        rates.append(rate)
        full_u = np.zeros((jumps.shape[-1], len(samples), 2))
        full_u[uids] = state[:U]
        k, nj = currents.coefficient_count, len(currents.orders)
        full_j = np.zeros((k + 2 * nj, len(samples), 2))
        full_j[jids] = state[U : U + J]
        gradient_jump = (jumps @ full_u.reshape(len(full_u), -1)).reshape((2, nj, len(samples), 2))
        jump = footprint_electric_jumps(
            gradient_jump,
            full_j[k : k + nj],
            full_j[k + nj :],
            phases=currents.orders,
            grazing_orders=currents.orders,
            radius_ratio=a / R,
            dipole_moment=M,
            conductances=[meta["sheet_conductance_S"][name] for name in report["states"]],
            contrast=settings["conductance_contrast"],
            phi=np.array([0.0, 15.0]),
        )
        amplitude = np.linalg.norm(jump, axis=1)
        name = "_".join(map(str, cutoffs))
        arrays.update(
            {
                name + "/state": state,
                name + "/rate": rate,
                name + "/active": active,
                name + "/jump_cos_sin_V_m": jump,
            }
        )
        report["cases"].append(
            dict(
                degrees=cutoffs.tolist(),
                state_count=len(active),
                jump_amplitude_V_m=amplitude.tolist(),
                maximum_jump_amplitude_V_m=amplitude.max(axis=(0, 1)).tolist(),
            )
        )
        print(
            report["cases"][-1]["degrees"],
            len(active),
            report["cases"][-1]["maximum_jump_amplitude_V_m"],
            flush=True,
        )

    def norm(values):
        return np.linalg.norm((K.T @ values.reshape(len(K), -1)).reshape(values.shape), axis=0)

    scale, rate_scale = norm(parent).max(axis=0), norm(parent_rate).max(axis=0)
    replay = norm(histories[-1] - parent).max(axis=0) / scale
    replay_rate = norm(rates[-1] - parent_rate).max(axis=0) / rate_scale
    if max(replay.max(), replay_rate.max()) > 1e-10:
        raise AssertionError("Full-space replay does not reproduce the saved parent.")
    report.update(
        completed=True,
        samples=samples,
        parent_replay_energy_norm_fraction=replay.tolist(),
        parent_rate_replay_fraction=replay_rate.tolist(),
        state_increment_parent_peak_fractions=[
            (norm(b - a) / scale).tolist()
            for a, b in zip(histories[:-1], histories[1:], strict=True)
        ],
        rate_increment_parent_peak_fractions=[
            (norm(b - a) / rate_scale).tolist() for a, b in zip(rates[:-1], rates[1:], strict=True)
        ],
        normalization="Fixed parent peak magnetic-energy norm for explanation, not the frozen finite-area acceptance scale.",
        qualifications=[
            "One invariant m=6 sector and two axisymmetric loads only.",
            "The parent reconstruction is fixed; all singular profiles retain their original definitions.",
            "Finite-area observables, equations on each re-solved history and a separately finer parent remain required.",
        ],
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )


if __name__ == "__main__":
    main()
