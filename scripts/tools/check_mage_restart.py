"""Replay a native magnetic state from an input knot or a midpoint.

This audits the experimental regional checkpoint, not the disabled
curved Simulation workflow. Preserve the full prepared forcing and
both total states. Restarting inside an interval must retain its held
forcing, not advance to the next native input. The original magnetic
metric measures errors; no state coordinate is omitted or refitted.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import as_linear_map, backend_context
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.check_mage_reconstruction import regional_state_orders

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.workflows.mage.gap import evolve_gap_history


def main():
    """Persist restart arrays and compare the continued histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        settings = meta["settings"]
        if (
            settings["trace_space"] != "regional"
            or settings["conductance_contrast"][1] != 0
            or any(name in saved for name in ("closed_embedding", "state_embedding"))
        ):
            raise NotImplementedError("Use an untransformed axisymmetric regional history.")
        key = str(settings["inner_degree"]) + "/"
        times, inputs = saved["times"], saved["input/time_seconds"]
        H, forcing = saved[key + "H"], saved[key + "forcing"]
        states = np.stack([saved[key + name] for name in ("reference", "response")], axis=-1)
        operators = [saved[key + "A0"], saved[key + "A1"]]
        prepared = {name: saved[name] for name in saved.files if name.startswith("input/")}
    indices = np.asarray(args.indices)
    if (
        len(np.unique(indices)) != len(indices)
        or np.any(indices < 1)
        or np.any(indices >= times.size - 1)
    ):
        parser.error("Select distinct interior saved times after the initial state.")
    native = meta["native"]
    currents = DipoleCurrentBasis(
        meta["current_degree"],
        meta["longitude_order"],
        inner_radius=native["inner_radius_m"],
        outer_radius=native["outer_radius_m"],
        dipole_moment=native["dipole_moment_T_m3"],
    )
    g = settings["grazing_order"]
    labels = regional_state_orders(
        currents,
        settings["inner_degree"],
        settings["cap_degree"],
        SHBasis(settings["outer_degree"], meta["longitude_order"]),
        np.r_[np.arange(g + 1), -np.arange(1, g + 1)],
        equatorial=settings["outer_trace_space"] == "equatorial",
    )
    # These are exact invariant Fourier blocks, not thresholded entries.
    # Hall's coupling between sine and cosine remains inside each block.
    for A in operators:
        if A.shape != (labels.size, labels.size) or np.any(A[labels[:, None] != labels]):
            raise ValueError("The saved evolution must preserve the declared Fourier blocks.")
    persisted = dict(
        prepared, state=states[:, indices], time_seconds=times[indices], forcing=forcing
    )
    state_path = args.output.with_suffix(".npz")
    np.savez_compressed(state_path, **persisted)
    with np.load(state_path) as restored:
        if any(not np.array_equal(restored[name], value) for name, value in persisted.items()):
            raise ValueError("Restart storage did not preserve the exact prepared arrays.")
        initial = restored["state"]
        forcing = restored["forcing"]
        inputs = restored["input/time_seconds"]
    continued = [np.empty_like(states[:, index:]) for index in indices]
    for order in range(meta["longitude_order"] + 1):
        selected = np.flatnonzero(labels == order)
        # An invertible coordinate change conditions the solve;
        # the original full metric below still measures every error.
        L = cholesky(H[np.ix_(selected, selected)], lower=True)
        drive = L.T @ forcing[selected]
        for load, A in enumerate(operators):
            G = solve_triangular(L, (L.T @ A[np.ix_(selected, selected)]).T, lower=True).T
            for position, index in enumerate(indices):
                start = times[index]
                interval = np.searchsorted(inputs, start, side="right") - 1
                restart_times = np.r_[start, inputs[interval + 1 :]]
                history = evolve_gap_history(
                    as_linear_map(G),
                    restart_times,
                    drive[:, interval:],
                    L.T @ initial[selected, position, load],
                    times[index:],
                )
                continued[position][selected, :, load] = solve_triangular(
                    L.T, history, lower=False
                )
        print("Restarted |m|", order, "seconds", perf_counter() - started, flush=True)
    scale = np.sqrt(np.einsum("ntl,nm,mtl->tl", states, H, states, optimize=True)).max(axis=0)
    checks = []
    for index, history in zip(indices, continued, strict=True):
        difference = history - states[:, index:]
        norm = np.sqrt(np.einsum("ntl,nm,mtl->tl", difference, H, difference, optimize=True))
        checks.append(
            dict(
                history_index=int(index),
                time_seconds=float(times[index]),
                at_input_knot=bool(np.any(inputs == times[index])),
                sample_times_seconds=times[index:].tolist(),
                energy_norm_error_sqrt_J=norm.tolist(),
                maximum_energy_norm_fraction=float((norm / scale).max()),
                maximum_coordinate_error_T=abs(difference).max(axis=(0, 1)).tolist(),
                passes_energy_norm_budget=bool(np.all(norm <= 0.001 * scale)),
            )
        )
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope="Saved experimental history: exact arrays and native-time restart in the magnetic-energy norm. Not field-observable convergence or the full Simulation workflow.",
                full_model_accepted=False,
                checkpoint=str(args.checkpoint.resolve()),
                checkpoint_sha256=digest,
                source_metadata=meta,
                exact_array_roundtrip=True,
                restart_file=str(state_path.resolve()),
                states=["reference", "response"],
                frozen_energy_norm_scale_sqrt_J=scale.tolist(),
                restart_fraction=0.001,
                checks=checks,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Restart audit saved", args.output, flush=True)


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
