"""Reproduce energy comparisons on identical saved histories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Compare integration cutoffs, then source/radial refinement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed energy comparison.")
    paths = [args.directory / f"dynamic-fine-l{degree}.npz" for degree in (24, 32, 48)]
    histories = [dict(np.load(path)) for path in paths]
    H = histories[-1]["H"]
    rows = []
    for degree, history in zip((24, 32, 48), histories, strict=True):
        state, rate = history["state"], history["rate"]
        U = np.einsum("ti,ij,tj->t", state, H, state) / 2
        change = np.einsum("ti,ij,tj->t", state, H, rate)
        difference = H - history["H"]
        delta_U = np.einsum("ti,ij,tj->t", state, difference, state) / 2
        delta_rate = np.einsum("ti,ij,tj->t", state, difference, rate)
        rows.append(
            dict(
                energy_degree=degree,
                relative_energy_change=(delta_U / U).tolist(),
                relative_energy_rate_time_change=float(
                    np.linalg.norm(delta_rate) / np.linalg.norm(change)
                ),
                finest_on_same_trajectory=energy_check(
                    dict(history, H=H), state, rate, history["times"]
                ),
            )
        )
    coarse_path = args.directory / "dynamic-upper16-coarse-energy-l32.npz"
    coarse, fine = dict(np.load(coarse_path)), histories[1]
    np.testing.assert_array_equal(coarse["times"], fine["times"])
    np.testing.assert_array_equal(coarse["D"], fine["D"])
    state, rate = fine["state"], fine["rate"]
    difference = coarse["H"] - fine["H"]
    U = np.einsum("ti,ij,tj->t", state, fine["H"], state)
    delta_U = np.einsum("ti,ij,tj->t", state, difference, state)
    delta_state = coarse["state"] - state
    state_error = np.sqrt(np.einsum("ti,ij,tj->t", delta_state, fine["H"], delta_state) / U)
    source = dict(
        energy_degree=32,
        relative_energy_change=(delta_U / U).tolist(),
        relative_state_energy_norm_change=state_error.tolist(),
        coarse_metric_on_fine_trajectory=energy_check(
            dict(fine, H=coarse["H"]), state, rate, fine["times"]
        ),
    )
    paths += [coarse_path, Path(__file__), Path("scripts/tools/check_igrf_source_solve.py")]
    report = dict(
        histories=rows,
        source_and_radial_refinement=source,
        full_model_accepted=False,
        provenance={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
