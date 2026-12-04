"""Isolate lower Fourier refinement with the upper space fixed.

Reuse the completed larger work form, not a new quadrature or energy
assembly. First require exact recovery of the original work entries,
forcing and physical potential coordinates. Then solve all retained
currents, sheets and potentials together at lower orders 24, 28, 32.
The previously solved larger-upper cases are controls, not substitutes
for this test. The existing spatial checker observes all six states.
This is a steady representation check, not dynamic/model acceptance.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from potential_refinement import lower_fourier_rows
from steady_check import read_steady
from steady_spatial_check import coupled_steady_state
from upper_refinement import upper_embedding


def main():
    """Verify nesting, solve three states and retain three controls."""
    directory = Path(__file__).parent
    original = directory / "regional-closed-m28-cap-m20-complete.npz"
    reference = directory / "regional-upper24-m20-lower-fourier32-20261105.npz"
    controls = reference.with_suffix(".states.npz")
    output = Path(__file__).with_suffix(".states.npz")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Preserve completed states; use a fresh experiment name.")
    old, _, old_report = read_steady(original)
    h, _, report = read_steady(reference)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    old_trial = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    old_lower = int(old_trial["upper_interface_start"])
    old_upper = old_trial["upper_potential_coordinates"].shape[-1]
    first_current = lower + trial["upper_potential_coordinates"].shape[-1]
    raw_rows = lower_fourier_rows(trial, 24)
    extra_rows = np.setdiff1d(np.arange(lower), raw_rows)
    expected = np.zeros((lower, old_lower))
    expected[raw_rows] = old_trial["lower_interface_coordinates"]
    np.testing.assert_array_equal(trial["lower_interface_coordinates"][:, :old_lower], expected)
    expected = np.zeros((len(trial["upper_potential_coordinates"]), old_upper))
    expected[upper_embedding(old_trial, trial)] = old_trial["upper_potential_coordinates"]
    np.testing.assert_array_equal(trial["upper_potential_coordinates"][:, :old_upper], expected)
    for key in ("current_amplitudes", "closed_log_amplitudes", "lifting"):
        np.testing.assert_array_equal(h[key], old[key])
    # No native-SH subtraction is hidden in the lower embedding.
    assert trial["projection"].shape == (0, lower)
    assert old_trial["projection"].shape == (0, old_lower)
    unchanged = np.r_[lower : lower + old_upper, first_current : len(h["steady"])]
    original_indices = np.r_[:old_lower, unchanged]
    with np.load(reference) as saved, np.load(original) as base:
        D, f = saved["D"], saved["f"]
        np.testing.assert_array_equal(D[np.ix_(original_indices, original_indices)], base["D"])
        np.testing.assert_array_equal(f[original_indices], base["f"])
    states, cases, solves = [], [], []
    for degree in (24, 28, 32):
        added = np.flatnonzero(np.isin(extra_rows, lower_fourier_rows(trial, degree)))
        keep = np.r_[:old_lower, old_lower + added, unchanged]
        started = perf_counter()
        state = np.zeros(len(f))
        state[keep], residual = coupled_steady_state(D[np.ix_(keep, keep)], f[keep])
        if degree == 24:
            np.testing.assert_allclose(
                state[original_indices], old["steady"], rtol=1e-8, atol=1e-10
            )
        case = f"lower{degree}-upper16"
        states.append(state)
        cases.append(case)
        solves.append(
            dict(case=case, coordinate_count=len(keep), retained_relative_residual=residual)
        )
        print(case, solves[-1], "seconds", round(perf_counter() - started, 2), flush=True)
    control_report = json.loads(controls.with_suffix(".json").read_text())
    with controls.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == control_report["sha256"]
    assert control_report["reference_sha256"] == report["sha256"]
    with np.load(controls) as saved:
        for i, degree in enumerate(control_report["cases"]):
            case = f"lower{degree}-upper24"
            cases.append(case)
            states.append(saved["states"][:, i])
            solves.append(dict(control_report["solves"][i], case=case))
    np.savez_compressed(output, states=np.column_stack(states), cases=cases)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        reference_sha256=report["sha256"],
        original_reference_sha256=old_report["sha256"],
        original_work_and_coordinates_exactly_preserved=True,
        control_states_sha256=control_report["sha256"],
        cases=cases,
        solves=solves,
        executed_source=Path(__file__).read_text(),
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", output, flush=True)


if __name__ == "__main__":
    main()
