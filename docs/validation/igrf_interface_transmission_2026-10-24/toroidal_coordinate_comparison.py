"""Compare shell representations in a fixed whole-gap current norm.

Near r=R, distinct closed-current fields become almost proportional
on that one shell. Dividing by its nearly singular local Gram then
amplifies roundoff into misleading generalized eigenvalues. Retain
every direction and instead use the completed whole-gap toroidal Gram
as a fixed norm. The shell-density difference is multiplied by gap
width for dimensional consistency; it is not an integrated error bound.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from magnetic_fields import read_arrays
from scipy.linalg import eigh, eigvalsh
from scripts.tools.check_igrf_currents import INNER, OUTER


def main():
    """Preserve all mixed directions without a numerical rank cutoff."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--refinements", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    provenance = {}
    old, old_report = read_arrays(args.legacy.with_suffix(".npz"), provenance)
    metric = old["gap_gram"]
    scale = np.sqrt(np.diag(metric))
    normalized_metric = metric / scale[:, None] / scale[None, :]
    metric_eigenvalues = eigvalsh(normalized_metric)
    if metric_eigenvalues[0] <= 0:
        raise ArithmeticError("Use an independently positive whole-gap current norm.")
    controls = []
    for path in args.refinements:
        arrays, report = read_arrays(path.with_suffix(".npz"), provenance)
        if (
            report["state_sha256"] != old_report["state_sha256"]
            or report["probes"] != old_report["probes"]
        ):
            raise ValueError("Compare identical physical state and current directions.")
        np.testing.assert_array_equal(arrays["amplitudes"], old["amplitudes"])
        controls.append((path, arrays, report))
    radii = [r["radius"] for r in controls[0][2]["results"]]
    for _, _, report in controls[1:]:
        if radii != [r["radius"] for r in report["results"]]:
            raise ValueError("Compare the same physical shell radii.")
    matching = [
        i
        for i, (_, _, report) in enumerate(controls)
        if all(
            report["options"][key] == old_report["options"][key]
            for key in ("intervals", "m", "longitudes", "order")
        )
    ]
    if not matching:
        raise ValueError("Include a control with the legacy angular settings.")
    rows = []
    for i, radius in enumerate(radii):
        j = [r["radius"] for r in old_report["results"]].index(radius)
        grams = [old["grams"][j], *(arrays["grams"][i] for _, arrays, _ in controls)]
        names = [str(args.legacy), *(str(path) for path, _, _ in controls)]
        changes = []
        pairs = [(names[0], names[j + 1], grams[0], grams[j + 1]) for j in matching]
        pairs += list(zip(names[1:-1], names[2:], grams[1:-1], grams[2:], strict=True))
        for name0, name1, A, B in pairs:
            delta = (OUTER - INNER) * (B - A) / scale[:, None] / scale[None, :]
            spectrum, directions = eigh(delta, normalized_metric)
            worst = directions[:, np.argmax(abs(spectrum))]
            # These are coordinates in the fixed unit-diagonal gap
            # norm, not percentages of energy assigned to each family.
            worst /= np.max(abs(worst))
            local_scale = np.sqrt(np.diag(B))
            changes.append(
                dict(
                    controls=[name0, name1],
                    gap_normalized_density_change_extremes=spectrum[[0, -1]].tolist(),
                    worst_direction_in_unit_energy_coordinates=worst.tolist(),
                    saved_state_shell_energy_change=float((B[-1, -1] - A[-1, -1]) / B[-1, -1]),
                    local_unit_diagonal_maximum_change=float(
                        np.max(abs((B - A) / local_scale[:, None] / local_scale))
                    ),
                    local_scaled_metric_min_eigenvalue=float(
                        eigvalsh(B / local_scale[:, None] / local_scale)[0]
                    ),
                    raw_gap_scaled_reciprocity=float(np.linalg.norm(delta - delta.T)),
                )
            )
        rows.append(
            dict(
                radius=radius,
                changes=changes,
                area_errors=[
                    old_report["results"][j]["area_relative_error"],
                    *[r["results"][i]["area_relative_error"] for _, _, r in controls],
                ],
            )
        )
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        state_sha256=old_report["state_sha256"],
        probes=old_report["probes"],
        fixed_gap_metric_scaled_extreme_eigenvalues=metric_eigenvalues[[0, -1]].tolist(),
        results=rows,
        provenance=provenance,
        eigenvalue_convention="Read the raw lower triangle; no symmetrization, clipping, discarded direction or fitted correction.",
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["results"]), flush=True)


if __name__ == "__main__":
    main()
