"""Compare completed quadrature controls on the same saved fields.

All percentages use the corresponding paired weak-equation norm, not
a global field norm. Omit equilibrium: its magnetic rate is roundoff.
These are quadrature differences, not certified error bounds or a
re-solved trajectory. No residual enters any matrix preparation.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Record the independent controls without altering any solution."""
    directory = Path(__file__).parent
    stem = "regional-closed-m28-dynamic-source-cross-l96"
    output = directory / "shear-gradient-comparison.json"
    if output.exists():
        raise FileExistsError("Preserve the completed comparison.")
    provenance = {}

    def read(suffix):
        path = directory / f"{stem}-{suffix}.json"
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    weak = read("magnetic-weak")
    times = np.asarray(weak["times"])
    dynamic = times != 0
    mass = np.asarray(weak["mass_pairing"])[:, dynamic]
    groups = [(0, [0]), (1, [1, 2]), (6, [3, 4]), (12, [5, 6]), (20, [7, 8]), (24, [9, 10])]

    def percentages(values):
        values = np.asarray(values)[:, dynamic]
        return {
            str(m): (
                100 * np.linalg.norm(values[ix], axis=0) / np.linalg.norm(mass[ix], axis=0)
            ).tolist()
            for m, ix in groups
        }

    potential = {}
    for label in (
        "potential-work",
        "shear-potential-q8-n128",
        "shear-potential-q12-n192",
        "shear-potential-q12-n256",
        "shear-potential-q16-n256",
    ):
        report = read(label)
        assert report["history_sha256"] == weak["history_sha256"]
        assert report["columns"] == weak["columns"] and report["times"] == weak["times"]
        potential[label] = np.asarray(report["direct_free_pairing"])
    potential_comparisons = {}
    for a, b in (
        ("shear-potential-q12-n192", "shear-potential-q12-n256"),
        ("shear-potential-q12-n256", "shear-potential-q16-n256"),
        ("potential-work", "shear-potential-q16-n256"),
    ):
        potential_comparisons[f"{a} minus {b}"] = percentages(potential[a] - potential[b])

    stokes = {}
    for label in (
        "current-work-q40-n128",
        "current-work-q40-n128-test384",
        "current-work-q40-n128-testq24",
    ):
        report = read(label)
        assert report["history_sha256"] == weak["history_sha256"]
        assert report["columns"] == weak["columns"] and report["times"] == weak["times"]
        stokes[label] = {k: np.asarray(v) for k, v in report["current_flux_pairing"].items()}

    arrays = {}
    for label in ("current-scalar-n512", "current-gradient-q12-n192", "current-gradient-q24-n192"):
        report = read(label)
        path = directory / f"{stem}-{label}.npz"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == report["sha256"]
        provenance[str(path)] = digest
        with np.load(path) as saved:
            arrays[label] = {k: saved[k] for k in ("closed", "cap", "sheet")}
            current_map = saved["current_amplitudes"]
        history = Path(report["options"]["history"])
        with history.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == weak["history_sha256"]
        with np.load(history) as saved:
            np.testing.assert_array_equal(current_map, saved["rate"].T[-len(current_map) :])

    current_comparisons, implementation = {}, {}
    for region in ("closed", "cap", "sheet"):
        coarse = stokes["current-work-q40-n128"][region]
        fine = stokes["current-work-q40-n128-testq24"][region]
        current_comparisons[region] = dict(
            stokes_longitude_192_384_percent=percentages(
                coarse - stokes["current-work-q40-n128-test384"][region]
            ),
            stokes_transverse_12_24_percent=percentages(coarse - fine),
            poisson512_minus_stokes24_percent=percentages(
                arrays["current-scalar-n512"][region] - fine
            ),
        )
        implementation[region] = {}
        for label, expected in (
            ("current-gradient-q12-n192", coarse),
            ("current-gradient-q24-n192", fine),
        ):
            difference = arrays[label][region] - expected
            implementation[region][label] = dict(
                absolute_max=float(np.max(abs(difference))),
                relative_frobenius=float(np.linalg.norm(difference) / np.linalg.norm(expected)),
            )

    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=weak["history_sha256"],
                dynamic_times=times[dynamic].tolist(),
                columns=weak["columns"],
                potential_comparisons_percent=potential_comparisons,
                current_comparisons=current_comparisons,
                gradient_implementation=implementation,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Saved", output)


if __name__ == "__main__":
    main()
