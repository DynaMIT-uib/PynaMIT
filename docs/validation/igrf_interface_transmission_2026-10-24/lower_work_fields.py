"""Recover total lower electric fields on the original work mesh.

Use the same free scalar gradients, transported currents, sheet
liftings and forward Hall/Pedersen law as the solved model. Contract
the hash-verified unit-current samples with the saved amplitudes;
never reconstruct E from the equations it is being checked against.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from cap_longitude_refinement import regional_source_block
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_longitude_refinement import lower_source_layout
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, igrf_snapshot, read_steady


def digest(path):
    """Hash large source records without copying them into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lower_current_samples(base, lineage, parts, parent, index):
    """Read the two verified sets of unit currents on one work strip."""
    table, currents, hashes = regional_source_block(base, lineage, index, lower=True)
    path = parts / f"sources-{index:03d}.npz"
    hashes[str(path)] = digest(path)
    if any(parent["provenance"][k] != v for k, v in hashes.items()):
        raise ValueError("The unit currents must use the original work samples.")
    with np.load(path) as s:
        for k in table:
            np.testing.assert_array_equal(table[k], s[k])
        table["surface_jacobian"] = s["surface_jacobian"]
        return table, currents, s["current"]


def main():
    """Save the two equilibria and their two dominant current bands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output path.")
    attribution = json.loads(args.attribution.read_text())
    if not attribution["complete"]:
        parser.error("Use a completed mode attribution.")
    spectrum_file = Path(attribution["options"]["spectrum"])
    if digest(spectrum_file) != attribution["provenance"][str(spectrum_file)]:
        parser.error("Changed source spectrum.")
    spectrum = json.loads(spectrum_file.read_text())
    steady = Path(spectrum["options"]["steady"])
    h, geometry, parent = read_steady(steady)
    batch = spectrum["spatial_states"]
    states_path = Path(spectrum["options"]["spatial_report"]).with_suffix(".npz")
    response_path = args.attribution.with_suffix(".npz")
    if (
        batch["reference_sha256"] != parent["sha256"]
        or digest(states_path) != batch["states_sha256"]
        or digest(response_path) != attribution["responses_sha256"]
    ):
        parser.error("The reference, states or mode responses changed.")
    cases = [attribution["options"][k] for k in ("coarse_case", "fine_case")]
    bands = [[1, 1], [13, 15]]
    with np.load(states_path) as s, np.load(response_path) as r:
        states = np.column_stack(
            (
                s["states"][:, [batch["cases"].index(k) for k in cases]],
                r["responses"][:, [attribution["bands"].index(k) for k in bands]],
            )
        )
    parts = steady.with_suffix(".parts")
    source = Path(json.loads((parts / "inputs.json").read_text())["options"]["current_source"])
    base, lineage, old, new, _ = lower_source_layout(source, h, parent)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    free = lower_potential_coefficients(trial, trial["projection"], states[:lower])
    field = igrf_snapshot()

    def evaluate(i):
        table, currents, extra = lower_current_samples(base, lineage, parts, parent, i)
        K = currents @ states[first + old]
        K += extra @ states[first + new]
        _, grad = lower_potential_traces(
            trial, geometry, table, trial["projection"], coefficients=free, include_scalar=False
        )
        K += np.cross(table["points"][..., None] / INNER, grad, axis=1)
        _, E, drive = boundary_electric(field, table["points"], K, sheet_current=K)
        np.testing.assert_array_equal(drive, 0)  # All imposed drive here is upper.
        return dict(table, electric=E)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(evaluate, range(parent["work_rule"]["longitudes"])))
    np.savez_compressed(args.output, **{k: np.stack([x[k] for x in blocks]) for k in blocks[0]})
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                scope=__doc__,
                cases=cases,
                bands=bands,
                attribution=str(args.attribution),
                attribution_sha256=digest(args.attribution),
                reference_sha256=parent["sha256"],
                geometry=parent["geometry"],
                geometry_sha256=parent["provenance"][parent["geometry"]],
                work_rule=parent["work_rule"],
                sha256=digest(args.output),
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved lower work-grid fields", args.output, flush=True)


if __name__ == "__main__":
    main()
