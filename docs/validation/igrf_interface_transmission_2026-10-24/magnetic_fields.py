"""Persist magnetic field definitions independently of a solution.

The field maps contain the potential/current coordinates and harmonic
traces, not a steady state, forcing history, work or energy matrix.
Geometry is a separate hash-verified input. The command exports these
definitions from an existing verified experiment without recomputation.
Subsequent assembly needs neither original solution nor old energy.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TRACE_KEYS = ("lower_jump", "upper_trace", "current_normal", "energy_degree")
CURRENT_KEYS = (
    "coordinates",
    "lifting",
    "cap_coordinates",
    "current_amplitudes",
    "current_degree",
    "current_longitude_degree",
    "cap_balance",
    "cap_degree",
    "cap_longitude_degree",
    "closed_log_amplitudes",
    "closed_log_longitude_degree",
    "closed_log_steady_lifting",
    "lower_source_representation",
)


def read_arrays(path, provenance, *, keys=None):
    """Verify the artifact; decompress only the requested arrays."""
    path = Path(path)
    report_path = path.with_suffix(".json")
    raw = report_path.read_bytes()
    report = json.loads(raw)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        raise ValueError(f"Changed numerical input: {path}")
    provenance[str(path)] = digest
    provenance[str(report_path)] = hashlib.sha256(raw).hexdigest()
    with np.load(path) as saved:
        arrays = {key: saved[key] for key in (saved.files if keys is None else keys)}
    return arrays, report


def read_fields(path, provenance):
    """Read field definitions without reopening export ancestors."""
    arrays, report = read_arrays(path, provenance)
    if report.get("kind") != "magnetic-fields":
        raise ValueError("Supply prepared field definitions, not an energy or solution.")
    geometry = Path(report["geometry"])
    with geometry.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["geometry_sha256"]:
        raise ValueError("Changed field geometry.")
    provenance[str(geometry)] = digest
    return arrays, report


def read_form(path, fields, provenance):
    """Require a component on exactly these physical coordinates.

    Early potential reports recorded trial/geometry hashes only in
    provenance. Interpret that explicit file format here, not throughout
    the numerical calculation. Different trial spaces are not remapped.
    """
    arrays, report = read_arrays(path, provenance)
    if "reference_sha256" in report:
        reference, geometry = report["reference_sha256"], report["geometry_sha256"]
    else:
        reference = report["provenance"][report["options"]["reference"]]
        geometry = report["provenance"][fields["geometry"]]
    if (reference, geometry) != (fields["reference_sha256"], fields["geometry_sha256"]):
        raise ValueError("Component form uses different physical fields or geometry.")
    return arrays, report


def main():
    """Export reusable fields from verified historical artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve existing fields; use a fresh output.")
    provenance, reports = {}, {}
    for path in (args.reference, args.energy):
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["sha256"]:
            parser.error(f"Changed export input: {path}")
        reports[path] = report
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    reference, energy = reports[args.reference], reports[args.energy]
    geometry = Path(reference["geometry"])
    with geometry.open("rb") as stream:
        geometry_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        energy["reference_sha256"] != reference["sha256"]
        or energy["geometry_sha256"] != geometry_hash
        or reference["provenance"][str(geometry)] != geometry_hash
    ):
        parser.error("Field traces and trial must use the identical geometry and coordinates.")
    with np.load(args.reference) as saved:
        arrays = {
            key: saved[key]
            for key in saved.files
            if key.startswith("trial_") or key in CURRENT_KEYS
        }
    with np.load(args.energy) as saved:
        arrays.update({key: saved[key] for key in TRACE_KEYS})
    np.savez_compressed(args.output, **arrays)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance[str(geometry)] = geometry_hash
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        kind="magnetic-fields",
        sha256=digest,
        geometry=str(geometry),
        geometry_sha256=geometry_hash,
        reference_sha256=reference["sha256"],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        note="Field definitions only; export ancestors are provenance, not runtime inputs.",
    )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print("Saved independent magnetic field definitions", args.output, flush=True)


if __name__ == "__main__":
    main()
