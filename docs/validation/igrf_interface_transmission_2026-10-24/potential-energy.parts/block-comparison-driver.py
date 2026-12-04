"""Compare unchanged physical energy blocks under integration refinement.

Record both aggregate changes and individual pairings normalized by
their self-energy norms. Neither statistic bounds all linear combinations
in a nearly dependent trial, nor validates a coupled trajectory. Reports
retain source hashes and refuse to overwrite earlier evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--key", choices=("gram", "current_poloidal_energy"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite energy comparisons.")
    rows, previous, previous_path, coordinates, logarithmic = [], None, None, None, None
    physical_inputs = None
    provenance = {}
    for path in args.sources:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        report_path = path.with_suffix(".json")
        report = json.loads(report_path.read_text())
        if provenance[str(path)] != report["sha256"]:
            parser.error(f"Changed energy artifact: {path}")
        if args.key == "gram":
            inputs = tuple(
                report["provenance"][report["options"][k]] for k in ("reference", "geometry")
            )
        else:
            inputs = (report["reference_sha256"], report["geometry_sha256"])
        if physical_inputs is not None and inputs != physical_inputs:
            parser.error("Comparison requires the same physical trial and geometry.")
        physical_inputs = inputs
        with report_path.open("rb") as stream:
            provenance[str(report_path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(path) as saved:
            gram = saved[args.key]
            current = saved["current_amplitudes" if args.key == "gram" else "current_coordinates"]
            log = saved.get("closed_log_coordinates")
            if coordinates is not None and (
                not np.array_equal(current, coordinates) or not np.array_equal(log, logarithmic)
            ):
                parser.error("Comparison requires exactly the same current coordinates.")
            coordinates, logarithmic = current, log
        diagonal = np.diag(gram)
        if np.any(diagonal < 0):
            parser.error(f"Negative self energy in {path}; not repairing or normalizing it.")
        scale = np.sqrt(diagonal[:, None] * diagonal)
        row = dict(
            path=str(path),
            relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
            exact_zero_diagonal_count=int(np.count_nonzero(diagonal == 0)),
        )
        if previous is not None:
            delta = gram - previous
            if np.any(delta[scale == 0] != 0):
                parser.error("A zero-energy direction has a changed nonzero pairing.")
            error = np.divide(delta, scale, out=np.zeros_like(delta), where=scale != 0)
            index = np.unravel_index(np.argmax(abs(error)), error.shape)
            row.update(
                previous_path=str(previous_path),
                relative_matrix_change=float(np.linalg.norm(delta) / np.linalg.norm(gram)),
                maximum_self_energy_scaled_entry_change=float(abs(error[index])),
                maximum_entry_index=[int(i) for i in index],
            )
        rows.append(row)
        previous, previous_path = gram, path
    with Path(__file__).open("rb") as stream:
        provenance[str(Path(__file__))] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                dynamic_solve=False,
                key=args.key,
                rows=rows,
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
