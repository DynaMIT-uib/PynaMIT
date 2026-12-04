"""Compare fixed physical energy blocks under integration refinement.

Record both aggregate changes and individual pairings normalized by
their self-energy norms. Neither statistic bounds all combinations in a
nearly dependent trial, nor validates a coupled trajectory. Reports
retain source hashes and refuse to overwrite earlier evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh


def quadratic_form_spectrum(gram):
    """Inspect mixed directions without repairing the stored form.

    x.T H x depends on the symmetric part even when independently
    integrated cross terms differ. Scale by nonzero self energies;
    exact zero rows remain counted, not discarded physical modes.
    Near-zero eigenvalues can reflect dependent fields or roundoff,
    so report their values without introducing a rank cutoff.
    """
    diagonal = np.diag(gram)
    if np.any(diagonal < 0):
        raise ValueError("Negative self energy; not normalizing it.")
    zero = diagonal == 0
    if np.any(gram[zero] != 0) or np.any(gram[:, zero] != 0):
        raise ValueError("A zero-energy direction has a nonzero pairing.")
    scale = np.sqrt(diagonal[~zero])
    scaled = gram[np.ix_(~zero, ~zero)] / scale[:, None] / scale
    values = eigvalsh((scaled + scaled.T) / 2)
    return dict(
        exact_zero_direction_count=int(zero.sum()),
        scaled_symmetric_eigenvalue_range=(
            [float(values[0]), float(values[-1])] if len(values) else None
        ),
        negative_eigenvalue_count=int(np.count_nonzero(values < 0)),
        note="No eigenvalue cutoff, floor or modification of the saved form; signs near roundoff do not establish physical negative energy or resolved rank.",
    )


def main():
    """Check physical identity before comparing numerical forms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--key", choices=("gram", "current_poloidal_energy", "H"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite energy comparisons.")
    rows, previous, previous_path, field_maps = [], None, None, None
    physical_inputs = None
    provenance = {}
    for path in args.sources:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        report_path = path.with_suffix(".json")
        report = json.loads(report_path.read_text())
        if provenance[str(path)] != report["sha256"]:
            parser.error(f"Changed energy artifact: {path}")
        if args.key == "gram" and "reference_sha256" not in report:
            reference = report["options"]["reference"]
            geometry = report["options"].get("geometry")
            if geometry is None:
                # Free-potential drivers take geometry from the saved
                # trial, not a second independent command-line option.
                parent = Path(reference).with_suffix(".json")
                with parent.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if report["provenance"][str(parent)] != digest:
                    parser.error("Changed reference metadata.")
                geometry = json.loads(parent.read_text())["geometry"]
            inputs = tuple(report["provenance"][p] for p in (reference, geometry))
        else:
            inputs = (report["reference_sha256"], report["geometry_sha256"])
        if physical_inputs is not None and inputs != physical_inputs:
            parser.error("Comparison requires the same physical trial and geometry.")
        physical_inputs = inputs
        with report_path.open("rb") as stream:
            provenance[str(report_path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(path) as saved:
            gram = saved[args.key]
            maps = {
                key: saved[key]
                for key in (
                    "potential_amplitudes",
                    "current_amplitudes",
                    "current_coordinates",
                    "closed_log_coordinates",
                    "upper_coordinates",
                )
                if key in saved
            }
            if args.key == "H":
                # The verified trial hash defines every full-state
                # coordinate; no large identity map need be stored.
                if gram.shape != (report["coordinate_count"],) * 2:
                    parser.error("Complete energy does not cover its declared trial.")
            elif not maps or (
                field_maps is not None
                and (
                    maps.keys() != field_maps.keys()
                    or any(not np.array_equal(v, field_maps[k]) for k, v in maps.items())
                )
            ):
                parser.error("Comparison requires exactly the same physical field maps.")
            field_maps = maps
            if (
                gram.ndim != 2
                or gram.shape[0] != gram.shape[1]
                or any(v.shape[1] != len(gram) for v in maps.values())
            ):
                parser.error("Field maps must match both energy axes.")
        diagonal = np.diag(gram)
        if np.any(diagonal < 0):
            parser.error(f"Negative self energy in {path}; not repairing or normalizing it.")
        scale = np.sqrt(diagonal[:, None] * diagonal)
        row = dict(
            path=str(path),
            relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
            exact_zero_diagonal_count=int(np.count_nonzero(diagonal == 0)),
            quadratic_form=quadratic_form_spectrum(gram),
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
            if report.get("tied_field_count", 0):
                first = report["free_field_count"]
                row["maximum_scaled_change_by_block"] = {
                    "free_free": float(np.max(abs(error[:first, :first]))),
                    "free_tied": float(np.max(abs(error[:first, first:]))),
                    "tied_free": float(np.max(abs(error[first:, :first]))),
                    "tied_tied": float(np.max(abs(error[first:, first:]))),
                }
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
