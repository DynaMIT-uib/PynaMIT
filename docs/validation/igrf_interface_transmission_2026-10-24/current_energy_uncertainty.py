"""Check current-energy quadrature over the unchanged full trial.

Entrywise changes alone can hide near-dependent combinations. Report
both self-energy-scaled entries and generalized Rayleigh quotients of
the symmetric changes against the reference current energy. These are
observed refinement differences, not rigorous error bounds. The raw
forms, their reciprocity defects and all modes remain unaltered.
Potential energy and a coupled trajectory are not tested here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh


def main():
    """Compare matching current forms, including mixed directions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-field", type=Path, required=True)
    parser.add_argument("--toroidal-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence filename.")
    reference = json.loads(args.current_field.with_suffix(".json").read_text())
    other = json.loads(args.toroidal_report.read_text())
    source_report_path = Path(other["options"]["sources"]).with_suffix(".json")
    source_report = json.loads(source_report_path.read_text())
    if not other["options"]["all_currents"] or len(other["gap_results"]) != 1:
        parser.error("Use exactly one full-gap all-current quadrature.")
    for key in ("reference", "geometry"):
        if other["provenance"][source_report["options"][key]] != reference[key + "_sha256"]:
            parser.error("The physical trial and geometry must be identical.")
    saved_form = other["gap_results"][0]
    matrix_path = Path(saved_form["matrix_path"])
    for path, digest in (
        (args.current_field, reference["sha256"]),
        (source_report_path, other["provenance"][str(source_report_path)]),
        (matrix_path, saved_form["matrix_sha256"]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"Changed evidence: {path}")
    with np.load(args.current_field) as saved, np.load(matrix_path) as alternate:
        for key in ("current_coordinates", "closed_log_coordinates"):
            np.testing.assert_array_equal(saved[key], alternate[key])
        H = saved["current_energy"]
        delta = alternate["current_toroidal_energy"] - saved["current_toroidal_energy"]
        last_band = saved[f"band_{len(saved['bands']) - 1}_energy"]
        bands = saved["bands"].tolist()
    scale = np.sqrt(np.diag(H)[:, None] * np.diag(H))
    metric = (H + H.T) / (2 * scale)
    eigenvalues = eigvalsh(metric)
    rows = []
    for name, difference in (
        ("toroidal_radial_refinement", delta),
        ("last_retained_poloidal_band", last_band),
    ):
        scaled = difference / scale
        index = np.unravel_index(np.argmax(abs(scaled)), scaled.shape)
        quotients = eigvalsh((scaled + scaled.T) / 2, metric)
        rows.append(
            dict(
                quantity=name,
                maximum_self_energy_scaled_entry=float(abs(scaled[index])),
                maximum_entry_index=[int(i) for i in index],
                relative_matrix_norm=float(np.linalg.norm(difference) / np.linalg.norm(H)),
                generalized_symmetric_quotient_range=[float(quotients[0]), float(quotients[-1])],
            )
        )
    paths = [
        args.current_field,
        args.current_field.with_suffix(".json"),
        args.toroidal_report,
        source_report_path,
        matrix_path,
        Path(__file__),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        current_field=str(args.current_field),
        alternative_toroidal_report=str(args.toroidal_report),
        poloidal_bands=bands,
        current_coordinate_count=len(H),
        rows=rows,
        reference_scaled_symmetric_eigenvalue_range=[
            float(eigenvalues[0]),
            float(eigenvalues[-1]),
        ],
        raw_reference_relative_reciprocity=float(np.linalg.norm(H - H.T) / np.linalg.norm(H)),
        scaled_reference_relative_reciprocity=float(
            np.linalg.norm((H - H.T) / scale) / np.linalg.norm(metric)
        ),
        quotient_note="These quotients are sensitive to roundoff in a nearly dependent metric; no cutoff or floor is applied. The last retained band is not an estimate of the omitted tail.",
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
