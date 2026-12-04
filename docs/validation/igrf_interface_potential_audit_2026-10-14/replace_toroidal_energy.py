"""Re-solve with complete source-space toroidal energy.

Replace the ENTIRE retained toroidal current Gram, not selected rows:
H_new = H_old + embed(T_source - T_retained). Angular orthogonality
leaves all potential/poloidal terms, the lower ball and cross terms
unchanged. Boundary laws, currents, sheets and forcing do not change.

Polarize the source quadratic form, recording its directed reciprocity
error separately. No eigenvalue clipping, fitted residual, or discarded
coordinate is permitted. A successful solve is not physical acceptance;
the new trajectory needs its own independent field/energy checks.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import energy_check


def replace_toroidal_form(H, current_energy, retained, source):
    """Return the complete energy and particular-current energy.

    The audit orders its coordinates as (potentials, currents). All
    four volume/sheet pairings are already present in ``source``.
    Only its symmetric part contributes to physical quadratic energy.
    Its antisymmetric integration error must be reported by the caller.
    """
    shape = np.shape(current_energy)
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0:
        raise ValueError("Supply a nonempty square current-energy matrix.")
    if np.shape(retained) != shape or np.shape(source) != shape:
        raise ValueError("Both toroidal forms must cover every current coordinate.")
    if np.shape(H) != (len(H), len(H)) or len(H) < shape[0]:
        raise ValueError("Complete energy must contain the current block.")
    correction = (source + source.T) / 2 - retained
    result = H.copy()
    result[-shape[0] :, -shape[0] :] += correction
    return result, current_energy + correction


def main():
    """Replace toroidal energy and evolve the same boundary laws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--retained-energy", type=Path, required=True)
    parser.add_argument("--source-energy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a trajectory.")
    started = time.monotonic()
    report_path = args.history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    retained_report = json.loads(args.retained_energy.read_text())
    source_report = json.loads(args.source_energy.read_text())
    if report.get("toroidal_energy_representation"):
        parser.error("This history already replaced its retained toroidal energy.")
    if source_report.get("matrix_domain") != "gap":
        parser.error("Supply a complete gap energy, not one radial sphere.")
    if retained_report["history_sha256"] != source_report["history_sha256"]:
        parser.error("Retained and source forms must describe the same original history.")
    if retained_report["radial_current_interpolation"] != report.get(
        "radial_current_interpolation"
    ):
        parser.error("The retained form uses a different radial interpolation.")
    original_path = Path(retained_report["options"]["history"])
    paths = {
        args.history: report["sha256"],
        original_path: retained_report["history_sha256"],
        Path(retained_report["matrix_path"]): retained_report["matrix_sha256"],
        Path(source_report["matrix_path"]): source_report["matrix_sha256"],
    }
    for path, expected in paths.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                parser.error(f"Changed input: {path}")
    h = dict(np.load(args.history))
    # The lower-potential correction is allowed to change H and its
    # trajectory, but not the particular-current energy being replaced.
    with np.load(original_path) as original:
        for key in ("current_energy", "current_normal", "lower_jump", "upper_trace", "D", "f"):
            if not np.array_equal(h[key], original[key]):
                parser.error(f"History no longer has the source experiment's {key}.")
    with np.load(retained_report["matrix_path"]) as r, np.load(source_report["matrix_path"]) as s:
        if not np.array_equal(r["current_coordinates"], s["current_coordinates"]):
            parser.error("The two forms use different physical current coordinates.")
        retained, source = r["toroidal_gram"], s["toroidal_gram"]
    h["H"], h["current_energy"] = replace_toroidal_form(
        h["H"], h["current_energy"], retained, source
    )
    resolution = energy_resolution(h["H"])
    print("Combined energy resolution", resolution, flush=True)
    if not resolution["numerically_resolved"]:
        raise ArithmeticError("Combined energy does not resolve the retained coordinates.")
    rhs = np.linalg.solve(h["H"], -np.column_stack((h["D"], h["f"])))
    h["state"], h["rate"] = trajectory(
        dict(H=h["H"], A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
    )
    np.savez_compressed(destination, **h)
    provenance = dict(report["provenance"]) | {str(p): d for p, d in paths.items()}
    for path in (
        report_path,
        args.retained_energy,
        args.source_energy,
        Path(__file__),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(
        scope=__doc__,
        full_model_accepted=False,
        independent_dynamic_boundary_validation=False,
        solved=True,
        sha256=digest,
        parent_history_sha256=paths[args.history],
        previous_history=str(args.history),
        toroidal_energy_representation="source-green",
        toroidal_energy_options={k: str(v) for k, v in vars(args).items()},
        toroidal_directed_reciprocity=float(
            np.linalg.norm(source - source.T) / np.linalg.norm(source)
        ),
        energy_resolution=resolution,
        algebraic_energy=energy_check(h, h["state"], h["rate"], h["times"]),
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved combined-energy trajectory", args.output, flush=True)


if __name__ == "__main__":
    main()
