"""Check the prescribed IGRF drive's ideal extension at upper grazing.

This is a necessary input-compatibility check, not acceptance of the
solved response, separating interfaces, or the full induction model.
The prescribed drive is -v cross B0/L. Its identity t.dot(d_t)=-c*d_n
is evaluated without dividing by the vanishing normal field c.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Record the upper drive on paired near-grazing traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed grazing-drive check.")
    record = json.loads(args.history.with_suffix(".json").read_text())
    history_sha256 = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if history_sha256 != record["sha256"]:
        parser.error("The history differs from its recorded hash.")
    steady_path = Path(record["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    paths = [
        steady_path,
        geometry_path,
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path, digest in provenance.items():
        if digest != record["provenance"][path]:
            parser.error(f"Changed trajectory input or implementation: {path}")
    chart_source = Path("scripts/tools/check_igrf_tube_field.py")
    provenance[str(chart_source)] = hashlib.sha256(chart_source.read_bytes()).hexdigest()
    with np.load(geometry_path) as geometry:
        cap = dict(
            region="cap",
            **{k: geometry["cap_" + k] for k in ("coefficients", "derivatives", "orders")},
        )
    field = igrf_snapshot()
    longitude = np.arange(16) * 2 * np.pi / 16
    results = []
    for angle in (0.1, 0.01, 0.001, 0.0001, 0.0):
        labels = np.column_stack(
            (np.full_like(longitude, angle), longitude, np.zeros_like(longitude))
        )
        points = tube_jacobian(cap, labels)[0].reshape(-1, 3)
        normal = points / np.linalg.norm(points, axis=1)[:, None]
        B = field(points)[0]
        direction = B / np.linalg.norm(B, axis=1)[:, None]
        c = np.einsum("pc,pc->p", normal, direction)
        tangent = direction - c[:, None] * normal
        drive = boundary_electric(field, points, np.zeros((*points.shape, 1)))[2]
        normal_drive = np.einsum("pc,pc->p", drive, normal)
        tangential_drive = drive - normal_drive[:, None] * normal
        tangent_drive = np.einsum("pc,pc->p", tangent, tangential_drive)
        magnitude = np.linalg.norm(drive, axis=1)
        ideality = np.einsum("pc,pc->p", direction, drive)
        defect = tangent_drive + c * normal_drive
        results.append(
            dict(
                angle=angle,
                apex_longitudes=np.repeat(longitude, 2).tolist(),
                legs=np.tile([0, 1], len(longitude)).tolist(),
                points=points.tolist(),
                normal_field_cosine=c.tolist(),
                normal_drive=normal_drive.tolist(),
                tangent_dot_tangential_drive=tangent_drive.tolist(),
                drive_magnitude=magnitude.tolist(),
                ideality_defect=ideality.tolist(),
                grazing_identity_defect=defect.tolist(),
                maximum_relative_ideality=float(np.max(abs(ideality) / magnitude)),
                maximum_relative_grazing_identity=float(np.max(abs(defect) / magnitude)),
                maximum_absolute_normal_drive=float(np.max(abs(normal_drive))),
            )
        )
    _, coefficients = igrf_coefficients()
    source = Path(__file__)
    provenance[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance[str(args.history)] = history_sha256
    provenance[str(args.history.with_suffix(".json"))] = hashlib.sha256(
        args.history.with_suffix(".json").read_bytes()
    ).hexdigest()
    command = (
        f"PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"python {source} --history {args.history} --output {args.output}"
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=history_sha256,
                chart_evaluator=dict(
                    current_sha256=provenance[str(chart_source)],
                    trajectory_sha256=record["provenance"][str(chart_source)],
                    note=(
                        "Geometry coefficients, IGRF evaluator and prescribed-drive implementation "
                        "match the trajectory. The chart is evaluated with the current implementation, "
                        "whose hash is recorded separately. The ideal drive identity is algebraic "
                        "at every observation point, independently of the chart evaluator."
                    ),
                ),
                comparison="t dot d_t + c*d_n = 0, without division by c",
                electric_units="30 microtesla times 6371.2 km per second",
                background_coefficients_in_30_microtesla=coefficients.tolist(),
                conclusion=(
                    "The prescribed smooth cross-product drive satisfies the necessary ideal "
                    "grazing identity by construction. This does not test homogeneous-response "
                    "regularity, sheet transmission, or closed-line reconstruction."
                ),
                results=results,
                reproduction_command=command,
                reproduction_source=source.read_text(),
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved necessary grazing-drive check", args.output)


if __name__ == "__main__":
    main()
