"""Physical interface traces of a saved coupled boundary state.

Faraday requires continuity of the electric component along each
separating footprint. Current continuity instead includes the signed
sheet endpoint source: div(K)=-jr below and div(g)=jr above.

These are finite-offset observations, not exact interface limits.
Report actual distances as well as angle labels: the lower distance
is quadratic in angle, whereas the upper distance is linear. No trace
is fitted, no current is removed and no observed field replaces a load.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check import paired_table
from coupled_current_checks import fields
from current_basis import CurrentBasis
from kompe.constants import MU0
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_jacobian,
    tube_sheet_geometry,
)
from steady_check import INNER, OUTER, igrf_snapshot


def interface_traces(saved, options, geometry, basis, field, *, angles, longitudes):
    """Evaluate E continuity and sheet-current balance on both spheres.

    The transverse normal points toward cap on the lower sphere and
    toward leg 1 on the upper sphere. The corresponding signed sources
    are (1-2*leg)*F*sigma_leg and F*(sigma_0-sigma_1), respectively.
    All current fields use the saved source inverse and free scalar.
    """
    a = np.asarray(angles)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    sigma = [
        basis.source_profiles(saved["amplitudes"], "sheet", np.zeros_like(v), v, leg=leg)[0]
        for leg in (0, 1)
    ]
    rows, arrays = [], {}
    for upper, radius in ((False, INNER), (True, OUTER)):
        table, J = paired_table(geometry, a, v, lower=not upper)
        table["surface_jacobian"] = J[:, :2]
        current, electric = fields(saved, options, table, field, upper=upper)
        shape = (2, len(a), len(v), 3) if upper else (2, 2, len(a), len(v), 3)
        current, electric, positions = (
            values.reshape(shape) for values in (current, electric, table["points"])
        )
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, not upper)))
        seam, J = tube_jacobian(geometry["cap"], labels)
        length = np.linalg.norm(J[:, 1], axis=-1)
        for leg in (0,) if upper else (0, 1):
            E, K, x = (
                (values if upper else values[:, leg]) for values in (electric, current, positions)
            )
            tangent = J[:, 1, leg] / length[:, leg, None]
            normal = seam[:, leg] / radius
            transverse = np.cross(tangent, normal)
            transverse *= np.sign(np.einsum("vc,vc->v", transverse, x[1, 0] - seam[:, leg]))[
                :, None
            ]
            electric_jump = np.einsum("vc,avc->av", tangent, E[1] - E[0])
            current_jump = np.einsum("vc,avc->av", transverse, K[1] - K[0])
            endpoint = (
                flux
                * (sigma[0] - sigma[1] if upper else (1 - 2 * leg) * sigma[leg])
                / length[:, leg]
            )
            defect = current_jump - endpoint if upper else current_jump + endpoint
            distance = np.linalg.norm(x - seam[None, None, :, leg], axis=-1)
            E_unit, K_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M, MAGNETIC_SCALE_T / MU0
            weight = length[:, leg] / length[:, leg].sum()
            key = "upper" if upper else f"lower{leg}"
            arrays.update(
                {
                    key + "_electric_difference_V_per_m": E_unit * electric_jump,
                    key + "_current_defect_A_per_m": K_unit * defect,
                    key + "_distances_m": REFERENCE_RADIUS_M * distance,
                }
            )
            rows.append(
                dict(
                    boundary=key,
                    angles=a.tolist(),
                    min_distance_m=(REFERENCE_RADIUS_M * distance.min(axis=(0, 2))).tolist(),
                    max_distance_m=(REFERENCE_RADIUS_M * distance.max(axis=(0, 2))).tolist(),
                    max_E_difference_V_per_m=(E_unit * abs(electric_jump).max(axis=1)).tolist(),
                    rms_E_difference_V_per_m=(
                        E_unit * np.sqrt((electric_jump**2) @ weight)
                    ).tolist(),
                    max_current_defect_A_per_m=(K_unit * abs(defect).max(axis=1)).tolist(),
                    rms_current_defect_A_per_m=(K_unit * np.sqrt((defect**2) @ weight)).tolist(),
                    sampled_E_scale_V_per_m=float(E_unit * np.linalg.norm(E, axis=-1).max()),
                    sampled_current_scale_A_per_m=float(K_unit * np.linalg.norm(K, axis=-1).max()),
                )
            )
    return rows, arrays


def main():
    """Preserve signed interface evidence from an immutable state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--angles", type=float, nargs="+", default=[0.16, 0.08, 0.04, 0.02, 0.01, 0.005]
    )
    parser.add_argument("--longitudes", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous evidence; choose fresh outputs.")
    if np.any((np.asarray(args.angles) <= 0) | (np.asarray(args.angles) >= np.pi / 2)):
        parser.error("Use interior approach angles.")
    report = json.loads(args.solve.read_text())
    if report.get("coordinate_system") != "orthogonal-fac-v1":
        parser.error("Use a saved complete orthogonal-current solve.")
    options = report["options"]
    if args.longitudes <= 2 * max(options[k][1] for k in ("lower_source", "upper_source")):
        parser.error("Resolve the saved longitude orders.")
    state, geometry_path = args.solve.with_suffix(".npz"), Path(report["geometry"])
    if (
        digest(state) != report["sha256"]
        or digest(geometry_path) != report["provenance"][str(geometry_path)]
    ):
        parser.error("Changed saved state or geometry.")
    paths = [args.solve, state, geometry_path, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (fields, paired_table, tube_jacobian, CurrentBasis.__init__)
    ]
    provenance = {str(path): digest(path) for path in paths}
    with np.load(state) as saved:
        values = {key: saved[key] for key in saved.files}
    geometry = load_tube_geometry(geometry_path)
    basis = CurrentBasis(geometry, **report["current_basis"])
    rows, arrays = interface_traces(
        values,
        options,
        geometry,
        basis,
        igrf_snapshot(),
        angles=args.angles,
        longitudes=args.longitudes,
    )
    for path, sha in provenance.items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed interface-observation input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        changes_state=False,
        full_model_accepted=False,
        finite_offsets_not_exact_traces=True,
        solve=str(args.solve),
        state_sha256=report["sha256"],
        longitudes=args.longitudes,
        interfaces=rows,
        provenance=provenance,
        sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
