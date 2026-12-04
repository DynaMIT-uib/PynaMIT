"""Check total upper-curve transmission on an unchanged history.

Approach the same physical grazing curve from both caps. The electric
component along the curve must have no finite jump. The homogeneous
potential basis passing this check is not sufficient: include volume
FAC, both half sheets, their fixed lifting, and the prescribed drive.
Finite-distance differences are reported, not subtracted or fitted.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    interface_potential_traces,
)
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields, magnetic_source_arrays
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian, upper_curl_free_current_array


def main():
    """Approach the physical interface without fitting its jump."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--maps", type=Path, help="Reuse source fields on these exact probe points"
    )
    parser.add_argument(
        "--cf-maps",
        type=Path,
        help="Reuse independently integrated upper CF traces on the same probes.",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    history_path = args.history
    reference_path = root.parent / "igrf_work_resolution_audit_2026-10-14/dynamic-fine-l48.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    history, reference = (dict(np.load(p)) for p in (history_path, reference_path))
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    angles = np.array([0.02, 0.01, 0.005, 0.0025, 0.00125])
    labels = np.repeat(
        np.column_stack((angles, np.full(len(angles), 0.7), np.zeros(len(angles)))), 2, axis=0
    )
    legs = np.tile([0, 1], len(angles))
    points, jac = tube_jacobian(geometry["cap"], labels)
    points, jac = points[np.arange(len(labels)), legs], jac[np.arange(len(labels)), :, legs]
    field = igrf_snapshot()
    samples = dict(points=points, labels=labels, region=np.ones(len(labels), int))
    if args.maps is None:
        maps = magnetic_source_arrays(
            field, geometry, samples, order=24, segments=256, radial_degree=3, longitude_degree=12
        )
        np.savez_compressed(args.output.with_suffix(".npz"), **maps)
    else:
        maps = dict(np.load(args.maps))
        for key, value in samples.items():
            np.testing.assert_allclose(
                maps[key],
                value,
                rtol=0,
                atol=32 * np.finfo(float).eps * OUTER if key == "points" else 0,
            )
    adapted = "boundary_correction_coefficients" in history
    cf_path = None
    if adapted:
        if args.cf_maps is not None:
            cf_path = args.cf_maps
            with np.load(cf_path) as data:
                for key, value in samples.items():
                    np.testing.assert_allclose(
                        data[key],
                        value,
                        rtol=0,
                        atol=32 * np.finfo(float).eps * OUTER if key == "points" else 0,
                    )
                maps["curl_free_current"] = data["curl_free_current"]
        else:
            cf_path = args.output.with_suffix(".cf.npz")
            if cf_path.exists():
                raise FileExistsError(cf_path)
            maps["curl_free_current"] = upper_curl_free_current_array(
                geometry, samples, order=24, radial_degree=3, longitude_degree=12
            )
            np.savez_compressed(cf_path, **samples, curl_free_current=maps["curl_free_current"])
        B = np.zeros((len(points), 3, len(history["H"])))
        B[..., -history["coordinates"].shape[1] :] = (
            upper_boundary_source_field(maps) @ history["coordinates"]
        )
    else:
        B, _ = history_fields(reference, maps, SHBasis(12, 12, legendre_method="scipy"))
        B = B @ history["reference_embedding"]
    start = int(history["upper_interface_start"])
    p = int(history["upper_interface_radial_degree"])
    if str(history.get("upper_potential_space", "regional")) == "enriched":
        gradient = (
            enriched_potential_traces(
                points,
                labels,
                legs,
                jac,
                SHBasis(16, 16, legendre_method="scipy"),
                interface_order=p,
                longitude_degree=12,
            )[1]
            @ history["upper_potential_coordinates"]
        )
    else:
        gradient = interface_potential_traces(
            labels, legs, jac, radial_degree=p, longitude_degree=12
        )[1]
    B[..., start : start + gradient.shape[-1]] = gradient
    _, E, drive = boundary_electric(field, points, B)
    electric = E @ history["state"].T + drive[..., None] * drive_amplitude(history["times"])
    _, seam_jac = tube_jacobian(geometry["cap"], np.array([[0.0, 0.7, 0.0]]))
    tangent = seam_jac[0, 1, 0].copy()
    tangent /= np.linalg.norm(tangent)
    along = np.einsum("c,pct->pt", tangent, electric).reshape(len(angles), 2, -1)
    jump = along[:, 0] - along[:, 1]
    print("Total tangential electric differences", jump.tolist(), flush=True)
    paths = [
        Path(__file__),
        history_path,
        reference_path,
        geometry_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps is not None:
        paths.append(args.maps)
    if cf_path is not None:
        paths.append(cf_path)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                angles=angles.tolist(),
                times=history["times"].tolist(),
                electric_along_curve=along.tolist(),
                finite_distance_difference=jump.tolist(),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
