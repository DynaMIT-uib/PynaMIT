"""Test total tangential-E transmission at both lower footprints.

Approach each footprint from its closed and cap sides on the same
saved trajectory. Evaluate the current Green fields directly; a
regular upper potential has no lower sheet current. Finite-distance
differences are reported without extrapolation or residual subtraction.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import lower_interface_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    lower_potential_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import lower_sheet_current_array, tube_jacobian


def main():
    """Compare both traces without fitting either field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed interface check.")
    root = Path(__file__).parent
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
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
    h = dict(np.load(args.history))
    angles = np.array([0.02, 0.01, 0.005, 0.0025, 0.00125])
    pair_angles = np.column_stack((np.pi / 2 - angles, angles)).ravel()
    labels = np.tile(
        np.column_stack((pair_angles, np.full(len(pair_angles), 0.7), np.ones(len(pair_angles)))),
        (2, 1),
    )
    regions = np.tile([0, 1], 2 * len(angles))
    legs = np.repeat([0, 1], 2 * len(angles))
    points = np.empty((len(labels), 3))
    for index, region in enumerate(("closed", "cap")):
        rows = regions == index
        x, _ = tube_jacobian(geometry[region], labels[rows])
        points[rows] = x[np.arange(len(x)), legs[rows]]
    samples = dict(points=points, labels=labels, region=regions)
    field = igrf_snapshot()
    maps_path = args.maps or args.output.with_suffix(".npz")
    if args.maps is None:
        maps = dict(samples)
        maps["sheet_current"] = lower_sheet_current_array(
            geometry, samples, order=24, radial_degree=3, longitude_degree=12
        )
        maps["footprint_potential"], _ = lower_potential_array(
            field,
            geometry,
            samples,
            order=24,
            radial_degree=3,
            longitude_degree=12,
            inner_trace=True,
            transmission_lifting=True,
            grazing_lifting=True,
        )
        np.savez_compressed(maps_path, **maps)
    else:
        maps = dict(np.load(maps_path))
        for key, value in samples.items():
            # Equivalent tensor contractions may differ by roundoff.
            # Labels still match exactly; this is not a spatial offset.
            np.testing.assert_allclose(
                maps[key],
                value,
                rtol=0,
                atol=32 * np.finfo(float).eps * INNER if key == "points" else 0,
            )
    degree = int(h["lower_potential_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    order = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    _, n, _, G = spherical_arrays(points, basis)
    K = np.zeros((len(points), 3, len(h["H"])))
    start = int(h["upper_interface_start"])
    stop = start + h["upper_interface_coefficients"].shape[1]
    K[..., : len(ell)] = -np.cross(
        n, (G * ((2 * ell + 1) / (ell * (ell + 1)))).transpose(2, 0, 1)
    ).transpose(1, 2, 0)[..., order]
    if "lower_interface_coefficients" in h:
        jac = np.empty((len(points), 3, 3))
        for region_index, region in enumerate(("closed", "cap")):
            select = regions == region_index
            _, J = tube_jacobian(geometry[region], labels[select])
            jac[select] = J[np.arange(len(J)), :, legs[select]]
        _, gradient = lower_interface_traces(
            labels,
            regions,
            legs,
            jac,
            radial_degree=int(h["lower_interface_order"]),
            longitude_degree=12,
            logarithmic=bool(h.get("lower_interface_logarithmic", False)),
            shared_footprints=bool(h.get("lower_interface_shared_footprints", False)),
            radial_intervals=h.get("lower_interface_intervals"),
        )
        gradient = (
            gradient @ h["lower_interface_coordinates"]
            - G @ h["lower_interface_projection"] / INNER
        )
        K[..., len(ell) : start] = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
    K[..., stop : -h["coordinates"].shape[1]] = np.cross(
        n, maps["footprint_potential"][:, 4:7].transpose(2, 0, 1)
    ).transpose(1, 2, 0)
    K[..., -h["coordinates"].shape[1] :] = maps["sheet_current"] @ h["coordinates"]
    _, E, _ = boundary_electric(field, points, K, sheet_current=K)
    electric = E @ h["state"].T
    _, jac = tube_jacobian(geometry["cap"], np.array([[0.0, 0.7, 1.0]]))
    tangent = jac[0, 1] / np.linalg.norm(jac[0, 1], axis=-1)[:, None]
    along = np.einsum("pc,pct->pt", tangent[legs], electric).reshape(2, len(angles), 2, -1)
    jump = along[:, :, 0] - along[:, :, 1]
    paths = [
        Path(__file__),
        args.history,
        geometry_path,
        maps_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                angles=angles.tolist(),
                times=h["times"].tolist(),
                legs=[0, 1],
                electric_along_footprint=along.tolist(),
                finite_distance_difference=jump.tolist(),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )
    print("Lower footprint maximum differences", np.max(abs(jump), axis=-1).tolist(), flush=True)


if __name__ == "__main__":
    main()
