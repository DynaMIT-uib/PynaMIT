"""Compare one corrected Green factor with the source inverse.

Use the identical saved state, points, load and physical coordinate
maps. Separate free potentials, current fields and their total; the
rectangular load factor measures physical power without forming a
Gram matrix. This fixed-state control is not a coupled validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from balanced_boundary_work import UPPER_SOURCES
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_geometry import upper_potential_traces
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot, read_steady
from upper_chart_hodge import CHARTS, meridian
from upper_current_poisson import current_potentials


def main():
    """Compare the adopted inverse with an independent Green block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--factor", type=Path, required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--intervals", type=int, nargs="+", default=[144, 192])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed controls; choose a new output.")
    started = perf_counter()
    h, geometry, report = read_steady(args.steady)
    manifest_path = args.factor / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    for path, expected in manifest["provenance"].items():
        if path.endswith(".npz") and (
            report["provenance"].get(path) != expected or digest(Path(path)) != expected
        ):
            raise ValueError(f"The factor must use the saved state's physical coordinates: {path}")
    for path in UPPER_SOURCES:
        if manifest["provenance"][str(path)] != digest(path):
            raise ValueError(f"Changed Green factor kernel: {path}")
    factor_path = args.factor / f"upper-{args.block:03d}.npy"
    if digest(factor_path) != json.loads(factor_path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed reference factor.")
    index_path = args.factor / "upper-indices.npz"
    with np.load(index_path) as saved:
        indices = saved["indices"]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    coordinates = trial["upper_potential_coordinates"]
    lower = int(trial["upper_interface_start"])
    first = lower + coordinates.shape[1]
    states = np.zeros((len(h["steady"]), 3))
    states[lower:first, 0] = h["steady"][lower:first]
    states[first:, 1] = h["steady"][first:]
    states[:, 2] = states[:, :2].sum(axis=1)
    factor = np.load(factor_path)
    reference = factor[:, :-1] @ states[indices]
    order, nv, _ = manifest["upper_rule"]
    table = chart_quadrature(
        geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    table = {key: value[membership == args.block] for key, value in table.items()}
    points, jacobian = tube_jacobian(geometry["cap"], table["labels"])
    point_index = np.arange(len(points))
    np.testing.assert_allclose(points[point_index, table["leg"]], table["points"], atol=1e-14)
    table["surface_jacobian"] = jacobian[point_index, :2, table["leg"]]
    n = table["points"] / OUTER
    field = igrf_snapshot()
    B0 = field(table["points"])[0]
    magnitude = np.linalg.norm(B0, axis=1)
    rate = (
        MAGNETIC_SCALE_T
        * magnitude
        / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
        / REFERENCE_RADIUS_M
    )
    G = upper_potential_traces(trial, geometry, table)[1]
    free = G @ (coordinates @ states[lower:first, :1])
    raw = h["current_amplitudes"] @ states[first : first + h["current_amplitudes"].shape[1], 1:2]
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(report["geometry"]),
        manifest_path,
        factor_path,
        index_path,
        Path(__file__),
        *UPPER_SOURCES,
        Path(current_potentials.__code__.co_filename),
        Path(hodge_fields.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in paths}
    arrays = dict(states=states, reference=reference, points=table["points"])
    records = []
    for k in args.intervals:
        rule = (k, 72, 160, 12)
        C, charge, _ = current_potentials(
            geometry,
            raw,
            int(h["current_degree"]),
            int(h["current_longitude_degree"]),
            rule,
            spline_degree=7,
        )
        _, cf, df = hodge_fields(
            C, table, k, 72, charts=CHARTS, coordinate=meridian, radius=OUTER, degree=7
        )
        B = np.concatenate((free, np.cross(n[..., None], -cf - df, axis=1)), axis=-1)
        B = np.concatenate((B, B.sum(axis=-1, keepdims=True)), axis=-1)
        g, _, drive = boundary_electric(field, table["points"], B)
        value, d = upper_work_factor(n, B0 / magnitude[:, None], rate, table["weights"], g, drive)
        np.testing.assert_allclose(d, factor[:, -1], rtol=2e-14, atol=1e-16)
        np.testing.assert_allclose(value[:, 0], reference[:, 0], rtol=2e-10, atol=1e-14)
        relative = np.linalg.norm(value - reference, axis=0) / np.linalg.norm(reference, axis=0)
        records.append(
            dict(
                intervals=k,
                relative_loaded_field_error=relative.tolist(),
                charge=charge.tolist(),
                elapsed_seconds=perf_counter() - started,
            )
        )
        arrays[f"inverse_k{k}"] = C
        arrays[f"loaded_k{k}"] = value
        print(records[-1], flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed numerical control input: {path}")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                sectors=["potential", "current", "total"],
                records=records,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
