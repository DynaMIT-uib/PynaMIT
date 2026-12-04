"""Refine cached geometry without changing physical state resolution.

First reproduce the stored geometry's orders, then increase longitude
sampling alone, then the polynomial orders. Every candidate preserves
the common separator position, slope and lower-footprint curvature.
Use the same independently traced reference for all candidates, and
include the actual near-separator ribbon arcs in the observations.

No coefficients, boundary work, energy or trajectory are transferred to
these candidate geometries. A successful geometry control is only a
prerequisite for a consistent model reassembly.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from field_line_geometry import traced_tube_map
from geometry import shared_lower_geometry
from lower_work_fields import digest
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    prepare_tube_geometry,
    tube_jacobian,
)


def geometry_errors(candidate, field, labels, exact):
    """Compare positions, tangents, field alignment and flux."""
    x, J = tube_jacobian(candidate, labels)
    reference_x, reference_J = exact
    B = field(x)[0]
    along = J[:, 2]
    alignment = np.linalg.norm(np.cross(along, B), axis=-1) / (
        np.linalg.norm(along, axis=-1) * np.linalg.norm(B, axis=-1)
    )
    flux = np.einsum("plc,plc->pl", B, np.cross(J[:, 0], J[:, 1]))
    reference_flux = np.einsum(
        "plc,plc->pl", field(reference_x)[0], np.cross(reference_J[:, 0], reference_J[:, 1])
    )
    return dict(
        maximum_position_error_m=float(
            REFERENCE_RADIUS_M * np.linalg.norm(x - reference_x, axis=-1).max()
        ),
        maximum_surface_tangent_relative=float(
            np.max(
                np.linalg.norm(J[:, :2] - reference_J[:, :2], axis=-1)
                / np.linalg.norm(reference_J[:, :2], axis=-1)
            )
        ),
        maximum_field_alignment_error=float(alignment.max()),
        maximum_flux_relative=float(np.max(np.abs((flux - reference_flux) / reference_flux))),
    )


def main():
    """Prepare geometry controls with independent traced references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve previous geometry evidence.")
    parts.mkdir()
    started = perf_counter()
    old, field = load_tube_geometry(args.geometry), igrf_snapshot()
    mapping = traced_tube_map(field, rtol=2e-13, derivative_step=5e-5)
    labels = {}
    for region, angles in (("closed", [0.025, 1.54]), ("cap", [0.005, 0.4, 1.5684541946495252])):
        a, v, f = np.meshgrid(angles, [0.7, 4.6], [0, 0.5, 1], indexing="ij")
        labels[region] = np.column_stack((a.ravel(), v.ravel(), f.ravel()))
    observations = json.loads(args.observations.read_text())
    paths = []
    for entry in observations["observations"]:
        path = Path(entry["path"])
        if path.name not in ("cap-v0-leg0.npz", "cap-v1-leg0.npz"):
            continue
        if digest(path) != entry["sha256"]:
            raise ValueError("Changed critical-ribbon labels.")
        paths.append(path)
        with np.load(path) as z:
            q = z["labels"]
        q = q[q[:, 0] == q[:, 0].min()]
        upper = q.copy()
        upper[:, 2] = 0
        labels.setdefault("critical_cap", []).extend([upper, q])
    labels["critical_cap"] = np.concatenate(labels["critical_cap"])
    reference = {
        name: mapping(old["cap" if name == "critical_cap" else name], q)
        for name, q in labels.items()
    }
    paths += [
        args.geometry,
        args.observations,
        Path(__file__),
        Path(__file__).with_name("geometry.py"),
        Path(__file__).with_name("field_line_geometry.py"),
        *[
            Path("scripts/tools") / (n + ".py")
            for n in ("check_igrf_tube_field", "check_igrf_currents", "check_igrf_mapping")
        ],
    ]
    provenance = {str(p): digest(p) for p in paths}
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        checks_complete=False,
        provenance=provenance,
        rows=[],
        executed_source=Path(__file__).read_text(),
    )

    def observe(name, geometry, orders):
        row = dict(
            name=name,
            orders=orders,
            checks={
                key: geometry_errors(
                    geometry["cap" if key == "critical_cap" else key], field, q, reference[key]
                )
                for key, q in labels.items()
            },
            elapsed_seconds=perf_counter() - started,
        )
        result["rows"].append(row)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(row, flush=True)

    observe("saved", old, [24, 16, 56])
    for degree, along, nv in ((24, 16, 56), (24, 16, 80), (32, 24, 80)):
        longitude = np.arange(nv) * 2 * np.pi / nv
        step = 0.001
        footpoints = [
            apex_sphere_samples(
                field, np.full(nv, OUTER + k * step), longitude, INNER, rtol=2e-13
            )[0].transpose(1, 0, 2)
            for k in (-2, -1, 1, 2)
        ]
        derivative = np.einsum("k,kvlc->vlc", [1, -8, 8, -1], footpoints) / (12 * step)
        candidate = {}
        for region in ("closed", "cap"):
            print("Preparing", degree, along, nv, region, flush=True)
            raw = prepare_tube_geometry(
                field, region, degree=degree, along_degree=along, longitudes=nv
            )
            candidate[region] = shared_lower_geometry(raw, derivative, degree)
        archive = parts / f"geometry-a{degree}-f{along}-v{nv}.npz"
        arrays = {}
        for region, g in candidate.items():
            arrays.update(
                {f"{region}_{k}": g[k] for k in ("coefficients", "derivatives", "orders")}
            )
            arrays[f"{region}_inner"] = g["boundaries"][INNER]["coefficients"]
            if region == "cap":
                arrays[f"{region}_upper"] = g["boundaries"][OUTER]["coefficients"]
        np.savez_compressed(archive, **arrays)
        result.setdefault("candidate_archives", []).append(
            dict(path=str(archive), sha256=digest(archive))
        )
        observe(archive.stem, candidate, [degree, along, nv])
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed immutable geometry source: {p}")
    result.update(checks_complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
