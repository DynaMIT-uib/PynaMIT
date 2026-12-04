"""Check field-line flux and geometric convergence before a work solve.

Compare the historical interpolant and endpoint-only correction with
one variationally traced volume/endpoint chart. ODE and background-
derivative accuracies are refined separately. This is geometry evidence,
not acceptance of a magnetic steady state, trajectory or energy matrix.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from field_line_geometry import traced_tube_map
from grazing_geometry import grazing_endpoint_map
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian


def main():
    """Save immutable sampled geometry and refinement evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument(
        "--finite-circuits", type=Path, help="Report on the actual finite observing circuits."
    )
    parser.add_argument(
        "--coarser-geometry", type=Path, help="Compare the directly measured earlier chart."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite validation evidence.")
    started = perf_counter()
    geometry, field = load_tube_geometry(args.geometry), igrf_snapshot()
    methods = [("polynomial", tube_jacobian)]
    if args.coarser_geometry:
        coarse = load_tube_geometry(args.coarser_geometry)
        methods.append(("coarser", lambda g, labels: tube_jacobian(coarse[g["region"]], labels)))
    elif not args.finite_circuits:
        methods.append(("endpoint_constrained", grazing_endpoint_map(field, geometry)))
    for name, rtol, step in (
        ("traced", 2e-10, 2e-4),
        ("traced_tighter_ode", 2e-12, 2e-4),
        ("traced_tighter_derivative", 2e-12, 1e-4),
    ):
        methods.append((name, traced_tube_map(field, rtol=rtol, derivative_step=step)))
    records = []
    # The last cap sample is the most polar node of the order-14,
    # three-interval voltage rule. Interior-only checks missed the
    # cancellation in the earlier unprojected variational equation.
    sections = []
    if args.finite_circuits:
        observer = json.loads(args.finite_circuits.read_text())
        assert (
            observer["geometry_sha256"] == hashlib.sha256(args.geometry.read_bytes()).hexdigest()
        )
        for i, bundle in enumerate(observer["bundles"]):
            # Centre and both arc ends at three apex radii inside the
            # footprint. Trace both legs all the way to the ionosphere.
            u = bundle["apex"] + np.array([-0.5, 0, 0.5]) * bundle["du"]
            v = bundle["longitude"] + np.array([-0.5, 0, 0.5]) * bundle["span"]
            angles = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
            sections.append((f"finite_{i}", "closed", angles, v))
    else:
        sections = [
            (r, r, a, [0.7, 4.6])
            for r, a in (("closed", [0.025, 1.54]), ("cap", [0.005, 0.4, 1.5684541946495252]))
        ]
    for label, region, angles, longitude in sections:
        a, v, f = np.meshgrid(angles, longitude, [0.0, 0.5, 1.0], indexing="ij")
        labels = np.column_stack((a.ravel(), v.ravel(), f.ravel()))
        results = {}
        for name, mapping in methods:
            points, J = mapping(geometry[region], labels)
            B = field(points)[0]
            flux = np.einsum("plc,plc->pl", B, np.cross(J[:, 0], J[:, 1])).reshape(
                len(angles), len(longitude), 3, 2
            )
            # Compare the SAME oriented flux along each tube, not
            # unsigned total hemispheric currents which could cancel.
            reference = flux[:, :, :1, :1]
            relative = np.abs((flux - reference) / reference)
            results[name] = dict(points=points, jacobian=J, flux=flux)
            records.append(
                dict(
                    region=region,
                    section=label,
                    method=name,
                    labels=labels.tolist(),
                    points=points.tolist(),
                    jacobian=J.tolist(),
                    flux=flux.tolist(),
                    maximum_relative_flux_defect=float(relative.max()),
                    maximum_relative_current_per_field_drift=float(
                        abs(reference / flux - 1).max()
                    ),
                    elapsed_seconds=perf_counter() - started,
                )
            )
            print(label, name, "flux defect", relative.max(), flush=True)
        exact = results["traced_tighter_derivative"]
        for row in [r for r in records if r["section"] == label]:
            current = results[row["method"]]
            row["maximum_position_difference_reference_radii"] = float(
                np.linalg.norm(current["points"] - exact["points"], axis=-1).max()
            )
            J = current["jacobian"]
            row["maximum_surface_tangent_difference"] = float(
                np.linalg.norm(J[:, :2] - exact["jacobian"][:, :2], axis=-1).max()
            )
    paths = [
        Path(__file__),
        Path(__file__).with_name("field_line_geometry.py"),
        Path(__file__).with_name("grazing_geometry.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
        Path("scripts/tools/check_igrf_currents.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        args.geometry,
    ]
    paths.extend(p for p in (args.finite_circuits, args.coarser_geometry) if p is not None)
    report = dict(
        scope="Geometry only: test oriented magnetic flux and j_parallel/B along independently traced field lines. Not a re-solve or a bound on voltage/energy.",
        geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        full_model_accepted=False,
        options={k: str(v) for k, v in vars(args).items()},
        elapsed_seconds=perf_counter() - started,
        results=records,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
