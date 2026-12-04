"""Locate the lower steady closure defect away from the solve nodes.

Differentiate the reconstructed electric field, not the weak matrix.
The prepared source interpolant is held fixed, so this diagnoses the
potential space, not the accuracy of the underlying Green integration.
Uniform chart rings are sampling sets, not physical area averages.
No dynamic or full-model acceptance follows from this conditional test.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
)
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_interface_potential import lower_interface_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Compare conditional potentials on identical off-grid rings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solves", type=Path, nargs="+", required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument(
        "--angles", type=float, nargs="+", default=[0.04, 0.1, 0.25, 0.45, 0.7, 1, 1.3, 1.5]
    )
    parser.add_argument("--longitudes", type=int, default=64)
    parser.add_argument("--step", type=float, default=2e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed control.")
    h, source, geometry = [dict(np.load(p)) for p in (args.history, args.source, args.geometry)]
    state, Q = h["state"][0], h["coordinates"]
    start = int(h["upper_interface_start"]) + h["upper_interface_coefficients"].shape[1]
    lifting = np.tile(state[start : -Q.shape[1], None], (1, 2))
    shape = (2, int(h["radial_degree"]) + 1, 2 * int(h["longitude_degree"]) + 1)
    cap_count = np.prod(shape)
    lifting[:cap_count, 1] = cap_residue_lifting(lifting[:cap_count, 1].reshape(shape)).ravel()
    values = np.concatenate(
        (
            (source["sheet_current"] @ Q @ state[-Q.shape[1] :])[..., None],
            source["footprint_potential"][:, 4:7] @ lifting,
        ),
        axis=-1,
    )
    scalar = source["footprint_potential"][:, 3] @ lifting
    cases = []
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.history, args.source, args.geometry)
    }
    for path in args.solves:
        report = json.loads(path.read_text())
        if report["domain"] != "lower" or report["closed_potentials"]:
            parser.error("This control requires lower SH plus regional potentials.")
        solve_sources = {Path(p).resolve(): digest for p, digest in report["provenance"].items()}
        for p in (args.history, args.source, args.geometry):
            if solve_sources[p.resolve()] != provenance[str(p)]:
                parser.error("Conditional solve and probe sources differ.")
        with np.load(path.with_suffix(".npz")) as saved:
            for row in report["results"]:
                key = f"degree{row['degree']}_intervals{row['intervals']}"
                cases.append(
                    (
                        str(path),
                        report,
                        row,
                        saved[key],
                        SHBasis(row["degree"], row["degree"], legendre_method="scipy"),
                    )
                )
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance[str(path.with_suffix(".npz"))] = hashlib.sha256(
            path.with_suffix(".npz").read_bytes()
        ).hexdigest()
    field = igrf_snapshot()
    longitude = (np.arange(args.longitudes) + 0.37) * 2 * np.pi / args.longitudes
    offsets = np.vstack(
        (np.zeros(3), [k * args.step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    curls, source_curls, normal_currents, rows = [], [], [], []
    for region in (0, 1):
        name = "cap" if region else "closed"
        chart = dict(
            region=name,
            **{k: geometry[f"{name}_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
        for leg in (0, 1):
            for angle in args.angles:
                labels = np.column_stack(
                    (np.full(args.longitudes, angle), longitude, np.ones(args.longitudes))
                )
                labels = (labels[:, None] + offsets).reshape(-1, 3)
                points, jac = tube_jacobian(chart, labels)
                points, jac = points[:, leg], jac[:, :, leg]
                n = points / INNER
                regions, legs = np.full(len(points), region), np.full(len(points), leg)
                prepared = evaluate_lower_source_interpolant(values, source, labels, regions, legs)
                scalar_gradient = interpolate_lower_potential_gradient(
                    scalar,
                    source,
                    dict(points=points, labels=labels, region=regions, leg=legs),
                    jac,
                )
                fixed_electric = {}
                for pole in (False, True):
                    for method, gradient in (
                        ("gradient", prepared[..., 1 + int(pole)]),
                        ("scalar", scalar_gradient[..., int(pole)]),
                    ):
                        fixed = prepared[..., 0] + np.cross(n, gradient)
                        _, E, _ = boundary_electric(
                            field, points, fixed[..., None], sheet_current=fixed[..., None]
                        )
                        fixed_electric[pole, method] = E[..., 0]

                def curl(electric, jac=jac, n=n):
                    stencil = electric.reshape(args.longitudes, 9, 3)
                    derivative = np.einsum(
                        "s,qasc->qac", [1, -8, 8, -1], stencil[:, 1:].reshape(-1, 2, 4, 3)
                    ) / (12 * args.step)
                    ja, jv = jac[::9, 0], jac[::9, 1]
                    return (
                        np.einsum("qc,qc->q", jv, derivative[:, 0])
                        - np.einsum("qc,qc->q", ja, derivative[:, 1])
                    ) / np.einsum("qc,qc->q", n[::9], np.cross(ja, jv))

                source_curls.append(
                    np.stack(
                        [
                            curl(
                                fixed_electric[
                                    report.get("pole_vanishing_lifting", False),
                                    report.get("lifting_interpolation", "gradient"),
                                ]
                            )
                            for _, report, _, _, _ in cases
                        ]
                    )
                )
                normal_currents.append(np.einsum("pc,pc->p", n, fixed).reshape(-1, 9)[:, 0])
                case_curls = []
                for _, report, row, coefficients, basis in cases:
                    fixed_E = fixed_electric[
                        report.get("pole_vanishing_lifting", False),
                        report.get("lifting_interpolation", "gradient"),
                    ]
                    G = spherical_arrays(points, basis)[3]
                    smooth_count = basis.coefficient_count
                    free = np.cross(n, G @ coefficients[:smooth_count])
                    if report["lower_interface_order"] is not None:
                        _, G = lower_interface_traces(
                            labels,
                            regions,
                            legs,
                            jac,
                            radial_degree=report["lower_interface_order"],
                            longitude_degree=row["longitude_degree"],
                            radial_intervals=row["intervals"],
                            logarithmic=report["logarithmic"],
                            shared_footprints=report["shared_footprints"],
                        )
                        free += np.cross(n, G @ coefficients[smooth_count:])
                    _, E, _ = boundary_electric(
                        field, points, free[..., None], sheet_current=free[..., None]
                    )
                    case_curls.append(curl(fixed_E + E[..., 0]))
                curls.append(np.stack(case_curls))
                rows.append(
                    dict(
                        region=name,
                        leg=leg,
                        angle=angle,
                        source_curl_rms=np.sqrt(np.mean(source_curls[-1] ** 2, axis=-1)).tolist(),
                        interpolated_gradient_curl_rms={
                            name: float(np.sqrt(np.mean(curl(prepared[..., i + 1]) ** 2)))
                            for i, name in enumerate(("original", "pole_vanishing"))
                        },
                        scalar_gradient_curl_rms={
                            name: float(np.sqrt(np.mean(curl(scalar_gradient[..., i]) ** 2)))
                            for i, name in enumerate(("original", "pole_vanishing"))
                        },
                        source_normal_current_rms=float(
                            np.sqrt(np.mean(normal_currents[-1] ** 2))
                        ),
                        curl_rms=[float(np.sqrt(np.mean(c**2))) for c in case_curls],
                        curl_max=[float(np.max(abs(c))) for c in case_curls],
                    )
                )
                print(rows[-1], flush=True)
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in (
        "check_igrf_interface_potential.py",
        "check_igrf_boundary_work.py",
        "check_igrf_source_solve.py",
    ):
        p = Path("scripts/tools") / name
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                step=args.step,
                longitudes=args.longitudes,
                cases=[
                    dict(
                        solve=path,
                        lifting_interpolation=report.get("lifting_interpolation", "gradient"),
                        pole_vanishing_lifting=report.get("pole_vanishing_lifting", False),
                        **row,
                    )
                    for path, report, row, _, _ in cases
                ],
                rows=rows,
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        curls=np.stack(curls),
        source_curls=np.stack(source_curls),
        source_normal_currents=np.stack(normal_currents),
        longitude=longitude,
    )


if __name__ == "__main__":
    main()
