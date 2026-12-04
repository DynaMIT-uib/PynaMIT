"""Validate steady voltage/current closure on the saved IGRF geometry.

Reuse the existing field-line voltage solver, not the magnetic trial or
its work matrix. The benchmark keeps the original loads and forcing.
The manufactured case instead declares BOTH boundary drives from an
analytic magnetic field and a specified field-line voltage. It tests
the same operators, not the physical adequacy of the benchmark drive.

Voltage construction enforces surface Faraday and endpoint voltages;
those are NOT counted as independent successes. Test current continuity
with finite flux-tube patches and local derivatives, and compare the
benchmark with independently saved magnetic-solve fields. This remains
a steady control, not a dynamic or magnetic-energy acceptance test.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf import steady_voltage as voltage
from field_line_geometry import endpoint_labels, traced_tube_map
from grazing_geometry import grazing_endpoint_map
from scipy.linalg import cho_factor, lu_factor, lu_solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian


def read_reference(path, geometry_sha256, *, geometry_evaluation="polynomial"):
    """Verify saved benchmark coefficients and their exact scalar basis.

    Array shape alone does not identify the cap basis. Historical
    coefficients must use their preserved evaluator, not today's one.
    Match the source's repository-relative role so moving an archive
    does not itself change the mathematical identity.
    """
    report = json.loads(path.read_text())
    arrays = path.with_suffix(".npz")
    basis = Path(voltage.potential_traces.__code__.co_filename)
    signatures = [
        value
        for source, value in report["provenance"].items()
        if Path(source).parts[-3:] == ("experiments", "igrf", "steady_voltage.py")
    ]
    if signatures != [hashlib.sha256(basis.read_bytes()).hexdigest()]:
        raise ValueError(
            "Saved voltage basis differs from this evaluator; use its preserved source or re-solve."
        )
    if (
        report["geometry_sha256"] != geometry_sha256
        or report["options"]["case"] != "benchmark"
        or report["options"]["geometry_evaluation"] != geometry_evaluation
        or hashlib.sha256(arrays.read_bytes()).hexdigest() != report["sha256"]
    ):
        raise ValueError("Use verified benchmark coefficients on the declared reference geometry.")
    with np.load(arrays) as z:
        return dict(space=report["space"], state=z["state"])


def endpoint_table(geometry, region, leg, labels, *, endpoint_map=tube_jacobian):
    """One physical endpoint chart and its surface tangents."""
    points, jacobian = endpoint_map(geometry[region], labels)
    return dict(
        points=points[:, leg],
        labels=labels,
        region=np.full(len(labels), region == "cap", dtype=int),
        leg=np.full(len(labels), leg),
        surface_jacobian=jacobian[:, :2, leg],
    )


def manufactured_fields(field, table, geometry, *, lower, endpoint_map=tube_jacobian):
    """Prescribe nonzero FAC and voltage independently of coefficients.

    For each external IGRF degree, curl(x cross B_n/n)=B_n and its
    divergence and radial component vanish. Add a uniform potential
    field, continued unchanged into the lower ball. Hence j=1e-4 B0,
    and K=n cross b_current at the ionosphere, in audit units (mu0=1).

    Set Phi=1e-5 eta cos(2v), eta=INNER/apex_radius. It has a
    common value and derivative at the connectivity junction and is
    regular at the closed equator and cap poles. Its nonzero equatorial
    voltage exercises the grazing geometry, not just vanishing data.
    Its boundary gradient
    uses the two-dimensional metric, independently of electric_modes'
    augmented three-dimensional solve. Field-line constancy is with
    respect to the saved traced geometry; geometry error remains visible
    in the exact-current weak tests and finite-patch balances.
    """
    a, v = table["labels"][:, :2].T
    cap = table["region"] == 1
    u = INNER + (OUTER - INNER) * np.sin(a) ** 2
    eta = np.where(cap, INNER / OUTER * np.cos(a) ** 2, INNER / u)
    eta_a = np.where(
        cap, -INNER / OUTER * np.sin(2 * a), -INNER * (OUTER - INNER) * np.sin(2 * a) / u**2
    )
    phi = 1e-5 * eta * np.cos(2 * v)
    covector = 1e-5 * np.column_stack((eta_a * np.cos(2 * v), -2 * eta * np.sin(2 * v)))
    tangents = table.get("surface_jacobian")
    if tangents is None:
        tangents = np.empty((len(a), 2, 3))
        for region in ("closed", "cap"):
            rows = table["region"] == int(region == "cap")
            if np.any(rows):
                _, J = endpoint_map(geometry[region], table["labels"][rows])
                tangents[rows] = J[np.arange(len(J)), :2, table["leg"][rows]]
    metric = tangents @ tangents.transpose(0, 2, 1)
    E = -np.einsum("pac,pa->pc", tangents, np.linalg.solve(metric, covector[..., None])[..., 0])
    points = table["points"]
    n = points / np.linalg.norm(points, axis=1)[:, None]
    B0, current_fields, _ = field(points)
    E -= n * (np.einsum("pc,pc->p", B0, E) / np.einsum("pc,pc->p", B0, n))[:, None]
    current_magnetic = 1e-4 * current_fields[..., 0]
    magnetic = current_magnetic + np.array([2e-5, -1e-5, 3e-5])
    current = np.cross(n, current_magnetic) if lower else -np.cross(n, magnetic)
    return phi, E, current, magnetic


def manufactured_drive(field, table, geometry, *, lower, endpoint_map=tube_jacobian):
    """Prescribe exact E minus the load of the exact current."""
    _, E, current, magnetic = manufactured_fields(
        field, table, geometry, lower=lower, endpoint_map=endpoint_map
    )
    homogeneous = boundary_electric(
        field,
        table["points"],
        magnetic[..., None],
        sheet_current=current[..., None] if lower else None,
    )[1][..., 0]
    return E - homogeneous


def solved_fields(
    field, geometry, state, table, space, *, lower, drive, endpoint_map=tube_jacobian
):
    """Evaluate total E and the current required by the load."""
    E = voltage.electric_modes(field, table, geometry, **space, endpoint_map=endpoint_map) @ state
    homogeneous = E - drive(field, table, geometry, lower=lower)
    current = voltage.boundary_current(field, table["points"], homogeneous[..., None], lower=lower)
    return E, current[..., 0]


def current_patch_checks(
    field, geometry, state, space, *, order, drive, endpoint_map=tube_jacobian
):
    """Conserve current through finite tubes without dividing by B_r.

    Sum outward sheet-current flux on the two ionospheric patches of
    a closed tube, or lower K plus upper g for a cap tube. Positive
    surface measures require each chart's orientation. These patches
    avoid interfaces; the separate junction check includes all regions.
    No finite differencing or projected FAC supplies this comparison.
    """
    z, w = roots_legendre(order)
    rows = []
    for region, bounds in (
        ("closed", (0.0125, 0.05)),
        ("closed", (0.3, 0.5)),
        ("closed", (1.50, 1.54)),
        ("cap", (0.02, 0.06)),
        ("cap", (0.35, 0.5)),
    ):
        for longitude in (0.7, 2.7):
            alo, ahi = bounds
            vlo, vhi = longitude - 0.15, longitude + 0.15
            # Split perimeter integration at the same spline knots.
            intervals = space.get("intervals", 1)
            knots = np.arange(1, intervals) / intervals
            knots = (
                np.arccos(1 - knots)
                if region == "cap"
                else np.arcsin(knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2)))
            )
            edges = np.r_[alo, knots[(knots > alo) & (knots < ahi)], ahi]
            midpoint, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges) / 2
            a = (midpoint[:, None] + width[:, None] * z).ravel()
            wa = (width[:, None] * w).ravel()
            v, wv = (vlo + vhi + (vhi - vlo) * z) / 2, w * (vhi - vlo) / 2
            path = np.concatenate(
                (
                    np.column_stack((a, np.full_like(a, vlo))),
                    np.column_stack((np.full_like(v, ahi), v)),
                    np.column_stack((a, np.full_like(a, vhi))),
                    np.column_stack((np.full_like(v, alo), v)),
                )
            )
            da = np.r_[wa, np.zeros_like(wv), -wa, np.zeros_like(wv)]
            dv = np.r_[np.zeros_like(wa), wv, np.zeros_like(wa), -wv]
            for cap_leg in (0,) if region == "closed" else (0, 1):
                fluxes, scales = [], []
                for leg, lower in (
                    ((0, True), (1, True))
                    if region == "closed"
                    else ((cap_leg, False), (cap_leg, True))
                ):
                    table = endpoint_table(
                        geometry,
                        region,
                        leg,
                        np.column_stack((path, np.full(len(path), lower))),
                        endpoint_map=endpoint_map,
                    )
                    _, current = solved_fields(
                        field,
                        geometry,
                        state,
                        table,
                        space,
                        lower=lower,
                        drive=drive,
                        endpoint_map=endpoint_map,
                    )
                    n = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
                    ja, jv = table["surface_jacobian"].transpose(1, 0, 2)
                    orientation = np.sign(np.einsum("pc,pc->p", n, np.cross(ja, jv)))
                    dl = ja * da[:, None] + jv * dv[:, None]
                    pairing = orientation * np.einsum("pc,pc->p", current, np.cross(dl, n))
                    fluxes.append(float(pairing.sum()))
                    scales.append(
                        float(np.sum(np.linalg.norm(current, axis=1) * np.linalg.norm(dl, axis=1)))
                    )
                scale = sum(scales)
                rows.append(
                    dict(
                        region=region,
                        leg=cap_leg,
                        angle_bounds=list(bounds),
                        longitude=longitude,
                        order=order,
                        endpoint_outflows=fluxes,
                        current_defect=sum(fluxes),
                        normalized_current_defect=abs(sum(fluxes)) / scale if scale else None,
                    )
                )
    return rows


def main():
    """Save one independent solve and its current checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument(
        "--geometry-evaluation",
        choices=("polynomial", "constrained", "traced"),
        required=True,
        help="Explicit geometry control: polynomial and endpoint-constrained maps are approximate; direct tracing is slower.",
    )
    parser.add_argument("--case", choices=("benchmark", "manufactured"), required=True)
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--magnetic-checks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite validation evidence.")
    if (
        min(args.intervals, args.order) < 1
        or args.longitude_degree < 2
        or args.longitudes <= 2 * args.longitude_degree
    ):
        parser.error("Use positive intervals/order, longitude degree >=2 and enough longitudes.")
    if args.magnetic_checks is not None and args.case != "benchmark":
        parser.error("The manufactured forcing is not the benchmark forcing.")
    if args.magnetic_checks is not None:
        checks = json.loads(args.magnetic_checks.read_text())
        magnetic_path = Path(checks["options"]["steady"])
        magnetic_report = json.loads(magnetic_path.with_suffix(".json").read_text())
        geometry_digest = hashlib.sha256(args.geometry.read_bytes()).hexdigest()
        with magnetic_path.open("rb") as stream:
            magnetic_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            magnetic_digest != checks["steady_sha256"]
            or magnetic_digest != magnetic_report["sha256"]
            or geometry_digest != magnetic_report["provenance"][magnetic_report["geometry"]]
        ):
            parser.error("Supply unchanged magnetic evidence on the same geometry.")
    started = perf_counter()
    geometry, field = load_tube_geometry(args.geometry), igrf_snapshot()
    if args.geometry_evaluation == "traced":
        endpoint_map = traced_tube_map(field)
    elif args.geometry_evaluation == "constrained":
        endpoint_map = grazing_endpoint_map(field, geometry)
    else:
        endpoint_map = tube_jacobian
    space = dict(intervals=args.intervals, longitude_degree=args.longitude_degree, radial_degree=5)
    drive = (
        partial(manufactured_drive, endpoint_map=endpoint_map)
        if args.case == "manufactured"
        else voltage.benchmark_drive
    )
    A, rhs = voltage.assemble(
        field,
        geometry,
        **space,
        order=args.order,
        longitudes=args.longitudes,
        drive=drive,
        endpoint_map=endpoint_map,
    )
    scale = np.sqrt(np.diag(A))
    scaled = A / scale[:, None] / scale[None]
    cho_factor((scaled + scaled.T) / 2)  # Verify, never repair, the dissipative form.
    state = lu_solve(lu_factor(scaled), rhs / scale) / scale
    np.savez_compressed(args.output.with_suffix(".npz"), A=A, rhs=rhs, state=state)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        space=space,
        voltage_representation="cap-angle splines with zero grazing slope; no Fourier-order vanishing rule",
        geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        coordinates=len(state),
        relative_algebraic_residual=float(np.linalg.norm(A @ state - rhs) / np.linalg.norm(rhs)),
        current_continuity=[
            r
            for step in (2e-4, 1e-4)
            for r in voltage.current_continuity_checks(
                field, geometry, state, **space, step=step, drive=drive, endpoint_map=endpoint_map
            )
        ],
        junction_currents=voltage.junction_current_checks(
            field, geometry, state, **space, drive=drive, endpoint_map=endpoint_map
        ),
        current_patches=[
            r
            for order in (12, 24)
            for r in current_patch_checks(
                field, geometry, state, space, order=order, drive=drive, endpoint_map=endpoint_map
            )
        ],
        probes=[],
    )
    for region in ("closed", "cap"):
        for lower in (True,) if region == "closed" else (False, True):
            angles = (
                [0.025, 0.2, 0.7, 1.3, 1.54] if region == "closed" else [0.005, 0.05, 0.4, 1.2]
            )
            a, v = np.meshgrid(angles, [0.7, 2.7, 4.6], indexing="ij")
            labels = np.column_stack((a.ravel(), v.ravel(), np.full(a.size, lower)))
            for leg in (0, 1):
                table = endpoint_table(geometry, region, leg, labels, endpoint_map=endpoint_map)
                E, current = solved_fields(
                    field,
                    geometry,
                    state,
                    table,
                    space,
                    lower=lower,
                    drive=drive,
                    endpoint_map=endpoint_map,
                )
                exact = (
                    manufactured_fields(
                        field, table, geometry, lower=lower, endpoint_map=endpoint_map
                    )
                    if args.case == "manufactured"
                    else None
                )
                for i in range(len(labels)):
                    row = dict(
                        region=region,
                        lower=lower,
                        leg=leg,
                        angle=float(labels[i, 0]),
                        longitude=float(labels[i, 1]),
                        electric=E[i].tolist(),
                        current=current[i].tolist(),
                    )
                    if exact is not None:
                        row.update(
                            relative_electric_error=float(
                                np.linalg.norm(E[i] - exact[1][i]) / np.linalg.norm(exact[1][i])
                            ),
                            relative_current_error=float(
                                np.linalg.norm(current[i] - exact[2][i])
                                / np.linalg.norm(exact[2][i])
                            ),
                        )
                    report["probes"].append(row)
    paths = [
        Path(__file__),
        Path(voltage.__file__),
        Path(__file__).with_name("grazing_geometry.py"),
        Path(__file__).with_name("field_line_geometry.py"),
        args.geometry,
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
    ]
    if args.magnetic_checks is not None:
        checks = json.loads(args.magnetic_checks.read_text())
        report["magnetic_steady_sha256"] = checks["steady_sha256"]
        report["magnetic_comparison_coordinates"] = (
            "Endpoint labels inverted to match the saved magnetic physical points."
        )
        report["magnetic_comparisons"] = []
        seen = set()
        for row in checks["results"]:
            if row.get("kind") != "boundary":
                continue
            key = tuple(row[k] for k in ("region", "leg", "lower", "angle", "longitude"))
            if key in seen:
                continue
            seen.add(key)
            original_labels = np.array([row["angle"], row["longitude"], float(row["lower"])])
            original_point = tube_jacobian(geometry[row["region"]], original_labels[None])[0][
                0, row["leg"]
            ]
            matched_labels, position_error = endpoint_labels(
                endpoint_map, geometry[row["region"]], original_point, row["leg"], original_labels
            )
            table = endpoint_table(
                geometry,
                row["region"],
                row["leg"],
                matched_labels[None],
                endpoint_map=endpoint_map,
            )
            E = (
                voltage.electric_modes(field, table, geometry, **space, endpoint_map=endpoint_map)
                @ state
            )[0]
            reference = np.asarray(row["electric"])
            report["magnetic_comparisons"].append(
                dict(
                    region=row["region"],
                    leg=row["leg"],
                    lower=row["lower"],
                    angle=row["angle"],
                    longitude=row["longitude"],
                    voltage_labels=matched_labels.tolist(),
                    electric=E.tolist(),
                    magnetic_reference_electric=reference.tolist(),
                    relative_electric_difference=float(
                        np.linalg.norm(E - reference) / np.linalg.norm(reference)
                    ),
                    position_difference_m=float(position_error * REFERENCE_RADIUS_M),
                )
            )
        paths += [args.magnetic_checks, magnetic_path.with_suffix(".json")]
    report.update(
        elapsed_seconds=perf_counter() - started,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output, "seconds", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
