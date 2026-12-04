"""Conditional boundary potential solves with fixed physical sources.

The two surface curl equations are independent at steady state when
the lower scalar-potential jump and upper scalar trace are used as
coordinates. These diagnostic solves do not change FAC or fit probes.
Source interpolation, work quadrature and trial size remain separate.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
    interpolate_upper_sources,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    lower_interface_traces,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian, upper_curl_free_current_array


def source_values(table, state, Q, start, *, lower):
    """Physical current and fixed lower-potential lifting fields."""
    if not lower and "curl_free_current" in table:
        n = table["points"] / OUTER
        raw = Q @ state[-Q.shape[1] :]
        width = table["upper_potential"].shape[-1]
        return -np.cross(n, table["curl_free_current"] @ raw) + 2 * table["upper_potential"][
            :, :3
        ] @ (raw[-2 * width : -width] - raw[-width:])
    current = table["sheet_current" if lower else "magnetic"] @ Q @ state[-Q.shape[1] :]
    potential = (
        table["footprint_potential"][:, 4:7] if lower else table["footprint_potential"][:, :3]
    )
    potential = potential @ state[start : -Q.shape[1]]
    if lower:
        n = table["points"] / INNER
        potential = np.cross(n, potential)
    return current + potential


def main():
    """Hold physical currents fixed while comparing potential spaces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--domain", choices=("lower", "upper"), required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--order", type=int, default=40)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--work-intervals", type=int)
    parser.add_argument("--closed-potentials", action="store_true")
    parser.add_argument("--lower-interface-order", type=int)
    parser.add_argument("--lower-intervals", type=int, nargs="+", default=[None])
    parser.add_argument("--longitude-degree", type=int, default=12)
    parser.add_argument(
        "--lifting-interpolation",
        choices=("gradient", "scalar"),
        default="gradient",
        help="Compare component interpolation with differentiation of the scalar potential jump.",
    )
    parser.add_argument("--shared-footprints", action="store_true")
    parser.add_argument("--logarithmic", action="store_true")
    parser.add_argument("--pole-vanishing-lifting", action="store_true")
    parser.add_argument(
        "--refine-work",
        action="store_true",
        help="Integrate analytic test fields and the prepared source interpolant on a finer rule; independently check interpolation at direct probes.",
    )
    parser.add_argument("--boundary-current-maps", type=Path)
    parser.add_argument(
        "--lower-maps",
        type=Path,
        help="Use this complete direct lower work rule, without source interpolation.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed control.")
    if any(n is not None for n in args.lower_intervals) and (
        args.domain != "lower" or args.lower_interface_order is None
    ):
        parser.error("Local intervals require a lower-interface potential space.")
    if args.work_intervals is not None and (args.domain != "lower" or not args.refine_work):
        parser.error("Knot-split work is a lower-boundary refined-work control.")
    if args.lifting_interpolation != "gradient" and (
        args.domain != "lower" or not args.refine_work
    ):
        parser.error("Scalar lifting interpolation requires a lower refined-work control.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    paths = [
        Path(__file__),
        args.history,
        previous / "matched-mu16-lower12.maps.npz",
        previous / "boundary-probes.maps.npz",
        root / "upper-q24-budget.npz",
        root.parent / "igrf_trace_audit_2026-10-13/geometry.npz",
    ]
    implementation_paths = [
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_regular_cap.py"),
    ]
    h = dict(np.load(args.history))
    state, Q = h["state"][0].copy(), h["coordinates"]
    start = int(h["upper_interface_start"])
    stop = start + h["upper_interface_coefficients"].shape[1]
    if args.pole_vanishing_lifting:
        width = 2 * int(h["longitude_degree"]) + 1
        shape = (2, int(h["radial_degree"]) + 1, width)
        cap = slice(stop, stop + np.prod(shape))
        state[cap] = cap_residue_lifting(state[cap].reshape(shape)).ravel()
    geometry = {}
    with np.load(paths[-1]) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            geometry[region]["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=geometry[region]["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
    lower = args.domain == "lower"
    if lower:
        if args.lower_maps is not None:
            paths.append(args.lower_maps)
            source = dict(np.load(args.lower_maps))
        else:
            with np.load(paths[2]) as data:
                source = {
                    k.removeprefix("inner_"): data[k] for k in data.files if k.startswith("inner_")
                }
    else:
        if args.boundary_current_maps is not None:
            paths.append(args.boundary_current_maps)
        source = dict(
            np.load(paths[4] if args.boundary_current_maps is None else args.boundary_current_maps)
        )
    work = (
        dict(source)
        if lower and args.lower_maps is not None and not args.refine_work
        else chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=args.order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=args.work_intervals,
        )
    )
    values = source_values(source, state, Q, stop, lower=lower)

    def jacobian(table):
        jac = np.empty((len(table["points"]), 3, 3))
        for region in ("closed", "cap"):
            selected = table["region"] == int(region == "cap")
            _, J = tube_jacobian(geometry[region], table["labels"][selected])
            jac[selected] = J[np.arange(len(J)), :, table["leg"][selected]]
        return jac

    if lower:
        if args.lower_maps is not None and not args.refine_work:
            fixed = values
        else:
            # Interpolate physical source fields, then take n cross
            # at the target. Geometry is not part of the interpolant.
            current = source["sheet_current"] @ Q @ state[-Q.shape[1] :]
            gradient = source["footprint_potential"][:, 4:7] @ state[stop : -Q.shape[1]]
            scalar = source["footprint_potential"][:, 3] @ state[stop : -Q.shape[1]]
            work_gradient = (
                interpolate_lower_potential_gradient(scalar, source, work, jacobian(work))
                if args.lifting_interpolation != "gradient"
                else interpolate_lower_sources(gradient, source, work)
            )
            fixed = interpolate_lower_sources(current, source, work) + np.cross(
                work["points"] / INNER, work_gradient
            )
        if args.closed_potentials:
            count = (int(h["radial_degree"]) + 1) * (2 * int(h["longitude_degree"]) + 1)
            if args.lower_maps is None or args.refine_work:
                work["sheet_current"] = interpolate_lower_sources(
                    source["sheet_current"][..., :count], source, work
                )
    else:
        mu = np.sin(work["labels"][: args.order * args.longitudes : args.longitudes, 0])
        nq, nv = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
        # Work uses tangential source fields; do not interpolate their
        # logarithmic normal component into a tangential load.
        ns = source["points"] / OUTER
        values -= ns * np.einsum("pc,pc->p", ns, values)[:, None]
        fixed = interpolate_upper_sources(
            values.reshape(2, nq, nv, 3), mu, args.longitudes
        ).reshape(-1, 3)
    field = igrf_snapshot()
    _, fixed_E, drive = boundary_electric(
        field, work["points"], fixed[..., None], sheet_current=fixed[..., None] if lower else None
    )
    fixed_E = fixed_E[..., 0] + drive
    probes = []
    with np.load(paths[3]) as data:
        for region, leg in (("cap", 0), ("closed", 0), ("closed", 1)) if lower else (("cap", 0),):
            prefix = f"{region}_{leg}_{int(lower)}_0.0002_"
            table = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
            table["footprint_potential"] = table["footprint"]
            table["leg"] = np.full(len(table["points"]), leg)
            table["region"] = np.full(len(table["points"]), int(region == "cap"))
            probes.append((region, leg, table))
    if not lower:
        for leg, name in (
            (0, "igrf-upper-direct-0-0.015.npz"),
            (1, "igrf-upper-direct-1-0.08.npz"),
            (0, "igrf-upper-direct-0-0.8.npz"),
        ):
            paths.append(root / name)
            table = dict(np.load(root / name))
            table["footprint_potential"] = table["footprint"]
            table["leg"] = np.full(len(table["points"]), leg)
            probes.append(("cap", leg, table))
        for index, (_, _, table) in enumerate(probes):
            if args.boundary_current_maps is not None:
                checkpoint = root / f"boundary-current-probe-{index}.npz"
                if checkpoint.exists():
                    with np.load(checkpoint) as stored:
                        np.testing.assert_allclose(
                            stored["points"],
                            table["points"],
                            rtol=0,
                            atol=32 * np.finfo(float).eps * INNER,
                        )
                        table["curl_free_current"] = stored["curl_free_current"]
                else:
                    table["curl_free_current"] = upper_curl_free_current_array(
                        geometry, table, order=24, radial_degree=3, longitude_degree=12
                    )
                    np.savez_compressed(checkpoint, **table)
                paths.append(checkpoint)
            width = table["upper_potential"].shape[-1]
            table["magnetic"] = table["magnetic"].copy()
            table["magnetic"][..., -2 * width : -width] += table["upper_potential"][:, :3]
            table["magnetic"][..., -width:] -= table["upper_potential"][:, :3]
    results = []
    saved = {}
    for degree, intervals in product(args.degrees, args.lower_intervals):

        def potentials(table, degree=degree, intervals=intervals):
            x = table["points"]
            if lower:
                _, n, _, G = spherical_arrays(x, SHBasis(degree, degree, legendre_method="scipy"))
                fields = np.cross(n, G.transpose(2, 0, 1)).transpose(1, 2, 0)
                if args.lower_interface_order is not None:
                    jac = jacobian(table)
                    _, gradient = lower_interface_traces(
                        table["labels"],
                        table["region"],
                        table["leg"],
                        jac,
                        radial_degree=args.lower_interface_order,
                        longitude_degree=args.longitude_degree,
                        logarithmic=args.logarithmic,
                        shared_footprints=args.shared_footprints,
                        radial_intervals=intervals,
                    )
                    fields = np.concatenate(
                        (fields, np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)),
                        axis=-1,
                    )
                if args.closed_potentials:
                    fields = np.concatenate(
                        (
                            fields,
                            np.cross(
                                n, table["sheet_current"][..., :count].transpose(2, 0, 1)
                            ).transpose(1, 2, 0),
                        ),
                        axis=-1,
                    )
                return fields
            _, J = tube_jacobian(geometry["cap"], table["labels"])
            return enriched_potential_traces(
                x,
                table["labels"],
                table["leg"],
                J[np.arange(len(J)), :, table["leg"]],
                SHBasis(16, 16, legendre_method="scipy"),
                interface_order=degree,
                longitude_degree=args.longitude_degree,
            )[1]

        magnetic = potentials(work)
        n = work["points"] / np.linalg.norm(work["points"], axis=-1)[:, None]
        g = magnetic if lower else -np.cross(n, magnetic.transpose(2, 0, 1)).transpose(1, 2, 0)
        # Only R is needed, not an explicit quadrature-size Q array.
        # Normalize the physical fields before forming work; forming
        # a raw Gram matrix first would square coordinate conditioning.
        R = np.linalg.qr(
            (g * np.sqrt(work["weights"])[:, None, None]).reshape(-1, g.shape[-1]), mode="r"
        )
        S = solve_triangular(R, np.eye(len(R)))
        magnetic = magnetic @ S
        g, E, _ = boundary_electric(
            field, work["points"], magnetic, sheet_current=magnetic if lower else None
        )
        D = np.einsum("pci,pcj,p->ij", g, E, work["weights"], optimize=True)
        f = np.einsum("pci,pc,p->i", g, fixed_E, work["weights"], optimize=True)
        normalized = np.linalg.solve(D, -f)
        coefficients = S @ normalized
        saved[f"degree{degree}_intervals{intervals}"] = coefficients
        row = dict(
            degree=degree,
            intervals=intervals,
            longitude_degree=args.longitude_degree,
            size=len(coefficients),
            gradient_coordinate_condition=float(np.linalg.cond(R)),
            minimum_symmetric_work_eigenvalue=float(np.linalg.eigvalsh((D + D.T) / 2)[0]),
            weak_relative_residual=float(np.linalg.norm(D @ normalized + f) / np.linalg.norm(f)),
            checks=[],
        )
        for region, leg, table in probes:
            fixed = source_values(table, state, Q, stop, lower=lower)
            total = potentials(table) @ coefficients + fixed
            _, E, d = boundary_electric(
                field,
                table["points"],
                total[..., None],
                sheet_current=total[..., None] if lower else None,
            )
            E = E[..., 0] + d
            _, J = tube_jacobian(geometry[region], table["labels"][:1])
            ja, jv = J[0, :2, leg]
            n = table["points"][0] / np.linalg.norm(table["points"][0])
            step = table["labels"][0, 0] - table["labels"][2, 0]
            derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], E[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            curl = float((jv @ derivative[0] - ja @ derivative[1]) / (n @ np.cross(ja, jv)))
            check = dict(
                region=region, leg=leg, labels=table["labels"][0].tolist(), steady_curl=curl
            )
            if lower and args.refine_work:
                Ki = evaluate_lower_source_interpolant(
                    current, source, table["labels"], table["region"], table["leg"]
                )
                Gi = (
                    interpolate_lower_potential_gradient(scalar, source, table, jacobian(table))
                    if args.lifting_interpolation != "gradient"
                    else evaluate_lower_source_interpolant(
                        gradient, source, table["labels"], table["region"], table["leg"]
                    )
                )
                source_error = Ki + np.cross(table["points"] / INNER, Gi) - fixed
                _, Ee, _ = boundary_electric(
                    field,
                    table["points"],
                    source_error[..., None],
                    sheet_current=source_error[..., None],
                )
                derivative = np.einsum(
                    "s,asc->ac", [1, -8, 8, -1], Ee[1:, :, 0].reshape(2, 4, 3)
                ) / (12 * step)
                error_curl = float(
                    (jv @ derivative[0] - ja @ derivative[1]) / (n @ np.cross(ja, jv))
                )
                check.update(
                    source_interpolation_curl_error=error_curl,
                    interpolated_source_steady_curl=curl + error_curl,
                )
            row["checks"].append(check)
        results.append(row)
        print(row, flush=True)
        args.output.write_text(
            json.dumps(
                dict(
                    scope=__doc__,
                    domain=args.domain,
                    full_model_accepted=False,
                    source_interpolation=args.refine_work
                    or not (lower and args.lower_maps is not None),
                    closed_potentials=args.closed_potentials,
                    lower_interface_order=args.lower_interface_order,
                    shared_footprints=args.shared_footprints,
                    logarithmic=args.logarithmic,
                    lifting_interpolation=args.lifting_interpolation,
                    pole_vanishing_lifting=args.pole_vanishing_lifting,
                    work_nodes=len(work["points"]),
                    work_order=args.order,
                    work_intervals=args.work_intervals,
                    results=results,
                    provenance={
                        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in paths + implementation_paths
                    },
                ),
                indent=2,
            )
            + "\n"
        )
        np.savez_compressed(args.output.with_suffix(".npz"), **saved)


if __name__ == "__main__":
    main()
