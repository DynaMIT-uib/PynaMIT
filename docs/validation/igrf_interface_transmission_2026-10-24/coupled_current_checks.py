"""Independent physical paths for one cached boundary state.

Evaluate both boundary laws from the saved source and free scalars,
using the streaming field evaluator on new physical points. Compare
surface circulation, transported current flux and closed/cap ribbons.
No current-work row, fitted voltage or time difference supplies a check.
These are steady boundary checks, not volume-energy/dynamic acceptance.
Conditional scalar-only controls retain their limited scope in the
report; they must not be mistaken for a coupled equilibrium.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import CHARTS, UNIT, hodge_fields, meridian, splines
from current_basis import CurrentBasis
from kompe.constants import MU0
from lower_surface_checks import path_knots
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from patch_grid import patch_grid
from potential_space_check import normal_current_flux
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_jacobian,
    tube_sheet_geometry,
)
from steady_check import INNER, OUTER, igrf_snapshot
from steady_patch_checks import patch_balances
from steady_ribbon_checks import ribbon_balance, upper_geometry
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def contracted_sources(parent, amplitudes, closed, added):
    """Contract actual sources before independent integration."""
    P, M = int(parent["current_degree"]), int(parent["current_longitude_degree"])
    p, m = closed
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    new_width, new_size = 2 * m + 1, (p + 1) * (2 * m + 1)
    nr = parent["current_amplitudes"].shape[1]
    nl = parent["closed_log_amplitudes"].shape[1]
    old = parent["current_amplitudes"] @ amplitudes[:nr]
    raw = np.zeros(3 * new_size + 2 * new_width)
    for region in range(3):
        block = raw[region * new_size : (region + 1) * new_size].reshape(p + 1, new_width)
        block[: P + 1, :width] = old[region * size : (region + 1) * size].reshape(P + 1, width)
    for leg in (0, 1):
        raw[3 * new_size + leg * new_width : 3 * new_size + leg * new_width + width] = old[
            3 * size + leg * width : 3 * size + (leg + 1) * width
        ]
    raw[added] += amplitudes[nr + nl :]
    logarithmic = parent["closed_log_amplitudes"] @ amplitudes[nr : nr + nl]
    return dict(
        current_amplitudes=raw[:, None],
        current_degree=p,
        current_longitude_degree=m,
        closed_log_amplitudes=logarithmic[:, None],
        closed_log_longitude_degree=parent["closed_log_longitude_degree"],
        steady=np.ones(2),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
    )


def fields(saved, options, table, field, *, upper):
    """Reconstruct J and apply the full physical boundary law."""
    name = "upper" if upper else "lower"
    k, m, _, _, p = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    geometry = dict(
        charts=UPPER_CHARTS if upper else CHARTS,
        coordinate=upper_meridian if upper else meridian,
        radius=OUTER if upper else INNER,
    )
    _, cf, df = hodge_fields(saved[name + "_source"], table, k, m, degree=p, **geometry)
    scalar = saved[name + "_scalar"]
    _, _, free = hodge_fields(
        np.concatenate((np.zeros_like(scalar), scalar), axis=-1),
        table,
        ks,
        ms,
        degree=ps,
        **geometry,
    )
    current = (-(cf + df) if upper else cf + df) + free
    if upper:
        magnetic = np.cross(table["points"][..., None] / OUTER, current, axis=1)
        _, electric, drive = boundary_electric(field, table["points"], magnetic)
    else:
        _, electric, drive = boundary_electric(
            field, table["points"], current, sheet_current=current
        )
    return current[..., 0], electric[..., 0] + drive


def map_upper(geometry, lower, tangent):
    """Map path tangents through their shared field-line labels."""
    upper = upper_geometry(geometry, lower)
    J = lower["surface_jacobian"]
    metric = np.einsum("pac,pbc->pab", J, J)
    dq = np.linalg.solve(metric, np.einsum("pac,pc->pa", J, tangent)[..., None])[..., 0]
    return upper, np.einsum("pac,pa->pc", upper["surface_jacobian"], dq)


def upper_flux(h, geometry, leg, bounds, longitudes, *, order):
    """Oriented upper FAC flux on a cap patch away from the sheet."""
    z, w = roots_legendre(order)
    a0, a1 = np.arcsin(np.sqrt(1 - OUTER / np.asarray(bounds)))
    v0, v1 = longitudes
    a, v = np.broadcast_arrays(
        ((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], ((v0 + v1) / 2 + (v1 - v0) / 2 * z)[None]
    )
    p, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    size = (p + 1) * (2 * m + 1)
    raw = h["current_amplitudes"][(1 + leg) * size : (2 + leg) * size, 0]
    density = (
        current_flux_density(
            geometry["cap"]["boundaries"][OUTER],
            a,
            v,
            radial_degree=p,
            longitude_degree=m,
            cap_profile="grazing",
        )
        @ raw
    )
    labels = np.array([[(a0 + a1) / 2, (v0 + v1) / 2, 0]])
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    x, J = tube_jacobian(geometry["cap"], labels)
    orientation = np.sign(x[0, leg] @ np.cross(J[0, 0, leg], J[0, 1, leg]))
    weight = ((a1 - a0) * (v1 - v0) / 4 * w[:, None] * w[None]).ravel()
    return float(orientation * (1 - 2 * leg) * (weight @ density))


def stable_current_flux(basis, amplitudes, geometry, leg, bounds, longitudes, *, radius, order):
    """Integrate volume and sheet flux in stable coordinates.

    Reuse the physical source shapes, not assembled source/work rows.
    Geometry, product-log integration and orientation are evaluated on
    this observer's patch quadrature. No thin-sheet smearing is used.
    With batched fields the last axis still denotes volume and sheet.
    """
    u0, u1 = bounds
    v0, v1 = longitudes
    if radius == OUTER and u0 <= OUTER:
        raise ValueError("The upper patch must lie on the cap, away from its sheet.")
    z, w = roots_legendre(order)
    v = (v0 + v1) / 2 + (v1 - v0) / 2 * z
    contributions = np.zeros((*np.shape(amplitudes)[1:], 2))
    for region, left, right in (("closed", u0, min(u1, OUTER)), ("cap", max(u0, OUTER), u1)):
        if left >= right:
            continue
        endpoints = np.array([left, right])
        a0, a1 = np.arcsin(
            np.sqrt(
                (endpoints - INNER) / (OUTER - INNER)
                if region == "closed"
                else 1 - OUTER / endpoints
            )
        )
        angle, longitude = np.broadcast_arrays(
            ((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], v[None]
        )
        labels = np.array([[(a0 + a1) / 2, (v0 + v1) / 2, 0 if radius == OUTER else 1]])
        x, J = tube_jacobian(geometry[region], labels)
        sign = (1 - 2 * leg) * np.sign(x[0, leg] @ np.cross(J[0, 0, leg], J[0, 1, leg]))
        flux = current_flux_density(
            geometry[region]["boundaries"][radius],
            angle,
            longitude,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )[:, 0]
        smooth, logarithmic = basis.source_profiles(amplitudes, region, angle, longitude, leg=leg)
        weight = ((a1 - a0) * (v1 - v0) / 4 * w[:, None] * w[None]).ravel()
        contributions[..., 0] += sign * ((weight * flux) @ smooth)
        if region == "closed":
            if right == OUTER:
                degrees = np.arange(order)
                moments = -np.ones(order)
                moments[1:] /= degrees[1:] * (degrees[1:] + 1)
                log_weights = w / 2 * (legvander(z, order - 1) @ ((2 * degrees + 1) * moments))
                span = a1 - a0
                smooth_log = np.log(span) + np.log(np.sinc(span * (1 - z) / (2 * np.pi)))
                angle_weights = span * (2 * log_weights + w * smooth_log)
            else:
                angle_weights = (a1 - a0) * w * np.log(np.cos(angle[:, 0]))
            weight = (angle_weights[:, None] * ((v1 - v0) / 2 * w[None])).ravel()
            contributions[..., 0] += sign * ((weight * flux) @ logarithmic)
    if u0 < OUTER < u1:
        sheet = tube_sheet_geometry(geometry["cap"])
        flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        strength = basis.source_profiles(amplitudes, "sheet", np.zeros_like(v), v, leg=leg)[0]
        contributions[..., 1] = sign * (((v1 - v0) / 2 * w * flux) @ strength)
    return contributions


def main():
    """Check fixed paths at two quadratures on the identical state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve earlier observations; choose fresh outputs.")
    report = json.loads(args.solve.read_text())
    if digest(args.solve.with_suffix(".npz")) != report["sha256"]:
        parser.error("Changed solved state.")
    options = report["options"]
    state_path, geometry_path = Path(options["steady"]), Path(report["geometry"])
    for path in (state_path, geometry_path):
        if digest(path) != report["provenance"][str(path)]:
            parser.error("Changed source or geometry: " + str(path))
    with np.load(args.solve.with_suffix(".npz")) as z:
        saved = {k: z[k] for k in z.files}
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    if report.get("coordinate_system") == "orthogonal-fac-v1":
        basis = CurrentBasis(geometry, **report["current_basis"])

        def flux(leg, bounds, longitudes, order, radius):
            values = stable_current_flux(
                basis,
                saved["amplitudes"],
                geometry,
                leg,
                bounds,
                longitudes,
                radius=radius,
                order=order,
            )
            return values[0] if radius == OUTER else values
    else:
        with np.load(state_path) as z:
            parent = {
                k: z[k]
                for k in (
                    "current_degree",
                    "current_longitude_degree",
                    "current_amplitudes",
                    "closed_log_amplitudes",
                    "closed_log_longitude_degree",
                )
            }
        h = contracted_sources(
            parent, saved["amplitudes"], options["closed"], saved["added_closed_indices"]
        )
        del parent

        def flux(leg, bounds, longitudes, order, radius):
            evaluate = upper_flux if radius == OUTER else normal_current_flux
            return evaluate(h, geometry, leg, bounds, longitudes, order=order)

    lower_spaces = [(options[k][0], options[k][-1]) for k in ("lower_source", "lower_scalar")]
    knots = list(path_knots(*lower_spaces))
    upper_knots = np.unique(
        np.concatenate(
            [splines(options[k][0], options[k][-1]).t for k in ("upper_source", "upper_scalar")]
        )
    )[1:-1]
    knots[1] = np.union1d(knots[1], np.sin(upper_knots * np.pi / 2))
    edges = OUTER + np.array([-0.075, -0.0125, 0.0125, 0.075])
    paths = [args.solve, args.solve.with_suffix(".npz"), state_path, geometry_path, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            hodge_fields,
            normal_current_flux,
            patch_grid,
            boundary_electric,
            load_tube_geometry,
            upper_geometry,
            current_flux_density,
            CurrentBasis.__init__,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    result = dict(
        scope=__doc__,
        solve=str(args.solve),
        state_sha256=report["sha256"],
        work_relative=report["relative_work"],
        all_currents_free=report["all_currents_free"],
        both_boundary_scalars_free=report["both_boundary_scalars_free"],
        dynamic_solve=False,
        full_model_accepted=False,
        checks_complete=False,
        orders=args.orders,
        longitudes=args.longitudes,
        apex_edges=edges.tolist(),
        patches=[],
        upper_patches=[],
        ribbons=[],
        provenance=provenance,
    )
    arrays, started = {}, perf_counter()
    current_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    for order in args.orders:
        for longitude in args.longitudes:
            bounds = (longitude - np.pi / 48, longitude + np.pi / 48)
            closed = []
            for leg in (0, 1):
                table, dl, incidence, cells = patch_grid(
                    geometry, leg, edges, bounds, knots, order=order
                )
                K, E = fields(saved, options, table, field, upper=False)
                key = f"q{order}_v{longitude}_leg{leg}_"
                arrays.update(
                    {
                        key + k: x
                        for k, x in dict(
                            **table,
                            tangent=dl,
                            incidence=incidence,
                            cells=cells,
                            current=K,
                            electric=E,
                        ).items()
                    }
                )
                for column, (i, j) in enumerate(cells):
                    use = incidence[:, column] != 0
                    normal_flux = np.array(
                        [flux(leg, edges[[i, j]], bounds, q, INNER) for q in (24, 48)]
                    )
                    result["patches"].append(
                        dict(
                            order=order,
                            longitude=longitude,
                            leg=leg,
                            apex_bounds=edges[[i, j]].tolist(),
                            **patch_balances(
                                table["points"][use],
                                dl[use] * incidence[use, column, None],
                                E[use],
                                K[use],
                                normal_flux,
                            ),
                        )
                    )
                # A separate fixed-longitude path matches earlier closed
                # ribbon diagnostics; its voltages are not solver rows.
                for cap, path_edges in ((False, edges[:2]), (True, edges[2:])):
                    tab, tangent, _, _ = patch_grid(
                        geometry, leg, path_edges, (longitude, longitude + 0.1), knots, order=order
                    )
                    use = tab["labels"][:, 1] == longitude
                    tab, tangent = {k: x[use] for k, x in tab.items()}, tangent[use]
                    _, electric = fields(saved, options, tab, field, upper=False)
                    lower = dict(points=tab["points"], tangent=tangent, electric=electric)
                    if not cap:
                        closed.append(lower)
                        continue
                    top, top_tangent = map_upper(geometry, tab, tangent)
                    _, top_electric = fields(saved, options, top, field, upper=True)
                    result["ribbons"].append(
                        dict(
                            region="cap",
                            order=order,
                            longitude=longitude,
                            leg=leg,
                            **ribbon_balance(
                                dict(
                                    points=top["points"],
                                    tangent=top_tangent,
                                    electric=top_electric,
                                ),
                                lower,
                            ),
                        )
                    )
                cap = table["region"] == 1
                upper, udl = map_upper(geometry, {k: x[cap] for k, x in table.items()}, dl[cap])
                g, Et = fields(saved, options, upper, field, upper=True)
                arrays.update(
                    {
                        key + "upper_" + k: x
                        for k, x in dict(**upper, tangent=udl, current=g, electric=Et).items()
                    }
                )
                for column, (i, j) in enumerate(cells):
                    if edges[i] <= OUTER:
                        continue
                    take = incidence[cap, column] != 0
                    tangent = udl[take] * incidence[cap, column][take, None]
                    n = upper["points"][take] / OUTER
                    outflow = float(np.einsum("pc,pc->", g[take], np.cross(tangent, n)))
                    normal_flux = np.array(
                        [flux(leg, edges[[i, j]], bounds, q, OUTER) for q in (24, 48)]
                    )
                    ds = np.linalg.norm(tangent, axis=1)
                    horizontal = Et[take] - n * np.sum(n * Et[take], axis=1)[:, None]
                    scale = float(
                        np.sqrt(ds.sum() * np.einsum("pc,pc,p->", horizontal, horizontal, ds))
                    )
                    current_scale = float(
                        np.sqrt(ds.sum() * np.einsum("pc,pc,p->", g[take], g[take], ds))
                    )
                    circulation = float(np.einsum("pc,pc->", Et[take], tangent))
                    result["upper_patches"].append(
                        dict(
                            order=order,
                            longitude=longitude,
                            leg=leg,
                            apex_bounds=edges[[i, j]].tolist(),
                            circulation_V=UNIT * circulation,
                            normalized_circulation=circulation / scale if scale else None,
                            current_balance_A=((outflow - normal_flux) * current_unit).tolist(),
                            normalized_current_balance=(
                                (outflow - normal_flux) / current_scale
                            ).tolist()
                            if current_scale
                            else None,
                        )
                    )
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(
                    "Observed coupled paths",
                    order,
                    longitude,
                    leg,
                    perf_counter() - started,
                    flush=True,
                )
            result["ribbons"].append(
                dict(
                    region="closed",
                    order=order,
                    longitude=longitude,
                    oriented_legs=[1, 0],
                    **ribbon_balance(closed[1], closed[0]),
                )
            )
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result.update(
        checks_complete=True,
        fields_sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
    )
    for p, sha in provenance.items():
        if digest(Path(p)) != sha:
            raise ValueError("Changed observation input: " + p)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
