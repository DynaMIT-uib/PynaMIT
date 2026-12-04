"""Independent surface curls, loops and steady boundary identities.

Differentiation stencils here are diagnostic observers, not the
evolution scheme. Keep checks independent of the assembled ODE residual.
"""

import numpy as np
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, lower_potential_array
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array

from experiments.igrf.boundary_geometry import (
    boundary_modes,
    cap_current_modes,
    closed_current_modes,
)


def surface_curl_at_probe(points, jacobian, values, step):
    """Surface curl from a fourth-order chart stencil, retaining axes.

    Samples are the centre, then offsets -2,-1,1,2 in each chart
    coordinate. This is diagnostic differentiation, not evolution.
    """
    derivative = np.einsum(
        "s,asc...->ac...", [1, -8, 8, -1], values[1:].reshape(2, 4, *values.shape[1:])
    ) / (12 * step)
    tangents = jacobian[0, :2]
    normal = points[0] / np.linalg.norm(points[0])
    area = normal @ np.cross(*tangents)
    return (
        np.einsum("c,c...->...", tangents[1], derivative[0])
        - np.einsum("c,c...->...", tangents[0], derivative[1])
    ) / area


def surface_loop_quadrature(angle, longitude, half_widths, order, *, angle_breakpoints=()):
    """Construct an oriented chart loop and its enclosed surface rule.

    Line weights multiply the two chart tangents, giving dx directly.
    Area weights multiply their signed cross product. Split radial
    edges and the surface at declared interpolation/spline joins;
    integrate E.dx without differentiating the electric field.
    """
    da, dv = half_widths
    if da <= 0 or dv <= 0 or not 0 < angle - da < angle + da < np.pi / 2:
        raise ValueError("The loop must have positive widths and lie inside one chart.")
    lo, hi = angle - da, angle + da
    joins = np.asarray(angle_breakpoints)
    edges = np.unique(np.r_[lo, joins[(lo < joins) & (joins < hi)], hi])
    z, w = roots_legendre(order)
    a = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z) / 2
    wa = (np.diff(edges)[:, None] * w / 2).ravel()
    a = a.ravel()
    v, wv = longitude + dv * z, dv * w
    labels = np.column_stack(
        (
            np.r_[a, np.full(order, hi), a, np.full(order, lo)],
            np.r_[np.full(len(a), longitude - dv), v, np.full(len(a), longitude + dv), v],
            np.ones(2 * (len(a) + order)),
        )
    )
    line_weights = np.column_stack(
        (
            np.r_[wa, np.zeros(order), -wa, np.zeros(order)],
            np.r_[np.zeros(len(a)), wv, np.zeros(len(a)), -wv],
        )
    )
    surface_labels = np.column_stack(
        (np.repeat(a, order), np.tile(v, len(a)), np.ones(len(a) * order))
    )
    return labels, line_weights, surface_labels, (wa[:, None] * wv).ravel()


def steady_logarithmic_control(D, f, trial):
    """Omit free log-curvature modes in a diagnostic steady subspace.

    This is NOT the original steady equation or a dynamic repair.
    Impose C*x=0 on the raw regional logarithmic coefficients while
    retaining all FACs and sheets. Solve D*x + f + C.T*lambda=0:
    every test in the restricted trial still has zero work. Record
    the full, unrestricted work defect instead of hiding it.
    """
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    radial = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
    start = (4 * radial + 2) * width
    if (
        trial.get("lower_interface_hermite_traces", False)
        and trial["lower_interface_shared_footprints"]
    ):
        start -= 1  # The omitted constant gauge precedes the log modes.
    degree = int(trial["lower_potential_degree"])
    first = int(trial["upper_interface_start"])
    C = np.zeros((4 * width, len(f)))
    C[:, degree * (degree + 2) : first] = trial["lower_interface_coordinates"][
        start : start + 4 * width
    ]
    C /= np.linalg.norm(C, axis=1)[:, None]
    response = solve(D, np.column_stack((-f, C.T)))
    original, directions = response[:, 0], response[:, 1:]
    multiplier = solve(C @ directions, C @ original)
    state = original - directions @ multiplier
    first += trial["upper_potential_coordinates"].shape[-1]
    return state, dict(
        scope="Restricted steady trial only; logarithmic dynamic modes must not be removed on this evidence.",
        constraints=len(C),
        original_log_coordinate_norm=float(np.linalg.norm(C @ original)),
        restricted_log_coordinate_norm=float(np.linalg.norm(C @ state)),
        unrestricted_work_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        restricted_work_residual=float(
            np.linalg.norm(D @ state + f + C.T @ multiplier) / np.linalg.norm(f)
        ),
        relative_current_coordinate_change=float(
            np.linalg.norm(state[first:] - original[first:]) / np.linalg.norm(original[first:])
        ),
    )


def steady_checks(
    h,
    geometry,
    projection,
    Q,
    lifting,
    state,
    *,
    source_order,
    step,
    closed_degree=3,
    closed_longitude_degree=12,
    cap_coordinates=None,
    cap_longitude_degree=2,
    cap_legs=(0,),
    lines=(("closed", 0.8, 1.3), ("cap", 0.4, 0.7)),
    extra_lower_gradient=None,
):
    """Check off-grid electric equations and current continuity.

    An additional scalar-potential gradient may be evaluated directly
    from a refined trial. It contributes n cross grad(chi) to K, not
    an independent fitted electric field or an added FAC source.
    """
    field = igrf_snapshot()
    lower_count, upper_count = (
        int(h["upper_interface_start"]),
        h["upper_potential_coordinates"].shape[-1],
    )
    extra_count = (closed_degree + 1) * (2 * closed_longitude_degree + 1) - 100
    cap_count = 0 if cap_coordinates is None else 2 * cap_coordinates.shape[1]
    current = lower_count + upper_count + np.arange(Q.shape[1] + extra_count + cap_count)
    amplitudes = state[current]
    raw_current = Q @ amplitudes[: Q.shape[1]]
    active = {
        True: np.r_[np.arange(lower_count), current],
        False: np.r_[lower_count + np.arange(upper_count), current],
    }
    if "paired_lower_coordinates" in h:
        count = h["paired_lower_coordinates"].shape[1]
        active[True] = np.r_[active[True], np.arange(len(state) - count, len(state))]
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    checks = []
    endpoints = [
        (region, angle, longitude, leg)
        for region, angle, longitude in lines
        for leg in ((0,) if region == "closed" else cap_legs)
    ]
    for region, angle, longitude, endpoint_leg in endpoints:
        ends = []
        for leg, lower in (
            ((0, True), (1, True))
            if region == "closed"
            else ((endpoint_leg, False), (endpoint_leg, True))
        ):
            labels = np.array([angle, longitude, float(lower)]) + offsets
            points, jac = tube_jacobian(geometry[region], labels)
            points, jac = points[:, leg], jac[:, :, leg]
            table = dict(
                points=points,
                labels=labels,
                region=np.full(len(points), int(region == "cap")),
                leg=np.full(len(points), leg),
            )
            if lower:
                table["sheet_current"] = lower_sheet_current_array(
                    geometry, table, order=source_order, radial_degree=3, longitude_degree=12
                )
                table["footprint_potential"], _ = lower_potential_array(
                    field,
                    geometry,
                    table,
                    order=source_order,
                    radial_degree=3,
                    longitude_degree=12,
                    inner_trace=True,
                    transmission_lifting=True,
                    grazing_lifting=True,
                )
                if extra_count:
                    table["closed_current"] = closed_current_modes(
                        geometry,
                        table,
                        closed_degree,
                        source_order=source_order,
                        longitude_degree=closed_longitude_degree,
                    )
            else:
                table["curl_free_current"] = upper_curl_free_current_array(
                    geometry, table, order=source_order, radial_degree=3, longitude_degree=12
                )
                table["upper_potential"], _ = grazing_potential_array(
                    tube_sheet_geometry(geometry["cap"]),
                    points,
                    longitude_degree=12,
                    probe_longitudes=np.unique(labels[:, 1]),
                )
                table["source_field"] = upper_boundary_source_field(table)
            if cap_coordinates is not None:
                table["cap_current"] = cap_current_modes(
                    geometry,
                    table,
                    cap_coordinates,
                    source_order=source_order,
                    longitude_degree=cap_longitude_degree,
                    lower=lower,
                )
            modes = boundary_modes(
                h,
                geometry,
                table,
                projection,
                Q,
                lifting,
                lower=lower,
                closed_degree=closed_degree,
                closed_longitude_degree=closed_longitude_degree,
            )
            load = (modes @ state[active[lower]])[..., None]
            if lower and extra_lower_gradient is not None:
                load[..., 0] += np.cross(points / INNER, extra_lower_gradient(table))
            current_load, electric, drive = boundary_electric(
                field, points, load, sheet_current=load if lower else None
            )
            electric = electric[..., 0] + drive
            derivatives = np.einsum("s,asc->ac", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            n = points[0] / np.linalg.norm(points[0])
            curl = (jac[0, 1] @ derivatives[0] - jac[0, 0] @ derivatives[1]) / (
                n @ np.cross(jac[0, 0], jac[0, 1])
            )
            B = field(points[:1])[0][0]
            b = B / np.linalg.norm(B)
            # Independently differentiate K (lower) or g (upper), then
            # compare with j_r=alpha B_r from the transported FAC state.
            # Off-interface probes contain volume FAC, not delta sheets.
            u = np.array([endpoint_coordinates(region, angle)[0]])
            v = np.array([longitude])
            profile = source_profile(region, u, v, 3, 12, cap_profile="grazing")[0]
            start = 0 if region == "closed" else 100 * (leg + 1)
            alpha = profile @ raw_current[start : start + 100]
            if region == "closed" and extra_count:
                profile = source_profile(
                    region, u, v, closed_degree, closed_longitude_degree, cap_profile="grazing"
                )[0]
                retained = np.zeros((closed_degree + 1, 2 * closed_longitude_degree + 1), bool)
                retained[:4, :25] = True
                alpha += (
                    profile[~retained.ravel()] @ amplitudes[Q.shape[1] : Q.shape[1] + extra_count]
                )
            if region == "cap" and cap_count:
                degree = len(cap_coordinates) // (2 * cap_longitude_degree + 1) - 1
                profile = source_profile(
                    region, u, v, degree, cap_longitude_degree, cap_profile="grazing"
                )[0]
                per_leg = cap_count // 2
                start = Q.shape[1] + extra_count + leg * per_leg
                alpha += (profile @ cap_coordinates) @ amplitudes[start : start + per_leg]
            jr = alpha * (B @ n)
            normals = points / np.linalg.norm(points, axis=-1)[:, None]
            rotated = np.cross(normals, current_load[..., 0])
            derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            divergence = (jac[0, 1] @ derivative[0] - jac[0, 0] @ derivative[1]) / (
                n @ np.cross(jac[0, 0], jac[0, 1])
            )
            continuity = divergence + (jr if lower else -jr)
            current_scale = np.linalg.norm(current_load[0]) / np.linalg.norm(points[0])
            scale = np.linalg.norm(electric[0]) / np.linalg.norm(points[0])
            checks.append(
                dict(
                    region=region,
                    angle=angle,
                    longitude=longitude,
                    leg=leg,
                    lower=lower,
                    source_order=source_order,
                    step=step,
                    curl=float(curl),
                    electric=electric[0].tolist(),
                    curl_relative_to_electric_over_radius=float(abs(curl) / scale),
                    ideality_relative=float(abs(b @ electric[0]) / np.linalg.norm(electric[0])),
                    radial_current=float(jr),
                    current_continuity_defect=float(continuity),
                    current_continuity_relative_to_current_over_radius=float(
                        abs(continuity) / current_scale
                    ),
                )
            )
            ends.append((electric[0], jac[0], b))
        E0, J0, _ = ends[0]
        E1, J1, b1 = ends[1]
        defect = np.linalg.solve(np.vstack((J1[:2], b1)), np.r_[J1[:2] @ E1 - J0[:2] @ E0, 0])
        checks.append(
            dict(
                region=region,
                angle=angle,
                longitude=longitude,
                source_order=source_order,
                endpoint_vector_defect=defect.tolist(),
                leg=endpoint_leg,
                endpoint_relative_defect=float(
                    np.linalg.norm(defect) / max(np.linalg.norm(E1), np.linalg.norm(E1 - defect))
                ),
            )
        )
        print("Direct steady check", region, checks[-1], flush=True)
    return checks
