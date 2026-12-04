"""Independent IGRF chart from field-line flow and its variations.

Integrate dX/ds=+/-h and its transverse variations, h=B0/|B0|.
The initial variations are derivatives of the actual Br=0 apex curve.
Intersect that SAME flow with the prescribed radius and differentiate
the intersection. Positions, endpoint maps and volume tangents thus
belong to one geometry; no endpoint-only polynomial repair is made.

This CPU reference is deliberately independent of the saved interpolant.
It is for geometry acceptance and small voltage controls, not a silent
replacement of the geometry in an existing magnetic/energy checkpoint.
The ODE tolerance and background-derivative step are independently
refinable numerical accuracies, not singularity cutoffs.
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position
from scripts.tools.check_igrf_tube_field import tube_radial_jacobian, tube_radius


def traced_tube_map(field, *, rtol=2e-11, derivative_step=2e-4):
    """Return X and its full Jacobian in the existing tube labels.

    A bounded cache reuses each field line for both endpoints and all
    requested volume fractions. Only the region name is read from the
    supplied geometry: no polynomial coefficients enter the reference.
    The cap pole has an infinite apex and is not an ordinary chart
    point. Polar LIMITS are tested with finite apex labels instead.
    """
    if rtol <= 0 or derivative_step <= 0:
        raise ValueError("Use positive ODE and background-derivative accuracies.")
    offsets = np.array([-2, -1, 1, 2])

    def background(x):
        step = derivative_step * np.linalg.norm(x)
        # Evaluate the central value and derivative stencil together.
        # This shares one SH setup without changing the stencil or ODE.
        neighbours = x + step * offsets[:, None, None] * np.eye(3)[None]
        values = field(np.vstack((x, neighbours.reshape(-1, 3))))[0]
        B, samples = values[0], values[1:].reshape(4, 3, 3)
        DB = np.einsum("k,kdc->cd", [1, -8, 8, -1], samples) / (12 * step)
        magnitude = np.linalg.norm(B)
        h = B / magnitude
        Dh = (DB - h[:, None] * (h @ DB)[None]) / magnitude
        return B, h, DB, Dh

    @lru_cache(maxsize=128)
    def trace(region, angle, longitude):
        if region == "closed":
            height = (OUTER - INNER) * np.sin(angle) ** 2
            u = INNER + height
            ua = (OUTER - INNER) * np.sin(2 * angle)
            log_inner = np.log1p(-height / u)
        else:
            u = OUTER / np.cos(angle) ** 2
            ua = 2 * u * np.tan(angle)
            log_inner = np.log(INNER / OUTER) + 2 * np.log(np.cos(angle))
        x = apex_position(field, u, longitude)
        n = x / u
        B, h, DB, Dh = background(x)
        theta = np.arccos(n[2])
        et = np.array(
            [np.cos(theta) * np.cos(longitude), np.cos(theta) * np.sin(longitude), -np.sin(theta)]
        )
        azimuth = np.array([-x[1], x[0], 0.0])
        # grad(Br) at Br=0; implicit apex derivatives keep Br=0.
        normal_gradient = DB.T @ n + B / u
        denominator = normal_gradient @ et
        Xu = n - et * (normal_gradient @ n) / denominator
        Xv = azimuth - et * (normal_gradient @ azimuth) / denominator
        curvature = 1 / u + n @ Dh @ h
        if curvature >= 0:
            raise ValueError("The chart requires a nondegenerate radial maximum.")
        apex_variations = np.column_stack((Xu, Xv))
        # Along-field variation changes only the arclength origin.
        # Transport its transverse representative instead: at a distant
        # apex, subtracting large parallel variations at the endpoint
        # would lose the small physical separation between field lines.
        # Differentiate log(u), not u, to keep that separation scaled.
        transverse = apex_variations * [u, 1]
        transverse -= h[:, None] * (h @ transverse)[None]
        initial = np.r_[x, transverse.ravel(), 0.0]
        curves = []
        if not (region == "closed" and angle == 0):
            for direction in (-1, 1):

                def rhs(_s, state, direction=direction):
                    point = state[:3]
                    _, tangent, _, derivative = background(point)
                    variation = state[3:9].reshape(3, 2)
                    # Z=(I-hh.T)Y obeys Z'=Dh Z-h*((Dh h).Z).
                    # This is the same flow derivative modulo its
                    # irrelevant along-field displacement, not damping.
                    variation_rate = (
                        derivative @ variation
                        - tangent[:, None] * ((derivative @ tangent) @ variation)[None]
                    )
                    return (
                        direction
                        * np.r_[tangent, variation_rate.ravel(), point @ tangent / (point @ point)]
                    )

                def inner(_s, state):
                    return state[-1] - log_inner

                inner.direction, inner.terminal = -1, True
                solution = solve_ivp(
                    rhs,
                    (0, 4 * u),
                    initial,
                    method="DOP853",
                    rtol=rtol,
                    atol=rtol / 20,
                    events=inner,
                    dense_output=True,
                )
                if not solution.success or not solution.t_events[0].size:
                    raise RuntimeError("The variational field line did not reach the ionosphere.")
                curves.append(solution)
        return u, ua, log_inner, initial, apex_variations, h, curvature, curves

    def evaluate(geometry, labels):
        labels = np.asarray(labels, dtype=float)
        region = geometry["region"]
        if region not in ("closed", "cap") or labels.ndim != 2 or labels.shape[1] != 3:
            raise ValueError("Use closed/cap labels with columns (angle, longitude, fraction).")
        if np.any((labels[:, [0, 2]] < 0) | (labels[:, [0, 2]] > [np.pi / 2, 1])) or (
            region == "cap" and np.any(labels[:, 0] == np.pi / 2)
        ):
            raise ValueError(
                "Labels must lie in the chart; the infinite-apex cap pole is excluded."
            )
        points = np.empty((len(labels), 2, 3))
        J = np.empty((len(labels), 3, 2, 3))
        for i, (a, v, f) in enumerate(labels):
            u, ua, log_inner, initial, apex_variations, apex_h, curvature, curves = trace(
                region, float(a), float(v)
            )
            radius, _ = tube_radius(region, a, f)
            dr = tube_radial_jacobian(region, a, f)
            if region == "closed":
                delta = (OUTER - INNER) * np.sin(a) ** 2 * f**2 / u
            else:
                s, c = np.sin(a), np.cos(a)
                increment = (1 - INNER / OUTER) * c**2 / (np.sqrt(1 - INNER / OUTER * c**2) + s)
                delta = (s + increment * f) ** 2
            # Equivalent log-radius formulas avoid loss of significance
            # both at a tiny apex drop and at a very distant cap apex.
            target = np.log1p(-delta) if delta < 0.5 else np.log(radius / u)
            for leg, direction in enumerate((-1, 1)):
                at_apex = (region == "closed" and (a == 0 or f == 0)) or (
                    region == "cap" and a == 0 and f == 0
                )
                if at_apex:
                    points[i, leg] = initial[:3]
                    Y = apex_variations
                    J[i, 0, leg] = ua * Y[:, 0]
                    J[i, 1, leg] = Y[:, 1]
                    J[i, 2, leg] = (
                        direction
                        * np.sqrt(-2 * (OUTER - INNER) / curvature)
                        * (np.sin(a) if region == "closed" else 1)
                        * apex_h
                    )
                    if region == "closed" and a == 0:
                        J[i, 0, leg] = (
                            direction * np.sqrt(-2 * (OUTER - INNER) / curvature) * f * apex_h
                        )
                    elif region == "cap":
                        J[i, 0, leg] = direction * np.sqrt(-2 * OUTER / curvature) * apex_h
                    continue
                solution = curves[leg]
                length = (
                    solution.t[-1]
                    if f == 1
                    else brentq(
                        lambda s, curve=solution.sol, target=target: curve(s)[-1] - target,
                        0,
                        solution.t[-1],
                        xtol=2e-14,
                    )
                )
                state = solution.sol(length)
                x, Y = state[:3], state[3:9].reshape(3, 2)
                n = x / np.linalg.norm(x)
                B = field(x)[0]
                h = B / np.linalg.norm(B)
                c = n @ h
                points[i, leg] = x
                # Differentiate the same radius event, not a separately
                # fitted endpoint. Longitude does not change r.
                variations = np.column_stack((ua / u * Y[:, 0], Y[:, 1], np.zeros(3)))
                J[i, :, leg] = (variations + h[:, None] * ((dr - n @ variations) / c)[None]).T
        return points, J

    return evaluate


def endpoint_labels(mapping, geometry, point, leg, initial):
    """Invert one endpoint chart for a SAME-PHYSICAL-POINT comparison.

    The initial label specifies the connected region and boundary. No
    nearest-sector reassignment or projection of the measured field is
    performed. Return the labels and the remaining Cartesian distance.
    """
    point = np.asarray(point)
    initial = np.asarray(initial, dtype=float)
    n = point / np.linalg.norm(point)
    _, J = mapping(geometry, initial[None])
    e1 = J[0, 0, leg] / np.linalg.norm(J[0, 0, leg])
    frame = np.stack((e1, np.cross(n, e1)))

    def residual(av):
        labels = np.r_[av, initial[2]][None]
        x, J = mapping(geometry, labels)
        return frame @ (x[0, leg] - point), frame @ J[0, :2, leg].T

    result = root(residual, initial[:2], jac=True, tol=1e-10)
    labels = np.r_[result.x, initial[2]]
    x, _ = mapping(geometry, labels[None])
    error = np.linalg.norm(x[0, leg] - point)
    # A successful two-coordinate root must also land on the correct
    # sphere. This checks the three-dimensional point, not just a label.
    if not result.success or error > 1e-9:
        raise RuntimeError(
            f"Endpoint inversion did not converge at the physical point: {error:g}."
        )
    return labels, float(error)
