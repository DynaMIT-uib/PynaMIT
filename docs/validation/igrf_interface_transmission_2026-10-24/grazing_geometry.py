"""Preserve exact IGRF tangencies in the voltage reference geometry.

A Fourier fit to the apex curve need not have B_r=0 between its
longitude nodes. Inverting a boundary load there can create artificial
poles under quadrature refinement. Represent the known endpoint value
and tangent analytically, leaving the traced interpolant as a residual.

This is a constrained geometric interpolation, not a change to B0 or
the loads. Hermite cardinal functions preserve the other original
radial interpolation nodes and the opposite endpoint constraints.
Only the lower closed equator and upper cap equator are modified.
The lower connectivity footprint is unchanged. This boundary-only
control does not modify the saved volume geometry or magnetic solve.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position
from scripts.tools.check_igrf_tube_field import tube_jacobian


def endpoint_cardinals(geometry):
    """Return value/slope cardinal polynomials at angle zero."""
    cap = geometry["region"] == "cap"
    degree = len(geometry["coefficients"]) - (3 if cap else 2)
    z = (
        -np.cos(2 * np.arange(degree + 1) * np.pi / (2 * degree + 1))
        if cap
        else -np.cos(np.arange(degree + 1) * np.pi / degree)
    )
    count = len(z) + 2 + int(cap)
    polynomial = np.eye(count)
    rows = [cheb.chebvander(z, count - 1)]
    rows.append((4 / np.pi * cheb.chebval(-1.0, cheb.chebder(polynomial)))[None])
    rows.append((4 / np.pi * cheb.chebval(1.0, cheb.chebder(polynomial)))[None])
    if cap:
        rows.append(np.ones((1, count)))  # Keep the polar point unchanged.
    rhs = np.zeros((count, 2))
    rhs[0, 0], rhs[len(z), 1] = 1.0, 1.0
    return np.linalg.solve(np.vstack(rows), rhs)


def grazing_endpoint_map(field, geometry, *, derivative_step=1e-4):
    """Return endpoint positions and two surface-coordinate tangents.

    At an apex r''=1/r+n.(h.grad)h < 0 for arclength and h=B0/|B0|.
    Since u-r is quadratic in chart angle, the lower closed tangent
    is +/-sqrt(2*(OUTER-INNER)/(-r''))*h. The upper cap tangent has
    OUTER instead of OUTER-INNER. Differentiate the SAME corrections
    in longitude with a fourth-order rule; its step is independently
    testable, not a displaced observation or singularity cutoff.
    """
    cardinals = {name: endpoint_cardinals(g) for name, g in geometry.items()}

    def jet_difference(region, longitude):
        radius = INNER if region == "closed" else OUTER
        fraction = float(region == "closed")
        points = apex_position(field, radius, longitude)
        n = points / radius
        B = field(points)[0]
        h = B / np.linalg.norm(B, axis=1)[:, None]
        step = derivative_step * radius
        samples = field(points[None] + step * np.array([-2, -1, 1, 2])[:, None, None] * h[None])[0]
        samples /= np.linalg.norm(samples, axis=-1)[..., None]
        curvature = 1 / radius + np.einsum(
            "pc,pc->p", n, np.einsum("s,spc->pc", [1, -8, 8, -1], samples) / (12 * step)
        )
        if np.any(curvature >= 0):
            raise ValueError("The grazing chart requires a nondegenerate radial maximum.")
        radial_scale = OUTER - INNER if region == "closed" else OUTER
        length = np.sqrt(-2 * radial_scale / curvature)
        tangent = (
            length[:, None, None] * np.array([-1.0, 1.0])[None, :, None] * h[:, None] / radius
        )
        labels = np.column_stack(
            (np.zeros(len(longitude)), longitude, np.full(len(longitude), fraction))
        )
        old, J = tube_jacobian(geometry[region], labels)
        return np.stack((n[:, None] - old / radius, tangent - J[:, 0] / radius), axis=-1)

    @lru_cache(maxsize=32)
    def corrections(region, longitude_tuple):
        longitude = np.array(longitude_tuple)
        value = jet_difference(region, longitude)
        samples = np.stack(
            [jet_difference(region, longitude + k * derivative_step) for k in (-2, -1, 1, 2)]
        )
        derivative = np.einsum("s,splci->plci", [1, -8, 8, -1], samples) / (12 * derivative_step)
        return value, derivative

    def evaluate(g, labels):
        x, J = tube_jacobian(g, labels)
        region = g["region"]
        fraction = float(region == "closed")
        rows = labels[:, 2] == fraction
        if not np.any(rows):
            return x, J[:, :2]
        a, v = labels[rows, :2].T
        longitude, inverse = np.unique(v, return_inverse=True)
        delta, delta_v = corrections(region, tuple(longitude))
        delta, delta_v = delta[inverse], delta_v[inverse]
        C = cardinals[region]
        w = cheb.chebval(4 * a / np.pi - 1, C).T
        wa = 4 / np.pi * cheb.chebval(4 * a / np.pi - 1, cheb.chebder(C)).T
        radius = INNER if region == "closed" else OUTER
        direction = x[rows] / radius + np.einsum("plci,pi->plc", delta, w)
        da = J[rows, 0] / radius + np.einsum("plci,pi->plc", delta, wa)
        dv = J[rows, 1] / radius + np.einsum("plci,pi->plc", delta_v, w)
        norm = np.linalg.norm(direction, axis=-1)[..., None]
        n = direction / norm
        x[rows] = radius * n
        J[rows, 0] = radius * (da - n * np.sum(n * da, axis=-1)[..., None]) / norm
        J[rows, 1] = radius * (dv - n * np.sum(n * dv, axis=-1)[..., None]) / norm
        # Do not expose the unchanged volume derivative as if it
        # belonged to a corrected three-dimensional field-line map.
        return x, J[:, :2]

    return evaluate
