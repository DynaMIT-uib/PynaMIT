"""Magnetic equivalent sheet of continued open currents.

Quasistatic exterior on the CPU quadrature of the gap.
The separate lobes use a stretched arc on each branch. The earlier
apex-tangent return is retained for comparison. Only magnetic moments
seen below R_M and the associated voltage correction are required.
The energy includes the equivalent sheet and its decaying potential
continuation. No extra circuit branches are needed.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism.field_lines import _unit_field, apex_surface
from pynamit.simulation.electrodynamics.gap_inductance import _rotated_harmonic_blocks


def _path_integral(basis, direction, derivative, inverse_radius, weights):
    """Integrate (R_M/r)^l (-rhat x grad_Omega Y) . d rhat on each path.

    The unnormalised radius vector d(t) and its derivative have axes
    (paths, nodes, Cartesian components). Only the tangential part of
    d'/|d| contributes. The independent radial factor is R_M/r.
    """
    x, y, z = direction.reshape(-1, 3).T
    theta = np.arctan2(np.hypot(x, y), z)
    phi = np.arctan2(y, x)
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi) % 360)
    dx, dy, dz = derivative.reshape(-1, 3).T / np.linalg.norm(direction, axis=-1).ravel()
    south = (dx * np.cos(phi) + dy * np.sin(phi)) * np.cos(theta) - dz * np.sin(theta)
    east = -dx * np.sin(phi) + dy * np.cos(phi)
    degree = np.asarray(basis.n)
    work = np.empty((x.size, degree.size))
    for rows, (theta_test, phi_test) in _rotated_harmonic_blocks(basis, grid):
        work[rows] = -(south[rows, None] * theta_test + east[rows, None] * phi_test)
        work[rows] *= inverse_radius.ravel()[rows, None] ** degree
    return np.einsum("t,ptk->pk", weights, work.reshape(len(direction), len(weights), -1))


def _apex_tail(basis, apex, tangent, t, weights):
    """Integrate the tangent ray at r = r_a sec(alpha)."""
    angle = np.pi / 2 * t
    c, s = np.cos(angle)[None, :, None], np.sin(angle)[None, :, None]
    direction = c * apex[:, None] + s * tangent[:, None]
    derivative = -s * apex[:, None] + c * tangent[:, None]
    inverse_radius = np.broadcast_to(np.cos(angle), direction.shape[:2])
    return _path_integral(basis, direction, derivative, inverse_radius, weights * (np.pi / 2))


def _arc_coordinates(normal, outward, apex, tangent, q, p, u):
    """Use an exact dipole arc or match a traced field at both ends.

    q^2 = R_M/r_a. Along the arc R_M/r = q^2 + p^2 (1-t)^2 with
    p^2 = 1-q^2. For a dipole the unnormalised direction is exactly
    d = q apex - p (1-t) tangent. For a general field interpolate d by
    a cubic with the same endpoint lengths and radial slopes. Match the
    *physical* tangent at both ends, including the crossing inclination.
    """
    q = q[:, None]
    p = p[:, None]
    end = q * apex
    slope = p * tangent
    # At t=0, d ln(r)/dt = 2 p^2, d ln(|d|)/dt = -p^2.
    cosine = np.sum(normal * outward, axis=1, keepdims=True)
    if np.any(cosine <= 0):
        raise ValueError("Open crossings must have a nonzero outward field component.")
    start_slope = p**2 * (2 * outward / cosine - 3 * normal)
    # Hermite corrections to the straight segment in d. Both vanish
    # identically for a dipole. No division by B_r at the edge.
    difference = end - normal
    a, b = start_slope - difference, slope - difference
    u = u[..., None]
    direction = (
        normal[:, None]
        + u * difference[:, None]
        + u * (1 - u) * ((1 - u) * a[:, None] - u * b[:, None])
    )
    derivative = (
        difference[:, None] + (1 - u) * (1 - 3 * u) * a[:, None] + u * (3 * u - 2) * b[:, None]
    )
    return direction, derivative


def _return_geometry(field, upper):
    """Get launch and auxiliary apex data in model Cartesian axes."""
    tau = upper["tau"]
    branch = upper["branch"]
    longitude = upper["longitude"]
    edge_lon = upper["sheet_longitude"]
    edge_branch = upper["sheet_branch"]
    radius = upper["radius"]
    theta, phi = np.deg2rad(upper["grid"].theta), np.deg2rad(upper["grid"].phi)
    normal = np.stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=1
    )
    traced = getattr(field, "traced", False)
    if traced:
        scale = radius + field.apex.RE * 1e3 - EARTH_RADIUS_M
        apex_radius = radius + scale * tau**2 / (1 - tau**2)
        r = np.r_[apex_radius, np.full(len(edge_lon), radius)]
        xyz, _ = apex_surface(field, r, np.rad2deg(np.r_[longitude, edge_lon]))
        directions = xyz / r[:, None]
        polarity = np.sign(upper["field"][0])
        if not np.all(polarity * branch == polarity[0] * branch[0]):
            raise ValueError("Each open cap must have a single field polarity.")
        sign = np.r_[polarity, edge_branch * polarity[0] * branch[0]]
        tangents = _unit_field(field, xyz) * sign[:, None]
        apex, rim = np.split(directions, [len(tau)])
        tangent, rim_tangent = np.split(tangents, [len(tau)])
        outward = _unit_field(field, radius * normal) * polarity[:, None]
        q = np.sqrt(radius / apex_radius)
        p = tau * np.sqrt(scale / (radius + (scale - radius) * tau**2))
    else:
        if field.kind != "dipole":
            raise ValueError("The return needs an axial dipole or traced apex coordinates.")
        lon = np.r_[longitude, edge_lon]
        directions = np.stack((np.cos(lon), np.sin(lon), np.zeros_like(lon)), axis=1)
        tangents = np.zeros_like(directions)
        tangents[:, 2] = -np.r_[branch, edge_branch]
        apex, rim = np.split(directions, [len(tau)])
        tangent, rim_tangent = np.split(tangents, [len(tau)])
        q = np.sqrt(1 - tau**2)
        p = tau
        outward = 3 * tau[:, None] * normal + tangent
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    return (normal, outward, apex, tangent, q, p), rim, rim_tangent


def _lobe_integral(basis, arc, t, weights):
    """Return the path integral referenced to each launch radius."""
    p = arc[-1]
    # z=1-u decreases towards infinity. Grade near its lower end
    # to resolve the inverse radius for grazing tubes.
    end = p[:, None] / np.sqrt(1 + p[:, None] ** 2)
    z = end + (1 - end) * t**4
    direction, derivative = _arc_coordinates(*arc, 1 - z)
    derivative *= (4 * (1 - end) * t**3)[..., None]
    inverse = 1 - p[:, None] ** 2 * (1 - z**2) / z**2
    return _path_integral(basis, direction, derivative, inverse, weights)


def gap_return_integrals(field, upper, basis, *, nodes=None, separate_lobes=False):
    """Return dimensionless rotational moments on both upper grids.

    For separate lobes let a be the auxiliary apex radius, R the
    crossing radius, s = 1 - R/r. Advance along the auxiliary arc to
    radius rho with (a-R)/(a-rho) affine in s. Match d rho/dr = 1
    at launch. The resulting arc parameter is 1-p/sqrt(p²+s),
    p² = 1-R/a. Each side of the rim has a radial limiting path.
    Otherwise continue the entire arc by its apex tangent ray.
    """
    if nodes is None:
        nodes = max(48 if separate_lobes else 24, int(np.max(basis.n)) + 8)
    t, weights = np.polynomial.legendre.leggauss(nodes)
    t, weights = (t + 1) / 2, weights / 2
    paths, rim, rim_tangent = _return_geometry(field, upper)
    count = len(upper["tau"])
    degree = np.asarray(basis.n)
    block = max(1, 2**18 // (nodes * degree.size))
    edge = np.zeros((len(rim), degree.size))
    if not separate_lobes:
        for start in range(0, len(rim), block):
            rows = slice(start, start + block)
            edge[rows] = _apex_tail(basis, rim[rows], rim_tangent[rows], t, weights)
    bulk = np.empty((count, degree.size))
    for start in range(0, count, block):
        rows = slice(start, start + block)
        arc = tuple(a[rows] for a in paths)
        _, _, apex, tangent, q, p = arc
        if separate_lobes:
            bulk[rows] = _lobe_integral(basis, arc, t, weights)
        else:
            direction, derivative = _arc_coordinates(*arc, t[None, :])
            inverse = q[:, None] ** 2 + p[:, None] ** 2 * (1 - t) ** 2
            moment = _path_integral(basis, direction, derivative, inverse, weights)
            if getattr(field, "traced", False):
                tail = _apex_tail(basis, apex, tangent, t, weights)
            else:
                columns = len(rim) // 2
                index = np.arange(start, start + len(moment)) % columns
                tail = edge[index + columns * (upper["branch"][rows] > 0)]
            bulk[rows] = moment + q[:, None] ** (2 * degree) * tail
    return bulk, edge


def gap_return_moments(upper, bulk, edge):
    """Moments of the return against -rhat x grad_Omega Y (A/m).

    The last closed line stays inside. Include both one-sided edge
    currents and use the same quadrature for the voltage dual.
    """
    return (
        (upper["jr"] * upper["area"]) @ bulk
        + (upper["edge_current"] * upper["sheet_weight"]) @ edge
    ) / upper["radius"]
