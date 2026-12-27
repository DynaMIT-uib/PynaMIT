"""Stationary open flux per radian of apex longitude.

The last returning tube is shared by the two footprints. The internal
main field supplies a tube chart, not the connectivity of the actual
magnetosphere. The prescribed flux and boundary must use that chart.
"""

from dataclasses import dataclass

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism.field_lines import (
    TracedMainField,
    _runge_kutta,
    apex_latitude,
    apex_surface,
    outer_radius_from_flux,
)


def _apex(field, radius, longitude):
    """Position (m) and flux density (Wb/m/rad) on the apex surface."""
    if field.kind == "dipole":
        phi = np.radians(longitude)
        e = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
        return radius[:, None] * e, field.B0 * EARTH_RADIUS_M**3 / radius**2
    if field.kind != "igrf":
        raise ValueError("Open flux requires an axial dipole or traced IGRF.")
    if not getattr(field, "traced", False):
        field = TracedMainField(field, EARTH_RADIUS_M + 1e3 * field.apex.refh)
    return apex_surface(field, radius, longitude)


def open_flux_per_longitude(field, apex_radius, longitude, *, nodes=16):
    """Give q(phi) in Wb/rad for radii (m) and longitudes (deg).

    Integrate the background flux of all tubes with apex beyond the
    specified one, in x = L_b / L. The dipole limit is M / L_b.
    """
    radius, phi = np.broadcast_arrays(np.asarray(apex_radius, float), np.asarray(longitude, float))
    if not (np.all(np.isfinite(phi)) and np.all(np.isfinite(radius) & (radius > 0))):
        raise ValueError("Supply finite longitude and positive finite apex radius.")
    if field.kind == "dipole":
        return field.B0 * EARTH_RADIUS_M**3 / radius
    z, w = np.polynomial.legendre.leggauss(nodes)
    x = (1 + z[:, None]) / 2
    r = radius.ravel() / x
    _, jac = _apex(field, r.ravel(), np.tile(phi.ravel(), nodes))
    return ((w / 2) @ (jac.reshape(r.shape) * r / x)).reshape(radius.shape)


def last_returning_apex(field, inner_radius, flux, longitude):
    """Invert the positive one-cap flux density (Wb/rad) at each degree.

    No interpolation or clipping of inferred connectivity. Use the same
    apex-radius boundary (m) for both polarities. IGRF requires one
    regular apex per tube and the reference height at the inner sphere.
    """
    ri = float(inner_radius)
    q, phi = np.broadcast_arrays(np.asarray(flux, float), np.asarray(longitude, float))
    if not (np.isfinite(ri) and ri > 0 and np.all(np.isfinite(q) & (q > 0))):
        raise ValueError("Supply positive finite open flux in Wb/rad and inner radius in m.")
    if field.kind == "igrf" and not np.isclose(
        ri, EARTH_RADIUS_M + 1e3 * field.apex.refh, rtol=1e-12
    ):
        raise ValueError("IGRF reference height must be at the footprints.")
    if field.kind == "igrf" and not getattr(field, "traced", False):
        field = TracedMainField(field, ri)
    limit = open_flux_per_longitude(field, ri, phi)
    if np.any(q >= limit):
        raise ValueError("Each longitude must retain a nonempty closed belt.")
    r = ri * limit / q
    if field.kind == "dipole":
        return r
    # Newton in inverse radius. The derivative follows from the
    # lower limit of the flux integral and tends to a constant.
    for _ in range(10):
        error = open_flux_per_longitude(field, r, phi) - q
        if np.max(abs(error / q)) < 2e-11:
            return r
        _, density = _apex(field, r.ravel(), phi.ravel())
        x = 1 / r - error / (density.reshape(r.shape) * r**2)
        if not np.all((x > 0) & (x < 1 / ri)):
            raise ValueError("Flux inversion left the regular apex branch.")
        r = 1 / x
    raise ArithmeticError("Open flux inversion did not converge.")


@dataclass(frozen=True)
class _ApexRim:
    """One inversion for the chart, current basis and cut."""

    longitude: np.ndarray
    radius: np.ndarray
    density: np.ndarray
    total: float

    @property
    def reference_radius(self):
        """Common polar radius of the linear continuation, in m."""
        return float(np.mean(self.radius))

    @property
    def spherical(self):
        """Allow inversion roundoff at both ends of the range."""
        return np.ptp(self.radius) <= 5e-11 * self.reference_radius


def _apex_rim(field, inner_radius, flux, *, sphere_columns=None):
    """Resolve a one-cap flux profile or a sphere with given total.

    A scalar only determines the radius within the spherical family.
    A profile specifies the last tube independently at each longitude.
    Use the same calculation for both footprints.
    """
    if isinstance(flux, _ApexRim):
        return flux
    q = np.asarray(flux, float)
    if q.ndim == 0 and sphere_columns is not None:
        radius = outer_radius_from_flux(field, inner_radius, q)
        phi = np.arange(sphere_columns) * (360 / sphere_columns)
        r = np.full_like(phi, radius)
        return _ApexRim(phi, r, open_flux_per_longitude(field, r, phi), float(q))
    if q.ndim != 1 or len(q) < 5:
        raise ValueError("Supply a resolved 1D longitude grid of open flux in Wb/rad.")
    phi = np.arange(len(q)) * (360 / len(q))
    radius = last_returning_apex(field, inner_radius, q, phi)
    return _ApexRim(phi, radius, q.copy(), float(2 * np.pi * q.mean()))


def _descend(field, apex, radius, side, *, return_length=False):
    """Follow the selected IGRF legs down to individual radii.

    Starting at the known maximum avoids losing the two crossings of
    an almost grazing tube. The northern field points into the Earth.
    Optionally return arc lengths in m from the apex to the crossing.
    """
    position = apex.copy()
    active = np.arange(len(radius))
    hi = np.empty_like(radius)
    if return_length:
        length = np.zeros_like(radius)
    for _ in range(10000):
        x = position[active]
        step = field.step * np.linalg.norm(x, axis=1)
        trial = _runge_kutta(field, x, side[active], step)
        arrived = np.linalg.norm(trial, axis=1) <= radius[active]
        hi[active[arrived]] = step[arrived]
        active = active[~arrived]
        if return_length:
            length[active] += step[~arrived]
        position[active] = trial[~arrived]
        if not active.size:
            break
    else:
        raise ArithmeticError("Failed to descend from the IGRF apex to the boundary.")
    lo = np.zeros_like(radius)
    for _ in range(32):
        mid = (hi + lo) / 2
        z = _runge_kutta(field, position, side, mid)
        above = np.linalg.norm(z, axis=1) > radius
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return (z, length + mid) if return_length else z


def tube_crossing_radius(polar, equatorial, apex, shape_power):
    """Solve r = polar + (equatorial - polar) (r/apex)^k in metres.

    Use k=1 for the affine continuation in dipole flux and k=2
    to test a different continuation with exactly the same rim.
    """
    spread = equatorial - polar
    if shape_power == 1:
        return polar / (1 - spread / apex)
    if shape_power != 2 or np.any(equatorial >= 2 * polar):
        raise ValueError("Use power 1 or a regular quadratic cut with L_b < 2 R0.")
    return 2 * polar / (1 + np.sqrt(1 - 4 * polar * spread / apex**2))


def open_tube_surface(field, inner_radius, flux, *, rows=24, shape_power=1, rule=None):
    """Sample the termination and the two one-sided rims in Cartesian m.

    Supply q in Wb/rad at equally spaced apex longitudes starting at
    zero. A single prescribed transition L_b(phi) separates returning
    and open tubes. The surface rule on each open tube is

        1/R - 1/L = (1 - L_b/L) / R0,    R0 = mean(L_b).

    The optional rule supplies increasing interior nodes and positive
    weights in t = 2 asin(tau) / pi on [0, 1]. A rule with axes
    (rows, longitude) can follow a fixed internal contour.
    This static geometric choice gives a common polar radius and keeps
    the termination tangent to the last returning line. In a dipole,
    R = R0 + (L_b - R0) sin²(theta). Require a regular star-shaped map.
    """
    if not isinstance(rows, (int, np.integer)) or rows < 4:
        raise ValueError("Supply at least four rows per cap.")
    if field.kind == "igrf" and not getattr(field, "traced", False):
        field = TracedMainField(field, inner_radius)
    resolved = _apex_rim(field, inner_radius, flux)
    phi, rim = resolved.longitude, resolved.radius
    r0 = resolved.reference_radius
    xyz, density = _apex(field, rim, phi)
    # Use the same footprint coordinate as the spherical cap profiles.
    # Integrate in asin(tau) to resolve smooth Cartesian polar slopes.
    if rule is None:
        z, w = np.polynomial.legendre.leggauss(rows)
        t = np.pi / 4 * (1 + z)
    else:
        nodes, weights = map(np.asarray, rule)
        if (
            nodes.shape not in ((rows,), (rows, len(phi)))
            or weights.shape != nodes.shape
            or not np.all((nodes > 0) & (nodes < 1))
            or not np.all(np.diff(nodes, axis=0) > 0)
            or not np.all(weights > 0)
            or not np.allclose(weights.sum(axis=0), 1.0)
        ):
            raise ValueError("Supply an ordered quadrature on [0, 1] with unit weight.")
        t, w = np.pi / 2 * nodes, 2 * weights
    tau = np.sin(t)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M if field.kind == "igrf" else 0.0
    scale = rim + offset
    angle = t.reshape(rows, -1)
    rise = scale * np.tan(angle) ** 2
    height = rim + rise
    if shape_power == 1:
        radius = r0 * height / (r0 + rise)
        p = np.sqrt(rise / (r0 + rise))
    else:
        radius = tube_crossing_radius(r0, rim, height, shape_power)
        p = np.sqrt(1 - radius / height)
    apex, jac = _apex(field, height.ravel(), np.tile(phi, rows))
    angular_weight = (np.pi / 4 * w * np.cos(t)).reshape(rows, -1) * (2 * np.pi / len(phi))
    derivative = 2 * scale * (tau / np.cos(t) ** 4).reshape(rows, -1)
    dflux = jac.reshape(height.shape) * derivative * angular_weight
    side = np.repeat([-1.0, 1.0], height.size)
    if field.kind == "dipole":
        unit = apex / height.reshape(-1, 1)
        unit *= np.sqrt(radius / height).reshape(-1, 1)
        points = np.tile(unit, (2, 1))
        points[:, 2] = side * np.tile(p.ravel(), 2)
        points *= np.tile(radius.ravel(), 2)[:, None]
    else:
        points = _descend(field, np.tile(apex, (2, 1)), np.tile(radius.ravel(), 2), side)
    return dict(
        shape_power=shape_power,
        reference_radius=r0,
        rim_radius=rim,
        rim_latitude=apex_latitude(field, rim, inner_radius),
        rim_position=xyz,
        rim_flux_density=density,
        longitude_deg=phi,
        latitude_nodes=t,
        tau=tau,
        side=side,
        flux_weight=dflux,
        label_weight=np.broadcast_to(angular_weight, height.shape),
        position=points,
        radius=np.tile(radius.ravel(), 2),
        crossing=np.tile(p.ravel(), 2),
        apex_position=np.tile(apex, (2, 1)),
    )
