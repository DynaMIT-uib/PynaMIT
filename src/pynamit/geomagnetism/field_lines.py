"""Field-line connectivity between the ionosphere and an upper sphere.

A field line through a footprint on the inner sphere reaches the outer
sphere if and only if its apex radius is at least the outer radius.
The magnetic latitude ``lat`` of the footprint labels the field line:

* centered dipoles: the apex radius is ``R_I / cos(lat)**2``, with the
  centered-dipole latitude on the inner sphere ``R_I``;
* IGRF: ``lat`` is modified-apex latitude at the reference height
  ``h_R`` (Richmond, 1995). ApexPy's apex height is
  ``(R_A + h_R) / cos(lat)**2 - R_A``, with its Earth radius ``R_A``.
  MainField places a height ``h`` at radius ``EARTH_RADIUS_M + h``.

Both are monotonic in ``|lat|``. The separatrix footprint is therefore
a circle of constant magnetic latitude, and the footprint domains
(closed band, northern and southern caps) have the same topology for
every main field. A dipole and IGRF differ only through ``MainField``.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism.main_field import is_dipole_kind


def footprint_open_flux(main_field, inner_radius, latitude, longitude):
    """One-cap flux (Wb) through a polygon in model degrees.

    Vertices are joined by shorter great-circle arcs on the sphere.
    The contour must bound one polarity and be star shaped about the
    normalized mean of the vertices. Triangulate from that direction
    using the Jacobian of radial projection. Refine the contour to
    check the discretization of a curved edge. This gives the flux of
    a supplied contour, without trying to locate it from the FAC.
    """
    radius = float(inner_radius)
    lat, lon = np.asarray(latitude, float), np.asarray(longitude, float)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Supply a positive footprint radius in metres.")
    if (
        lat.ndim != 1
        or lat.size < 3
        or lon.shape != lat.shape
        or not np.isfinite(lon).all()
        or not np.isfinite(lat).all()
        or np.any(abs(lat) > 90)
    ):
        raise ValueError("Supply matching finite latitude and longitude vectors in degrees.")
    lat, lon = np.radians(lat), np.radians(lon)
    points = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    if np.linalg.norm(points[0] - points[-1]) < 1.0e-13:
        points = points[:-1]
    center = points.mean(axis=0)
    if np.any(points @ center <= 0):
        raise ValueError("The polar contour must lie within one hemisphere about its centre.")
    center /= np.linalg.norm(center)
    end = np.roll(points, -1, axis=0)
    determinant = np.cross(points, end) @ center
    dot = np.sum(points * end, axis=1) - (points @ center) * (end @ center)
    turn = np.arctan2(determinant, dot)
    if not ((np.all(turn > 0) or np.all(turn < 0)) and np.isclose(abs(turn.sum()), 2 * np.pi)):
        raise ValueError("Require one ordered star-shaped polar contour.")
    z, w = np.polynomial.legendre.leggauss(8)
    u = (z[:, None, None, None] + 1) / 2
    v = (z[None, :, None, None] + 1) / 2
    p = (1 - u) * center + u * ((1 - v) * points + v * end)
    norm = np.linalg.norm(p, axis=-1)
    theta = np.degrees(np.arccos(np.clip(p[..., 2] / norm, -1.0, 1.0)))
    phi = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    Br = np.asarray(main_field.field_components(radius, theta, phi)[0])
    if not np.isfinite(Br).all() or Br.min() < 0 < Br.max():
        raise ValueError("The supplied polar cap must have a single magnetic polarity.")
    dOmega = u[..., 0] * determinant / norm**3
    return float(abs(np.einsum("i,j,ijk->", w, w, dOmega * Br)) * radius**2 / 4)


def polar_cap_flux(main_field, outer_radius):
    """Unsigned flux of one cap (Wb) through a spherical cut.

    Assume each exiting leg crosses the sphere once, with two polarity
    regions. By flux conservation the cap carries half the unsigned
    flux through that sphere. The field is the static background.
    This does not decide which flux tubes reconnect.
    """
    from scipy.optimize import newton

    r = float(outer_radius)
    if not np.isfinite(r) or r <= 0:
        raise ValueError("Supply a finite positive outer radius in metres.")
    if is_dipole_kind(main_field.kind):
        return 2 * np.pi * main_field.B0 * EARTH_RADIUS_M**3 / r
    if main_field.kind != "igrf":
        raise ValueError("Polar cap flux requires a dipole or IGRF.")

    # Split at the polarity reversal. Sampling
    # |Br| on an unsplit grid would introduce a moving quadrature kink.
    phi = np.arange(48) * 360 / 48

    def radial(theta):
        return np.asarray(main_field.field_components(r, np.degrees(theta), phi)[0])

    cut = newton(radial, np.full(phi.shape, np.pi / 2), tol=1e-11)
    if np.any((cut <= 0) | (cut >= np.pi)) or not np.isfinite(cut).all():
        raise ValueError("Could not locate the two polarities of the upper sphere.")
    z, w = np.polynomial.legendre.leggauss(24)
    flux = []
    for a, b in ((0.0, cut), (cut, np.pi)):
        theta = a + (b - a) * (1 + z[:, None]) / 2
        Br = radial(theta)
        if Br.min() < 0 < Br.max():
            raise ValueError("Expected one polarity reversal per IGRF meridian.")
        flux.append(np.pi * r**2 * np.mean((b - a) * (w @ (Br * np.sin(theta)))))
    if not np.isclose(flux[0], -flux[1], rtol=1e-7):
        raise ValueError("Upper polarities disagree in magnetic flux.")
    return (abs(flux[0]) + abs(flux[1])) / 2


def outer_radius_from_flux(main_field, inner_radius, open_flux):
    """Find the radius (m) enclosing one-cap flux (Wb).

    Invert the monotone branch for a dipole or Earth's internal field.
    This is the equivalent size in the apex-height family, not a fit to
    the local-time dependence of an observed contour.
    """
    from scipy.optimize import brentq

    ri, target = float(inner_radius), float(open_flux)
    if not (np.isfinite(ri) and np.isfinite(target) and min(ri, target) > 0):
        raise ValueError("Supply a positive inner radius in m and one-cap flux in Wb.")
    maximum = polar_cap_flux(main_field, ri)
    if target >= maximum:
        raise ValueError("Open flux must leave a nonempty closed belt.")
    estimate = ri * (maximum / target)
    if is_dipole_kind(main_field.kind):
        return estimate

    def residual(radius):
        return polar_cap_flux(main_field, radius) - target

    return brentq(residual, ri, 2 * estimate, rtol=1e-10)


def separatrix_magnetic_latitude(main_field, inner_radius, outer_radius):
    """Return the separatrix footprint's magnetic latitude in degrees.

    Field lines through footprints poleward of it on the inner sphere
    reach the outer sphere; equatorward ones close below it. Radii are
    in metres. For IGRF the inner sphere must be the apex reference
    sphere of ``main_field``.
    """
    inner_radius, outer_radius = float(inner_radius), float(outer_radius)
    if is_dipole_kind(main_field.kind):
        reference, apex = inner_radius, outer_radius
    elif main_field.kind == "igrf":
        reference_radius = EARTH_RADIUS_M + 1e3 * main_field.apex.refh
        if not np.isclose(inner_radius, reference_radius, rtol=1e-12, atol=0.0):
            raise ValueError("For IGRF the inner sphere must be at the apex reference height.")
        # km: R_A + h_R, and R_A + apex height of the outer sphere.
        reference = main_field.apex.RE + main_field.apex.refh
        apex = main_field.apex.RE + 1e-3 * (outer_radius - EARTH_RADIUS_M)
    else:
        raise ValueError(f"A {main_field.kind!r} main field has no closed field lines.")
    if not 0.0 < reference < apex:
        raise ValueError("The outer sphere must lie above the inner sphere.")
    return float(np.degrees(np.arccos(np.sqrt(reference / apex))))


def crossing_cosine(magnetic_latitude, separatrix_latitude):
    """Return the cap coordinate ``tau`` of footprint latitudes.

    ``tau = sqrt(1 - cos(lat)**2 / cos(lat_sep)**2)``, with latitudes
    in degrees, is 0 on the separatrix footprint, 1 at the magnetic
    pole and NaN on closed footprints. It is ``|sin|`` of the latitude
    at which the field line crosses the outer sphere: centered-dipole
    latitude for dipoles, quasi-dipole latitude for IGRF.
    """
    ratio = np.cos(np.deg2rad(magnetic_latitude)) / np.cos(np.deg2rad(separatrix_latitude))
    value = 1.0 - ratio**2
    return np.sqrt(np.where(value >= 0.0, value, np.nan))


def footprint_connectivity(main_field, grid, inner_radius, outer_radius):
    """Label inner-sphere footprints ``closed``, ``north`` or ``south``.

    ``north`` and ``south`` mark footprints whose field lines reach the
    outer sphere, in the northern and southern magnetic hemispheres.
    """
    separatrix = separatrix_magnetic_latitude(main_field, inner_radius, outer_radius)
    latitude = np.asarray(main_field.magnetic_latitude(inner_radius, grid.theta, grid.phi))
    hemisphere = np.where(latitude >= 0.0, "north", "south")
    return np.where(np.abs(latitude) < separatrix, "closed", hemisphere)


def upper_crossings(main_field, grid, inner_radius, outer_radius):
    """Map upper-connected footprints to the outer sphere.

    Returns the crossing grid on the outer sphere and the ratio
    ``Br(outer) / Br(inner)`` for each footprint. The crossing weights
    conserve magnetic flux tube by tube,

        Br(inner) R_inner**2 w_inner = Br(outer) R_outer**2 w_outer,

    so a field-aligned current transfers exactly as
    ``jr(outer) = jr(inner) * ratio``.
    """
    theta, phi = main_field.map_along_field_lines(
        r_dest=float(outer_radius), r=float(inner_radius), theta=grid.theta, phi=grid.phi
    )
    theta, phi = np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    if not np.all(np.isfinite(theta) & np.isfinite(phi)):
        raise ValueError("Some footprints do not reach the outer sphere.")
    inner_Br = np.asarray(main_field.evaluate(grid, inner_radius))[0]
    probe = SphericalGrid(theta=theta, phi=phi)
    outer_Br = np.asarray(main_field.evaluate(probe, outer_radius))[0]
    if np.any(inner_Br * outer_Br <= 0.0):
        raise ValueError("Br must keep its sign between a footprint and its crossing.")
    ratio = outer_Br / inner_Br
    weights = (
        np.asarray(grid.area_weights) * (float(inner_radius) / float(outer_radius)) ** 2 / ratio
    )
    return SphericalGrid(theta=theta, phi=phi, area_weights=weights), ratio


def _unit_field(main_field, position):
    """Return the unit field vector at Cartesian positions (n, 3)."""
    radius = np.linalg.norm(position, axis=1)
    theta = np.arccos(np.clip(position[:, 2] / radius, -1.0, 1.0))
    phi = np.arctan2(position[:, 1], position[:, 0])
    Br, Btheta, Bphi = (
        np.asarray(component, dtype=float).reshape(-1)
        for component in main_field.field_components(radius, np.rad2deg(theta), np.rad2deg(phi))
    )
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    field = np.stack(
        (
            Br * st * cp + Btheta * ct * cp - Bphi * sp,
            Br * st * sp + Btheta * ct * sp + Bphi * cp,
            Br * ct - Btheta * st,
        ),
        axis=1,
    )
    return field / np.linalg.norm(field, axis=1, keepdims=True)


def _runge_kutta(main_field, position, direction, length, *, displacement=False):
    """Take one RK4 step along the field, optionally returning dx."""
    h = length[:, None]
    s = direction[:, None]
    k1 = s * _unit_field(main_field, position)
    k2 = s * _unit_field(main_field, position + 0.5 * h * k1)
    k3 = s * _unit_field(main_field, position + 0.5 * h * k2)
    k4 = s * _unit_field(main_field, position + h * k3)
    dx = h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return dx if displacement else position + dx


def trace_field_lines(main_field, r_dest, r, theta, phi, *, step=1e-2, max_steps=20000):
    """Return the first crossing of a sphere along traced field lines.

    Integrates ``dx/ds = s B/|B|`` in the field that ``main_field``
    evaluates (``field_components``), with the classical Runge-Kutta
    method in Cartesian coordinates, from (r, theta, phi) (m, degrees)
    to the first crossing of the sphere of radius ``r_dest``. The sign
    s makes r grow initially when ``r_dest >= r`` and shrink otherwise;
    with ``r_dest == r`` the line runs over its apex and back down,
    giving the conjugate point. The step is ``step`` times the local
    radius, and the last step is refined by bisection to the sphere.
    Unlike ``map_along_field_lines`` this uses the field of the
    electromagnetic equations itself, so mapped currents conserve flux
    exactly in that field.

    Parameters
    ----------
    main_field : MainField
        Background field.
    r_dest : float
        Radius of the destination sphere in metres.
    r, theta, phi : array-like
        Start radius (m), colatitude and longitude (degrees).
    step : float, optional
        Step length relative to the local radius. The default gives
        dipole footprints to about 1e-8 degrees.
    max_steps : int, optional
        Steps after which unfinished lines give NaN.

    Returns
    -------
    theta_out, phi_out : ndarray
        Colatitude and longitude (degrees) of the crossings. Lines that
        turn back or fall below the start before reaching the sphere
        give NaN.
    """
    r, theta, phi = np.broadcast_arrays(
        np.asarray(r, dtype=float), np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    )
    shape = r.shape
    r, t, p = r.ravel(), np.deg2rad(theta.ravel()), np.deg2rad(phi.ravel())
    r_dest = float(r_dest)
    position = np.stack((r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)), 1)
    radial = np.sum(_unit_field(main_field, position) * position, axis=1) / r
    upward = r_dest >= r
    if np.any(radial == 0.0):
        raise ValueError("A start point lies at a field-line apex; choose its hemisphere.")
    direction = np.where(upward, np.sign(radial), -np.sign(radial))
    conjugate = np.isclose(r_dest, r, rtol=1e-12, atol=0.0)
    left = ~conjugate
    # Lines that rise to r_dest may pass their apex between two steps:
    # they stop there and are decided from the refined apex.
    rising_mode = upward & ~conjugate
    before = np.full(position.shape, np.nan)
    lengths = np.full(r.size, np.nan)
    apexed = np.zeros(r.size, dtype=bool)
    active = np.ones(r.size, dtype=bool)
    for _ in range(int(max_steps)):
        index = np.flatnonzero(active)
        if index.size == 0:
            break
        x = position[index]
        length = step * np.linalg.norm(x, axis=1)
        new = _runge_kutta(main_field, x, direction[index], length)
        radius = np.linalg.norm(new, axis=1)
        left[index] |= radius > r[index] * (1.0 + 1e-9)
        crossed = np.where(rising_mode[index], radius >= r_dest, radius <= r_dest)
        crossed &= left[index]
        passed = np.zeros(index.size, dtype=bool)
        check = rising_mode[index] & ~crossed
        if np.any(check):
            rate = np.sum(_unit_field(main_field, new[check]) * new[check], axis=1)
            passed[check] = direction[index][check] * rate <= 0.0
        lost = ~crossed & ~passed & (radius < np.minimum(r[index], r_dest) * (1.0 - 2.0 * step))
        stop = crossed | passed
        before[index[stop]] = x[stop]
        lengths[index[stop]] = length[stop]
        apexed[index[passed]] = True
        active[index[stop | lost]] = False
        position[index] = new
    upper = np.ones(r.size)
    candidates = np.flatnonzero(apexed)
    if candidates.size:
        # The apex in the last step: bisection on the sign of dr/ds.
        x0, h, s = before[candidates], lengths[candidates], direction[candidates]
        low, high = np.zeros(candidates.size), np.ones(candidates.size)
        for _ in range(20):
            middle = 0.5 * (low + high)
            trial = _runge_kutta(main_field, x0, s, middle * h)
            rising = s * np.sum(_unit_field(main_field, trial) * trial, axis=1) > 0.0
            low, high = np.where(rising, middle, low), np.where(rising, high, middle)
        top = np.linalg.norm(_runge_kutta(main_field, x0, s, low * h), axis=1)
        upper[candidates] = low
        missed = candidates[top < r_dest]
        lengths[missed] = np.nan
    # Refine all crossings together: bisect the last step's fraction.
    out = np.full(position.shape, np.nan)
    done = np.flatnonzero(np.isfinite(lengths))
    if done.size:
        x0, h, s = before[done], lengths[done], direction[done]
        above = np.linalg.norm(x0, axis=1) > r_dest
        lower, high = np.zeros(done.size), upper[done].copy()
        for _ in range(32):
            middle = 0.5 * (lower + high)
            trial = np.linalg.norm(_runge_kutta(main_field, x0, s, middle * h), axis=1)
            same = (trial > r_dest) == above
            lower = np.where(same, middle, lower)
            high = np.where(same, high, middle)
        out[done] = _runge_kutta(main_field, x0, s, high * h)
    radius = np.linalg.norm(out, axis=1)
    theta_out = np.rad2deg(np.arccos(np.clip(out[:, 2] / radius, -1.0, 1.0)))
    phi_out = np.rad2deg(np.arctan2(out[:, 1], out[:, 0])) % 360.0
    return theta_out.reshape(shape), phi_out.reshape(shape)


def trace_apex(main_field, r, theta, phi, *, step=1e-2, max_steps=20000):
    """Return the apex of the field lines through the given points.

    Traces from (r, theta, phi) (m, degrees) in the field that
    ``main_field`` evaluates, in the direction in which r grows, to the
    point of largest radius, refined by bisection on the sign of dr/ds
    within the last step. Steps as in ``trace_field_lines``.

    Returns
    -------
    radius : ndarray
        Apex radius in metres (NaN for lines unfinished after
        ``max_steps``).
    theta, phi : ndarray
        Colatitude and longitude (degrees) of the apex.
    """
    r, theta, phi = np.broadcast_arrays(
        np.asarray(r, dtype=float), np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    )
    shape = r.shape
    r, t, p = r.ravel(), np.deg2rad(theta.ravel()), np.deg2rad(phi.ravel())
    position = np.stack((r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)), 1)
    radial = np.sum(_unit_field(main_field, position) * position, axis=1)
    direction = np.where(radial >= 0.0, 1.0, -1.0)
    before = np.full(position.shape, np.nan)
    lengths = np.full(r.size, np.nan)
    active = np.ones(r.size, dtype=bool)
    for _ in range(int(max_steps)):
        index = np.flatnonzero(active)
        if index.size == 0:
            break
        x = position[index]
        length = step * np.linalg.norm(x, axis=1)
        new = _runge_kutta(main_field, x, direction[index], length)
        rising = direction[index] * np.sum(_unit_field(main_field, new) * new, axis=1) > 0.0
        passed = ~rising
        before[index[passed]] = x[passed]
        lengths[index[passed]] = length[passed]
        active[index[passed]] = False
        position[index] = new
    apex = np.full(position.shape, np.nan)
    done = np.flatnonzero(np.isfinite(lengths))
    if done.size:
        x0, h, s = before[done], lengths[done], direction[done]
        lower, upper = np.zeros(done.size), np.ones(done.size)
        # Br vanishes at the apex. Interpolate its zero inside the
        # final bracket so a near-tangent crossing retains the
        # direction of the field even when its radial drop is zero.
        left = s * np.sum(_unit_field(main_field, x0) * x0, axis=1)
        right = s * np.sum(_unit_field(main_field, position[done]) * position[done], axis=1)
        for _ in range(18):
            middle = 0.5 * (lower + upper)
            trial = _runge_kutta(main_field, x0, s, middle * h)
            radial = s * np.sum(_unit_field(main_field, trial) * trial, axis=1)
            rising = radial > 0.0
            lower = np.where(rising, middle, lower)
            upper = np.where(rising, upper, middle)
            left = np.where(rising, radial, left)
            right = np.where(rising, right, radial)
        zero = lower + (upper - lower) * left / (left - right)
        apex[done] = _runge_kutta(main_field, x0, s, zero * h)
    radius = np.linalg.norm(apex, axis=1)
    theta_out = np.rad2deg(np.arccos(np.clip(apex[:, 2] / radius, -1.0, 1.0)))
    phi_out = np.rad2deg(np.arctan2(apex[:, 1], apex[:, 0])) % 360.0
    return radius.reshape(shape), theta_out.reshape(shape), phi_out.reshape(shape)


def apex_latitude(main_field, apex_radius, inner_radius):
    """Return the magnetic latitude label (degrees) of apex radii (m).

    The convention of ``separatrix_magnetic_latitude``. Centered
    dipoles: ``cos(lat)**2 = R_I / L``. IGRF: modified-apex latitude
    from the apex height h_A,
    ``cos(lat)**2 = (R_A + h_R) / (R_A + h_A)``, with ApexPy's R_A and
    h_R. Labels from traced apexes thus keep the separatrix footprint at
    ``separatrix_magnetic_latitude`` and the footprint domains as they
    are.
    """
    apex_radius = np.asarray(apex_radius, dtype=float)
    if is_dipole_kind(main_field.kind):
        ratio = float(inner_radius) / apex_radius
    elif main_field.kind == "igrf":
        reference = main_field.apex.RE + main_field.apex.refh
        ratio = reference / (main_field.apex.RE + 1e-3 * (apex_radius - EARTH_RADIUS_M))
    else:
        raise ValueError(f"A {main_field.kind!r} main field has no closed field lines.")
    return np.degrees(np.arccos(np.sqrt(np.clip(ratio, 0.0, 1.0))))


def _apex_field(field, radius, theta, phi):
    """Return the unit radial vector and B in the dipole frame."""
    s, c = np.sin(theta), np.cos(theta)
    u, v = np.cos(phi), np.sin(phi)
    radial = np.column_stack((s * u, s * v, c)) @ field.frame
    south = np.column_stack((c * u, c * v, -s)) @ field.frame
    east = np.cross(radial, south)
    grid = SphericalGrid(
        theta=np.rad2deg(np.arctan2(np.hypot(radial[:, 0], radial[:, 1]), radial[:, 2])),
        phi=np.rad2deg(np.arctan2(radial[:, 1], radial[:, 0])) % 360,
    )
    br, bt, bp = field.field_components(radius, grid.theta, grid.phi)
    p = np.deg2rad(grid.phi)
    e = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    horizontal = bt[:, None] * np.cross(e, radial) + bp[:, None] * e
    return radial, br, np.sum(south * horizontal, axis=1), np.sum(east * horizontal, axis=1)


def apex_surface(field, radius, longitude):
    """Find B_r = 0 and the flux per metre of apex height and radian.

    At paired apex radii (m) and dipole longitudes (degrees),
    solve for the dipole colatitude theta at which B_r = 0.
    Return Cartesian positions (m) in the model frame and positive
    flux (Wb per metre per radian). Require a single transverse
    maximum along each line and a regular longitude chart.
    The normal area vector per dr_a dphi is
    r_a (theta_phi e_phi - sin(theta) e_theta + ... e_r).
    Its radial term drops out of the magnetic flux.
    """
    radius, longitude = np.broadcast_arrays(np.asarray(radius, dtype=float), longitude)
    if radius.ndim != 1:
        raise ValueError("Supply one-dimensional apex radii and longitudes.")
    phi = np.deg2rad(longitude)
    theta = np.full_like(phi, np.pi / 2)
    delta = 1e-5
    for _ in range(10):
        radial, br, bt, bp = _apex_field(field, radius, theta, phi)
        plus = _apex_field(field, radius, theta + delta, phi)[1]
        minus = _apex_field(field, radius, theta - delta, phi)[1]
        derivative = (plus - minus) / (2 * delta)
        if np.all(abs(br) <= 2e-14 * np.hypot(bt, bp)):
            break
        theta -= br / derivative
    else:
        raise ValueError("Apex latitude did not converge.")
    plus = _apex_field(field, radius, theta, phi + delta)[1]
    minus = _apex_field(field, radius, theta, phi - delta)[1]
    slope = -(plus - minus) / (2 * delta * derivative)
    flux = radius * (bp * slope - bt * np.sin(theta))
    if not np.all(flux > 0):
        raise ValueError("Apex flux has the wrong orientation.")
    return radius[:, None] * radial, flux


def _dipole_frame(main_field):
    """Return the rows x, y, z of the centered-dipole frame (3, 3).

    z points to the northern geomagnetic pole of the field's degree-1
    part, projected exactly from B_r on a Gauss grid at the Earth's
    surface (degrees up to 30 drop out); the prime meridian contains the
    geographic south pole.
    """
    nodes, weights = np.polynomial.legendre.leggauss(16)
    longitude = np.arange(32) * (2.0 * np.pi / 32)
    t, p = np.meshgrid(np.arccos(nodes), longitude, indexing="ij")
    Br = main_field.field_components(EARTH_RADIUS_M, np.rad2deg(t).ravel(), np.rad2deg(p).ravel())
    Br = np.asarray(Br[0], dtype=float).reshape(t.shape) * weights[:, None]
    unit = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
    moment = np.einsum("cij,ij->c", unit, Br)
    z = -moment / np.linalg.norm(moment)
    y = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(y) < 1e-12:  # axial dipole: geographic longitude
        y = np.array([0.0, 1.0, 0.0])
    y = y / np.linalg.norm(y)
    return np.vstack((np.cross(y, z), y, z))


class TracedMainField:
    """A main field whose field-line geometry is traced in itself.

    Wraps a ``MainField``; the field, frames and attributes are its own.
    Magnetic coordinates of footprints on the inner (reference) sphere,
    mapping along field lines and conjugate points come from lines
    traced in that field (``trace_apex``, ``trace_field_lines``), so
    that mapped currents conserve flux in the field of the equations.
    The latitude label is ``apex_latitude`` of the traced apex, signed
    by hemisphere; the longitude label is the centered-dipole longitude
    of the apex, the definition of apex longitude. The inverse map
    starts from the wrapped field's magnetic coordinates and corrects
    them until the traced labels agree to ``tolerance`` degrees.

    Parameters
    ----------
    main_field : MainField
        The field whose lines are traced.
    inner_radius : float
        Radius (m) of the sphere that carries the footprints; for IGRF,
        the apex reference sphere.
    step : float, optional
        Tracing step relative to the local radius.
    tolerance : float, optional
        Label tolerance (degrees) of the inverse map.
    iterations : int, optional
        Maximum corrections of the inverse map.
    """

    traced = True  # node placement by tracing (gap shell quadrature)

    def __init__(self, main_field, inner_radius, *, step=2e-2, tolerance=1e-8, iterations=12):
        self.base = main_field
        self.inner_radius = float(inner_radius)
        self.step = float(step)
        self.tolerance = float(tolerance)
        self.iterations = int(iterations)
        self.frame = _dipole_frame(main_field)

    def __getattr__(self, name):
        """Delegate everything not traced to the wrapped field."""
        return getattr(self.__dict__["base"], name)

    def _labels(self, theta, phi, radius=None):
        """Return signed latitude and longitude labels of line points.

        Points default to the inner sphere; labels are constant along
        each line, with the sign of the hemisphere of its footprint.
        """
        theta, phi = np.broadcast_arrays(
            np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
        )
        r = np.broadcast_to(self.inner_radius if radius is None else radius, theta.shape)
        r = np.asarray(r, dtype=float)
        apex, apex_theta, apex_phi = trace_apex(self.base, r, theta, phi, step=self.step)
        latitude = apex_latitude(self.base, apex, self.inner_radius)
        Br = np.asarray(self.base.field_components(r, theta, phi)[0], dtype=float)
        latitude = np.where(Br <= 0.0, latitude, -latitude)
        t, p = np.deg2rad(apex_theta), np.deg2rad(apex_phi)
        unit = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
        local = np.einsum("ij,j...->i...", self.frame, unit)
        longitude = np.rad2deg(np.arctan2(local[1], local[0])) % 360.0
        return latitude, longitude

    def magnetic_latitude(self, r, theta, phi):
        """Return traced latitude labels of points on field lines."""
        return self._labels(theta, phi, r)[0]

    def geographic_to_magnetic_coordinates(self, latitude, longitude):
        """Return traced labels of footprints on R_I given in GEO."""
        latitude, longitude = self.base.geo_to_model_coordinates(latitude, longitude)
        labels = self._labels(90.0 - np.asarray(latitude, dtype=float), longitude)
        return labels[0], (labels[1] + 180.0) % 360.0 - 180.0

    def _jacobian(self, latitude, longitude, delta=2e-3):
        """Return d(labels)/d(model latitude, longitude), each (n,).

        Central differences of ``delta`` degrees, all four offsets in
        one trace: (dlat/dlat, dlat/dlon, dlon/dlat, dlon/dlon).
        """
        n = latitude.size
        offsets = ((delta, 0.0), (-delta, 0.0), (0.0, delta), (0.0, -delta))
        theta = np.concatenate([90.0 - (latitude + a) for a, _ in offsets])
        phi = np.concatenate([longitude + b for _, b in offsets])
        lat, lon = self._labels(theta, phi)
        lat, lon = lat.reshape(4, n), lon.reshape(4, n)
        dlon = (lon[[0, 2]] - lon[[1, 3]] + 180.0) % 360.0 - 180.0
        dlat = lat[[0, 2]] - lat[[1, 3]]
        scale = 0.5 / delta
        return dlat[0] * scale, dlat[1] * scale, dlon[0] * scale, dlon[1] * scale

    def _footprints(self, latitude, longitude):
        """Return model-frame footprint latitudes and longitudes.

        A first guess from the wrapped field's coordinates, then Newton
        steps on the traced labels in model coordinates (the Jacobian is
        kept once the labels agree to 1e-3 degrees; steps are limited to
        2 degrees). Double precision throughout, which ApexPy's
        single-precision coordinates would not allow.
        """
        latitude, longitude = np.broadcast_arrays(
            np.asarray(latitude, dtype=float).ravel(), np.asarray(longitude, dtype=float).ravel()
        )
        glat, glon = self.base.magnetic_to_geographic_coordinates(latitude, longitude)
        mlat, mlon = self.base.geo_to_model_coordinates(glat, glon)
        mlat, mlon = np.array(mlat, dtype=float), np.array(mlon, dtype=float)
        polar = np.abs(latitude) >= 90.0 - 1e-9
        jacobian = None
        for _ in range(self.iterations):
            traced_latitude, traced_longitude = self._labels(90.0 - mlat, mlon)
            dlat = np.where(polar, 0.0, latitude - traced_latitude)
            dlon = np.where(polar, 0.0, (longitude - traced_longitude + 180.0) % 360.0 - 180.0)
            error = np.maximum(np.abs(dlat), np.abs(dlon) * np.cos(np.deg2rad(latitude)))
            if np.all(error < self.tolerance):
                break
            if jacobian is None or np.max(error) > 1e-3:
                a, b, c, d = jacobian = self._jacobian(mlat, mlon)
                determinant = np.where(polar, 1.0, a * d - b * c)
            safe = np.where(determinant == 0.0, np.inf, determinant)
            step_lat = (d * dlat - b * dlon) / safe
            step_lon = (a * dlon - c * dlat) / safe
            size = np.maximum(np.abs(step_lat), np.abs(step_lon) * np.cos(np.deg2rad(mlat)))
            limit = np.minimum(1.0, 2.0 / np.maximum(size, 1e-300))
            mlat = mlat + limit * step_lat
            mlon = mlon + limit * step_lon
            # A step past a pole continues on the other side of it.
            over = np.abs(mlat) > 90.0
            mlat = np.where(over, np.sign(mlat) * 180.0 - mlat, mlat)
            mlon = np.where(over, mlon + 180.0, mlon)
        return mlat, mlon % 360.0

    def magnetic_to_geographic_coordinates(self, latitude, longitude):
        """Return GEO footprints on R_I of traced labels (degrees)."""
        shape = np.broadcast(np.asarray(latitude), np.asarray(longitude)).shape
        mlat, mlon = self._footprints(latitude, longitude)
        mlat, mlon = mlat.reshape(shape), mlon.reshape(shape)
        glat, glon = self.base.model_to_geo_coordinates(mlat, mlon)
        glon = (np.asarray(glon, dtype=float) + 180.0) % 360.0 - 180.0
        return np.asarray(glat, dtype=float), glon

    def grid_from_magnetic_coordinates(self, latitude, longitude, *, area_weights):
        """Map a magnetic quadrature to model nodes and true areas.

        ``area_weights`` integrate d(sin(label latitude)) d(longitude);
        the model-frame weights divide by the traced Jacobian, from
        central differences of the labels at the footprints.
        """
        latitude, longitude = np.broadcast_arrays(
            np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        )
        mlat, mlon = self._footprints(latitude, longitude)
        a, b, c, d = self._jacobian(mlat, mlon)
        determinant = np.abs(a * d - b * c)
        scale = np.cos(np.deg2rad(mlat)) / (np.cos(np.deg2rad(latitude.ravel())) * determinant)
        weights = np.asarray(area_weights, dtype=float).ravel() * scale
        return SphericalGrid(lat=mlat, lon=mlon, area_weights=weights)

    def map_along_field_lines(self, r_dest, r, theta, phi):
        """Return (theta, phi) of traced lines at ``r_dest``, or NaN."""
        return trace_field_lines(self.base, r_dest, r, theta, phi, step=self.step)

    def conjugate_coordinates(self, r, theta, phi):
        """Return the conjugate points of traced lines."""
        return trace_field_lines(self.base, r, r, theta, phi, step=self.step)


def apex_radius(main_field, latitude, inner_radius):
    """Return the apex radius (m) of label latitudes (degrees).

    The inverse of ``apex_latitude``.
    """
    c2 = np.cos(np.deg2rad(np.asarray(latitude, dtype=float))) ** 2
    if is_dipole_kind(main_field.kind):
        return float(inner_radius) / c2
    if main_field.kind == "igrf":
        reference = main_field.apex.RE + main_field.apex.refh
        return EARTH_RADIUS_M + 1e3 * (reference / c2 - main_field.apex.RE)
    raise ValueError(f"A {main_field.kind!r} main field has no closed field lines.")


def descend_from_apex(main_field, apex, direction, drop):
    """Locate a shell a short radial distance below a simple apex.

    At a dipole apex the arc length to leading order is sqrt(r h)
    for radial drop h. Refine the length on the actual field line.
    With x the apex and d its RK displacement in metres, solve
    2 x.d + d.d + h(2r-h) = 0. This avoids subtracting two
    planetary radii and retains the asymmetry of the two legs.
    A zero drop gives the apex itself.
    """
    if not np.all(np.isfinite(drop) & (drop >= 0)):
        raise ValueError("Use a finite nonnegative radial drop from the apex.")
    points = np.array(apex, dtype=float, copy=True)
    active = drop > 0
    if not np.any(active):
        return points
    x = apex[active]
    r = np.linalg.norm(x, axis=1)
    h = drop[active]
    sign = direction[active]
    length = np.sqrt(r * h)
    for _ in range(10):
        dx = _runge_kutta(main_field, x, sign, length / 2, displacement=True)
        dx += _runge_kutta(main_field, x + dx, sign, length / 2, displacement=True)
        point = x + dx
        radial = sign * np.sum(point * _unit_field(main_field, point), axis=1)
        if np.any(radial >= 0):
            raise ValueError("The field line must descend on each side of its apex.")
        error = np.sum((2 * x + dx) * dx, axis=1) + h * (2 * r - h)
        correction = error / (2 * radial)
        if np.all(abs(correction) <= 32 * np.finfo(float).eps * r):
            points[active] = point
            return points
        length -= correction
    raise ValueError("The short field-line crossing did not converge.")


def near_apex_crossings(main_field, inner_radius, radius, theta, phi, apex):
    """Return crossings of a shell by lines that barely reach above it.

    For footprints (theta, phi) on the inner sphere whose lines have
    apex radius ``apex`` (m) just above ``radius``: near a radial
    maximum the two nearby crossings are best found by
    descending from the apex. Place the traced maximum at the
    label radius. Use the direction back towards the footprint.
    """
    theta, phi = np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    r0 = np.full(theta.shape, float(inner_radius))
    _, apex_theta, apex_phi = trace_apex(main_field, r0, theta, phi)
    t, p = np.deg2rad(apex_theta), np.deg2rad(apex_phi)
    up = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=1)
    top = up * np.asarray(apex, dtype=float)[:, None]
    t0, p0 = np.deg2rad(theta), np.deg2rad(phi)
    start = np.stack((np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), np.cos(t0)), axis=1)
    rising = np.sign(np.sum(_unit_field(main_field, start * r0[:, None]) * start, axis=1))
    drop = np.maximum(np.asarray(apex, dtype=float) - radius, 0.0)
    point = descend_from_apex(main_field, top, -rising, drop)
    norm = np.linalg.norm(point, axis=1)
    theta_out = np.rad2deg(np.arccos(np.clip(point[:, 2] / norm, -1.0, 1.0)))
    phi_out = np.rad2deg(np.arctan2(point[:, 1], point[:, 0])) % 360.0
    return theta_out, phi_out
