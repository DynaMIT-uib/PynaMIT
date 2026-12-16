"""Field-aligned current basis on the footprints of the inductive gap.

A field-aligned current is ``J = alpha B0``, with ``alpha`` constant
along each field line, so ``jr = alpha Br`` anywhere on the line. Each
basis function gives ``alpha`` (A m^-2 T^-1) in magnetic coordinates of
the footprint on the inner (ionospheric) sphere. The separatrix
latitude ``lat_sep`` is from ``pynamit.geomagnetism.field_lines``.

* Closed band, ``|lat| < lat_sep``: ``P_k(2u - 1)``, with
  ``u = (L - R_I) / (R_M - R_I) = tan(lat)**2 / tan(lat_sep)**2`` and
  apex radius ``L``. Conjugate footprints share ``alpha``, so the
  current enters one hemisphere and leaves the other.
* Northern and southern caps, one interval each:
  ``sqrt(2j + 1) P_j(2 tau - 1) (1 - tau**2)**(m/2) / tau``, with the
  crossing cosine ``tau``. The current per unit ``tau`` is then
  polynomial, and the ``1/tau`` behaviour next to the separatrix
  footprint is representable.
* Separatrix sheets: line currents along the northern and southern
  separatrix footprints, in A per radian of magnetic longitude,
  positive outward. Each half-sheet carries its current to the outer
  sphere at the grazing curve.

Every function is multiplied by ``cos(m lon)`` or ``sin(m lon)`` in
magnetic longitude. On a centered dipole these are the functions of
the standalone reference with one cap interval
(``experiments/gap/dipole_reference_hp.py``). IGRF uses modified-apex
coordinates; nothing else changes.

Surface currents terminate the field-aligned currents, with
divergence ``-jr`` on the inner sphere and ``+jr`` on the outer
sphere. A closed circuit requires zero net radial current.
Footprint geometry is evaluated on the CPU.
"""

import numpy as np
from kompe import SphericalGrid
from numpy.polynomial import legendre
from scipy.interpolate import BSpline

from pynamit.geomagnetism.field_lines import (
    crossing_cosine,
    separatrix_magnetic_latitude,
    upper_crossings,
)


def _local_profiles(count):
    """Resolve the current per tube label with clamped B-splines.

    Cubic pieces keep two continuous derivatives at interior
    knots for the shell quadrature. Shorter bases span one interval.
    """
    degree = min(3, count - 1)
    # Cluster at the separatrix and the remote endpoint in the
    # same crossing coordinate used to integrate each flux tube.
    edges = np.sin(np.linspace(0, np.pi / 2, count - degree + 1)) ** 2
    edges[-1] = 1.0
    knots = np.r_[np.zeros(degree), edges, np.ones(degree)]
    return [BSpline(knots, c, degree, extrapolate=False) for c in np.eye(count)]


def closed_apex_knots(items):
    """Return normalized apex heights at closed current knots."""
    for region, profile, _, _ in items:
        if region == "closed" and isinstance(profile, BSpline):
            return np.unique(profile.t)
    return np.array([0.0, 1.0])


def gap_current_items(max_order, closed_count, cap_degree, *, current_basis="legendre"):
    """Return the basis items ``(kind, index, order, parity)``.

    ``kind`` is ``closed``, ``north``, ``south``, ``sheet_north`` or
    ``sheet_south``. ``parity`` is ``cos`` or ``sin``; order 0 has
    ``cos`` only.

    With ``current_basis="local"`` the second entry of each ordinary
    item is its B-spline in closed apex height or cap crossing cosine.
    Retain the polar factors, integrable 1/tau and both line currents.
    """
    if current_basis == "legendre":
        belt, cap = range(int(closed_count)), range(int(cap_degree) + 1)
    elif current_basis == "local":
        belt = _local_profiles(int(closed_count))
        cap = _local_profiles(int(cap_degree) + 1)
    else:
        raise ValueError("Choose current_basis='legendre' or 'local'.")
    items = []
    for order in range(int(max_order) + 1):
        for parity in ("cos",) if order == 0 else ("cos", "sin"):
            items += [("closed", k, order, parity) for k in belt]
            for side in ("north", "south"):
                items += [(side, j, order, parity) for j in cap]
            items += [("sheet_north", 0, order, parity), ("sheet_south", 0, order, parity)]
    return items


def _cap_flux_rule(items):
    """Resolve the dipole net current of every cap profile."""
    # The flux measure cancels 1/tau. A Gauss rule of n rows
    # integrates order-zero polynomials through degree 2n-1.
    # No nonzero order should alias to the mean in longitude.
    profiles = [j for kind, j, m, _ in items if kind in ("north", "south") and m == 0]
    rows = max(
        (8 * len(j.c) if isinstance(j, BSpline) else j // 2 + 1 for j in profiles), default=1
    )
    order = max((m for _, _, m, _ in items), default=0)
    return rows, order + 1


def gap_footprint_grids(main_field, inner_radius, outer_radius, point_count, *, items=()):
    """Return the footprint quadratures of the gap on both spheres.

    * ``north_band``, ``south_band``: the northern band of the
      interhemispheric constraints (``constraint_grids``), Gauss in
      ``sin(lat)``, and its conjugate footprints
      (``conjugate_coordinates``). The southern weights follow from the
      northern ones by flux conservation, so a shared ``alpha`` carries
      equal and opposite currents through conjugate footprints.
    * ``caps``: northern, then southern cap, Gauss in ``tau`` with
      uniform magnetic longitude. A rule in ``sin(lat)`` would not
      integrate the inverse square root of ``1/tau`` at the
      separatrix footprint. In ``tau``, order-0 cap currents on a
      dipole are polynomials.
    * ``cap_rule`` retains the crossing cosines and longitudes.
    * ``crossings``: the caps mapped to the outer sphere with
      flux-conserving weights, and ``crossing_ratio``, which is
      ``Br(outer) / Br(inner)``.

    All weights are solid angles. The sampling density follows
    ``point_count`` as in ``constraint_grids``. Supply ``items`` to
    raise the cap counts as required for their net currents.
    Non-dipole flux factors can require further refinement.
    """
    separatrix = separatrix_magnetic_latitude(main_field, inner_radius, outer_radius)
    n_latitude = max(2, int(np.ceil(np.sqrt(point_count / 2))))
    # The northern band of constraint_grids; the southern nodes are the
    # conjugate footprints, with weights from flux conservation.
    longitude = np.arange(2 * n_latitude) * (180.0 / n_latitude)
    count = max(1, int(np.ceil(n_latitude * separatrix / 180.0)))
    nodes, weights = np.polynomial.legendre.leggauss(count)
    top = np.sin(np.deg2rad(separatrix))
    latitude, phi = np.broadcast_arrays(
        np.rad2deg(np.arcsin(top / 2 * (1 + nodes)))[:, None], longitude
    )
    area = np.broadcast_to(weights[:, None] * top * np.pi / (2 * n_latitude), latitude.shape)
    north = main_field.grid_from_magnetic_coordinates(
        latitude.ravel(), phi.ravel(), area_weights=area.ravel()
    )
    theta, phi = main_field.conjugate_coordinates(inner_radius, north.theta, north.phi)
    south = SphericalGrid(theta=np.asarray(theta), phi=np.asarray(phi))
    north_Br = np.asarray(main_field.evaluate(north, inner_radius))[0]
    south_Br = np.asarray(main_field.evaluate(south, inner_radius))[0]
    south_weights = np.asarray(north.area_weights) * np.abs(north_Br / south_Br)
    south = SphericalGrid(theta=south.theta, phi=south.phi, area_weights=south_weights)
    count = max(1, int(np.ceil(n_latitude * (90.0 - separatrix) / 180.0)))
    rows, columns = _cap_flux_rule(items)
    cap_shape = max(count, rows), max(2 * n_latitude, columns)
    rule = crossing_rule_footprints(main_field, separatrix, 1.0, *cap_shape)
    caps = SphericalGrid(
        theta=np.concatenate((rule["north"].theta, rule["south"].theta)),
        phi=np.concatenate((rule["north"].phi, rule["south"].phi)),
        area_weights=np.concatenate((rule["north"].area_weights, rule["south"].area_weights)),
    )
    crossings, ratio = upper_crossings(main_field, caps, inner_radius, outer_radius)
    return {
        "separatrix_latitude": separatrix,
        "caps": caps,
        "cap_rule": {"tau": rule["tau"], "longitude": rule["longitude"]},
        "north_band": north,
        "south_band": south,
        "crossings": crossings,
        "crossing_ratio": ratio,
    }


def crossing_rule_footprints(main_field, base_latitude, tau_max, tau_count, longitude_count):
    """Return conjugate footprints at Gauss nodes of a crossing cosine.

    The nodes are Gauss nodes of
    ``tau = sqrt(1 - cos(lat)**2 / cos(base)**2)`` on ``(0, tau_max)``
    (``crossing_cosine``), with uniform magnetic longitude. Footprints
    at ``base`` touch the sphere their apex radius labels, and tau is
    ``|sin|`` of the latitude where a line crosses it. With the
    separatrix as base this is the cap rule; with the apex latitude of
    a shell it is the rule for the closed lines crossing that shell.

    Returns a dictionary: ``north`` and ``south`` grids in model
    coordinates with solid-angle weights (conjugate point by point),
    ``tau`` and ``tau_weights`` (the Gauss rule), the northern magnetic
    ``latitude`` of every tau and the magnetic ``longitude`` (degrees).
    Grids are ordered tau-major.
    """
    nodes, weights = np.polynomial.legendre.leggauss(int(tau_count))
    tau, weights = tau_max * (nodes + 1.0) / 2.0, tau_max * weights / 2.0
    sin_base, cos_base = np.sin(np.deg2rad(base_latitude)), np.cos(np.deg2rad(base_latitude))
    # mu = sin(lat) at each tau; d mu = cos(base)**2 tau d tau / mu.
    mu = np.sqrt(sin_base**2 + (cos_base * tau) ** 2)
    longitude = np.arange(int(longitude_count)) * (360.0 / int(longitude_count))
    latitude, phi = np.broadcast_arrays(np.rad2deg(np.arcsin(mu))[:, None], longitude)
    area = weights * cos_base**2 * tau / mu * (2.0 * np.pi / int(longitude_count))
    area = np.broadcast_to(area[:, None], latitude.shape).ravel()
    return {
        "north": main_field.grid_from_magnetic_coordinates(
            latitude.ravel(), phi.ravel(), area_weights=area
        ),
        "south": main_field.grid_from_magnetic_coordinates(
            -latitude.ravel(), phi.ravel(), area_weights=area
        ),
        "tau": tau,
        "tau_weights": weights,
        "latitude": np.rad2deg(np.arcsin(mu)),
        "longitude": longitude,
    }


def _longitude_factor(order, parity, longitude):
    angle = order * np.deg2rad(longitude)
    return np.cos(angle) if parity == "cos" else np.sin(angle)


def _fac_profile(kind, index, order, coordinate):
    """Evaluate the closed (u) or cap (tau) profile of alpha."""
    if callable(index):
        profile = index(coordinate)
    else:
        unit = np.eye(index + 1)[index]
        profile = legendre.legval(2.0 * coordinate - 1.0, unit)
        if kind != "closed":
            profile *= np.sqrt(2 * index + 1)
    if kind == "closed":
        return profile
    return profile * (1 - coordinate**2) ** (order / 2) / coordinate


def fac_rule_matrix(items, rule, region, separatrix):
    """Synthesize alpha at the known labels of a crossing rule.

    A closed node on a shell just below R_M can round to the
    separatrix when mapped to model coordinates and back. Keep
    its domain and evaluate the regular closed profile there.
    On the caps use the positive Gauss abscissas directly, even
    when 1 - cos(lat)^2 / cos(separatrix)^2 loses precision.
    """
    if region == "closed":
        coord = (np.tan(np.deg2rad(rule["latitude"])) / np.tan(np.deg2rad(separatrix))) ** 2
    elif region in ("north", "south"):
        coord = rule["tau"]
    else:
        raise ValueError("Expected the closed band or a north or south cap.")
    longitude = rule["longitude"]
    alpha = np.zeros((coord.size, longitude.size, len(items)))
    for column, (kind, index, order, parity) in enumerate(items):
        if kind == region:
            profile = _fac_profile(kind, index, order, coord)
            alpha[:, :, column] = profile[:, None] * _longitude_factor(order, parity, longitude)
    return alpha.reshape(-1, len(items))


def fac_amplitude_matrix(items, main_field, grid, inner_radius, outer_radius):
    """Synthesis of ``alpha`` (A m^-2 T^-1) at inner-sphere footprints.

    Returns an array of shape (points, functions). Each function
    vanishes outside its domain. Sheet columns are zero;
    ``sheet_current_matrix`` gives their line currents.
    """
    separatrix = separatrix_magnetic_latitude(main_field, inner_radius, outer_radius)
    latitude, longitude = main_field.model_to_geo_coordinates(
        90.0 - np.asarray(grid.theta, dtype=float), np.asarray(grid.phi, dtype=float)
    )
    latitude, longitude = main_field.geographic_to_magnetic_coordinates(latitude, longitude)
    return fac_label_matrix(items, latitude, longitude, separatrix)


def fac_label_matrix(items, latitude, longitude, separatrix):
    """Synthesize regular j/B0 using signed footprint labels (deg)."""
    closed = np.abs(latitude) < separatrix
    u = np.tan(np.deg2rad(latitude)) ** 2 / np.tan(np.deg2rad(separatrix)) ** 2
    tau = crossing_cosine(latitude, separatrix)
    out = np.zeros((latitude.size, len(items)))
    for column, (kind, index, order, parity) in enumerate(items):
        if kind == "closed":
            mask = closed
            coord = u[mask]
        elif kind in ("north", "south"):
            mask = ~closed & ((latitude > 0.0) if kind == "north" else (latitude < 0.0))
            coord = tau[mask]
        else:
            continue
        profile = _fac_profile(kind, index, order, coord)
        out[mask, column] = profile * _longitude_factor(order, parity, longitude[mask])
    return out


def radial_current_matrix(items, main_field, grid, inner_radius, outer_radius):
    """Synthesis of ``jr = alpha Br`` (A/m^2) at inner footprints.

    At the crossings of cap footprints on the outer sphere, ``jr`` is
    this times ``crossing_ratio`` (``gap_footprint_grids``).
    """
    Br = np.asarray(main_field.evaluate(grid, inner_radius))[0]
    return Br[:, None] * fac_amplitude_matrix(items, main_field, grid, inner_radius, outer_radius)


def separatrix_footprints(main_field, inner_radius, outer_radius, count):
    """Return magnetic longitudes and both separatrix footprints.

    ``count`` uniform magnetic longitudes in degrees, and a dictionary
    mapping ``sheet_north`` and ``sheet_south`` to ``(theta, phi)`` of
    the footprints in model coordinates (degrees).
    """
    separatrix = separatrix_magnetic_latitude(main_field, inner_radius, outer_radius)
    longitude = np.arange(int(count)) * (360.0 / int(count))
    footprints = {}
    for kind, sign in (("sheet_north", 1.0), ("sheet_south", -1.0)):
        latitude, geographic_longitude = main_field.magnetic_to_geographic_coordinates(
            np.full(longitude.shape, sign * separatrix), longitude
        )
        latitude, phi = main_field.geo_to_model_coordinates(latitude, geographic_longitude)
        footprints[kind] = (90.0 - np.asarray(latitude), np.asarray(phi))
    return longitude, footprints


def sheet_current_matrix(items, longitude, kind):
    """Line current along one separatrix sheet (A per radian).

    Returns an array of shape (longitudes, functions) at magnetic
    longitudes in degrees. Only items of the given sheet ``kind``
    contribute.
    """
    out = np.zeros((np.size(longitude), len(items)))
    for column, (item_kind, _, order, parity) in enumerate(items):
        if item_kind == kind:
            out[:, column] = _longitude_factor(order, parity, np.asarray(longitude, dtype=float))
    return out


def net_radial_current(items, main_field, grids, inner_radius, outer_radius):
    """Net radial current of every basis function through R_I (A).

    Closed-band functions carry none (``gap_footprint_grids``). Caps and
    sheets carry their current to the outer sphere, so this is also the
    net current through the outer sphere.
    """
    rows, columns = _cap_flux_rule(items)
    rule = grids["cap_rule"]
    if rule["tau"].size < rows or rule["longitude"].size < columns:
        raise ValueError("Rebuild gap_footprint_grids with items to resolve the cap flux.")
    # Conjugate closed currents cancel pairwise. Use the original
    # cap abscissas. Inverting the footprint map close to tangency
    # spoils even a polynomial flux integral at high degree.
    caps = grids["caps"]
    Br = np.asarray(main_field.evaluate(caps, inner_radius))[0]
    flux = float(inner_radius) ** 2 * np.asarray(caps.area_weights) * Br
    total = np.zeros(len(items))
    for side, weight in zip(("north", "south"), np.split(flux, 2), strict=True):
        total += weight @ fac_rule_matrix(items, rule, side, grids["separatrix_latitude"])
    # A sheet's net current is its line current integrated in longitude.
    for column, (kind, _, order, _) in enumerate(items):
        if kind in ("sheet_north", "sheet_south") and order == 0:
            total[column] += 2.0 * np.pi
    return total


def current_free_basis(net_current):
    """Orthonormal null space of the net-current row.

    Coefficients ``c`` give items ``y = N c`` with zero net radial
    current through both spheres, the condition for closure sheets.
    """
    row = np.atleast_2d(np.asarray(net_current, dtype=float))
    _, singular, vt = np.linalg.svd(row)
    rank = int(np.sum(singular > 1e-12 * max(singular.max(initial=0.0), 1e-300)))
    return vt[rank:].T
