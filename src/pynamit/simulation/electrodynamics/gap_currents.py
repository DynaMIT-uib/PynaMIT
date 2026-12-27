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
from scipy.interpolate import BSpline, CubicSpline
from scipy.special import eval_jacobi

from pynamit.geomagnetism.field_lines import (
    crossing_cosine,
    separatrix_magnetic_latitude,
    upper_crossings,
)
from pynamit.simulation.electrodynamics.gap_elements import ElementCurrent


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


def _flux_profiles(count):
    """Clamped cubic B-splines on uniform knots in the flux coordinate.

    Per unit flux the current of an open line is regular over the whole
    cap, and the line current at its edge is a separate item. Knots
    clustered at the edge would make the last splines nearly equal to
    that line current.
    """
    degree = min(3, count - 1)
    edges = np.linspace(0.0, 1.0, count - degree + 1)
    knots = np.r_[np.zeros(degree), edges, np.ones(degree)]
    return [BSpline(knots, c, degree, extrapolate=False) for c in np.eye(count)]


class FluxCapProfile:
    """Cap current per unit flux that is regular at the cap edge.

    ``s = 1 - tau**2`` is the flux coordinate of a cap line: on a
    centred dipole with R_M touching the last closed line it is the
    flux enclosed by the footprint divided by the cap flux, zero at
    the pole and one on the open-closed boundary. The profile is

        alpha = f(s) * s**(m/2)

    times ``cos(m lon)`` or ``sin(m lon)``, with ``f`` either
    ``sqrt(2j + m + 1) P_j^(0,m)(2s - 1)`` (integer ``index``) or a
    B-spline in ``s`` (``_flux_profiles``). Unlike the crossing-cosine
    profiles it has no ``1/tau`` factor. It represents the regular
    part of the current per unit flux at the open-closed boundary.
    """

    def __init__(self, index, order, spline=None):
        self.index = int(index)
        self.order = int(order)
        self.spline = spline

    @property
    def count(self):
        """Spline coefficient count, or polynomial degree plus one."""
        return len(self.spline.c) if self.spline is not None else self.index + 1

    def __call__(self, tau):
        """Value of the profile at the crossing coordinate ``tau``."""
        s = np.clip(1.0 - np.asarray(tau, dtype=float) ** 2, 0.0, 1.0)
        return self.at_flux(s)

    def at_flux(self, s):
        """Evaluate in flux normalized to the open cap."""
        if self.spline is not None:
            f = np.nan_to_num(self.spline(s))
        else:
            norm = np.sqrt(2 * self.index + self.order + 1)
            f = norm * eval_jacobi(self.index, 0, self.order, 2.0 * s - 1.0)
        return f * s ** (self.order / 2)


class CrossingProfile:
    """Dipole FAC on a subinterval of the cut's crossing cosine.

    The polar patch is regular in its own flux. On the band,
    expand the current per d tau, including the integrable
    1/tau in alpha next to an untied fold.
    """

    def __init__(self, index, order, start, end):
        self.index = index
        self.order = order
        self.start = start
        self.end = end
        self.cap = FluxCapProfile(index, order) if end == 1 else None

    def __call__(self, tau):
        """Return alpha only on this interval."""
        tau = np.asarray(tau)
        inside = (tau >= self.start) & (tau <= self.end)
        t = tau[inside]
        result = np.zeros_like(tau, dtype=float)
        if self.cap is not None:
            result[inside] = self.cap.at_flux((1 - t**2) / (1 - self.start**2))
        else:
            x = (t - self.start) / (self.end - self.start)
            result[inside] = (
                np.sqrt(2 * self.index + 1) * eval_jacobi(self.index, 0, 0, 2 * x - 1) / t
            )
        return result


def crossing_breaks(items):
    """Get the fold, optional connector limit, OCB and pole."""
    intervals = {(p.start, p.end) for _, p, _, _ in items if isinstance(p, CrossingProfile)}
    if not intervals:
        return ()
    return tuple(sorted({0.0, 1.0}.union(*intervals)))


class ClosedFluxProfile:
    """Legendre mode in normalized dipole flux from the equator.

    For u=(L-R_I)/(R_M-R_I) and a=R_I/R_M the label
    (1-R_I/L)/(1-a) = u/(a+(1-a)*u) is sin²(lambda)/sin²(lambda_rim).
    In traced fields this is a label only. The true flux Jacobian
    still enters every quadrature.
    """

    def __init__(self, index, ratio):
        self.index = index
        self.ratio = ratio

    def __call__(self, u):
        """Evaluate the mode at normalized apex height u."""
        label = u / (self.ratio + (1 - self.ratio) * u)
        return legendre.legval(2 * label - 1, np.eye(self.index + 1)[self.index])


def closed_apex_knots(items):
    """Return normalized apex heights at closed current knots."""
    for region, profile, _, _ in items:
        if region == "closed" and isinstance(profile, BSpline):
            return np.unique(profile.t)
    return np.array([0.0, 1.0])


def gap_current_items(
    max_order,
    closed_count,
    cap_degree,
    *,
    current_basis="legendre",
    cap_profile="crossing",
    radius_ratio=None,
    elements=None,
    tau_o=None,
    tau_tie=0.0,
):
    """Return the basis items ``(kind, index, order, parity)``.

    ``kind`` is ``closed``, ``north``, ``south``, ``sheet_north``,
    ``sheet_south`` or ``sheet_closed``. ``parity`` is ``cos`` or
    ``sin``; order 0 has ``cos`` only.

    With ``current_basis="flux"`` and ``radius_ratio=R_I/R_M``
    expand the closed currents in Legendre modes of normalized
    dipole flux. The cap functions are the same as for "legendre".

    With ``current_basis="local"`` the second entry of each ordinary
    item is its B-spline in closed apex height or cap crossing cosine.
    Retain the polar factors, integrable 1/tau and both line currents.

    ``cap_profile="flux"`` replaces the cap profiles by
    ``FluxCapProfile``, regular in the flux coordinate (no 1/tau). This
    is the cap basis of the hemispheric upper closure, in which each
    cap's open lines end in their own Alfvén load. Then ``sheet_north``
    and ``sheet_south`` are the line currents on the last open lines,
    which enter the load of their cap at its edge, and ``sheet_closed``
    is the line current on the last closed line, up the northern leg
    and down the southern, which enters neither load.

    With ``cap_profile="primitive"`` expand the derivative of cumulative
    current from the rim. Up to the smooth signed flux Jacobian it is
    s**(m/2) * [a + tau f(s)], s=1-tau**2. The crossing profile j=0
    supplies the independent slope a. The other cap_degree profiles
    give f. This keeps the dimension fixed and permits an integrable
    cusp in alpha without smearing the separate line current.
    With elements on a shaped cap, allocate the regular profiles
    to local cells and a smooth polar patch.

    With tau_o on a lower coupling sphere, use a separate pair
    of currents on every crossing closed line, up to the OCB.
    Short arcs (tau < tau_tie) instead share alpha on both legs.
    The second entry of each sheet item is its crossing cosine.
    """
    if tau_o is not None:
        if not 0 <= tau_tie <= tau_o < 1 or tau_o == 0:
            raise ValueError("Require 0 <= tau_tie <= tau_o and 0 < tau_o < 1.")
        if cap_profile != "flux" or current_basis == "local" or elements is not None:
            raise ValueError("Use global closed profiles and flux caps on a coupling sphere.")
    elif tau_tie != 0:
        raise ValueError("A connector needs an OCB on the coupling sphere.")
    if elements is not None and (cap_profile != "primitive" or current_basis != "flux"):
        raise ValueError("Use local cap elements with the shaped flux primitive.")
    if cap_profile not in ("crossing", "flux", "primitive"):
        raise ValueError("Choose cap_profile='crossing', 'flux' or 'primitive'.")
    if cap_profile == "primitive" and cap_degree < 1:
        raise ValueError("Use at least one regular profile in addition to the rim slope.")
    if current_basis == "legendre":
        belt, cap = range(int(closed_count)), range(int(cap_degree) + 1)
    elif current_basis == "flux":
        if radius_ratio is None or not 0 < radius_ratio < 1:
            raise ValueError("A closed flux basis needs 0 < radius_ratio = R_I/R_M < 1.")
        belt = [ClosedFluxProfile(k, radius_ratio) for k in range(int(closed_count))]
        cap = range(int(cap_degree) + 1)
    elif current_basis == "local":
        belt = _local_profiles(int(closed_count))
        cap = _local_profiles(int(cap_degree) + 1)
    else:
        raise ValueError("Choose current_basis='legendre', 'flux' or 'local'.")
    items = []
    for order in range(int(max_order) + 1):
        profiles = cap
        if tau_o is not None:
            profiles = [CrossingProfile(j, order, tau_o, 1.0) for j in cap]
            band = []
            if tau_tie < tau_o:
                band = [CrossingProfile(j, order, tau_tie, tau_o) for j in cap]
            tied = [ClosedFluxProfile(j, 1 - tau_tie**2) for j in cap] if tau_tie else []
        elif cap_profile != "crossing":
            count = int(cap_degree) + (cap_profile == "flux")
            if elements is not None:
                profiles = [ElementCurrent(elements, j, order) for j in range(count)]
            else:
                splines = _flux_profiles(count) if current_basis == "local" else [None] * count
                profiles = [FluxCapProfile(j, order, spline) for j, spline in enumerate(splines)]
            if cap_profile == "primitive":
                profiles.insert(0, 0)
        for parity in ("cos",) if order == 0 else ("cos", "sin"):
            items += [("closed", k, order, parity) for k in belt]
            if tau_o is not None:
                items += [("tied", j, order, parity) for j in tied]
                if tied:
                    items.append(("sheet_tied", tau_tie, order, parity))
                for side in ("north", "south"):
                    items += [(f"band_{side}", j, order, parity) for j in band]
                    if band:
                        items.append((f"sheet_fold_{side}", tau_tie, order, parity))
                        items.append((f"sheet_band_{side}", tau_o, order, parity))
                    items += [(side, j, order, parity) for j in profiles]
                    items.append((f"sheet_{side}", tau_o, order, parity))
                continue
            for side in ("north", "south"):
                items += [(side, j, order, parity) for j in profiles]
            items += [("sheet_north", 0, order, parity), ("sheet_south", 0, order, parity)]
            if cap_profile != "crossing":
                items.append(("sheet_closed", 0, order, parity))
    return items


def _cap_flux_rule(items):
    """Resolve the dipole net current of every cap profile."""
    # The flux measure cancels 1/tau. A Gauss rule of n rows
    # integrates order-zero polynomials through degree 2n-1.
    # No nonzero order should alias to the mean in longitude.
    if crossing_breaks(items):
        raise ValueError("Use gap_cap_footprints for a split crossing rule.")
    profiles = [j for kind, j, m, _ in items if kind in ("north", "south") and m == 0]

    def needed(j):
        if isinstance(j, FluxCapProfile):
            # alpha is a polynomial of degree 2j in tau; the flux
            # measure adds one power of tau.
            return 8 * j.count if j.spline is not None else j.index + 1
        return 8 * len(j.c) if isinstance(j, BSpline) else j // 2 + 1

    rows = max((needed(j) for j in profiles), default=1)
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


def crossing_rule_footprints(
    main_field, base_latitude, tau_max, tau_count, longitude_count, *, tau_min=0.0
):
    """Return conjugate footprints at Gauss nodes of a crossing cosine.

    The nodes are Gauss nodes of
    ``tau = sqrt(1 - cos(lat)**2 / cos(base)**2)`` on the interval
    (tau_min, tau_max) with uniform magnetic longitude. Footprints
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
    if tau_min:
        if not 0 < tau_min < tau_max:
            raise ValueError("Require 0 <= tau_min < tau_max for a crossing panel.")
        tau = tau_min + (tau_max - tau_min) * (nodes + 1) / 2
        weights = (tau_max - tau_min) * weights / tau_max
    return crossing_footprints_at_nodes(main_field, base_latitude, tau, weights, longitude_count)


def crossing_footprints_at_nodes(main_field, base_latitude, tau, weights, longitude_count):
    """Map a simple or composite crossing rule to both footprints.

    The input weights integrate d tau. The resulting area weights
    integrate solid angle on the inner sphere in tau-major order.
    """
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


def _fac_profile(kind, index, order, coordinate, *, per_crossing=False):
    """Evaluate the closed (u) or cap (tau) profile of alpha."""
    if isinstance(index, (FluxCapProfile, ElementCurrent, CrossingProfile)):
        value = index(coordinate)
        return coordinate * value if per_crossing else value
    if callable(index):
        profile = index(coordinate)
    else:
        unit = np.eye(index + 1)[index]
        profile = legendre.legval(2.0 * coordinate - 1.0, unit)
        if kind != "closed":
            profile *= np.sqrt(2 * index + 1)
    if kind == "closed":
        return profile
    slope = profile * (1 - coordinate**2) ** (order / 2)
    return slope if per_crossing else slope / coordinate


def _tied_profile(profile, tau, limit):
    """Evaluate a connector mode in flux from the fold."""
    x = (tau / limit) ** 2
    return np.where(x <= 1, eval_jacobi(profile.index, 0, 0, 2 * np.minimum(x, 1) - 1), 0.0)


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
    alpha = np.zeros((len(coord), longitude.size, len(items)))
    limit = next((t for name, t, _, _ in items if name == "sheet_tied"), None)
    band = f"band_{region}"
    for column, (kind, index, order, parity) in enumerate(items):
        if kind == "tied" and region != "closed":
            alpha[:, :, column] = _tied_profile(index, coord, limit)[:, None] * _longitude_factor(
                order, parity, longitude
            )
        elif kind == region or kind == band:
            label = (
                rule.get("reference_tau", coord) if isinstance(index, ElementCurrent) else coord
            )
            profile = _fac_profile(kind, index, order, label)
            alpha[:, :, column] = profile.reshape(len(coord), -1) * _longitude_factor(
                order, parity, longitude
            )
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
    limit = next((t for name, t, _, _ in items if name == "sheet_tied"), None)
    for column, (kind, index, order, parity) in enumerate(items):
        if kind == "closed":
            mask = closed
            coord = u[mask]
        elif kind == "tied":
            out[~closed, column] = _tied_profile(index, tau[~closed], limit) * _longitude_factor(
                order, parity, longitude[~closed]
            )
            continue
        elif kind in ("north", "south", "band_north", "band_south"):
            mask = ~closed & ((latitude > 0.0) if kind.endswith("north") else (latitude < 0.0))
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


def sheet_current_matrix(items, longitude, kind, *, tau=None):
    """Line current along one separatrix sheet (A per radian).

    Returns an array of shape (longitudes, functions) at magnetic
    longitudes in degrees, positive away from the ionosphere. Items of
    the given sheet ``kind`` contribute, and ``sheet_closed`` items on
    both legs: up the northern leg and down the southern one.
    On a lower cut supply tau to sum all physical contributions
    at that crossing cosine, including the signed tied current.
    """
    sign = {"sheet_north": 1.0, "sheet_south": -1.0}[kind]
    out = np.zeros((np.size(longitude), len(items)))
    for column, (item_kind, location, order, parity) in enumerate(items):
        if tau is not None:
            if not item_kind.startswith("sheet_") or location != tau:
                continue
            if item_kind == "sheet_tied" or item_kind.endswith(kind[6:]):
                factor = sign if item_kind == "sheet_tied" else 1.0
                out[:, column] = factor * _longitude_factor(order, parity, longitude)
        elif item_kind in (kind, "sheet_closed"):
            factor = sign if item_kind == "sheet_closed" else 1.0
            out[:, column] = factor * _longitude_factor(
                order, parity, np.asarray(longitude, dtype=float)
            )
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


def _crossing_strip_currents(currents, items, edge, widths, breaks):
    """Integrate the dipole strips from the true OCB across all cuts.

    On each leg the signed flux per radian is proportional to
    d(sin² latitude). Get the signed factor from the cap flux.
    For lines crossing r_c the same differential is
    (R_I/r_c) d(tau²). Integrate in tau on each closed interval
    and in cos(latitude) on the cap to remove the polar root.
    """
    panels = len(breaks) - 1
    columns = currents["sheet_branch"].size // (2 * panels)
    longitude = np.degrees(currents["sheet_longitude"][:columns])
    # Physical sheets run from the southern OCB to the northern OCB.
    sheets = currents["sheet_current"].T.reshape(2 * panels, columns, len(items))
    shape = (2, widths.size, columns, len(items))
    result = dict(line=sheets[[-1, 0]], open=np.zeros(shape), closed=np.zeros(shape))
    tau_o = breaks[-2]
    cap = np.cos(np.radians(edge)) ** 2
    ratio = cap / (1 - tau_o**2)
    grazing = 1 - ratio
    for j, t in enumerate(reversed(breaks[:-2]), 1):
        latitude = np.degrees(np.arccos(np.sqrt(ratio * (1 - t**2))))
        inside = (widths > 0) & (widths >= edge - latitude)
        result["closed"][:, inside] += sheets[[-1 - j, j]][:, None]

    flux = (currents["area"] * currents["field"][0]).reshape(-1, columns)
    rows = np.count_nonzero(~currents["closed"]) // (2 * columns)
    signed = np.stack((flux[-rows:].sum(axis=0), flux[:rows].sum(axis=0)))
    signed /= cap * (2 * np.pi / columns)
    z, w = legendre.leggauss(max(32, rows))

    def interval(lower, upper):
        half = np.maximum(upper - lower, 0)[:, None] / 2
        return upper - half * (1 - z), half * w

    lower = np.sin(np.radians(edge - widths)) ** 2
    tau = np.sqrt(np.maximum(0, (lower - grazing) / ratio))
    x, dx = interval(lower, grazing)
    u = ratio * x / (grazing * (1 - x))
    c, dc = interval(np.cos(np.radians(edge + widths)), np.sqrt(cap))
    polar = np.sqrt(1 - c**2 / ratio)
    limit = next((t for kind, t, _, _ in items if kind == "sheet_tied"), 0.0)
    tied, dt = interval(tau, limit)
    band, db = interval(np.maximum(tau, limit), tau_o)
    for i, (kind, profile, m, parity) in enumerate(items):
        if kind.startswith("sheet_"):
            continue
        if kind == "closed":
            measure = dx * _fac_profile(kind, profile, m, u)
        elif kind == "tied":
            measure = 2 * ratio * dt * tied * _tied_profile(profile, tied, limit)
        elif kind.startswith("band_"):
            measure = 2 * ratio * db * band * profile(band)
        else:
            measure = 2 * dc * c * profile(polar)
        integral = measure.sum(axis=1)
        integral[widths == 0] = 0
        side = _longitude_factor(m, parity, longitude)
        target = result["open" if kind in ("north", "south") else "closed"]
        for h, branch in enumerate(("north", "south")):
            if kind in ("closed", "tied") or kind.endswith(branch):
                target[h, :, :, i] = integral[:, None] * (signed[h] * side)
    return result


def gap_current_primitives(currents, items, edge, half_widths):
    """Signed currents from aligned amplitudes, in A per radian.

    Axes are hemisphere (north, south), aperture, magnetic
    longitude and item. Widths in degrees of label latitude
    measure distance from the rim. Positive means outward on either
    side. The open and closed primitives start at zero. The sheet is
    a distinct measure independent of aperture.

    For a lower coupling sphere use the true OCB latitude as edge.
    The line term sums both currents at the OCB. The closed strip
    includes each interior sheet once it reaches that sheet.

    Interpolate only the smooth signed flux Jacobian from the lower
    Gauss rules. Remove its linear zero on the cap before interpolation.
    Integrate tau * alpha there, including its finite endpoint limit.
    The closed coordinate increases from the equator towards the rim.
    """
    widths = np.atleast_1d(np.asarray(half_widths, dtype=float))
    if (
        widths.ndim != 1
        or not widths.size
        or not np.isfinite(widths).all()
        or widths.min() < 0
        or widths.max() > min(edge, 90 - edge)
    ):
        raise ValueError("Supply finite nonnegative half-widths within both footprint branches.")
    breaks = crossing_breaks(items)
    if breaks:
        return _crossing_strip_currents(currents, items, edge, widths, breaks)
    columns = len(currents["sheet_branch"]) // 2
    phi = 360.0 * np.arange(columns) / columns
    step = 2 * np.pi / columns
    sin, cos = np.sin(np.radians(edge)), np.cos(np.radians(edge))
    Br = currents["field"][0].reshape(-1, columns)
    area = currents["area"].reshape(-1, columns)
    # The lower rows are ordered S cap, S belt, N belt, N cap.
    closed = currents["closed"].reshape(-1, columns)[:, 0]
    line = np.stack(
        [currents["sheet_current"][:, currents["sheet_branch"] == side].T for side in (1, -1)]
    )
    shape = (2, len(widths), columns, len(items))
    result = dict(line=line, open=np.zeros(shape), closed=np.zeros(shape))
    for belt in (False, True):
        rows = np.flatnonzero(closed == belt)
        count = rows.size // 2
        t, weights = legendre.leggauss(count)
        t = (t + 1) / 2
        if belt:
            bounds = np.sin(np.radians(edge - widths)) / sin
            knots = closed_apex_knots(items)
            knots = np.sqrt(knots / (cos**2 + knots * sin**2))
            start = 1.0
        else:
            bounds = np.sqrt(np.maximum(0.0, 1 - (np.cos(np.radians(edge + widths)) / cos) ** 2))
            profiles = [p for side, p, _, _ in items if side == "north"]
            knots = [0.0, 1.0]
            for p in profiles:
                if isinstance(p, FluxCapProfile) and p.spline is not None:
                    knots = np.sqrt(1 - p.spline.t)
                    break
                if isinstance(p, BSpline):
                    knots = p.t
                    break
            start = 0.0
        bounds[widths == 0] = start
        # Integrate each subinterval once, with explicit spline knots.
        edges = np.unique(np.r_[bounds, start, knots])
        edges = edges[(edges >= min(bounds.min(), start)) & (edges <= max(bounds.max(), start))]
        if edges.size == 1:
            continue
        z, w = legendre.leggauss(max(24, count // 2))
        du = np.diff(edges)[:, None] / 2
        u = edges[:-1, None] + du * (1 + z)
        quadrature = du * w
        if not belt and edges[-1] == 1:
            # Remove the square root in the odd modes at the pole.
            u[-1] = 1 - du[-1] * (1 - z) ** 2 / 2
            quadrature[-1] *= 1 - z
        u = u.ravel()
        coordinate = (cos * u) ** 2 / (1 - (sin * u) ** 2) if belt else u
        for h, idx in enumerate((rows[count:], rows[:count][::-1])):
            flux = Br[idx] * area[idx] / (step * weights[:, None] / 2)
            if not belt:
                flux /= t[:, None]
            measure = CubicSpline(t, flux)(u) * quadrature.reshape(-1, 1)
            region = "closed" if belt else ("north", "south")[h]
            target = result["closed" if belt else "open"][h]
            for i, (name, j, m, phase) in enumerate(items):
                if name != region:
                    continue
                slope = _fac_profile(name, j, m, coordinate, per_crossing=True)
                pieces = (measure * slope[:, None]).reshape(-1, len(z), columns).sum(axis=1)
                primitive = np.vstack((np.zeros(columns), np.cumsum(pieces, axis=0)))
                if belt:
                    primitive = primitive[-1] - primitive
                target[:, :, i] = primitive[np.searchsorted(edges, bounds)] * _longitude_factor(
                    m, phase, phi
                )
    return result
