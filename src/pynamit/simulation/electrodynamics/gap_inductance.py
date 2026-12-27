"""Inductance H and external-field linkage F of the gap circuits.

Each field-aligned current closes through sheets at both radii.
The lower sheet includes independent divergence-free currents.
The upper sheet is either curl-free or the current of the Alfvén
load. The magnetic fields fill all space. They are potential
below R_I and decay above R_M. Write
``b = curl(T r) + curl curl(P r)`` and ``(u, v)_H = mu0^-1 int u.v dV``:

* ``H_ij = (b_i, b_j)_H``, the toroidal plus the poloidal energy (the
  two are orthogonal), so that the energy is ``y.H.y / 2``;
* ``F_ik = (b_i, h_k)_H``, with ``h_k`` the external potential field
  whose radial field on R_M is the harmonic ``k`` of the basis, unit
  coefficient, continued outside R_M by the decaying potential.

Toroidal energy. Ampere's law gives ``mu0 jr = l(l+1) T / r`` on every
shell, so the energy is ``mu0 int r^4 <jr, (-Lap)^-1 jr> dr`` with Lap
the Laplacian on the unit sphere. The closure sheets terminate T.
Their divergence-free parts enter only the poloidal energy.
The pairing depends only on the radial current
distribution of each shell (``shell_current_pairing``). On centered
dipoles it is evaluated exactly: Fourier modes in magnetic longitude
and the Green function of the Legendre operator in latitude,
exp(-m |s - s'|) / (2m) with s = artanh(sin latitude), swept so that
no order amplifies content irregular at the poles. Truncated
spherical harmonics converge too slowly here: near R_M the separatrix
structure narrows on every shell, the truncated energy converges like
1/L, and at L = 80 it changed dipole responses by 20-40 %.

Poloidal energy. The toroidal current scalar of every shell,
``Q = r [rhat.curl j] / (l(l+1))``, is projected on the spherical
harmonics. With ``c_k = norm_k l(l+1) mu0/(2l+1)``, the free-space
energy is ``sum_k c_k int int r^2 r'^2 r_<^l r_>^(-l-1) Q_k Q'_k``.
Equivalent currents have ``Q = delta(r - R_I) Y_k``. ``norm_k`` is the
basis' own ``int Y_k^2 dOmega``, so any harmonic normalization works.

Shell quadrature. Field lines carry the footprint rules of
``gap_currents`` to every shell: the cap rule (Gauss in tau) and, per
shell, the closed lines whose apex lies above it (Gauss in their
crossing cosine on that shell). Every crossing carries the magnetic
flux ``Phi`` of its footprint: ``jr dOmega = alpha Phi sign(Br)/r^2``
transports current exactly, and the solid angle is ``Phi/(|Br| r^2)``.
Separatrix sheets cross every shell along a curve. The poloidal
source also needs the horizontal current, which contains 1/Br.
Near grazing we integrate this factor in the cap weights, keeping
the same field lines for both projections.

The exact pairing needs shell parts that are products of latitude and
longitude nodes in one spherical frame, as on centered dipoles. Traced
shells (``TracedMainField``) are paired by subtraction against the
centered dipole's (``shell_current_pairing_by_subtraction``). Geometry
is evaluated on the CPU.
"""

import functools

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from numpy.polynomial import legendre
from scipy.interpolate import BSpline

from pynamit.geomagnetism.field_lines import (
    apex_radius,
    apex_surface,
    crossing_cosine,
    near_apex_crossings,
    separatrix_magnetic_latitude,
)
from pynamit.geomagnetism.main_field import is_dipole_kind
from pynamit.simulation.electrodynamics.gap_currents import (
    closed_apex_knots,
    crossing_breaks,
    crossing_rule_footprints,
    fac_rule_matrix,
    sheet_current_matrix,
)


def _cumulative_rows(count, targets):
    """Rows integrating Gauss-Legendre nodal values from -1 to targets.

    ``(rows @ f)[t]`` integrates the interpolating polynomial of ``f``
    on the ``count`` nodes of [-1, 1] from -1 to ``targets[t]``.
    """
    nodes, weights = legendre.leggauss(int(count))
    vandermonde = legendre.legvander(nodes, int(count) - 1)
    analysis = (vandermonde * weights[:, None]).T * ((2 * np.arange(count) + 1) / 2)[:, None]
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    integrals = np.column_stack(
        [
            legendre.legval(targets, legendre.legint(np.eye(count)[j], lbnd=-1))
            for j in range(count)
        ]
    )
    return integrals @ analysis


def cumulative_matrix(count):
    """Left-cumulative integration on Gauss-Legendre nodes of [-1, 1].

    ``(C @ f)[k]`` integrates the interpolating polynomial of ``f`` from
    -1 to node ``k``; it is exact for polynomials of degree < count.
    """
    return _cumulative_rows(count, legendre.leggauss(int(count))[0])


def gap_radial_rule(
    inner_radius,
    outer_radius,
    max_degree,
    *,
    nodes_per_piece=16,
    split=3.0,
    items=(),
    pieces=None,
    geometric=False,
    coordinate="crossing",
):
    """Return radial nodes, weights and cumulative matrices of the gap.

    The variable is ``sigma = sqrt(1 - r/R_M)``, the separatrix crossing
    cosine on a dipole shell. The piece next to R_M uses
    ``sigma = b z**2``, which resolves the narrowing separatrix
    structure there. Pieces are split so that ``(r/R_M)**l`` varies by
    at most ``exp(split)`` across each for ``l <= max_degree``.
    An explicit positive integer ``pieces`` replaces this degree-based
    subdivision with that many equal radial intervals before rounding
    up separately between closed apex knots. With geometric=True
    the ratio of the two radii is constant within each knot span.
    For global closed profiles, coordinate="flux" uses one Gauss
    interval in u=sqrt((R_I/r-R_I/R_M)/(1-R_I/R_M)). The closed
    dipole flux reaching a shell is proportional to u². For an
    explicit piece count and for the flux rule the
    poloidal Green integrals use the positive Gram form on interpolated
    source moments. Short ties can subdivide the first piece in
    either coordinate. Check radial and harmonic refinement separately.

    Returns a dictionary with ``radius`` and ``weight`` (dr, metres),
    and matrices ``below`` and ``above``: ``(below @ f)[k]`` integrates
    f dr from R_I to ``radius[k]``, ``(above @ f)[k]`` from
    ``radius[k]`` to R_M. Both are assembled piece by piece, without a
    global subtraction, so that weighted kernels keep their precision.
    The piece ``edges`` (in sigma, from R_M) and ``nodes_per_piece``
    allow integration to other radii (``_radial_rows``).
    """
    inner_radius, outer_radius = float(inner_radius), float(outer_radius)
    sigma_inner = np.sqrt(1.0 - inner_radius / outer_radius)
    if coordinate not in ("crossing", "flux"):
        raise ValueError("Choose a crossing or flux radial coordinate.")
    ratio = None
    if coordinate == "flux":
        if geometric or pieces not in (None, 1) or len(closed_apex_knots(items)) > 2:
            raise ValueError("Use a single flux panel with global closed profiles.")
        ratio = inner_radius / outer_radius
        pieces = 1
    compact = pieces is not None
    if pieces is None:
        pieces = max_degree * (outer_radius - inner_radius) / (split * inner_radius)
    elif isinstance(pieces, bool) or not isinstance(pieces, (int, np.integer)) or pieces < 1:
        raise ValueError("Use a positive integer number of radial pieces.")
    knots = closed_apex_knots(items)
    heights = inner_radius + (outer_radius - inner_radius) * knots
    segments = np.maximum(1, np.ceil(pieces * np.diff(knots)).astype(int))
    radii = [[outer_radius]]
    for j in reversed(range(len(segments))):
        subdivide = np.geomspace if geometric else np.linspace
        radii.append(subdivide(heights[j + 1], heights[j], segments[j] + 1)[1:])
    radii = np.concatenate(radii)
    edges = np.sqrt(np.maximum(1.0 - radii / outer_radius, 0.0))
    edges[-1] = sigma_inner
    breaks = crossing_breaks(items)
    if len(breaks) == 4:
        # At the last tied tube x² = sigma² + (1-sigma²) a².
        # Resolve its change of scale at sigma ~ a. The first
        # crossing panel already concentrates nodes quadratically
        # in sigma. Keep its uppermost radius distinct from r_c.
        first = 4 * breaks[1]
        if ratio is None:
            z_min = (1 + legendre.leggauss(int(nodes_per_piece))[0][0]) / 2
            first = max(first, np.sqrt(np.finfo(float).eps) / z_min**2)
        if first < edges[1]:
            extra = int(np.ceil(np.log(edges[1] / first) / np.log(4)))
            edges = np.r_[0, np.geomspace(first, edges[1], extra + 1)[:-1], edges[1:]]
    weights = legendre.leggauss(int(nodes_per_piece))[1]
    cumulative = cumulative_matrix(nodes_per_piece)
    sigma, sigma_weights, left, right = [], [], [], []
    for index in range(edges.size - 1):
        values, jacobian = _piece_sigma(edges, int(nodes_per_piece), index, ratio)
        sigma.append(values)
        sigma_weights.append(weights * jacobian)
        left.append(cumulative * jacobian[None, :])
        right.append(weights[None, :] * jacobian[None, :] - cumulative * jacobian[None, :])
    sigma = np.concatenate(sigma)
    # The closest shell lies O(nodes_per_piece**-8) from R_M.
    # Rounding it onto the boundary would omit the closed belt.
    radius = outer_radius * (1.0 - sigma**2)
    if radius[0] >= outer_radius or radius[-1] <= inner_radius or np.any(np.diff(radius) >= 0):
        raise ValueError("Radial nodes must be distinct and interior. Use fewer nodes per piece.")
    dr_dsigma = 2.0 * outer_radius * sigma
    count = sigma.size
    above, below = np.zeros((count, count)), np.zeros((count, count))
    all_weights = np.concatenate(sigma_weights)
    offset = 0
    for piece_left, piece_right in zip(left, right, strict=True):
        n = piece_left.shape[0]
        piece = slice(offset, offset + n)
        above[piece, :offset] = all_weights[None, :offset]
        above[piece, piece] = piece_left
        below[piece, piece] = piece_right
        below[piece, offset + n :] = all_weights[None, offset + n :]
        offset += n
    return {
        "radius": radius,
        "weight": all_weights * dr_dsigma,
        "above": above * dr_dsigma[None, :],
        "below": below * dr_dsigma[None, :],
        "edges": edges,
        "nodes_per_piece": int(nodes_per_piece),
        "outer_radius": outer_radius,
        "green_gram": compact,
        "flux_ratio": ratio,
    }


def _flux_interval(edges, k, ratio):
    """Convert a radial panel from crossing cosine to flux label."""
    if len(edges) == 2:
        return 0.0, 1.0
    z = edges[k : k + 2]
    return z * np.sqrt(ratio / ((1 - ratio) * (1 - z**2)))


def _piece_sigma(edges, count, k, ratio=None):
    """Return sigma nodes and d sigma / d node of piece k.

    The piece next to R_M uses ``sigma = b z**2``, z = (node + 1)/2.
    """
    nodes = legendre.leggauss(count)[0]
    a, b = edges[k], edges[k + 1]
    if ratio is not None:
        start, end = _flux_interval(edges, k, ratio)
        u = start + (end - start) * (1 + nodes) / 2
        d = ratio + (1 - ratio) * u**2
        scale = edges[-1]
        return scale * u / np.sqrt(d), scale * ratio * (end - start) / (2 * d**1.5)
    if k == 0:
        z = (nodes + 1.0) / 2.0
        return b * z**2, b * z
    return (a + b) / 2.0 + (b - a) / 2.0 * nodes, np.full_like(nodes, (b - a) / 2.0)


def _radial_rows(rule, radii):
    """Return rows integrating nodal f dr from radii to R_M and to R_I.

    ``(above, below)``, each (targets, nodes), for a rule of
    ``gap_radial_rule``. Within the target's piece the interpolant is
    integrated; other pieces enter whole, without global subtraction.
    """
    edges, count, outer = rule["edges"], rule["nodes_per_piece"], rule["outer_radius"]
    radii = np.atleast_1d(np.asarray(radii, dtype=float))
    above = np.zeros((radii.size, rule["weight"].size))
    below = np.zeros_like(above)
    for t, radius in enumerate(radii):
        sigma = np.sqrt(max(1.0 - radius / outer, 0.0))
        k = min(int(np.searchsorted(edges, sigma, side="right")) - 1, edges.size - 2)
        values, jacobian = _piece_sigma(edges, count, k, rule.get("flux_ratio"))
        target = _panel_coordinate(rule, k, sigma)
        piece = slice(k * count, (k + 1) * count)
        # Integral from the piece's R_M end to the target, in |dr|.
        partial = _cumulative_rows(count, target)[0] * jacobian * 2.0 * outer * values
        above[t, : piece.start] = rule["weight"][: piece.start]
        above[t, piece] = partial
        below[t, piece] = rule["weight"][piece] - partial
        below[t, piece.stop :] = rule["weight"][piece.stop :]
    return above, below


def _shell_crossings(main_field, latitude, longitude, radius):
    """Return the model grid and field at magnetic coordinates."""
    lat, lon = np.broadcast_arrays(np.asarray(latitude, float), np.asarray(longitude, float))
    lat, lon = main_field.magnetic_to_geographic_coordinates(lat.ravel(), lon.ravel())
    lat, lon = main_field.geo_to_model_coordinates(lat, lon)
    grid = SphericalGrid(lat=lat, lon=lon)
    return grid, np.asarray(main_field.evaluate(grid, radius))


def _dipole_pole(main_field):
    """Return the model-frame unit vector to the dipole frame's pole."""
    lat, lon = main_field.magnetic_to_geographic_coordinates(np.array([90.0]), np.array([0.0]))
    lat, lon = main_field.geo_to_model_coordinates(lat, lon)
    lat, lon = np.deg2rad(float(lat[0])), np.deg2rad(float(lon[0]))
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _magnetic_azimuth(pole, grid):
    """Return cos and sin of the azimuth of magnetic north on a grid.

    The azimuth is measured from model north towards model east;
    magnetic north points to the dipole frame's pole.
    """
    lat, lon = np.deg2rad(90.0 - np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
    north = np.cos(lat) * pole[2] - np.sin(lat) * (np.cos(lon) * pole[0] + np.sin(lon) * pole[1])
    east = np.cos(lon) * pole[1] - np.sin(lon) * pole[0]
    norm = np.hypot(north, east)
    return np.stack((north / norm, east / norm))


def _traced_crossings(main_field, footprints, inner, radius, apex):
    """Map footprints to a shell, descending from each nearby apex."""
    start = np.asarray(footprints.theta), np.asarray(footprints.phi)
    theta, phi = main_field.map_along_field_lines(radius, inner, *start)
    theta, phi = np.array(theta, dtype=float), np.array(phi, dtype=float)
    # Lines peaking under 10 m above the shell: from the apex.
    near = (apex - radius < 10.0) | ~np.isfinite(theta)
    if np.any(near):
        theta[near], phi[near] = near_apex_crossings(
            main_field, inner, radius, start[0][near], start[1][near], apex[near]
        )
    return SphericalGrid(theta=theta, phi=phi)


def _shell_part(
    main_field, rule, crossing, flux, alpha, radius, sign, pole, footprints=None, inner=None
):
    """Carry footprints of a crossing rule to a shell as one part.

    Footprints at magnetic latitude ``lat`` cross a shell of apex
    latitude ``apex`` where ``|sin(latitude)|`` is
    ``crossing_cosine(lat, apex)``, at their own magnetic longitude:
    the field-line label identity of a centered dipole. ``crossing`` is
    that cosine for every tau node, computed without cancellation by the
    caller (tau itself for the shell's own closed rule, also next to
    tangency). ``sign`` selects the hemisphere. ``flux`` and ``alpha``
    (points, items) belong to the footprints, tau-major. Nodes are
    returned in increasing latitude.

    With ``footprints`` (the hemisphere's footprint grid on the inner
    sphere of radius ``inner``), nodes are placed by mapping each
    footprint along its field line to the shell instead, as a traced
    geometry requires; ``x`` is then the sine of the node's latitude
    about ``pole``, averaged over longitude. ``product`` in the rule
    records whether the rows are latitude circles about ``pole`` with
    nodes at their label longitudes (axisymmetric fields with labels in
    their own frame), which the exact pairing needs.
    """
    count, longitudes = rule["tau_weights"].size, rule["longitude"].size
    x = sign * np.asarray(crossing, dtype=float)
    product = True
    if footprints is None:
        grid, B = _shell_crossings(
            main_field, np.rad2deg(np.arcsin(x))[:, None], rule["longitude"][None, :], radius
        )
    else:
        grid = footprints
        if radius > inner:
            label = np.repeat(np.abs(rule["latitude"]), longitudes)
            apex = apex_radius(main_field, label, inner)
            grid = _traced_crossings(main_field, footprints, inner, radius, apex)
        B = np.asarray(main_field.evaluate(grid, radius))
        t, p = np.deg2rad(np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
        unit = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
        product = _product_rows(main_field.frame, unit, rule["longitude"], (count, longitudes))
        x = (pole @ unit).reshape(count, longitudes).mean(axis=1)
    shape = (count, longitudes)
    solid_angle = (flux / (np.abs(B[0]) * radius**2)).reshape(shape)
    step = 2.0 * np.pi / longitudes
    order = slice(None, None, -1) if sign < 0 else slice(None)
    jr = (B[0][:, None] * alpha).T.reshape((-1,) + shape)
    azimuth = _magnetic_azimuth(pole, grid).reshape((2,) + shape)
    return {
        "grid": SphericalGrid(
            theta=grid.theta.reshape(shape)[order].ravel(),
            phi=grid.phi.reshape(shape)[order].ravel(),
        ),
        "solid_angle": solid_angle[order],
        "dipole": footprints is None,
        "jr": jr[:, order, :],
        "field": B.reshape((3,) + shape)[:, order, :],
        "rule": {
            "x": x[order],
            "dx": (solid_angle / (rule["tau_weights"][:, None] * step)).mean(axis=1)[order],
            "weights": rule["tau_weights"][order],
            "cumulative": rule["cumulative"],
            "longitude": np.deg2rad(rule["longitude"]),
            "azimuth": azimuth[:, order, :],
            "tau_max": rule["tau_max"],
            "sign": sign,
            "product": product,
        },
    }


def _product_rows(frame, unit, longitude, shape, tolerance=1e-8):
    """Return whether nodes form latitude circles at label longitudes.

    ``frame`` (rows x, y, z) is the labels' frame, ``unit`` (3, nodes)
    the node directions in rows of ``shape``, ``longitude`` the label
    longitudes (degrees) of the columns. Both the latitude spread along
    a row and the displacement from the label longitude must stay below
    ``tolerance`` (radians); tracing noise stays far below it.
    """
    local = (frame @ unit).reshape((3,) + shape)
    spread = np.ptp(local[2], axis=1)
    angle = np.arctan2(local[1], local[0]) - np.deg2rad(longitude)[None, :]
    offset = np.abs((angle + np.pi) % (2.0 * np.pi) - np.pi) * np.hypot(local[0], local[1])
    return bool(np.max(spread) < tolerance and np.max(offset) < tolerance)


def _empty_part(item_count, longitude):
    """Return a part without nodes: no closed line crosses R_M."""
    return {
        "grid": None,
        "solid_angle": np.zeros((0, longitude.size)),
        "jr": np.zeros((item_count, 0, longitude.size)),
        "field": np.zeros((3, 0, longitude.size)),
        "rule": {
            "x": np.zeros(0),
            "dx": np.zeros(0),
            "weights": np.zeros(0),
            "cumulative": np.zeros((0, 0)),
            "longitude": np.deg2rad(longitude),
            "azimuth": np.zeros((2, 0, longitude.size)),
            "tau_max": 0.0,
            "sign": 0,
            "product": True,
        },
    }


def _crossing_shell(main_field, items, panels, closed_parts, radius, sigma, pole):
    """Carry each crossing interval and its inner edge to one shell.

    For a dipole, x² = sigma² + (1 - sigma²) tau² where x is
    sin(latitude) and sigma is its magnitude at the grazing line.
    The two loads at the same edge see separate line currents.
    Ampere's law sees their sum, at one location on each leg.
    """
    parts, sheets = list(closed_parts), []
    scale = np.sqrt(1.0 - sigma**2)
    for panel in panels:
        rule = panel["rule"]
        longitude = rule["longitude"]
        tau = rule["tau_min"]
        crossing = np.hypot(sigma, scale * rule["tau"])
        for side, sign in (("south", -1), ("north", 1)):
            part = _shell_part(
                main_field,
                rule,
                crossing,
                panel[f"{side}_flux"],
                panel[f"{side}_alpha"],
                radius,
                sign,
                pole,
            )
            part["rule"].update(tau=rule["tau"][::sign], tau_min=tau, sigma=sigma)
            x = sign * np.hypot(sigma, scale * tau)
            grid, field = _shell_crossings(main_field, np.rad2deg(np.arcsin(x)), longitude, radius)
            current = sheet_current_matrix(items, longitude, f"sheet_{side}", tau=tau)
            sheet = {
                "grid": grid,
                "current": current.T,
                "line_weight": np.full(longitude.size, 2.0 * np.pi / longitude.size),
                "field": field,
                "branch": sign,
                "rule": {"x": x, "tau": tau, "longitude": np.deg2rad(longitude)},
            }
            # Both lists run from the southern to the northern pole.
            if sign < 0:
                parts.insert(0, part)
                sheets.insert(0, sheet)
            else:
                parts.append(part)
                sheets.append(sheet)
    # No sheet between the two closed parts at the equator.
    for i, sheet in enumerate(sheets):
        sheet["rule"]["before"] = i + 1 + (i >= len(panels))
    return parts, sheets


def gap_shell_quadrature(
    main_field, items, inner_radius, outer_radius, radius, caps, closed_count
):
    """Return the radial current of every item on one shell.

    ``caps`` is the cap footprint data of ``gap_cap_footprints``; the
    radius may be R_I or R_M themselves. Returns ``parts`` and
    ``sheets``, the shell current distribution:

    * four area parts from the south pole: southern cap, southern and
      northern closed lines, northern cap (no closed lines on R_M).
      Each holds the crossing ``grid``, ``solid_angle`` (nodes,
      longitudes), ``jr`` (items, nodes, longitudes) in A/m^2 and the
      background ``field`` (3, nodes, longitudes) in tesla;
    * two separatrix sheets, south then north, crossing the shell along
      a curve: ``grid``, ``current`` (items, points) in A per radian of
      magnetic longitude, ``line_weight`` (radians per point) and
      ``field``.

    Every part and sheet also carries its ``rule``: latitude nodes ``x``
    (sine of dipole latitude), ``dx`` (dx per unit part variable), Gauss
    weights, cumulative matrix and longitudes (radians) of the
    latitude-longitude product structure of a centered dipole. Parts
    add the ``azimuth`` of magnetic north (cos, sin; from model north
    towards east), which rotates dipole-frame vectors to the model.

    For a coupling sphere below the last closed apex, each cap
    above is split into a part for each crossing interval. Each
    interval has its own sheet at its equatorward edge. Both
    lists run south to north. The sheet rule gives its crossing
    cosine ``tau`` and the index ``before`` of the next area part.
    """
    traced = bool(getattr(main_field, "traced", False))
    if not (traced or is_dipole_kind(main_field.kind)):
        raise NotImplementedError("Gap shell quadrature needs a dipole or a traced geometry.")
    pole = main_field.frame[2] if traced else _dipole_pole(main_field)
    separatrix = caps["separatrix_latitude"]
    if radius <= inner_radius:
        # Every closed line crosses the inner sphere at its footprint.
        apex = 0.0
    else:
        apex = separatrix_magnetic_latitude(main_field, inner_radius, min(radius, outer_radius))
    if "panels" in caps:
        tau_max = np.sqrt((outer_radius - radius) / outer_radius)
        rule = caps["panels"][0]["rule"]
    else:
        tau_max = float(crossing_cosine(separatrix, apex))
        rule = caps["rule"]
    longitudes = rule["longitude"].size
    if radius < outer_radius:
        closed = crossing_rule_footprints(main_field, apex, tau_max, closed_count, longitudes)
        closed["cumulative"] = cumulative_matrix(closed_count) * tau_max / 2.0
        closed["tau_max"] = tau_max
        north_Br = np.asarray(main_field.evaluate(closed["north"], inner_radius))[0]
        flux = np.abs(north_Br) * inner_radius**2 * np.asarray(closed["north"].area_weights)
        alpha = fac_rule_matrix(items, closed, "closed", separatrix)
        closed_parts = [
            _shell_part(
                main_field,
                closed,
                closed["tau"],
                flux,
                alpha,
                radius,
                sign,
                pole,
                footprints=closed["north" if sign > 0 else "south"] if traced else None,
                inner=inner_radius,
            )
            for sign in (-1, 1)
        ]
    else:
        closed_parts = [_empty_part(len(items), rule["longitude"]) for _ in range(2)]
    if "panels" in caps:
        return _crossing_shell(
            main_field, items, caps["panels"], closed_parts, radius, tau_max, pole
        )
    cap_crossing = crossing_cosine(rule["latitude"], apex)
    south = (caps["south_flux"], caps["south_alpha"])
    north = (caps["north_flux"], caps["north_alpha"])
    south_feet, north_feet = (rule["south"], rule["north"]) if traced else (None, None)
    parts = [
        _shell_part(
            main_field, rule, cap_crossing, *south, radius, -1, pole, south_feet, inner_radius
        ),
        *closed_parts,
        _shell_part(
            main_field, rule, cap_crossing, *north, radius, 1, pole, north_feet, inner_radius
        ),
    ]
    sheets = []
    for kind, sign in (("sheet_south", -1.0), ("sheet_north", 1.0)):
        if traced:
            lat, lon = main_field.magnetic_to_geographic_coordinates(
                np.full(longitudes, sign * separatrix), rule["longitude"]
            )
            lat, lon = main_field.geo_to_model_coordinates(lat, lon)
            theta, phi = 90.0 - np.asarray(lat), np.asarray(lon)
            if radius > inner_radius and outer_radius - radius < 10.0:
                # Separatrix lines peak at R_M: next to it, from apex.
                apex = np.full(longitudes, outer_radius)
                theta, phi = near_apex_crossings(
                    main_field, inner_radius, radius, theta, phi, apex
                )
            elif radius > inner_radius:
                theta, phi = main_field.map_along_field_lines(radius, inner_radius, theta, phi)
            grid = SphericalGrid(theta=np.asarray(theta), phi=np.asarray(phi))
            B = np.asarray(main_field.evaluate(grid, radius))
            t, p = np.deg2rad(np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
            unit = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
            sheet_x = float(np.mean(pole @ unit))
            product = _product_rows(main_field.frame, unit, rule["longitude"], (1, longitudes))
        else:
            latitude = np.full(longitudes, np.rad2deg(np.arcsin(sign * tau_max)))
            grid, B = _shell_crossings(main_field, latitude, rule["longitude"], radius)
            sheet_x, product = sign * tau_max, True
        sheets.append(
            {
                "grid": grid,
                "current": sheet_current_matrix(items, rule["longitude"], kind).T
                * caps["sheet_profile"],
                "line_weight": np.full(longitudes, 2.0 * np.pi / longitudes),
                "field": B,
                "branch": sign,
                "rule": {
                    "x": sheet_x,
                    "longitude": np.deg2rad(rule["longitude"]),
                    "product": product,
                },
            }
        )
    return parts, sheets


def sheet_measures(sheets):
    """Keep both line currents per radian and their crossing grids.

    ``sheet_branch`` marks the separatrix leg of every point (-1 south,
    +1 north), or NaN for a sheet built without its ``branch``.
    """
    return dict(
        sheet_grid=SphericalGrid(
            theta=np.concatenate([s["grid"].theta for s in sheets]),
            phi=np.concatenate([s["grid"].phi for s in sheets]),
        ),
        sheet_current=np.concatenate([s["current"] for s in sheets], axis=1),
        sheet_longitude=np.concatenate([s["rule"]["longitude"] for s in sheets]),
        sheet_weight=np.concatenate([s["line_weight"] for s in sheets]),
        sheet_branch=np.concatenate(
            [np.full(s["line_weight"].size, s.get("branch", np.nan)) for s in sheets]
        ),
    )


def gap_cap_footprints(
    main_field,
    items,
    inner_radius,
    outer_radius,
    tau_count,
    longitude_count,
    *,
    flux_weighted_sheets=False,
):
    """Return the cap rule with the flux and alpha of every footprint.

    Computed once and carried to every shell. On a traced field
    the flux per apex height and longitude varies around the rim.
    A cap current proportional to 1/tau therefore approaches that
    longitude profile per d tau. Use the same factor for the line
    currents when flux_weighted_sheets is selected. Normalize by
    its value at label longitude zero on every quadrature grid.

    For a cut below the last closed apex, return a list of
    ``panels`` in increasing crossing cosine. Each uses tau_count
    Gauss nodes and carries its own cumulative integration rule.
    """
    separatrix = separatrix_magnetic_latitude(main_field, inner_radius, outer_radius)
    breaks = crossing_breaks(items)
    if breaks:
        if not is_dipole_kind(main_field.kind) or getattr(main_field, "traced", False):
            raise NotImplementedError("Split crossing intervals require a centered dipole.")
        cumulative = cumulative_matrix(tau_count)
        panels = []
        for a, b in zip(breaks[:-1], breaks[1:], strict=True):
            rule = crossing_rule_footprints(
                main_field, separatrix, b, tau_count, longitude_count, tau_min=a
            )
            rule.update(tau_min=a, tau_max=b, cumulative=cumulative * ((b - a) / 2))
            panel = {"rule": rule}
            for side in ("north", "south"):
                Br = np.asarray(main_field.evaluate(rule[side], inner_radius))[0]
                panel[f"{side}_flux"] = (
                    np.abs(Br) * inner_radius**2 * np.asarray(rule[side].area_weights)
                )
                panel[f"{side}_alpha"] = fac_rule_matrix(items, rule, side, separatrix)
            panels.append(panel)
        return {"separatrix_latitude": separatrix, "panels": panels}
    rule = crossing_rule_footprints(main_field, separatrix, 1.0, tau_count, longitude_count)
    rule["cumulative"] = cumulative_matrix(tau_count) / 2.0
    rule["tau_max"] = 1.0
    data = {"separatrix_latitude": separatrix, "rule": rule, "sheet_profile": 1.0}
    if flux_weighted_sheets and not is_dipole_kind(main_field.kind):
        if not getattr(main_field, "traced", False):
            raise ValueError("Flux weighting requires a traced main field or a dipole.")
        # Use the flux on the surface of apexes once for both legs.
        # Differencing two footprint maps can leave a false mismatch.
        tau = np.r_[0.0, rule["tau"]]
        scale = outer_radius + main_field.apex.RE * 1e3 - EARTH_RADIUS_M
        radius = outer_radius + scale * tau**2 / (1 - tau**2)
        _, density = apex_surface(
            main_field, np.repeat(radius, longitude_count), np.tile(rule["longitude"], len(tau))
        )
        density = density.reshape(len(tau), longitude_count)
        data["sheet_profile"] = density[0] / density[0, 0]
        derivative = 2 * scale * tau[1:] / (1 - tau[1:] ** 2) ** 2
        area = rule["tau_weights"] * derivative * (2 * np.pi / longitude_count)
        flux = (density[1:] * area[:, None]).ravel()
        data["north_flux"] = data["south_flux"] = flux
    else:
        for side in ("north", "south"):
            Br = np.asarray(main_field.evaluate(rule[side], inner_radius))[0]
            data[f"{side}_flux"] = (
                np.abs(Br) * inner_radius**2 * np.asarray(rule[side].area_weights)
            )
    for side in ("north", "south"):
        data[f"{side}_alpha"] = fac_rule_matrix(items, rule, side, separatrix)
    return data


def _fourier(values, longitude, order):
    """Fourier coefficient of order m on uniform longitudes."""
    return np.mean(values * np.exp(-1j * order * longitude), axis=-1)


def _sheet_before(sheets):
    """Map a part to the line source on its southern edge, if any."""
    if len(sheets) == 2:
        # Original four parts: S cap, S closed, N closed, N cap.
        return {1: 0, 3: 1}
    return {s["rule"]["before"]: k for k, s in enumerate(sheets)}


# Gauss rule of the sub-panels between nodes (orders m >= 1).
_PANEL_NODES, _PANEL_WEIGHTS = legendre.leggauss(8)


@functools.cache
def _barycentric(count):
    """Return Gauss-Legendre nodes and their barycentric weights."""
    nodes, weights = legendre.leggauss(int(count))
    signs = (-1.0) ** np.arange(int(count))
    return nodes, signs * np.sqrt((1.0 - nodes**2) * weights)


def _interpolation_rows(count, targets):
    """Return rows interpolating Gauss-Legendre nodal values at targets.

    ``(rows @ f)[t]`` is the interpolating polynomial of ``f`` on the
    ``count`` nodes of [-1, 1] at ``targets[t]`` (barycentric form).
    """
    nodes, weights = _barycentric(count)
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    difference = targets[:, None] - nodes[None, :]
    exact = difference == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = weights[None, :] / difference
        rows = terms / terms.sum(axis=1, keepdims=True)
    hit = exact.any(axis=1)
    rows[hit] = exact[hit].astype(float)
    return rows


def _mercator(y, sign):
    """Return s = artanh(x) from y = 1 - x^2 and the sign of x."""
    y = np.clip(y, 0.0, 1.0)
    with np.errstate(divide="ignore"):
        return sign * 0.5 * np.log((1.0 + np.sqrt(1.0 - y)) ** 2 / y)


def _panel(a, b, spread, order):
    """Return sub-panel points and weights on [a, b] (nu).

    Sub-panels of 8 Gauss points each, enough for exp(m s) to vary by
    about e^3 across one; ``spread`` is the change of s over [a, b]
    (infinite towards a pole, where the integrands are powers of the
    distance to the pole).
    """
    if np.isfinite(spread):
        count = max(1, int(np.ceil(order * spread / 3.0)))
    else:
        count = max(1, int(np.ceil(order / 8.0)))
    edges = np.linspace(a, b, count + 1)
    half = 0.5 * np.diff(edges)
    points = (edges[:-1, None] + half[:, None] * (_PANEL_NODES[None, :] + 1.0)).ravel()
    weights = (half[:, None] * _PANEL_WEIGHTS[None, :]).ravel()
    return points, weights


class _PartKernel:
    """The order-m Green function along one part, between its nodes.

    With s = artanh(x), the order-m Green function of the Legendre
    operator is exp(-m |s - s'|) / (2m). The part's density (per unit
    part variable) is interpolated between nodes divided by
    sqrt(1 - x^2) for odd m: a regular order-m density vanishes like
    (1 - x^2)^(m/2) at the poles, so the quotient is smooth. The kernel
    is evaluated exactly at sub-panel points, all factors at most one:
    irregular content (noise) is not amplified at high order. Panels
    run between the boundaries -1, the nodes and 1 (in nu).
    """

    def __init__(self, part, density, order, sheet_x=None):
        q = part["rule"]
        self.order, self.count = order, q["x"].size
        nodes, _ = _barycentric(self.count)
        self.boundaries = np.concatenate(([-1.0], nodes, [1.0]))
        self.scale = q["weights"].sum() / 2.0  # d tau / d nu
        self.sign = q["sign"]
        self.x = q["x"]
        self.y = (1.0 - q["x"]) * (1.0 + q["x"])
        self.odd = order % 2
        self.smooth = density / np.sqrt(self.y)[None, :] ** self.odd
        # Caps run from their sheet to the pole and are interpolated in
        # 1 - x^2 (a polynomial in tau on dipole shells, even where
        # the crossings crowd the equator next to R_M); closed parts
        # stay away from the poles and are interpolated in x.
        self.cap = q["tau_max"] == 1.0
        self.split_cap = "tau_min" in q
        if self.split_cap:
            self.sigma = q["sigma"]
            self.lower, self.upper = q["tau_min"], q["tau_max"]
            ends, _ = self._crossing_coordinates(np.array([-1.0, 1.0]))
        elif self.cap:
            ends = np.full(2, self.sign * np.inf)
            ends[1 if self.sign < 0 else 0] = np.arctanh(sheet_x)
        else:
            ends = np.arctanh(_interpolation_rows(self.count, [-1.0, 1.0]) @ self.x)
        self.s = np.concatenate(([ends[0]], np.arctanh(self.x), [ends[1]]))
        rules = [
            _panel(a, b, abs(c - d), order)
            for a, b, c, d in zip(
                self.boundaries[:-1], self.boundaries[1:], self.s[:-1], self.s[1:], strict=True
            )
        ]
        self.split = np.cumsum([0] + [points.size for points, _ in rules])
        points = np.concatenate([points for points, _ in rules])
        weights = np.concatenate([weights for _, weights in rules])
        self.points, self.rho = self._samples(points, weights)

    def _crossing_coordinates(self, points):
        """Exact Mercator coordinate and cos²(latitude) in one panel.

        Near the fold x(tau) can bend on arbitrarily short scales.
        Compute x directly, interpolating only the smooth source.
        """
        tau = self.lower + (self.upper - self.lower) * ((1 + self.sign * points) / 2)
        rho = 1.0 - self.sigma**2
        x = np.hypot(self.sigma, np.sqrt(rho) * tau)
        y = rho * (1 - tau) * (1 + tau)
        with np.errstate(divide="ignore"):
            return self.sign * np.log((1 + x) / np.sqrt(y)), y

    def _samples(self, points, weights):
        """Return s and the density times the weights at points."""
        rows = _interpolation_rows(self.count, points)
        if self.split_cap:
            s, y = self._crossing_coordinates(points)
        elif self.cap:
            y = np.clip(rows @ self.y, 0.0, 1.0)
            s = _mercator(y, self.sign)
        else:
            x = rows @ self.x
            y, s = (1.0 - x) * (1.0 + x), np.arctanh(x)
        factor = np.sqrt(y) ** self.odd * weights * self.scale
        return s, (self.smooth @ rows.T) * factor[None, :]

    def _towards(self, s, rho, s_a, s_b):
        """Return the integrals towards b and towards a (items each)."""
        m = self.order
        with np.errstate(invalid="ignore", over="ignore"):
            up = np.exp(-m * np.maximum(s_b - s, 0.0)) if np.isfinite(s_b) else 0.0 * s
            down = np.exp(-m * np.maximum(s - s_a, 0.0)) if np.isfinite(s_a) else 0.0 * s
        return rho @ up, rho @ down

    def panel(self, i):
        """Return the integrals over panel i towards b and towards a.

        That is, of exp(-m (s_b - s)) rho and of exp(-m (s - s_a)) rho
        over the panel from a to b (items each).
        """
        window = slice(self.split[i], self.split[i + 1])
        return self._towards(self.points[window], self.rho[:, window], *self.s[i : i + 2])

    def between(self, a, b, s_a, s_b):
        """Return the same integrals over [a, b] within one panel."""
        points, weights = _panel(a, b, abs(s_b - s_a), self.order)
        s, rho = self._samples(points, weights)
        return self._towards(s, rho, s_a, s_b)


def _decay(order, s_from, s_to):
    """Return exp(-m |s_to - s_from|), zero across a pole."""
    if not (np.isfinite(s_from) and np.isfinite(s_to)):
        return 0.0
    return np.exp(-order * abs(s_to - s_from))


def _exponential_sweeps(parts, sheets, density, jumps, order):
    """Return the one-sided integrals of the order-m Green function.

    ``L`` sums exp(-m (s - s')) over the sources below s, ``R`` sums
    exp(-m (s' - s)) over those above, at every node; chi_m = (L + R)
    / (2m) and dchi_m/dx = (R - L) / (2 (1 - x^2)). Sources ascend in x:
    the southern cap, the southern sheet, the closed parts, the
    northern sheet and the northern cap.
    """
    item_count = density[0].shape[0]
    before = _sheet_before(sheets)
    sheet_x = [float(s["rule"]["x"]) for s in sheets]
    ends = [sheet_x[0]] + [None] * (len(parts) - 2) + [sheet_x[-1]]
    kernels = [
        _PartKernel(p, d, order, end) if p["rule"]["x"].size else None
        for p, d, end in zip(parts, density, ends, strict=True)
    ]
    sheet_s = [float(np.arctanh(x)) for x in sheet_x]
    L, L_start, L_sheet = [None] * len(parts), [None] * len(parts), {}
    value, position = np.zeros(item_count, dtype=complex), -np.inf
    for index, kernel in enumerate(kernels):
        if index in before:
            k = before[index]
            value = value * _decay(order, position, sheet_s[k])
            position = sheet_s[k]
            L_sheet[k] = value.copy()
            value = value + jumps[k]
        if kernel is None:
            L[index] = np.zeros((item_count, 0), dtype=complex)
            L_start[index] = value.copy()
            continue
        s = kernel.s
        value = value * _decay(order, position, s[0]) if np.isfinite(s[0]) else value * 0.0
        L_start[index] = value.copy()
        nodes = np.zeros((item_count, kernel.count), dtype=complex)
        for i in range(kernel.count + 1):
            towards, _ = kernel.panel(i)
            value = value * _decay(order, s[i], s[i + 1]) + towards
            if i < kernel.count:
                nodes[:, i] = value
        L[index], position = nodes, s[-1]
    R, R_end, R_sheet = [None] * len(parts), [None] * len(parts), {}
    value, position = np.zeros(item_count, dtype=complex), np.inf
    for index in reversed(range(len(parts))):
        kernel = kernels[index]
        if kernel is None:
            R[index] = np.zeros((item_count, 0), dtype=complex)
            R_end[index] = value.copy()
        else:
            s = kernel.s
            value = value * _decay(order, s[-1], position) if np.isfinite(s[-1]) else value * 0.0
            R_end[index] = value.copy()
            nodes = np.zeros((item_count, kernel.count), dtype=complex)
            for i in reversed(range(kernel.count + 1)):
                _, towards = kernel.panel(i)
                value = value * _decay(order, s[i], s[i + 1]) + towards
                if i > 0:
                    nodes[:, i - 1] = value
            R[index], position = nodes, s[0]
        if index in before:
            k = before[index]
            value = value * _decay(order, sheet_s[k], position)
            position = sheet_s[k]
            R_sheet[k] = value.copy()
            value = value + jumps[k]
    return {
        "L": L,
        "R": R,
        "L_start": L_start,
        "R_end": R_end,
        "L_sheet": L_sheet,
        "R_sheet": R_sheet,
        "kernels": kernels,
    }


def _green_passes(parts, sheets, radius, order):
    """Solve -Lap chi_m = c_m in latitude for one Fourier order.

    ``c_m(x)`` is the order-m coefficient of jr on the shell, including
    the sheets as delta functions of x. Returns per part ``derivative``
    (d chi_m/dx at the nodes) and, for m >= 1, ``potential`` (chi_m) and
    its values at the sheets. For m = 0 the monopole is removed, and
    ``derivative = -F/(1 - x^2)``, F the mean-free cumulative current.
    For m >= 1 the Green function is exp(-m |s - s'|) / (2m) with s =
    artanh(x) (``_exponential_sweeps``).
    """
    density, jumps = _current_mode(parts, sheets, radius, order)
    return _green_response(parts, sheets, density, jumps, order)


def _current_mode(parts, sheets, radius, order):
    """Return the Fourier amplitudes per label and per sheet."""
    rules = [p["rule"] for p in parts]
    density = [
        _fourier(p["jr"], q["longitude"], order) * q["dx"][None, :]
        for p, q in zip(parts, rules, strict=True)
    ]
    jumps = [_fourier(s["current"], s["rule"]["longitude"], order) / radius**2 for s in sheets]
    return density, jumps


def _green_response(parts, sheets, density, jumps, order):
    """Apply the latitude Green function to the specified sources."""
    item_count = density[0].shape[0]
    rules = [p["rule"] for p in parts]
    if order == 0:
        cumulative, values = np.zeros(item_count), []
        before = _sheet_before(sheets)
        for index, (q, d) in enumerate(zip(rules, density, strict=True)):
            if index in before:
                cumulative = cumulative + jumps[before[index]].real
            values.append(cumulative[:, None] + d.real @ q["cumulative"].T)
            cumulative = cumulative + d.real @ q["weights"]
        F = [
            v - (q["x"][None, :] + 1.0) * cumulative[:, None] / 2.0
            for q, v in zip(rules, values, strict=True)
        ]
        derivative = [-f / (1.0 - q["x"][None, :] ** 2) for q, f in zip(rules, F, strict=True)]
        return {"F": F, "derivative": derivative, "monopole": cumulative / 2}
    sweeps = _exponential_sweeps(parts, sheets, density, jumps, order)
    potential, derivative = [], []
    for q, L, R in zip(rules, sweeps["L"], sweeps["R"], strict=True):
        potential.append((L + R) / (2.0 * order))
        derivative.append((R - L) / (2.0 * (1.0 - q["x"][None, :] ** 2)))
    at_sheets = [
        (sweeps["L_sheet"][k] + sweeps["R_sheet"][k] + jumps[k]) / (2.0 * order)
        for k in range(len(sheets))
    ]
    return {"potential": potential, "derivative": derivative, "at_sheets": at_sheets, **sweeps}


def _green_at(parts, passes, order, index, tau, x):
    """Return chi_m (items,) at one point of part ``index``.

    The point has part variable ``tau`` (|x| on closed parts, the cap
    variable on caps) and dipole-frame ``x`` (sine of latitude).
    ``passes`` is ``_green_passes`` for this order. The partial
    integrals within the part use its interpolant, so the result is as
    accurate as at the nodes. For m = 0, chi has zero mean.
    """
    q = parts[index]["rule"]
    count = q["weights"].size
    # Stored nodes ascend in x, so the south reverses the panel.
    a = q.get("tau_min", 0.0)
    width = q["tau_max"] - a
    nu = q["sign"] * (2.0 * (tau - a) / width - 1.0)
    if order == 0:
        rows = _cumulative_rows(count, nu)[0] * width / 2.0
        # dchi/dx = -F/(1 - x^2) and, for zero mean,
        # chi(1) = -int F/(1 - x) dx / 2.
        slopes, means, totals = [], 0.0, []
        for d, f, p in zip(passes["derivative"], passes["F"], parts, strict=True):
            slope = -d * p["rule"]["dx"][None, :]
            slopes.append(slope)
            totals.append(slope @ p["rule"]["weights"])
            means = means + (f * p["rule"]["dx"] / (1.0 - p["rule"]["x"])) @ p["rule"]["weights"]
        above = sum(totals[index + 1 :], np.zeros_like(totals[index]))
        return -0.5 * means + above + totals[index] - slopes[index] @ rows
    kernel = passes["kernels"][index]
    b, s = kernel.boundaries, kernel.s
    point = float(np.arctanh(x))
    # The panel holding the point: between boundaries i and i + 1.
    i = int(np.clip(np.searchsorted(b, nu, side="right") - 1, 0, count))
    below = passes["L_start"][index] if i == 0 else passes["L"][index][:, i - 1]
    above = passes["R_end"][index] if i == count else passes["R"][index][:, i]
    towards, _ = kernel.between(b[i], nu, s[i], point)
    _, back = kernel.between(nu, b[i + 1], point, s[i + 1])
    L = below * _decay(order, s[i], point) + towards
    R = above * _decay(order, point, s[i + 1]) + back
    return (L + R) / (2.0 * order)


def _product_structure(parts, sheets):
    """Return the highest Fourier order the longitude rule resolves.

    Raise for distributions without the latitude-longitude product
    structure: they need another evaluation of the pairing.
    """
    rules = [item.get("rule") for item in (*parts, *sheets)]
    if not all(rule is not None and rule.get("product", True) for rule in rules):
        raise NotImplementedError(
            "This evaluation needs latitude-longitude product parts (centered dipole, or "
            "an axisymmetric field labelled in its own frame); pair other traced shells "
            "by subtraction (shell_current_pairing_by_subtraction)."
        )
    return (parts[0]["rule"]["longitude"].size - 1) // 2


def _crossing_work(q, F, density, monopole):
    """Integrate F F' dx/(1-x²) through a dipole crossing interval.

    Very near the cut dx/dtau changes rapidly next to the fold.
    Use positive quadrature in u, as for the poloidal projection.
    In increasing tau, F + monopole*x is a polynomial of degree n
    for a density of degree n-1. Its highest Legendre term vanishes
    at all n Gauss nodes. Recover that term from the density using
    (2n-1) P_(n-1) = (P_n - P_(n-2))'.
    """
    n, sign, sigma = q["x"].size, q["sign"], q["sigma"]
    tau, weights, targets = _crossing_projection(n, sigma, q["tau_min"], q["tau_max"])
    nodes, _ = _barycentric(n)
    highest = legendre.legval(nodes, np.r_[np.zeros(n - 1), 1.0])
    leading = sign / 2 * (density.real[:, ::sign] @ (q["weights"][::sign] * highest))
    polynomial = (F + monopole[:, None] * q["x"])[:, ::sign]
    values = polynomial @ _interpolation_rows(n, targets).T
    values += leading[:, None] * legendre.legval(targets, np.r_[np.zeros(n), 1.0])
    values -= monopole[:, None] * sign * np.hypot(sigma, np.sqrt(1 - sigma**2) * tau)
    return (values * (weights * tau / (1 - tau**2))) @ values.T


def _mode_work(parts, sheets, density, jumps, order):
    """Pair the sources of one Fourier order with their potentials."""
    passes = _green_response(parts, sheets, density, jumps, order)
    count = density[0].shape[0]
    if order == 0:
        energy = np.zeros((count, count))
        for part, F, d in zip(parts, passes["F"], density, strict=True):
            q = part["rule"]
            if q.get("sigma", 0.0) > 0:
                energy += _crossing_work(q, F, d, passes["monopole"])
            else:
                energy += (F * q["weights"] * q["dx"] / (1.0 - q["x"] ** 2)) @ F.T
        return 2.0 * np.pi * energy
    energy = np.zeros((count, count), dtype=complex)
    for part, d, chi in zip(parts, density, passes["potential"], strict=True):
        energy += (np.conj(d) * part["rule"]["weights"][None, :]) @ chi.T
    for jump, chi in zip(jumps, passes["at_sheets"], strict=True):
        energy += np.outer(np.conj(jump), chi)
    return 4.0 * np.pi * energy.real


def shell_current_pairing(parts, sheets, radius):
    """Return ``<jr_i, (-Lap_S)^-1 jr_j>`` over the sphere S_r, in A^2.

    The pairing of the radial currents of every item pair on one shell,
    with physical area and the surface Laplacian of radius r; the
    toroidal inductance is ``mu0 int pairing dr``. It depends only on
    the current distribution (``gap_shell_quadrature``): area parts and
    line sources. The monopole is removed: items with net current are
    paired as if closed by a uniform return current, which leaves every
    current-free combination unchanged.

    The present evaluation is exact for distributions whose parts are
    latitude-longitude products in one spherical frame, as on centered
    dipoles: Fourier modes in longitude and the Green function of the
    Legendre operator in latitude. Other geometries need another
    evaluation of the same pairing.
    """
    max_order = _product_structure(parts, sheets)
    item_count = parts[0]["jr"].shape[0]
    result = np.zeros((item_count, item_count))
    counts = [p["rule"]["x"].size for p in parts]
    rows = sum(counts) + len(sheets)
    if rows < item_count:
        # The Green function acts only on latitude. When many
        # circuits share these rows, pair the unit sources once per
        # order, including one source for each independent sheet.
        unit = np.eye(rows)
        profiles = np.split(unit[:, : sum(counts)], np.cumsum(counts)[:-1], axis=1)
        rims = list(unit[:, sum(counts) :].T)
    for order in range(max_order + 1):
        density, jumps = _current_mode(parts, sheets, radius, order)
        if rows >= item_count:
            result += _mode_work(parts, sheets, density, jumps, order)
        else:
            kernel = _mode_work(parts, sheets, profiles, rims, order)
            currents = np.column_stack([*density, *jumps])
            for values in (currents.real, currents.imag):
                amplitudes = np.ascontiguousarray(values)
                result += (amplitudes @ kernel) @ amplitudes.T
    return radius**4 * 0.5 * (result + result.T)


def _shell_vectors(grid):
    """Return Cartesian unit vectors (points, 3) in the model frame."""
    t = np.deg2rad(np.asarray(grid.theta))
    p = np.deg2rad(np.asarray(grid.phi))
    return np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), 1)


def _shell_points(parts, sheets, radius):
    """Return unit vectors and measures of a shell's nodes.

    Measures are j_r times solid angle for area nodes and the sheet
    current times its angular extent over r^2 for line nodes, both in
    A/m^2 sr. Every part and sheet consists of rows of nodes at the
    same magnetic longitudes, so node ``n`` lies in row ``n // L`` and
    column ``n % L`` for L longitudes.
    """
    vectors, measures = [], []
    for part in parts:
        if part["grid"] is None:
            continue
        vectors.append(_shell_vectors(part["grid"]))
        measures.append((part["jr"] * part["solid_angle"][None]).reshape(part["jr"].shape[0], -1))
    for sheet in sheets:
        vectors.append(_shell_vectors(sheet["grid"]))
        measures.append(sheet["current"] * sheet["line_weight"][None, :] / radius**2)
    return np.vstack(vectors), np.hstack(measures)


def _row_offsets(vectors, columns, offsets):
    """Return row positions shifted by fractions of a longitude step.

    ``vectors`` (rows * columns, 3) is periodic along each row; the
    result (rows, columns, offsets, 3) is its trigonometric
    interpolation at longitude j + s for every offset s (in steps).
    """
    rows = vectors.reshape(-1, columns, 3)
    spectrum = np.fft.fft(rows, axis=1)
    k = np.fft.fftfreq(columns, d=1.0 / columns)
    phase = np.exp(2j * np.pi * k[None, :] * np.asarray(offsets)[:, None] / columns)
    shifted = np.fft.ifft(spectrum[:, None, :, :] * phase[None, :, :, None], axis=2).real
    shifted = np.moveaxis(shifted, 1, 2)
    return shifted / np.linalg.norm(shifted, axis=-1, keepdims=True)


def _chord_kernel(a, b, c, d):
    """Return -ln(|a - b| / |c - d|) / (2 pi), the correction kernel.

    From chord lengths of unit vectors: equal to -ln((1 - a.b) /
    (1 - c.d)) / (4 pi), without the cancellation of the dot products
    for close points. Coinciding points give non-finite values.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(c - d, axis=-1)
        return -np.log(ratio) / (2.0 * np.pi)


def _row_rule(columns, smallest=1e-10):
    """Return offsets (longitude steps) and weights over one period.

    Six Gauss points on every step, except the two steps next to the
    target, which are split geometrically down to ``smallest`` (four
    points per panel): there the chord to a row much closer than one
    step turns from across the rows to along them.
    """
    nodes, weights = legendre.leggauss(6)
    points, rule = [], []
    for start in [m for m in range(-(columns // 2), columns - columns // 2) if m not in (-1, 0)]:
        points.append(start + 0.5 * (nodes + 1.0))
        rule.append(0.5 * weights)
    nodes, weights = legendre.leggauss(4)
    edges = smallest * 2.0 ** np.arange(int(np.ceil(np.log2(1.0 / smallest))))
    edges = np.concatenate(([0.0], edges[edges < 1.0], [1.0]))[1:]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        panel = a + (b - a) * 0.5 * (nodes + 1.0)
        points += [panel, -panel]
        rule += [(b - a) * 0.5 * weights] * 2
    return np.concatenate(points), np.concatenate(rule)


def _cardinal_rows(columns, offsets):
    """Return trigonometric cardinal functions (offsets, columns).

    Row ``s`` holds the weights of the nodes of relative column c in
    the row's trigonometric interpolant at offset s (in steps).
    """
    k = np.fft.fftfreq(columns, d=1.0 / columns)
    phase = np.exp(2j * np.pi * np.asarray(offsets)[:, None] * k[None, :] / columns)
    return np.fft.fft(phase, axis=1).real / columns


def _row_batch_size(rows, columns, offsets):
    """Target 1 MiB per kernel or shifted array, one row minimum."""
    targets = rows * columns
    row_bytes = columns * max(targets, 3 * offsets) * np.dtype(float).itemsize
    return min(rows, max(1, 1024**2 // row_bytes))


def _row_positions(vectors, cardinal):
    """Interpolate unit vectors on each row and return unit vectors."""
    positions = cardinal @ vectors
    return positions / np.linalg.norm(positions, axis=-1, keepdims=True)


def _kernel_matrix(x, u, xs, us):
    """Pair target and source nodes on the traced and reference rows."""
    dx, du = 1.0 - x @ xs.T, 1.0 - u @ us.T
    # Use chords at short distances where 1 - x.y loses precision.
    # Coincident points are replaced in the near-row integral.
    a, b = np.nonzero((dx < 1e-6) | (du < 1e-6))
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = -np.log(dx / du) / (4.0 * np.pi)
    kernel[a, b] = _chord_kernel(x[a], xs[b], u[a], us[b])
    kernel[~np.isfinite(kernel)] = 0.0
    return kernel


def _distant_row_kernel(x, u, xs, us, midpoint):
    """Integrate each source row on twice the longitude grid.

    For the source measures q at the original nodes, the measures
    on the half-step grid are P q, with P the trigonometric
    interpolation matrix. Return (K + K_half P)/2 on the original
    nodes. This suppresses aliasing of the kernel times the current
    where a pair of rows passes through the near-row threshold.
    """
    columns = len(midpoint)
    X = _row_positions(xs.reshape(-1, columns, 3), midpoint)
    U = _row_positions(us.reshape(-1, columns, 3), midpoint)
    half = _kernel_matrix(x, u, X.reshape(-1, 3), U.reshape(-1, 3))
    kernel = _kernel_matrix(x, u, xs, us)
    kernel += (half.reshape(len(x), -1, columns) @ midpoint).reshape(kernel.shape)
    kernel *= 0.5
    return kernel


def _correction_potential(x, u, q, columns):
    """Return the correction potential at every node (nodes, items).

    Integrate -log(|x - x'| / |u - u'|) / (2 pi) against each source
    row. Use two samples per longitude step unless the row's point
    in the target column lies within two steps. There, including
    on the target's own row, replace all its point weights by resolved
    integrals against the trigonometric cardinal functions. Apply the
    resulting weights to all circuits together.
    """
    count = x.shape[0]
    rows = count // columns
    offsets, weights = _row_rule(columns)
    cardinal = _cardinal_rows(columns, offsets)
    midpoint = _cardinal_rows(columns, np.arange(columns) + 0.5)
    column = np.arange(count) % columns
    following = np.arange(count) - column + (column + 1) % columns
    step = np.linalg.norm(x - x[following], axis=1)
    potential = np.zeros((count, q.shape[0]))
    batch = _row_batch_size(rows, columns, offsets.size)
    for first in range(0, rows, batch):
        last = min(first + batch, rows)
        sources = slice(first * columns, last * columns)
        xs, us = x[sources], u[sources]
        kernel = _distant_row_kernel(x, u, xs, us, midpoint)

        # Near rows. Interpolate each geometry once. Accumulate one
        # kernel per row instead of gathering a copy of q per pair.
        X = _row_offsets(xs, columns, offsets)
        U = _row_offsets(us, columns, offsets)
        same_column = np.arange(last - first)[:, None] * columns + column
        distance = np.linalg.norm(xs[same_column] - x[None], axis=2)
        partners, targets = np.nonzero(distance < 2.0 * step[None])
        for start in range(0, targets.size, 128):
            k, r = targets[start : start + 128], partners[start : start + 128]
            j = column[k]
            values = _chord_kernel(x[k, None], X[r, j], u[k, None], U[r, j])
            values[~np.isfinite(values)] = 0.0
            nodes = r[:, None] * columns + (j[:, None] + np.arange(columns)) % columns
            kernel[k[:, None], nodes] = (values * weights) @ cardinal
        potential += kernel @ q[:, sources].T
    return potential


def _pulled_back(parts, sheets, reference_parts, reference_sheets):
    """Return the traced measures on the reference nodes.

    Parts empty on the traced shell (closed lines within the tracing
    accuracy of R_M) are empty on the reference shell too.
    """
    reference_parts = [
        part if part["grid"] is None else reference
        for part, reference in zip(parts, reference_parts, strict=True)
    ]
    pulled = []
    for part, reference in zip(parts, reference_parts, strict=True):
        if part["grid"] is None:
            pulled.append(reference)
            continue
        ratio = part["solid_angle"] / reference["solid_angle"]
        pulled.append({**reference, "jr": part["jr"] * ratio[None]})
    pulled_sheets = [
        {**reference, "current": sheet["current"], "line_weight": sheet["line_weight"]}
        for sheet, reference in zip(sheets, reference_sheets, strict=True)
    ]
    return reference_parts, pulled, pulled_sheets


def shell_current_pairing_by_subtraction(parts, sheets, reference_parts, reference_sheets, radius):
    """Return the toroidal pairing on a traced shell by subtraction.

    The same pairing as ``shell_current_pairing``, for shells whose
    distributions are not products in one frame. ``reference_parts``
    and ``reference_sheets`` are the shell quadrature of a centered
    dipole with the same rules (node for node). The traced current
    measures are pulled back to the reference nodes and paired exactly
    there; the difference of the logarithmic kernels between traced
    positions x and reference positions u,
    ``-log(|x - x'| / |u - u'|) / (2 pi)``, which is bounded but depends
    on the direction in which x' approaches x, is added by quadrature:
    point values between rows more than two longitude steps apart and
    resolved integrals along the rows otherwise
    (``_correction_potential``; rows are lines, interpolated
    trigonometrically, and the tau rule is the remaining approximation
    across them). The current next to a separatrix sheet nearly
    cancels the sheet's; their toroidal energy lives in that direction
    dependence at separations far below one longitude step, so the near
    rows must be integrated, not sampled.
    """
    reference_parts, pulled, pulled_sheets = _pulled_back(
        parts, sheets, reference_parts, reference_sheets
    )
    exact = shell_current_pairing(pulled, pulled_sheets, radius)
    x, q = _shell_points(parts, sheets, radius)
    u, _ = _shell_points(reference_parts, reference_sheets, radius)
    columns = reference_parts[-1]["solid_angle"].shape[1]
    correction = q @ _correction_potential(x, u, q, columns)
    return exact + radius**4 * 0.5 * (correction + correction.T)


def gap_closure_sheet(parts, sheets, radius, boundary):
    """Curl-free closure sheet of the radial current on a sphere, A/m.

    With radial currents positive outward:

    * ``boundary="inner"``: ``div_S K_I = -jr``, the sheet on R_I that
      supplies the field-aligned current leaving the ionosphere;
    * ``boundary="outer"``: ``div_S K_M = +jr``, the sheet on R_M that
      takes up the current arriving there.

    ``K = s R grad_Omega chi`` with ``chi = (-Lap)^-1 jr`` (monopole
    removed), ``s = 1`` inner and ``-1`` outer. Returns one array
    (2, items, nodes, longitudes) per part: (theta, phi) components in
    the model frame, like the main field and the harmonics.
    """
    sign = {"inner": 1.0, "outer": -1.0}[boundary]
    derivatives = _product_derivatives(parts, sheets, radius)
    result = []
    for part, (d_lambda, d_phi) in zip(parts, derivatives, strict=True):
        x = part["rule"]["x"]
        # The label latitude increases northward, theta southward.
        theta = -d_lambda
        phi = d_phi / np.sqrt((1.0 - x) * (1.0 + x))[None, :, None]
        # Rotate (theta, phi) from the dipole frame to the model frame.
        cos, sin = part["rule"]["azimuth"][:, None]
        rotated = np.stack((cos * theta + sin * phi, cos * phi - sin * theta))
        result.append(sign * radius * rotated)
    return result


def _differentiation_matrix(count):
    """Return d/dnu on the Gauss-Legendre nodes of [-1, 1]."""
    nodes, weights = _barycentric(count)
    difference = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(difference, 1.0)
    matrix = (weights[None, :] / weights[:, None]) / difference
    np.fill_diagonal(matrix, 0.0)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix


def _label_gradient(values, rule):
    """Return d/dlambda and d/dphi of part values (..., rows, columns).

    lambda is the label latitude and phi the label longitude (radians),
    the spherical coordinates of the centered-dipole reference part
    (``rule``: its sine of latitude ``x`` per row, ``dx`` and
    ``weights``). Along rows the trigonometric interpolant is
    differentiated. Across rows each longitude mode m is divided by
    cos(lambda)^(m mod 2), which leaves a function smooth on the sphere
    smooth in the part variable also at the pole, and its polynomial
    interpolant is differentiated; d/dlambda then follows with dlambda/
    dnu exactly, also where the cap variable degenerates at the
    separatrix.
    """
    columns = values.shape[-1]
    x = rule["x"]
    rho = np.sqrt((1.0 - x) * (1.0 + x))
    sine_lambda = x
    # dlambda/dnu from dx/dnu = dx/dtau dtau/dnu, dx = cos dlambda.
    dlambda = rule["dx"] * rule["weights"].sum() / 2.0 / rho
    k = np.fft.fftfreq(columns, d=1.0 / columns)
    spectrum = np.fft.fft(values, axis=-1)
    odd = (np.abs(k).astype(int) % 2 == 1)[None, :]
    scale = np.where(odd, rho[:, None], 1.0)
    regular = spectrum / scale
    derivative = np.einsum("ij,...jk->...ik", _differentiation_matrix(x.size), regular)
    d_scale = np.where(odd, -sine_lambda[:, None], 0.0)
    d_lambda = (scale * derivative) / dlambda[:, None] + regular * d_scale
    nyquist = np.where(np.abs(k) == columns // 2, 0.0, 1.0) if columns % 2 == 0 else 1.0
    d_phi = 1j * k * nyquist * spectrum
    return np.fft.ifft(d_lambda, axis=-1).real, np.fft.ifft(d_phi, axis=-1).real


def _product_derivatives(parts, sheets, radius):
    """Return d chi/d lambda and d chi/d phi per part, exactly.

    chi is the potential of the current measure on a latitude-longitude
    (product) shell, from the Green passes: d chi/dx cos(lambda), and
    the longitude derivative order by order.
    """
    max_order = _product_structure(parts, sheets)
    out = [[np.zeros(part["jr"].shape), np.zeros(part["jr"].shape)] for part in parts]
    for order in range(max_order + 1):
        passes = _green_passes(parts, sheets, radius, order)
        for index, part in enumerate(parts):
            if part["grid"] is None:
                continue
            if order == 0:
                out[index][0] += passes["derivative"][index][:, :, None]
                continue
            phase = np.exp(1j * order * part["rule"]["longitude"])[None, None, :]
            out[index][0] += 2.0 * np.real(passes["derivative"][index][:, :, None] * phase)
            potential = passes["potential"][index][:, :, None]
            out[index][1] += 2.0 * np.real(1j * order * potential * phase)
    for part, derivatives in zip(parts, out, strict=True):
        if part["grid"] is not None:
            x = part["rule"]["x"]
            derivatives[0] *= np.sqrt((1.0 - x) * (1.0 + x))[None, :, None]
    return out


def gap_closure_sheet_by_subtraction(
    parts, sheets, reference_parts, reference_sheets, radius, boundary, *, correction=None
):
    """Closure sheet of a traced shell's radial current, A/m.

    As ``gap_closure_sheet`` (``K = s R grad_Omega chi``, chi =
    (-Lap)^-1 jr), for shells without the product structure. chi is the
    potential of the measures pulled back to the centered-dipole
    reference nodes, whose derivatives in the label coordinates come
    exactly from the Green passes, plus the correction potential
    (``_correction_potential``), differentiated in the label
    coordinates within each part (``_label_gradient``). The label
    gradient becomes the surface gradient through the metric of the
    traced nodes, differentiated the same way. Each part is
    differentiated on its own, so the jump of the normal closure
    current across a separatrix sheet, minus its line current, is kept.
    A precomputed correction (all nodes, items) permits evaluating
    the geometric kernel once before differentiating item subsets.
    Returns one array (2, items, nodes, longitudes) per part: (theta,
    phi) components in the model frame.
    """
    sign = {"inner": 1.0, "outer": -1.0}[boundary]
    reference_parts, pulled, pulled_sheets = _pulled_back(
        parts, sheets, reference_parts, reference_sheets
    )
    exact = _product_derivatives(pulled, pulled_sheets, radius)
    columns = reference_parts[-1]["solid_angle"].shape[1]
    if correction is None:
        x, q = _shell_points(parts, sheets, radius)
        u, _ = _shell_points(reference_parts, reference_sheets, radius)
        correction = _correction_potential(x, u, q, columns)
    else:
        nodes = sum(p["solid_angle"].size for p in parts) + len(sheets) * columns
        if correction.shape != (nodes, parts[0]["jr"].shape[0]):
            raise ValueError("The correction must contain every node for the requested items.")
    result, offset = [], 0
    for part, reference, (d_lambda, d_phi) in zip(parts, reference_parts, exact, strict=True):
        if part["grid"] is None:
            result.append(np.zeros((2,) + part["jr"].shape))
            continue
        rows = part["solid_angle"].shape[0]
        block = correction[offset : offset + rows * columns].T.reshape(-1, rows, columns)
        offset += rows * columns
        c_lambda, c_phi = _label_gradient(block, reference["rule"])
        g_lambda, g_phi = d_lambda + c_lambda, d_phi + c_phi
        t = np.deg2rad(np.asarray(part["grid"].theta)).reshape(rows, columns)
        p = np.deg2rad(np.asarray(part["grid"].phi)).reshape(rows, columns)
        unit = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
        e_lambda, e_phi = _label_gradient(unit, reference["rule"])
        a = np.sum(e_lambda * e_lambda, 0)
        b = np.sum(e_lambda * e_phi, 0)
        c = np.sum(e_phi * e_phi, 0)
        determinant = a * c - b * b
        up_lambda = (c * g_lambda - b * g_phi) / determinant
        up_phi = (a * g_phi - b * g_lambda) / determinant
        gradient = up_lambda[None] * e_lambda[:, None] + up_phi[None] * e_phi[:, None]
        theta_hat = np.stack((np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)))
        phi_hat = np.stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
        components = np.stack(
            (
                np.einsum("cirk,crk->irk", gradient, theta_hat),
                np.einsum("cirk,crk->irk", gradient, phi_hat),
            )
        )
        result.append(sign * radius * components)
    return result


def _rotated_harmonic_blocks(sh_basis, grid, *, max_points=None):
    """Yield point slices and rhat x grad_Omega Y in ~1 MiB blocks."""
    batch = max(1, 2**16 // sh_basis.n.size)
    if max_points is not None:
        batch = min(batch, max_points)
    for start in range(0, grid.theta.size, batch):
        rows = slice(start, start + batch)
        nodes = grid
        if grid.theta.size > batch:
            nodes = SphericalGrid(theta=grid.theta[rows], phi=grid.phi[rows])
        # Read components directly to avoid building and materializing
        # stacked linear maps for each short-lived grid.
        south = sh_basis.scalar_evaluation_array(nodes, gradient_component="theta", persist=False)
        east = sh_basis.scalar_evaluation_array(nodes, gradient_component="phi", persist=False)
        yield rows, np.stack((-np.asarray(east), np.asarray(south)))


@functools.cache
def _unit_gauss(count):
    """Return the Gauss rule on [0, 1]."""
    nodes, weights = legendre.leggauss(count)
    return (1.0 + nodes) / 2.0, weights / 2.0


def closed_profile_moments(profile, rows, width, edge):
    """Give Gauss nodal weights for a spline in closed apex height.

    Normalize the crossing cosine to t in [0, 1]. The shell
    intersects only apex heights u >= 1 - (width/edge)^2.
    Project each B-spline on the cardinal polynomials of the
    existing grid, integrating each smooth piece separately.
    Thus even a knot between two rows contributes to the
    cumulative current without extra field-line traces.
    """
    span = (width / edge) ** 2
    knots = np.unique(profile.t)
    # Work with 1-u so the last interval remains well defined
    # on a shell arbitrarily close to the grazing sphere.
    fraction = 1 - (1 - knots[1:]) / span
    fraction = fraction[fraction > 0]
    limits = np.r_[0.0, np.sqrt(fraction / (1 - width**2 * (1 - fraction)))]
    basis = BSpline(profile.t, np.eye(len(profile.c)), profile.k)
    z, w = _unit_gauss(rows + 4)
    moments = np.zeros((rows, len(profile.c)))
    for left, right in zip(limits[:-1], limits[1:], strict=True):
        t = left + (right - left) * z
        u = 1 - span * (1 - t**2) / (1 - (width * t) ** 2)
        cardinal = _interpolation_rows(rows, 2 * t - 1)
        moments += (right - left) * (cardinal.T @ (w[:, None] * basis(u)))
    return moments / _unit_gauss(rows)[1][:, None]


def closed_current_measures(items, parts, separatrix):
    """Integrate closed profiles while retaining physical jr separately.

    Fold the spline weights into the radial current for the
    integrated operators only. Both conjugate crossings must
    use the same moments for each longitude and apex label.
    """
    closed = [j for j, (kind, *_rest) in enumerate(items) if kind == "closed"]
    if not closed or not isinstance(items[closed[0]][1], BSpline):
        return parts
    south = len(parts) // 2 - 1
    rows, columns = parts[south]["solid_angle"].shape
    if not rows:
        return parts
    width = parts[south]["rule"]["tau_max"]
    edge = np.sin(np.deg2rad(separatrix))
    moments = closed_profile_moments(items[closed[0]][1], rows, width, edge)
    phi = 2 * np.pi * np.arange(columns) / columns
    result = list(parts)
    for i in (south, south + 1):
        part = parts[i]
        density = np.zeros_like(part["jr"])
        projection = moments[::-1] if i == south else moments
        for j in closed:
            _, p, order, phase = items[j]
            angular = np.cos if phase == "cos" else np.sin
            density[j] = part["field"][0] * (projection @ p.c)[:, None] * angular(order * phi)
        result[i] = dict(part, jr=density)
    return result


def _crossing_projection(count, sigma, a, b):
    """Return tau, d tau / |x| and local Gauss coordinates on (a,b).

    With sinh(u) = sqrt(1 - sigma²) tau / sigma, rationalize
    sinh(u_b - u_a) to retain precision on narrow intervals.
    """
    scale = np.sqrt(1.0 - sigma**2)
    xa, xb = np.hypot(sigma, scale * np.array([a, b]))
    width = np.arcsinh(scale * (b - a) * (b + a) / (b * xa + a * xb))
    nodes, du = _unit_gauss(3 * count)
    v = width * nodes
    offset = xa * np.sinh(v) / scale + 2 * a * np.sinh(v / 2) ** 2
    return a + offset, (width / scale) * du, 2 * offset / (b - a) - 1


def _cap_projection_factors(count, sigma, lower=0.0, upper=1.0):
    """Resolve 1/B_r in the cap projection without retracing lines.

    At fixed shell radius let sigma be the closed band's width in
    crossing cosine. Put x² = sigma² + (1 - sigma²) tau². On a dipole,
    B_r is proportional to x. At a simple traced fold B_r/x stays
    regular in distance along the field. Ordinary Gauss integration
    can miss the narrow peak in 1/x next to the upper boundary.

    Interpolate the numerator after removing 1/x. Integrate its
    cardinal functions against d tau / x with the substitution
    tau = sigma sinh(u) / sqrt(1 - sigma²). Return factors relative
    to the original cap weights, in increasing tau. Only horizontal
    currents need them. The radial flux measures are unchanged.
    """
    if not 0 < sigma < 1:
        raise ValueError("Project horizontal cap currents on shells strictly below R_M.")
    tau, weights = _unit_gauss(count)
    scale = np.sqrt(1.0 - sigma**2)
    if lower != 0.0 or upper != 1.0:
        _, measure, targets = _crossing_projection(count, sigma, lower, upper)
        rows = _interpolation_rows(count, targets)
        x = np.hypot(sigma, scale * (lower + (upper - lower) * tau))
        return (measure @ rows) * x / ((upper - lower) * weights)
    x = np.hypot(sigma, scale * tau)
    upper = np.arcsinh(scale / sigma)
    nodes, du = _unit_gauss(3 * count)
    targets = sigma * np.sinh(upper * nodes) / scale
    rows = _interpolation_rows(count, 2 * targets - 1)
    return (upper / scale) * (du @ rows) * x / weights


def _poloidal_weights(parts, sheets):
    """Yield the cap, band and sheet weights for projecting j_h."""
    south = len(parts) // 2 - 1
    sigma = parts[south]["rule"]["tau_max"]
    if south == 1:
        # Single-panel traced shells can omit cap label data.
        count = parts[0]["solid_angle"].shape[0]
        factors = [_cap_projection_factors(count, sigma)[:, None]]
    else:
        factors = []
        for part in parts[:south]:
            q = part["rule"]
            factor = _cap_projection_factors(q["x"].size, sigma, q["tau_min"], q["tau_max"])
            factors.append(factor[:, None])
    weights = [f[::-1] for f in factors] + [1.0, 1.0] + factors[::-1]
    for part, weight in zip(parts, weights, strict=True):
        yield part["solid_angle"] * weight
    for sheet in sheets:
        yield sheet["line_weight"]


def _poloidal_measures(parts, sheets, radius):
    """Yield radial measures for projecting the horizontal current.

    On conjugate dipole rows the test B_h/B_r · K splits into
    an even regular part and an odd part containing 1/x. Apply
    the singular weights only to the latter. Equivalently act
    on the odd part of the paired radial fluxes before the dot
    products. This also works in a rotated harmonic frame.
    """
    # Traced rows can form latitude circles without dipole symmetry.
    paired = parts[0].get("dipole", False) and parts[-1].get("dipole", False)
    weights = _poloidal_weights(parts, sheets)
    for i, (part, weight) in enumerate(zip((*parts, *sheets), weights, strict=True)):
        if "jr" not in part:
            yield part, part["current"] * weight / radius**2
            continue
        if paired and i not in (len(parts) // 2 - 1, len(parts) // 2):
            other = parts[-1 - i]
            angle = part["solid_angle"]
            # Rows run south to north, so reverse the other cap.
            opposite = other["jr"][:, ::-1] * other["solid_angle"][::-1]
            current = part["jr"] * angle
            opposite -= current
            opposite *= (1 - weight / angle) / 2
            current += opposite
            del opposite
        else:
            current = part["jr"] * weight
        yield part, current.reshape(len(current), -1)


def _poloidal_source(parts, sheets, sh_basis, radius, norms):
    """Toroidal current scalar Q (items, harmonics) of one shell, A/m^2.

    ``Q_k = -int jh.(rhat x grad_Omega Y_k) dOmega / (norm_k l(l+1))``,
    the projection of ``r [rhat.curl j] / (l(l+1))``; the field-aligned
    horizontal current is ``jh = jr Bh / Br``.
    """
    degree = np.asarray(sh_basis.n, dtype=float)
    total = np.zeros((parts[0]["jr"].shape[0], degree.size))
    # Project B_t/B_r first, avoiding a vector copy of every current.
    for region, current in _poloidal_measures(parts, sheets, radius):
        grid = region["grid"]
        field = region["field"].reshape(3, -1)
        for rows, harmonics in _rotated_harmonic_blocks(sh_basis, grid):
            tangent = field[1:, rows] / field[0, rows]
            projection = np.einsum("cp,cpk->pk", tangent, harmonics)
            total += current[:, rows] @ projection
    return -total / (norms * degree * (degree + 1.0))[None, :]


def _magnetic_shells(
    main_field,
    items,
    inner,
    outer,
    rule,
    cap_count,
    closed_count,
    longitude_count,
    *,
    reference_field=None,
    shells=None,
    flux_weighted_sheets=False,
):
    """Transport the same footprint flux to each selected radius."""
    caps = gap_cap_footprints(
        main_field,
        items,
        inner,
        outer,
        cap_count,
        longitude_count,
        flux_weighted_sheets=flux_weighted_sheets,
    )
    if reference_field is not None:
        # Only the label geometry is used from the reference dipole.
        base = gap_cap_footprints(
            reference_field, items[:1], inner, outer, cap_count, longitude_count
        )
    indices = range(len(rule["radius"])) if shells is None else shells
    for index in indices:
        r = rule["radius"][index]
        parts, sheets = gap_shell_quadrature(
            main_field, items, inner, outer, r, caps, closed_count
        )
        parts = closed_current_measures(items, parts, caps["separatrix_latitude"])
        reference = None
        if reference_field is not None:
            reference = gap_shell_quadrature(
                reference_field, items[:1], inner, outer, r, base, closed_count
            )
        yield r, rule["weight"][index], parts, sheets, reference


def gap_toroidal_inductance(
    main_field,
    items,
    inner_radius,
    outer_radius,
    radial_rule,
    *,
    cap_count=56,
    closed_count=48,
    longitude_count=None,
    reference_field=None,
    shells=None,
    flux_weighted_sheets=False,
):
    """Return the toroidal inductance mu0 int r^4 <jr, (-Lap)^-1 jr> dr.

    Items x items, J per unit coefficient squared, summed over the
    shells of ``radial_rule`` (or over the indices ``shells`` of it, so
    that shells can be computed apart and added). Shells with the
    latitude-longitude product structure are paired exactly
    (``shell_current_pairing``); other traced shells, such as IGRF's,
    by subtraction against the shells of ``reference_field``, a
    centered dipole with the same rules
    (``shell_current_pairing_by_subtraction``). The longitude rule must
    resolve the items' current density in label longitude (by default
    16 longitudes per item order plus 16).
    """
    max_order = max(item[2] for item in items)
    if longitude_count is None:
        longitude_count = 16 * (max_order + 1)
    stream = _magnetic_shells(
        main_field,
        items,
        inner_radius,
        outer_radius,
        radial_rule,
        cap_count,
        closed_count,
        longitude_count,
        reference_field=reference_field,
        shells=shells,
        flux_weighted_sheets=flux_weighted_sheets,
    )
    toroidal = np.zeros((len(items), len(items)))
    for radius, weight, parts, sheets, reference in stream:
        toroidal += MU0 * weight * _shell_pairing(parts, sheets, radius, reference)
    return toroidal


def _projection_rule(items, sh_basis, longitude_count):
    """Normalize the moments of the current-harmonic product."""
    if not sh_basis.omits_constant_mode():
        raise ValueError("Use a mean-free spherical-harmonic basis.")
    if longitude_count is None:
        max_order = max(item[2] for item in items)
        longitude_count = 2 * (max_order + int(np.max(sh_basis.m))) + 2
    degree = np.asarray(sh_basis.n, dtype=float)
    smoothness = np.asarray(sh_basis.scalar_smoothness_operator().diagonal())
    norms = 4.0 * np.pi * smoothness**2 / (degree * (degree + 1.0))
    return norms, longitude_count


def gap_poloidal_sources(
    main_field,
    items,
    inner_radius,
    outer_radius,
    sh_basis,
    radial_rule,
    *,
    cap_count=56,
    closed_count=48,
    longitude_count=None,
    shells=None,
    flux_weighted_sheets=False,
):
    """Return the poloidal sources Q (shells, items, harmonics), A/m^2.

    The toroidal current scalar of every shell of ``radial_rule`` (or of
    the indices ``shells`` of it) projected on the harmonics of the
    mean-free ``sh_basis``, as ``gap_inductance`` uses them. The
    longitude rule must resolve the products of the items' current
    density and the harmonics in label longitude (by default twice the
    sum of the highest orders, plus two).
    """
    norms, longitude_count = _projection_rule(items, sh_basis, longitude_count)
    stream = _magnetic_shells(
        main_field,
        items,
        inner_radius,
        outer_radius,
        radial_rule,
        cap_count,
        closed_count,
        longitude_count,
        shells=shells,
        flux_weighted_sheets=flux_weighted_sheets,
    )
    return np.array(
        [
            _poloidal_source(parts, sheets, sh_basis, radius, norms)
            for radius, _, parts, sheets, _ in stream
        ]
    )


def _shell_pairing(parts, sheets, radius, reference=None):
    """Return a shell's pairing: exact, or against reference shells."""
    if reference is None:
        return shell_current_pairing(parts, sheets, radius)
    return shell_current_pairing_by_subtraction(parts, sheets, *reference, radius)


def _panel_coordinate(rule, k, sigma):
    """Map the crossing cosine to the local Gauss interval."""
    left, right = rule["edges"][k : k + 2]
    ratio = rule.get("flux_ratio")
    if ratio is not None:
        start, end = _flux_interval(rule["edges"], k, ratio)
        u = sigma * np.sqrt(ratio / ((1 - ratio) * (1 - sigma**2)))
        return 2 * (u - start) / (end - start) - 1
    return 2 * (np.sqrt(sigma / right) if k == 0 else (sigma - left) / (right - left)) - 1


def _green_piece(rule, k, z):
    """Nondimensional radius x and absolute dx/dz for a panel."""
    a, b = rule["edges"][k : k + 2]
    ratio = rule.get("flux_ratio")
    if ratio is not None:
        start, end = _flux_interval(rule["edges"], k, ratio)
        u = start + (end - start) * (1 + z) / 2
        x = ratio / (ratio + (1 - ratio) * u**2)
        return x, (1 - ratio) * u * x**2 / ratio * (end - start)
    if k == 0:
        t = (1 + z) / 2
        sigma = b * t**2
        return 1 - sigma**2, 2 * sigma * b * t
    sigma = (a + b + (b - a) * z) / 2
    return 1 - sigma**2, sigma * (b - a)


def _green_rows(rule, ell, rho, *, both=True):
    """Rows mapping samples of r²Q to the two radial Green integrals.

    Interpolate r²Q |dr/dz| in local Gauss coordinates z. The
    weighted source stays finite at tangency. Integrate each side
    separately with min(x,t)/max(x,t) <= 1, never using a negative
    power of a distant node to interpolate a partial integral.
    """
    rho = np.atleast_1d(rho)
    n = rule["nodes_per_piece"]
    xedge = 1 - rule["edges"] ** 2
    low = np.zeros((rho.size, rule["radius"].size))
    high = np.zeros_like(low) if both else None
    # For the crossing rule x(z) is at most quartic, giving a
    # polynomial of degree <= n-1+4*ell. Oversample the upper tail
    # and both rational integrands of the flux rule.
    z, w = _unit_gauss(max(96 if rule.get("flux_ratio") else 32, n + 2 * int(ell) + 4))
    z = 2 * z - 1
    w = 2 * w
    basis = _interpolation_rows(n, z)
    nodes = _barycentric(n)[0]
    for k, (b, a) in enumerate(zip(xedge[:-1], xedge[1:], strict=True)):
        sl = slice(k * n, (k + 1) * n)
        x, _ = _green_piece(rule, k, z)
        _, jac = _green_piece(rule, k, nodes)
        dr = rule["outer_radius"] * jac
        exterior = rho >= b
        inside = rho <= a
        end = ((w * (x / b) ** ell) @ basis) * dr
        low[exterior, sl] = ((b / rho[exterior]) ** ell / rho[exterior])[:, None] * end
        if both:
            start = ((w * (a / x) ** ell / x) @ basis) * dr
            high[inside, sl] = (rho[inside] / a)[:, None] ** ell * start
        middle = ~(exterior | inside)
        if not middle.any():
            continue
        t = rho[middle, None]
        sigma = np.sqrt(1 - t)
        target = _panel_coordinate(rule, k, sigma)
        # The lower-radius part has z >= target.
        half = (1 - target) / 2
        local = target + half * (1 + z)
        x, _ = _green_piece(rule, k, local)
        cardinal = _interpolation_rows(n, local.ravel()).reshape(*local.shape, n)
        low[middle, sl] = np.einsum("ij,ijk->ik", half * w * (x / t) ** ell / t, cardinal) * dr
        if both:
            half = (1 + target) / 2
            local = -1 + half * (1 + z)
            x, _ = _green_piece(rule, k, local)
            cardinal = _interpolation_rows(n, local.ravel()).reshape(*local.shape, n)
            high[middle, sl] = (
                np.einsum("ij,ijk->ik", half * w * (t / x) ** ell / x, cardinal) * dr
            )
    return low, high


def _green_gram(rule, ell):
    """Positive radial energy kernel and both trace rows.

    For x=r/R_M, the kernel is x_<^ell / x_>^(ell+1).
    Its quadratic form on a measure dI equals L(1)^2 plus
    (2 ell+1) int [L(t)/t]^2 dt, L(t)=int_{x<=t}(x/t)^ell dI.
    Evaluate this one-dimensional Gram matrix on interpolated
    source moments, without tracing any additional shells.
    """
    n = rule["nodes_per_piece"]
    z, w = _unit_gauss(max(96 if rule.get("flux_ratio") else 32, n + 2 * int(ell) + 4))
    panels = [_green_piece(rule, k, 2 * z - 1) for k in range(len(rule["edges"]) - 1)]
    x, jac = (np.concatenate(piece) for piece in zip(*panels, strict=True))
    weight = np.tile(2 * w, len(panels)) * jac * (2 * ell + 1)
    rho_i = 1 - rule["edges"][-1] ** 2
    low, _ = _green_rows(rule, ell, np.r_[1.0, x], both=False)
    outer = low[0]
    # Include a unit source at x_i in the same pairing. Its
    # exact self term is 1/x_i and is supplied by the sheet block.
    sheet = (rho_i / x) ** ell / x
    if abs(rho_i * (rho_i ** (2 * ell) + weight @ sheet**2) - 1) > 1.0e-11:
        raise ValueError("Increase radial_pieces to resolve the inner sheet energy.")
    inner = rho_i**ell * outer + (weight * sheet) @ low[1:]
    gram = low[1:] * np.sqrt(weight)[:, None]
    return gram.T @ gram + np.outer(outer, outer), inner, outer


def gap_poloidal_terms(source, ell, norms, inner_radius, outer_radius, radial_rule):
    """Integrate one degree of the poloidal current scalar Q.

    The input has axes (shells, items, modes of degree ell) and
    units A/m^2. Return the contribution to the FAC inductance
    and the inner and outer poloidal scalars (T m) per item.
    The same radial Green integrals serve both in-memory and
    degree-by-degree assembly of all orders.
    """
    r, w = radial_rule["radius"], radial_rule["weight"]
    rho, rho_inner = r / outer_radius, inner_radius / outer_radius
    f = source * (r**2)[:, None, None]
    coefficient = norms * ell * (ell + 1.0) * MU0 / (2.0 * ell + 1.0) / outer_radius
    scale = MU0 / ((2.0 * ell + 1.0) * outer_radius)
    if radial_rule.get("green_gram", False):
        gram, ci, co = _green_gram(radial_rule, ell)
        kernel = np.einsum("st,tik->sik", gram, f, optimize=True)
        kernel *= coefficient
        P_inner = scale * np.einsum("s,sik->ik", ci, f)
        P_outer = scale * np.einsum("s,sik->ik", co, f)
    else:
        low, high = f * (rho**ell)[:, None, None], f * (rho ** (-ell - 1.0))[:, None, None]
        inner_low = np.einsum("st,tik->sik", radial_rule["below"], low, optimize=True)
        inner_high = np.einsum("st,tik->sik", radial_rule["above"], high, optimize=True)
        kernel = (rho ** (-ell - 1.0))[:, None, None] * inner_low
        kernel = kernel + (rho**ell)[:, None, None] * inner_high
        kernel *= w[:, None, None] * coefficient
        P_outer = scale * np.einsum("s,sik->ik", w, low)
        P_inner = scale * rho_inner**ell * np.einsum("s,sik->ik", w, high)
    block = np.einsum("sik,sjk->ij", f, kernel, optimize=True)
    energy = 0.5 * (block + block.T)
    return energy, P_inner, P_outer


def gap_upper_sheet_work(degree, norms, outer, moments, radius):
    """Return the changes to H and P(R_M) from the closing sheet.

    Both arrays use circuits by harmonic. The old P(R_M) includes
    the FAC and the lower sheet. The angular moments of K_M with
    -rhat x grad_Omega Y add only its rotational current. Its
    divergence is already included in the toroidal calculation.
    """
    delta = moments * (MU0 * radius / (norms * degree * (degree + 1) * (2 * degree + 1)))
    mutual = outer @ moments.T
    # Accumulate the self energy in the same circuit matrix.
    dtype = np.result_type(mutual.dtype, delta.dtype, radius**2)
    work = (mutual + mutual.T).astype(dtype, copy=False)
    del mutual
    work += delta @ moments.T
    work *= radius**2
    return work, delta


def gap_inductance(
    main_field,
    items,
    inner_radius,
    outer_radius,
    sh_basis,
    *,
    equivalent_degree,
    cap_count=56,
    closed_count=48,
    longitude_count=None,
    radial_rule=None,
    toroidal=None,
    sources=None,
    reference_field=None,
    upper_moments=None,
    flux_weighted_sheets=False,
):
    """Assemble H and F for field-aligned items and equivalent currents.

    ``items`` are ``gap_current_items``; the equivalent currents are the
    harmonics of the mean-free ``sh_basis`` up to ``equivalent_degree``,
    sheets ``K = -rhat x grad_Omega Y_k`` (A/m) on R_I, appended after
    the items. ``sh_basis`` also truncates the poloidal fields and is
    the basis of the external radial field e_k on R_M.

    Returns a dictionary: ``H`` and its ``toroidal`` and ``poloidal``
    parts (J per unit coefficient squared, energy ``y.H.y/2``), ``F``
    (circuits x harmonics), the poloidal scalars ``P_outer`` and
    ``P_inner`` on R_M and R_I (circuits x harmonics, T m), whose
    radial fields are ``l(l+1) P / r``, ``norms``, ``equivalent_index``
    (harmonic of every equivalent current), the poloidal ``sources`` Q
    (shells, items, harmonics) and ``radial_rule``. Use H on circuits
    of zero net radial current to compute the magnetic energy.

    ``upper_moments`` adds the rotational return of the load sheet
    or of the continued open currents. Update both
    magnetic traces and all mutual terms before computing F.
    In this case also return P_upper_sheet, the rotational sheet's
    contribution to P(R_M) for each FAC, for interior line voltages.
    Use the same flux_weighted_sheets setting on both surfaces
    and for any separately computed magnetic terms.

    The longitude rule must resolve the products of item and harmonic
    orders in the dipole frame (the default does when the harmonics are
    in that frame, as for the ``dipole`` main field).

    ``toroidal`` is the toroidal inductance and ``sources`` the
    poloidal sources when computed apart (``gap_toroidal_inductance``
    with its own longitude rule, ``gap_poloidal_sources``; both per
    shell subset, so that shells can be computed in parallel and
    cached). Otherwise they are computed here on the same rules, the
    toroidal part exactly on product shells and by subtraction against
    ``reference_field`` (a centered dipole) on other traced shells.
    """
    degree = np.asarray(sh_basis.n, dtype=float)
    norms, longitude_count = _projection_rule(items, sh_basis, longitude_count)
    if radial_rule is None:
        radial_rule = gap_radial_rule(inner_radius, outer_radius, int(degree.max()), items=items)
    item_count = len(items)
    if toroidal is None or sources is None:
        stream = _magnetic_shells(
            main_field,
            items,
            inner_radius,
            outer_radius,
            radial_rule,
            cap_count,
            closed_count,
            longitude_count,
            reference_field=reference_field if toroidal is None else None,
            flux_weighted_sheets=flux_weighted_sheets,
        )
        # Write each shell straight into its final row. A second copy
        # of all poloidal moments can exceed the trajectory budget.
        if toroidal is None:
            computed = np.zeros((item_count, item_count))
        if sources is None:
            projected = np.empty((len(radial_rule["radius"]), item_count, degree.size))
        for index, (radius, weight, parts, sheets, reference) in enumerate(stream):
            if toroidal is None:
                computed += MU0 * weight * _shell_pairing(parts, sheets, radius, reference)
            if sources is None:
                projected[index] = _poloidal_source(parts, sheets, sh_basis, radius, norms)
        toroidal = computed if toroidal is None else toroidal
        sources = projected if sources is None else sources
    toroidal = np.asarray(toroidal, dtype=float)
    # Sources: (shells, items, harmonics).
    sources = np.asarray(sources, dtype=float)

    rho_inner = inner_radius / outer_radius
    equivalent = np.flatnonzero(degree <= equivalent_degree)
    size = item_count + equivalent.size
    poloidal = np.zeros((size, size))
    P_outer = np.zeros((size, degree.size))
    P_inner = np.zeros((size, degree.size))
    for ell in np.unique(degree):
        indices = np.flatnonzero(degree == ell)
        energy, inner, outer = gap_poloidal_terms(
            sources[:, :, indices], ell, norms[indices], inner_radius, outer_radius, radial_rule
        )
        poloidal[:item_count, :item_count] += energy
        P_inner[:item_count, indices] = inner
        P_outer[:item_count, indices] = outer
    # K_k = -rhat x grad_Omega Y_k has P_k(R_I) = a_k, with
    # a diagonal self energy. The FAC-sheet mutual work follows
    # directly from the FAC poloidal scalar at the ionosphere.
    k = equivalent
    j = item_count + np.arange(k.size)
    n = degree[k]
    a = MU0 * inner_radius / (2.0 * n + 1.0)
    P_inner[j, k] = a
    P_outer[j, k] = a * rho_inner ** (n + 1)
    work = inner_radius**2 * norms[k] * n * (n + 1)
    mutual = P_inner[:item_count, k] * work
    poloidal[:item_count, j] = mutual
    poloidal[j, :item_count] = mutual.T
    poloidal[j, j] = a * work
    if upper_moments is not None:
        if upper_moments.shape != (item_count, degree.size):
            raise ValueError("Supply one upper sheet moment per FAC and magnetic harmonic.")
        moments = np.zeros_like(P_outer)
        moments[:item_count] = upper_moments
        added, delta = gap_upper_sheet_work(degree, norms, P_outer, moments, outer_radius)
        poloidal += added
        P_outer += delta
        P_inner += delta * rho_inner**degree
    H = poloidal.copy()
    H[:item_count, :item_count] += toroidal
    F = norms[None, :] * outer_radius**2 * (2.0 * degree + 1.0)[None, :] * P_outer / MU0
    result = {
        "H": H,
        "toroidal": toroidal,
        "poloidal": poloidal,
        "F": F,
        "P_outer": P_outer,
        "P_inner": P_inner,
        "norms": norms,
        "equivalent_index": equivalent,
        "sources": sources,
        "radial_rule": radial_rule,
        "flux_weighted_sheets": flux_weighted_sheets,
    }
    if upper_moments is not None:
        result["P_upper_sheet"] = delta[:item_count].copy()
    return result
