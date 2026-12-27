"""Coupling sphere below R_M: the band of crossing closed lines.

When the gap is cut at a sphere r_c below R_M (the apex of the last
closed line), closed lines whose apex lies above r_c cross r_c twice.
In the crossing cosine ``tau`` of r_c (0 where a line grazes r_c, 1 at
the pole) the open-closed boundary sits at

    tau_o = sqrt(1 - cos(lat_ocb)**2 / cos(lat_g)**2),

with lat_g the footprint latitude of the line that grazes r_c. The
band 0 < tau < tau_o holds the crossing closed lines; the caps
tau > tau_o hold the open lines.

The band's northern and southern crossings meet at tau = 0, where the
apex of the grazing line touches r_c on the magnetic equator. The band
therefore carries one Alfven sheet across the equator, with edges at
the two open-closed boundaries: the solver's common sheet
(``gap_alfven_load``) restricted to the band. A sheet cannot take up
net current, because its constant potential does no work. With one
sheet per hemisphere an axisymmetric current could not rise through
the northern band and descend through the southern one. Each cap keeps
its own sheet (``gap_hemispheric_load``), now with its edge at the
open-closed boundary.

Voltage functions, times cos or sin of m times magnetic longitude:

* band, on each branch, ``x**2 P_k^(2,0)(1 - 2x)``, ``x = tau/tau_o``
  (zero value and slope at the fold), and one value shared by both
  branches for m > 0 (for m = 0 it is the band's gauge). The zero
  slope at the fold keeps the load energy finite where lines graze;
* caps, ``c**m P_k^(0,m)(2s - 1)`` in each cap's own flux coordinate
  ``s = (1 - tau**2) / (1 - tau_o**2)`` (0 at the pole, 1 at the
  boundary), ``c = sqrt(s)``, omitting k = 0 for m = 0 (each cap's
  gauge).

When the short arcs are tied, the two remaining band patches no
longer meet. Each has its own gauge and two ordinary edges. The
connector currents and their inductance replace the missing load
on those arcs. Only the active patches enter the wave interface.
The cut and connector geometry here require a centered dipole.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi

from pynamit.geomagnetism.field_lines import crossing_cosine, separatrix_magnetic_latitude
from pynamit.geomagnetism.main_field import is_dipole_kind
from pynamit.simulation.electrodynamics.alfven import alfven_surface_form
from pynamit.simulation.electrodynamics.gap_currents import (
    crossing_footprints_at_nodes,
    fac_rule_matrix,
)
from pynamit.simulation.electrodynamics.gap_inductance import (
    _dipole_pole,
    _shell_crossings,
    _shell_part,
)


def band_boundary(main_field, inner_radius, cut_radius, ocb_latitude):
    """Return the grazing latitude of r_c and the OCB crossing cosine.

    Raises unless the open-closed boundary lies poleward of the line
    that grazes r_c, so that a band of crossing closed lines exists.
    """
    grazing = separatrix_magnetic_latitude(main_field, inner_radius, cut_radius)
    if not grazing < ocb_latitude < 90.0:
        raise ValueError("The open-closed boundary must lie poleward of the grazing line.")
    return grazing, float(crossing_cosine(ocb_latitude, grazing))


def band_cap_upper(
    main_field,
    inner_radius,
    cut_radius,
    ocb_latitude,
    *,
    items=(),
    tau_tie=0.0,
    band_count=32,
    cap_count=32,
    longitude_count=8,
):
    """Return the band and cap crossings on the coupling sphere.

    A Gauss rule on (tau_tie, tau_o) for the band and on (tau_o, 1)
    for the caps, uniform in magnetic longitude, south branch then
    north. Keys as in ``gap_upper_boundary`` (``grid``, ``area``,
    ``field``, ``tau``, ``branch``, ``longitude``, ``azimuth``,
    ``gradient_map``, ``radius``) plus ``band`` (True on band
    crossings), ``tau_o``, ``grazing_latitude`` and the points of the
    open-closed boundary on both branches (``edge_grid``,
    ``edge_branch``, ``edge_longitude``, ``edge_weight`` in radians,
    ``edge_field``). With current items, ``jr`` gives the outward
    current density in A/m² per unit amplitude, items by points.
    """
    if not is_dipole_kind(main_field.kind):
        raise NotImplementedError("The band rule is implemented for the centered dipole.")
    grazing, tau_o = band_boundary(main_field, inner_radius, cut_radius, ocb_latitude)
    if not 0 <= tau_tie <= tau_o:
        raise ValueError("The connector must end on the band.")
    z_b, w_b = np.polynomial.legendre.leggauss(int(band_count))
    if tau_tie == tau_o:
        z_b = w_b = np.empty(0)
    elif tau_tie:
        # The meridional stiffness of a sloping edge contains
        # d tau / tau. Cluster the existing Gauss nodes at the
        # inner edge to resolve it as that edge approaches zero.
        u = (z_b + 1) / 2
        z_b, w_b = 2 * u**2 - 1, 2 * u * w_b
    z_c, w_c = np.polynomial.legendre.leggauss(int(cap_count))
    tau = np.r_[tau_tie + (tau_o - tau_tie) * (z_b + 1) / 2, tau_o + (1 - tau_o) * (z_c + 1) / 2]
    weights = np.r_[(tau_o - tau_tie) * w_b / 2, (1 - tau_o) * w_c / 2]
    rule = crossing_footprints_at_nodes(main_field, grazing, tau, weights, longitude_count)
    rule.update(cumulative=None, tau_max=1.0)
    pole = _dipole_pole(main_field)
    flux = {}
    for side in ("north", "south"):
        Br = np.asarray(main_field.evaluate(rule[side], inner_radius))[0]
        flux[side] = np.abs(Br) * inner_radius**2 * np.asarray(rule[side].area_weights)
    keys = ("area", "field", "tau", "branch", "longitude", "azimuth")
    result = {key: [] for key in keys}
    if items:
        result["jr"] = []
    theta, phi, maps = [], [], []
    shape = (tau.size, int(longitude_count))
    longitude = np.deg2rad(rule["longitude"])
    for side, sign in (("south", -1), ("north", 1)):
        alpha = (
            fac_rule_matrix(items, rule, side, grazing)
            if items
            else np.empty((tau.size * shape[1], 0))
        )
        part = _shell_part(main_field, rule, tau, flux[side], alpha, cut_radius, sign, pole)
        if items:
            result["jr"].append(part["jr"].reshape(len(items), -1))
        nodes = tau[::-1] if sign < 0 else tau
        theta.append(part["grid"].theta)
        phi.append(part["grid"].phi)
        result["area"].append(cut_radius**2 * part["solid_angle"].ravel())
        result["field"].append(part["field"].reshape(3, -1))
        result["tau"].append(np.broadcast_to(nodes[:, None], shape).ravel())
        result["branch"].append(np.full(tau.size * shape[1], float(sign)))
        result["longitude"].append(np.broadcast_to(longitude[None, :], shape).ravel())
        cos, sin = part["rule"]["azimuth"].reshape(2, -1)
        result["azimuth"].append(np.stack((cos, sin)))
        maps.append(np.array([[cos, sin], [-sin, cos]]))
    upper = {key: np.concatenate(value, axis=-1) for key, value in result.items()}
    upper["gradient_map"] = np.concatenate(maps, axis=-1)
    upper["grid"] = SphericalGrid(theta=np.concatenate(theta), phi=np.concatenate(phi))
    upper["radius"] = float(cut_radius)
    upper["band"] = upper["tau"] < tau_o
    upper["tau_o"] = tau_o
    upper["tau_tie"] = tau_tie
    upper["grazing_latitude"] = grazing
    # Points of the open-closed boundary on r_c, south then north.
    side = np.repeat([-1.0, 1.0], shape[1])
    edge_lat = side * np.rad2deg(np.arcsin(tau_o))
    edge_lon = np.tile(rule["longitude"], 2)
    grid, B = _shell_crossings(main_field, edge_lat, edge_lon, cut_radius)
    upper["edge_grid"] = grid
    upper["edge_field"] = np.asarray(B)
    upper["edge_branch"] = side
    upper["edge_longitude"] = np.deg2rad(edge_lon)
    upper["edge_weight"] = np.full(edge_lon.size, 2.0 * np.pi / shape[1])
    return upper


def _phases(order, longitude):
    """Return (T, dT/dlon) for cos and sin of order m (m = 0: cos)."""
    angle = order * longitude
    phases = [(np.cos(angle), -order * np.sin(angle))]
    if order:
        phases.append((np.sin(angle), order * np.cos(angle)))
    return phases


def band_voltage_functions(tau, branch, longitude, tau_o, max_order, degree, *, tau_tie=0.0):
    """Return values and label gradients of the band voltage functions.

    ``values`` (functions, points), ``gradients`` (2, functions,
    points) in label south and east, and ``labels`` (order, parity,
    kind). Points outside the band (it includes its edge tau = tau_o)
    get zero. ``degree`` profiles per branch: degree - 1 vanishing with
    zero slope at the fold, and the shared fold value for m > 0.
    """
    tau, branch, longitude = (np.asarray(a, dtype=float) for a in (tau, branch, longitude))
    if tau_tie == tau_o:
        return np.empty((0, tau.size)), np.empty((2, 0, tau.size)), []
    if tau_tie > 0:
        # The two untied patches have no grazing edge. Use ordinary
        # Legendre modes in tau and remove each patch's constant.
        inside = (tau_tie <= tau) & (tau <= tau_o)
        width = tau_o - tau_tie
        x = np.clip(2 * (tau - tau_tie) / width - 1, -1, 1)
        c = np.sqrt(1 - tau**2)
        k = np.arange(degree)[:, None]
        value = eval_jacobi(k, 0, 0, x)
        slope = (k + 1) * eval_jacobi(np.maximum(k - 1, 0), 1, 1, x) / width
        slope[0] = 0
        values, gradients, labels = [], [], []
        for m in range(max_order + 1):
            for parity, (T, dT) in zip(("cos", "sin"), _phases(m, longitude), strict=False):
                for side, name in ((1, "north"), (-1, "south")):
                    on = inside & (branch == side)
                    for j in range(int(m == 0), degree):
                        f = value[j] * on
                        values.append(f * T)
                        east = np.divide(f * dT, c, out=np.zeros_like(f), where=c > 0)
                        gradients.append([-side * c * slope[j] * on * T, east])
                        labels.append((m, parity, f"{name}{j}"))
        return np.array(values), np.stack(gradients, axis=1), labels
    inside = tau <= tau_o
    x = np.where(inside, tau / tau_o, 0.0)
    c = np.sqrt(np.clip(1.0 - tau**2, 0.0, 1.0))
    k = np.arange(int(degree) - 1)[:, None]
    value = x**2 * eval_jacobi(k, 2, 0, 1 - 2 * x)
    # d/dx [x^2 P_k^(2,0)(1-2x)] = (k+2) x P_k^(1,1)(1-2x)
    slope = (k + 2) * x * eval_jacobi(k, 1, 1, 1 - 2 * x) / tau_o
    values, gradients, labels = [], [], []
    for order in range(int(max_order) + 1):
        phases = _phases(order, longitude)
        for parity, (T, dT) in zip(("cos", "sin"), phases, strict=False):
            profiles, slopes, kinds = [], [], []
            if order:
                profiles.append(np.ones_like(tau))
                slopes.append(np.zeros_like(tau))
                kinds.append("fold")
            for side in (1.0, -1.0):
                on = branch == side
                name = "north" if side > 0 else "south"
                profiles += list(value * on)
                slopes += list(slope * on)
                kinds += [f"{name}{j}" for j in range(len(value))]
            for f, df, kind in zip(profiles, slopes, kinds, strict=True):
                f, df = f * inside, df * inside
                # d/dtheta = -branch c d/dtau; east = (1/c) d/dlon.
                south = -branch * c * df * T
                east = np.divide(f * dT, c, out=np.zeros_like(f), where=c > 0)
                values.append(f * T)
                gradients.append(np.stack((south, east)))
                labels.append((order, parity, kind))
    return np.array(values), np.stack(gradients, axis=1), labels


def cap_voltage_functions(tau, branch, longitude, tau_o, max_order, degree):
    """Return values and label gradients of the per-cap functions.

    ``c**m P_k^(0,m)(2s - 1) T_m(lon)`` on each cap, with
    s = (1 - tau^2) / (1 - tau_o^2) and k = 0 .. degree - 1 (k > 0
    for m = 0). Zero off the caps. Same outputs as
    ``band_voltage_functions``.
    """
    tau, branch, longitude = (np.asarray(a, dtype=float) for a in (tau, branch, longitude))
    inside = tau >= tau_o
    q = 1.0 - tau_o**2
    s = np.where(inside, np.clip((1.0 - tau**2) / q, 0.0, 1.0), 0.0)
    c = np.sqrt(s)
    xs = 2.0 * s - 1.0
    values, gradients, labels = [], [], []
    for order in range(int(max_order) + 1):
        k = np.arange(0 if order else 1, int(degree))[:, None]
        Q = eval_jacobi(k, 0, order, xs)
        dQ = np.where(
            k > 0, (k + order + 1) * eval_jacobi(np.maximum(k - 1, 0), 1, order + 1, xs), 0.0
        )
        profile = c**order * Q
        # south = -b c_sph d/dtau with ds/dtau = -2 tau / q and
        # c_sph = c sqrt(q); d/ds [c^m Q] = c^(m-2) (m/2 Q + s dQ).
        bracket = 0.5 * order * Q + s * dQ
        meridional = 2.0 * tau / np.sqrt(q) * c ** max(order - 1, 0) * bracket
        if order == 0:
            meridional = 2.0 * tau / np.sqrt(q) * c * dQ
        zonal = c ** max(order - 1, 0) * Q / np.sqrt(q)
        phases = _phases(order, longitude)
        for parity, (T, dT) in zip(("cos", "sin"), phases, strict=False):
            for side in (1.0, -1.0):
                on = (branch == side) & inside
                name = "north" if side > 0 else "south"
                for j in range(len(k)):
                    values.append(profile[j] * T * on)
                    south = side * meridional[j] * T * on
                    east = zonal[j] * dT * on if order else np.zeros_like(tau)
                    gradients.append(np.stack((south, east)))
                    labels.append((order, parity, f"{name}{int(k[j, 0])}"))
    return np.array(values), np.stack(gradients, axis=1), labels


def band_cap_loads(upper, alfven_speed, *, max_order, band_degree=10, cap_degree=10):
    """Return the Alfven stiffness of the band sheet and the cap sheets.

    ``K`` is block diagonal (band functions first, then the caps): the
    band sheet and the cap sheets share no function. Also returns the
    function values at the crossings (``values``) and at the
    open-closed boundary points from the band side and from the cap
    side (``band_edge_values``, ``cap_edge_values``), the ``labels``
    and the ``sheet`` of every function ("band", "north", "south").
    The density gives a uniform Alfven speed, Sigma_A = 1/(mu0 v_A).
    """
    tau, branch, longitude = upper["tau"], upper["branch"], upper["longitude"]
    tau_o = upper["tau_o"]
    tie = upper["tau_tie"]
    band = upper["band"]
    # The open-closed boundary from the band side (x = 1) and from
    # the cap side (s = 1).
    eb, el = upper["edge_branch"], upper["edge_longitude"]
    et = np.full(eb.size, tau_o)
    band_edge, _, blab = band_voltage_functions(
        et, eb, el, tau_o, max_order, band_degree, tau_tie=tie
    )
    inner_edge, _, _ = band_voltage_functions(
        np.full_like(et, tie), eb, el, tau_o, max_order, band_degree, tau_tie=tie
    )
    cap_edge, _, clab = cap_voltage_functions(et, eb, el, tau_o, max_order, cap_degree)
    count = len(blab) + len(clab)
    values = np.zeros((count, tau.size))
    gradient = np.zeros((2, tau.size, count))
    K = np.zeros((count, count))
    density = np.sum(upper["field"] ** 2, axis=0) / (MU0 * alfven_speed**2)
    normal = np.zeros_like(upper["field"])
    normal[0] = 1.0
    lift, weight = alfven_surface_form(upper["field"], density, normal, upper["area"])
    # No wave function has support across the OCB. Form the two
    # energy blocks separately and keep angular gradients for the
    # magnetic return on the same nodes.
    for on_band, modes in ((True, slice(0, len(blab))), (False, slice(len(blab), count))):
        width = modes.stop - modes.start
        if not width:
            continue
        # Keep only a block of label derivatives and the lifted
        # three-component electric fields in memory at a time.
        index = np.flatnonzero(band == on_band)
        block = max(1, 2**18 // width)
        for start in range(0, len(index), block):
            i = index[start : start + block]
            if on_band:
                v, slopes, _ = band_voltage_functions(
                    tau[i], branch[i], longitude[i], tau_o, max_order, band_degree, tau_tie=tie
                )
            else:
                v, slopes, _ = cap_voltage_functions(
                    tau[i], branch[i], longitude[i], tau_o, max_order, cap_degree
                )
            values[modes, i] = v
            angular = np.einsum("abp,bkp->apk", upper["gradient_map"][:, :, i], slopes)
            gradient[:, i, modes] = angular
            perpendicular = np.einsum("abp,bpk->apk", lift[:, 1:, i], angular) / upper["radius"]
            work = (perpendicular * weight[None, i, None]).reshape(-1, width).T
            K[modes, modes] += work @ perpendicular.reshape(-1, width)
    K = 0.5 * (K + K.T)
    sheet = ["band"] * len(blab) + [lab[2][:5] for lab in clab]
    return {
        "K": K,
        "values": values,
        "gradient": gradient,
        "inner_edge_values": np.vstack((inner_edge, np.zeros((len(clab), eb.size)))),
        "band_edge_values": np.vstack((band_edge, np.zeros((len(clab), eb.size)))),
        "cap_edge_values": np.vstack((np.zeros((len(blab), eb.size)), cap_edge)),
        "labels": blab + clab,
        "sheet": np.array(sheet),
        "band_count": len(blab),
    }


def load_voltage(
    load, upper, current, band_edge_current=None, cap_edge_current=None, *, inner_edge_current=None
):
    """Solve the load for its voltage drop given the delivered currents.

    ``current`` (A/m^2, outward) at the crossings of ``upper``; edge
    currents in A per radian at the open-closed boundary points,
    entering the band sheet and the cap sheets at their edges. Each
    sheet must receive zero net current. Include inner_edge_current
    at the fold or at the end of the connector if present.
    Returns the coefficients and
    the voltage at the crossings.
    """
    rhs = load["values"] @ (current * upper["area"])
    for edge, key in (
        (inner_edge_current, "inner_edge_values"),
        (band_edge_current, "band_edge_values"),
        (cap_edge_current, "cap_edge_values"),
    ):
        if edge is not None:
            rhs = rhs + load[key] @ (edge * upper["edge_weight"])
    coefficients = cho_solve(cho_factor(load["K"]), rhs)
    return coefficients, load["values"].T @ coefficients


def crossing_load(field, items, upper, speed, order, degree, *, sheet_grid=None):
    """Pair outward FACs and separate line measures with wave voltages.

    At each OCB the two electrical edges coincide geometrically.
    Store both, in the order inner band, outer band, cap (south,
    north within each). Only their sum continues down the OCB.
    The inner band may begin at the fold itself. An entirely tied
    band contributes no wave ports. A traced chart supplies its
    actual edge positions as sheet_grid in this same order.
    """
    load = band_cap_loads(upper, speed, max_order=order, band_degree=degree, cap_degree=degree)
    lon = upper["edge_longitude"]
    side = upper["edge_branch"]
    tie, ocb = upper["tau_tie"], upper["tau_o"]
    edges = [("cap", "sheet_", ocb)]
    if tie < ocb:
        edges = [("inner", "sheet_fold_", tie), ("band", "sheet_band_", ocb), *edges]
    line, edge_values, edge_tau, edge_name = [], [], [], []
    for name, prefix, location in edges:
        current = np.zeros((len(items), len(side)))
        for i, (kind, _, m, phase) in enumerate(items):
            if kind in (prefix + "north", prefix + "south"):
                angular = np.cos if phase == "cos" else np.sin
                current[i] = angular(m * lon) * (side == (1 if kind.endswith("north") else -1))
        line.append(current)
        edge_values.append(load[f"{name}_edge_values"])
        edge_tau.append(np.full_like(lon, location))
        edge_name.append(np.full(len(lon), name))
    upper["edge_current"] = np.hstack(line)
    upper["sheet_weight"] = np.tile(upper["edge_weight"], len(edges))
    upper["sheet_branch"] = np.tile(side, len(edges))
    upper["sheet_longitude"] = np.tile(lon, len(edges))
    upper["edge_tau"] = np.concatenate(edge_tau)
    upper["edge_name"] = np.concatenate(edge_name)
    if sheet_grid is None:
        latitude = upper["sheet_branch"] * np.degrees(np.arcsin(upper["edge_tau"]))
        sheet_grid, _ = _shell_crossings(
            field, latitude, np.degrees(upper["sheet_longitude"]), upper["radius"]
        )
    upper["sheet_grid"] = sheet_grid
    load["cap_values"] = load["values"]
    load["sheet_values"] = np.hstack(edge_values)
    load["owner"] = load["sheet"]
    J = load["values"] @ (upper["jr"] * upper["area"]).T
    J += (load["sheet_values"] * upper["sheet_weight"]) @ upper["edge_current"].T
    load["factor"] = cho_factor(load["K"])
    loss = J.T @ cho_solve(load["factor"], J)
    load["D"] = 0.5 * (loss + loss.T)
    load["J"] = J
    return load


def crossing_constraints(upper, load, items, order):
    """Find neutral circuits and the algebraic OCB current split.

    Only a band reaching the equator can carry a net current
    between the hemispheres. Otherwise each patch is neutral.
    For m > 0, Z transfers line current from cap to band at the
    same location. These variations have no interior magnetic
    energy or wind work. Eliminate them by their load voltage,
    including the imposed voltage difference in the readout.
    """
    band = upper["band"]
    cap_edge = upper["edge_name"] == "cap"
    regions = []
    for sign in (-1, 1):
        branch = upper["branch"] == sign
        edge = upper["sheet_branch"] == sign
        regions.append((~band & branch, cap_edge & edge))
        if band.any() and upper["tau_tie"] > 0:
            regions.append((band & branch, ~cap_edge & edge))
    if band.any() and upper["tau_tie"] == 0:
        regions.append((band, ~cap_edge))
    net = np.stack(
        [
            upper["jr"][:, r] @ upper["area"][r]
            + upper["edge_current"][:, e] @ upper["sheet_weight"][e]
            for r, e in regions
        ]
    )
    # Uniform longitude integrates all nonconstant phases exactly.
    net[:, [m > 0 for _, _, m, _ in items]] = 0.0
    upper["net"] = net
    kinds = np.array([name for name, _, _, _ in items])
    nonconstant = np.array([m > 0 for _, _, m, _ in items])
    band_rows = np.flatnonzero(np.char.startswith(kinds, "sheet_band_") & nonconstant)
    Z = np.zeros((len(items), len(band_rows)))
    if band_rows.size:
        caps = np.flatnonzero(np.isin(kinds, ["sheet_north", "sheet_south"]) & nonconstant)
        Z[band_rows, np.arange(len(band_rows))] = 1.0
        Z[caps, np.arange(len(caps))] = -1.0
    upper["edge_variations"] = Z
    upper["neutral_edge_tests"] = Z.T @ upper["edge_current"] * upper["sheet_weight"]
    if band.any():
        # Higher load phases can redistribute line current without
        # exciting any interior FAC mode. Include those phases in
        # the same algebraic solve and in the magnetic adjoint.
        longitude = upper["sheet_longitude"]
        jumps = (upper["edge_name"] == "band").astype(float) - cap_edge
        extra = [
            jumps * (upper["sheet_branch"] == sign) * phase
            for m in range(max(m for kind, _, m, _ in items if kind == "closed") + 1, order + 1)
            for phase, _ in _phases(m, longitude)
            for sign in (1, -1)
        ]
        if extra:
            upper["neutral_edge_tests"] = np.vstack(
                (upper["neutral_edge_tests"], np.array(extra) * upper["sheet_weight"])
            )
    tests = upper["neutral_edge_tests"]
    # For prescribed edge voltages g, delta I = -Z (Z' D Z)^-1 Z' g.
    # With dipole symmetry distinct phases are orthogonal. The
    # traced chart also eliminates the higher phases from J.
    if len(tests):
        moments = load["sheet_values"] @ tests.T
        voltage = cho_solve(load["factor"], moments)
        upper["edge_solve"] = cho_factor(moments.T @ voltage)
        upper["edge_response"] = voltage
