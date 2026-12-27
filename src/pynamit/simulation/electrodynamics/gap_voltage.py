"""Measure the Mie-gauge voltage on individual gap field lines.

These probes integrate the vector potential after solving for the
currents. They share the shell geometry and Green functions with
the inductance. No path sampling enters the evolution.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from numpy.polynomial import legendre

from pynamit.geomagnetism.field_lines import apex_radius, crossing_cosine
from pynamit.simulation.electrodynamics import gap_inductance as G


def _poloidal_scalar(inductance, radii, outer_radius, *, with_slope=False):
    """Return P (radii, items, harmonics) of field-aligned items, T m.

    From the poloidal sources on the radial rule, with the free-space
    kernel integrated to arbitrary radii (``_radial_rows``).
    The rotational upper current adds a regular interior harmonic.
    Also return d(rP)/dr when requested for tangential fields.
    """
    rule, sources = inductance["radial_rule"], inductance["sources"]
    degree = np.unique(inductance["degree"])
    if not rule.get("green_gram", False):
        above, below = G._radial_rows(rule, radii)
    rho, rho_nodes = np.asarray(radii) / outer_radius, rule["radius"] / outer_radius
    result = np.zeros((rho.size,) + sources.shape[1:])
    if with_slope:
        slope = np.zeros_like(result)
    for ell in degree:
        ks = np.flatnonzero(inductance["degree"] == ell)
        f = sources[:, :, ks] * (rule["radius"] ** 2)[:, None, None]
        scale = MU0 / ((2.0 * ell + 1.0) * outer_radius)
        if rule.get("green_gram", False):
            below, above = G._green_rows(rule, ell, rho)
            low = np.einsum("ts,sik->tik", below, f)
            high = np.einsum("ts,sik->tik", above, f)
        else:
            low = np.einsum("ts,sik->tik", below, f * (rho_nodes**ell)[:, None, None])
            high = np.einsum("ts,sik->tik", above, f * (rho_nodes ** (-ell - 1.0))[:, None, None])
            low *= (rho ** (-ell - 1.0))[:, None, None]
            high *= (rho**ell)[:, None, None]
        result[:, :, ks] = scale * (low + high)
        if with_slope:
            # The moving endpoints cancel in the radial derivative.
            slope[:, :, ks] = scale * ((ell + 1) * high - ell * low)
    if "P_upper_sheet" in inductance:
        growth = rho[:, None] ** inductance["degree"]
        top = growth[:, None, :] * inductance["P_upper_sheet"]
        result += top
        if with_slope:
            slope += (inductance["degree"] + 1) * top
    return (result, slope) if with_slope else result


def _line_correction(x, u, q, columns, target, reference, longitude):
    """Integrate the kernel difference at a fractional label column.

    Grade the near-row quadrature about the target longitude itself.
    Source weights already include one longitude step. Interpolate
    positions on each row and integrate against its cardinal basis.
    """
    column = (longitude % 360.0) * columns / 360.0
    midpoint = G._cardinal_rows(columns, np.arange(columns) + 0.5)
    kernel = G._distant_row_kernel(target[None], reference[None], x, u, midpoint)
    kernel = kernel.reshape(-1, columns)
    rows = x.reshape(-1, columns, 3)
    pair = G._row_positions(rows, G._cardinal_rows(columns, [column, column + 1.0]))
    distance = np.linalg.norm(pair[:, 0] - target, axis=1)
    step = np.linalg.norm(pair[:, 1] - pair[:, 0], axis=1)
    near = distance < 2.0 * step
    offsets, weights = G._row_rule(columns)
    cardinal = G._cardinal_rows(columns, column + offsets)
    X = G._row_positions(rows[near], cardinal)
    U = G._row_positions(u.reshape(-1, columns, 3)[near], cardinal)
    kernel[near] = (G._chord_kernel(target, X, reference, U) * weights) @ cardinal
    return q @ kernel.ravel()


def _line_potential(parts, sheets, radius, indices, tau, x, longitude):
    """Evaluate the product-shell potential on one or more legs."""
    tau = np.broadcast_to(tau, np.shape(x))
    chi = np.zeros((len(indices), parts[0]["jr"].shape[0]))
    for order in range(G._product_structure(parts, sheets) + 1):
        passes = G._green_passes(parts, sheets, radius, order)
        # All longitudes at a common crossing share the radial sweep.
        values = {}
        for i, index in enumerate(indices):
            key = (index, x[i])
            if key not in values:
                values[key] = G._green_at(parts, passes, order, index, tau[i], x[i])
            phase = np.exp(1j * order * np.deg2rad(longitude[i]))
            chi[i] += (1 if order == 0 else 2) * np.real(values[key] * phase)
    return chi


def _traced_potential(parts, sheets, reference_field, reference, r, grid, indices, tau, longitude):
    """Subtract the dipole kernel at matching shell coordinates."""
    ref, ref_sheets = reference
    ref, pulled, jumps = G._pulled_back(parts, sheets, ref, ref_sheets)
    # Equal cap tau or equal fraction of the closed interval.
    cap = (indices == 0) | (indices == 3)
    t = np.where(cap, tau, tau * ref[1]["rule"]["tau_max"] / parts[1]["rule"]["tau_max"])
    ratio = 1.0 - ref[1]["rule"]["tau_max"] ** 2
    signs = np.where(indices > 1, 1, -1)
    x = signs * np.where(cap, np.sqrt(1.0 - ratio * (1.0 - t**2)), t)
    exact = _line_potential(pulled, jumps, r, indices, t, x, longitude)
    ref_grid, _ = G._shell_crossings(reference_field, np.rad2deg(np.arcsin(x)), longitude, r)
    vectors, q = G._shell_points(parts, sheets, r)
    u, _ = G._shell_points(ref, ref_sheets, r)
    columns = parts[0]["rule"]["longitude"].size
    target = G._shell_vectors(grid)
    for i, point in enumerate(G._shell_vectors(ref_grid)):
        exact[i] += _line_correction(vectors, u, q, columns, target[i], point, longitude[i])
    return exact


def _traced_line_nodes(
    main_field,
    items,
    inner,
    outer,
    caps,
    closed_count,
    reference_field,
    reference_caps,
    latitude,
    longitude,
    end,
    nodes,
    weights,
):
    """Return r, dr, grid, B_t/B_r and chi for one apex height.

    Integrate outward on each leg. For a complete closed line the
    northern leg carries the opposite weight. The Gauss variable
    z = sqrt((apex - r)/(apex - inner)) removes the apex singularity
    of B_t/B_r. Each leg uses the same shells and Green passes.
    """
    # At the separatrix integrate each sheet to its own upper end.
    # Inverting the label can round the apex just below that end.
    apex = float(apex_radius(main_field, latitude[0], inner))
    if abs(latitude[0]) == caps["separatrix_latitude"]:
        apex = outer
    if abs(apex - end) < 1e-7:
        apex = end
    through = apex < end
    if through:
        signs = np.repeat([-1, 1], longitude.size)
        longitude = np.tile(longitude, 2)
    else:
        signs = np.sign(latitude).astype(int)
    latitude = abs(latitude[0])
    footprints, _ = G._shell_crossings(main_field, signs * latitude, longitude, inner)
    z_min = 0.0 if through else np.sqrt((apex - end) / (apex - inner))
    z = 1.0 - (1.0 - z_min) * (nodes + 1.0) / 2.0
    radii = inner + (apex - inner) * (1.0 - z**2)
    dr = (apex - inner) * z * (1.0 - z_min) * weights
    dr = dr[:, None] * (-signs if through else np.ones_like(signs))
    cap = latitude >= caps["separatrix_latitude"]
    indices = np.where(signs > 0, 3, 0) if cap else np.where(signs > 0, 2, 1)
    if cap:
        tau = float(crossing_cosine(latitude, caps["separatrix_latitude"]))
    theta, phi, tangent, chi = [], [], [], []
    for r, fraction in zip(radii, z, strict=True):
        grid = G._traced_crossings(main_field, footprints, inner, r, np.full(signs.size, apex))
        B = np.asarray(main_field.evaluate(grid, r))
        theta.append(grid.theta)
        phi.append(grid.phi)
        tangent.append(B[1:] / B[0])
        parts, sheets = G.gap_shell_quadrature(
            main_field, items, inner, outer, r, caps, closed_count
        )
        target = G._shell_vectors(grid)
        if not cap:
            tau = fraction * np.sin(np.deg2rad(latitude))
        if reference_field is None:
            x = target @ main_field.frame[2]
            chi.append(_line_potential(parts, sheets, r, indices, tau, x, longitude))
            continue

        reference = G.gap_shell_quadrature(
            reference_field, items, inner, outer, r, reference_caps, closed_count
        )
        chi.append(
            _traced_potential(
                parts, sheets, reference_field, reference, r, grid, indices, tau, longitude
            )
        )
    grid = SphericalGrid(theta=np.concatenate(theta), phi=np.concatenate(phi))
    return radii, dr, grid, np.array(tangent), np.array(chi)


def gap_line_integrals(
    main_field,
    items,
    inner_radius,
    outer_radius,
    sh_basis,
    lines,
    inductance,
    *,
    node_count=32,
    cap_count=56,
    closed_count=48,
    longitude_count=None,
    end_radius=None,
    reference_field=None,
):
    """Return integrals of the vector potential along field lines.

    For every circuit (items, then equivalent currents) and every
    external field h_k: ``int t.A ds`` in V s per unit amplitude, with
    ``A = T r + curl(P r)`` (Mie gauge), along the field line through
    each footprint in ``lines``, (magnetic latitude, magnetic longitude)
    in degrees on R_I. Closed lines run from the southern to the
    northern footprint, upper-connected lines from their footprint to
    their crossing of R_M; t points along the path. With
    ``end_radius`` (at most R_M), lines that reach it run from their
    footprint to their first crossing of it instead, as for a lower
    boundary at that radius. ``inductance`` is the result of
    ``gap_inductance`` for the same items and basis.

    For a lower coupling sphere use its radius r_c as
    ``outer_radius``. This integrates each crossing leg to r_c,
    including the interior field of any tied arcs. Integrals
    along the exterior arcs themselves are excluded.

    On a centered dipole with label L and ``x = sin(latitude)``,
    ``r = L (1 - x^2)`` and ``ds = L sqrt(1 + 3 x^2) dx``, so that for
    increasing x::

        t.A ds = L (-2 x A_r - cos(latitude) e.grad_Omega P) dx,

    with e magnetic east and ``A_r = mu0 r^2 chi``, chi the zero-mean
    inverse surface Laplacian of jr on the shell through the point.
    On traced lines use t ds = (B/B_r) dr on each leg. For
    non-product shells supply a centered dipole as ``reference_field``
    to evaluate chi by subtraction at the same labels.
    Returns ``(circuits, external)``: (lines, circuits) and
    (lines, harmonics).
    """
    degree = np.asarray(sh_basis.n, dtype=float)
    max_order = max(item[2] for item in items)
    if longitude_count is None:
        longitude_count = 2 * (max_order + int(np.max(sh_basis.m))) + 2
    caps = G.gap_cap_footprints(
        main_field,
        items,
        inner_radius,
        outer_radius,
        cap_count,
        longitude_count,
        flux_weighted_sheets=inductance.get("flux_weighted_sheets", False),
    )
    traced = getattr(main_field, "traced", False)
    # Crossing intervals run from the fold to the pole. The
    # potential is continuous at an edge even for a line source.
    limits = [panel["rule"]["tau_max"] for panel in caps.get("panels", ())]
    reference_caps = None
    if reference_field is not None:
        reference_caps = G.gap_cap_footprints(
            reference_field, items, inner_radius, outer_radius, cap_count, longitude_count
        )
    lines = np.atleast_2d(np.asarray(lines, dtype=float))
    equivalent = inductance["equivalent_index"]
    item_count = len(items)
    gauss, weights_gauss = legendre.leggauss(int(node_count))
    circuits = np.zeros((lines.shape[0], item_count + equivalent.size))
    external = np.zeros((lines.shape[0], degree.size))
    end_radius = outer_radius if end_radius is None else min(float(end_radius), outer_radius)
    if end_radius <= inner_radius:
        raise ValueError("The end radius must lie above the footprints.")
    if traced and np.any(np.abs(lines[:, 0]) >= 90):
        raise ValueError("Traced lines need finite apex heights.")
    labels = np.abs(lines[:, 0]) if traced else lines[:, 0]
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        nodes, node_weights = gauss, weights_gauss
        if end_radius == outer_radius and abs(label) > caps["separatrix_latitude"]:
            # The two sheet crossings approach each other as
            # sqrt(R_M - r). Use a quadratic distance to the
            # upper endpoint on a transverse leg. At tangency
            # the existing coordinate already has this grading.
            nodes = 1.0 - (1.0 - gauss) ** 2 / 2.0
            node_weights = (1.0 - gauss) * weights_gauss
        if traced:
            if label == 0.0:
                continue
            r, dr, grid, tangent, chi = _traced_line_nodes(
                main_field,
                items,
                inner_radius,
                outer_radius,
                caps,
                closed_count,
                reference_field,
                reference_caps,
                lines[rows, 0],
                lines[rows, 1],
                end_radius,
                nodes,
                node_weights,
            )
            # curl(P r) = -rhat x grad_Omega P.
            tangential = -dr[:, None, :] * tangent
            if dr.shape[1] > rows.size:
                rows = np.tile(rows, 2)
        else:
            latitude, longitude = label, lines[rows, 1]
            footprint = np.sin(np.deg2rad(latitude))
            L = inner_radius / (1.0 - footprint**2)
            if abs(latitude) == caps["separatrix_latitude"]:
                L = outer_radius
            cap = None if L < outer_radius else np.sqrt(1.0 - outer_radius / L)
            offset = 0 if cap is None else 1 + np.searchsorted(limits, cap)
            if abs(L - end_radius) < 1e-7:
                L = end_radius
            if L < end_radius:
                start, end = -abs(footprint), abs(footprint)
            else:
                start, end = footprint, np.sign(footprint) * np.sqrt(1.0 - end_radius / L)
            x = start + (end - start) * (nodes + 1.0) / 2.0
            weights = L * (end - start) * node_weights / 2.0
            r = L * (1.0 - x**2)
            # All longitudes on one ring share the same shell solve.
            shape = (x.size, rows.size)
            dr = np.broadcast_to((-2.0 * x * weights)[:, None], shape)
            grid, _ = G._shell_crossings(
                main_field, np.rad2deg(np.arcsin(x))[:, None], longitude, inner_radius
            )
            cos, sin = G._magnetic_azimuth(G._dipole_pole(main_field), grid)
            tangential = (
                np.stack((cos, -sin)).reshape(2, *shape).transpose(1, 0, 2)
                * (weights * np.sqrt(1.0 - x**2))[:, None, None]
            )
            chi = np.zeros((*shape, item_count))
            for i, radius in enumerate(r):
                parts, sheets = G.gap_shell_quadrature(
                    main_field, items, inner_radius, outer_radius, radius, caps, closed_count
                )
                # South to north, with the two closed parts at
                # the centre and the caps at the two ends.
                middle = len(parts) // 2
                index = middle + offset if x[i] > 0 else middle - 1 - offset
                tau = abs(x[i]) if cap is None else cap
                chi[i] = _line_potential(
                    parts,
                    sheets,
                    radius,
                    np.full(rows.size, index),
                    tau,
                    np.full(rows.size, x[i]),
                    longitude,
                )

        response, incident = _leg_integrals(
            inductance, sh_basis, inner_radius, outer_radius, r, dr, grid, tangential, chi
        )
        np.add.at(circuits, rows, response)
        np.add.at(external, rows, incident)
    return circuits, external


def _leg_integrals(inductance, sh_basis, inner, outer, r, dr, grid, tangential, chi):
    """Integrate A along legs sharing radial and angular nodes.

    The traced paths and toroidal potential chi can be reused across
    poloidal truncations. Tangential weights include the minus sign
    in curl(P r) = -rhat x grad_Omega P.
    """
    equivalent = inductance["equivalent_index"]
    degree = np.asarray(sh_basis.n, dtype=float)
    harmonics = sh_basis.rhat_cross_gradient_operator(grid, persist=False).to_array()
    harmonics = np.asarray(harmonics).reshape(2, r.size, dr.shape[1], degree.size)
    projection = np.einsum("tcn,ctnk->tnk", tangential, harmonics)
    P = _poloidal_scalar({**inductance, "degree": degree}, r, outer)
    radial = np.einsum("t,tn,tni->ni", MU0 * r**2, dr, chi)
    poloidal = np.einsum("tik,tnk->ni", P, projection)
    ell = degree[equivalent]
    P_eq = MU0 * inner / (2.0 * ell + 1.0) * (inner / r[:, None]) ** (ell + 1.0)
    sheet = np.einsum("tk,tnk->nk", P_eq, projection[:, :, equivalent])
    rho = r / outer
    P_external = r[:, None] * rho[:, None] ** (degree - 1.0) / (degree * (degree + 1.0))
    incident = np.einsum("tk,tnk->nk", P_external, projection)
    return np.hstack((radial + poloidal, sheet)), incident
