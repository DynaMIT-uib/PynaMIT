"""Reuse IGRF field lines for the native shell quadratures.

For the production projection there are 328 longitudes and 208
shells. Inverting the apex label at both footprints of each closed
line, then tracing both back up to the shell, dominates geometry
cost. Start at the given apex instead. Conserve magnetic flux
through the surface of apexes. Trace down to both crossings. The
two caps and both rim limits can share the same descent through all
radii. Only the final fraction of a Runge-Kutta step depends on
which intermediate radii are requested.

Coordinates are geocentric in the model frame except for the labels
and the construction of the apex in the centered-dipole frame.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism.field_lines import (
    _runge_kutta,
    _unit_field,
    apex_surface,
    descend_from_apex,
)
from pynamit.simulation.electrodynamics import gap_inductance as G


def _grid(x):
    """Return the model grid for Cartesian positions in metres."""
    return SphericalGrid(
        theta=np.rad2deg(np.arctan2(np.hypot(x[:, 0], x[:, 1]), x[:, 2])),
        phi=np.rad2deg(np.arctan2(x[:, 1], x[:, 0])) % 360,
    )


def descending_crossings(field, apex, radii, *, first_drop=None, max_steps=2000):
    """Trace to decreasing radii on the southern and northern legs.

    Br is negative in the north. Thus +B goes north at the apex.
    Refine the last step in distance along B. At tangency use
    the same short descent as near_apex_crossings, retaining
    the drop from the apex label before rounding the two radii.
    """
    top = np.vstack((apex, apex))
    direction = np.repeat([-1.0, 1.0], len(apex))
    height = np.linalg.norm(top, axis=1)
    above = top.copy()
    below = top.copy()
    low = height.copy()
    steps = np.zeros(top.shape[0])
    previous = np.inf
    for i, radius in enumerate(radii):
        if radius >= previous:
            raise ValueError("Expected strictly descending shell radii.")
        previous = radius
        drop = height - radius if i or first_drop is None else np.tile(first_drop, 2)
        near = drop < 10.0
        for _ in range(max_steps):
            idx = np.flatnonzero((low > radius) & ~near)
            if not idx.size:
                break
            above[idx] = below[idx]
            steps[idx] = field.step * low[idx]
            below[idx] = _runge_kutta(field.base, above[idx], direction[idx], steps[idx])
            low[idx] = np.linalg.norm(below[idx], axis=1)
        else:
            raise ValueError("A descending line missed its crossing.")
        points = np.empty_like(top)
        if near.any():
            points[near] = descend_from_apex(field.base, top[near], direction[near], drop[near])
        idx = np.flatnonzero(~near)
        # A square-root coordinate also resolves the first step
        # when neither a linear fraction nor dr/ds at the top can.
        high = np.linalg.norm(above[idx], axis=1)
        start = np.sqrt(np.maximum(height[idx] - high, 0))
        end = np.sqrt(height[idx] - low[idx])
        length = steps[idx] * (np.sqrt(drop[idx]) - start) / (end - start)
        for _ in range(8):
            if not idx.size:
                break
            x = _runge_kutta(field.base, above[idx], direction[idx], length)
            points[idx] = x
            error = np.linalg.norm(x, axis=1) - radius
            active = abs(error) > 2e-8
            idx = idx[active]
            if not idx.size:
                break
            x = x[active]
            rate = direction[idx] * np.sum(x * _unit_field(field.base, x), axis=1) / radius
            length = length[active] - error[active] / rate
        else:
            raise ValueError("Unresolved shell crossing.")
        yield tuple(_grid(p) for p in np.split(points, 2))


def cap_map(t, slope):
    """Return the crossing cosine z(t) and dz/dt.

    Compress the Gauss coordinate at the rim while keeping a
    nonzero derivative. A polynomial divided by t can still
    carry a physical pole in z.
    """
    if not 0 < slope <= 1:
        raise ValueError("The rim slope must be in (0, 1].")
    return t * (slope + (1 - slope) * t), slope + 2 * (1 - slope) * t


def odd_tail(t):
    """Integrate sqrt(1-t) times a polynomial from a row to one.

    The input samples include the square root. Row zero of
    the matrix gives the full integral. Then come the tails
    from the Gauss nodes. Substitute u²=(1-t)/(1-t0).
    """
    d = 1 - np.r_[0, t]
    # The Jacobian and the square root give u². For n samples the
    # transformed polynomial has degree 2(n-1)+2 and needs n+1 nodes.
    u, weights = G._unit_gauss(len(t) + 1)
    x = 1 - d[:, None] * u**2
    rows = G._interpolation_rows(len(t), 2 * x.ravel() - 1).reshape(len(d), len(u), len(t))
    return (2 * d**1.5)[:, None] * ((u * u * weights) @ rows) / np.sqrt(1 - t)


def reference_caps(reference, stub, lower, upper, rows, columns, slope):
    """Carry the dipole subtraction rule to the same apexes.

    Flux per unit squared crossing cosine is constant on a
    dipole. The interpolation and integration variable is t.
    """
    caps = G.gap_cap_footprints(reference, stub, lower, upper, rows, columns)
    if slope != 1:
        rule = caps["rule"]
        t = rule["tau"]
        z, jac = cap_map(t, slope)
        cos_edge = np.cos(np.deg2rad(caps["separatrix_latitude"]))
        rule["latitude"] = np.rad2deg(np.arccos(cos_edge * np.sqrt(1 - z**2)))
        for side in ("north", "south"):
            caps[f"{side}_flux"] *= np.repeat(jac * z / t, columns)
    return caps


def projection_factors(rows, sigma, slope):
    """Integrate dt / x for the horizontal current close to R_M.

    Use x² = sigma² + (1 - sigma²) z² and a hyperbolic
    substitution as on the original cap. Rationalize the
    positive root of z(t) to preserve precision at t = 0.
    """
    t, weights = G._unit_gauss(rows)
    z, _ = cap_map(t, slope)
    scale = np.sqrt(1 - sigma**2)
    x = np.hypot(sigma, scale * z)
    upper = np.arcsinh(scale / sigma)
    nodes, du = G._unit_gauss(4 * rows)
    target = sigma * np.sinh(upper * nodes) / scale
    jac = np.sqrt(slope**2 + 4 * (1 - slope) * target)
    points = 2 * target / (slope + jac)
    evaluate = G._interpolation_rows(rows, 2 * points - 1)
    return (upper / scale) * ((du / jac) @ evaluate) * x / weights


def shell_rows(field, base, tau_max, count, columns, radii, *, rim=False, slope=1):
    """Return positions and fluxes on a fixed set of apex labels.

    base is the sphere touched at tau = 0. Use the reference
    radius of the apex convention in the map from tau to r_a.
    Optionally prepend the separatrix as an unweighted line.
    """
    nodes, weights = np.polynomial.legendre.leggauss(count)
    tau = (1 + nodes) * tau_max / 2
    weights *= tau_max / 2
    if slope != 1:
        if tau_max != 1:
            raise ValueError("Only the cap coordinate may be graded.")
        tau, jac = cap_map(tau, slope)
        weights *= jac
    if rim:
        tau, weights = np.r_[0.0, tau], np.r_[0.0, weights]
    longitude = np.arange(columns) * (360.0 / columns)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    drop = (base + offset) * tau**2 / (1 - tau**2)
    derivative = 2 * (base + offset) * tau / (1 - tau**2) ** 2
    r = np.repeat(base + drop, columns)
    apex, flux = apex_surface(field, r, np.tile(longitude, tau.size))
    flux *= np.repeat(weights * derivative * 2 * np.pi / columns, columns)
    return descending_crossings(
        field, apex, radii, first_drop=np.repeat(drop + (base - radii[0]), columns)
    ), flux


def quadratures(
    field, items, inner, outer, radii, cap_count, closed_count, columns, *, cap_rows=None
):
    """Yield the four area measures and both sheets on each shell.

    Keep each row in the order of gap_shell_quadrature. On a cap
    the first traced row supplies the rim geometry. It carries its
    own line current, separate from the area weights of that cap.
    """
    sep = G.separatrix_magnetic_latitude(field, inner, outer)
    if cap_rows is None:
        cap_rows = shell_rows(field, outer, 1.0, cap_count, columns, radii, rim=True)
    caps, cap_flux = cap_rows
    longitude = np.arange(columns) * (360.0 / columns)
    nodes, _ = np.polynomial.legendre.leggauss(cap_count)
    cap = dict(tau=0.5 * (1 + nodes), longitude=longitude)
    profiles = [G.fac_rule_matrix(items, cap, side, sep) for side in ("south", "north")]
    weights = np.full(columns, 2.0 * np.pi / columns)
    for radius, pair in zip(radii, caps, strict=True):
        if not inner <= radius < outer:
            raise ValueError("An inductance shell must be inside the gap.")
        base = G.separatrix_magnetic_latitude(field, inner, radius) if radius > inner else 0.0
        width = float(G.crossing_cosine(sep, base))
        closed, flux = shell_rows(field, radius, width, closed_count, columns, [radius])
        nodes, _ = np.polynomial.legendre.leggauss(closed_count)
        tau = 0.5 * (1 + nodes) * width
        latitude = np.rad2deg(np.arccos(np.cos(np.deg2rad(base)) * np.sqrt(1 - tau**2)))
        rule = dict(latitude=latitude, longitude=longitude)
        alpha = G.fac_rule_matrix(items, rule, "closed", sep)
        parts = [None] * 4
        sheets = []
        for i, (cap_grid, band) in enumerate(zip(pair, next(closed), strict=True)):
            order = slice(None, None, -1) if i == 0 else slice(None)
            name = "sheet_south" if i == 0 else "sheet_north"
            rim = SphericalGrid(theta=cap_grid.theta[:columns], phi=cap_grid.phi[:columns])
            sheets.append(
                dict(
                    grid=rim,
                    current=G.sheet_current_matrix(items, longitude, name).T,
                    line_weight=weights,
                    field=np.asarray(field.evaluate(rim, radius)),
                )
            )
            rows = np.arange(columns, len(cap_flux))
            for position, grid, index, measure, amplitudes in (
                (3 * i, cap_grid, rows, cap_flux[columns:], profiles[i]),
                (1 + i, band, np.arange(len(flux)), flux, alpha),
            ):
                index = index.reshape(-1, columns)[order].ravel()
                points = SphericalGrid(theta=grid.theta[index], phi=grid.phi[index])
                B = np.asarray(field.evaluate(points, radius)).reshape(3, -1, columns)
                solid = measure.reshape(-1, columns)[order] / (abs(B[0]) * radius**2)
                jr = B[0] * amplitudes.T.reshape(len(items), -1, columns)[:, order]
                parts[position] = dict(grid=points, solid_angle=solid, field=B, jr=jr)
        # The closed-band width sets the cap crossing cosine.
        for part in parts[1:3]:
            part["rule"] = {"tau_max": width}
        yield parts, sheets


def upper_crossings(field, items, inner, outer, cap_count, columns, *, slope=1):
    """Transfer one cap rule and both separate rim limits to R_M."""
    from pynamit.simulation.electrodynamics.gap_alfven import upper_boundary_from_shell

    pairs, flux = shell_rows(field, outer, 1.0, cap_count, columns, [outer], rim=True, slope=slope)
    nodes, weights = np.polynomial.legendre.leggauss(cap_count)
    longitude = np.arange(columns) * (360.0 / columns)
    rule = dict(
        tau=0.5 * (1 + nodes),
        tau_weights=weights / 2,
        longitude=longitude,
        cumulative=G.cumulative_matrix(cap_count) / 2,
        tau_max=1.0,
    )
    crossing, _ = cap_map(rule["tau"], slope)
    sep = G.separatrix_magnetic_latitude(field, inner, outer)
    parts, sheets = [], []
    for side, sign, grid in zip(("south", "north"), (-1, 1), next(pairs), strict=True):
        rim = SphericalGrid(theta=grid.theta[:columns], phi=grid.phi[:columns])
        sheets.append(
            dict(
                grid=rim,
                current=G.sheet_current_matrix(items, longitude, "sheet_" + side).T,
                line_weight=np.full(columns, 2 * np.pi / columns),
                rule=dict(longitude=np.deg2rad(longitude)),
            )
        )
        cap = SphericalGrid(theta=grid.theta[columns:], phi=grid.phi[columns:])
        # Flux and alpha are invariant. Use the traced crossings
        # already at the requested shell for the radial conversion.
        alpha = G.fac_rule_matrix(items, rule, side, sep)
        parts.append(
            G._shell_part(
                field,
                rule,
                crossing,
                flux[columns:],
                alpha,
                outer,
                sign,
                field.frame[2],
                footprints=cap,
                inner=outer,
            )
        )
    top = upper_boundary_from_shell(field, items, outer, rule, parts, sheets)
    if slope != 1:
        # Differentiate in the numerical latitude first. Both
        # orthonormal gradient components change with latitude.
        t = top["tau"]
        z, jac = cap_map(t, slope)
        ratio = np.sqrt((1 - t**2) / (1 - z**2))
        top["gradient_map"][:, 0] *= jac * ratio
        top["gradient_map"][:, 1] /= ratio
        top["tau"] = z
    return top
