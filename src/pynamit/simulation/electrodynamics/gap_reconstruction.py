"""Evaluate the electromagnetic fields of the common upper current.

Use the same SI convention as the linkage solve. B denotes the
perturbation, B0 the fixed main field. Tangential components are
south and east in the model frame. These are CPU field probes.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_solve

from pynamit.geomagnetism.field_lines import (
    apex_radius,
    crossing_cosine,
    separatrix_magnetic_latitude,
)
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_voltage as V
from pynamit.simulation.electrodynamics.gap_alfven import load_functions, load_spline
from pynamit.simulation.electrodynamics.gap_currents import fac_label_matrix
from pynamit.simulation.electrodynamics.gap_potential import voltage_at_points


def rotate(tangent):
    """Apply J v = rhat cross v on the first, tangential axis."""
    return np.stack((-tangent[1], tangent[0]))


def harmonics(basis, grid):
    """Evaluate Y and its angular gradient in bounded row blocks."""
    step = max(1, 2**18 // len(basis.n))
    for start in range(0, grid.size, step):
        rows = slice(start, start + step)
        section = SphericalGrid(theta=grid.theta[rows], phi=grid.phi[rows])
        yield (
            rows,
            np.asarray(basis.scalar_evaluation_array(section, persist=False)),
            np.asarray(basis.surface_gradient_array(section, persist=False)),
        )


def upper_fields(run, fac, generator, rate):
    """Recover the common current and full upper electric field.

    For G = -grad, S the admittance and a = mu0 v_A solve
    G* S G phi = jr and a² G* S G psi = -dBr/dt. Only S G phi
    is a magnetic source. The second potential gives circulation.
    """
    basis, system = run.basis, run.system
    top, load, attrs = system["upper"], system["load"], system["attrs"]
    grid, R = top["grid"], top["radius"]
    a = MU0 * attrs["alfven_speed_m_s"]
    degree, order = attrs["load_degree"], attrs["load_order"]
    spline = load_spline(degree) if attrs["load_basis"] == "spline" else None
    rb = np.empty(grid.size)
    E = np.zeros((3, grid.size))
    for rows, Y, grad in harmonics(basis, grid):
        rb[rows] = Y @ rate
        E[1:, rows] = -(grad @ generator) / R
    # Remove the constant as in the upper load solve. Accumulate
    # moments in blocks without storing every trial on the grid.
    step = max(1, 2**18 // len(load["K"]))
    area = top["area"]
    flux = area * (rb - np.average(rb, weights=area))
    moments = np.zeros(len(load["K"]))
    for start in range(0, grid.size, step):
        rows = slice(start, start + step)
        tests, _, _ = load_functions(top, rows, order, degree, spline=spline)
        moments += tests @ flux[rows]
    rhs = np.column_stack((load["J"] @ fac, -moments / a**2))
    voltage = cho_solve(run.load_factor, rhs)
    drop = np.empty(grid.size)
    b = top["field"] / np.linalg.norm(top["field"], axis=0)
    c, tilt = abs(b[0]), b[1:]
    # The prescribed smooth generator satisfies the grazing test.
    E[0] = -np.sum(tilt * E[1:], axis=0) / b[0]
    K = np.empty((2, grid.size, 2))
    for start in range(0, grid.size, step):
        rows = slice(start, start + step)
        tests, _, grad = load_functions(top, rows, order, degree, spline=spline)
        drop[rows] = tests.T @ voltage[:, 0]
        G = -(grad[1:] @ voltage)
        u, C = tilt[:, rows], c[rows]
        parallel = np.einsum("ip,ipt->pt", u, G[:, :, :2])
        K[:, rows] = (C[:, None] * G[:, :, :2] + u[:, :, None] * (parallel / C[:, None])) / a
        stream = rotate(G[:, :, 2])
        # Z = a (C I + Ju Ju^T/C). Avoid subtracting almost
        # equal vectors as C tends to zero. For the radial lift
        # u^T Z = a C u^T cancels the small denominator exactly.
        across = rotate(u)
        E[1:, rows] += G[:, :, 0] + a * (C * stream + across * np.sum(across * stream, axis=0) / C)
        E[0, rows] -= a * np.sign(b[0, rows]) * np.sum(u * (K[:, rows, 0] + stream), axis=0)
    return K, E, drop - np.average(drop, weights=area)


def upper_loss(upper, K, speed):
    """Evaluate K dot S^{-1} K without the generator contribution."""
    b = upper["field"] / np.linalg.norm(upper["field"], axis=0)
    C = abs(b[0])
    across = np.sum(rotate(b[1:]) * K, axis=0)
    return MU0 * speed * (C * np.sum(K**2, axis=0) + across**2 / C)


def footprint_labels(field, grid, radius, inner):
    """Signed latitude and longitude at R_I of a gap point."""
    if getattr(field, "traced", False):
        return field._labels(grid.theta, grid.phi, radius)
    theta = np.deg2rad(grid.theta)
    latitude = np.rad2deg(np.arccos(np.sin(theta) * np.sqrt(inner / radius)))
    return np.where(theta > np.pi / 2, -latitude, latitude), np.asarray(grid.phi)


def shell(system, field, inner, outer, radius):
    """Sample the same currents and line measures used in H."""
    attrs, items = system["attrs"], system["items"]
    caps = G.gap_cap_footprints(
        field,
        items,
        inner,
        outer,
        attrs["shell_cap_rows"],
        attrs["shell_longitudes"],
        flux_weighted_sheets=system["magnetic"]["flux_weighted_sheets"] and field.kind == "igrf",
    )
    return G.gap_shell_quadrature(
        field, items, inner, outer, radius, caps, attrs["shell_closed_rows"]
    )


def shell_potential(system, inner, outer, radius, grid, latitude, longitude, fac):
    """Return chi and its rate, including the two singular sheets."""
    field, reference = system["field"], system["reference"]
    parts, sheets = shell(system, field, inner, outer, radius)
    edge = separatrix_magnetic_latitude(field, inner, outer)
    cap = abs(latitude) > edge
    indices = np.where(latitude > 0, np.where(cap, 3, 2), np.where(cap, 0, 1))
    if reference is None:
        x = np.cos(np.deg2rad(grid.theta))
        tau = np.where(cap, crossing_cosine(latitude, edge), abs(x))
        chi = V._line_potential(parts, sheets, radius, indices, tau, x, longitude)
    else:
        ref = shell(system, reference, inner, outer, radius)
        apex = separatrix_magnetic_latitude(field, inner, radius)
        tau = crossing_cosine(latitude, np.where(cap, edge, apex))
        chi = V._traced_potential(
            parts, sheets, reference, ref, radius, grid, indices, tau, longitude
        )
    return chi @ fac


def poloidal_field(system, basis, inner, outer, radius, x, incident):
    """P and d(r P)/dr from the volume, two sheets and incident field.

    Columns are the field and its rate. Contract the physical sources
    before radial integration to bound memory on larger bases.
    """
    magnetic = system["magnetic"]
    n = np.asarray(basis.n)[:, None]
    count = len(system["items"])
    sources = dict(
        radial_rule=magnetic["radial_rule"],
        degree=n[:, 0],
        sources=np.einsum("rik,it->rtk", magnetic["sources"], x[:count]),
        P_upper_sheet=x[:count].T @ magnetic["P_upper_sheet"],
    )
    P, L = V._poloidal_scalar(sources, [radius], outer, with_slope=True)
    eq = MU0 * inner / (2 * n + 1) * (inner / radius) ** (n + 1) * x[count:]
    ext = radius / (n * (n + 1)) * (radius / outer) ** (n - 1) * incident
    return P[0].T + eq + ext, L[0].T - n * eq + (n + 1) * ext


def induction_voltage(snapshot, latitude, longitude, node_count, end=None):
    """Integrate dA/dt from a footprint along its field line."""
    run = snapshot.run
    s = run.system
    attrs = s["attrs"]
    circuit, incident = V.gap_line_integrals(
        s["field"],
        s["items"],
        run.RI,
        run.RM,
        run.basis,
        np.column_stack((latitude, longitude)),
        s["magnetic"],
        node_count=node_count,
        cap_count=attrs["shell_cap_rows"],
        closed_count=attrs["shell_closed_rows"],
        longitude_count=attrs["shell_longitudes"],
        end_radius=end,
        reference_field=s["reference"],
    )
    return circuit @ snapshot.amplitudes[:, 1] + incident @ snapshot.incident[:, 1]


def boundary_voltage(snapshot, latitude, longitude, edge, *, upper=False):
    """Sample shell voltage at the lower footprint labels."""
    run = snapshot.run
    coefficients = snapshot._outer_phi if upper else snapshot._inner_phi
    if run.potential_degree is not None:
        # The reference dipole and the traced field share tau on a cap
        # and sin(latitude)/sin(edge) in the closed belt.
        rim = np.sqrt(1 - run.RI / run.RM)
        if upper:
            x = np.sign(latitude) * crossing_cosine(latitude, edge)
            rim = 0.0
        else:
            x = np.sin(np.deg2rad(latitude)) * rim / np.sin(np.deg2rad(edge))
            cap = abs(latitude) > edge
            tau = crossing_cosine(latitude[cap], edge)
            x[cap] = np.sign(latitude[cap]) * np.sqrt(rim**2 + (1 - rim**2) * tau**2)
        return voltage_at_points(x, np.deg2rad(longitude), rim, run.potential_degree, coefficients)

    field = run.system["field"]
    if not upper:
        grid, _ = G._shell_crossings(field, latitude, longitude, run.RI)
    elif getattr(field, "traced", False):
        origin, _ = G._shell_crossings(field, latitude, longitude, run.RI)
        apex = apex_radius(field, latitude, run.RI)
        grid = G._traced_crossings(field, origin, run.RI, run.RM, apex)
    else:
        lat = np.sign(latitude) * np.rad2deg(np.arcsin(crossing_cosine(latitude, edge)))
        grid, _ = G._shell_crossings(field, lat, longitude, run.RM)
    return np.asarray(run.basis.scalar_evaluation_array(grid, persist=False)) @ coefficients


def potential(snapshot, radius, latitude, longitude, edge, node_count):
    """Integrate ideality from the lower shell in the Mie gauge.

    Use just one anchor for each connected field line. On a closed
    line continue through its apex from the southern footprint.
    """
    north_closed = (latitude > 0) & (latitude < edge)
    anchor = np.where(north_closed, -latitude, latitude)
    Phi = boundary_voltage(snapshot, anchor, longitude, edge)
    drop = induction_voltage(snapshot, latitude, longitude, node_count, radius)
    if np.any(north_closed):
        m = north_closed
        # Traverse S to N, then N back up to the requested point.
        drop[m] += induction_voltage(snapshot, anchor[m], longitude[m], node_count)
    return Phi - drop


def angular_stencil(grid, radius, step):
    """Centre and two pairs of neighbours, all on one sphere."""
    theta, phi = np.asarray(grid.theta), np.asarray(grid.phi)
    dt = np.rad2deg(step / radius)
    if np.any((theta <= dt) | (theta >= 180 - dt)) or not np.all(np.isfinite([theta, phi])):
        raise ValueError("Choose finite coordinates and a stencil away from the poles.")
    dp = dt / np.sin(np.deg2rad(theta))
    return SphericalGrid(
        theta=np.r_[theta, theta + dt, theta - dt, theta, theta],
        phi=np.r_[phi, phi, phi, phi + dp, phi - dp] % 360,
    )


def volume_fields(snapshot, radius, grid, step, node_count, electric):
    """Evaluate B = curl A, j = alpha B0 and E = -grad Phi - dA/dt."""
    run = snapshot.run
    s, basis, inner, outer = run.system, run.basis, run.RI, run.RM
    if not 0 < step < min(radius - inner, outer - radius):
        raise ValueError("Keep the radial stencil strictly inside the gap.")
    field, items = s["field"], s["items"]
    edge = separatrix_magnetic_latitude(field, inner, outer)
    neighbours = angular_stencil(grid, radius, step)
    latitude, longitude = footprint_labels(field, neighbours, radius, inner)
    above = footprint_labels(field, grid, radius + step, inner)
    below = footprint_labels(field, grid, radius - step, inner)
    distance = abs(np.r_[latitude, above[0], below[0]]).reshape(7, -1) - edge
    if np.any((distance.min(axis=0) <= 0) & (distance.max(axis=0) >= 0)):
        raise ValueError("Stencil crosses a separatrix. Probe each side separately.")
    count = grid.size
    fac = snapshot.amplitudes[: len(items)]
    B0 = np.asarray(field.evaluate(grid, radius))
    alpha = fac_label_matrix(items, latitude[:count], longitude[:count], edge) @ fac[:, 0]
    j = alpha * B0
    chi = shell_potential(s, inner, outer, radius, neighbours, latitude, longitude, fac).reshape(
        5, count, 2
    )
    grad_chi = (chi[[1, 3]] - chi[[2, 4]]) * radius / (2 * step)
    P, L = poloidal_field(s, basis, inner, outer, radius, snapshot.amplitudes, snapshot.incident)
    n = np.asarray(basis.n)
    B = np.empty((3, count, 2))
    A = np.empty_like(B)
    A[0] = MU0 * radius**2 * chi[0]
    for rows, Y, grad in harmonics(basis, grid):
        A[1:, rows] = -rotate(grad @ P)
        B[0, rows] = Y @ ((n * (n + 1) / radius)[:, None] * P)
        B[1:, rows] = grad @ L / radius - MU0 * radius * rotate(grad_chi[:, rows])
    result = dict(
        B0=(B0, "T"),
        region=(np.where(distance[0] > 0, np.sign(latitude[:count]), 0).astype(int), "1"),
        j=(j, "A m-2"),
        B=(B[:, :, 0], "T"),
        dB_dt=(B[:, :, 1], "T s-1"),
        A=(A[:, :, 0], "T m"),
        dA_dt=(A[:, :, 1], "V m-1"),
    )
    if not electric:
        return result
    Phi = potential(snapshot, radius, latitude, longitude, edge, node_count).reshape(5, count)
    up = potential(snapshot, radius + step, *above, edge, node_count)
    down = potential(snapshot, radius - step, *below, edge, node_count)
    grad = np.stack((up - down, Phi[1] - Phi[2], Phi[3] - Phi[4])) / (2 * step)
    E = -A[:, :, 1] - grad
    result.update(
        Phi=(Phi[0], "V"),
        E=(E, "V m-1"),
        parallel_E=(np.sum(E * B0, axis=0) / np.linalg.norm(B0, axis=0), "V m-1"),
        current_work=(np.sum(j * E, axis=0), "W m-3"),
    )
    return result


def line_balance(snapshot, latitude, longitude, node_count):
    """Compare boundary potentials with the line voltage."""
    run = snapshot.run
    field, inner, outer = run.system["field"], run.RI, run.RM
    edge = separatrix_magnetic_latitude(field, inner, outer)
    if not np.all(np.isfinite([latitude, longitude])) or np.any(
        (abs(latitude) >= 90) | (abs(latitude) == 0) | (abs(abs(latitude) - edge) < 1e-10)
    ):
        raise ValueError("Use regular footprint labels away from grazing, equator and poles.")
    cap = abs(latitude) > edge
    start = np.where(cap, latitude, -abs(latitude))
    Phi_a = boundary_voltage(snapshot, start, longitude, edge)
    Phi_b = np.empty_like(Phi_a)
    if np.any(~cap):
        Phi_b[~cap] = boundary_voltage(snapshot, -start[~cap], longitude[~cap], edge)
    if np.any(cap):
        Phi_b[cap] = boundary_voltage(snapshot, start[cap], longitude[cap], edge, upper=True)
    voltage = induction_voltage(snapshot, start, longitude, node_count)
    return cap, Phi_b - Phi_a, voltage


def crossing_tangent(grid, radius, columns):
    """Differentiate the crossing curve in metres per label radian."""
    position = G._shell_vectors(grid)
    p = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    south = np.cross(east, position)
    modes = np.fft.fftfreq(columns, 1 / columns)
    spectrum = np.fft.fft(position.reshape(-1, columns, 3), axis=1)
    direction = np.fft.ifft(spectrum * (1j * modes[:, None]), axis=1).real.reshape(-1, 3)
    return radius * np.stack([np.sum(direction * v, axis=1) for v in (south, east)])


def separatrix(snapshot, radius):
    """Return the line measure, the oblique sheet and its Ampere jump.

    Orient the normal into the cap and the current outwards on
    both legs. The curve tangent is per radian of label longitude.
    """
    run = snapshot.run
    s = run.system
    field = s["field"]
    lower, upper = radius == run.RI, radius == run.RM
    fac = snapshot.amplitudes[: len(s["items"])]
    if lower or upper:
        surface = s["currents" if lower else "upper"]
    else:
        _, sheets = shell(s, field, run.RI, run.RM, radius)
        surface = G.sheet_measures(sheets)
    grid = surface["sheet_grid"]
    columns = grid.size // 2
    line = surface["sheet_current"].T @ fac
    B0 = np.asarray(field.evaluate(grid, radius))
    side = np.repeat([-1, 1], columns)
    if field.kind == "dipole":
        # This also covers a zonal calculation with just two samples.
        tangent = np.stack((np.zeros(grid.size), radius * np.sin(np.deg2rad(grid.theta))))
    else:
        tangent = crossing_tangent(grid, radius, columns)
    u = -side * B0 / np.linalg.norm(B0, axis=0)
    curve = np.vstack((np.zeros(grid.size), tangent))
    normal = -side * np.cross(curve.T, u.T).T
    width = np.linalg.norm(normal, axis=0)
    normal /= width
    K = u * (line[:, 0] / width)
    jump = MU0 * np.cross(K.T, normal.T).T
    values = dict(
        leg=(side, "1"),
        B0=(B0, "T"),
        normal=(normal, "1"),
        longitude=(np.tile(np.arange(columns) * 360.0 / columns, 2), "degree"),
        tangent=(tangent, "m rad-1"),
        line_current=(line[:, 0], "A rad-1"),
        line_rate=(line[:, 1], "A rad-1 s-1"),
        K=(K, "A m-1"),
        B_jump=(jump, "T"),
    )
    return grid, values


def rim_values(samples, rows, columns, *, width=6):
    """Extrapolate separately on the native Gauss intervals.

    Each array starts with the nearest ring. A local polynomial
    avoids mixing branches or extrapolating across distant knots.
    """
    nodes = np.polynomial.legendre.leggauss(rows)[0][:width] + 1
    fit = np.polynomial.legendre.legvander(2 * nodes / nodes[-1] - 1, min(width - 2, 5))
    weights = (-1.0) ** np.arange(fit.shape[1]) @ np.linalg.pinv(fit)
    return np.einsum("i,cip->cp", weights, samples.reshape(len(samples), -1, columns)[:, :width])
