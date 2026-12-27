"""Test Faraday's law with independently integrated line voltages.

A line contributes its voltage times the current carried by the
corresponding flux tube. Equivalent sheet currents have no line
measure. Their response does contribute to the vector potential.
"""

import numpy as np

from experiments.gap_native import operators as O
from experiments.gap_native.traced_verification import _drive
from pynamit.simulation.electrodynamics import gap_inductance as G


def footprint_rule(field, items, inner, outer, cap_count, closed_count, longitudes):
    """Return oriented lines and signed test currents in amperes.

    Order the two rim limits and each pair of cap rows north then
    south. Both legs point outwards. Count a closed line only once,
    from south to north, using minus its northern radial current.
    Longitudes and footprint latitudes are in degrees.
    """
    caps = G.gap_cap_footprints(field, items, inner, outer, cap_count, longitudes)
    rule, rim = caps["rule"], caps["separatrix_latitude"]
    longitude = rule["longitude"]
    parts, sheets = G.gap_shell_quadrature(field, items, inner, outer, inner, caps, closed_count)
    rim_current = np.hstack([s["current"] * s["line_weight"] for s in reversed(sheets)])
    cap_north, cap_south = parts[3], parts[0]
    north = cap_north["jr"] * cap_north["solid_angle"]
    south = cap_south["jr"] * cap_south["solid_angle"]
    cap = np.stack((north, south[:, ::-1]), axis=2)
    closed = -parts[2]["jr"] * parts[2]["solid_angle"]
    current = np.hstack(
        (
            rim_current,
            inner**2 * cap.reshape(len(items), -1),
            inner**2 * closed.reshape(len(items), -1),
        )
    )
    # At the inner sphere the closed rule is Gauss in sin(latitude).
    x = np.polynomial.legendre.leggauss(closed_count)[0]
    closed_latitude = np.rad2deg(np.arcsin(0.5 * (1 + x) * G.crossing_cosine(rim, 0.0)))
    cap_latitude = np.outer(rule["latitude"], [1.0, -1.0]).ravel()
    signed_tau = np.outer(rule["tau"], [1.0, -1.0]).ravel()
    latitude = np.r_[rim, -rim, cap_latitude, closed_latitude]
    tau = np.r_[0.0, 0.0, signed_tau, np.zeros(closed_count)]
    regions = ["sheet"] * 2 + ["cap"] * (2 * cap_count) + ["closed"] * closed_count
    return {
        "lines": np.column_stack(
            (np.repeat(latitude, longitudes), np.tile(longitude, latitude.size))
        ),
        "tau": np.repeat(tau, longitudes),
        "region": np.repeat(regions, longitudes),
        "current": current,
    }


def weak_faraday(rule, circuits, external, items, basis, inductance, upper, Q):
    """Project V5 residuals for a unit jump and a 1 kV switch.

    Use gap_line_integrals on rule["lines"] for circuits and external.
    The voltage residual is evaluated before projection, independently
    of the H and F used to solve the circuit problem. Measure the work
    error in the dual of the H norm, divided by the H norm of the
    response. This tests every free linear combination, including
    nearly cancelling cap and sheet currents, in its physical units.
    """
    de = np.zeros(basis.n.size)
    de[np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]] = 1.0
    jump = inductance["F"] @ de
    step = O.gap_upper_potential_forcing(
        upper,
        _drive(upper["branch"] * upper["tau"], upper["longitude"]),
        np.zeros_like(upper["sheet_longitude"]),
        equivalent_count=inductance["equivalent_index"].size,
    )
    forcing = np.column_stack((jump, -step))
    H = Q.T @ inductance["H"] @ Q
    scale = np.sqrt(np.diag(H))
    R = np.linalg.cholesky(H / np.outer(scale, scale))
    # Columns of Z have unit energy and are mutually orthogonal.
    Z = np.linalg.solve(R, Q.T / scale[:, None]).T
    amplitude = -Z.T @ forcing
    y = Z @ amplitude
    work = Z[: len(items)].T @ rule["current"]
    incident = np.column_stack(
        (external @ de, _drive(rule["tau"], np.deg2rad(rule["lines"][:, 1])))
    )
    induced = circuits @ y
    residual = induced + incident
    upper_lines = rule["region"] != "closed"
    voltage = np.max(np.abs(incident[upper_lines]), axis=0)
    energy = np.linalg.norm(amplitude, axis=0)
    # Only the FAC rows enter this test of H and F.
    expected = Z[: len(items)].T @ forcing[: len(items)]
    errors = {
        "weak": work @ residual,
        "induced": work @ induced + expected,
        "imposed": work @ incident - expected,
    }
    result = {
        "free FAC tests": int(Q.shape[1] - inductance["equivalent_index"].size),
        "line count": int(residual.shape[0]),
    }
    for j, name in enumerate(("jump", "switch")):
        report = {key: float(np.linalg.norm(v[:, j]) / energy[j]) for key, v in errors.items()}
        report["relative to imposed FAC work"] = float(
            np.linalg.norm(errors["weak"][:, j]) / np.linalg.norm(expected[:, j])
        )
        for region in ("closed", "cap", "sheet"):
            select = rule["region"] == region
            local = residual[select, j] / voltage[j]
            report[region] = {
                "max": float(np.max(np.abs(local))),
                "rms": float(np.sqrt(np.mean(local**2))),
            }
        # Closed and upper-connected tests form independent
        # subspaces. Combine both caps and sheets before testing
        # the shared gauge. These contributions need not be
        # orthogonal in the energy norm.
        for label, mask in (("closed work", ~upper_lines), ("upper work", upper_lines)):
            report[label] = float(np.linalg.norm(work[:, mask] @ residual[mask, j]) / energy[j])
        result[name] = report
    return result


def uniform_upper_voltages(field, inner, outer, lines, nodes):
    """Integrate the incident A of a unit model-x field on cap legs.

    A = (xhat cross r)/2 in T m. This checks the imposed work alone,
    independently of harmonic synthesis, current responses and
    shell Green functions. Include both one-sided sheet limits.
    """
    from kompe import SphericalGrid

    latitude, longitude = lines.T
    rim = G.separatrix_magnetic_latitude(field, inner, outer)
    if np.any(np.abs(latitude) < rim):
        raise ValueError("Use outward upper-connected legs only.")
    feet, _ = G._shell_crossings(field, latitude, longitude, inner)
    points, weights = np.polynomial.legendre.leggauss(nodes)
    voltage = np.zeros(len(lines))
    for label in np.unique(np.abs(latitude)):
        indices = np.flatnonzero(np.abs(latitude) == label)
        start = SphericalGrid(theta=feet.theta[indices], phi=feet.phi[indices])
        apex = outer if label == rim else float(G.apex_radius(field, label, inner))
        top = np.sqrt((apex - outer) / (apex - inner))
        z = top + (1.0 - top) * (points + 1) / 2
        r = inner + (apex - inner) * (1.0 - z**2)
        dr = weights * (1.0 - top) * (apex - inner) * z
        for radius, delta in zip(r, dr, strict=True):
            grid = G._traced_crossings(field, start, inner, radius, np.full(indices.size, apex))
            br, south, east = np.asarray(field.evaluate(grid, radius))
            theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
            dot = -south * np.sin(phi) - east * np.cos(theta) * np.cos(phi)
            voltage[indices] += 0.5 * radius * delta * dot / br
    return voltage
