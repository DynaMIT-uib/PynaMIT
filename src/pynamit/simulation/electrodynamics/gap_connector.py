"""Ideal dipole arcs between two crossings of the coupling sphere.

Each tied line carries the same current on both legs and the arc.
Faraday's law for this circuit uses the linkage of the entire path.
The sphere at r_c separates two source regions, not two independent
magnetic fields. In particular each arc links the field of the
ionospheric sheet and of the other currents, including the return
on r_c.
"""

import numpy as np
from kompe.constants import MU0
from scipy.optimize import brentq

from pynamit.simulation.electrodynamics.gap_inductance import (
    _dipole_pole,
    _magnetic_azimuth,
    _rotated_harmonic_blocks,
    _shell_crossings,
    gap_inductance,
    gap_radial_rule,
)


def dipole_arc_length(cut, tau):
    """Length above the cut in m between conjugate crossings."""
    integral = tau * np.sqrt(1 + 3 * tau**2) + np.arcsinh(np.sqrt(3) * tau) / np.sqrt(3)
    return cut * integral / (1 - tau**2)


def connector_limit(cut, tau_o, interval, speed):
    """Return the largest tied crossing cosine on a dipole.

    The apex is L = r_c / (1 - tau²). Between the two crossings
    ds = L sqrt(1 + 3 x²) dx with x the sine of magnetic latitude.
    Tie arcs shorter than one exchange interval (s), assuming a
    uniform propagation speed (m/s) over the arc. This speed sets
    only the partition, never the inductance of the retained arcs.
    """
    if not np.isfinite(interval) or interval < 0:
        raise ValueError("Supply a finite nonnegative coupling interval in s.")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Supply a finite positive arc speed in m/s.")
    if interval == 0:
        return 0.0

    def residual(tau):
        return dipole_arc_length(cut, tau) / speed - interval

    if residual(tau_o) <= 0:
        return float(tau_o)
    return brentq(residual, 0.0, tau_o, xtol=np.finfo(float).tiny)


def connector_tests(top, order):
    """Test opposing edge currents in cosine, sine order."""
    a = top["tau_tie"]
    longitude = top["sheet_longitude"]
    # When the last wave-carrying band line is tied, the cap
    # edges themselves meet the ends of the last connector.
    inner = top["edge_name"] == ("inner" if a < top["tau_o"] else "cap")
    angles = np.arange(1, order + 1)[:, None] * longitude
    tests = np.vstack((np.cos(angles), np.sin(angles)))
    tests *= inner * top["sheet_branch"] * top["sheet_weight"]

    modes = np.arange(2 * order).reshape(2, order).T.ravel()
    return tests[modes]


def connector_return(field, basis, top, order):
    """Close a passing edge current by the cut under its arc.

    An outward edge pair (+north, -south) has the return moment
    of a southward strip on r_c. Integrate W = -rhat x grad Y
    along the projected arc. Opposite edge currents and a passing
    arc then enclose only the ribbon between the arc and the cut.
    The voltage difference is constrained in this same pairing.

    Return weighted tests, cut moments and ribbon linkages. These
    apply to the magnetic adjoint only. The arc inductance and the
    voltage work on each of the two wave patches remain separate.
    """
    a = top["tau_tie"]
    if not a or not order:
        return None
    longitude = top["sheet_longitude"]
    inner = top["edge_name"] == ("inner" if a < top["tau_o"] else "cap")
    tests = connector_tests(top, order)

    # Integrate in latitude, where the meridional tangent of
    # each harmonic is regular. The north test carries +d lon.
    north = inner & (top["sheet_branch"] > 0)
    lon = np.degrees(longitude[north])
    x, w = np.polynomial.legendre.leggauss(max(12, int(max(basis.n)) + 2))
    half = np.arcsin(a)
    grid, _ = _shell_crossings(field, np.degrees(half * x[:, None]), lon, top["radius"])
    cos, sin = _magnetic_azimuth(_dipole_pole(field), grid)
    south = np.empty((grid.size, len(basis.n)))
    for rows, rotated in _rotated_harmonic_blocks(basis, grid):
        south[rows] = -cos[rows, None] * rotated[0] + sin[rows, None] * rotated[1]
    # The arc follows r/r_c = (1 - sin² latitude)/(1 - a²).
    # For regular and decaying test fields integrate the ribbon
    # by Stokes directly. Subtracting two O(a) path integrals
    # numerically would lose the O(a³) flux.
    degree = np.asarray(basis.n)
    log_r = np.log1p((a**2 - np.sin(half * x) ** 2) / (1 - a**2))
    integrand = south.reshape(len(x), len(lon), -1)
    moment = (tests[:, north] @ integrand) * (half * w[:, None, None])
    incident = np.sum(moment * np.expm1(log_r[:, None, None] * (degree + 1)), axis=0)
    interior = np.sum(moment * np.expm1(-log_r[:, None, None] * degree), axis=0)
    return {
        "tests": tests,
        "path": moment.sum(axis=0),
        "incident": incident * (top["radius"] ** 2 / (degree * (degree + 1))),
        "interior": interior,
    }


def add_connector_energy(
    magnetic,
    field,
    items,
    inner,
    cut,
    basis,
    tau_tie,
    *,
    nodes_per_piece,
    longitude_count,
    connector=None,
):
    """Add the tied arcs' linkage and traces in place at fixed r_c.

    For sources separated by a sphere r_c, the poloidal Green
    kernel r_<^l / r_>^(l+1) factors through their two traces P on
    that sphere. In the conventions of gap_inductance the mutual
    energy per harmonic is

        r_c l(l+1)(2l+1) norm P_below P_above / mu0.

    The toroidal fields occupy disjoint radial intervals. No
    rotational return is to be added at r_c for tied currents.
    P_outer remains the trace at r_c. F is for a prescribed radial
    field there, regular throughout the arcs, so the incident field
    must be continued out to the last tied apex for its arc work.
    When connector is supplied, also return the small ribbon
    rows for projection in their own circuit coordinates.
    """
    if tau_tie == 0:
        return
    apex = cut / (1 - tau_tie**2)
    if apex == cut:
        raise ValueError("The tied apex rounds onto the cut. Use zero or a larger interval.")
    degree = np.asarray(basis.n, dtype=float)
    rows, arcs = [], []
    for j, (kind, profile, order, parity) in enumerate(items):
        if kind == "tied":
            arcs.append(("closed", profile, order, parity))
        elif kind == "sheet_tied":
            arcs.append(("sheet_closed", 0, order, parity))
        else:
            continue
        rows.append(j)

    # On short arcs r_apex - r is tiny. Use the single flux panel
    # when one panel resolves the harmonic powers. Its nodes approach
    # the apex quadratically instead of quartically in panel position.
    n = int(degree.max())
    coordinate = "flux" if n * (apex - cut) <= 3 * cut else "crossing"
    radial = gap_radial_rule(cut, apex, n, nodes_per_piece=nodes_per_piece, coordinate=coordinate)
    arc = gap_inductance(
        field,
        arcs,
        cut,
        apex,
        basis,
        equivalent_degree=0,
        cap_count=3,  # No current on the exterior polar caps.
        longitude_count=longitude_count,
        radial_rule=radial,
    )
    outer = magnetic["P_outer"]
    trace = arc["P_inner"]
    weight = cut / MU0 * magnetic["norms"] * degree * (degree + 1) * (2 * degree + 1)
    if connector is not None:
        # Each nonconstant passing sheet has its own ribbon
        # column in Q. Below the cut that loop contributes only
        # the field of the arc plus its projected return strip.
        sheet = [j for j, (name, _, m, _) in enumerate(arcs) if name == "sheet_closed" and m]
        count = len(sheet)
        strip = -connector["path"][:count] * (cut / weight)
        ribbon = connector["interior"][:count] * (cut / weight)
        # Subtract the potential energy of the arc trace, using
        # the same quadrature as the volume pairing. The confined
        # part is unchanged when replacing the boundary trace by
        # its direct path integral. This matters for very thin arcs.
        confined = arc["poloidal"] - (trace * weight) @ trace.T
        trace[sheet] = ribbon - strip
        arc["poloidal"][:] = confined + (trace * weight) @ trace.T
        arc["H"][:] = arc["poloidal"] + arc["toroidal"]
    mutual = outer @ (trace * weight).T
    block = np.ix_(rows, rows)
    magnetic["toroidal"][block] += arc["toroidal"]
    for key in ("H", "poloidal"):
        magnetic[key][block] += arc[key]
        magnetic[key][:, rows] += mutual
        magnetic[key][rows, :] += mutual.T

    # Inside the cut the entire exterior contribution is a regular
    # harmonic, also for field reconstruction between R_I and r_c.
    if "P_upper_sheet" not in magnetic:
        magnetic["P_upper_sheet"] = np.zeros_like(outer[: len(items)])
    magnetic["P_upper_sheet"][rows] += trace
    outer[rows] += trace
    magnetic["P_inner"][rows] += trace * (inner / cut) ** degree
    magnetic["F"][rows] += arc["F"] * (apex / cut) ** (degree - 1)
    if connector is not None:
        # Against a complete current, the ribbon couples by the
        # trace alone below r_c and by the confined term above it.
        work = (ribbon * weight) @ outer.T
        work[:, rows] += confined[sheet] + arc["toroidal"][sheet]
        connector["work"] = work
        connector["rows"] = np.array(rows, dtype=int)[sheet]
        connector["trace"] = ribbon
