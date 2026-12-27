"""Optional adiabatic interchange and sound at a closed-line apex.

Use q = sqrt(1-RI/L)/sqrt(1-RI/RM), phi in radians and actual
positive flux F per dq dphi. Both outward currents flow toward
the apex. Their sum is the jump delivered to the plasma there.
The whole-line gas approximation assumes a flux-preserving label
displacement. It omits the compressional fast mode's gas energy.
"""

import numpy as np
from scipy.linalg import solve_banded

from experiments.gap_native.boris_igrf import RE, _label_gradient
from experiments.gap_native.lower_density import mass_density, tie_density
from experiments.gap_native.lower_lines import geographic_angles
from experiments.gap_native.mage_lateral import GAMMA
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction


def _leg(chart, side, q, slope, cells):
    """Geometric shifts on a mesh clustered at the ionosphere.

    Travel from north to south with the apex in the middle.
    Each leg is evaluated from its own footprint to the apex.
    Include midpoints for volume integration and local mass.
    """
    ri = chart["ri"]
    columns = len(chart["phi"])
    tau = q * slope
    L = ri / (1 - tau**2)
    f = np.linspace(0, 1, cells + 1) ** 2
    fraction = 1 - np.interp(np.arange(2 * cells + 1) / 2, np.arange(cells + 1), f)
    angle = np.arcsin(tau)[:, None] * fraction
    radius = L[:, None] * np.cos(angle) ** 2
    r = radius / ri
    e, er, ea, ep = [
        v.reshape(2 * cells + 1, -1, 3).swapaxes(0, 1)
        for v in _direction(chart, side, r.T.reshape(-1, columns), angle.T.reshape(-1, columns))
    ]
    radial = e + r[..., None] * er
    tangent = radius[..., None] * (ea - 2 * np.tan(angle)[..., None] * radial)
    length = np.linalg.norm(tangent, axis=-1)
    t = -side * tangent / length[..., None]
    dr = radius * (2 * tau * slope / (1 - tau**2))[:, None]
    dq = (
        dr[..., None] * radial
        + tangent * (slope / np.sqrt(1 - tau**2))[:, None, None] * fraction[None, :, None]
    )
    dp = radius[..., None] * ep
    shift = np.stack(((t * dq).sum(-1), (t * dp).sum(-1)), axis=-1)
    theta, phi = geographic_angles(e)
    B = np.linalg.norm(chart["field"].field_components(radius, theta, phi), axis=0)
    flux = B[:, -1] * np.abs(np.sum(np.cross(dq[:, -1], dp[:, -1]) * t[:, -1], axis=1))
    dl = length / B
    volume = (
        (dl[:, :-2:2] + 4 * dl[:, 1::2] + dl[:, 2::2]) * (angle[:, :-2:2] - angle[:, 2::2]) / 6
    )
    return dict(
        flux=flux,
        volume=volume,
        shift=shift[:, ::2],
        B=B[:, ::2],
        B_mid=B[:, 1::2],
        r=radius[:, 1::2] / RE,
        theta=theta[:, 1::2],
        phi=phi[:, 1::2],
    )


def prepare_apex(chart, rows, rm, snapshot, pressure_pa, *, cells=32, case="day", scale_m=140e3):
    """Compute one acoustic line per closed ray on the CPU.

    Supply rm in metres and uniform equilibrium pressure in Pa.
    A TIE snapshot supplies the mass at each geographic midpoint.
    With snapshot=None use the analytic day or night control.
    The order is Gauss row then apex longitude, without weights.
    """
    ri = chart["ri"]
    if chart["r0"] != 1 or not (ri < rm and np.isfinite(rm)) or rows < 2 or cells < 2:
        raise ValueError("Require whole legs, RM > RI and at least two rows and cells.")
    if not (np.ndim(pressure_pa) == 0 and np.isfinite(pressure_pa) and pressure_pa > 0):
        raise ValueError("Specify positive pressure in Pa.")
    columns = len(chart["phi"])
    nodes, weights = _unit_gauss(rows)
    q = np.repeat(nodes, columns)
    slope = np.sqrt(1 - ri / rm)
    north, south = [_leg(chart, side, q, slope, cells) for side in (1, -1)]

    def join(key, *, nodal=False):
        tail = south[key][:, ::-1]
        return np.concatenate((north[key], tail[:, int(nodal) :]), axis=1)

    B = join("B", nodal=True)
    volumes = join("volume")
    V = volumes.sum(axis=1)
    dz = volumes / V[:, None]
    z = np.column_stack((np.zeros_like(V), dz.cumsum(axis=1)))
    z[:, -1] = 1

    # V vanishes linearly at the fold. Differentiate the regular
    # remainder, then restore the singular logarithmic derivative.
    # _label_gradient differentiates with respect to nodes squared.
    values = np.column_stack((np.log(V / q), z))
    gradient = _label_gradient(values, nodes, weights, columns)
    gradient[:, :, 0] *= 2 * q[:, None]
    dlogV = gradient[:, 0]
    dlogV[:, 0] += 1 / q
    b = join("shift", nodal=True) / (B * V[:, None])[..., None] - gradient[:, 1:]

    r = join("r")
    L = ri / (RE * (1 - (q * slope) ** 2))
    if snapshot is None:
        rho = mass_density(L[:, None], r, case=case, short=True)
    else:
        rho = tie_density(
            snapshot, join("theta"), join("phi"), r, L=L, short=True, scale_m=scale_m
        )
    bulk = GAMMA * pressure_pa
    delay = join("B_mid") * volumes * np.sqrt(rho / bulk)
    spring = (bulk * V)[:, None, None] * dlogV[:, :, None] * dlogV[:, None, :]
    return dict(
        flux=north["flux"], stiffness=spring, delay=delay, scale=bulk * V[:, None] / dz, b=b
    )


def _parallel(model, s):
    """Eliminate fixed-end longitudinal shifts using exact cells.

    For label velocity u and relative shift rate v, the inertial
    coordinate is w = v + b u. Piecewise linear b leaves w with
    the homogeneous acoustic equation in each constant cell.
    Q maps endpoint velocities to forces. Subtract its massless
    spring Q0 in all blocks testing or forcing b u.
    """
    b = model["b"]
    x = s * model["delay"]
    k = model["scale"] / s
    common = 2 * x / (-np.expm1(-2 * x))
    diag = common - x
    off = -common * np.exp(-x)
    delta, cross = diag - 1, off + 1
    small = np.abs(x) < 0.01
    x2 = x[small] ** 2
    delta[small] = x2 * (1 / 3 + x2 * (-1 / 45 + x2 * 2 / 945))
    cross[small] = x2 * (1 / 6 + x2 * (-7 / 360 + x2 * 31 / 15120))
    delta, cross = (k * delta)[..., None], (k * cross)[..., None]
    drive = np.zeros_like(b, dtype=complex)
    drive[:, :-1] = delta * b[:, :-1] + cross * b[:, 1:]
    drive[:, 1:] += delta * b[:, 1:] + cross * b[:, :-1]

    # Combine independent tridiagonals with zero couplings
    # between rays. Both endpoint shifts are fixed to zero.
    diag *= k
    off *= k
    rhs = drive[:, 1:-1]
    bands = np.zeros((3, *rhs.shape[:2]), complex)
    bands[1] = diag[:, 1:] + diag[:, :-1]
    bands[0, :, 1:] = bands[2, :, :-1] = off[:, 1:-1]
    shift = solve_banded((1, 1), bands.reshape(3, -1), rhs.reshape(-1, 2), check_finite=False)
    return b.swapaxes(-1, -2) @ drive - rhs.swapaxes(-1, -2) @ shift.reshape(rhs.shape)


def apex_admittance(model, s):
    """Return J = I_N + I_S per apex voltage derivative in siemens.

    Use a Laplace frequency s in 1/s with positive real part.
    The interchange velocity is (-V_phi,V_q)/F. One power weight
    of F and two velocity factors leave one inverse flux.
    Keep this admittance in the mixed system. Inverting it would
    fail for a dipole, where one polarization is exactly unloaded.
    """
    if np.ndim(s) != 0 or not np.isfinite(s) or np.real(s) <= 0:
        raise ValueError("Use a positive real part of the Laplace frequency.")
    Z = model["stiffness"] / s + _parallel(model, s)
    rotate = np.array([[0, -1], [1, 0]])
    return (rotate.T @ Z @ rotate) / model["flux"][:, None, None]
