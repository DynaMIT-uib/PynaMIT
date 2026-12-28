"""One compressional characteristic on the coupled inductive model.

Exchange the axial dipole term of the outer vacuum energy for its
incoming wave condition. Supply the axis in geographic Cartesian
coordinates. Return the fields per 1 nT of incident compression.
"""

import numpy as np
from kompe.constants import MU0
from scipy.linalg import orth

from .global_induction import condense, diagnose, recover
from .sc_earth import RI, SPHERE, reflection

NORM = 4 * np.pi / 3
INCIDENT = 1e-9


def traces(space, axis, degree):
    """Potential traces on both complete spheres, in amperes."""
    axis = np.asarray(axis, float)
    n = np.asarray(space["interior_basis"].n)
    if "arc_top" not in space or "outer_trace" not in space:
        raise ValueError("Use a matched enclosing sphere and cap traces.")
    if axis.shape != (3,) or not np.isclose(axis @ axis, 1, rtol=1e-10):
        raise ValueError("Supply a geographic unit vector.")
    if not isinstance(degree, int) or not 1 <= degree <= max(n):
        raise ValueError("Resolve the Earth degree in the vacuum projection.")
    # Real Schmidt order within degree one is z, x, y.
    row = axis[[2, 0, 1]] @ space["outer_projection"][n == 1]
    stream = space["stream_projection"]
    top = np.r_[row @ space["outer_trace"], np.zeros(stream.shape[1])]
    keep = n <= degree
    bottom = np.c_[space["projection"][keep] @ space["low"], stream[keep]]
    return top, bottom, n[keep]


def earth_factor(s, n, profile):
    """Ratio of loaded to regular normal magnetic flux at fixed Ht."""
    if profile is None:
        return np.ones_like(n, float)
    g = reflection(s, max(n), profile)[0]
    q = g[n - 1] * (SPHERE / RI) ** (2 * n + 1)
    return (n + 1) * (1 - q) / (n + 1 + n * q)


def static_return(s, radius, speed, *, earth=0.0, conductance=0.0):
    """Exact stiff dipole with a uniform isotropic sheet.

    Earth is minus induced over applied Br at SPHERE. The region
    from the ionosphere to radius is source free in this control.
    """
    s = np.asarray(s)
    if (
        not np.isfinite([radius, speed, conductance]).all()
        or radius < RI
        or speed <= 0
        or conductance < 0
        or not np.isfinite(s).all()
        or np.any(s.real <= 0)
        or not np.isfinite(earth).all()
        or np.any(np.abs(earth) > 1)
    ):
        raise ValueError("Check the passive load, outer radius, speed and Re(s).")
    q = np.asarray(earth) * (SPHERE / RI) ** 3
    # Carry the logarithmic derivative through the sheet and then
    # propagate the regular/irregular ratio by the dipole power law.
    y = (2 + q) / (1 - q) + MU0 * RI * conductance * s
    g = (y - 2) / (y + 1) * (RI / radius) ** 3
    length = radius * (1 - g) / (2 + g)
    return (speed - s * length) / (speed + s * length)


def _rotations(leg, u):
    """Include the complete circulation around each apex ring.

    Each longitude-independent azimuthal current annihilates all
    single-valued potential gradients. The smooth basis already
    contains some of these loops. Take their union in the power
    metric and remove dependencies before using the shear port.
    """
    q, w = leg["q"], leg["w"]
    if not np.all(w > 0):
        raise ValueError("Assemble the integration grid without probes.")
    rings = q[:, None] == np.unique(q)
    root = np.linalg.cholesky(leg["terminal"])
    weight = np.sqrt(w)[:, None, None]
    j = (weight * root[:, 1, :, None] * rings[:, None, :]).reshape(2 * len(q), -1)
    j /= np.linalg.norm(j, axis=0)
    v = (weight * u).reshape(2 * len(q), -1)
    frame = orth(np.column_stack([j, v]))
    return frame.reshape(len(q), 2, -1) / weight


def boundary(model, s, speed, axis, *, profile=None, degree=1, delay=None):
    """Reflect a unit incoming dipole. Return fields and work fractions.

    Use the matched flux and sheet spaces with no independent drive.
    Retain shear escape or a specified shear delay in seconds. Suppress
    the separate planar fast jump on resolved rotational channels.
    The scalar speed at the enclosing sphere is in m/s.
    """
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Use a positive finite characteristic speed.")
    legs = model["legs"]
    if "fast" not in model or "stream_projection" not in model["space"]:
        raise ValueError("Use matched flux, sheet and fast modes.")
    if any(np.any(leg["f"]) or "reference" in leg for leg in legs) or np.any(model["f"]):
        raise ValueError("Assemble without wind, incoming voltage or reference fields.")
    if delay is None:
        delay = np.full_like(legs[2]["q"], np.inf)
    channels = [
        (_rotations(leg, u), None) for leg, (u, _) in zip(legs[2:], model["fast"], strict=True)
    ]
    model = dict(model, fast=channels)
    space = model["space"]
    a = space["arc_top"]
    top, bottom, n = traces(space, axis, degree)
    M, rhs, *maps = condense(model, s, return_time=delay)
    h = MU0 * RI * n * (4 * np.pi / (2 * n + 1))
    y = earth_factor(s, n, profile)
    if profile is not None:
        M += bottom.T @ ((s * h * (y - 1))[:, None] * bottom)
    # Replace s times the exterior dipole inductance by wave work.
    outer = 2 * MU0 * a * NORM
    M += outer * (speed / a - s) * np.outer(top, top)
    rhs -= 4 * a * NORM * speed * INCIDENT * top
    state = recover(M, rhs, *maps)
    p, q = top @ state["z"], bottom @ state["z"]
    reflected = -MU0 * p / (a * INCIDENT) - 1

    # Audit the uncondensed currents against incident minus outgoing
    # work. The original div and error assume both vacuum conditions.
    diag = diagnose(model, state, s)
    power = 2 * NORM * a**2 * speed * INCIDENT**2 / MU0
    other = diag["magnetic"] - outer * abs(p) ** 2 - h @ abs(q) ** 2
    work = dict(
        sheet=diag["joule"] / power,
        shear=diag["open"] / power,
        lower=(s * (h * y) @ abs(q) ** 2).real / power,
        storage=(s.real * (other + diag["kinetic"]) + diag["gas"]) / power,
    )
    work["residual"] = 1 - abs(reflected) ** 2 - sum(work.values())
    return reflected, work, state
