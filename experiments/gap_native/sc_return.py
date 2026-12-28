"""Radial fast-wave controls for the 24 October 2011 compression.

For a cold, axisymmetric perturbation of a poloidal field, use a
poloidal flux function psi with E_phi proportional to -s psi / r
and tangential magnetic compression proportional to psi' / r.
Speeds are in m/s, radii in m, Laplace frequency in inverse s.
"""

import numpy as np
from scipy.constants import mu_0


def sheet_return(s, degree, speed, conductance, earth):
    """Magnetic return at the ionosphere with a passive Earth below.

    earth is minus induced over applied radial field at SPHERE.
    The scalar sheet conductance is for the azimuthal polarization.
    """
    from .sc_earth import RI, SPHERE

    s = np.atleast_1d(s)
    if (
        degree < 1
        or speed <= 0
        or conductance < 0
        or not np.all(s.real > 0)
        or not np.all(np.isfinite(s))
    ):
        raise ValueError("Require a multipole, positive speed and passive sheet.")
    q = np.asarray(earth) * (SPHERE / RI) ** (2 * degree + 1)
    y = (degree + 1 + degree * q) / ((1 - q) * RI) + mu_0 * conductance * s
    return (speed * y - s) / (speed * y + s)


def radial_return(s, radius, speed, degree, inner):
    """Return magnetic reflection and inward transmission at each node.

    Supply a positive-real-part frequency vector, ascending radii,
    frozen speeds at the nodes, and the innermost magnetic reflection
    coefficient. The input is the inward characteristic at the last
    node. Multiply it by transmission and then by reflection to obtain
    the local outward wave. Degree zero drops the angular term as a
    propagation check only.
    """
    s, radius, speed = (np.asarray(v) for v in (s, radius, speed))
    if (
        s.ndim != 1
        or not s.size
        or np.any(s.real <= 0)
        or radius.ndim != 1
        or len(radius) < 2
        or speed.shape != radius.shape
        or np.any(speed <= 0)
        or np.any(radius <= 0)
        or np.any(np.diff(radius) <= 0)
        or not all(np.isfinite(v).all() for v in (s, radius, speed, inner))
        or degree < 0
        or np.any(np.abs(inner) > 1 + 1e-12)
    ):
        raise ValueError("Check frequency, radius, speed and angular degree.")
    reflected = np.empty((len(s), len(radius)), complex)
    transfer = np.ones_like(reflected)
    reflected[:, 0] = inner
    # Propagate (psi', psi) outwards, normalized by psi' + s psi/c.
    # Remove exp(k dr) before forming the ratio to avoid overflow.
    for i, dr in enumerate(np.diff(radius)):
        r = radius[i] + dr / 2
        slowness = (1 / speed[i] + 1 / speed[i + 1]) / 2
        k = np.sqrt((s * slowness) ** 2 + degree * (degree + 1) / r**2)
        sh = -0.5 * np.expm1(-2 * k * dr)
        ch = 1 - sh
        slope = 0.5 * (1 + reflected[:, i])
        flux = 0.5 * (1 - reflected[:, i]) * speed[i] / s
        d = ch * slope + k * sh * flux
        f = (sh / k * slope + ch * flux) * (s / speed[i + 1])
        reflected[:, i + 1] = (d - f) / (d + f)
        transfer[:, i] = np.exp(-k * dr) / (d + f)
    transmission = np.cumprod(transfer[:, ::-1], axis=1)[:, ::-1] * (radius[-1] / radius)
    return reflected, transmission
