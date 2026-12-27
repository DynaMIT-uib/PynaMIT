"""Transport a forced boundary through a radial cold plasma.

Assume a radial field proportional to 1/r², density proportional
to 1/r⁴, constant wave speed v and zero initial perturbations.
Use (grad_Ω Y, rhat × grad_Ω Y) for the shear and fast components
of U = r E_t in V and I = -r rhat × b / μ₀ in A. The same ordering
is used in radial_cold_plasma_admittance.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import get_array_module


def _decaying_modes(degree, x, radius_ratio):
    """Evaluate fast load and outgoing radial amplitude ratio."""
    xp = get_array_module(degree, x)
    ell, x = xp.broadcast_arrays(xp.asarray(degree), xp.asarray(x, dtype=complex))
    if not ell.size or ell.dtype.kind not in "iu" or not bool(xp.all(ell >= 1)):
        raise ValueError("Use positive integer spherical degrees.")
    if not bool(xp.all(xp.isfinite(x) & (x.real > 0))):
        raise ValueError("Use finite s*r/v with positive real part.")

    # y_n = k_(n-1) / k_n. Propagate both ends without evaluating
    # the exponentially small k_n or differencing large admittances.
    y = xp.ones_like(x)
    gain = xp.ones_like(x)
    outer_x = x * radius_ratio
    outer_y = y
    for n in range(1, int(xp.max(ell)) + 1):
        y = xp.where(ell >= n, x / (2 * n - 1 + x * y), y)
        if radius_ratio != 1:
            outer_y = outer_x / (2 * n - 1 + outer_x * outer_y)
            gain = xp.where(ell >= n, gain * (y / outer_y), gain)
    return y, gain


def radial_fast_jump(degree, x):
    """Return the dimensionless fast current jump at x = s*r/v.

    For positive integer degree n and Re(x)>0 the outgoing load
    multiplied by μ₀ v is n/x + k_(n-1)(x)/k_n(x). The potential
    exterior supplies n/x. Only the ratio is required at the port.
    Degree and x broadcast over arbitrary mode and frequency axes.
    """
    return _decaying_modes(degree, x, 1)[0]


def radial_exterior_transfer(degree, radius, source_radius, alfven_speed, laplace_frequency):
    """Move the boundary inward with a fixed remote sheet current.

    Radii are in m, speed in m/s and Laplace frequency s in 1/s.
    Return the jump admittance in S and source transfer factor in
    (shear, fast) order, followed by broadcast degree/frequency axes.
    For a current sheet K in A/m at b = source_radius and an
    outgoing exterior beyond it, impose at a = radius <= b

        I(a) = [Y_potential(a) + jump] U(a) + transfer * b K,

    where Y_potential = (0, degree / (μ₀ s a)). A global magnetic
    solve already carrying Y_potential needs just the last two terms.

    With x = s r/v, U' = -μ₀ v I and U'' = (1 + L/x²) U, where
    L is 0 for shear and n(n+1) for fast. For any solution U and
    decaying solution u, u (I - Y_out U) is a constant Wronskian.
    Thus the source factor is u(b)/u(a), with u = exp(-x) for
    shear and u = x k_n(x) for fast, including the same retardation.
    """
    if not (np.isfinite(alfven_speed) and alfven_speed > 0):
        raise ValueError("Use a positive finite wave speed.")
    if not (0 < radius <= source_radius < np.inf):
        raise ValueError("Use ordered positive finite radii.")
    xp = get_array_module(degree, laplace_frequency)
    s = xp.asarray(laplace_frequency, dtype=complex)
    y, gain = _decaying_modes(degree, s * radius / alfven_speed, source_radius / radius)
    delay = xp.broadcast_to(xp.exp(-s * (source_radius - radius) / alfven_speed), y.shape)
    jump = xp.stack((xp.ones_like(y), y)) / (MU0 * alfven_speed)
    return jump, xp.stack((delay, delay * gain))
