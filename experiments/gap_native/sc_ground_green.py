"""All-degree ground observations for prescribed stiff currents.

Lengths in the integration are in RI units. The source vectors are
the weighted H_p of sc_station or minus the unit normal times χ dΩ.
Only the station readout changes. The Earth response used inside
the current solve stays fixed.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI
from experiments.gap_native.sc_earth import SPHERE


def images(reflection, count=10):
    """Expand n g_n/(n+1) in inward translations of the Kelvin point.

    The weights fit the layered Earth alone, with the maximum radial
    attenuation between sheet and ground. No station data enter.
    Pass a resolved array g[frequency, degree - 1] from sc_earth.
    The log-spaced depths are numerical quadrature parameters.
    Increase count to check this approximation for a new profile.
    """
    g = np.asarray(reflection)
    if g.ndim != 2 or not 3 <= count <= g.shape[1]:
        raise ValueError("Use at least three images and one degree per image.")
    n = np.arange(1, g.shape[1] + 1)
    if not np.isfinite(g).all():
        raise ArithmeticError("Unresolved layered Earth reflection.")
    alpha = np.r_[0.0, np.geomspace(0.004, 2.0, count - 1)]
    modes = np.exp(-np.outer(n, alpha))
    w = (SPHERE / RI) ** n
    fit = np.linalg.lstsq(w[:, None] * modes, (w * n / (n + 1) * g).T, rcond=None)[0]
    return np.exp(-alpha), fit.T


def targets(points, axes, nodes):
    """Primary and Kelvin points, derivatives and potentials.

    Supply WGS84 Cartesian points in m and unit station axes with
    shapes (station, 3) and (station, component, 3). Slot zero is
    the primary. The remaining slots correspond to the supplied
    radial fractions of the Kelvin point. Output factors include
    the conversion to nT.
    """
    axes = np.asarray(axes)
    x = np.asarray(points) / RI
    radius = np.linalg.norm(x, axis=1)
    a = SPHERE / RI
    if not np.all((a < radius) & (radius < 1)):
        raise ValueError("Observe between the conducting sphere and RI.")
    nodes = np.asarray(nodes)
    if nodes.ndim != 1 or not np.all((nodes > 0) & (nodes <= 1)):
        raise ValueError("Use radial image fractions in (0, 1].")
    unit = x / radius[:, None]
    dr = np.einsum("sci,si->sc", axes, unit)
    reflected = axes - 2 * dr[..., None] * unit[:, None]
    ratio = a / radius
    scale = ratio[:, None] ** 2 * nodes
    location = np.concatenate((x[:, None], x[:, None] * scale[..., None]), axis=1)
    derivative = np.concatenate(
        (axes[:, None], (ratio[:, None] * scale)[:, :, None, None] * reflected[:, None]), axis=1
    )
    value = np.zeros(derivative.shape[:-1])
    value[:, 1:] = -(ratio / radius)[:, None, None] * dr[:, None]
    factor = -1e9 * MU0 / (4 * np.pi * RI)
    return location, factor * derivative, factor * value


def rows(target, source, h):
    """Contract one station with source dipoles, retaining image slots.

    Supply the three outputs of targets indexed at one station.
    Source shape is (samples, 3) and h is (samples, 3, channels).
    The result has axes (images including primary, component,
    channel, samples). Subtract the central potential to exclude
    degree zero before differentiating the Kelvin prefactor.
    """
    location, derivative, value = target
    y = np.asarray(source)
    delta = location[:, None] - y
    inv = 1 / np.einsum("lsi,lsi->ls", delta, delta)
    cube = inv * np.sqrt(inv)
    slope = np.einsum("lci,lsi->lcs", derivative, delta)
    kernel = (
        derivative[:, :, None]
        + (value[..., None] - 3 * slope * inv[:, None])[..., None] * delta[:, None]
    )
    kernel *= cube[:, None, :, None]
    centre = y / np.linalg.norm(y, axis=1)[:, None] ** 3
    kernel += value[:, :, None, None] * centre
    return np.einsum("lcsi,sik->lcks", kernel, h)
