"""Smooth potential tests transported along the actual magnetic field.

Let t = 1 - RM/L on crossing rays. A C² extension by zero has the
first admissible power t³. The factor (RM/L)^(m/2) gives the polar
regularity of azimuthal order m. Use even and odd continuations
through each apex so the potential there is single valued.
"""

import numpy as np
from numpy.polynomial import legendre

from experiments.gap_native.global_fields import RI


def profiles(c, phi, modes):
    """Return f, ∂f/∂log L and ∂f/∂φ for c=sqrt(RM/L)."""
    count, order = modes
    u = c**2
    t = 1 - u
    p = legendre.legvander(2 * t - 1, count - 1)
    dp = np.zeros_like(p)
    if count > 1:
        dp = 2 * p[:, :-1] @ legendre.legder(np.eye(count))
    result = []
    for m in range(order + 1):
        sine, cosine = np.sin(m * phi), np.cos(m * phi)
        power = (t**2 * c**m)[:, None]
        value = power * t[:, None] * p
        slope = power * ((3 * u - m * t / 2)[:, None] * p + (u * t)[:, None] * dp)

        phases = [(cosine, -m * sine)]
        if m:
            phases.append((sine, m * cosine))
        for y, dy in phases:
            result.append(
                np.stack((value * y[:, None], slope * y[:, None], value * dy[:, None]), axis=1)
            )
    return np.concatenate(result, axis=2)


def label_gradients(e, er, ea, ep, axes, r, angle, side):
    """Return RI times grad(log L, φ, signed sin β) in local axes.

    β is the absolute apex angle. The chart derivatives use
    coordinates (r/RI, β, φ). Keep the odd derivative at β=0.
    """
    J = np.stack((e + r[..., None] * er, r[..., None] * ea, r[..., None] * ep), axis=-1)
    dual = axes @ np.linalg.inv(J).swapaxes(-1, -2)
    dl = dual[..., 0] / r[..., None] + 2 * np.tan(angle)[..., None] * dual[..., 1]
    return np.stack((dl, dual[..., 2], side * np.cos(angle)[..., None] * dual[..., 1]), axis=-1)


def flux_stream(leg, chart, space):
    """Return rhat × ∇Ω f on RI, including the odd factor."""
    n = len(leg["q"])
    if not leg["opened"]:
        return np.zeros((n, 2, space["low"].shape[0] - space["base"]["low"].shape[0]))
    phi = np.tile(np.radians(chart["phi"]), n // len(chart["phi"]))
    a = leg["q"] * np.pi / 2
    leg["profiles"] = profiles(np.cos(a), phi, space["flux_modes"])
    f, dl, dp = leg["profiles"].transpose(1, 0, 2)
    y = leg["side"] * np.sqrt(1 - RI / leg["apex"])[:, None]
    dy = (1 - y**2) / (2 * y)
    dq = np.pi * np.tan(a)[:, None] * np.concatenate((dl, dl * y + f * dy), axis=1)
    az = np.concatenate((dp, dp * y), axis=1)
    return leg["sheet"]["jump"] @ (leg["side"] * np.stack((az, -dq), axis=1))


def flux_gradients(space, g, r, sigma, dual, shapes):
    """Append gradients of all radial orders for both parities."""
    f, dl, dp = shapes.transpose(1, 0, 2)
    y = sigma[..., None]
    value = np.concatenate(
        (np.broadcast_to(f[:, None], (*r.shape, f.shape[-1])), y * f[:, None]), axis=-1
    )
    even = dual[..., :2] @ np.stack((dl, dp), axis=1)[:, None]
    odd = y[..., None] * even + dual[..., 2, None] * f[:, None, None]
    grad = np.concatenate((even, odd), axis=-1)
    order = space["radial"]
    a = 2 / (1 - RI / space["arc_top"])
    p = legendre.legvander(1 - a * (1 - 1 / r), order)
    dr = (p[..., :-1] @ legendre.legder(np.eye(order + 1))) * (-a / r**2)[..., None]
    out = np.empty((*g.shape[:-1], space["low"].shape[1]))
    out[..., : g.shape[-1]] = g
    block = out[..., g.shape[-1] :].reshape(*g.shape[:-1], order + 1, -1)
    block[:] = grad[..., None, :] * p[:, :, None, :, None]
    block[:, :, 0] += dr[..., None] * value[:, :, None]
    return out


def cap_rule(rows, rm, top, separatrix):
    """Resolve the overlap and returning and escaping flux separately.

    On the returning panel use a quadratic approach to the null,
    where the phase winds logarithmically. Keep the total row count.
    """
    from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

    if not (rows >= 9 and rm < top < separatrix < np.inf):
        raise ValueError("Supply at least nine rows and RM < top < separatrix in metres.")
    a, b = 2 / np.pi * np.arccos(np.sqrt(rm / np.array([top, separatrix])))
    n = rows // 3
    x, w = _unit_gauss(n)
    y, v = _unit_gauss(rows - 2 * n)
    return (
        np.r_[a * x, b - (b - a) * (1 - y) ** 2, b + (1 - b) * x],
        np.r_[a * w, 2 * (b - a) * (1 - y) * v, (1 - b) * w],
    )
