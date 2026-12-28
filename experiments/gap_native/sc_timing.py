"""Separate two inertia terms on an archived axial compression.

The comparison uses the same trajectory for both terms. A change to
propagation requires a new solution with the incident wave held fixed.
"""

from typing import NamedTuple

import numpy as np

from .sc_paired import regular_field


class ShellRates(NamedTuple):
    """Centered rates of two-frame-interval means."""

    magnetic: np.ndarray
    plasma: np.ndarray
    boris: np.ndarray


def shell_rates(radius, dt, br, b, plasma, boris, *, simpson=True):
    """Compare axial magnetic sources and inertial current estimates.

    Use increasing radii and a uniform time step. Field coefficients
    br and b multiply cos(theta) and -sin(theta) on each sphere.
    Inputs have shape (frames, radii) for fields and (intervals, radii)
    for the two estimates of the sin(theta) coefficient of mu0 J_phi.
    The latter use magnetic units per unit radius and interval means
    from successive velocity samples. Output centers exclude two frames
    at each end. Rates are in magnetic units per unit time.
    """
    r, br, b, plasma, boris = map(np.asarray, (radius, br, b, plasma, boris))
    if (
        r.ndim != 1
        or r.size < 2
        or np.any(r <= 0)
        or np.any(np.diff(r) <= 0)
        or np.ndim(dt) != 0
        or not np.isfinite(dt)
        or dt <= 0
        or br.ndim != 2
        or br.shape[0] < 5
        or br.shape[1] != r.size
        or b.shape != br.shape
        or plasma.shape != br[1:].shape
        or boris.shape != plasma.shape
        or not all(np.isfinite(a).all() for a in (r, br, b, plasma, boris))
    ):
        raise ValueError("Check radii, cadence, frame fields and interval current shapes.")

    def rate(y):
        return (y[2:] - y[:-2]) / (2 * dt)

    def inertial(current):
        # The dipole angular integral of sin^2(theta) gives 2/3.
        moment = (2 / 3) * np.trapezoid(current, r, axis=1)
        return rate((moment[:-1] + moment[1:]) / 2)

    d = regular_field(br[:, 0] - br[:, -1], b[:, 0] - b[:, -1])
    weight = 4 if simpson else 2
    mean = (d[:-2] + weight * d[1:-1] + d[2:]) / (2 + weight)
    return ShellRates(rate(mean), inertial(plasma), inertial(boris))
