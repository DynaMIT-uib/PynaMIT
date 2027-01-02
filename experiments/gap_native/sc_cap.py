"""Reconstruct stiff through currents for station evaluation only.

The unknowns are densities with respect to dq dphi. At the grazing
rim the q tangent to a transverse cut vanishes linearly. At the pole
the phi tangent does. A finite field therefore requires Iphi = O(q)
at the rim and Iq = O(1-q) at the pole. Keep the two sides of the
return/escape boundary independent.
"""

import numpy as np
from numpy.polynomial.legendre import legvander

from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


def _rule(nodes, panel):
    if panel not in (0, 1, 2) or not isinstance(nodes, (int, np.integer)) or nodes < 3:
        raise ValueError("Use panel 0, 1 or 2 and at least three Gauss nodes.")
    return _unit_gauss(nodes)


def _cardinal(x, w, u):
    source = legvander(2 * x - 1, len(x) - 1)
    target = legvander(2 * u - 1, len(x) - 1)
    return ((target * (2 * np.arange(len(x)) + 1)) @ source.T) * w


def cap_panel(nodes, u, panel):
    """Return (target, source, component) weights on one cap_rule panel.

    Supply the native Gauss parameter u in [0, 1], including on the
    returning panel where q approaches the null quadratically. Panels
    0, 1 and 2 denote the overlap, returning and escaping intervals.
    Components are Iq and Iphi in that order, still in the q chart.

    On either affine panel interpolate the regular quotient and put
    back the vanishing factor. The correction to plain interpolation
    has degree at most n and vanishes at all n Gauss nodes. It is a
    multiple of the nth Legendre polynomial, so it changes none of
    the first n polynomial moments. On the middle panel the linear
    Jacobian dq/du leaves the first n moments in u exact as well.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 1 or not np.all((0 <= u) & (u <= 1)):
        raise ValueError("Supply a vector of panel coordinates in [0, 1].")
    x, w = _rule(nodes, panel)
    cardinal = _cardinal(x, w, u)
    out = np.stack((cardinal, cardinal), axis=-1)
    if panel == 0:
        out[..., 1] *= u[:, None] / x
    elif panel == 2:
        out[..., 0] *= (1 - u[:, None]) / (1 - x)
    return out


def cap_projection(nodes, fine, panel):
    """Project fine ray values onto the coarser cap_panel basis.

    Return a (nodes, fine) matrix applicable to either component.
    Test the fine rule with the ordinary coarse cardinal polynomials.
    These tests give exactly W_coarse times the desired coefficients.
    Include the Jacobian on the returning panel in both weights.

    This is a moment projection for readout. Its coefficients are
    neither point samples nor inputs to a new boundary solve.
    """
    x, w = _rule(nodes, panel)
    u, b = _rule(fine, panel)
    if fine < nodes:
        raise ValueError("Supply at least as many samples as moments.")
    test = _cardinal(x, w, u)
    if panel == 1:
        w = w * (1 - x)
        b = b * (1 - u)
    return test.T * b / w[:, None]
