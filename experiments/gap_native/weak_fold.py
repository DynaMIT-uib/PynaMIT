"""Match the traced IGRF chart at the equatorial fold on RI.

The antiparallel through currents of a vanishing closed line see
an impedance of order β². A zeroth or first order error in the
direction of the two footprint tangents can then give a spurious
current of order 1/β² or 1/β. Match both derivatives of the chart
where the legs meet. No sheet or field equation is regularized.
"""

import numpy as np
from numpy.polynomial import legendre

from pynamit.geomagnetism.field_lines import _runge_kutta, _unit_field
from pynamit.simulation.electrodynamics.gap_tubes import _direction, _periodic


def _lift(rows):
    """Minimum L² Legendre coefficients for prescribed endpoint data."""
    # The squared norms on [-1, 1] are 2/(2n + 1). Solve in the
    # orthonormal basis, keeping only the span of the constraints.
    weight = np.sqrt(2 * np.arange(rows.shape[1]) + 1)
    q, r = np.linalg.qr((rows * weight).T)
    return np.linalg.solve(r, q.T * weight).T


def match_fold(chart):
    """Return a new joined IGRF chart with a smooth RI fold.

    Use a chart from global_fields.background. Radius r and signed
    field-line distance s are in units of RI. At the apex, r'=b_r
    vanishes and a=r'' must be negative, where b is the unit field.
    On the line L=1, r=cos²β gives (ds/dβ)² = -2/a and
    d²s/dβ² = -(ds/dβ)² (da/ds)/(3a). The angle β here is signed.
    """
    field, ri = chart["field"], chart["ri"]
    if field.kind != "igrf" or "tables" not in chart:
        raise ValueError("Supply a joined, traced IGRF chart.")
    one = np.ones(len(chart["phi"]))
    e, er, _, _ = _direction(chart, 1, one[None], 0 * one[None])
    e, er = e[0], er[0]
    b = _unit_field(field, ri * e)
    br = np.sum(b * e, axis=1, keepdims=True)
    if np.max(abs(br)) > 1e-12:
        raise ValueError("Join the chart on the RI grazing curve first.")

    # Centered derivatives along the actual field. Balance the O(h²)
    # truncation and O(eps/h²) roundoff in the second derivative.
    h = np.finfo(float).eps ** 0.25
    sign = np.r_[-one, one]
    x = _runge_kutta(field, ri * np.vstack((e, e)), sign, np.full_like(sign, ri * h))
    tangent = _unit_field(field, x)
    minus, plus = np.split(tangent, 2)
    curvature = (plus - minus) / (2 * h)
    radial = x / np.linalg.norm(x, axis=1, keepdims=True)
    left, right = np.split(np.sum(radial * tangent, axis=1, keepdims=True), 2)
    a = (right - left) / (2 * h)
    da = (right + left - 2 * br) / h**2
    if not np.all(a < 0):
        raise ValueError("Require a nondegenerate radial maximum along each field line.")
    speed = np.sqrt(-2 / a)
    first = speed * b
    # x(β) = r e(r, β). At the fold x'' = e_ββ - 2(e + e_r).
    second = 2 * (e + er) + speed**2 * (curvature - b * da / (3 * a))

    # Minimize the change in the existing (RI/r, |β|) polynomial
    # space. Leave the common apex, pole and polar slope untouched.
    # The radial factor equals one at RI and zero at infinity.
    nr, nt = chart["tables"][1][0].shape[1:3]
    radius = _lift(np.stack((np.ones(nr), (-1.0) ** np.arange(nr))))[:, 0]
    d = legendre.legder(np.eye(nt), scl=4 / np.pi)
    dd = legendre.legder(d, scl=4 / np.pi)
    derivatives = np.stack((legendre.legval(-1, d), legendre.legval(-1, dd)))
    rows = np.vstack((derivatives, (-1.0) ** np.arange(nt), np.ones(nt), legendre.legval(1, d)))
    angle = _lift(rows)[:, :2]
    tables = {}
    for side, (table, _) in chart["tables"].items():
        change = np.stack((side * first, second), axis=1) - derivatives @ table.sum(axis=1)
        corrected = table + radius[:, None, None] * (angle @ change)[:, None]
        tables[side] = corrected, _periodic(corrected, 1)
    return dict(chart, tables=tables)
