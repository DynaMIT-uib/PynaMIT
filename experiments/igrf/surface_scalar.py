"""Continuous scalar splines and Fourier modes on joined sphere charts.

The two upper caps share one scalar trace at grazing. Pole values have
only the constant Fourier mode, and one pole fixes the scalar gauge.
No derivative, electric boundary law or FAC amplitude is constrained.
All gradients differentiate the same scalar; there is no SH/regional
overlap to remove by a nearly singular coordinate transformation.
These SciPy preparations are an explicit CPU numerical boundary.
"""

import numpy as np
from scipy.interpolate import BSpline


def fourier(v, m):
    """Real periodic values and longitude derivatives: 1, cos, sin."""
    k = np.arange(1, m + 1)
    phase = np.asarray(v)[:, None] * k
    s, c = np.sin(phase), np.cos(phase)
    return np.column_stack((np.ones(len(v)), c, s)), np.column_stack(
        (np.zeros(len(v)), -s * k, c * k)
    )


def splines(intervals, degree=3):
    """Open B-splines, with knots clustered at both chart endpoints."""
    if intervals < 1 or degree < 1:
        raise ValueError("Use positive spline intervals and degree.")
    edges = np.sin(np.linspace(0, np.pi / 2, intervals + 1)) ** 2
    knots = np.r_[np.zeros(degree), edges, np.ones(degree)]
    return BSpline(knots, np.eye(len(knots) - degree - 1), degree)


def upper_spline_size(intervals, degree, m):
    """Count scalar coefficients after pole regularity and gauge."""
    return (2 * (intervals + degree - 1) - 1) * (2 * m + 1) + 1


def upper_spline_traces(table, jacobian, intervals, degree, m):
    """Scalar and physical gradient, in independent nodal coordinates.

    The global meridian runs pole--cap1--grazing--cap0--pole. Local
    q=2*angle/pi increases from grazing to either pole. Longitude is
    the common apex label. Evaluate gradients off the coordinate poles;
    open quadrature never requires an artificial pole displacement.
    """
    basis = splines(intervals, degree)
    count, width = len(basis.c), 2 * m + 1
    nodes = 2 * (count - 1) + 1
    a, v = table["labels"][:, :2].T
    V, Vv = fourier(v, m)
    q = 2 * a / np.pi
    local, derivative = basis(q), basis(q, nu=1) * (2 / np.pi)
    indices = np.where(
        table["leg"][:, None] == 1, count - 1 - np.arange(count), count - 1 + np.arange(count)
    )
    arrays = np.zeros((3, len(a), nodes, width))
    rows = np.arange(len(a))[:, None]
    arrays[0, rows, indices] = local[:, :, None] * V[:, None]
    arrays[1, rows, indices] = derivative[:, :, None] * V[:, None]
    arrays[2, rows, indices] = local[:, :, None] * Vv[:, None]
    # Omit all modes at the first pole (including the gauge), and all
    # nonconstant modes at the second. Shared grazing nodes occur once.
    values, da, dv = arrays.reshape(3, len(a), -1)[..., width : (nodes - 1) * width + 1]
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    area = np.cross(ja, jv)
    squared_area = np.einsum("pc,pc->p", area, area)
    if np.any(squared_area == 0):
        raise ValueError("Evaluate physical scalar gradients off the coordinate poles.")
    dual_a = np.cross(jv, area) / squared_area[:, None]
    dual_v = np.cross(area, ja) / squared_area[:, None]
    gradient = dual_a[:, :, None] * da[:, None] + dual_v[:, :, None] * dv[:, None]
    return values, gradient
