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


def match_fold(chart, *, regular_current=False):
    """Return a new joined IGRF chart with a smooth RI fold.

    Use a chart from global_fields.background. Radius r and signed
    field-line distance s are in units of RI. At the apex, r'=b_r
    vanishes and a=r'' must be negative, where b is the unit field.
    On the line L=1, r=cos²β gives (ds/dβ)² = -2/a and
    d²s/dβ² = -(ds/dβ)² (da/ds)/(3a). The angle β here is signed.
    For local FACs, also match the derivatives entering the first
    variation of the scaled short-line impedance.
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
    if regular_current:
        tables = _current_parity(tables)
    return dict(chart, tables=tables)


def _current_parity(tables):
    """Join the chart derivatives left visible by the grazing limit.

    The sheet term in the q direction uses the perpendicular part
    of the footprint tangent divided by q. Its cross term with an
    azimuthal current is divided by q once more in the paired solve.
    Its first derivative therefore sees the fourth derivative of
    position. The volume term also sees the radial derivative of the
    apex tangent. Enforce only the parity defects of these derivatives.
    """
    nr, nt = tables[1][0].shape[1:3]
    if nt < 6:
        raise ValueError("Resolve at least six latitude coefficients for local currents.")
    # Keep the matched first and second derivatives, the common apex,
    # the pole and the polar slope. The two parities are independent.
    D = np.stack(
        [legendre.legval(-1, legendre.legder(np.eye(nt), j, scl=4 / np.pi)) for j in range(5)]
    )
    pole = np.stack((np.ones(nt), legendre.legval(1, legendre.legder(np.eye(nt)))))
    dr = legendre.legval(1, legendre.legder(np.eye(nr), scl=-2))
    radial = _lift(np.stack((np.ones(nr), (-1.0) ** np.arange(nr))))
    tab = {side: t.copy() for side, (t, _) in tables.items()}
    for j in (3, 4):
        sign = (-1) ** j
        defect = D[j] @ (tab[1] - sign * tab[-1]).sum(axis=1) / 2
        angle = _lift(np.vstack((D[:3], D[j], pole)))[:, 3]
        delta = radial[:, 0, None, None] * (angle[:, None] * defect[:, None, :])[:, None]
        tab[1] -= delta
        tab[-1] += sign * delta
    # The mixed derivative is odd. Leave both radial endpoints fixed.
    defect = np.einsum("r,t,prtc->pc", dr, D[1], tab[1] + tab[-1]) / 2
    slope = _lift(np.stack((np.ones(nr), (-1.0) ** np.arange(nr), dr)))[:, 2]
    angle = _lift(np.vstack((D[:2], pole)))[:, 1]
    delta = slope[:, None, None] * (angle[:, None] * defect[:, None, :])[:, None]
    return {side: (t - delta, _periodic(t - delta, 1)) for side, t in tab.items()}


def current_limit(q, flux, azimuth, polarization, normal_area):
    """Test for a singular FAC and extract its regular one-sided limit.

    Supply positive q samples approaching the fold, with the data
    ordered by q then uniform longitude on one hemisphere. The two
    foot currents and the radial polarization flux are in amperes
    per unit label, the field-normal area in m² per unit label.

    For outward FAC, j A_perp = -∂q F - ∂φ G - s A α E_r.
    A_perp vanishes linearly. Check the constant numerator (A)
    *before* interpreting the slope ratio (A/m²) as a finite FAC.
    This local extrapolation is independent of the map quadrature.
    """
    q = np.asarray(q)
    values = np.stack((flux, azimuth, polarization, normal_area), axis=-1)
    if (
        q.ndim != 1
        or len(q) < 5
        or values.ndim != 3
        or values.shape[0] != len(q)
        or not np.all(q > 0)
        or not np.all(np.diff(q) > 0)
    ):
        raise ValueError("Supply at least five increasing positive q rows by longitude.")
    # Fit before differentiating. Rescale to avoid powers of tiny q.
    x = q / q[-1]
    fit = np.polynomial.polynomial.polyfit(x, values.reshape(len(q), -1), 4)
    terms = fit.reshape(5, *values.shape[1:]) / q[-1] ** np.arange(5)[:, None, None]
    F, G, polar, area = terms.transpose(2, 0, 1)
    cols = values.shape[1]
    m = np.fft.fftfreq(cols, 1 / cols)
    if cols % 2 == 0:
        m[cols // 2] = 0
    dphi = np.fft.ifft(1j * m * np.fft.fft(G[:2]))
    residual = -F[1] - dphi[0] - polar[0]
    slope = -2 * F[2] - dphi[1] - polar[1]
    if not np.all(area[1].real > 0):
        raise ValueError("Field-normal area must grow linearly away from the fold.")
    return residual, slope / area[1]


def fold_currents(model, state, s, sheets, q):
    """Evaluate the two outward limits on zero-weight closed probes."""
    from experiments.gap_native.global_fields import RI

    limits = []
    for leg, x, K in zip(model["legs"][:2], state["current"][:2], sheets[:2], strict=True):
        cols = np.count_nonzero(leg["q"] == leg["q"][0])
        rows = leg["q"][::cols]
        indices = np.argmin(abs(rows[:, None] - np.asarray(q)), axis=0)
        ix = cols * indices[:, None] + np.arange(cols)
        if np.any(leg["w"][ix]) or not np.allclose(rows[indices], q, rtol=1e-7, atol=1e-12):
            raise ValueError("Include the requested short lines in sample_apex.")
        foot = leg["foot"]
        F, G = (leg["end"][ix] @ x[ix, :, None])[..., 0].transpose(2, 0, 1)
        area = foot["area"][ix] * RI**2
        B = foot["field"][ix]
        normal = area * abs(B[..., 0]) / np.linalg.norm(B, axis=-1)
        Er = np.sum(foot["radial"][ix] * K[ix], axis=-1) + foot["wind_radial"][ix]
        polar = s * area * foot["polar"][ix] * Er
        limits.append(current_limit(rows[indices], F, G, polar, normal))
    return np.stack(limits).transpose(1, 0, 2)
