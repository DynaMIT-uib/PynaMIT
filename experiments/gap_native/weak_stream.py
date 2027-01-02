"""Local sheet stream in signed apex latitude and magnetic longitude.

The cold line solve is unchanged. Only the divergence-free current on
RI gets its own latitude resolution. These functions do not enter the
three-dimensional volume integral.
"""

import numpy as np
from kompe import SphericalGrid
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.signal import resample

from experiments.gap_native.global_fields import RI
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction, _periodic


def sheet_splines(space, separatrix, panels, *, regular_current=False, equatorial_knots=()):
    """Build cubic splines with a C⁰ join at the remote null.

    For smooth local currents use a single cubic across the equator.
    A knot there admits |y|³. Its even gradient in the natural line
    label y² has a cusp, visible after dividing a flux by |b_r|.
    """
    if (
        not isinstance(panels, tuple)
        or len(panels) != 4
        or any(not isinstance(n, int) or n < 1 for n in panels)
    ):
        raise ValueError(
            "Supply positive counts for closed, overlap, returning and escaping rays."
        )
    angle = np.arccos(
        np.sqrt(RI / np.array([RI, space["rm"], space["arc_top"], separatrix, np.inf]))
    )
    x = np.concatenate(
        [
            np.linspace(a, b, n + 1)[1:]
            for a, b, n in zip(angle[:-1], angle[1:], panels, strict=True)
        ]
    )
    positive = np.sort(np.r_[np.sin(x), [np.sin(angle[3])] * 2, np.ones(3)])
    if len(equatorial_knots):
        extra = np.asarray(equatorial_knots)
        if (
            extra.ndim != 1
            or not np.isrealobj(extra)
            or not np.all(np.diff(np.r_[0, extra, positive[0]]) > 0)
        ):
            raise ValueError(
                "Use distinct increasing positive equatorial knots below the first knot."
            )
        positive = np.r_[extra, positive]
    knots = (
        np.r_[-positive[::-1], positive]
        if regular_current
        else np.r_[-positive[::-1], 0.0, positive]
    )
    return BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)


def conductance_stream(chart, rm, rows, zonal_excess):
    """Odd unit stream from the mean short-arc excess.

    The latitude label is y = sin(signed apex latitude). For a broad
    east field, the extra zonal current follows d(y, phi) in siemens.
    Use only its even, longitude-averaged shape for the trial. The full
    local tensor still determines the load. Mirroring the innermost
    samples gives a linear stream through the fold, with no cusp.
    """
    from experiments.gap_native.global_fields import geometry

    samples = []
    for side in (1, -1):
        leg = geometry(chart, rm, rows, 2, False, side)
        foot = leg["sheet"]
        d = np.asarray(zonal_excess(foot["theta"], foot["phi"]))
        if (
            d.shape != leg["q"].shape
            or not np.isrealobj(d)
            or not np.all(np.isfinite(d))
            or np.any(d < 0)
        ):
            raise ValueError("Supply a finite nonnegative excess per closed ray.")
        samples.append(d.reshape(rows, -1).mean(axis=1))
    mean = np.mean(samples, axis=0)
    active = np.flatnonzero(mean)
    if not len(active) or active[-1] == rows - 1:
        raise ValueError("Resolve a nonzero equatorial excess with a zero outer shoulder.")
    stop = active[-1] + 2
    y = np.sqrt(1 - RI / leg["apex"].reshape(rows, -1)[:stop, 0])
    x = np.r_[-1.0, -y[::-1], y, 1.0]
    d = np.r_[0.0, mean[:stop][::-1], mean[:stop], 0.0]
    current = PchipInterpolator(x, d)
    current.c /= current.integrate(0, 1)
    stream = current.antiderivative()
    stream.c[-1] -= stream(0)
    return stream


def shapes(spline, y, phi, order, *, profile=None):
    """Evaluate χ, ∂χ/∂y and ∂χ/∂φ with a fixed axisymmetric gauge."""
    p = spline(y)
    dp = spline(y, 1)
    if profile is not None:
        p = np.column_stack((p, profile(y)))
        dp = np.column_stack((dp, profile(y, 1)))
    u = (1 - y * y)[:, None]
    blocks = []
    for m in range(order + 1):
        if m == 0:
            f, dy = p[:, 1:], dp[:, 1:]
            if profile is not None:
                # Fix the south-pole gauge for the zonal mode.
                f = f.copy()
                f[:, -1] -= profile(-1.0)
        else:
            f = u ** (m / 2) * p
            dy = u ** (m / 2) * dp - m * y[:, None] * u ** (m / 2 - 1) * p
        cos, sin = np.cos(m * phi), np.sin(m * phi)
        phases = [(cos, -m * sin)]
        if m:
            phases.append((sin, m * cos))
        for phase, dphase in phases:
            blocks.append(
                np.stack((f * phase[:, None], dy * phase[:, None], f * dphase[:, None]), axis=1)
            )
    return np.concatenate(blocks, axis=-1)


def sheet_stream(chart, leg, spline, order, *, profile=None):
    """Return rhat × grad_Ω χ on RI in physical south and east axes."""
    q = leg["q"]
    side = leg["side"]
    y = side * np.sqrt(1 - RI / leg["apex"])
    if leg["opened"]:
        dy = (1 - y * y) * np.pi * np.tan(np.pi * q / 2) / (2 * y)
    else:
        dy = y / q
    phi = np.tile(np.radians(chart["phi"]), len(q) // len(chart["phi"]))
    _, cy, cp = shapes(spline, y, phi, order, profile=profile).transpose(1, 0, 2)
    return leg["sheet"]["jump"] @ (side * np.stack((cp, -dy[:, None] * cy), axis=1))


def sheet_projection(chart, space, spline, order, *, profile=None):
    """Analyze χ in the same geographic vacuum harmonics as ψ at RI."""
    basis = space["interior_basis"]
    n = np.asarray(basis.n)
    degree = int(n.max())
    cols = 2 * degree + 8
    phi = np.arange(cols) * 2 * np.pi / cols
    sub = dict(chart, phi=np.degrees(phi))
    if "tables" in chart:
        sub["tables"] = {}
        for side, (position, derivative) in chart["tables"].items():
            x = resample(position, cols, axis=0)
            # The coarse Nyquist cosine has zero derivative at the
            # original samples only. Differentiate the refined chart
            # for the new basis. Preserve the legacy path otherwise.
            dx = _periodic(x, 1) if profile is not None else resample(derivative, cols, axis=0)
            sub["tables"][side] = (x, dx)
    breaks = spline.t if profile is None else np.r_[spline.t, profile.x]
    angles = np.arcsin(np.unique(np.r_[0.0, breaks[breaks > 0]]))
    q, w = _unit_gauss(max(6, int(np.ceil(degree * np.max(np.diff(angles)))) + 3))
    angle = (angles[:-1, None] + np.diff(angles)[:, None] * q).reshape(-1, 1)
    weight = (np.diff(angles)[:, None] * w).reshape(-1, 1) * (2 * np.pi / cols)
    r = np.ones((len(angle), cols))
    Q = 0.0
    for side in (1, -1):
        e, _, ea, ep = _direction(sub, side, r, np.broadcast_to(angle, r.shape))
        area = np.linalg.norm(np.cross(ea, ep), axis=-1)
        grid = SphericalGrid(
            theta=np.degrees(np.arccos(e[..., 2].ravel())),
            phi=np.degrees(np.arctan2(e[..., 1], e[..., 0])).ravel(),
        )
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
        values = shapes(
            spline,
            side * np.sin(angle).repeat(cols),
            np.tile(phi, len(angle)),
            order,
            profile=profile,
        )[:, 0]
        Q += Y.T @ ((weight * area).reshape(-1, 1) * values)
    return Q * ((2 * n + 1) / (4 * np.pi))[:, None]


def stream_coordinates(spline, rim, order):
    """Split the cubic stream into retained and compact even columns.

    Even functions supported on closed rays are constant on each
    conjugate pair. Continue the mean of the first exterior coefficients
    through this band and retain every odd difference. The omitted even
    complement must also be tested to preserve the magnetic work.
    """
    from scipy.sparse import block_diag

    t = spline.t
    n = len(t) - 4
    if not isinstance(order, int) or order < 0:
        raise ValueError("Supply a nonnegative integer azimuthal order.")
    if not (
        0 < rim < 1
        and np.array_equal(t, -t[::-1])
        and spline.k == 3
        and np.count_nonzero(t == 0) <= 1
        and np.all(t[:4] == -1)
    ):
        raise ValueError("Supply symmetric cubic knots, at most one equator knot and 0 < rim < 1.")
    edge = min(np.nextafter(1.0, 0.0), rim + 8 * np.finfo(float).eps)
    closed = np.flatnonzero((t[:-4] >= -edge) & (t[4:] <= edge))
    middle = n // 2
    left = closed[closed < n - middle]
    retained = np.eye(n)
    even = np.zeros((n, len(left)))
    if len(left):
        i, j = closed[0], closed[-1]
        retained[closed] = 0
        retained[i : j + 1, [i - 1, j + 1]] = 0.5
        odd = left[left < middle]
        retained[odd, odd] = 1
        retained[n - 1 - odd, odd] = -1
        retained = np.delete(retained, np.s_[middle : j + 1], axis=1)
        even[left, np.arange(len(left))] = 1
        even[n - 1 - left, np.arange(len(left))] = 1
    # The first zonal spline is absent in weak_stream.shapes.
    R = block_diag([retained[1:, 1:]] + [retained] * (2 * order), format="csr")
    E = block_diag([even[1:]] + [even] * (2 * order), format="csr")
    R.eliminate_zeros()
    E.eliminate_zeros()
    return R, E
