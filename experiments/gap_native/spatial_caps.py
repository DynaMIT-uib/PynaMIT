"""Cap functions and their vacuum continuations.

The original open caps have a free slope at the last closed line.

In open-line labels, u = RM / L = cos²(pi q / 2). Extend
(1-u) u^(m/2) P_j(1-2u) times the real Fourier harmonics by
zero on closed lines. The two hemispheres are independent.
The functions and their gradients enter both the free sheet
stream and the common magnetic potential. Only the vacuum
continuations require spherical harmonic analysis. With matched
arcs use the smooth even and odd functions in angular_basis.
"""

import numpy as np
from kompe import SHBasis, SphericalGrid
from numpy.polynomial.legendre import Legendre, legder, legvander
from scipy.signal import resample

from experiments.gap_native.global_fields import RI
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction


def cap_shapes(q, phi, side, count):
    """Values and q, phi derivatives on a cap, phi in radians."""
    a = np.pi * q / 2
    c, s = np.cos(a), np.sin(a)
    t = s**2
    modes = []
    for m in range(count + 1):
        co, si = np.cos(m * phi), np.sin(m * phi)
        amplitude = t * c**m
        derivative = 2 * s * c ** (m + 1)
        if m:
            derivative -= m * s**3 * c ** (m - 1)
        for j in range(count):
            p = Legendre.basis(j)
            f = p(2 * t - 1)
            value = amplitude * f
            dq = (derivative * f + amplitude * 4 * s * c * p.deriv()(2 * t - 1)) * np.pi / 2
            modes.append(np.stack((value * co, dq * co, -m * value * si), axis=1))
            if m:
                modes.append(np.stack((value * si, dq * si, m * value * co), axis=1))
    local = np.stack(modes, axis=2)
    zero = np.zeros_like(local)
    return np.concatenate((local, zero) if side == 1 else (zero, local), axis=2)


def _trace_projection(chart, space, count, degree):
    """Analyze cap traces on each sphere with its own area element.

    Oversample the periodic direction tables only for quadrature.
    The field-line map and volume quadrature remain unchanged.
    """
    basis = SHBasis(degree, degree)
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)

    def keys(b):
        return [
            (phase, i, m)
            for phase, pairs in enumerate((b.cosine_index_pairs, b.sine_index_pairs))
            for i, m in pairs
        ]

    index = {key: i for i, key in enumerate(keys(basis))}
    ids = [index[key] for key in keys(space["basis"])]
    k = len(ids)
    cols = 2 * degree + 8
    q, w = _unit_gauss(degree + 5)
    phi = np.arange(cols) * 2 * np.pi / cols
    sub = dict(chart, phi=np.degrees(phi))
    if "tables" in chart:
        sub["tables"] = {
            side: tuple(resample(x, cols, axis=0) for x in tab)
            for side, tab in chart["tables"].items()
        }
    a = q[:, None] * np.pi / 2
    maps = []
    top = space.get("arc_top", space["rm"])
    if "flux_modes" in space:
        from experiments.gap_native.angular_basis import profiles

        _, order = space["flux_modes"]
    else:
        order = count
    for radius in (RI, top):
        Q = np.zeros((len(n), k + 2 * count * (2 * order + 1)))
        Q[ids, np.arange(k)] = 1
        scale = np.sqrt(radius / max(radius, space["rm"]))
        angle = np.arccos(scale * np.cos(a))
        jac = scale * np.sin(a) / np.sin(angle) * np.pi / 2
        for side in (1, -1):
            r = np.full((len(q), cols), radius / RI)
            e, _, ea, ep = _direction(sub, side, r, np.broadcast_to(angle, r.shape))
            area = np.linalg.norm(np.cross(ea, ep), axis=-1)
            weight = (area * jac * w[:, None] * (2 * np.pi / cols)).ravel()
            grid = SphericalGrid(
                theta=np.degrees(np.arccos(e[..., 2].ravel())),
                phi=np.degrees(np.arctan2(e[..., 1], e[..., 0])).ravel(),
            )
            Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
            if "flux_modes" in space:
                c = np.sqrt(space["rm"] / radius) * np.cos(angle)
                f = profiles(c.ravel().repeat(cols), np.tile(phi, len(q)), space["flux_modes"])[
                    :, 0
                ]
                y = side * np.sin(angle).repeat(cols, axis=0)
                values = np.concatenate((f, y * f), axis=1)
            else:
                values = cap_shapes(q.repeat(cols), np.tile(phi, len(q)), side, count)[:, 0]
            Q[:, k:] += (Y.T @ (weight[:, None] * values)) / norm[:, None]
        if space.get("magnetic_labels"):
            Q[:, :k] = 0
            for side in (1, -1):
                e, _, ea, ep = _direction(sub, side, r, np.broadcast_to(a, r.shape))
                area = np.linalg.norm(np.cross(ea, ep), axis=-1)
                grid = SphericalGrid(
                    theta=np.degrees(np.arccos(e[..., 2].ravel())),
                    phi=np.degrees(np.arctan2(e[..., 1], e[..., 0])).ravel(),
                )
                Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
                label = SphericalGrid(
                    theta=90 - side * np.degrees(a).repeat(cols), phi=np.tile(sub["phi"], len(a))
                )
                values = np.asarray(space["basis"].scalar_evaluation_array(label, persist=False))
                weight = (area * w[:, None] * (np.pi**2 / cols)).ravel()
                Q[:, :k] += Y.T @ (weight[:, None] * values) / norm[:, None]
        maps.append(Q)
    return basis, n * norm, (n + 1) * norm, *maps


def cap_space(chart, space, count, degree):
    """Extend the two traces and their magnetic vacuum energies."""
    order = space.get("flux_modes", (count, count))[1]
    if (
        not isinstance(count, int)
        or count < 1
        or not isinstance(degree, int)
        or degree < max(np.max(space["basis"].n), 2 * count + 1)
        or ("flux_modes" in space and degree < 2 * count + order + 5)
        or len(chart["phi"]) <= 2 * order
    ):
        raise ValueError("Resolve the cap harmonics in longitude and in the vacuum projection.")
    basis, inner, outer, QI, QM = _trace_projection(chart, space, count, degree)
    k, m = space["low"].shape
    extra = QI.shape[1] - k
    radial = space["radial"]
    low = np.zeros((k + extra, m + (radial + 1) * extra))
    high = np.zeros_like(low)
    low[:k, :m] = space["low"]
    high[:k, :m] = space["high"]
    for j in range(radial + 1):
        sl = slice(m + j * extra, m + (j + 1) * extra)
        low[k:, sl] = np.eye(extra)
        high[k:, sl] = (-1) ** j * np.eye(extra)
    gram = QI.T @ (inner[:, None] * QI)
    top = QM.T @ (outer[:, None] * QM)
    vacuum = low.T @ gram @ low + (space.get("arc_top", space["rm"]) / RI) * high.T @ top @ high
    return dict(
        space,
        base=space,
        low=low,
        vacuum=vacuum,
        cap_modes=count,
        inner=inner,
        inner_gram=gram,
        projection=QI,
        outer_projection=QM,
        outer_trace=high,
        interior_basis=basis,
    )


def cap_stream(leg, chart, space):
    """Return the stream current at RI and retain its line gradient."""
    q = leg["q"]
    side = leg["side"]
    count = space["cap_modes"]
    if not leg["opened"]:
        return np.zeros((len(q), 2, 2 * count * (2 * count + 1)))
    phi = np.tile(np.radians(chart["phi"]), len(q) // len(chart["phi"]))
    v = cap_shapes(q, phi, side, count)
    # H I is a covector (-side I_phi, side I_q, 0).
    # Set it to df. The same combination gives rhat x grad f at RI.
    leg["cap_value"] = v[:, 0]
    leg["cap_gradient"] = side * np.stack((v[:, 2], -v[:, 1]), axis=1)
    return leg["sheet"]["jump"] @ leg["cap_gradient"]


def cap_gradients(space, leg, sl, g):
    """Append RI grad [P_j(r) f(q,phi)] in radial, south, east order."""
    out = np.zeros((*g.shape[:-1], space["low"].shape[1]))
    out[..., : g.shape[-1]] = g
    if leg["opened"]:
        order = space["radial"]
        r = leg["radius"][sl] / RI
        a = 2 / (1 - RI / space["rm"])
        p = legvander(1 - a * (1 - 1 / r), order)
        dp = (p[..., :-1] @ legder(np.eye(order + 1))) * (-a / r**2)[..., None]
        grad = leg["H"][sl] @ leg["cap_gradient"][sl, None]
        block = out[..., g.shape[-1] :].reshape(*g.shape[:-1], order + 1, -1)
        block[:] = grad[..., None, :] * p[:, :, None, :, None]
        block[:, :, 0] += dp[..., None] * leg["cap_value"][sl, None, None, :]
    return out
