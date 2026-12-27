"""Resolve fine angular structure near the current sheet at RI."""

import numpy as np
from kompe import SHBasis
from numpy.polynomial import legendre

from experiments.gap_native.global_fields import RI


def radial_green(n, radius, radial, count):
    """Potentials of thin sources near RI in the radial trial space.

    Lengths are in RI units. The radial energy per unit angular norm
    includes both insulating regions. A source at r=a has weak load
    P_j(u(a)) for u linear in 1/r. The first Gauss–Lobatto nodes
    from RI sample the inner shell without fitting any length scale.
    Orthogonalization leaves all Green columns in their joint span.
    """
    a = 2 / (1 - 1 / radius)
    u, w = legendre.leggauss(2 * radial + 16)
    r = 1 / (1 + (u - 1) / a)
    p = legendre.legvander(u, radial)
    dp = p[:, :-1] @ legendre.legder(np.eye(radial + 1))
    stiffness = (dp.T * (a * w)) @ dp
    mass = (p.T * (r**2 * w / a)) @ p
    top = (-1.0) ** np.arange(radial + 1)
    n = n[:, None, None]
    gram = stiffness + n * (n + 1) * mass + n + (n + 1) * radius * np.outer(top, top)
    inner = np.r_[1.0, legendre.Legendre.basis(radial).deriv().roots()[::-1], -1.0]
    load = legendre.legvander(inner[:count], radial).T
    return np.linalg.qr(np.linalg.solve(gram, load[None]))[0]


def surface_space(space, maximum, count):
    """Retain full radial polynomials only at low angular degrees."""
    base = np.asarray(space["basis"].n)
    if not (
        isinstance(maximum, int)
        and maximum > base.max()
        and isinstance(count, int)
        and 1 <= count <= space["radial"] + 1
    ):
        raise ValueError("Resolve degrees above the core with a positive radial count.")
    basis = SHBasis(maximum, int(np.max(space["basis"].m)))
    n = np.asarray(basis.n)
    core = n <= base.max()
    ix = np.flatnonzero(~core)
    start = space["low"].shape[1]
    size = len(ix) * count
    low = np.zeros((len(n), start + size))
    high = np.zeros_like(low)
    low[core, :start] = space["low"]
    high[core, :start] = space["high"]
    radius = space.get("arc_top", space["rm"]) / RI
    columns_n = radial_green(n[ix], radius, space["radial"], count)
    p = (
        (legendre.legvander(np.array([1.0, -1.0]), space["radial"]) @ columns_n)
        .transpose(1, 2, 0)
        .reshape(2, -1)
    )
    columns = np.arange(start, start + size)
    low[np.tile(ix, count), columns] = p[0]
    high[np.tile(ix, count), columns] = p[1]
    norm = 4 * np.pi / (2 * n + 1)
    inner = n * norm
    outer = radius * (n + 1) * norm
    vacuum = (low.T * inner) @ low + (high.T * outer) @ high
    return dict(
        space,
        basis=basis,
        low=low,
        high=high,
        inner=inner,
        vacuum=vacuum,
        core=core,
        surface_count=count,
        surface_start=start,
        radial_green=columns_n,
    )


def surface_gradients(space, r, y, dy, p, dp):
    """Evaluate RI grad of the exterior angular modes."""
    mask = ~space["core"]
    count = space["surface_count"]
    modes = space["radial_green"].transpose(1, 2, 0).reshape(space["radial"] + 1, -1)
    p, dp = p @ modes, dp @ modes
    g = np.empty((len(p), 3, p.shape[-1]))
    g[:, 0] = dp * np.tile(y[:, mask], (1, count))
    g[:, 1:] = (p / r.reshape(-1, 1))[:, None, :] * np.tile(
        dy[:, :, mask].transpose(1, 0, 2), (1, 1, count)
    )
    return g


def line_moments(leg, mean, basis):
    """Test h against exact exterior solid harmonics on the plasma.

    Return the contribution to the interior potential in A per
    ampere of ray current. Test f is r^n below RI and r^(-n-1)
    above it, in RI units. Its all-space Dirichlet integral is
    (2n+1) times the Schmidt norm, hence 4π. Zero-weight probes
    are omitted. No magnetic trial coefficient enters this map.
    """
    from kompe import SphericalGrid

    from pynamit.simulation.electrodynamics.gap_volume import _basis_values

    n = np.asarray(basis.n)
    rays = np.flatnonzero(leg["weight"] > 0)
    cells = mean.shape[1]
    moments = np.empty((len(rays), mean.shape[-1], len(n)))
    batch = max(1, 1000000 // (cells * len(n)))
    for start in range(0, len(rays), batch):
        sl = slice(start, start + batch)
        i = rays[sl]
        r = leg["radius"][i].ravel() / RI
        grid = SphericalGrid(theta=leg["theta"][i].ravel(), phi=leg["phi"][i].ravel())
        y, dy = _basis_values(basis, grid)
        test = np.concatenate((-(n + 1) * y[None], dy)).transpose(1, 0, 2)
        test *= (r[:, None] ** (-n - 2))[:, None, :]
        weight = leg["weight"][i, None] * leg["area"][i] * leg["length"][i] / (4 * np.pi * RI)
        h = (leg["H"][i] @ mean[i]) * weight[:, :, None, None]
        moments[sl] = h.reshape(len(i), 3 * cells, -1).transpose(0, 2, 1) @ test.reshape(
            len(i), 3 * cells, -1
        )
    return moments


def closed_trace_correction(model, even):
    """Enforce the exact reciprocal moment of closed gradients.

    A compact even stream E v and its constant ray current J v
    produce identical interior fields. Their two quadratures differ.
    Replace the latter moment by the former on this subspace only.
    Use the through-current inductance to project the apex currents
    onto J. The resulting map is real and frequency independent.
    """
    space = model["space"]
    n = np.asarray(space["trace_basis"].n)
    k = len(model["f"])
    if even.shape[0] != k:
        raise ValueError("Supply even columns of the assembled stream.")
    # U tests the sheet against the regular vacuum harmonics.
    # V tests the corresponding volume gradient against their
    # decaying continuation above the sheet.
    U = (space["trace_projection"] @ even) * ((n + 1) / (2 * n + 1))[:, None]
    V = np.zeros_like(U)
    gram = np.zeros((even.shape[1], even.shape[1]))
    lifts = []
    for leg in model["legs"][:2]:
        take = leg["w"] > 0
        foot = leg["foot"]
        K = (foot["stream"][take].reshape(-1, k) @ even).reshape(take.sum(), 2, -1)
        J = np.linalg.solve(foot["jump"][take], K)
        weighted = leg["w"][take, None, None] * leg["L"][take, :2, :2]
        lift = (weighted @ J).reshape(2 * take.sum(), -1).T
        trial = J.reshape(2 * take.sum(), -1)
        gram += lift @ trial
        V += leg["moments"][:, :2].reshape(len(trial), len(n)).T @ trial
        lifts.append(lift)
    scale = np.sqrt(gram.diagonal())
    dual = np.linalg.solve(gram / np.outer(scale, scale), (U - V).T / scale[:, None])
    return [(dual / scale[:, None]).T @ lift for lift in lifts]


def current_trace(model, solution, *, correction=None):
    """Recover regular magnetic potential coefficients at RI (A)."""
    space = model["space"]
    if "trace_basis" not in space:
        raise ValueError("Assemble with trace_modes to reconstruct from currents.")
    n = np.asarray(space["trace_basis"].n)
    chi = solution["z"][space["low"].shape[1] :]
    value = (n + 1) / (2 * n + 1) * (space["trace_projection"] @ chi)
    for leg, x in zip(model["legs"], solution["current"], strict=True):
        value += np.einsum("rik,ri->k", leg["moments"], x[leg["w"] > 0])
    if correction is not None:
        for leg, x, delta in zip(
            model["legs"][:2], solution["current"][:2], correction, strict=True
        ):
            value += delta @ x[leg["w"] > 0, :2].ravel()
    return value


def radial_columns(space, core, count):
    """Use fewer radial functions above the core degree.

    Use count=0 to omit the higher degrees. The full Legendre series
    is stored by radial index first. Keep the monopoles and cap tests.
    """
    from scipy.sparse import coo_matrix, eye, hstack

    n = np.asarray(space["basis"].n)
    r = space["radial"]
    width = space["low"].shape[1]
    if "surface_count" in space or not 0 <= count <= r + 1 or not 1 <= core <= n.max():
        raise ValueError("Start with a full radial basis and select its core and radial count.")
    ix = np.flatnonzero(n > core)
    rows = ix[:, None] + np.arange(r + 1) * len(n)
    keep = np.ones(width, bool)
    keep[rows] = False
    low = eye(width, format="csr")[:, keep]
    if count == 0 or not len(ix):
        return low
    top = space.get("arc_top", space["rm"]) / RI
    columns = radial_green(n[ix], top, r, count)
    col = np.arange(count * len(ix)).reshape(len(ix), 1, count)
    i, j = np.broadcast_arrays(rows[:, :, None], col)
    high = coo_matrix((columns.ravel(), (i.ravel(), j.ravel())), shape=(width, col.size))
    return hstack([low, high], format="csr")
