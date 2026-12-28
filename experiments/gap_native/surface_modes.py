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


def radial_projection(n, radius, jumps, source):
    """Exact scalar magnetic projection for one angular harmonic.

    Set z=log(r), u=√r ψ with r in RI units. Per unit angular norm
    the work operator is -u''+(n+1/2)²u with vacuum continuations.
    Supply nodal loads on u and constant cell loads per unit z.
    A constant load on u' adds opposite jumps at the cell ends.
    Return u at the nodes and its integrals over each cell. The
    first axis is radial, trailing axes are independent sources.
    This reference does not assemble the currents on a radial grid.
    """
    r = np.asarray(radius, dtype=float)
    q, f = np.asarray(jumps), np.asarray(source)
    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("Use a nonnegative spherical harmonic degree.")
    if (
        r.ndim != 1
        or len(r) < 2
        or not np.all(np.isfinite(r))
        or r[0] < 1
        or np.any(np.diff(r) <= 0)
    ):
        raise ValueError("Use increasing finite radii on or above RI.")
    if q.ndim == 0 or len(q) != len(r) or f.shape != q[1:].shape:
        raise ValueError("Supply a load at every node and in every cell.")
    a = n + 0.5
    h = np.log1p(np.diff(r) / r[:-1])
    decay = np.exp(-a * h)
    mass = -np.expm1(-a * h) / a

    # Convolve with exp(-a |z-z'|)/(2a) in two passes.
    u = np.array(q, dtype=np.result_type(float, q, f), copy=True)
    for indices, step in ((range(len(h)), 1), (range(len(h) - 1, -1, -1), -1)):
        carry = 0.0
        for i in indices:
            j = i if step == 1 else i + 1
            carry = decay[i] * (carry + q[j]) + mass[i] * f[i]
            u[j + step] += carry
    u /= 2 * a

    # Integrate the homogeneous interpolant and the exact cell
    # particular solution, including the subcell self interaction.
    w = np.tanh(a * h / 2) / a
    bubble = (h - 2 * w) / a**2
    small = a * h < 1e-3
    bubble[small] = h[small] ** 3 / 12 * (1 - (a * h[small]) ** 2 / 10)
    shape = (len(h),) + (1,) * (u.ndim - 1)
    return u, w.reshape(shape) * (u[:-1] + u[1:]) + bubble.reshape(shape) * f


def solid_profiles(n, r, count):
    """Free-space sheet response and radial moments above RI.

    With lengths in RI units the Green function of a spherical
    source has radial factor r_<^n / r_>^(n+1). The source at
    r=1 gives the first column. Further columns vanish there and
    resolve volume sources on the inverse-radius scale 1/(n+1).
    Return values and d/dr in moment-major order.
    """
    a = np.asarray(n) + 1
    r = np.asarray(r).reshape(-1, 1)
    z = a * (1 - 1 / r)
    p = [r ** (-a)]
    dp = [-a * p[0] / r]
    for j in range(1, count):
        dp.append((z * dp[-1] + (a / r**2) * p[-1]) / j)
        p.append(z * p[-1] / j)
    return np.concatenate(p, axis=1), np.concatenate(dp, axis=1)


def surface_space(space, maximum, count, *, kernel="polynomial"):
    """Retain full radial polynomials only at low angular degrees.

    The free-space option changes the radial trial and test functions,
    keeping all volume, sheet and vacuum terms in the same work form.
    """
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
    if kernel == "free_space":
        columns_n = None
        p, _ = solid_profiles(n[ix], [1.0, radius], count)
    elif kernel == "polynomial":
        columns_n = radial_green(n[ix], radius, space["radial"], count)
        p = (
            (legendre.legvander(np.array([1.0, -1.0]), space["radial"]) @ columns_n)
            .transpose(1, 2, 0)
            .reshape(2, -1)
        )
    else:
        raise ValueError("Choose a polynomial or free_space surface kernel.")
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
    if space["radial_green"] is None:
        p, dp = solid_profiles(np.asarray(space["basis"].n)[mask], r, count)
    else:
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


def shifted_green(c, degree):
    """Legendre series of (1-u)^(-1/2) on [-1,c] for separated sources.

    u=2 x·y/(x²+y²). Fix one upper bound c for both supports before
    differentiating. The generating function then converges even
    for points at the same radius. No fitted length enters.
    """
    if not -1 < c < 1 or not isinstance(degree, int) or degree < 2:
        raise ValueError("Supply separated supports and a degree of at least two.")
    t = (1 + c) / (3 - c + np.sqrt(8 * (1 - c)))
    return legendre.Legendre(2 * np.sqrt(t / (1 + c)) * t ** np.arange(degree + 1), domain=(-1, c))


def curl_kernel(x, y, series=None):
    """Magnetic kernels for disjoint x and y in RI units.

    For G=1/(4π|x-y|) or its shifted series return g=-grad_x G
    and M=tr(T) I - Tᵀ with T=grad_x grad_y G. The volume
    contribution follows by integrating curl_y h by parts in
    the vector potential before taking curl_x. Keeping both
    curls preserves the gradient nullspace at finite degree.
    """
    x, y = np.asarray(x), np.asarray(y)
    if series is None:
        d = x - y
        r2 = np.sum(d * d, axis=-1)
        if not np.all(r2 > 0):
            raise ValueError("The direct field requires disjoint supports.")
        k = 1 / (4 * np.pi * r2**1.5)
        M = (3 * k / r2)[..., None, None] * d[..., None, :] * d[..., :, None]
        return k[..., None] * d, M - k[..., None, None] * np.eye(3)

    D = np.sum(x * x, axis=-1) + np.sum(y * y, axis=-1)
    u = 2 * np.sum(x * y, axis=-1) / D
    if not np.all(u <= series.domain[1] + 16 * np.finfo(float).eps):
        raise ValueError("Source and target leave the separated interval.")
    F, dF, ddF = series(u), series.deriv()(u), series.deriv(2)(u)
    k = 1 / (4 * np.pi * D**1.5)
    g = (k * (F + 2 * u * dF))[..., None] * x - (k * 2 * dF)[..., None] * y
    # Differentiate G = F(u)/(4π√D). Build the transposed mixed
    # Hessian one component at a time to limit temporary storage.
    Tt = (2 * k * dF)[..., None, None] * np.eye(3)
    xx = (-6 * dF - 4 * u * ddF) * k / D
    xy = (3 * F + 12 * u * dF + 4 * u * u * ddF) * k / D
    yx = 4 * ddF * k / D
    for i in range(3):
        for j in range(3):
            Tt[..., j, i] += (
                xx * (x[..., i] * x[..., j] + y[..., i] * y[..., j])
                + xy * x[..., i] * y[..., j]
                + yx * y[..., i] * x[..., j]
            )
    return g, np.trace(Tt, axis1=-1, axis2=-2)[..., None, None] * np.eye(3) - Tt


def separated_field(targets, sources, dipoles, currents, series=None):
    """Sum M h + J × g with quadrature included in h and J.

    For a cap, h = w RI H_p dV and J consists of w RI Kχ dA
    at RI and w'(q) I^q t dℓ dq dφ throughout the volume.
    Use dimensionless measures and the outward unit tangent t.
    Last axis holds simultaneous right hand sides. Return RI H.
    """
    field = np.zeros(
        (len(targets), 3, currents.shape[-1]), dtype=np.result_type(float, currents, dipoles)
    )
    for start in range(0, len(sources), 2048):
        sl = slice(start, start + 2048)
        g, M = curl_kernel(targets[:, None], sources[sl], series)
        if dipoles is not None:
            field += (
                M.transpose(0, 2, 1, 3).reshape(len(targets) * 3, -1)
                @ dipoles[sl].reshape(-1, field.shape[-1])
            ).reshape(field.shape)
        for j in range(3):
            a, b = (j + 1) % 3, (j + 2) % 3
            field[:, j] += g[..., b] @ currents[sl, a] - g[..., a] @ currents[sl, b]
    return field


def solid_field(targets, sources, dipoles, currents, degree):
    """Solid-harmonic control for separated_field at RI.

    Use the same sources for the scalar potential of h and vector
    potential of J. The monopole produces a constant with zero field.
    This truncates the *measurement* independently of the solver.
    """
    from kompe import SphericalGrid

    from experiments.gap_native.global_fields import _axes
    from pynamit.simulation.electrodynamics.gap_volume import _basis_values

    if not np.allclose(np.linalg.norm(targets, axis=-1), 1) or np.any(
        np.linalg.norm(sources, axis=-1) < 1 - 1e-12
    ):
        raise ValueError("Use targets at RI and sources on or above RI.")
    basis = SHBasis(degree, degree)
    n = np.asarray(basis.n)
    coeff = np.zeros(
        (len(n), 4, currents.shape[-1]), dtype=np.result_type(float, currents, dipoles)
    )
    for start in range(0, len(sources), 1500):
        sl = slice(start, start + 1500)
        r = np.linalg.norm(sources[sl], axis=-1)
        theta, phi, axes = _axes(sources[sl] / r[:, None])
        y, dy = _basis_values(basis, SphericalGrid(theta=theta, phi=phi))
        w = r[:, None] ** (-n - 1) / (4 * np.pi)
        coeff[:, 1:] += ((y * w).T @ currents[sl].reshape(len(r), -1)).reshape(len(n), 3, -1)
        if dipoles is not None:
            h = axes @ dipoles[sl]
            for j, g in enumerate((-(n + 1) * y, dy[0], dy[1])):
                coeff[:, 0] += (g * w / r[:, None]).T @ h[:, j]
    theta, phi, axes = _axes(targets)
    y, dy = _basis_values(basis, SphericalGrid(theta=theta, phi=phi))
    grad = axes.swapaxes(-1, -2) @ np.stack((n * y, dy[0], dy[1]), axis=1)
    field = -grad @ coeff[:, 0]
    for j in range(3):
        a, b = (j + 1) % 3, (j + 2) % 3
        field[:, j] += grad[:, a] @ coeff[:, b + 1] - grad[:, b] @ coeff[:, a + 1]
    return field
