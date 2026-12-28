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


def shell_space(space, cells):
    """Nodal values of u=√r ψ and one unit-energy bubble per shell.

    For each harmonic the traces for the two vacuum energies use
    physical ψ. The independent cap functions keep their own radial
    order. The monopole is a radial field with no potential gauge.
    """
    k = len(space["basis"].n)
    top = space.get("arc_top", space["rm"]) / RI
    if isinstance(cells, (int, np.integer)) and cells > 0:
        edges = np.linspace(0, np.log(top), cells + 1)
    else:
        fractions = np.asarray(cells, dtype=float)
        if not (
            fractions.ndim == 1
            and fractions.size >= 2
            and fractions[0] == 0
            and fractions[-1] == 1
            and np.all(np.diff(fractions) > 0)
        ):
            raise ValueError(
                "Give a positive shell count or increasing log-radius fractions from 0 to 1."
            )
        edges = fractions * np.log(top)
        cells = len(edges) - 1
    m = (2 * cells + 1) * k + cells
    low = np.zeros((k, m))
    high = np.zeros_like(low)
    low[:, :k] = np.eye(k)
    high[:, cells * k : (cells + 1) * k] = np.eye(k) / np.sqrt(top)
    n = np.asarray(space["basis"].n)
    vacuum = (low.T * space["inner"]) @ low + (
        high.T * (top * (n + 1) * 4 * np.pi / (2 * n + 1))
    ) @ high
    return dict(
        space,
        low=low,
        high=high,
        vacuum=vacuum,
        shell_edges=edges,
        shell_mass=(np.zeros((cells, k + 1, k + 1)), np.zeros((cells, k, k))),
    )


def shell_loads(space, r, theta, phi, measure, ends=None):
    """Integrate the radial and angular loads before applying G.

    Distribute a finite ray cell by overlap in apex angle. Each
    weighted sample represents its complete volume, including the
    vacuum remainder above any shaped termination. Accumulate the
    two angular Gram matrices for each shell on this same measure.
    """
    from kompe import SphericalGrid

    from pynamit.simulation.electrodynamics.gap_volume import _basis_values

    edges = space["shell_edges"]
    cells = len(edges) - 1
    y, dy = _basis_values(space["basis"], SphericalGrid(theta=theta.ravel(), phi=phi.ravel()))
    k = y.shape[1]
    rho = r.ravel() ** -1.5
    radial = np.column_stack((rho, rho[:, None] * y))
    tangent = (dy * rho[None, :, None]).transpose(1, 0, 2)
    if ends is None:
        # Gauss samples in the source-free region beyond the legs.
        index = np.searchsorted(edges[1:-1], np.log(r.ravel()))
        fraction = np.arange(cells) == index[:, None]
    else:
        # The integration measure is in apex angle β. With
        # r=L cos²β this retains the square root at a turning point.
        knots, apex = ends
        arg = edges[None, :] - np.log(apex[:, None] / RI)
        beta = np.arcsin(np.sqrt(-np.expm1(np.minimum(0.0, arg))))
        u = np.clip(
            (knots[:, :-1, None] - beta[:, None, :]) / (knots[:, :-1, None] - knots[:, 1:, None]),
            0.0,
            1.0,
        )
        u[..., 0] = 0.0
        u[..., -1] = 1.0
        fraction = np.diff(u, axis=2).reshape(-1, cells)
    masses = space["shell_mass"]
    loads = np.zeros((len(y), 3, space["low"].shape[1]))
    for j in range(cells):
        i = np.flatnonzero(fraction[:, j])
        if len(i) == 0:
            continue
        alpha = fraction[i, j, None]
        w = alpha * measure.ravel()[i, None]
        scalar, vector = radial[i], tangent[i]
        masses[0][j] += scalar.T @ (w * scalar)
        masses[1][j] += vector.reshape(-1, k).T @ (w[:, None] * vector).reshape(-1, k)
        left = j * (2 * k + 1)
        loads[i, 0, left : left + k + 1] = alpha * scalar
        loads[i, 1:, left + k + 1 : left + 2 * k + 1] = alpha[:, None] * vector
    return loads.reshape(*r.shape, 3, -1)


def shell_work(space, p):
    """Keep cap cross terms. Shell self work is assembled separately."""
    m = space["low"].shape[1]
    gram = np.zeros((p.shape[1], p.shape[1]))
    gram[:, m:] = p.T @ p[:, m:]
    gram[m:, :m] = gram[:m, m:].T
    return gram


def _bubble_work(a, d):
    """Dirichlet work of the zero-trace solution to unit forcing."""
    x = d * a
    beta = (d - 2 * np.tanh(x / 2) / a) / a**2
    return np.where(x < 1e-3, d**3 / 12 * (1 - x * x / 10), beta)


def shell_profiles(n, left, right, z):
    """Evaluate the radial and angular gradient factors at z = log(r).

    Columns interpolate u = sqrt(r) psi at the left and right nodes
    and the unit-work, zero-trace solution for a constant source.
    The common factor r^(-3/2) is included. Units of r are RI.
    """
    a = np.asarray(n) + 0.5
    d = right - left
    x = d * a
    v = (z[..., None] - left) * a
    # Write the particular solution as a product to avoid cancellation
    # near the endpoints. Use the same norm as in shell_forms.
    scale = np.cosh(x / 2) * a * np.sqrt(_bubble_work(a, d))
    value = np.stack(
        (
            np.sinh(x - v) / np.sinh(x),
            np.sinh(v) / np.sinh(x),
            2 * np.sinh(v / 2) * np.sinh((x - v) / 2) / (a * scale),
        ),
        axis=1,
    )
    derivative = np.stack(
        (
            -a * np.cosh(x - v) / np.sinh(x),
            a * np.cosh(v) / np.sinh(x),
            np.sinh(x / 2 - v) / scale,
        ),
        axis=1,
    )
    rho = np.exp(-1.5 * z[:, None, None])
    return rho * (derivative - 0.5 * value), rho * value


def direct_shell_work(space, theta, phi, measure, *, ray=None, radius=None):
    """Accumulate the Green gradient Gram and linear-current moments.

    Each ray cell is split at the exact shell crossings in apex angle.
    Hold the chart tensors and angular harmonics at the native midpoint
    as in the line self work. Resolve r along the cell. Return the
    mean, the moment against the unit linear polynomial and the Gram.
    Vacuum samples have given radii and no linear current.

    Only the two endpoints, the bubble and one radial monopole of
    a single shell overlap at any sample. Keep this sparsity when
    forming the Gram. Cap cross work uses the mean in shell_work.
    """
    from kompe import SphericalGrid

    from pynamit.simulation.electrodynamics.gap_volume import _basis_values

    edges = space["shell_edges"]
    n = np.asarray(space["basis"].n)
    k = len(n)
    cells = len(edges) - 1
    m = space["low"].shape[1]
    y, dy = _basis_values(space["basis"], SphericalGrid(theta=theta.ravel(), phi=phi.ravel()))
    tangent = dy.transpose(1, 0, 2)
    mean = np.zeros((len(y), 3, m))
    linear = None if ray is None else np.zeros((len(y), 3, m))
    mass = np.zeros((m, m))
    if ray is None:
        z = np.log(radius.ravel())
        bins = np.searchsorted(edges[1:-1], z)
    else:
        knots, apex, start, stop = ray
        length = knots[:, :-1] - knots[:, 1:]
        angle = knots[:, :-1].ravel()
        top = np.log(apex / RI)
        beta = np.arcsin(np.sqrt(-np.expm1(np.minimum(0, edges[None, :] - top[:, None]))))
        u = (knots[:, :-1, None] - beta[:, None, :]) / length[..., None]
        u[..., 0] = 0
        u[..., -1] = 1
        start, stop = np.broadcast_arrays(start, stop, length)[:2]
        bounds = np.clip(u, start[..., None], stop[..., None]).reshape(-1, cells + 1)
        center = ((start + stop) / 2).ravel()
        width = (stop - start).ravel()
        nodes, weights = space["shell_rule"]
    for j, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if ray is None:
            i = np.flatnonzero(bins == j)
        else:
            i = np.flatnonzero(bounds[:, j + 1] > bounds[:, j])
        if not len(i):
            continue
        cols = np.r_[
            np.arange(j * k, (j + 2) * k),
            np.arange((cells + 1 + j) * k, (cells + 2 + j) * k),
            (2 * cells + 1) * k + j,
        ]
        if ray is None:
            log_r = z[i, None]
            w = np.ones_like(log_r)
        else:
            part = bounds[i, j + 1] - bounds[i, j]
            t = bounds[i, j, None] + part[:, None] * nodes
            w = (part / width[i])[:, None] * weights
            beta_q = angle[i, None] - length.ravel()[i, None] * t
            log_r = top[i // length.shape[1], None] + 2 * np.log(np.cos(beta_q))
            p = np.sqrt(12) * (center[i, None] - t) / width[i, None]
        gram = np.zeros((len(cols), len(cols)))
        # Sub-batch the moment products. A full 3D tensor on every
        # quadrature node would dwarf the condensed system.
        for q in range(log_r.shape[1]):
            zq = log_r[:, q]
            r, h = shell_profiles(n, left, right, zq)
            field = np.zeros((len(i), 3, len(cols)))
            field[:, 0, :-1] = (r * y[i, None, :]).reshape(len(i), -1)
            field[:, 1:, :-1] = (h[:, None] * tangent[i, :, None, :]).reshape(len(i), 2, -1)
            field[:, 0, -1] = np.exp(-1.5 * zq)
            if ray is not None:
                weighted = w[:, q, None, None] * field
                mean[i[:, None], :, cols] += weighted.transpose(0, 2, 1)
                linear[i[:, None], :, cols] += (weighted * p[:, q, None, None]).transpose(0, 2, 1)
            else:
                mean[i[:, None], :, cols] = field.transpose(0, 2, 1)
            sw = np.sqrt(w[:, q] * measure.ravel()[i])
            trial = (field * sw[:, None, None]).reshape(-1, len(cols))
            gram += trial.T @ trial
        mass[np.ix_(cols, cols)] += gram
    return mean.reshape(*theta.shape, 3, m), linear, mass


def shell_forms(n, edges):
    """Exact Dirichlet work and mean tests for the radial inverse.

    Node block is the inverse of exp(-a|z-z'|)/(2a). Bubble
    amplitude is normalized to unit work per unit angular norm.
    Include the mean radial derivative and both end conditions.
    """
    a = n + 0.5
    d = np.diff(edges)[:, None]
    x = d * a
    w = np.tanh(x / 2) / a
    beta = _bubble_work(a, d)
    area = np.stack((w, w, np.sqrt(beta)), axis=-1)
    mean = area / d[..., None]
    radial = np.array([-1.0, 1.0, 0.0]) / d[..., None] - 0.5 * mean
    diag = a / np.tanh(x)
    off = -a / np.sinh(x)
    return diag, off, radial, mean


def finish_shells(space, H, legs):
    """Apply the same work-conjugate map to all loads and tests.

    QR in the sampled shell measure restores the spherical norms.
    The exact gradient work bounds the work of its shell means by
    Jensen's inequality. This prevents an angular quadrature error
    from producing negative magnetic energy in a near gauge mode.
    """
    from kompe.constants import MU0
    from scipy.linalg import solve_triangular

    base = space.get("base", space)
    edges = base["shell_edges"]
    n = np.asarray(base["basis"].n)
    norm = 4 * np.pi / (2 * n + 1)
    k = len(n)
    cells = len(edges) - 1
    m = base["low"].shape[1]
    diag, off, radial, mean = shell_forms(n, edges)
    unit = MU0 * RI
    # Existing H carries both vacuum continuations, the stream and
    # all cap cross work. Replace only the geographic self block.
    H[:m, :m] = 0.0
    ids = np.arange(k)
    H[ids, ids] = H[cells * k + ids, cells * k + ids] = unit * norm * (n + 0.5)
    mass_r, mass_t = base["shell_mass"]
    order = np.argsort(n, kind="stable")

    def normalize(G, expected, ix):
        L = np.linalg.cholesky(G[np.ix_(ix, ix)])
        inverse = solve_triangular(L.T, np.diag(np.sqrt(expected[ix])), lower=False)
        return inverse[np.ix_(ix.argsort(), ix.argsort())]

    # Each shell sees exactly two adjacent nodes, its own bubble
    # and its own radial monopole. Convert small blocks in place.
    transforms = []
    for j, d in enumerate(np.diff(edges)):
        left = j * k + ids
        right = left + k
        bubble = (cells + 1 + j) * k + ids
        mono = (2 * cells + 1) * k + j
        for idx in [left, right]:
            H[idx, idx] += unit * norm * diag[j]
        H[left, right] = H[right, left] = unit * norm * off[j]
        H[bubble, bubble] = unit * norm
        H[mono, mono] = unit * 4 * np.pi * d
        R = normalize(mass_r[j], d * np.r_[4 * np.pi, norm], np.r_[0, order + 1])
        T = normalize(mass_t[j], d * norm * n * (n + 1), order)
        transforms.append((R, T))

    def convert(block):
        for i in range(0, len(block), 64):
            chunk = block[i : i + 64]
            raw = chunk[..., : cells * (2 * k + 1)].copy().reshape(-1, cells, 2 * k + 1)
            dest = np.zeros((len(raw), m))
            for j, (R, T) in enumerate(transforms):
                a = raw[:, j, : k + 1] @ R
                b = raw[:, j, k + 1 :] @ T
                dest[:, (2 * cells + 1) * k + j] = a[:, 0]
                for node, col in enumerate((j, j + 1, cells + 1 + j)):
                    dest[:, col * k : (col + 1) * k] += (
                        a[:, 1:] * radial[j, :, node] + b * mean[j, :, node]
                    )
            chunk[..., :m] = dest.reshape(*chunk.shape[:-1], m)

    # Only volume cross work needs conversion. The endpoint cross
    # terms already use ψ, and must stay in the nodal coordinates.
    for leg in legs:
        convert(leg["B"])
        if leg["spans"] is not None:
            for _, B, _ in leg["spans"]:
                convert(B)
    width = space["low"].shape[1]
    if width > m:
        vacuum = unit * space["vacuum"][m:, :m]
        cross = H[m:width, :m]
        cross -= vacuum
        convert(cross)
        cross += vacuum
        H[:m, m:width] = cross.T
    base.pop("shell_mass")
    space.pop("shell_mass", None)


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
