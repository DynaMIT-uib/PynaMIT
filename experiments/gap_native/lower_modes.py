"""Cold toroidal dipole line with a movable interior interface.

CPU experiment in SI. Let u be sine of magnetic latitude and v the
meridional voltage gradient dPhi/dL on a flux surface labelled by L.
Scale the equation for v by mu_0 R_E. Stiffness is then uniform and
the mass per unit u has units s². The observable is the conjugate
current per unit dL dphi at either end of the physical line.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0
from scipy.linalg import solve_banded
from scipy.sparse import block_diag, coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import eigsh, splu

from experiments.gap_native.boris_igrf import RE, RI

BE = 31.2e-6
PERIODS = np.array([10.0, 30.0, 60.0, 120.0, 600.0])


def dipole_weight(L, u, rho):
    """Return distributed inertia in s² for mass density in kg/m³."""
    r = L * (1 - u**2)
    return (L * RE) ** 2 * (mu_0 * rho * r**6 / BE**2 + (1 + 3 * u**2) / c**2)


def section(u, weight, order="full", *, residual=False):
    """Return stiffness and nodal inertia in a section of the line.

    Use linear elements with endpoint mass quadrature. Keep both
    terminal voltages in all cases. 'empty' omits inertia. Order
    zero puts the full mass on the static interpolation. Each
    additional order adds two internal displacement profiles from
    recursively solving the static problem for the inertial force.
    'full' keeps the distributed line. For a reduced section set
    residual=True to get the dual residual Gram matrix as well.
    """
    x, w = np.asarray(u, float), np.asarray(weight, float)
    h = np.diff(x)
    if (
        x.ndim != 1
        or len(x) < 2
        or w.shape != x.shape
        or not np.isfinite(h).all()
        or not np.isfinite(w).all()
        or np.min(h) <= 0
        or np.min(w) <= 0
    ):
        raise ValueError("Use increasing line coordinates and positive inertial weights.")
    d = x[-1] - x[0]
    K0 = np.array([[1.0, -1.0], [-1.0, 1.0]]) / d
    if residual and (not isinstance(order, (int, np.integer)) or 2 * order >= len(x) - 2):
        raise ValueError("Request a residual only for a reduced dynamic section.")
    if order == "empty":
        return csc_matrix(K0), csc_matrix((2, 2))
    mass = 0.5 * w * (np.r_[0, h] + np.r_[h, 0])
    diag = np.r_[0, 1 / h] + np.r_[1 / h, 0]
    if order == "full":
        K = diags((-1 / h, diag, -1 / h), [-1, 0, 1], format="csc")
        return K, diags(mass, format="csc")
    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("Use 'full', 'empty' or a nonnegative reduction order.")
    if 2 * order >= len(x) - 2:
        return section(x, w)

    t = (x - x[0]) / d
    basis = np.column_stack((1 - t, t))
    # Interior Green operator with both terminals held fixed.
    bands = np.stack((np.r_[0, -1 / h[1:-1]], diag[1:-1], np.r_[-1 / h[1:-1], 0]))
    if order:
        root = np.sqrt(mass[1:-1, None])
        latest = root * basis[1:-1]
        Q = np.empty((len(root), 0))
        for _ in range(order):
            y = root * solve_banded((1, 1), bands, root * latest)
            for _ in range(2):
                y -= Q @ (Q.T @ y)
            latest, _ = np.linalg.qr(y)
            Q = np.column_stack((Q, latest))
        basis = np.column_stack((basis[:, 0], np.pad(Q / root, ((1, 1), (0, 0))), basis[:, 1]))

    # Static and bubble slopes are orthogonal. Preserve the
    # exact zero-frequency stiffness even for a long fine mesh.
    K = np.zeros((basis.shape[1], basis.shape[1]))
    K[np.ix_([0, -1], [0, -1])] = K0
    dv = np.diff(basis[:, 1:-1], axis=0)
    K[1:-1, 1:-1] = dv.T @ (dv / h[:, None])
    M = basis.T @ (mass[:, None] * basis)
    if residual:
        # Compute the missed static deflection due to each basis
        # function's inertial force. Remove the represented modes.
        force = mass[1:-1, None] * basis[1:-1]
        E = solve_banded((1, 1), bands, force)
        if order:
            E -= basis[1:-1, 1:-1] @ np.linalg.solve(K[1:-1, 1:-1], M[1:-1])
        dE = np.diff(np.pad(E, ((1, 1), (0, 0))), axis=0)
        return K, M, dE.T @ (dE / h[:, None])
    return csc_matrix(K), csc_matrix(M)


def frequencies(parts, n=5):
    """Find line-tied modes in mHz by matching adjacent endpoints."""
    rows = []
    offset = 0
    for K, _ in parts:
        rows.append(np.arange(K.shape[0]) + offset)
        offset += K.shape[0] - 1
    nodes = np.concatenate(rows)
    P = coo_matrix((np.ones(len(nodes)), (np.arange(len(nodes)), nodes))).tocsc()[:, 1:-1]
    K, M = [(P.T @ block_diag(blocks) @ P).tocsc() for blocks in zip(*parts, strict=True)]
    # Deterministic start with both parities.
    omega2 = eigsh(
        K, k=n, M=M, sigma=0, v0=np.linspace(1.0, 2.0, K.shape[0]), return_eigenvectors=False
    )
    return np.sqrt(np.sort(omega2)) * 1000 / (2 * np.pi)


def admittance(parts, s):
    """Eliminate each span, then match current and voltage at cuts."""
    if not np.isfinite(s) or np.real(s) <= 0:
        raise ValueError("Use a causal frequency with Re(s)>0.")
    Y = None
    for K, M in parts:
        A = (K + s**2 * M).tocsc()
        Z = A[[0, -1], :][:, [0, -1]].toarray()
        if A.shape[0] > 2:
            edge = A[1:-1, :][:, [0, -1]].toarray()
            Z -= edge.T @ splu(A[1:-1, 1:-1]).solve(edge)
        if Y is None:
            Y = Z
        else:
            v = np.array([Y[0, 1], Z[0, 1]])
            Y = np.diag([Y[0, 0], Z[1, 1]]) - np.outer(v, v) / (Y[1, 1] + Z[0, 0])
    return Y / (s * mu_0 * RE)


def sheet_current(Y, L, pedersen):
    """Drive both ends by independent wind voltages and return A/V.

    Set Hall conductance to zero to isolate the toroidal system.
    The horizontal resistance is br²/Sigma_P and the horizontal
    area metric is 2 L |u_I|. Excitation grows from the past.
    """
    if not L > RI / RE or not np.isfinite(pedersen) or pedersen <= 0:
        raise ValueError("Require a positive load and an apex above the conducting shell.")
    foot = np.sqrt(1 - RI / (RE * L))
    br2 = 4 * foot**2 / (1 + 3 * foot**2)
    G = 2 * L * foot * pedersen / br2
    return np.linalg.solve(np.eye(2) + Y / G, Y)


def current(parts, L, periods=PERIODS, pedersen=5.0):
    """Return the loaded current response at each test period."""
    Y = np.array([admittance(parts, (1 + 2j * np.pi) / T) for T in periods])
    return sheet_current(Y, L, pedersen)


def bounded_current(legs, L, periods=PERIODS, pedersen=5.0):
    """Join reduced legs and bound current error in Frobenius norm.

    Each leg supplies K, M and the residual Gram at unit s². The
    bound controls reduction relative to the distributed mesh in
    exact arithmetic. It excludes mesh, profile and roundoff errors.
    """
    n = 1 + sum(len(K) - 1 for K, _, _ in legs)
    K, M, H = np.zeros((3, n, n))
    first = 0
    for stiffness, mass, gram in legs:
        span = slice(first, first + len(stiffness))
        K[span, span] += stiffness
        M[span, span] += mass
        H[span, span] += gram
        first += len(stiffness) - 1

    periods = np.asarray(periods, float)
    if periods.ndim != 1 or not np.all(np.isfinite(periods) & (periods > 0)):
        raise ValueError("Supply a positive period vector in seconds.")
    s = (1 + 2j * np.pi) / periods
    A = K + s[:, None, None] ** 2 * M
    X = np.empty((len(s), n, 2), complex)
    X[:, [0, -1]] = np.eye(2)
    X[:, 1:-1] = np.linalg.solve(A[:, 1:-1, 1:-1], -A[:, 1:-1][:, :, [0, -1]])
    Y = (A[:, [0, -1]] @ X) / (s[:, None, None] * mu_0 * RE)
    # Maximize |1+s²/lambda|^-1 over positive eigenvalues lambda.
    amplification = np.where(abs(s.imag) > s.real, abs(s) ** 2 / (2 * s.real * abs(s.imag)), 1.0)
    trace = np.real(np.sum(X.conj() * (H @ X), axis=(1, 2)))
    bound = amplification * abs(s) ** 3 * trace / (mu_0 * RE)
    return sheet_current(Y, L, pedersen), bound


def grid(L, cuts, cells):
    """Use the same physical nodes for all proposed cut positions."""
    bounds = np.r_[0.0, np.sqrt(1 - np.asarray(cuts)[::-1] / L), np.sqrt(1 - RI / (RE * L))]
    if np.min(np.diff(bounds)) <= 0:
        raise ValueError("Use increasing cuts strictly between the shell and apex.")
    counts = np.ceil(cells * np.diff(bounds) / bounds[-1]).astype(int)
    u = np.concatenate(
        [
            np.linspace(a, b, n, endpoint=False)
            for a, b, n in zip(bounds[:-1], bounds[1:], counts, strict=True)
        ]
        + [bounds[-1:]]
    )
    return np.r_[-u[:0:-1], u], np.cumsum(counts[::-1])[:-1]


def study(L, case, cells=1024):
    """Move a cut on a fixed dipole and compare spectra and forcing."""
    from experiments.gap_native.lower_density import mass_density

    cuts = np.array([1.1, 1.32, 1.5, 2.0, 2.5, 3.0])
    cuts = cuts[cuts < L]
    u, spans = grid(L, cuts, cells)
    rho = mass_density(L, L * (1 - u**2), case=case)
    w = dipole_weight(L, u, rho)
    direct = [section(u, w)]
    f0 = frequencies(direct)
    I0 = current(direct, L)
    errors = {}
    for rc, k in zip(cuts, spans, strict=True):
        upper = section(u[k:-k], w[k:-k])
        sweep = {}
        for method in ("empty", 0, 1, 2, 3, 4, "full"):
            parts = [
                section(u[: k + 1], w[: k + 1], method),
                upper,
                section(u[-k - 1 :], w[-k - 1 :], method),
            ]
            f = frequencies(parts)
            response = current(parts, L)
            sweep[str(method)] = dict(
                order_per_leg=parts[0][0].shape[0] - 2,
                relative_frequency=(f / f0 - 1).tolist(),
                relative_current=(
                    np.linalg.norm(response - I0, axis=(1, 2)) / np.linalg.norm(I0, axis=(1, 2))
                ).tolist(),
            )
        errors[str(rc)] = dict(
            flight_below_s=np.trapezoid(np.sqrt(w[: k + 1]), u[: k + 1]), methods=sweep
        )
    # Push the cut to the apex itself. Both halves are now below
    # the sphere. A common apex joins the physical terminal legs.
    n = len(u) // 2
    periods = np.geomspace(10.0, 600.0, 97)
    target = current(direct, L, periods)
    apex = {}
    for method in ("empty", 0, 1, 2, 3, 4, 5, 6, "full"):
        bound = None
        dynamic = isinstance(method, int)
        legs = [
            section(u[: n + 1], w[: n + 1], method, residual=dynamic),
            section(u[n:], w[n:], method, residual=dynamic),
        ]
        if dynamic:
            response, bound = bounded_current(legs, L, periods)
        else:
            response = current(legs, L, periods)
        err = np.linalg.norm(response - target, axis=(1, 2)) / np.linalg.norm(target, axis=(1, 2))
        apex[str(method)] = dict(
            max_relative_current=err.max(),
            period_at_max_s=periods[err.argmax()],
            max_relative_above_30s=err[periods >= 30].max(),
        )
        if bound is not None:
            norm = np.linalg.norm(response, axis=(1, 2))
            observed = np.linalg.norm(response - target, axis=(1, 2))
            if (observed > bound + 1e-8 * norm).any():
                raise ArithmeticError("The observed error exceeds the reduction bound.")
            apex[str(method)]["relative_bound"] = (
                float((bound / (norm - bound)).max()) if np.all(norm > bound) else None
            )
    return dict(
        L=L,
        apex=apex,
        case=case,
        cells=len(u) - 1,
        frequency_mHz=f0.tolist(),
        current_norm_S=np.linalg.norm(I0, axis=(1, 2)).tolist(),
        full_flight_s=np.trapezoid(np.sqrt(w), u),
        cuts=errors,
    )


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "output/gap-lower-inertia-2026-12-27"
    path.mkdir(parents=True, exist_ok=True)
    values = dict(
        periods_s=PERIODS.tolist(),
        lines=[study(L, case) for case in ["day", "night"] for L in [1.8, 2.4, 3.2, 3.7]],
        refinement=[study(2.4, case, 2048) for case in ["day", "night"]],
    )
    (path / "modes.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
