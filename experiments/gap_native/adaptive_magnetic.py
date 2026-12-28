"""Resolve missing magnetic work in the whole-line response.

A ray-current solution restricted to a coarse magnetic space generally
leaves a gradient in the complementary space. Test its work against
the full Green operator before selecting any new columns. No reference
current, FAC map or spatial smoothing scale is used in the selection.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve_triangular
from scipy.sparse import block_diag, coo_matrix, eye

from experiments.gap_native.surface_modes import _bubble_work, shell_profiles


def nested_magnetic(space, degree, *, stride=2):
    """Embed a smaller direct shell basis on the same quadrature.

    Keep all cap gradients. A parent spans stride adjacent shells
    whose widths need not agree. The independent sheet coordinates
    are not included in this matrix.
    """
    base = space.get("base", space)
    if "shell_rule" not in base:
        raise ValueError("Use direct shell integration for a nested magnetic space.")
    edges = base["shell_edges"]
    count = len(edges) - 1
    n = np.asarray(base["basis"].n)
    if not isinstance(degree, int) or not 1 <= degree <= n.max():
        raise ValueError("Choose a positive degree within the assembled space.")
    ids = np.flatnonzero(n <= degree)
    k = len(n)
    if not isinstance(stride, int) or stride < 1 or count % stride:
        raise ValueError("Use an integral number of fine shells per parent.")
    width = base["low"].shape[1]
    q = count // stride
    indices = np.arange(len(ids))
    row, col, val = [], [], []

    def put(i, j, x):
        row.extend(i * k + ids)
        col.extend(j * len(ids) + indices)
        val.extend(np.broadcast_to(x, ids.shape))

    for j in range(q + 1):
        put(stride * j, j, 1.0)
    for j in range(q):
        offset = stride * j
        knots = edges[offset : offset + stride + 1]
        left, right = knots[0], knots[-1]
        # Interpolate u = sqrt(r) psi, undoing the gradient scale.
        for child, z in enumerate(knots[1:-1], 1):
            _, profiles = shell_profiles(n[ids], left, right, np.array([z]))
            for a, x in zip((j, j + 1, q + 1 + j), profiles[0], strict=True):
                put(offset + child, a, np.exp(1.5 * z) * x)
        # The physical source is constant on the parent. Distribute
        # its unit-work coefficient, including each child's norm.
        alpha = n[ids] + 0.5
        norm = _bubble_work(alpha, right - left)
        for child, d in enumerate(np.diff(knots)):
            put(count + 1 + offset + child, q + 1 + j, np.sqrt(_bubble_work(alpha, d) / norm))
            row.append((2 * count + 1) * k + offset + child)
            col.append((2 * q + 1) * len(ids) + j)
            val.append(1.0)
    P = coo_matrix((val, (row, col)), shape=(width, (2 * q + 1) * len(ids) + q))
    cap = space["low"].shape[1] - width
    return block_diag((P, eye(cap)), format="csc")


def enrich(gram, trial, columns, rhs, apply, *, steps, rtol=1e-9):
    """Enrich the gradient tests by exact frozen-current corrections.

    Columns are the full rows of A [trial, sheet], after dividing
    magnetic equations by the Laplace frequency. apply(D) evaluates
    A [D, 0] on demand. The inverse metric of the remaining magnetic
    load gives the gradient work missing at the current iterate.
    Yield the step, coefficients, relative dual residual and all real
    enrichment vectors. No extra current or sheet tests are removed.
    """
    if not isinstance(steps, int) or steps < 0 or not 0 < rtol < 1:
        raise ValueError("Use nonnegative steps and 0 < rtol < 1.")
    if np.iscomplexobj(trial):
        raise ValueError("Use real magnetic columns for reciprocal work.")
    m = len(gram)
    P = block_diag((trial, eye(len(rhs) - m)), format="csr")
    if columns.shape != P.shape:
        raise ValueError("Inconsistent projected load matrix.")
    coarse = P.T @ columns
    scale = np.sqrt(abs(coarse.diagonal()))
    factor = lu_factor(coarse / np.outer(scale, scale))

    def eliminate(load):
        return lu_solve(factor, (P.T @ load) / scale[:, None]) / scale[:, None]

    x = eliminate(rhs[:, None])[:, 0]
    base = P @ x
    residual = rhs[:m] - columns[:m] @ x
    lower = np.linalg.cholesky(gram)
    remaining = m - trial.shape[1]
    vectors = np.empty((m, 0))
    lifted = np.empty((len(rhs), 0), complex)
    actions = np.empty((m, 0), complex)
    z = base
    g = residual
    for step in range(steps + 1):
        # For W=L^-1 and H=L L.T the pair spans Re, Im of W g.
        # Its Euclidean norm is the missing work's square root.
        pair = solve_triangular(lower, np.column_stack((g.real, g.imag)), lower=True)
        norm = np.linalg.norm(pair)
        if step == 0:
            initial = norm
        relative = norm / initial if initial and m > trial.shape[1] else 0.0
        yield step, z, relative, vectors
        if step == steps or relative <= rtol or not remaining:
            return
        u, singular, _ = np.linalg.svd(pair, full_matrices=False)
        # A real forcing may give only one independent phase.
        rank = min(remaining, np.count_nonzero(singular > singular[0] * 1e-10))
        remaining -= rank
        new = solve_triangular(lower, u[:, :rank], lower=True, trans=1)
        action = apply(new)
        # Eliminate coarse feedback with the original LU. Hall
        # currents preclude inferring either cross block by symmetry.
        c = eliminate(action)
        adjusted = -(P @ c)
        adjusted[:m] += new
        lifted = np.column_stack((lifted, adjusted))
        actions = np.column_stack((actions, action[:m] - columns[:m] @ c))
        vectors = np.column_stack((vectors, new))
        coeff = np.linalg.solve(vectors.T @ actions, vectors.T @ residual)
        z = base + lifted @ coeff
        g = residual - actions @ coeff


def coupled_columns(model, s, delay, trial, *, include_sheet, columns=384):
    """Return the response to just the requested real magnetic tests.

    Include all sheet columns and the drive for the initial solve.
    Divide the magnetic rows by s, so their residual is a magnetic
    work test. The nonmagnetic rows retain the Hall and delay terms.
    """
    from experiments.gap_native.global_induction import _ray_responses

    s = complex(s)
    m, k = trial.shape
    width = k + (len(model["f"]) if include_sheet else 0)
    matrix = np.empty((len(model["H"]), width), complex)
    matrix[:, :k] = model["H"][:, :m] @ trial
    matrix[m:, :k] *= s
    rhs = np.r_[np.zeros(m), model["f"]].astype(complex)
    if include_sheet:
        matrix[:, k:] = model["H"][:, m:]
        matrix[m:, k:] *= s
        matrix[m:, k:] += model["R"]
    # Contract only the new columns. The tests still span the
    # entire target space, including every omitted harmonic.
    reduced = []
    for leg in model["legs"]:
        B = leg["B"]
        reduced.append((B.reshape(-1, m) @ trial).reshape(*B.shape[:2], k))
    for i in range(0, width, columns):
        j = min(width, i + columns)
        stream = slice(max(0, i - k), max(0, j - k))
        legs = [
            dict(leg, B=b[:, :, i:j], forward=leg["forward"][:, :, stream])
            for leg, b in zip(model["legs"], reduced, strict=True)
        ]
        response, _, _ = _ray_responses(model, legs, s, delay)
        for leg, x in zip(model["legs"], response, strict=True):
            y = (x * leg["w"][:, None, None]).reshape(-1, j - i + 1).view(float)
            for rows, test in (
                (slice(0, m), leg["B"]),
                (slice(m, None), leg["back"].swapaxes(-1, -2)),
            ):
                work = (test.reshape(len(y), -1).T @ y).view(complex)
                matrix[rows, i:j] -= work[:, :-1]
                if i == 0:
                    rhs[rows] -= work[:, -1]
    return matrix, rhs


def adaptive_states(model, s, delay, degree, *, steps, rtol=1e-4, stride=2):
    """Yield selected Galerkin solutions without full condensation.

    Stop when the frozen-current correction in magnetic norm has
    fallen to rtol times its starting value or steps are exhausted.
    The residual is a basis diagnostic, not an FAC error bound.
    """
    from experiments.gap_native.current_green import _active

    if np.ndim(s) or not np.isfinite(s) or s.real <= 0:
        raise ValueError("Supply a finite Laplace point with positive real part.")
    if model["sound"] is not None or any("reference" in leg for leg in model["legs"]):
        raise ValueError("Use cold rays with a prescribed incident wave.")
    if delay is not None and np.shape(delay) != model["legs"][2]["w"].shape:
        raise ValueError("Supply one delay per terminal ray.")
    if "arc_top" in model["space"] and delay is None:
        raise ValueError("Supply the residual delay for the matched legs.")
    P = nested_magnetic(model["space"], degree, stride=stride)
    m = P.shape[0]
    active, active_delay = _active(model, delay)
    initial, rhs = coupled_columns(active, s, active_delay, P, include_sheet=True)

    def apply(directions):
        return coupled_columns(active, s, active_delay, directions, include_sheet=False)[0]

    yield from enrich(model["H"][:m, :m], P, initial, rhs, apply, steps=steps, rtol=rtol)
