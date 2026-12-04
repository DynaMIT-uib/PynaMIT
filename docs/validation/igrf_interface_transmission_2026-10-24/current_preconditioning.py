"""Current-work preconditioners, without changing physical equations.

The Schur inverse uses boundary-source maps in stable current
coordinates and weakly equilibrates the free boundary potentials.
Longitude averaging is ONLY in this inverse, not the physical work.
The older overlapping inverse is retained for archived comparisons.
"""

import numpy as np
from scipy.linalg import (
    cho_solve_banded,
    cholesky_banded,
    lu_factor,
    lu_solve,
    qr,
    solve_banded,
    solve_triangular,
)
from scipy.sparse import csc_array, diags_array, eye, kron
from scipy.sparse.linalg import LinearOperator, splu


def poisson_modes(scalar, maximum_order):
    """Factor each longitude-averaged scalar Poisson block once.

    Return its lower band Cholesky factor and fixed gauge/pole nodes.
    The actual boundary operator retains longitude coupling and shear.
    """
    B, Bq = scalar.B, scalar.Bq
    gq = np.sum(scalar.weights * np.sum(scalar.dual[..., 0, :] ** 2, axis=-1), axis=1)
    gv = np.sum(scalar.weights * np.sum(scalar.dual[..., 1, :] ** 2, axis=-1), axis=1)
    meridian = Bq.T @ Bq.multiply(gq[:, None])
    longitude = B.T @ B.multiply(gv[:, None])
    for order in range(maximum_order + 1):
        norm = 0.5 if order else 1.0
        matrix = (norm * (meridian + order**2 * longitude)).tocoo()
        band = np.zeros((scalar.degree + 1, scalar.nodes))
        lower = matrix.row >= matrix.col
        band[matrix.row[lower] - matrix.col[lower], matrix.col[lower]] = matrix.data[lower]
        fixed = [0, scalar.nodes - 1] if order else [0]
        for index in fixed:
            band[:, index] = 0
            offsets = np.arange(1, min(index + 1, len(band)))
            band[offsets, index - offsets] = 0
            band[0, index] = 1.0
        yield cholesky_banded(band, lower=True, overwrite_ab=True), fixed


def current_schur_inverse(basis, boundaries, tensors):
    """Approximate current work after weak free-potential equilibration.

    Keep CF source currents and eliminate independent DF scalars in
    each longitude-averaged physical load block. Tied DF currents are
    in the free scalar space of this approximation. Nothing is removed
    from the actual current maps, work operator or magnetic energy.

    QR of the positive CF source norm stabilizes the small Schur
    factors. Hall terms remain nonsymmetric; the grazing load is never
    inverted pointwise. Impose the exact net-current constraint by a
    rank-one KKT correction. Return the scaled inverse, positive row
    scales and condition numbers of the whitened Schur blocks.
    """
    maximum_order = max(basis.closed[1], basis.cap[1])
    groups = [basis.mode_indices(m) for m in range(maximum_order + 1)]
    prepared = []
    for boundary, tensor in zip(boundaries, tensors, strict=True):
        if boundary.count != basis.primitive_count:
            raise ValueError("Use primitive source maps before enforcing current balance.")
        form = boundary.form
        cf = form.dual
        df = np.cross(form.normal[:, :, None], cf)
        blocks = {}
        for a, X in enumerate((cf, df)):
            for b, Y in enumerate((cf, df)):
                metric = np.einsum("qvac,qvcd,qvbd,qv->qab", X, tensor, Y, form.weights)
                blocks[a, b] = (
                    form.Bq.T @ form.Bq.multiply(metric[:, 0, 0, None]),
                    form.Bq.T @ form.B.multiply(metric[:, 0, 1, None]),
                    form.B.T @ form.Bq.multiply(metric[:, 1, 0, None]),
                    form.B.T @ form.B.multiply(metric[:, 1, 1, None]),
                )
        normal_power = np.einsum("qvc,qvcd,qvd->qv", form.normal, tensor, form.normal)
        resistance = np.sum(
            form.weights * (np.trace(tensor, axis1=-2, axis2=-1) - normal_power)
        ) / (2 * form.weights.sum())
        if not np.isfinite(resistance) or resistance <= 0:
            raise ValueError("The mean tangential dissipative load must be positive.")
        prepared.append(
            (
                boundary,
                blocks,
                resistance,
                form.B.T @ form.weights.sum(axis=1),
                poisson_modes(form, maximum_order),
            )
        )
    factors, conditions = [], []
    diagonal = np.zeros(basis.primitive_count)
    anchor_column = np.zeros(basis.primitive_count)
    # Retain only small factors; source fields and scalar blocks for a
    # longitude order are released before preparing the next order.
    for order, indices in enumerate(groups):
        phases = [0] if order == 0 else [2 * order - 1, 2 * order]
        norm = 0.5 if order else 1.0
        identity = eye(len(phases), format="csc")
        D = csc_array([[0.0]]) if order == 0 else csc_array([[0.0, order], [-order, 0.0]])
        columns, physics = [], []
        for boundary, blocks, resistance, mass, poisson in prepared:
            form = boundary.form
            factor, fixed = next(poisson)
            scalar_phases = [0] if order == 0 else [order, (form.width - 1) // 2 + order]
            rhs = np.zeros((form.nodes, len(phases), len(indices)))
            for part, _, P, V, W, C, B in boundary.volume:
                if part != 0 or phases[-1] >= V.shape[1]:
                    continue
                for j, phase in enumerate(phases):
                    rows = np.arange(P.shape[1]) * V.shape[1] + phase
                    profile = P[..., 0 if P.shape[2] == 1 else phase]
                    source = (norm * W.sum(axis=1))[:, None] * (
                        profile @ C[rows][:, indices].toarray()
                    )
                    rhs[:, j] += B.T @ source
            for part, chart, q, profile, C in boundary.lines:
                if part != 0:
                    continue
                trace = (form.V[:, scalar_phases].T @ profile) @ C[:, indices]
                patch = form.charts.index(chart)
                rows = patch * (form.local_count - 1) + np.arange(form.local_count)
                if patch < len(form.charts) // 2:
                    rows = rows[::-1]
                rhs[rows] += form.bases[patch](q)[:, None, None] * trace
            if order == 0:
                rhs -= mass[:, None, None] * (rhs.sum(axis=0) / boundary.area)[None]
            rhs[fixed] = 0
            rhs = rhs.reshape(form.nodes, -1)
            whitened = solve_banded((form.degree, 0), factor, rhs)
            columns.append(np.sqrt(resistance) * whitened.reshape(-1, len(indices)))
            phi = cho_solve_banded((factor, True), rhs).reshape(-1, len(indices))
            load = {
                key: (
                    norm * (kron(qq, identity) + kron(qv, D) + kron(vq, D.T) + kron(vv, D.T @ D))
                ).tocsc()
                for key, (qq, qv, vq, vv) in blocks.items()
            }
            free = np.setdiff1d(
                np.arange(form.nodes * len(phases)),
                (np.asarray(fixed)[:, None] * len(phases) + np.arange(len(phases))).ravel(),
            )
            physics.append(
                (
                    phi,
                    load[0, 0],
                    load[0, 1][:, free],
                    load[1, 0][free],
                    splu(load[1, 1][free][:, free]),
                )
            )
        R = qr(np.vstack(columns), mode="economic")[1]
        rank_tolerance = np.finfo(R.dtype).eps * max(R.shape) * np.linalg.norm(R, ord=np.inf)
        if R.shape != (len(indices), len(indices)) or np.any(np.abs(np.diag(R)) <= rank_tolerance):
            raise np.linalg.LinAlgError(
                f"Source space aliases distinct FAC/sheet modes at longitude order {order}; "
                "refine the source representation before solving."
            )
        S = np.zeros_like(R)
        for phi, Kcc, Kcd, Kdc, Kdd in physics:
            phi = solve_triangular(R.T, phi.T, lower=True).T
            chi = -Kdd.solve(Kdc @ phi)
            S += phi.T @ (Kcc @ phi + Kcd @ chi)
        factors.append((R, lu_factor(S)))
        conditions.append(float(np.linalg.cond(S)))
        diagonal[indices] = np.sum(R * R, axis=0)
        if basis.anchor in indices:
            anchor_column[indices] = R.T @ R[:, np.flatnonzero(indices == basis.anchor)[0]]

    def primitive_solve(value):
        result = np.empty_like(value)
        for indices, (R, LU) in zip(groups, factors, strict=True):
            result[indices] = solve_triangular(
                R, lu_solve(LU, solve_triangular(R.T, value[indices], lower=True))
            )
        return result

    flux = basis.net_flux
    balance = primitive_solve(flux)
    normalization = flux @ balance
    anchor = -flux[basis.keep] / flux[basis.anchor]
    scale = np.sqrt(
        diagonal[basis.keep]
        + 2 * anchor * anchor_column[basis.keep]
        + anchor**2 * diagonal[basis.anchor]
    )
    if (
        not np.isfinite(normalization)
        or normalization <= 0
        or np.any(~np.isfinite(scale) | (scale <= 0))
    ):
        raise np.linalg.LinAlgError("The constrained current Schur form must be coercive.")

    def solve(value):
        rhs = np.zeros(basis.primitive_count)
        rhs[basis.keep] = scale * np.asarray(value).reshape(-1)
        result = primitive_solve(rhs)
        result -= balance * ((flux @ result) / normalization)
        return scale * result[basis.keep]

    return LinearOperator((basis.count, basis.count), dtype=float, matvec=solve), scale, conditions


def current_preconditioner(scalar, polynomial, measure, m, resistance, *, logarithmic=None):
    """Invert a longitude-averaged Poisson current-energy form.

    Each Fourier pair shares a small source block F_m.T L_m^-1 F_m.
    ``logarithmic=(integrated_measure, maximum_order)`` appends the
    retained log currents after the polynomial/Fourier coordinates.
    Their singular source measure already includes product quadrature.
    QR of L_m^-1/2 F_m avoids squaring the factorization's conditioning;
    no direction, singular value or physical equation is discarded.
    Longitude coupling and metric shear are omitted ONLY here.
    """
    B = scalar.B
    F = B.T @ (measure.sum(axis=1)[:, None] * polynomial)
    log_m = -1 if logarithmic is None else logarithmic[1]
    if not -1 <= log_m <= m:
        raise ValueError("Resolve every logarithmic current order in the inverse.")
    if logarithmic is not None:
        F = np.column_stack((F, B.T @ logarithmic[0].sum(axis=1)))
    factors, conditions = [], []
    for order, (factor, fixed) in enumerate(poisson_modes(scalar, m)):
        angular_norm = 0.5 if order else 1.0
        rhs = angular_norm * F[:, : polynomial.shape[1] + (order <= log_m)]
        rhs[fixed] = 0
        currents = np.sqrt(resistance) * solve_banded((scalar.degree, 0), factor, rhs)
        R = qr(currents, mode="economic")[1]
        factors.append(R)
        conditions.append(float(np.linalg.cond(R) ** 2))
    shape = polynomial.shape[1], 2 * m + 1
    regular_size = int(np.prod(shape))
    size = regular_size + (2 * log_m + 1 if log_m >= 0 else 0)

    def solve(value):
        value = np.asarray(value).reshape(-1)
        rhs, result = value[:regular_size].reshape(shape), np.empty_like(value)
        regular = result[:regular_size].reshape(shape)
        for order, R in enumerate(factors):
            columns = slice(0, 1) if order == 0 else slice(2 * order - 1, 2 * order + 1)
            load = rhs[:, columns]
            if order <= log_m:
                load = np.vstack((load, value[regular_size:][columns]))
            solved = solve_triangular(R, solve_triangular(R.T, load, lower=True))
            regular[:, columns] = solved[: shape[0]]
            if order <= log_m:
                result[regular_size:][columns] = solved[-1]
        return result

    return LinearOperator((size, size), matvec=solve, dtype=float), conditions


def closed_current_embedding(coordinates):
    """Embed canonical closed polynomial/log modes in saved unknowns."""
    old_width = 2 * coordinates["m"] + 1
    old_size = (coordinates["degree"] + 1) * old_width
    p, m = coordinates["closed"]
    width = 2 * m + 1
    raw = coordinates["regular"]
    single = np.flatnonzero(np.diff(raw.indptr) == 1)
    row = raw.indices[raw.indptr[single]]
    pure = (row < old_size) & (np.diff(coordinates["lifting"].indptr)[single] == 0)
    single, row = single[pure], row[pure]
    columns = (row // old_width) * width + row % old_width
    values = 1 / raw.data[raw.indptr[single]]
    added = coordinates["added"]
    logs = coordinates["logarithmic"]
    log_columns = np.flatnonzero(np.diff(logs.indptr))
    log_rows = logs.indices[logs.indptr[log_columns]]
    if np.any(np.diff(logs.indptr)[log_columns] != 1) or not np.array_equal(
        np.sort(log_rows), np.arange(logs.shape[0])
    ):
        raise ValueError("The inverse needs independent canonical logarithmic currents.")
    return csc_array(
        (
            np.r_[values, np.ones(len(added)), 1 / logs.data[logs.indptr[log_columns]]],
            (
                np.r_[single, coordinates["old_count"] + np.arange(len(added)), log_columns],
                np.r_[columns, added, (p + 1) * width + log_rows],
            ),
        ),
        shape=(coordinates["count"], (p + 1) * width + logs.shape[0]),
    )


def overlapping_inverse(parent_solve, parent_size, coordinates, scale, closed_inverse):
    """Add the complete closed inverse to the old coupled inverse.

    Both act on the same scaled current work. Z maps canonical closed
    amplitudes into scaled unknowns, so the added action is Z F^-1 Z.T.
    Overlap is intentional; no current equation or direction is removed.
    """
    count = coordinates["old_count"]
    Z = diags_array(scale) @ closed_current_embedding(coordinates)

    def solve(value):
        value = np.asarray(value).reshape(-1)
        rhs = np.zeros(parent_size)
        rhs[-count:] = value[:count]
        result = np.zeros_like(value)
        result[:count] = parent_solve(rhs)[-count:]
        result += Z @ (closed_inverse @ (Z.T @ value))
        return result

    return LinearOperator((len(scale), len(scale)), matvec=solve, dtype=float)
