"""Reusable scalar gradients and weak forms on joined sphere charts.

Prepare geometry, tensor-product evaluations and a band factor once.
Changing a current or electric field then changes only a right-hand
side. These explicit SciPy/NumPy preparations are a CPU boundary for
the experimental steady solve, not a new physical approximation.

The scalar is continuous at chart joins and single-valued at the poles.
One pole fixes its gauge; no normal derivative is prescribed. Poisson
uses Cholesky; a supplied load tensor uses general LU, retaining Hall.
"""

import numpy as np
from experiments.igrf.prepared_arrays import disk_array
from experiments.igrf.surface_scalar import fourier, splines
from kompe.math import LinearMap
from scipy.fft import irfft, rfft
from scipy.interpolate import BSpline
from scipy.linalg import cho_solve_banded, cholesky_banded, get_lapack_funcs, solve_triangular
from scipy.sparse import coo_array, csr_array
from scipy.sparse.linalg import LinearOperator, cg


def fourier_values(coefficients, count):
    """Existing 1/cos/sin coefficients to equally spaced samples."""
    if np.iscomplexobj(coefficients):
        return fourier_values(coefficients.real, count) + 1j * fourier_values(
            coefficients.imag, count
        )
    m = (coefficients.shape[1] - 1) // 2
    modes = np.empty((len(coefficients), m + 1, coefficients.shape[-1]), dtype=complex)
    modes[:, 0] = coefficients[:, 0]
    modes[:, 1:] = (coefficients[:, 1 : m + 1] - 1j * coefficients[:, m + 1 :]) / 2
    return irfft(modes, n=count, axis=1, norm="forward")


def fourier_work(values, m):
    """Unweighted transpose of fourier_values, not an inverse fit."""
    if np.iscomplexobj(values):
        return fourier_work(values.real, m) + 1j * fourier_work(values.imag, m)
    modes = rfft(values, axis=1)
    return np.concatenate((modes[:, : m + 1].real, -modes[:, 1 : m + 1].imag), axis=1)


def poisson_operators(form, *, metric_path=None):
    """Return the exact quadrature action and a small separable inverse.

    Pole regularity and gauge are identical to SurfaceForm.factor.
    The preconditioner omits mixed metric terms and longitude variation;
    the actual action keeps both. No metric coefficient is truncated.
    ``metric_path`` optionally backs the exact prepared metric with
    a new read-only NPY file; its lifetime belongs to the caller.
    """
    nq, nv = form.weights.shape
    nodes, width = form.shape
    B, Bq, fixed = form.B, form.Bq, form.fixed
    m = (width - 1) // 2
    wave = np.arange(1, m + 1)[None, :, None]
    metric = (form.dual @ form.dual.swapaxes(-1, -2)) * form.weights[..., None, None]
    if metric_path is not None:
        metric = disk_array(metric, metric_path)

    def derivative(values):
        return np.concatenate(
            (
                np.zeros_like(values[:, :1]),
                wave * values[:, m + 1 :],
                -wave * values[:, 1 : m + 1],
            ),
            axis=1,
        )

    def action(values):
        values = np.asarray(values).reshape(nodes * width, -1)
        free = values.copy()
        free[fixed] = 0
        coefficients = free.reshape(nodes, -1)
        dq = fourier_values((Bq @ coefficients).reshape(nq, width, -1), nv)
        dv = fourier_values(derivative((B @ coefficients).reshape(nq, width, -1)), nv)
        fq = metric[..., 0, 0, None] * dq + metric[..., 0, 1, None] * dv
        fv = metric[..., 1, 0, None] * dq + metric[..., 1, 1, None] * dv
        # The real Fourier derivative is skew-transpose.
        result = Bq.T @ fourier_work(fq, m).reshape(nq, -1)
        result -= B.T @ derivative(fourier_work(fv, m)).reshape(nq, -1)
        result = result.reshape(nodes * width, -1)
        result[fixed] = values[fixed]
        return result

    precondition, sizes = separable_poisson_inverse(
        form, metric[..., 0, 0].sum(axis=1), metric[..., 1, 1].sum(axis=1)
    )
    size = nodes * width
    operators = tuple(
        LinearOperator(
            (size, size),
            dtype=float,
            matvec=lambda x, f=f: f(x)[:, 0],
            matmat=f,
            rmatvec=lambda x, f=f: f(x)[:, 0],
            rmatmat=f,
        )
        for f in (action, precondition)
    )
    return (
        *operators,
        dict(
            metric_bytes=metric.nbytes,
            mapped_metric_bytes=metric.nbytes if metric_path is not None else 0,
            **sizes,
        ),
    )


def separable_poisson_inverse(form, meridional_weight, longitude_weight):
    """Invert an axisymmetric diagonal metric in the same scalar space.

    The two weights include the sum over longitudes. Fourier phases
    separate, leaving one banded spline factor per absolute order.
    """
    nodes, width = form.shape
    fixed = form.fixed
    m = (width - 1) // 2
    meridional = form.Bq.T @ form.Bq.multiply(meridional_weight[:, None])
    longitudinal = form.B.T @ form.B.multiply(longitude_weight[:, None])
    factors, scales = [], []
    for k in range(m + 1):
        free = slice(1, nodes if k == 0 else nodes - 1)
        matrix = (meridional + k**2 * longitudinal)[free, free]
        if k:
            matrix *= 0.5  # integral cos^2 = integral sin^2 = integral 1 / 2
        scale = np.sqrt(matrix.diagonal())
        band = np.zeros((form.degree + 1, len(scale)), order="F")
        for d in range(form.degree + 1):
            columns = np.arange(len(scale) - d)
            band[d, columns] = matrix.diagonal(-d) / (scale[columns + d] * scale[columns])
        factors.append(cholesky_banded(band, lower=True, overwrite_ab=True))
        scales.append(scale)

    def precondition(values):
        values = np.asarray(values).reshape(nodes, width, -1)
        result = np.zeros_like(values)
        for k, (factor, scale) in enumerate(zip(factors, scales, strict=True)):
            free = slice(1, nodes if k == 0 else nodes - 1)
            phases = [0] if k == 0 else [k, m + k]
            rhs = values[free][:, phases].reshape(len(scale), -1) / scale[:, None]
            solved = cho_solve_banded((factor, True), rhs) / scale[:, None]
            result[free, phases] = solved.reshape(len(scale), len(phases), -1)
        flat = result.reshape(nodes * width, -1)
        flat[fixed] = values.reshape(nodes * width, -1)[fixed]
        return flat

    return precondition, dict(
        factor_bytes=sum(f.nbytes for f in factors), scale_bytes=sum(s.nbytes for s in scales)
    )


def poisson_source_work_floor(form, load):
    """Bound the exact shell energy of every mixture of the sources.

    Let M be the physical weighted gradient metric, and D the diagonal
    of its longitude mean on each ring. Choosing c as the largest
    eigenvalue of D^-1/2 M D^-1/2 anywhere on that ring gives M <= cD.
    On the same gauge-fixed scalar space, the inverse order reverses:
    J.T A(cD)^-1 J <= J.T A(M)^-1 J. Only the diagnostic uses cD.
    """
    metric = (form.dual @ form.dual.swapaxes(-1, -2)) * form.weights[..., None, None]
    h, v = metric[..., 0, 0].mean(axis=1), metric[..., 1, 1].mean(axis=1)
    xx, yy = metric[..., 0, 0] / h[:, None], metric[..., 1, 1] / v[:, None]
    xy = metric[..., 0, 1] / np.sqrt(h * v)[:, None]
    c = 0.5 * (xx + yy + np.hypot(xx - yy, 2 * xy)).max(axis=1)
    inverse, _ = separable_poisson_inverse(form, len(form.V) * c * h, len(form.V) * c * v)
    J = load.reshape(np.prod(form.shape), -1)
    psi = inverse(J)
    psi[form.fixed] = 0  # constrained pole/gauge modes do no work
    return J.T @ psi, c


def poisson_inverse(form, *, rtol, maxiter=120, metric_path=None):
    """Prepare a low-memory inverse of the same joined Poisson form.

    Return a LinearMap on ``form.shape`` and the prepared storage sizes.
    Geometry and the separable preconditioner are reused, while each
    right-hand side is solved independently by SciPy CG. This is a CPU
    numerical inverse, accurate to the requested iteration tolerance,
    not a new physical state or a different angular approximation.

    Both source and solution omit the fixed gauge/pole entries, just
    as in ``form.solve``. The mathematical inverse is self-adjoint;
    finite-tolerance linearity, adjoint and field-energy errors need
    independent checks before composition into an evolution operator.
    CG's recursive stopping residual is not an error bound on the
    physical field or on the independently recomputed residual.
    """
    if not np.isfinite(rtol) or rtol <= 0 or maxiter < 1:
        raise ValueError("Use a positive finite Poisson tolerance and iteration limit.")
    operator, preconditioner, storage = poisson_operators(form, metric_path=metric_path)
    size = form.nodes * form.width
    fixed = form.fixed

    def action(loads):
        loads = np.asarray(loads).reshape(size, -1)
        loads = loads.astype(np.result_type(loads.dtype, float), copy=True)
        loads[fixed] = 0
        potentials = np.empty_like(loads)
        for column, load in enumerate(loads.T):
            value, info = cg(operator, load, M=preconditioner, rtol=rtol, atol=0, maxiter=maxiter)
            if info != 0:
                raise ArithmeticError(f"Surface Poisson CG failed: info={info}")
            potentials[:, column] = value
        return potentials

    return (
        LinearMap(
            (size, size),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: action(x)[:, 0],
            action,
            action,
            input_shape=form.shape,
            output_shape=form.shape,
        ),
        storage,
    )


class SurfaceForm:
    """A scalar trial, its quadrature adjoints and one reusable factor.

    Geometry has axes (meridional ring, longitude, ...). ``patch``
    identifies the chart of each ring; the first half of the charts
    run in reverse nodal order along the joined pole-to-pole meridian.
    All fields retain a final batch axis, including a single field.
    """

    def __init__(
        self, patch, q, dual, normal, weights, *, charts, intervals, m, degree, bases=None
    ):
        self.charts, self.degree = tuple(charts), degree
        self.bases = (splines(intervals, degree),) * len(charts) if bases is None else tuple(bases)
        self.local_count, self.width = intervals + degree, 2 * m + 1
        if len(self.bases) != len(charts) or any(
            basis.k != degree or len(basis.c) != self.local_count for basis in self.bases
        ):
            raise ValueError(
                "Joined scalar charts must share spline degree and coefficient count."
            )
        self.nodes = len(charts) * (self.local_count - 1) + 1
        self.shape = self.nodes, self.width
        self.dual, self.normal, self.weights = dual, normal, weights
        self.V, self.Vv = fourier(2 * np.pi * np.arange(weights.shape[1]) / weights.shape[1], m)
        if weights.shape[1] <= 2 * m:
            raise ValueError("Resolve all scalar Fourier modes in the longitude quadrature.")
        self.patch, self.q = np.asarray(patch), np.asarray(q)
        self.B, self.Bq = (self.meridional_values(self.patch, self.q, nu) for nu in (0, 1))
        self.fixed = np.r_[
            np.arange(self.width),
            np.arange((self.nodes - 1) * self.width + 1, self.nodes * self.width),
        ]

    def meridional_values(self, patch, q, derivative=0):
        """Sparse scalar values/derivatives, sharing interface nodes.

        Quadrature and independent observations must use the same
        chart-specific knots and joining convention. Assemble sparse
        spline evaluations without a dense point-by-coefficient array.
        """
        rows, columns, data = [], [], []
        for i in np.unique(patch):
            take = np.flatnonzero(patch == i)
            basis = self.bases[i]
            local = basis.derivative(derivative) if derivative else basis
            values = BSpline.design_matrix(q[take], local.t, local.k)
            if derivative:
                active = len(local.t) - local.k - 1
                values = values @ csr_array(local.c[:active])
            values = coo_array(values)
            rows.append(take[values.row])
            columns.append(
                i * (self.local_count - 1)
                + (self.local_count - 1 - values.col if i < len(self.charts) // 2 else values.col)
            )
            data.append(values.data)
        return csr_array(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
            shape=(len(q), self.nodes),
        )

    def values(self, coefficients):
        """Synthesize scalar values on all quadrature rings."""
        C = coefficients.reshape(self.nodes, -1)
        meridional = (self.B @ C).reshape(len(self.q), self.width, -1)
        return np.einsum("qmf,vm->qvf", meridional, self.V, optimize=True)

    def gradient(self, coefficients, *, rotated=False, rings=None):
        """Evaluate the gradient on all or selected rings."""
        B, Bq, dual = self.B, self.Bq, self.dual
        if rings is not None:
            B, Bq, dual = B[rings], Bq[rings], dual[rings]
        C = coefficients.reshape(self.nodes, -1)
        dq = np.einsum(
            "qmf,vm->qvf", (Bq @ C).reshape(len(dual), self.width, -1), self.V, optimize=True
        )
        dv = np.einsum(
            "qmf,vm->qvf", (B @ C).reshape(len(dual), self.width, -1), self.Vv, optimize=True
        )
        gradient = dual[..., 0, :, None] * dq[..., None, :]
        gradient += dual[..., 1, :, None] * dv[..., None, :]
        if rotated:
            normal = self.normal if rings is None else self.normal[rings]
            return np.cross(normal[..., None], gradient, axis=2)
        return gradient

    def flux_work(self, flux):
        """Pair scalar tests with integrated normal flux jr*dS."""
        modes = np.einsum("qvf,vm->qmf", flux, self.V, optimize=True)
        return (self.B.T @ modes.reshape(len(self.q), -1)).reshape(*self.shape, -1)

    def gradient_work(self, electric, *, rotated=False, rings=None):
        """Pair a field with scalar gradients on the selected rings."""
        B, Bq, dual, weights = self.B, self.Bq, self.dual, self.weights
        if rings is not None:
            B, Bq, dual, weights = B[rings], Bq[rings], dual[rings], weights[rings]
        if rotated:
            normal = self.normal if rings is None else self.normal[rings]
            electric = np.cross(electric, normal[..., None], axis=2)
        work = np.einsum("qvac,qvcf,qv->qvaf", dual, electric, weights)
        dq = np.einsum("qvf,vm->qmf", work[..., 0, :], self.V, optimize=True)
        dv = np.einsum("qvf,vm->qmf", work[..., 1, :], self.Vv, optimize=True)
        result = Bq.T @ dq.reshape(len(work), -1)
        result += B.T @ dv.reshape(len(work), -1)
        return result.reshape(*self.shape, -1)

    def trace_values(self, coefficients, chart, q):
        """Evaluate the scalar trace on a separating line."""
        patch = self.charts.index(chart)
        block = coefficients[
            patch * (self.local_count - 1) : patch * (self.local_count - 1) + self.local_count
        ]
        if patch < len(self.charts) // 2:
            block = block[::-1]
        return self.V @ np.einsum("i,imf->mf", self.bases[patch](q), block)

    def trace_work(self, chart, q, flux):
        """Pair scalar traces with a signed line-current measure."""
        patch = self.charts.index(chart)
        rows = patch * (self.local_count - 1) + np.arange(self.local_count)
        if patch < len(self.charts) // 2:
            rows = rows[::-1]
        result = np.zeros((*self.shape, flux.shape[-1]), dtype=np.result_type(flux.dtype, float))
        result[rows] = self.bases[patch](q)[:, None, None] * (self.V.T @ flux)
        return result

    def factor(self, tensor=None, *, rotated=False):
        """Factor integral grad(test).tensor.grad(chi), once.

        With ``rotated=True`` both gradients are n cross grad. The
        identity tensor is the symmetric Poisson form; a supplied
        tensor is never assumed symmetric or silently symmetrized.
        """
        width, degree = self.width, self.degree
        symmetric = tensor is None
        blocks = np.zeros((self.nodes, degree + 1 if symmetric else 2 * degree + 1, width, width))
        # On one knot interval the same small set of splines is active.
        # Contract all its quadrature rings before scattering the local
        # stiffness block. This is the original integral, with only
        # the summation order changed; no metric modes are discarded.
        cells = np.empty(len(self.q), dtype=int)
        for patch, basis in enumerate(self.bases):
            rows = self.patch == patch
            cells[rows] = patch * len(basis.t) + np.searchsorted(
                basis.t, self.q[rows], side="right"
            )
        order = np.argsort(cells, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(cells[order])) + 1)
        for indices in groups:
            B, D = self.B[indices], self.Bq[indices]
            nodes = np.union1d(B.indices, D.indices)
            value, slope = B[:, nodes].toarray(), D[:, nodes].toarray()
            i, j = np.indices((len(nodes), len(nodes)))
            i, j = i.ravel(), j.ravel()
            if symmetric:
                i, j = i[i >= j], j[i >= j]
            tangents = self.dual[indices]
            if rotated:
                tangents = np.cross(self.normal[indices, :, None], tangents)
            metric = (
                tangents @ tangents.swapaxes(-1, -2)
                if symmetric
                else (tangents @ tensor[indices] @ tangents.swapaxes(-1, -2))
            )
            metric *= self.weights[indices, :, None, None]
            qq = self.V.T @ (metric[..., 0, 0, None] * self.V)
            qv = self.V.T @ (metric[..., 0, 1, None] * self.Vv)
            vq = (
                qv.swapaxes(-1, -2)
                if symmetric
                else self.Vv.T @ (metric[..., 1, 0, None] * self.V)
            )
            vv = self.Vv.T @ (metric[..., 1, 1, None] * self.Vv)
            products = (
                np.stack(
                    (
                        slope[:, i] * slope[:, j],
                        slope[:, i] * value[:, j],
                        value[:, i] * slope[:, j],
                        value[:, i] * value[:, j],
                    )
                )
                .transpose(2, 0, 1)
                .reshape(len(i), -1)
            )
            local = products @ np.stack((qq, qv, vq, vv)).reshape(-1, width * width)
            rows, cols = nodes[i], nodes[j]
            blocks[rows, rows - cols + (0 if symmetric else degree)] += local.reshape(
                -1, width, width
            )
        bw = (degree + 1) * width - 1
        diagonal = 0 if symmetric else bw
        band = np.zeros((bw + 1 if symmetric else 2 * bw + 1, self.nodes * width), order="F")
        for d in range(0 if symmetric else -degree, degree + 1):
            cols = np.arange(max(0, -d), min(self.nodes, self.nodes - d))
            for j in range(width):
                i = np.arange(j if symmetric and d == 0 else 0, width)
                band[(diagonal + d * width + i - j)[:, None], cols * width + j] = blocks[
                    cols + d, d + (0 if symmetric else degree), :, j
                ][:, i].T
        del blocks
        for col in self.fixed:
            band[:, col] = 0
            if symmetric:
                offsets = np.arange(1, min(col + 1, bw + 1))
                band[offsets, col - offsets] = 0
            else:
                columns = np.arange(max(0, col - bw), min(self.nodes * width, col + bw + 1))
                band[bw + col - columns, columns] = 0
            band[diagonal, col] = 1
        self.scale = np.sqrt(band[diagonal])
        if not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ArithmeticError("The scalar form needs positive finite diagonal power.")
        for d in range(0 if symmetric else -bw, bw + 1):
            cols = np.arange(max(0, -d), min(self.nodes * width, self.nodes * width - d))
            band[diagonal + d, cols] /= self.scale[cols + d] * self.scale[cols]
        self.bandwidth = bw
        if symmetric:
            self.factorization = cholesky_banded(band, lower=True, overwrite_ab=True)
            self.pivots = None
        else:
            # LAPACK reserves an extra bandwidth block for LU fill.
            storage = np.zeros((3 * bw + 1, self.nodes * width), order="F")
            storage[bw:] = band
            del band
            gbtrf = get_lapack_funcs("gbtrf", (storage,))
            self.factorization, self.pivots, info = gbtrf(storage, bw, bw, overwrite_ab=True)
            if info != 0:
                raise np.linalg.LinAlgError(
                    f"Surface band factorization failed: LAPACK info={info}."
                )

    def poisson_work_factor(self, loads, *, overwrite_loads=False):
        """Return W with W.T @ W = loads.T @ K^-1 @ loads.

        On a Poisson shell K = D L L.T D. Solving only L W = D^-1 F
        measures all self and mutual energies on the same physical
        surface. The fixed gauge and pole rows match the full solve.
        For a large bank of currents, overwrite the supplied float64
        array a ring at a time. This is the same triangular solve,
        using matrix products across currents without a second bank.
        """
        if self.pivots is not None:
            raise ValueError("A nonsymmetric load form is not a magnetic energy.")
        if overwrite_loads:
            work = loads.reshape(len(self.scale), -1)
            if work.dtype != np.float64 or not np.shares_memory(work, loads):
                raise ValueError("An in-place work factor needs a reshapeable float64 load bank.")
            work /= self.scale[:, None]
            work[self.fixed] = 0
            width, band = self.width, self.factorization
            for start in range(0, len(work), width):
                stop = min(start + width, len(work))
                left = max(0, start - self.bandwidth)
                cols = np.arange(left, stop)
                delta = np.arange(start, stop)[:, None] - cols
                L = band[np.clip(delta, 0, self.bandwidth), cols]
                L[(delta < 0) | (delta > self.bandwidth)] = 0
                split = start - left
                rhs = work[start:stop]
                if split:
                    rhs -= L[:, :split] @ work[left:start]
                rhs[:] = solve_triangular(L[:, split:], rhs, lower=True, check_finite=False)
            return work
        rhs = np.asfortranarray(loads.reshape(len(self.scale), -1) / self.scale[:, None])
        rhs[self.fixed] = 0
        triangular = get_lapack_funcs("tbtrs", (self.factorization,))
        W, info = triangular(self.factorization, rhs, uplo="L", overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f"Triangular Poisson solve failed: LAPACK info={info}.")
        return W

    def solve(self, rhs):
        """Solve in the same scalar space, retaining the batch axis."""
        flat = rhs.reshape(self.nodes * self.width, -1) / self.scale[:, None]
        flat[self.fixed] = 0
        if self.pivots is None:
            coefficients = cho_solve_banded((self.factorization, True), flat, overwrite_b=True)
        else:
            gbtrs = get_lapack_funcs("gbtrs", (self.factorization,))
            coefficients, info = gbtrs(
                self.factorization,
                self.bandwidth,
                self.bandwidth,
                flat,
                self.pivots,
                overwrite_b=True,
            )
            if info != 0:
                raise np.linalg.LinAlgError(f"Surface band solve failed: LAPACK info={info}.")
        return (coefficients / self.scale[:, None]).reshape(*self.shape, -1)
