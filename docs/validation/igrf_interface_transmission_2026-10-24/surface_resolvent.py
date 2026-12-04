"""Experimental magnetic self energy from shifted sphere Laplacians.

For A=-Delta_Omega, lower jump and upper potential traces have symbols
  a*A/sqrt(1+4*A),  2*R*A/(sqrt(1+4*A)+1).
The scalar space is continuous across the existing chart interfaces.
Keep its global constant in the auxiliary shifted solves: a magnetic
gauge is not a point Dirichlet condition on the sphere Laplacian.

These explicit SciPy CPU actions approximate the continuum fractional
power by a Galerkin operator. Auxiliary-space and resolvent quadrature
errors must be checked separately. This is not yet an adopted mass,
and replaces neither mutual terms nor current magnetic energy.
"""

import numpy as np
from kompe.math import LinearMap
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import roots_legendre
from surface_form import fourier_values, fourier_work


def prolong(values, coarse_bases, fine_bases):
    """Exact insertion in the actual chart bases, not inferred knots.

    Charts share endpoint coefficients once. The nodal bases within
    each form have equal size, but different charts may place interior
    knots differently. No new physical field or coefficient fit occurs.
    """
    charts = len(coarse_bases)
    n, nc = len(fine_bases[0].c), len(coarse_bases[0].c)
    result = np.empty(
        (charts * (n - 1) + 1, *values.shape[1:]), dtype=np.result_type(values, float)
    )
    for patch, (coarse, fine) in enumerate(zip(coarse_bases, fine_bases, strict=True)):
        if coarse.k != fine.k:
            raise ValueError("Exact knot refinement must preserve spline degree.")
        inserted = coarse
        knots, counts = np.unique(fine.t, return_counts=True)
        for knot, count in zip(knots, counts, strict=True):
            old = np.count_nonzero(np.isclose(inserted.t, knot, rtol=0, atol=1e-15))
            if count > old:
                inserted = inserted.insert_knot(knot, int(count - old))
        if len(inserted.t) != len(fine.t) or not np.allclose(
            inserted.t, fine.t, rtol=0, atol=1e-14
        ):
            raise ValueError("Auxiliary knots must contain the unchanged physical scalar trial.")
        local = inserted.c[::-1, ::-1] if patch < charts // 2 else inserted.c
        result[patch * (n - 1) + np.arange(n)] = np.einsum(
            "ij,j...->i...", local, values[patch * (nc - 1) + np.arange(nc)]
        )
    return result


def scalar_refinement_operator(form, auxiliary, auxiliary_free):
    """Embed a physical scalar in its auxiliary energy space.

    Knot insertion and Fourier zero-padding preserve the field, not
    fit it. Input indices omit the physical trial's pole/gauge entries;
    output indices are those returned by sphere_operators, which keeps
    the auxiliary constant. The exact transpose returns physical work,
    counting shared chart joins once. This is a SciPy CPU boundary.
    """
    if form.charts != auxiliary.charts or form.degree != auxiliary.degree:
        raise ValueError("Exact refinement requires identical charts and spline degree.")
    m, ma = (form.width - 1) // 2, (auxiliary.width - 1) // 2
    if m > ma:
        raise ValueError("The auxiliary space must retain every physical Fourier mode.")
    E = csr_array(prolong(np.eye(form.nodes), form.bases, auxiliary.bases))
    free = np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed)
    modes = np.r_[np.arange(m + 1), ma + np.arange(1, m + 1)]

    def action(values):
        values = np.asarray(values).reshape(len(free), -1)
        full = np.zeros(
            (np.prod(form.shape), values.shape[-1]), dtype=np.result_type(values, float)
        )
        full[free] = values
        meridian = E @ full.reshape(form.nodes, -1)
        result = np.zeros(
            (*auxiliary.shape, values.shape[-1]), dtype=np.result_type(values, float)
        )
        result[:, modes] = meridian.reshape(auxiliary.nodes, form.width, -1)
        return result.reshape(np.prod(auxiliary.shape), -1)[auxiliary_free]

    def adjoint(work):
        work = np.asarray(work).reshape(len(auxiliary_free), -1)
        full = np.zeros((np.prod(auxiliary.shape), work.shape[-1]), dtype=work.dtype)
        full[auxiliary_free] = work
        meridian = full.reshape(*auxiliary.shape, -1)[:, modes]
        result = E.T @ meridian.reshape(auxiliary.nodes, -1)
        return result.reshape(np.prod(form.shape), -1)[free]

    return (
        LinearMap(
            (len(auxiliary_free), len(free)),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: adjoint(x)[:, 0],
            action,
            adjoint,
        ),
        free,
    )


def sphere_operators(form, radius):
    """Exact discrete K/M actions and separable shifted preconditioner.

    K integrates physical gradients; its radius factors cancel. M uses
    solid angle, not physical area. The actual actions retain the full
    metric. Only the preconditioner averages over chart longitude.
    Omit nonconstant polar modes, but retain both constant pole values.
    """
    nq, nv = form.weights.shape
    nodes, width = form.shape
    m = (width - 1) // 2
    wave = np.arange(1, m + 1)[None, :, None]
    fixed = np.r_[np.arange(1, width), np.arange((nodes - 1) * width + 1, nodes * width)]
    free = np.setdiff1d(np.arange(nodes * width), fixed)
    metric = (form.dual @ form.dual.swapaxes(-1, -2)) * form.weights[..., None, None]
    area = form.weights / radius**2

    def derivative(values):
        return np.concatenate(
            (
                np.zeros_like(values[:, :1]),
                wave * values[:, m + 1 :],
                -wave * values[:, 1 : m + 1],
            ),
            axis=1,
        )

    def action(values, *, gradient):
        values = np.asarray(values).reshape(len(free), -1)
        full = np.zeros((nodes * width, values.shape[-1]), dtype=values.dtype)
        full[free] = values
        C = full.reshape(nodes, -1)
        meridian = (form.B @ C).reshape(nq, width, -1)
        if gradient:
            dq = fourier_values((form.Bq @ C).reshape(nq, width, -1), nv)
            dv = fourier_values(derivative(meridian), nv)
            fq = metric[..., 0, 0, None] * dq + metric[..., 0, 1, None] * dv
            fv = metric[..., 1, 0, None] * dq + metric[..., 1, 1, None] * dv
            result = form.Bq.T @ fourier_work(fq, m).reshape(nq, -1)
            result -= form.B.T @ derivative(fourier_work(fv, m)).reshape(nq, -1)
        else:
            weighted = area[..., None] * fourier_values(meridian, nv)
            result = form.B.T @ fourier_work(weighted, m).reshape(nq, -1)
        return result.reshape(nodes * width, -1)[free]

    K, M = (
        LinearOperator(
            (len(free), len(free)),
            dtype=float,
            matvec=lambda x, g=g: action(x, gradient=g)[:, 0],
            matmat=lambda x, g=g: action(x, gradient=g),
            rmatvec=lambda x, g=g: action(x, gradient=g)[:, 0],
            rmatmat=lambda x, g=g: action(x, gradient=g),
        )
        for g in (True, False)
    )
    qq = form.Bq.T @ form.Bq.multiply(metric[..., 0, 0].sum(axis=1)[:, None])
    vv = form.B.T @ form.B.multiply(metric[..., 1, 1].sum(axis=1)[:, None])
    mm = form.B.T @ form.B.multiply(area.sum(axis=1)[:, None])

    def inverse(beta):
        """Separated inverse for M + beta*K, retaining the constant."""
        factors, scales = [], []
        for k in range(m + 1):
            take = slice(None) if k == 0 else slice(1, -1)
            matrix = (mm + beta * (qq + k**2 * vv))[take, take]
            if k:
                matrix *= 0.5
            scale = np.sqrt(matrix.diagonal())
            band = np.zeros((form.degree + 1, len(scale)), order="F")
            for d in range(form.degree + 1):
                columns = np.arange(len(scale) - d)
                band[d, columns] = matrix.diagonal(-d) / (scale[columns + d] * scale[columns])
            factors.append(cholesky_banded(band, lower=True, overwrite_ab=True))
            scales.append(scale)

        def solve(values):
            values = np.asarray(values).reshape(len(free), -1)
            full = np.zeros((nodes * width, values.shape[-1]), dtype=values.dtype)
            full[free] = values
            full = full.reshape(nodes, width, -1)
            result = np.zeros_like(full)
            for k, (factor, scale) in enumerate(zip(factors, scales, strict=True)):
                take = slice(None) if k == 0 else slice(1, -1)
                phases = [0] if k == 0 else [k, m + k]
                rhs = full[take][:, phases].reshape(len(scale), -1) / scale[:, None]
                solved = cho_solve_banded((factor, True), rhs) / scale[:, None]
                result[take, phases] = solved.reshape(len(scale), len(phases), -1)
            return result.reshape(nodes * width, -1)[free]

        return LinearOperator(
            K.shape,
            dtype=float,
            matvec=lambda x: solve(x)[:, 0],
            matmat=solve,
            rmatvec=lambda x: solve(x)[:, 0],
            rmatmat=solve,
        )

    return K, M, inverse, free, dict(metric_bytes=metric.nbytes, area_bytes=area.nbytes)


def energy_work(
    K, M, inverse, coefficients, radius, *, upper, order=256, rtol=1e-11, transpose=False
):
    """Return self-energy work in the same scalar coefficients.

    With s=exp(x), both forms use K*((1+s^2)*M+4*K)^-1*M.
    Integrate positive weights on [-24,36]; omitted tails and the rule
    must be controlled independently. A failed solve raises explicitly.
    The transpose reverses K and M around each shifted inverse; do
    not hide reciprocal defects by averaging two computed actions.
    """
    z, w = roots_legendre(order)
    x, dx = 6 + 30 * z, 30 * w
    s = np.exp(x)
    left, right = (M, K) if transpose else (K, M)
    rhs = right @ coefficients
    rhs_norm = np.linalg.norm(rhs, axis=0)
    result = np.zeros_like(rhs)
    solves = []
    if not np.any(rhs_norm):
        return result, solves
    previous = np.zeros_like(rhs)
    for scale, weight in zip(s, dx * s, strict=True):
        beta = 4 / (1 + scale**2)
        A, P = M + beta * K, inverse(beta)
        solution = np.zeros_like(rhs)
        for field in range(rhs.shape[1]):
            if rhs_norm[field] == 0:
                continue
            counts = []
            solution[:, field], info = cg(
                A,
                rhs[:, field],
                M=P,
                x0=previous[:, field],
                rtol=rtol,
                atol=0,
                maxiter=160,
                callback=lambda x, counts=counts: counts.append(None),
            )
            residual = np.linalg.norm(A @ solution[:, field] - rhs[:, field])
            residual /= rhs_norm[field]
            solves.append(
                dict(
                    scale=float(scale),
                    field=field,
                    iterations=len(counts),
                    residual=float(residual),
                )
            )
            if info:
                raise ArithmeticError(f"Shifted sphere solve failed: scale={scale}, info={info}")
        factor = 4 * radius * scale**2 / (1 + scale**2) if upper else 2 * radius
        result += factor * weight / (np.pi * (1 + scale**2)) * (left @ solution)
        previous = solution
    return result, solves


def potential_self_operator(form, radius, *, upper, order=256, rtol=1e-11):
    """Prepare full scalar self-energy work and its computed adjoint.

    The auxiliary coefficients retain the constant; their indices
    are returned with the map. Reuse fixed physical K/M geometry for
    every action. CG accuracy and auxiliary/resolvent refinement are
    explicit numerical controls, not changes to the magnetic energy.
    No current or lower/upper mutual term is supplied by this map.
    """
    K, M, inverse, free, _ = sphere_operators(form, radius)

    def action(values, *, transpose=False):
        return energy_work(
            K,
            M,
            inverse,
            np.asarray(values).reshape(len(free), -1),
            radius,
            upper=upper,
            order=order,
            rtol=rtol,
            transpose=transpose,
        )[0]

    return (
        LinearMap(
            K.shape,
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: action(x, transpose=True)[:, 0],
            action,
            lambda x: action(x, transpose=True),
        ),
        free,
    )
