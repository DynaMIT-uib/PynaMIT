"""Both boundary laws on the same independent magnetic state.

For x=(FAC/sheets, lower free scalar, upper free scalar), return W and
prescribed work f in H xdot + W x = -f(t). The approximate inverse is
only a linear-solver preconditioner. It changes no load law or state.
"""

import numpy as np
from boundary_current import boundary_work_operator, lower_current, upper_current
from kompe.math import take_linear_map
from lower_surface_closure import lower_resistance
from scipy.sparse.linalg import LinearOperator, gmres
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import boundary_electric
from surface_form import SurfaceForm


def prepare_boundary(h, geometry, coordinates, field, *, upper, source_rule, scalar_rule):
    """Prepare source Poisson and the separate physical boundary load.

    Source rule is (intervals, Fourier order, longitudes, quadrature,
    degree); scalar rule is (intervals, Fourier order, degree). The
    latter retains independent magnetic coordinates. Only the upper
    boundary has a prescribed drive in this validation experiment.
    """
    boundary = (
        upper_current(geometry, coordinates, source_rule[:4], degree=source_rule[4])
        if upper
        else lower_current(h, geometry, coordinates, field, source_rule[:4], degree=source_rule[4])
    )
    form = boundary.form
    form.factor()
    scalar = SurfaceForm(
        form.patch,
        form.q,
        form.dual,
        form.normal,
        form.weights,
        charts=form.charts,
        intervals=scalar_rule[0],
        m=scalar_rule[1],
        degree=scalar_rule[2],
    )
    normal = form.normal.reshape(-1, 3)
    if upper:
        # g=-n cross b; b=n cross e_j supplies tangential unit currents.
        magnetic = np.cross(normal[..., None], np.eye(3)[None], axis=1)
        _, tensor, drive = boundary_electric(field, OUTER * normal, magnetic)
        drive = drive.reshape(*form.weights.shape, 3)
    else:
        tensor, drive = lower_resistance(field, INNER * normal), None
    tensor = tensor.reshape(*form.weights.shape, 3, 3)
    scalar.factor(tensor, rotated=True)
    return boundary, scalar, tensor, drive


def assemble_work(boundaries, scalars, tensors, drives, current_inverse, current_scale):
    """Return full work, drive, block preconditioner and row scales.

    Pairs are ordered (lower, upper). Each source boundary retains its
    Poisson factor; each free scalar retains its own boundary-load
    factor, including Hall terms. ``current_inverse`` and
    ``current_scale`` are the scaled current preconditioner returned
    by ``current_schur_inverse`` before transforming the primitive
    boundary sources into balanced current coordinates.

    The physical W retains all current/scalar blocks. The inverse
    applies a block factorization with exact scalar solves and the
    supplied approximate current Schur inverse. Eliminating scalars
    inside a preconditioner is NOT their static elimination from the
    dynamic equation: H, W, returned states and residuals retain them.
    This explicit NumPy/SciPy solve boundary operates on real arrays.
    """
    local, free = zip(
        *(
            boundary_work_operator(b, s, R)
            for b, s, R in zip(boundaries, scalars, tensors, strict=True)
        ),
        strict=True,
    )
    nc = boundaries[0].count
    offsets = np.r_[nc, nc + np.cumsum([len(indices) for indices in free])]
    size = int(offsets[-1])
    selectors = [
        take_linear_map((size,), np.r_[np.arange(nc), np.arange(start, stop)])
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    work = sum((E.adjoint() @ W @ E for E, W in zip(selectors, local, strict=True)))
    forcing = np.zeros(size)
    for boundary, scalar, drive, indices, select in zip(
        boundaries, scalars, drives, free, selectors, strict=True
    ):
        if drive is None:
            continue
        current = boundary.work(drive[..., None])[:, 0]
        potential = scalar.gradient_work(drive[..., None], rotated=True).reshape(-1)[indices]
        forcing += select.adjoint()(np.r_[current, potential])
    scale = np.concatenate(
        [current_scale, *(s.scale[i] for s, i in zip(scalars, free, strict=True))]
    )

    def precondition(values):
        values = np.asarray(values).reshape(size, -1)
        fields = values.shape[-1]
        current_rhs = values[:nc].copy()
        potentials = []
        for boundary, scalar, R, indices, start, stop in zip(
            boundaries, scalars, tensors, free, offsets[:-1], offsets[1:], strict=True
        ):
            rhs = np.zeros((np.prod(scalar.shape), fields), dtype=values.dtype)
            rhs[indices] = values[start:stop]
            potential = scalar.solve(rhs.reshape(*scalar.shape, fields))
            electric = R @ scalar.gradient(potential, rotated=True)
            current_rhs -= boundary.work(electric)
            potentials.append(potential)
        alpha = (current_inverse @ (current_rhs / current_scale[:, None])) / current_scale[:, None]
        result = np.empty_like(values)
        result[:nc] = alpha
        for boundary, scalar, R, indices, potential, start, stop in zip(
            boundaries, scalars, tensors, free, potentials, offsets[:-1], offsets[1:], strict=True
        ):
            electric = R @ boundary.current(alpha)[0]
            correction = scalar.solve(scalar.gradient_work(electric, rotated=True))
            result[start:stop] = (potential - correction).reshape(-1, fields)[indices]
        return result

    inverse = LinearOperator(
        work.shape, dtype=float, matvec=lambda x: precondition(x)[:, 0], matmat=precondition
    )
    return work, forcing, inverse, scale


def solve_boundary_work(work, inverse, scale, rhs, *, rtol, restart, cycles, callback=None):
    """Solve the full physical work, checking its scaled residual.

    Right-preconditioned GMRES minimizes work, not the inverse's image
    of work. Restart corrections are accumulated in physical state
    coordinates, with the actual work residual recomputed each time.
    This avoids losing small converged digits by applying an ill-scaled
    inverse once to a large accumulated preconditioner coordinate.
    No physical row or singular direction is discarded.
    """
    rhs = np.asarray(rhs) / scale
    rhs_norm = np.linalg.norm(rhs)
    value, residuals = np.zeros_like(rhs), []
    if rhs_norm == 0:
        return value, dict(iterations=0, info=0, relative_residual=0.0, iterative_residuals=[])
    operator = LinearOperator(
        work.shape, dtype=float, matvec=lambda x: (work @ (x / scale)) / scale
    )
    preconditioner = LinearOperator(
        work.shape, dtype=float, matvec=lambda x: scale * (inverse @ (scale * x))
    )
    residual = rhs.copy()
    error = 1.0

    def progress(error):
        residuals.append(float(error) * cycle_norm / rhs_norm)
        if callback is not None:
            callback(residuals[-1])

    for _ in range(cycles):
        cycle_norm = np.linalg.norm(residual)
        correction, _ = gmres(
            operator @ preconditioner,
            residual,
            rtol=0,
            atol=rtol * rhs_norm,
            restart=restart,
            maxiter=1,
            callback=progress,
            callback_type="pr_norm",
        )
        value += preconditioner @ correction
        residual = rhs - operator @ value
        error = np.linalg.norm(residual) / rhs_norm
        if error <= rtol:
            break
    report = dict(
        iterations=len(residuals),
        info=int(not error <= rtol),
        relative_residual=float(error),
        iterative_residuals=residuals,
    )
    return value / scale, report
