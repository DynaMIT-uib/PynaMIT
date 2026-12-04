"""Reusable response directions for the full magnetic ODE.

For H xdot + W x = -f after a constant drive change, write x=x_inf+y.
Build a rational Krylov trial from y(0), W^-1 H y(0), ... . Project
the ORIGINAL H and W onto this trial, not an approximate inverse.
This is a temporal approximation, not a smaller physical FAC space.
All spatial coordinates, Hall terms and cross energies remain.

Each new direction needs one expensive H product. Keep H V and W V
to evaluate times, rates and full-space defects without repeating it.
Convergence requires increasing this temporal trial and independently
checking the resulting physical trajectory. No rank filter or altered
mass is used. The small dense exponential is not called an exact
solution of the full spatial ODE.
"""

import numpy as np
from scipy.linalg import expm, solve


def response_directions(H, W, solve_work, initial, scale, dimension, *, prepared=None):
    """Yield growing (V, H V, W V) with scaled double orthogonalization.

    ``solve_work`` solves W u=rhs to an explicitly checked tolerance;
    it must NOT be the approximate preconditioner itself. ``scale``
    only balances the Arnoldi coordinates; the projection uses the
    physical V. ``prepared`` can be a verified saved triple, allowing
    later refinement to reuse every completed expensive product.
    No work is done for output times until the caller requests it.
    """
    if prepared is None:
        V = np.empty((len(initial), 0))
        HV, WV = V.copy(), V.copy()
        candidate = scale * initial
    else:
        V, HV, WV = (np.asarray(a) for a in prepared)
        candidate = scale * solve_work(HV[:, -1]) if V.shape[1] < dimension else None
    while V.shape[1] < dimension:
        before = np.linalg.norm(candidate)
        for _ in range(2):
            Q = scale[:, None] * V
            candidate -= Q @ (Q.T @ candidate)
        norm = np.linalg.norm(candidate)
        if norm <= 64 * np.finfo(float).eps * before:
            return  # Invariant subspace; the caller still checks its residual.
        vector = candidate / norm / scale
        h, w = H @ vector, W @ vector
        V, HV, WV = (
            np.column_stack((old, new))
            for old, new in zip((V, HV, WV), (vector, h, w), strict=True)
        )
        yield V, HV, WV
        if V.shape[1] < dimension:
            candidate = scale * solve_work(h)


def projected_response(V, HV, WV, initial, scale, times):
    """Return displacement, rate, full-space defect and raw small forms.

    Solve V.T H V zdot + V.T W V z = 0. The initial displacement
    belongs to V by construction. Do not symmetrize the magnetic
    mass or the Hall load; inspect their raw numerical defects.
    The reported residual is H V zdot + W V z, NOT only its projection.
    It is a temporal consistency diagnostic, not a Maxwell validation.
    """
    mass, work = V.T @ HV, V.T @ WV
    # x.T H x depends on the symmetric part. eigvalsh(H) alone
    # would silently replace the upper triangle by the lower one.
    # This is only an energy check: the ODE below uses the raw H.
    if np.linalg.eigvalsh((mass + mass.T) / 2).min() <= 0:
        raise ArithmeticError("The projected magnetic energy is not positive; do not evolve it.")
    generator = -solve(mass, work)
    z0 = (scale[:, None] * V).T @ (scale * initial)
    values = np.column_stack([expm(t * generator) @ z0 for t in times])
    rates = generator @ values
    magnetic_work = HV @ rates
    return V @ values, V @ rates, magnetic_work + WV @ values, mass, work, magnetic_work
