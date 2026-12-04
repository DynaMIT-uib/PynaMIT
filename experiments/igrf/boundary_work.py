"""Surface work of ionospheric and upper magnetic loads.

Keep the sampled load map instead of squaring its condition number in
a dense Gram matrix. This changes linear algebra, not the impedance,
quadrature, physical trial space or prescribed incoming field.
"""

import numpy as np


def rotation_drive_derivatives(normal, br, angular_gradient, radius, rate):
    """Surface divergence and radial curl for three rotation axes.

    For v proportional to axis x n, the tangential ideal drive is
    rate * Br * grad_Omega(n.axis). Columns correspond to the Cartesian
    rotation axes. The input gradient is on the unit sphere and the
    two returned derivatives are per unit length on the actual sphere.
    """
    return (rate / radius) * (angular_gradient - 2 * br[:, None] * normal), (
        rate / radius
    ) * np.cross(normal, angular_gradient)


def harmonic_load_work_grid(degree, tensor_moments, *, method="direct"):
    """Integrate work between free surface potentials through degree L.

    Input moments are integrals of Y times the Cartesian load tensor
    over the actual sphere, including its area. Use all real Schmidt
    harmonics from 0 through 2L, in Kompe order. Return unit vectors
    and weighted 3-by-3 tensors for contracting K_test.T R K_trial.
    Both currents must include their physical factor 1/r.

    Each Cartesian component of n cross grad_Omega Y is an angular
    rotation of Y: it stays at the same harmonic degree. A product of
    two such currents therefore sees no tensor modes above 2L. The
    Gauss-Legendre rule integrates this product against the retained
    tensor exactly. It need not resolve an unprojected grazing cusp;
    that enters when measuring the moments on the physical surface.
    This identity does not apply to a nonharmonic FAC return current.
    """
    from kompe import SHBasis, gauss_legendre_grid
    from scripts.tools.check_igrf_spectral_energy import source_synthesis

    highest = 2 * degree
    basis = SHBasis(highest, highest, min_degree=0, legendre_method="scipy")
    moments = np.asarray(tensor_moments)
    if moments.shape != (basis.coefficient_count, 3, 3):
        raise ValueError("Supply Cartesian tensor moments from degree zero through 2L.")
    grid = gauss_legendre_grid(highest)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    normal = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    coefficients = moments.reshape(-1, 9) / norm[:, None]
    load = source_synthesis(normal, basis, coefficients, method=method).reshape(-1, 3, 3)
    return normal, grid.area_weights[:, None, None] * load


def upper_work_factor(normal, direction, alfven_rate, weights, current, drive):
    """Return F, d with work F.T @ (F @ state + d).

    ``current`` is g=-n cross b, with axes (point, component, state).
    ``drive`` is the full ideal electric drive, E.B0=0. ``alfven_rate``
    is v_A divided by the reference radius in the experiment's units.
    The normal and background direction are unit vectors.

    Writing c=n.b0, t=b0-c*n and q=n cross b0, the tangential impedance
    is rate*(|c|*I + q*q.T/(1+|c|)). Its square root is
    sqrt(rate)*(sqrt(|c|)*I + q*q.T/((1+sqrt(|c|))*(1+|c|))).
    Ideality t.E_t=-c*E_n gives the inverse-root drive without dividing
    by c. Both expressions have finite grazing and pole limits.
    The result retains three Cartesian sample components; flattening
    gives the ordinary rectangular least-squares map.
    """
    c = np.einsum("pc,pc->p", normal, direction)
    t = direction - c[:, None] * normal
    q = np.cross(normal, direction)
    root = np.sqrt(abs(c))
    denominator = (1 + root) * (1 + abs(c))
    qg = np.einsum("pc,pck->pk", q, current)
    factor = np.sqrt(weights * alfven_rate)[:, None, None] * (
        root[:, None, None] * current + q[..., None] * (qg / denominator[:, None])[:, None]
    )
    en = np.einsum("pc,pc->p", normal, drive)
    drive_factor = np.sqrt(weights / alfven_rate)[:, None] * (
        drive - en[:, None] * normal - (np.sign(c) * root * en / denominator)[:, None] * t
    )
    return factor.reshape(-1, current.shape[-1]), drive_factor.ravel()
