"""Independent normal-field modes at dipole footprints."""

import operator

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.math import as_linear_map, get_array_module, take_linear_map
from scipy.special import roots_legendre


def dipole_normal_embedding(basis, degree, *, inner_radius, outer_radius, quadrature_order):
    """Embed low SH and independent footprint tails into finer SH.

    ``basis`` supplies the mean-free SH continuation, not a plotting
    grid. Retain all its modes through ``degree`` and add, at each
    footprint mu_h=+/-sqrt(1-a/R), the normal profiles::

        sin(theta)^abs(m) * phase(m*phi) *
        {sqrt((closed-side distance)_+), log|mu-mu_h|,
         (mu-mu_h)*log|mu-mu_h|}.

    Here mu=cos(theta); each profile has its own real Fourier phase and
    northern/southern amplitude. The square-root singularity represents
    the cap volume-current response; the logarithm represents a current
    sheet's normal trace, and x*log|x| is a next-order footprint term.
    Away from its footprint each profile is a smooth extension.
    No transition width, conductance, or current amplitude enters.

    Remove each profile's low SH coefficients before appending its tail,
    and give each tail unit surface L2 norm. This avoids duplicating the
    retained modes. The constant harmonic is absent, so net normal flux
    is exactly zero. Columns are low SH in basis order, followed by
    north then south, sqrt/log/xlog, and cosine orders 0..M then sine
    orders 1..M. Return a LinearMap from independent magnetic
    coordinates (tesla) to SH coefficients (tesla), NOT values slaved
    to the FAC state or an algebraic cusp correction.

    Use as ``DipoleGap(inner_normal_embedding=...)``. Amplitudes
    retain their own time derivatives, potential continuations, and
    energy/induction cross terms. The continuation is still truncated at
    basis.max_degree: refine it and the explicit quadrature separately.
    It is not an infinite-tail summation or a convergence certificate.
    This is an experimental approximation space, not the default gap
    discretization: the native MAGE residuals are not yet converged.

    Squared-distance quadrature samples both sides of each singularity
    without offsets. SciPy supplies CPU Gaussian nodes; coefficient
    arithmetic and the returned map use the configured array backend.
    """
    degree, order = operator.index(degree), operator.index(quadrature_order)
    if not isinstance(basis, SHBasis) or not basis.omits_constant_mode():
        raise ValueError("Normal enrichment requires a mean-free SHBasis.")
    if degree < max(basis.min_degree, basis.max_order) or basis.max_degree - degree < 6:
        raise ValueError("Retain each longitude order and at least six tail degrees per order.")
    if not (0 < inner_radius < outer_radius < np.inf) or order < 1:
        raise ValueError("Use increasing finite positive radii and a positive quadrature order.")
    xp = get_array_module()
    n = xp.asarray(basis.n)
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    signed_order = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    phases = np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
    nodes, weights = (xp.asarray(value) for value in roots_legendre(order))
    t, dt = (nodes + 1) / 2, weights / 2
    c = np.sqrt(1 - inner_radius / outer_radius)
    columns = []
    for center in (c, -c):
        # mu=center+/-width*t². Neither node set touches its endpoint.
        distance = xp.concatenate((-(center + 1) * t**2, (1 - center) * t**2))
        mu = center + distance
        measure = xp.concatenate((2 * (center + 1) * t * dt, 2 * (1 - center) * t * dt))
        points = SphericalGrid(theta=xp.rad2deg(xp.arccos(mu)), phi=0)
        values = basis.scalar_evaluation_array(points, persist=False)
        logarithm = xp.log(xp.abs(distance))
        profiles = (
            xp.sqrt(xp.where(distance * center < 0, xp.abs(distance), 0)),
            logarithm,
            distance * logarithm,
        )
        for profile in profiles:
            for phase in phases:
                selected = np.flatnonzero(signed_order == phase)
                cosine = np.flatnonzero(signed_order == abs(phase))
                moment = values[:, cosine].T @ (
                    measure * profile * (1 - mu**2) ** (abs(phase) / 2)
                )
                coefficients = moment * (2 * xp.pi if phase == 0 else xp.pi) / norms[selected]
                coefficients = xp.where(n[selected] > degree, coefficients, 0)
                coefficients /= xp.sqrt(xp.sum(norms[selected] * coefficients**2))
                embed = take_linear_map((basis.coefficient_count,), selected).adjoint()
                columns.append(embed(coefficients))
    low = take_linear_map((basis.coefficient_count,), np.flatnonzero(basis.n <= degree)).adjoint()
    return as_linear_map(xp.concatenate((low.to_matrix(), xp.stack(columns, axis=1)), axis=1))
