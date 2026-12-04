"""Independent terminating half-sheets in a dipole gap (experimental).

For each real Fourier phase let F=a*beta*(f/fc)**(1+abs(m)/2)*sign(mu)
on the caps and zero on closed lines. b*=F*grad(phi) has field-aligned
volume and separating-sheet currents. Unlike a paired closed-band sheet,
the two half-sheets terminate independently at the upper grazing circle.
The polar factor regularizes the axis, without giving the sheet a width.

For nonzero longitude order, b* is not solenoidal. Its exact surface
Helmholtz split and an SH Neumann Poisson solution give the paired
junction's canonical representation: an analytic toroidal field and
a resolved solenoidal poloidal field. Angular truncation leaves a
horizontal curl defect. That defect must converge under refinement.
These are magnetic coordinates, not an exterior model or new load law.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, take_linear_map
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_junction import _shell_neumann_green


def grazing_volume_current_coordinates(currents, orders):
    """Represent nonaxisymmetric terminating-mode volume currents.

    The volume part has beta=sign(mu)*p*f^(m/2)/fc^p,
    p=1+m/2. In the cap current basis the factor 1/u cancels
    a linear polynomial u; only its first two coordinates are used.
    This does NOT include the two separating half-sheets. Their
    magnetic amplitudes are -beta north and +beta south. The m=0
    field must be reconstructed as a whole because only the combined
    volume/sheet current has balanced net radial current.
    """
    orders = np.asarray(orders, dtype=int)
    if currents.degree < 1 or np.any((orders == 0) | (abs(orders) > currents.max_order)):
        raise ValueError("Use nonzero resolved orders and at least linear cap coordinates.")
    raw = np.zeros(currents.raw_shape + (orders.size,))
    fc = currents.inner_radius / currents.outer_radius
    for column, order in enumerate(orders):
        m, phase = abs(order), list(currents.orders).index(order)
        amplitude = (1 + m / 2) / fc ** (1 + m / 2)
        pair = amplitude / (m + 2) / np.sqrt([m + 1, m + 3])
        raw[1, phase, :2, column], raw[2, phase, :2, column] = pair, -pair
    xp = get_array_module()
    return currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, orders.size)))


def grazing_volume_current_operator(orders, grid, radii, *, inner_radius, outer_radius):
    """Off-sheet current of the terminating modes, in A/m² per tesla.

    F=a*beta*(f/fc)**p*sign(mu) on caps, p=1+abs(m)/2.
    Away from their separating sheets, curl(F*grad(phi)) is
    (a/M)*dF/df*B0. The solenoidal potential correction has no curl.
    The polar factor therefore carries an ordinary volume current
    as well as the distributional sheet. This evaluator includes
    only that volume part; an on-sheet value is not a delta source.
    """
    xp = get_array_module(radii)
    r = xp.broadcast_to(xp.asarray(radii), (grid.size,))
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    orders = xp.asarray(orders)
    m = xp.abs(orders)
    sine, cosine = xp.sin(theta), xp.cos(theta)
    flux_ratio = outer_radius / r * sine**2
    phase = xp.where(orders < 0, xp.sin(phi[:, None] * m), xp.cos(phi[:, None] * m))
    amplitude = (
        inner_radius
        * outer_radius
        / (MU0 * r[:, None] ** 3)
        * (1 + m / 2)
        * flux_ratio[:, None] ** (m / 2)
        * xp.sign(cosine)[:, None]
        * (xp.abs(cosine) > xp.sqrt(1 - r / outer_radius))[:, None]
        * phase
    )
    direction = xp.stack((2 * cosine, sine, xp.zeros_like(sine)))
    return as_linear_map(direction[..., None] * amplitude[None], input_shape=(orders.size,))


def grazing_toroidal_field(orders, theta, phi, rho, outer_ratio):
    """Analytic, surface-solenoidal field per tesla; angles in radians.

    rho=r/a, outer_ratio=R/a. Evaluate away from the polar axes and
    the separating sheet; values on its jump require one-sided traces.
    A and B below are exact cap integrals of (1-mu)^m and (1+mu)^m.
    They solve the surface Helmholtz equation, not a numerical fit.
    """
    xp = get_array_module(theta, phi, rho)
    theta, phi, rho = xp.broadcast_arrays(theta, phi, rho)
    sine, mu = xp.sin(theta), xp.cos(theta)
    c = xp.sqrt(1 - rho / outer_ratio)
    m = xp.asarray(abs(orders))[None]
    positive = xp.maximum(m, 1)
    mu, c, sine, rho, phi = (v[:, None] for v in (mu, c, sine, rho, phi))
    phase = xp.where(xp.asarray(orders)[None] < 0, xp.sin(m * phi), xp.cos(m * phi))
    derivative = m * xp.where(xp.asarray(orders)[None] < 0, xp.cos(m * phi), -xp.sin(m * phi))

    def integral(x):
        upper = (1 - xp.maximum(x, c)) ** (positive + 1)
        lower = xp.where(x < -c, (1 - x) ** (positive + 1) - (1 + c) ** (positive + 1), 0)
        return (upper - lower) / (positive + 1)

    t = xp.log(xp.tan(theta / 2))[:, None]
    left = xp.exp(-positive * t) * integral(mu)
    right = -xp.exp(positive * t) * integral(-mu)
    C = outer_ratio ** (1 + m / 2) * rho ** (-2 - m / 2)
    raw = C * sine ** (m + 1) * xp.sign(mu) * (abs(mu) > c) * phase
    meridional = -C * derivative * (left - right) / (2 * sine)
    azimuthal = raw - C * m * phase * (left + right) / (2 * sine)
    return xp.stack((xp.zeros_like(raw), meridional, azimuthal))


def _cap_moments(degrees, orders, c):
    """Schmidt latitude integrals of sign(mu)*sin(theta)^m on caps.

    Selected n+m are odd, with n>m. Integrate the associated-Legendre
    equation once at c; this avoids nested quadrature and retains the
    moving current-sheet location exactly.
    """
    xp = get_array_module(c)
    values = {}
    diagonal = xp.ones_like(c)
    sine = xp.sqrt(1 - c * c)
    for m in range(1, int(np.max(abs(orders))) + 1):
        diagonal = diagonal * sine * (1 if m == 1 else np.sqrt((2 * m - 1) / (2 * m)))
        selected = degrees[abs(orders) == m]
        if not selected.size:
            continue
        previous, before = diagonal, xp.zeros_like(c)
        for n in range(m + 1, int(np.max(selected)) + 1):
            factor = np.sqrt(n * n - m * m)
            current = (2 * n - 1) / factor * c * previous
            current -= np.sqrt(((n - 1) ** 2 - m * m) / (n * n - m * m)) * before
            if (n + m) % 2:
                values[n, m] = (
                    2
                    * sine**m
                    * (factor * previous - (n - m) * c * current)
                    / ((n - m) * (n + m + 1))
                )
            before, previous = previous, current
    return xp.stack([values[n, abs(m)] for n, m in zip(degrees, orders, strict=True)], axis=-1)


def grazing_poloidal_coefficients(
    basis, orders, radii, *, inner_radius, outer_radius, quadrature_order
):
    """SH (B_r,B_cf) coefficients of the solenoidal correction.

    Shape (Nradii,Nsh,Norders), per tesla. The radial Neumann Green
    integral is split at each evaluation radius. The same angular
    truncation is used in both Helmholtz and Poisson corrections.
    Consequently div(b)=0 even at finite degree; j cross B0 is a
    separately convergent identity. Both magnetic normal traces vanish.
    """
    if not basis.schmidt_quasi_normalized or basis.min_degree != 1:
        raise ValueError("This experiment uses a mean-free Schmidt SH basis.")
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 1 or not orders.size or max(abs(orders)) > basis.max_order:
        raise ValueError("Resolve the requested signed Fourier orders in the SH basis.")
    xp = get_array_module(radii)
    rho, inverse = xp.unique(xp.atleast_1d(xp.asarray(radii)) / inner_radius, return_inverse=True)
    U = outer_radius / inner_radius
    if not 1 < U < np.inf or bool(xp.any((rho < 1) | (rho > U))):
        raise ValueError("Use increasing gap radii and evaluation radii inside the gap.")
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    selected = np.flatnonzero(
        np.isin(signed, -orders[orders != 0]) & ((basis.n + abs(signed)) % 2 == 1)
    )
    if not selected.size:
        zeros = xp.zeros((inverse.size, basis.coefficient_count, orders.size))
        return zeros, zeros
    n, m = basis.n[selected], signed[selected]
    phase = xp.asarray((m[:, None] == -orders[None]) * -orders[None])
    norm = xp.asarray(4 / (2 * n + 1))
    nodes, weights = (xp.asarray(value) for value in roots_legendre(quadrature_order))
    c_at_r = xp.sqrt(1 - rho / U)
    lo = xp.stack((xp.zeros_like(rho), c_at_r), axis=1)
    hi = xp.stack((c_at_r, xp.full_like(rho, xp.sqrt(1 - 1 / U))), axis=1)
    c = (lo + hi)[..., None] / 2 + (hi - lo)[..., None] * nodes / 2
    t = U * (1 - c * c)
    dt = U * c * (hi - lo)[..., None] * weights
    source = _cap_moments(n, m, c) / norm
    source *= (U / t[..., None]) ** (1 + abs(m) / 2)
    G, dG = _shell_neumann_green(n, rho[:, None, None, None], t[..., None], U)
    value = xp.einsum("rsqn,rsqn,rsq->rn", G, source, dt)
    derivative = xp.einsum("rsqn,rsqn,rsq->rn", dG, source, dt)
    angular = -_cap_moments(n, m, c_at_r) / (norm * n * (n + 1))
    angular *= U ** (1 + abs(m) / 2) / rho[:, None] ** (2 + abs(m) / 2)
    synthesis = take_linear_map((basis.coefficient_count,), selected).adjoint()
    result = []
    for values in (-derivative, angular - value / rho[:, None]):
        result.append(
            xp.moveaxis(synthesis(xp.moveaxis(values[..., None] * phase, 1, 0)), 0, 1)[inverse]
        )
    return tuple(result)


def grazing_current_field_operator(
    basis, orders, grid, radii, *, inner_radius, outer_radius, quadrature_order
):
    """Combine the analytic toroidal and resolved poloidal fields."""
    xp = get_array_module(radii)
    orders = np.asarray(orders, dtype=int)
    radii = xp.broadcast_to(xp.asarray(radii), (grid.size,))
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    if bool(xp.any((theta <= 0) | (theta >= xp.pi))):
        raise ValueError("This off-axis experiment requires polar limits on the axes.")
    # Compare angles: sin(theta)**2 rounds to one near the upper
    # equator even for distinct off-sheet quadrature points.
    sheet_theta = xp.arccos(xp.sqrt(1 - radii / outer_radius))
    if bool(xp.any((theta == sheet_theta) | (theta == xp.pi - sheet_theta))):
        raise ValueError("The separating sheet requires one-sided field limits.")
    field = grazing_toroidal_field(
        orders, theta, phi, radii / inner_radius, outer_radius / inner_radius
    )
    radial, tangential = grazing_poloidal_coefficients(
        basis,
        orders,
        radii,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        quadrature_order=quadrature_order,
    )
    correction = xp.concatenate(
        (
            xp.einsum("pn,pnk->pk", basis.scalar_evaluation_array(grid, persist=False), radial)[
                None
            ],
            xp.einsum(
                "cpn,pnk->cpk", basis.surface_gradient_array(grid, persist=False), tangential
            ),
        )
    )
    return as_linear_map(field + correction, input_shape=(len(orders),))
