"""Solenoidal magnetic reconstruction of the separating current sheet.

The toroidal field is analytic in dipole latitude and Fourier longitude.
A finite spherical-harmonic poloidal field supplies its resolved current
closure. One field defines volume values, boundary traces and energy.
Its unresolved curl is horizontal DF, not magnetic divergence.
An independent harmonic double layer remains available for convergence
checks away from its singular integration surface.
"""

import operator

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    get_backend,
    take_linear_map,
)
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_currents import _dipole_energy_quadrature
from pynamit.simulation.electrodynamics.gap_field import _shell_poloidal_weights


def _shell_neumann_green(degrees, radius, source_radius, outer_radius):
    """G and dG/dr for ((r^2 h')' - l(l+1)h)=s on [1, outer_radius].

    Neumann conditions hold at both ends; degrees must be positive.
    The derivative jump is r^2[G_r]=1. Factor the regular/irregular
    solid-harmonic products into bounded ratios to avoid large powers.
    All arguments use dimensionless radii and ordinary broadcasting.
    """
    xp = get_array_module(radius, source_radius)
    n = xp.asarray(degrees)
    r, t, U = xp.asarray(radius), xp.asarray(source_radius), outer_radius
    lower, upper = xp.minimum(r, t), xp.maximum(r, t)
    c = n / (n + 1)
    power = 2 * n + 1
    # G = base * [1+c*lower^(-power)] * [1+(upper/U)^power/c].
    # Its derivative contains these image powers minus one. expm1
    # retains those differences near a boundary and makes the exact
    # Neumann traces zero without a floor or a boundary tolerance.
    lower_difference = xp.expm1(-power * xp.log1p(lower - 1))
    upper_difference = xp.expm1(power * xp.log1p((upper - U) / U))
    lower_factor = 1 + c * (1 + lower_difference)
    upper_factor = 1 + (1 + upper_difference) / c
    denominator = power * xp.expm1(-power * xp.log1p(U - 1))
    base = xp.exp(n * xp.log(lower / upper)) / (upper * denominator)
    value = base * lower_factor * upper_factor
    derivative = (
        base
        / r
        * xp.where(
            t <= r, (n + 1) * upper_difference * lower_factor, -n * lower_difference * upper_factor
        )
    )
    return value, derivative


def _closed_band_legendre_integrals(basis, degrees, orders, cosines):
    """Integrate P_n^m(mu)/(1-mu^2) over the closed band [-c,c].

    Positive m and even n+m are the junction's nonzero latitude moments.
    A two-degree recurrence uses P_(n-1)^m(c); the diagonal integral
    reduces to integrals of (1-mu^2)^(m/2-1). No nested quadrature or
    approximation of the moving boundary is needed. Both Schmidt
    quasi-normalized and unnormalized Langel conventions are retained.
    Output shape is cosines.shape+(len(degrees),).
    """
    xp = get_array_module(cosines)
    c = xp.asarray(cosines)
    orders = np.abs(orders)
    normalized = basis.schmidt_quasi_normalized
    diagonal_integrals = {1: 2 * xp.arcsin(c), 2: 2 * c}
    diagonal_scale = 1.0
    values = {}
    for m in range(1, int(np.max(orders)) + 1):
        if m > 1 and normalized:
            diagonal_scale *= np.sqrt((2 * m - 1) / (2 * m))
        if m > 2:
            diagonal_integrals[m] = (
                2 * c * (1 - c**2) ** ((m - 2) / 2) + (m - 2) * diagonal_integrals[m - 2]
            ) / (m - 1)
        selected = degrees[orders == m]
        if selected.size == 0:
            continue
        integral = diagonal_scale * diagonal_integrals[m]
        previous = diagonal_scale * (1 - c**2) ** (m / 2)
        before_previous = xp.zeros_like(c)
        values[m, m] = integral
        for n in range(m + 1, int(np.max(selected)) + 1):
            if normalized:
                denominator = np.sqrt(n**2 - m**2)
                ratio = np.sqrt(((n - 1) ** 2 - m**2) / (n**2 - m**2))
                current = (2 * n - 1) / denominator * c * previous - ratio * before_previous
                if (n + m) % 2 == 0:
                    integral = (
                        n / (n - 1) * ratio * integral
                        - 2 * (2 * n - 1) / ((n - 1) * denominator) * previous
                    )
            else:
                ratio = ((n - 1) ** 2 - m**2) / ((2 * n - 1) * (2 * n - 3))
                current = c * previous - ratio * before_previous
                if (n + m) % 2 == 0:
                    integral = n / (n - 1) * ratio * integral - 2 / (n - 1) * previous
            if (n + m) % 2 == 0:
                values[n, m] = integral
            before_previous, previous = previous, current
    return xp.stack([values[n, m] for n, m in zip(degrees, orders, strict=True)], axis=-1)


def _junction_neumann_coefficients(basis, orders, rho, outer_ratio, quadrature_order):
    """Integrate chi on unique radii and nonzero harmonic modes."""
    xp = get_array_module(rho)
    U = outer_ratio
    n = np.asarray(basis.n)
    signed_m = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    selected = np.flatnonzero(
        np.isin(signed_m, -orders[orders != 0]) & ((n + abs(signed_m)) % 2 == 0)
    )
    degrees, source_orders = n[selected], signed_m[selected]
    # d_phi cos=-m sin, d_phi sin=m cos. Longitude orthogonality
    # cancels pi; latitude normalization also supports unnormalized SH.
    phase_derivative = xp.asarray((source_orders[:, None] == -orders[None, :]) * -orders[None, :])
    if selected.size == 0:
        empty = xp.zeros((rho.size, 0))
        return selected, empty, empty, empty, phase_derivative
    nodes, weights = (xp.asarray(v) for v in roots_legendre(quadrature_order))
    norms = (
        4
        * basis.scalar_smoothness_operator().diagonal()[selected] ** 2
        / (degrees * (degrees + 1))
    )

    # t=U*(1-c^2) removes the square-root endpoint of the closed band.
    # Integrate separately below and above the evaluation radius.
    c_at_r = xp.sqrt(1 - rho / U)
    lower = xp.stack((xp.zeros_like(c_at_r), c_at_r), axis=1)
    upper = xp.stack((c_at_r, xp.full_like(c_at_r, xp.sqrt(1 - 1 / U))), axis=1)
    c = (lower + upper)[..., None] / 2 + (upper - lower)[..., None] * nodes / 2
    dt = U * c * (upper - lower)[..., None] * weights
    t = U * (1 - c**2)
    source = _closed_band_legendre_integrals(basis, degrees, source_orders, c) / norms
    G, dG = _shell_neumann_green(degrees, rho[:, None, None, None], t[..., None], U)
    value = xp.einsum("rsqk,rsqk,rsq->rk", G, source, dt)
    derivative = xp.einsum("rsqk,rsqk,rsq->rk", dG, source, dt)

    # Surface Helmholtz potential: Delta_Omega(psi)=div_Omega(b_star).
    # Its latitude source is the same closed-band source as chi above.
    source = _closed_band_legendre_integrals(basis, degrees, source_orders, c_at_r) / norms
    angular = -source / (rho[:, None] * degrees * (degrees + 1))
    return selected, value, derivative, angular, phase_derivative


def junction_potential_coefficients(
    basis, orders, radii, *, inner_radius, outer_radius, quadrature_order=48
):
    """Return SH coefficients of chi and its physical radial derivative.

    The junction's poloidal field is grad_Omega(psi_N)-grad(chi_N).
    Arrays have shape (Nradii,Nsh,Norders) per magnetic coordinate beta
    in tesla. Thus chi coefficients have units metres and dchi/dr
    is dimensionless; multiply by beta for T*m and T respectively.
    In particular the magnetic radial coefficients are -dchi/dr.
    Positive/zero Fourier orders are cosine phases, negative sine.
    The axisymmetric primitive is already solenoidal, so chi=0.

    This is the radial potential in the canonical solenoidal poloidal
    field. Its partner is the equally truncated angular Helmholtz
    potential; the remaining toroidal field is not SH truncated.
    Repeated radii share the integration before their order is restored.
    """
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 1 or orders.size == 0 or np.max(abs(orders)) > basis.max_order:
        raise ValueError("orders must be a nonempty Fourier list resolved by the SH basis.")
    if not 0 < inner_radius < outer_radius or basis.min_degree != 1:
        raise ValueError("Use increasing positive radii and a mean-free SH basis.")
    xp = get_array_module(radii)
    radii = xp.atleast_1d(xp.asarray(radii))
    if (
        radii.ndim != 1
        or radii.size == 0
        or bool(xp.any(~xp.isfinite(radii) | (radii < inner_radius) | (radii > outer_radius)))
    ):
        raise ValueError("Evaluation radii must be a nonempty vector within the gap.")
    rho, indices = xp.unique(radii / inner_radius, return_inverse=True)
    selected, value, derivative, _, phase = _junction_neumann_coefficients(
        basis, orders, rho, outer_radius / inner_radius, quadrature_order
    )
    if selected.size == 0:
        zeros = xp.zeros((radii.size, basis.coefficient_count, orders.size))
        return zeros, zeros
    synthesis = take_linear_map((basis.coefficient_count,), selected).adjoint()
    coefficients = tuple(
        xp.moveaxis(synthesis(xp.moveaxis(values[..., None] * phase, 1, 0)), 0, 1)[indices]
        for values in (value, derivative)
    )
    return inner_radius * coefficients[0], coefficients[1]


def _junction_toroidal_field(orders, theta, phi, rho, outer_ratio):
    """Exact surface-solenoidal part of a Fourier closed-band primitive.

    In t=log(tan(theta/2)), T=atanh(sqrt(1-r/R)), the Helmholtz
    potential obeys psi_tt-m^2*psi=-m*a/r on |t|<T and zero outside.
    Bounded exponential ratios also retain the analytic polar limit.
    Evaluate off the separating sheet. Its field has distinct one-sided
    traces; floating-point classification is not a trace selector.
    """
    xp = get_array_module(theta, phi, rho)
    sine, cosine = xp.sin(theta), xp.cos(theta)
    closed = sine**2 / rho > 1 / outer_ratio
    m = xp.asarray(abs(orders))
    positive_m = xp.maximum(m, 1)
    phase = phi[:, None] * m
    meridional = xp.where(xp.asarray(orders < 0), -xp.cos(phase), xp.sin(phase))
    azimuthal = xp.where(xp.asarray(orders < 0), xp.sin(phase), xp.cos(phase))
    cap = xp.sqrt(1 - rho / outer_ratio)
    exponential_T = xp.sqrt((1 - cap) / (1 + cap))[:, None]
    # q=exp(-|t|). These expressions divide by sin(theta) analytically
    # in each cap, so no shifted polar coordinate or 0/0 is needed.
    q = (sine / (1 + xp.abs(cosine)))[:, None]
    polar_factor = (1 + xp.abs(cosine))[:, None]
    smaller = (q * exponential_T) ** (positive_m - 1) * exponential_T / polar_factor
    larger_cap = (q / exponential_T) ** (positive_m - 1) / (polar_factor * exponential_T)
    q_inside = xp.where(closed[:, None], q, 1)
    sine_inside = xp.where(closed, sine, 1)[:, None]
    larger_closed = (exponential_T / q_inside) ** positive_m / sine_inside
    larger = xp.where(closed[:, None], larger_closed, larger_cap)
    theta_field = -xp.sign(cosine)[:, None] * (larger - smaller) * meridional / (2 * rho[:, None])
    phi_field = (
        xp.where(closed[:, None], larger + smaller, smaller - larger)
        * azimuthal
        / (2 * rho[:, None])
    )
    axisymmetric = xp.where(closed, 1 / (rho * xp.where(closed, sine, 1)), 0)
    phi_field = xp.where(m == 0, axisymmetric[:, None], phi_field)
    return xp.stack((xp.zeros_like(phi_field), theta_field, phi_field))


def junction_current_field_operator(
    basis, orders, grid, radii, *, inner_radius, outer_radius, quadrature_order=48
):
    """Map Fourier amplitudes (tesla) to a junction magnetic field.

    For signed order m, F=a*beta*H(f-a/R)*phase(m*phi), with
    f=a*sin(theta)^2/r; positive/zero orders use cosine, negative sine.
    b*=F*grad(phi) has the exact field-aligned sheet curl. Its exact
    surface Helmholtz decomposition is b*=b_tor+grad_Omega(psi).
    Keep b_tor analytically and retain the same SH degrees in psi_N
    and the Neumann potential chi_N, Delta(chi_N)=div(b*_N). Then::

        b = b_tor + grad_Omega(psi_N) - grad(chi_N).

    This field is solenoidal, keeps the exact sheet jump and the exact
    radial/curl-free current, and has only an unresolved horizontal DF
    curl defect above the retained degree. Refine this defect;
    finite degree does not give a locally current-free field. Nonzero
    orders have an upper tangential gradient with zero scalar FAC work.
    The axisymmetric mode is exact. Evaluate off the separating sheet:
    its one-sided traces differ, and floating-point classification
    does not specify an on-sheet trace or a path-independent apex value.
    Quadrature is split at each evaluation radius and the current sheet;
    no point samples approximate delta-function currents.

    Setup integrates exact latitude moments against the radial Green
    function. Application is one ordinary backend-native LinearMap.
    Coordinates are physical metres and (r,theta,phi) components.
    """
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 1 or orders.size == 0 or np.max(abs(orders)) > basis.max_order:
        raise ValueError("orders must be a nonempty Fourier list resolved by the SH basis.")
    if not 0 < inner_radius < outer_radius or basis.min_degree != 1:
        raise ValueError("Use increasing positive radii and a mean-free SH basis.")
    xp = get_array_module(radii)
    rho = xp.broadcast_to(xp.asarray(radii), (grid.size,)) / inner_radius
    U = outer_radius / inner_radius
    if bool(xp.any((rho < 1) | (rho > U))):
        raise ValueError("Evaluation radii must lie inside the gap, including its boundaries.")
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    field = _junction_toroidal_field(orders, theta, phi, rho, U)
    if np.all(orders == 0):
        return as_linear_map(field, input_shape=(orders.size,), output_shape=(3, grid.size))
    radii_unique, indices = xp.unique(rho, return_inverse=True)
    selected, value, derivative, angular, phase_derivative = _junction_neumann_coefficients(
        basis, orders, radii_unique, U, quadrature_order
    )
    value, derivative, angular = value[indices], derivative[indices], angular[indices]
    Y = basis.scalar_evaluation_array(grid, persist=False)[:, selected]
    gradient = basis.surface_gradient_array(grid, persist=False)[..., selected]
    radial = xp.einsum("pk,pk,ko->po", derivative, Y, phase_derivative)
    horizontal = xp.einsum(
        "pk,cpk,ko->cpo", angular - value / rho[:, None], gradient, phase_derivative
    )
    poloidal = xp.concatenate((-radial[None], horizontal))
    return as_linear_map(field + poloidal, input_shape=(orders.size,), output_shape=(3, grid.size))


def junction_energy_metric(basis, orders, *, inner_radius, outer_radius, quadrature_order):
    """Energy of the same analytic-toroidal/SH-poloidal sheet field.

    Toroidal and poloidal fields are angularly orthogonal. The Neumann
    projection identity within the retained poloidal subspace gives::

        integral |b|² = integral |b_tor|²
          + integral grad_Omega(psi_N).(grad_Omega(psi_N)-grad(chi_N)).

    The toroidal angular norm is analytic, including its polar caps.
    SH orthogonality integrates the poloidal part. Increasing degree
    adds orthogonal poloidal fields, so energy converges from below.
    No singular source rings are squared. Longitude orthogonality makes
    the metric diagonal; r=R*(1-c²) resolves the apex without a cutoff.
    Return a diagonal LinearMap in joules per tesla squared.
    """
    orders = np.asarray(orders, dtype=int)
    modes, inverse = np.unique(abs(orders), return_inverse=True)
    if np.unique(orders).size != orders.size:
        raise ValueError("Junction orders must be distinct signed Fourier modes.")
    xp = get_array_module()
    nodes, weights = roots_legendre(quadrature_order)
    cap = np.sqrt(1 - inner_radius / outer_radius)
    cosines, dc = cap * (nodes + 1) / 2, cap * weights / 2
    metric = xp.zeros(modes.size)
    gradient_norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    positive_modes = xp.asarray(np.maximum(modes, 1))
    for c, weight in zip(cosines, dc, strict=True):
        radius = outer_radius * (1 - c**2)
        dr = 2 * outer_radius * c * weight
        T = np.arctanh(c)
        toroidal_norm = (
            xp.pi
            * (inner_radius / radius) ** 2
            * xp.where(
                xp.asarray(modes) == 0, 4 * T, -xp.expm1(-2 * positive_modes * T) / positive_modes
            )
        )
        selected, value, _, angular, phase = _junction_neumann_coefficients(
            basis,
            modes,
            xp.asarray([radius / inner_radius]),
            outer_radius / inner_radius,
            quadrature_order,
        )
        psi = angular[0, :, None] * phase
        chi_over_r = value[0, :, None] * phase * (inner_radius / radius)
        poloidal_norm = xp.einsum("k,ko,ko->o", gradient_norms[selected], psi, psi - chi_over_r)
        metric += (radius**2 * dr / MU0) * (toroidal_norm + poloidal_norm)
    return diagonal_linear_map(metric[inverse])


def junction_coupled_energy_matrix(
    currents,
    field_basis,
    horizontal_current,
    junction_basis,
    orders,
    shell_edges,
    *,
    quadrature_order,
    radial_order,
):
    """Integrate a common positive Gram of volume-current and sheet B.

    Coordinates are the connected volume currents followed by signed
    Fourier sheet amplitudes, all in tesla. Return H in J/T^2 so that
    U=beta.T@H@beta/2. At each radius, toroidal and poloidal fields are
    angularly orthogonal. Assemble each sector as one joint Gram::

        H = integral ([B_T,current,B_T,sheet].T [B_T,current,B_T,sheet]
                    + [B_P,current,B_P,sheet].T [B_P,current,B_P,sheet])
                    dV/mu0.

    Toroidal values share positive cap/closed latitude quadrature;
    longitude products and poloidal SH products are exact. Both sectors
    share radial nodes split at reconstruction cells. A small energy
    formed by canceling volume and sheet fields is therefore integrated
    directly, never by subtracting independently approximated self and
    cross energies. Quadrature still needs convergence in such weak
    directions; positive definiteness alone is not an accuracy test.
    No eigenvalue clipping, damping or extra coordinates are introduced.
    """
    edges = np.asarray(shell_edges, dtype=float)
    orders = np.asarray(orders, dtype=int)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or np.any(np.diff(edges) <= 0)
        or edges[0] != currents.inner_radius
        or edges[-1] != currents.outer_radius
    ):
        raise ValueError("Shell edges must span the gap in increasing order.")
    if orders.ndim != 1 or orders.size == 0 or np.unique(orders).size != orders.size:
        raise ValueError("Supply distinct signed Fourier junction orders.")
    if max(abs(orders)) > junction_basis.max_order:
        raise ValueError("The junction basis must retain every sheet longitude order.")
    radial_order, quadrature_order = map(operator.index, (radial_order, quadrature_order))
    if min(radial_order, quadrature_order) < 1:
        raise ValueError("Quadrature orders must be positive.")
    horizontal_current = as_linear_map(horizontal_current)
    if horizontal_current.output_shape != (
        edges.size - 1,
        field_basis.coefficient_count,
    ) or horizontal_current.input_shape != (currents.coefficient_count,):
        raise ValueError("Horizontal current must use the declared cells, basis and currents.")
    modes = (
        *junction_basis.cosine_index_pairs,
        *((n, -m) for n, m in junction_basis.sine_index_pairs),
    )
    mode_index = {mode: i for i, mode in enumerate(modes)}
    current_modes = (
        *field_basis.cosine_index_pairs,
        *((n, -m) for n, m in field_basis.sine_index_pairs),
    )
    if not all(mode in mode_index for mode in current_modes):
        raise ValueError("The junction basis must contain all current poloidal harmonics.")
    indices = np.asarray([mode_index[mode] for mode in current_modes])
    xp = get_array_module(*horizontal_current.backend_operands)
    degrees = xp.asarray(junction_basis.n)
    N = degrees * (degrees + 1)
    norms = 4 * xp.pi * junction_basis.scalar_smoothness_operator().diagonal() ** 2 / N
    n = xp.asarray(field_basis.n)
    current_norms = (
        4 * xp.pi * field_basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    )
    embedding = take_linear_map((junction_basis.coefficient_count,), indices).adjoint()
    embedding = embedding @ diagonal_linear_map(xp.sqrt(current_norms / norms[indices]))
    cells = horizontal_current.to_array()
    a, R = edges[0], edges[-1]
    count = currents.coefficient_count + orders.size
    metric = xp.zeros((count, count))
    angular_order = max(quadrature_order, currents.degree + currents.max_order + 2)
    max_order = max(currents.max_order, int(max(abs(orders))))
    for radius, dr, grid in _dipole_energy_quadrature(
        edges, max_order, angular_order, radial_order
    ):
        # The analytic toroidal fields share precisely the same samples
        # and weights, including their mixed current/sheet terms.
        # Accumulate the joint Gram in point batches. All quadrature
        # nodes and current-sheet cross terms are retained, without a
        # full latitude-by-source-by-polynomial temporary.
        for start in range(0, grid.size, 512):
            part = slice(start, start + 512)
            samples = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
            volume_toroidal = currents.toroidal_field_operator(
                samples, radius, quadrature_order=quadrature_order
            ).to_array()[1:]
            theta = xp.deg2rad(xp.asarray(samples.theta))
            phi = xp.deg2rad(xp.asarray(samples.phi))
            sheet_toroidal = _junction_toroidal_field(
                orders, theta, phi, xp.full(samples.size, radius / a), R / a
            )[1:]
            toroidal = xp.concatenate((volume_toroidal, sheet_toroidal), axis=-1)
            weights = radius**2 * dr / MU0 * xp.asarray(grid.area_weights[part])
            weighted = (xp.sqrt(weights)[None, :, None] * toroidal).reshape(-1, count)
            metric = metric + weighted.T @ weighted
        if max_order == 0:
            # Axisymmetric dipole currents have no poloidal field.
            continue

        # Preserve the poloidal coefficient structure: no large angular
        # field array is needed to recover SH orthogonality.
        radial, tangential = _shell_poloidal_weights(
            field_basis.n, xp.asarray([radius]), xp.asarray(edges)
        )
        radial = embedding(xp.einsum("sk,skb->kb", radial[0], cells))
        tangential = embedding(xp.einsum("sk,skb->kb", tangential[0], cells))
        selected, value, derivative, angular, phase = _junction_neumann_coefficients(
            junction_basis, orders, xp.asarray([radius / a]), R / a, quadrature_order
        )
        synthesis = take_linear_map((junction_basis.coefficient_count,), selected).adjoint()
        sheet_radial = synthesis(-derivative[0, :, None] * phase)
        sheet_tangential = synthesis((angular[0] - a / radius * value[0])[:, None] * phase)
        radial = xp.concatenate((radial, sheet_radial), axis=1)
        tangential = xp.concatenate((tangential, sheet_tangential), axis=1)
        weights = radius**2 * dr / MU0 * norms
        weighted = xp.concatenate(
            (xp.sqrt(weights)[:, None] * radial, xp.sqrt(weights * N)[:, None] * tangential)
        )
        metric = metric + weighted.T @ weighted
    return metric


def junction_cross_energy(current_field, basis, orders, shell_edges, *, quadrature_order):
    """Pair a solenoidal zero-normal current field with the sheet.

    current_field(grid,r) maps volume-current coordinates to B, in
    tesla per input coordinate. Since it is solenoidal with zero normal
    trace, its inner product with grad(chi) is zero. The omitted angular
    Helmholtz tail is orthogonal to every toroidal field and to poloidal
    harmonics retained by the junction basis. Therefore that basis must
    contain all poloidal degrees of current_field. Under this condition
    only the bounded primitive b_star is integrated. Every cross term is
    retained, with quadrature split at radial reconstruction cells.
    No singular source evaluation or fitted energy is used.
    """
    a, R = float(shell_edges[0]), float(shell_edges[-1])
    orders = np.asarray(orders, dtype=int)
    nodes, weights = roots_legendre(quadrature_order)
    mu_nodes, mu_weights = roots_legendre(max(quadrature_order, basis.max_degree + 1))
    longitude_count = 2 * max(basis.max_order, int(np.max(abs(orders)))) + 1
    longitudes = np.arange(longitude_count) * 360 / longitude_count
    metric = None
    for lower, upper in zip(shell_edges[:-1], shell_edges[1:], strict=True):
        c0, c1 = np.sqrt(1 - np.asarray([upper, lower]) / R)
        for c, dc in zip((c0 + c1 + (c1 - c0) * nodes) / 2, (c1 - c0) * weights / 2, strict=True):
            radius = R * (1 - c**2)
            mu = np.repeat(c * mu_nodes, longitudes.size)
            phi = np.tile(longitudes, mu_nodes.size)
            grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=phi)
            values = current_field(grid, radius).to_array()[2]
            xp = get_array_module(values)
            phase = np.deg2rad(phi[:, None]) * abs(orders)
            phase = np.where(orders < 0, np.sin(phase), np.cos(phase))
            raw = a / (radius * np.sqrt(1 - mu**2))[:, None] * phase
            volume = (
                radius**2
                * (2 * R * c * dc)
                / MU0
                * np.repeat(c * mu_weights, longitudes.size)
                * (2 * np.pi / longitudes.size)
            )
            contribution = xp.einsum("pk,p,po->ko", values, xp.asarray(volume), xp.asarray(raw))
            metric = contribution if metric is None else metric + contribution
    return metric


def _coulomb_fourier_integrals(rho, source_rho, dz, max_order, *, orders=None):
    """Azimuthal averages of cos(m*phi)/distance^(1,3,5).

    Integrate the Coulomb kernel analytically using Q_(m-1/2)(chi).
    Its Legendre ODE supplies both radial derivatives. The positive
    hypergeometric expression avoids unstable forward recurrence at
    large chi. At the axis, the kernel is independent of longitude.
    This special-function boundary has NumPy/SciPy and JAX equivalents;
    arrays never transfer to the host in the JAX path. Optional integer
    orders select output columns before evaluating expensive special
    functions; max_order still controls the same near-ring branch.
    """
    xp = get_array_module(rho, source_rho, dz)
    if get_backend(rho, source_rho, dz) == "jax":
        from jax.scipy.special import gammaln, hyp2f1
    else:
        from scipy.special import gammaln, hyp2f1

    B = 2 * rho * source_rho
    meridional_distance_squared = (rho - source_rho) ** 2 + dz**2
    # The exact B=0 branch is analytic, not a shifted polar radius.
    on_axis = B == 0
    B = xp.where(on_axis, 1, B)
    delta = xp.where(on_axis, 1, meridional_distance_squared / B)
    chi, denominator = 1 + delta, delta * (2 + delta)
    orders = np.arange(max_order + 1) if orders is None else np.asarray(orders)
    needed, indices = np.unique(np.r_[orders, orders + 1], return_inverse=True)
    current, following = np.split(indices, 2)
    nu = xp.asarray(needed) - 0.5
    # Near a source ring, forming chi**-2 rounds away the separation:
    # it can equal one even though delta is strictly positive. Use
    # complete elliptic integrals with their COMPLEMENTARY parameter
    # delta/(2+delta), then the well-conditioned near-ring recurrence.
    # Away from the ring the positive hypergeometric form avoids the
    # growing solution contaminating that recurrence at high order.
    near = (max_order + 2) ** 2 * delta <= 0.5
    d = xp.where(near, delta, 1)
    a, b = xp.ones_like(d), xp.sqrt(d / (2 + d))
    total, weight = 1 / (2 + d), 1
    for _ in range(12):
        c = (a - b) / 2
        total = total + weight * c**2
        a, b = (a + b) / 2, xp.sqrt(a * b)
        weight *= 2
    K = xp.pi / (2 * a)
    E = K * (1 - total)
    q0 = xp.sqrt(2 / (2 + d)) * K
    q1 = (1 + d) * q0 - xp.sqrt(2 * (2 + d)) * E
    values = [q0, q1]
    for m in range(1, max_order + 1):
        values.append((2 * m * (1 + d) * values[-1] - (m - 0.5) * values[-2]) / (m + 0.5))
    far_chi = xp.where(near, 2, chi)[..., None]
    Q = xp.exp(
        xp.log(xp.pi) / 2 + gammaln(nu + 1) - gammaln(nu + 1.5) - (nu + 1) * xp.log(2 * far_chi)
    ) * hyp2f1((nu + 2) / 2, (nu + 1) / 2, nu + 1.5, far_chi**-2)
    Q = xp.where(near[..., None], xp.stack(values, axis=-1)[..., needed], Q)
    Q, next_Q = Q[..., current], Q[..., following]
    nu = xp.asarray(orders) - 0.5
    chi = chi[..., None]
    dQ = (nu + 1) * (next_Q - chi * Q) / denominator[..., None]
    ddQ = (nu * (nu + 1) * Q - 2 * chi * dQ) / denominator[..., None]
    I1 = xp.sqrt(2) / xp.pi * Q / xp.sqrt(B[..., None])
    I3 = -2 * xp.sqrt(2) / xp.pi * dQ / B[..., None] ** 1.5
    I5 = 4 * xp.sqrt(2) / (3 * xp.pi) * ddQ / B[..., None] ** 2.5
    zero_order = xp.asarray(orders) == 0
    I1 = xp.where(
        on_axis[..., None], zero_order / xp.sqrt(meridional_distance_squared[..., None]), I1
    )
    I3 = xp.where(
        on_axis[..., None], zero_order / meridional_distance_squared[..., None] ** 1.5, I3
    )
    I5 = xp.where(
        on_axis[..., None], zero_order / meridional_distance_squared[..., None] ** 2.5, I5
    )
    return I1, I3, I5


def _image_layer_field(
    rho, z, source_rho, source_z, normal_rho, normal_z, orders, scales, weights, *, inverted
):
    """Mixed Coulomb gradient, integrated over longitude and images.

    For y'=lambda*y and weight w, differentiate first along the source
    normal, then at the observation point. Inverted images use
    lambda=scale/|y|^2 and w=weight/|y|; ordinary images use constants.
    Source normals include meridional quadrature areas, not dphi.
    The 2*pi longitude integral and 1/(4*pi) Green factor leave 1/2.
    Return the cylindrical amplitudes of a sine potential jump.
    """
    xp = get_array_module(rho, z)
    scales, weights = xp.asarray(scales)[:, None], xp.asarray(weights)[:, None]
    if source_rho.ndim == 2:
        # Point-specific panels resolve the near field without moving
        # the physical source. Insert only the shared image axis.
        source_rho, source_z, normal_rho, normal_z = (
            value[:, None, :] for value in (source_rho, source_z, normal_rho, normal_z)
        )
    if inverted:
        radius_squared = source_rho**2 + source_z**2
        radial = (normal_rho * source_rho + normal_z * source_z) / radius_squared
        scales, weights = scales / radius_squared, weights / xp.sqrt(radius_squared)
        vr = scales * (normal_rho - 2 * radial * source_rho)
        vz = scales * (normal_z - 2 * radial * source_z)
    else:
        radial = 0
        vr, vz = scales * normal_rho, scales * normal_z
    image_rho, image_z = scales * source_rho, scales * source_z
    rho, z = rho[:, None, None], z[:, None, None]
    dz = z - image_z
    I1, I3, I5 = _coulomb_fourier_integrals(rho, image_rho, dz, int(max(orders)), orders=orders)
    m = np.asarray(orders)
    # Distance²=d0+B*(1-cos(phi)). Form weighted kernel moments
    # using this identity, not differences of neighboring Fourier
    # orders whose leading singularities cancel. Integration by parts
    # gives <sin(phi)*sin(m*phi)/d^p>=2*m*I_(p-2)/(B*(p-2)).
    # These exact identities avoid catastrophic near-ring subtraction.
    drho = (rho - image_rho)[..., None]
    d0 = drho**2 + dz[..., None] ** 2
    B = (2 * rho * image_rho)[..., None]
    on_axis = B == 0
    B = xp.where(on_axis, 1, B)
    q3 = (I1 - d0 * I3) / B
    q5 = (I3 - d0 * I5) / B
    qq5 = (I1 - 2 * d0 * I3 + d0**2 * I5) / B**2
    s3, s5 = 2 * m * I1 / B, 2 * m * I3 / (3 * B)
    qs5 = (s3 - d0 * s5) / B
    C = (rho * vr)[..., None]
    dr, ir = dz[..., None], image_rho[..., None]
    h = drho * vr[..., None] + dr * vz[..., None]
    radial = xp.asarray(radial)[..., None]
    common = vr[..., None] - radial * ir
    Brho = (
        (vr[..., None] + radial * drho) * I3
        - common * q3
        - 3 * (drho * h * I5 + (ir * h - drho * C) * q5 - ir * C * qq5)
    )
    Bz = (vz[..., None] + radial * dr) * I3 - 3 * dr * (h * I5 - C * q5)
    Bphi = common * s3 + 3 * ir * (h * s5 - C * qs5)
    axis = (m == 1) * (common / d0**1.5 + 3 * ir * h / d0**2.5) / 2
    Brho, Bz, Bphi = (
        xp.where(on_axis, limit, value) for value, limit in ((Brho, axis), (Bz, 0), (Bphi, axis))
    )
    return xp.stack(
        [xp.sum(value * weights[..., None] / (2 * m), axis=(1, 2)) for value in (Brho, Bz, Bphi)]
    )


def _prepare_sheet_remote_images(orders, grid, radius, *, outer_ratio, degree):
    """Separated Neumann images after the two nearest Kelvin images.

    At unit inner radius the full image correction is
    A(y)*(r/U)^l+C(y)*r^(-l-1).
    With D=(2l+1)*(1-U^(-2l-1)),
      A=[(l+1)/(l*U)*(y/U)^l + U^(-l-1)*y^(-l-1)]/D,
      C=[l/(l+1)*y^(-l-1) + U^(-l-1)*(y/U)^l]/D.
    Subtract the nearest inverted images, whose coefficients are
    A0=(l+1)*regular/[l*U*(2l+1)] and
    C0=l*irregular/[(l+1)*(2l+1)]. The remaining same-boundary terms
    contain an extra U^(-2l-1); cross-boundary terms contain U^(-l-1).
    They converge uniformly up to both boundaries. The nearest images
    themselves can approach a boundary source and must not be expanded
    as if they were uniformly smooth there.
    Differentiate in the source normal, then at the observation point.
    Fix the observation geometry once; the returned function integrates
    each source sheet without rebuilding its harmonic representation.
    """
    xp = get_array_module(radius)
    basis = SHBasis(degree, int(max(abs(orders))))
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    selected = np.flatnonzero(np.isin(signed, -orders))
    n = xp.asarray(basis.n[selected])
    cosine_columns = {pair: i for i, pair in enumerate(basis.cosine_index_pairs)}
    columns, phase_columns = np.unique(
        [cosine_columns[(basis.n[i], abs(signed[i]))] for i in selected], return_inverse=True
    )
    N = n * (n + 1)
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal()[selected] ** 2 / N
    denominator = (2 * n + 1) * (1 - outer_ratio ** (-2 * n - 1))
    reflection = outer_ratio ** (-2 * n - 1)
    r = radius[:, None]
    regular_power, irregular_power = (r / outer_ratio) ** n, r ** (-n - 1)
    phase = xp.asarray((signed[selected, None] == -orders[None]) * (-1 / orders[None]))
    Y = basis.scalar_evaluation_array(grid, persist=False, coefficient_indices=selected)
    G = xp.stack(
        [
            basis.scalar_evaluation_array(
                grid, gradient_component=component, persist=False, coefficient_indices=selected
            )
            for component in ("theta", "phi")
        ]
    )

    def field(source_r, mu, weights):
        sources = SphericalGrid(theta=xp.rad2deg(xp.arccos(mu.ravel())), phi=0)
        source_Y = basis.scalar_evaluation_array(
            sources, persist=False, coefficient_indices=columns
        )[:, phase_columns].reshape(*mu.shape, -1)
        source_G = basis.scalar_evaluation_array(
            sources, gradient_component="theta", persist=False, coefficient_indices=columns
        )[:, phase_columns].reshape(*mu.shape, -1)
        y = source_r[..., None]
        angular = 2 * (mu / xp.sqrt(1 - mu**2))[..., None] * source_G
        regular = xp.sum(
            (weights * source_r)[..., None] * (y / outer_ratio) ** n * (-n * source_Y + angular),
            axis=-2,
        )
        irregular = xp.sum(
            (weights * source_r)[..., None] * y ** (-n - 1) * ((n + 1) * source_Y + angular),
            axis=-2,
        )
        A = (
            (
                (n + 1) / (n * outer_ratio) * reflection * regular
                + outer_ratio ** (-n - 1) * irregular
            )
            * xp.pi
            / (denominator * norms)
        )
        C = (
            (n / (n + 1) * reflection * irregular + outer_ratio ** (-n - 1) * regular)
            * xp.pi
            / (denominator * norms)
        )
        regular, irregular = A * regular_power, C * irregular_power
        radial = -(n * regular - (n + 1) * irregular) / r
        tangential = -(regular + irregular) / r
        return xp.concatenate(
            (
                xp.einsum("pn,pn,nk->pk", radial, Y, phase)[None],
                xp.einsum("pn,cpn,nk->cpk", tangential, G, phase),
            )
        )

    return field


def junction_double_layer_field_operator(
    orders,
    grid,
    radii,
    *,
    inner_radius,
    outer_radius,
    apex_radius=None,
    hemisphere=None,
    split_at_points=False,
    image_degree=None,
    surface_order=96,
    image_order=32,
    reflections=10,
    _remote_images=None,
):
    """Map nonzero Fourier sheet amplitudes (tesla) to (r,theta,phi) B.

    With b=-grad(V), the jump of V is -a*beta*sin(m*phi)/m for a
    cosine current mode, +a*beta*cos(m*phi)/m for a sine current mode
    (negative signed order). It is constant along r=L*sin(theta)^2,
    so the tangential magnetic jump gives a field-aligned sheet current.
    L=apex_radius defaults to the outer radius: the separating sheet,
    with normalization matching junction_current_field_operator.
    Smaller L gives a closed sheet inside the gap. For L>=R, hemisphere
    +1 or -1 selects only its northern or southern terminating segment;
    None includes both. The Neumann images always belong to the actual
    bounding spheres a and R, independently of the sheet's apex.
    V is in T*m, not electric volts.

    Do not evaluate on the sheet: this quadrature does not compute
    singular one-sided traces. Resolutions control integration accuracy,
    not a physical sheet width. Setup uses SciPy Gaussian nodes; all
    field calculations and LinearMap applications are backend-native.
    split_at_points divides each interval near the observation point
    and grades its nodes with mu=mu_c+d*sinh(v). Choose the closer
    source point at matching latitude or radius; latitude alone misses
    the narrow radial near field on almost polar sheets. d is their
    physical separation divided by the local source-curve speed.
    This resolves near-sheet
    kernels without changing the source. Its moving quadrature must
    converge before differentiation; it is not a singular trace formula.
    The two nearest boundary images always use Kelvin quadrature.
    With image_degree, only the separated remaining images use solid
    harmonics. Otherwise reflections controls the full image series.
    image_order controls the Kelvin line integral in either case.
    Its line coordinate t=1-u² resolves the near-boundary endpoint
    t=1 without moving sources or changing the Green function.
    """
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 1 or orders.size == 0 or np.any(orders == 0):
        raise ValueError("Supply nonzero signed Fourier orders; m=0 has an exact toroidal field.")
    if not 0 < inner_radius < outer_radius:
        raise ValueError("Use increasing positive boundary radii.")
    apex_radius = outer_radius if apex_radius is None else float(apex_radius)
    if not inner_radius < apex_radius < np.inf or hemisphere not in (None, -1, 1):
        raise ValueError("Use an apex above the inner sphere and hemisphere None, +1 or -1.")
    if hemisphere is not None and apex_radius < outer_radius:
        raise ValueError("A closed sheet cannot terminate inside the gap.")
    xp = get_array_module(radii)
    radius = xp.broadcast_to(xp.asarray(radii), (grid.size,)) / inner_radius
    U, L = outer_radius / inner_radius, apex_radius / inner_radius
    if bool(xp.any((radius < 1) | (radius > U))):
        raise ValueError("Evaluation points must lie within the gap.")
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    sine, cosine = xp.sin(theta), xp.cos(theta)
    on_segment = (
        xp.ones_like(radius, dtype=bool) if hemisphere is None else hemisphere * cosine >= 0
    )
    if bool(xp.any((radius == L * sine**2) & on_segment)):
        raise ValueError(
            "On-sheet evaluation requires a one-sided singular trace, not this quadrature."
        )
    rho, z = radius * sine, radius * cosine
    nodes, weights = (xp.asarray(v) for v in roots_legendre(surface_order))
    cap, cut = np.sqrt(1 - 1 / L), np.sqrt(max(0, 1 - U / L))
    if hemisphere is None and L <= U:
        intervals = [(-cap, cap)]
    else:
        intervals = [
            interval
            for sign, interval in ((-1, (-cap, -cut)), (1, (cut, cap)))
            if hemisphere is None or sign == hemisphere
        ]
    if split_at_points:
        points, measures = [], []
        for lo, hi in intervals:
            # Two geometric intersections, not displaced sources.
            # For y(mu)=L*((1-mu²)^(3/2),mu*(1-mu²)),
            # |dy/dmu|=L*sqrt(1+3*mu²). Near a pole the same-radius
            # intersection resolves the kernel that latitude misses.
            candidates = xp.clip(
                xp.stack(
                    (cosine, xp.sign(cosine) * xp.sqrt(xp.maximum(0, 1 - radius / L))), axis=-1
                ),
                lo,
                hi,
            )
            candidate_r = L * (1 - candidates**2)
            separations = xp.hypot(
                rho[:, None] - candidate_r * xp.sqrt(1 - candidates**2),
                z[:, None] - candidate_r * candidates,
            )
            nearest = xp.argmin(separations, axis=-1)[:, None]
            middle = xp.take_along_axis(candidates, nearest, axis=-1)
            distance = xp.take_along_axis(separations, nearest, axis=-1) / (
                L * xp.sqrt(1 + 3 * middle**2)
            )
            for left, right in ((lo, middle), (middle, hi)):
                lower = xp.arcsinh((left - middle) / distance)
                upper = xp.arcsinh((right - middle) / distance)
                v = (lower + upper + (upper - lower) * nodes) / 2
                points.append(middle + distance * xp.sinh(v))
                measures.append(distance * xp.cosh(v) * (upper - lower) * weights / 2)
        mu, weights = xp.concatenate(points, axis=-1), xp.concatenate(measures, axis=-1)
    else:
        mu = xp.concatenate([(lo + hi + (hi - lo) * nodes) / 2 for lo, hi in intervals])
        weights = xp.concatenate([(hi - lo) * weights / 2 for lo, hi in intervals])
    sin_theta = xp.sqrt(1 - mu**2)
    surface_weights = weights
    source_r = L * (1 - mu**2)
    source_rho, source_z = source_r * sin_theta, source_r * mu
    # Into the closed volume: n*dS=r^2*(-er+2*cot(theta)*et)dmu*dphi.
    normal_rho = source_r**2 * weights * (3 * mu**2 - 1) / sin_theta
    normal_z = -3 * source_r**2 * weights * mu
    m, phase_indices = np.unique(abs(orders), return_inverse=True)
    args = rho, z, source_rho, source_z, normal_rho, normal_z, tuple(m)
    field = _image_layer_field(*args, xp.asarray([1.0]), xp.asarray([1.0]), inverted=False)
    nodes, weights = (xp.asarray(v) for v in roots_legendre(image_order))
    # The nearest images lie at t=1. Integrate dt=2*u*du with
    # t=1-u², resolving that endpoint at the same quadrature order.
    u = (nodes + 1) / 2
    fraction, weights = 1 - u**2, u * weights
    # Expand 1/(1-U^(-2*n-1)) in boundary reflections. Factors
    # (n+1)/n and n/(n+1) give the two Kelvin image-line integrals.
    # Only setup loops over reflections; application is one LinearMap.
    for k in range(reflections if image_degree is None else 1):
        scales = xp.concatenate(
            (
                xp.asarray([U ** (-2 * k), U ** (2 * k + 2)]),
                U ** (-2 * k) * fraction,
                U ** (2 * k + 2) / fraction,
            )
        )
        strengths = xp.concatenate(
            (
                xp.asarray([U ** (-k), U ** (k + 1)]),
                -(U ** (-k)) * weights,
                U ** (k + 1) * weights / fraction**2,
            )
        )
        field += _image_layer_field(*args, scales, strengths, inverted=True)
        if image_degree is None:
            field += _image_layer_field(
                *args,
                xp.asarray([U ** (-2 * k - 2), U ** (2 * k + 2)]),
                xp.asarray([U ** (-k - 1), U ** (k + 1)]),
                inverted=False,
            )
    field = field[..., phase_indices]
    phase = phi[:, None] * xp.asarray(abs(orders))
    meridional = xp.where(xp.asarray(orders > 0), xp.sin(phase), -xp.cos(phase))
    azimuthal = xp.where(xp.asarray(orders > 0), xp.cos(phase), xp.sin(phase))
    spherical = xp.stack(
        (
            (sine[:, None] * field[0] + cosine[:, None] * field[1]) * meridional,
            (cosine[:, None] * field[0] - sine[:, None] * field[1]) * meridional,
            field[2] * azimuthal,
        )
    )
    if image_degree is not None:
        if _remote_images is None:
            _remote_images = _prepare_sheet_remote_images(
                orders, grid, radius, outer_ratio=U, degree=image_degree
            )
        spherical += _remote_images(source_r, mu, surface_weights)
    return as_linear_map(spherical, input_shape=(orders.size,), output_shape=(3, grid.size))


def dipole_current_layer_field_operator(
    currents,
    grid,
    radii,
    *,
    current_indices=None,
    flux_order=32,
    surface_order=160,
    image_order=64,
    reflections=12,
    image_degree=192,
):
    """Reconstruct the same volume currents by integrating flux sheets.

    For f=a*sin(theta)^2/r and beta=mu0*M*alpha/a²,
    curl(a*H(f-s)*grad(phi))=a*delta(f-s)*grad(f) cross grad(phi).
    Integrating sheet fields against beta(s) ds therefore reconstructs
    j=alpha*B0. Closed sheets join both inner footpoints; open sheets
    terminate independently at the actual outer sphere. Each sheet's
    Neumann field has zero normal B on both spheres. No current-space
    cutoff, smoothing, fitted correction or extra state is introduced.

    Cap integration uses u=sqrt(1-f/fc), so df=-2*fc*u*du cancels
    alpha's integrable 1/u factor analytically. Split flux quadrature
    at each observation flux and grade each sheet's near-field rule.
    These moving quadratures must converge for BOTH curl and divergence;
    this is not an exact finite-quadrature local identity. Axisymmetric
    fields use their existing exact surface-toroidal reconstruction.

    This experimental setup uses CPU geometry and Gaussian nodes.
    Kernels, polynomial contractions and LinearMap application use the
    configured backend. The returned map has the original current
    coefficient space and spherical (r,theta,phi) output, in tesla.
    current_indices instead selects an ordered subset of input
    coordinates, evaluating only the Fourier phases they require.
    Boundary points away from the axes and separating footprints use
    the same layer integral. Nearest images use Kelvin quadrature;
    image_degree truncates only the uniformly separated remainder.
    image_degree=None instead sums the full Kelvin reflection series.
    Singular one-sided sheet traces remain unsupported. This evaluator
    does not change the energy/evolution assembly automatically.
    """
    count = currents.coefficient_count
    indices = np.arange(count) if current_indices is None else np.asarray(current_indices)
    if indices.ndim != 1 or not indices.size:
        raise ValueError("Select a nonempty vector of current coordinate indices.")
    selection = take_linear_map((count,), indices)
    embedding = currents.embedding @ selection.adjoint()
    # Geometry/coordinate inspection is CPU setup, not field evaluation.
    coefficients = np.asarray(embedding.to_matrix()).reshape(currents.raw_shape + (-1,))
    phases = np.flatnonzero(np.any(coefficients, axis=(0, 2, 3)))
    phases = phases[phases != 0]
    if not phases.size:
        return (
            currents.toroidal_field_operator(grid, radii, quadrature_order=flux_order)
            @ selection.adjoint()
        )
    a, R = currents.inner_radius, currents.outer_radius
    radius = np.broadcast_to(np.asarray(radii, dtype=float), (grid.size,))
    theta, phi = np.asarray(grid.theta), np.asarray(grid.phi)
    if np.any((radius < a) | (radius > R)):
        raise ValueError("Flux-sheet evaluation points must lie within the gap.")
    nodes, weights = roots_legendre(flux_order)
    fc = a / R
    orders = currents.orders[phases]
    xp = get_array_module()
    raw = xp.zeros((3, grid.size, 3, phases.size, currents.degree + 1))
    for point, (r, t, p) in enumerate(zip(radius, theta, phi, strict=True)):
        flux = a / r * np.sin(np.deg2rad(t)) ** 2
        target = SphericalGrid(theta=[t], phi=[p])
        remote_images = (
            _prepare_sheet_remote_images(
                orders, target, xp.asarray([r / a]), outer_ratio=R / a, degree=image_degree
            )
            if image_degree is not None
            else None
        )
        for region, hemisphere in enumerate((None, 1, -1)):
            lower, upper = (fc, 1.0) if region == 0 else (0.0, 1.0)
            if region == 0:
                middle = np.clip(flux, lower, upper)
            else:
                middle = np.sqrt(1 - flux / fc) if flux < fc else 0.0
            for lo, hi in ((lower, middle), (middle, upper)):
                if lo == hi:
                    continue
                coordinate, measure = (lo + hi + (hi - lo) * nodes) / 2, (hi - lo) * weights / 2
                if region == 0:
                    flux_nodes = coordinate
                    polynomial = currents._polynomials(
                        xp.asarray(2 * (coordinate - fc) / (1 - fc) - 1)
                    )[:, None]
                else:
                    flux_nodes = fc * (1 - coordinate**2)
                    measure = 2 * fc * measure
                    polynomial = currents._polynomials(xp.asarray(2 * coordinate - 1), cap=True)[
                        :, abs(orders)
                    ]
                density = xp.asarray(measure)[:, None, None] * xp.asarray(flux_nodes)[
                    :, None, None
                ] ** (xp.asarray(abs(orders))[None, :, None] / 2)
                density = density * polynomial
                for i, f in enumerate(flux_nodes):
                    field = (
                        junction_double_layer_field_operator(
                            orders,
                            target,
                            r,
                            inner_radius=a,
                            outer_radius=R,
                            apex_radius=a / f,
                            hemisphere=hemisphere,
                            split_at_points=True,
                            image_degree=image_degree,
                            surface_order=surface_order,
                            image_order=image_order,
                            reflections=reflections,
                            _remote_images=remote_images,
                        ).to_array()[:, 0, :, None]
                        * density[i]
                    )
                    if hasattr(raw, "at"):
                        raw = raw.at[:, point, region].add(field)
                    else:
                        raw[:, point, region] += field
    nonaxisymmetric = as_linear_map(
        raw.reshape(3, grid.size, -1)
        @ xp.asarray(coefficients[:, phases].reshape(-1, indices.size)),
        input_shape=(indices.size,),
    )
    if not np.any(coefficients[:, 0]):
        return nonaxisymmetric
    ids = np.arange(np.prod(currents.raw_shape)).reshape(currents.raw_shape)[:, 0].ravel()
    select = take_linear_map((np.prod(currents.raw_shape),), ids)
    axis_coordinates = currents.embedding.adjoint() @ select.adjoint() @ select @ embedding
    return (
        nonaxisymmetric
        + currents.toroidal_field_operator(grid, radii, quadrature_order=flux_order)
        @ axis_coordinates
    )
