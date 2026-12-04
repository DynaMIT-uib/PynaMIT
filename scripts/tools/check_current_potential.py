"""Dipole-current reconstruction without radial current cells.

This is a reconstruction experiment, not a new DipoleGap state or
boundary law. Both hemispheres share the same smooth alpha; independent
cap currents and general IGRF charts are NOT covered. A junction mode
retains an exact field-aligned current sheet. Its scalar divergence
correction converges with angular degree and quadrature, not exactly at
finite resolution. Neither family is a complete gap evolution space.

For f=a*sin(theta)^2/r and one mode beta (tesla), use
  alpha=beta*a^2/(mu0*M)*f^p*phase(m*phi), p=abs(m)/2+k.
Its primitive F=a*beta*f^(p+1)*phase/(p+1) gives b*=F*grad(phi).
Solve Delta(chi)=div(b*) with zero radial derivative at both spheres,
then b=b*-grad(chi). The curl is unchanged and therefore field-aligned.
The angular source has finite SH degree abs(m)+2*k. Its radial Poisson
solution is analytic, including the resonant logarithmic branch.
Application uses ordinary LinearMaps and the configured array backend.
Independent weak-Faraday diagnostics pair exact magnetic test fields
with a native history's volume rate and actual boundary electric work.
The command-line benchmark explicitly uses NumPy and reports CPU times.
"""

import argparse
import json
from time import perf_counter

import numpy as np
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, set_backend
from numpy.polynomial import Legendre, Polynomial
from scipy.special import gammaln, lpmv, roots_legendre

from pynamit.simulation.electrodynamics.dipole_junction import (
    junction_cross_energy,
    junction_current_field_operator,
)
from pynamit.simulation.electrodynamics.gap_field import (
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)


def current_potential_source(basis, modes):
    """Project the exact angular Poisson source once, without a fit.

    modes contains (signed_order, k); positive/zero order uses cosine,
    negative order sine. Integer k>=0 ensures regular polar behavior.
    The mean-free SH basis must resolve all source modes. Orthogonal
    Gaussian quadrature supplies coefficients, not a pseudoinverse.
    """
    orders, k = np.asarray(modes, dtype=int).T
    if (
        np.any(k < 0)
        or basis.max_degree < np.max(abs(orders) + 2 * k)
        or basis.max_order < np.max(abs(orders))
    ):
        raise ValueError("The SH basis must resolve the nonnegative flux-polynomial degrees.")
    grid = gauss_legendre_grid(basis.max_degree)
    xp = get_array_module()
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    m = xp.asarray(abs(orders))
    powers = m / 2 + xp.asarray(k)
    phase = phi[:, None] * m
    derivative = m * xp.where(xp.asarray(orders < 0), xp.cos(phase), -xp.sin(phase))
    source = xp.sin(theta[:, None]) ** (2 * powers) * derivative / (powers + 1)
    Y = basis.scalar_evaluation_array(grid)
    weights = xp.asarray(grid.area_weights)
    norms = xp.einsum("pi,p,pi->i", Y, weights, Y)
    return (Y.T @ (weights[:, None] * source)) / norms[:, None]


def current_potential_field_operator(
    basis, modes, source, grid, radii, *, inner_radius, outer_radius
):
    """Map magnetic mode amplitudes to exact spherical B in this family.

    source comes from current_potential_source. Both magnetic normal
    traces are zero; no independent current projection or radial cells
    enter. Arrays use physical metres and (r,theta,phi) components.
    """
    xp = get_array_module(source, radii)
    orders, k = np.asarray(modes, dtype=int).T
    m = xp.asarray(abs(orders))
    p = m / 2 + xp.asarray(k)
    n = xp.asarray(basis.n)[:, None]
    rho = xp.broadcast_to(xp.asarray(radii), (grid.size,)) / inner_radius
    R = outer_radius / inner_radius
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    phase = xp.where(xp.asarray(orders < 0), xp.sin(phi[:, None] * m), xp.cos(phi[:, None] * m))
    raw_phi = rho[:, None] ** (-p - 2) * xp.sin(theta[:, None]) ** (2 * p + 1) * phase / (p + 1)

    def particular(radius):
        # Delta(rho^(-p-1)Y_n)=D*rho^(-p-3)Y_n. If p=n,
        # use the exact logarithmic solution, not a shifted denominator.
        radius = xp.asarray(radius)[..., None, None]
        D = p * (p + 1) - n * (n + 1)
        resonant = D == 0
        denominator = xp.where(resonant, 1, D)
        value = xp.where(resonant, -xp.log(radius) / (2 * p + 1), 1 / denominator) * radius ** (
            -p - 1
        )
        derivative = xp.where(
            resonant, ((p + 1) * xp.log(radius) - 1) / (2 * p + 1), (-p - 1) / denominator
        ) * radius ** (-p - 2)
        return value, derivative

    _, d_inner = particular(1.0)
    _, d_outer = particular(R)
    regular = (-R * d_outer + R ** (-n - 1) * d_inner) / (n * (1 - R ** (-2 * n - 1)))
    irregular = (d_inner + n * R ** (-n) * regular) / (n + 1)
    value, derivative = particular(rho)
    radius = rho[:, None, None]
    value += regular * (radius / R) ** n + irregular * radius ** (-n - 1)
    derivative += n / R * regular * (radius / R) ** (n - 1) - (n + 1) * irregular * radius ** (
        -n - 2
    )
    Y = basis.scalar_evaluation_array(grid)
    gradient = basis.surface_gradient_array(grid)
    radial = -xp.einsum("pnk,nk,pn->pk", derivative, source, Y)
    horizontal = -xp.einsum("pnk,nk,cpn->cpk", value / radius, source, gradient)
    field = xp.stack((radial, horizontal[0], horizontal[1] + raw_phi))
    return as_linear_map(field, input_shape=(len(modes),), output_shape=(3, grid.size))


def smooth_current_operator(modes, grid, radius, *, inner_radius):
    """Prescribed alpha*B0 per tesla, independent of reconstruction."""
    xp = get_array_module(radius)
    orders, k = np.asarray(modes, dtype=int).T
    m = xp.asarray(abs(orders))
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    phase = xp.where(xp.asarray(orders < 0), xp.sin(phi[:, None] * m), xp.cos(phi[:, None] * m))
    f = inner_radius / radius * xp.sin(theta) ** 2
    alpha = f[:, None] ** (m / 2 + xp.asarray(k)) * phase
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    field = (
        (inner_radius**2 / (MU0 * xp.asarray(radius) ** 3))[..., None]
        * direction[..., None]
        * alpha
    )
    return as_linear_map(field, input_shape=(len(modes),), output_shape=(3, grid.size))


def _dipole_angular_quadrature(radius, outer_radius, nodes, weights, longitude_count):
    """Resolve cap grazing in u and closed lines in cos(theta)."""
    fraction = radius / outer_radius
    separator = np.sqrt(1 - fraction)
    u, du = (nodes + 1) / 2, weights / 2
    cap_mu = np.sqrt(1 - fraction + fraction * u**2)
    cap_weight = fraction * u / cap_mu * du
    mu = np.r_[-cap_mu, separator * nodes, cap_mu]
    weight = np.r_[cap_weight, separator * weights, cap_weight]
    phi = np.arange(longitude_count) * 360 / longitude_count
    shape = (mu.size, longitude_count)
    return SphericalGrid(
        theta=np.broadcast_to(np.rad2deg(np.arccos(mu))[:, None], shape),
        phi=np.broadcast_to(phi, shape),
        area_weights=np.broadcast_to(weight[:, None] * 2 * np.pi / longitude_count, shape),
    )


def weak_faraday_residual(
    gap, rate, sheet_electric, voltage, *, test_degree=4, radial_order=4, angular_order=None
):
    """Test a gap history against independent, exact magnetic fields.

    For div(v)=0, curl(v)=mu0*alpha_v*B0 and v_r(a)=v_r(R)=0,
    ideal Faraday requires

      integral(v.B_dot/mu0) = -integral(K[v].E_I)
                            - integral(Phi_M*j_r[v]).

    E_I is the actual tangential sheet field, not a fitted potential;
    voltage contains the actual upper voltage coordinates, not incoming
    characteristics. Outer Br is fixed, hence E_M,t=-grad_S(Phi_M).
    Trailing history axes are retained. The diagnostic
    uses neither the assembled evolution matrix nor its energy metric.

    Tests have alpha_v proportional to f^(abs(m)/2)*P_k(2*f-1),
    k=0..test_degree, with both longitude phases through the magnetic
    order. They are globally smooth and share alpha between hemispheres:
    this is NOT a complete norm of cap-local or singular tests.
    The residual's dual norm uses their magnetic-energy Gram matrix,
    so normalization does not depend on polynomial coordinate scaling.
    Report both balance_relative_residual (sum of all term norms)
    and rate_relative_residual (volume-rate norm). The latter is null
    when that norm is exactly zero; neither is a state-error bound.

    Only low SH modes can pair with these finite-degree tests. Selecting
    them is exact angular orthogonality, not filtering the model. A
    connected current basis's untruncated toroidal field is integrated
    directly, with separate cap-u and closed-latitude quadrature. Its
    angular_order can be refined independently of the magnetic SH basis.
    The potential part of B_dot pairs to zero by solenoidality and zero
    normal traces. Junction pairing uses its continuous-field identity,
    not the squared field of quadrature rings. Pure arrays stay on the
    configured backend; the returned report is a CPU boundary.
    """
    direct = gap.radial_current is None
    if direct and gap.current_basis is None:
        raise NotImplementedError("Use an SH or connected-basis current reconstruction.")
    if test_degree < 0 or radial_order < 1:
        raise ValueError("test_degree must be nonnegative and radial_order positive.")
    if angular_order is not None and angular_order < 1:
        raise ValueError("angular_order must be positive.")
    xp = get_array_module(rate, sheet_electric, voltage)
    rate, sheet_electric, voltage = (xp.asarray(v) for v in (rate, sheet_electric, voltage))
    a, R, field_basis = gap.inner_radius, gap.outer_radius, gap.current_field_basis
    M = field_basis.max_order
    orders = np.r_[np.arange(M + 1), -np.arange(1, M + 1)]
    modes = [(int(m), k) for m in orders for k in range(test_degree + 1)]
    test_basis = SHBasis(M + 2 * test_degree + 1, M)
    source = current_potential_source(test_basis, modes)
    polynomials = np.zeros((test_degree + 1, test_degree + 1))
    for k in range(test_degree + 1):
        coefficients = Legendre.basis(k).convert(kind=Polynomial)(Polynomial([-1, 2])).coef
        polynomials[: coefficients.size, k] = coefficients
    coordinates = xp.asarray(np.kron(np.eye(orders.size), polynomials))

    def test_field(grid, radius):
        return current_potential_field_operator(
            test_basis, modes, source, grid, radius, inner_radius=a, outer_radius=R
        ) @ as_linear_map(coordinates)

    low_basis = SHBasis(
        min(field_basis.max_degree, test_basis.max_degree),
        M,
        schmidt_quasi_normalized=field_basis.schmidt_quasi_normalized,
    )
    source_modes = [
        *(("cos", *p) for p in field_basis.cosine_index_pairs),
        *(("sin", *p) for p in field_basis.sine_index_pairs),
    ]
    target_modes = [
        *(("cos", *p) for p in low_basis.cosine_index_pairs),
        *(("sin", *p) for p in low_basis.sine_index_pairs),
    ]
    source_indices = {mode: i for i, mode in enumerate(source_modes)}
    selection = xp.asarray([source_indices[mode] for mode in target_modes])
    current_rate = gap.volume_current_coordinates(rate)
    jr = None if direct else xp.take(gap.radial_current(current_rate), selection, axis=1)
    jdf = xp.take(gap.horizontal_current(current_rate), selection, axis=1)
    solid = SolidHarmonicOperators(low_basis)
    mu, weights = roots_legendre(
        max(test_basis.max_degree + 2, angular_order or 0)
        if not direct
        else test_basis.max_degree + 2
    )
    phi = np.arange(2 * M + 1) * 360 / (2 * M + 1)
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(mu)), phi.size),
        phi=np.tile(phi, mu.size),
        area_weights=np.repeat(weights, phi.size) * 2 * np.pi / phi.size,
    )
    angular_weights = xp.asarray(grid.area_weights)
    if direct:
        if angular_order is None:
            angular_order = max(
                gap.current_quadrature_order, gap.current_basis.degree + M + test_degree + 3
            )
        cap_nodes, cap_weights = roots_legendre(angular_order)
    nodes, weights = roots_legendre(radial_order)
    volume = xp.zeros((len(modes),) + rate.shape[1:])
    gram = xp.zeros((len(modes), len(modes)))
    for lower, upper in zip(gap.shell_edges[:-1], gap.shell_edges[1:], strict=True):
        if direct:
            # c=sqrt(1-r/R) resolves the vanishing closed region at R.
            c0, c1 = np.sqrt(1 - np.array([upper, lower]) / R)
            c = (c0 + c1 + (c1 - c0) * nodes) / 2
            radii, dr = R * (1 - c**2), R * c * (c1 - c0) * weights
        else:
            radii = (lower + upper + (upper - lower) * nodes) / 2
            dr = (upper - lower) * weights / 2
        for r, weight in zip(radii, dr, strict=True):
            v = test_field(grid, r).to_array()
            B_dot = gap_shell_current_field_operator(solid, grid, r, gap.shell_edges)(jdf)
            if not direct:
                B_dot += gap_radial_current_field_operator(solid, grid, r, gap.shell_edges)(jr)
            dV = r**2 * weight / MU0 * angular_weights
            volume += xp.einsum("cpk,p,cp...->k...", v, dV, B_dot)
            gram += xp.einsum("cpk,p,cpl->kl", v, dV, v)
            if direct:
                toroidal_grid = _dipole_angular_quadrature(r, R, cap_nodes, cap_weights, 2 * M + 1)
                B_t = gap.current_basis.toroidal_field_operator(
                    toroidal_grid, r, quadrature_order=gap.current_quadrature_order
                )(current_rate)
                v = test_field(toroidal_grid, r).to_array()
                dV = r**2 * weight / MU0 * xp.asarray(toroidal_grid.area_weights)
                volume += xp.einsum("cpk,p,cp...->k...", v, dV, B_t)
    if gap.junction_orders.size:
        cross = junction_cross_energy(
            test_field,
            test_basis,
            gap.junction_orders,
            gap.shell_edges,
            quadrature_order=radial_order,
        )
        volume += xp.einsum("ko,o...->k...", cross, gap.junction_amplitude_operator(rate))

    # Use the model's declared boundary quadrature and actual fields.
    area = xp.asarray(gap.grid.area_weights)
    v = test_field(gap.grid, a).to_array()
    K = xp.stack((-v[2], v[1])) / MU0
    sheet = -(a**2) * xp.einsum("cpk,p,cp...->k...", K, area, sheet_electric)
    current = (
        smooth_current_operator(modes, gap.grid, R, inner_radius=a).to_array()[0] @ coordinates
    )
    potential = gap.voltage_basis.scalar_evaluation_operator(gap.grid)(
        gap.voltage_embedding(voltage)
    )
    upper = -(R**2) * xp.einsum("pk,p,p...->k...", current, area, potential)
    mode_orders = np.abs(np.asarray(modes)[:, 0])
    report = _weak_balance_report(
        gram,
        volume,
        sheet,
        upper,
        {str(m): np.flatnonzero(mode_orders == m) for m in range(M + 1)},
    )
    report["by_order"] = report.pop("groups")
    return {
        "test_degree": test_degree,
        "radial_order": radial_order,
        "angular_order": angular_order,
        "test_modes": modes,
        "scope": "smooth, shared-hemisphere currents; not a complete weak-error norm",
        **report,
    }


def regional_weak_faraday_residual(
    gap, rate, sheet_electric, voltage, *, test_degree=4, radial_order=8, angular_order=None
):
    """Independent axisymmetric tests in each connected region.

    Set F=a*beta*f*(1-f/fc)^2*P_k(2*f/fc-1), fc=a/R, inside one
    cap, and zero elsewhere. v=F*grad(phi) is exactly solenoidal,
    with zero normal traces and curl(v)=mu0*alpha_v*B0. Both F and
    dF/df vanish at the separator: no hidden current sheet or smoothing
    enters. Each cap test has zero total cap current. Closed-region
    tests instead use F=a*beta*f*z^2*P_k(2*z-1), z=(f-fc)/(1-fc),
    supported on closed lines. They retain both ionospheric footprints
    and have no upper-boundary work. k=0..test_degree in each region.

    Only m=0 toroidal magnetic modes contribute. All radial degrees
    are retained; potential fields and poloidal currents are exactly
    orthogonal. The axisymmetric junction field pairs with the closed
    tests through its exact bounded primitive. Angular
    quadrature is split at the actual cap boundary at every radius.
    Connected-basis fields are evaluated directly in cap-u quadrature;
    Fourier quadrature removes nonaxisymmetric contributions exactly.
    angular_order controls the latitude rule independently of SH degree.
    These tests complement, but do not complete, the smooth global ones.
    """
    direct = gap.radial_current is None
    if direct and gap.current_basis is None:
        raise NotImplementedError("Use an SH or connected-basis current reconstruction.")
    if test_degree < 0 or radial_order < 1:
        raise ValueError("test_degree must be nonnegative and radial_order positive.")
    if angular_order is not None and angular_order < 1:
        raise ValueError("angular_order must be positive.")
    xp = get_array_module(rate, sheet_electric, voltage)
    rate, sheet_electric, voltage = (xp.asarray(v) for v in (rate, sheet_electric, voltage))
    a, R, field_basis = gap.inner_radius, gap.outer_radius, gap.current_field_basis
    fc, count = a / R, test_degree + 1
    offsets, widths = xp.asarray([0, 0, fc]), xp.asarray([fc, fc, 1 - fc])
    h = np.zeros((3, test_degree + 3, count))
    derivative = np.zeros_like(h)
    for region, (factor, origin) in enumerate(
        ((Polynomial([1, -1]), 0), (Polynomial([1, -1]), 0), (Polynomial([0, 1]), fc / (1 - fc)))
    ):
        for k in range(count):
            polynomial = factor**2 * Legendre.basis(k).convert(kind=Polynomial)(
                Polynomial([-1, 2])
            )
            h[region, : polynomial.coef.size, k] = polynomial.coef
            # d(f*h)/df = h + (z + offset/width)*dh/dz.
            dg = (Polynomial([origin, 1]) * polynomial).deriv().coef
            derivative[region, : dg.size, k] = dg
    h, derivative = xp.asarray(h), xp.asarray(derivative)

    def test_values(grid, radius):
        theta = xp.deg2rad(xp.asarray(grid.theta))
        sine, mu = xp.sin(theta), xp.cos(theta)
        flux = a / radius * sine**2
        x = (flux[:, None] - offsets) / widths
        powers = x[..., None] ** xp.arange(h.shape[1])
        support = xp.stack(((mu > 0) & (flux < fc), (mu < 0) & (flux < fc), flux > fc), axis=1)
        v_phi = (a / radius) ** 2 * sine[:, None, None] * xp.einsum("prd,rdk->prk", powers, h)
        jr = (
            2
            * a**2
            / (MU0 * radius**3)
            * mu[:, None, None]
            * xp.einsum("prd,rdk->prk", powers, derivative)
        )
        return tuple(
            (values * support[..., None]).reshape(grid.size, 3 * count) for values in (v_phi, jr)
        )

    current_rate = gap.volume_current_coordinates(rate)
    if not direct:
        axisymmetric = SHBasis(
            field_basis.max_degree,
            0,
            schmidt_quasi_normalized=field_basis.schmidt_quasi_normalized,
        )
        indices = xp.asarray(
            [i for i, (_, m) in enumerate(field_basis.cosine_index_pairs) if m == 0]
        )
        jr = xp.take(gap.radial_current(current_rate), indices, axis=1)
        solid = SolidHarmonicOperators(axisymmetric)
    junction_rate = None
    if 0 in gap.junction_orders:
        junction_rate = gap.junction_amplitude_operator(rate)[
            int(np.flatnonzero(gap.junction_orders == 0)[0])
        ]
    nodes, weights = roots_legendre(radial_order)
    if angular_order is None:
        angular_order = (
            max(gap.current_quadrature_order, gap.current_basis.degree + 2 * test_degree + 6)
            if direct
            else max(2 * test_degree + 6, (field_basis.max_degree + 2 * test_degree + 7) // 2 + 1)
        )
    mu_nodes, mu_weights = roots_legendre(angular_order)
    volume = xp.zeros((3 * count,) + rate.shape[1:])
    gram = xp.zeros((3 * count, 3 * count))
    # c=sqrt(1-r/R) resolves the vanishing cap/closed interface at R.
    for lower, upper in zip(gap.shell_edges[:-1], gap.shell_edges[1:], strict=True):
        c0, c1 = np.sqrt(1 - np.array([upper, lower]) / R)
        for c, dc in zip((c0 + c1 + (c1 - c0) * nodes) / 2, (c1 - c0) * weights / 2, strict=True):
            r, dr = R * (1 - c**2), 2 * R * c * dc
            if direct:
                grid = _dipole_angular_quadrature(
                    r, R, mu_nodes, mu_weights, 2 * gap.current_basis.max_order + 1
                )
                B_dot = gap.current_basis.toroidal_field_operator(
                    grid, r, quadrature_order=gap.current_quadrature_order
                )(current_rate)[2]
            else:
                left, right = np.array([-1, -c, c]), np.array([-c, c, 1])
                mu = ((left + right)[:, None] + (right - left)[:, None] * mu_nodes) / 2
                grid = SphericalGrid(
                    theta=np.rad2deg(np.arccos(mu)),
                    phi=0,
                    area_weights=np.pi * (right - left)[:, None] * mu_weights,
                )
                B_dot = gap_radial_current_field_operator(solid, grid, r, gap.shell_edges)(jr)[2]
            v, _ = test_values(grid, r)
            if junction_rate is not None:
                theta = xp.deg2rad(xp.asarray(grid.theta))
                raw = a / r * (xp.abs(xp.cos(theta)) < c) / xp.sin(theta)
                B_dot += xp.einsum("p,...->p...", raw, junction_rate)
            dV = r**2 * dr / MU0 * xp.asarray(grid.area_weights)
            volume += xp.einsum("pk,p,p...->k...", v, dV, B_dot)
            gram += v.T @ (dV[:, None] * v)
    area = xp.asarray(gap.grid.area_weights)
    v, _ = test_values(gap.grid, a)
    sheet = a**2 / MU0 * xp.einsum("pk,p,p...->k...", v, area, sheet_electric[0])
    _, current = test_values(gap.grid, R)
    potential = gap.voltage_basis.scalar_evaluation_operator(gap.grid)(
        gap.voltage_embedding(voltage)
    )
    upper = -(R**2) * xp.einsum("pk,p,p...->k...", current, area, potential)
    report = _weak_balance_report(
        gram,
        volume,
        sheet,
        upper,
        {
            "north": np.arange(count),
            "south": np.arange(count, 2 * count),
            "closed": np.arange(2 * count, 3 * count),
        },
    )
    report["by_region"] = report.pop("groups")
    return {
        "test_degree": test_degree,
        "radial_order": radial_order,
        "angular_order": angular_order,
        "scope": "axisymmetric tests in each connected region; not a complete weak-error norm",
        **report,
    }


def _weak_balance_report(gram, volume, sheet, upper, groups):
    """Compare residuals with both equation terms and magnetic rates."""
    xp = get_array_module(gram, volume)
    residual = volume - sheet - upper

    def norm_report(indices):
        H = gram[xp.ix_(indices, indices)]
        terms = xp.stack((volume, sheet, upper, residual))[:, indices]
        dual = xp.linalg.solve(H, xp.moveaxis(terms, 1, 0).reshape(indices.size, -1))
        dual = xp.moveaxis(dual.reshape((indices.size, 4) + volume.shape[1:]), 0, 1)
        norms = xp.sqrt(xp.sum(terms * dual, axis=1))
        scale = xp.sum(norms[:3], axis=0)
        # Exactly zero fields have zero residual, not a 0/0 ratio.
        balance_relative = xp.where(scale == 0, 0, norms[3] / xp.where(scale == 0, 1, scale))
        rate_relative = norms[3] / xp.where(norms[0] == 0, 1, norms[0])
        # Reporting is a CPU/JSON boundary. A zero rate supplies no
        # relative scale, even if the boundary terms cancel exactly.
        # Use null, not a floor, Infinity, or a misleading zero error.
        rate_relative = np.where(np.asarray(norms[0]) == 0, None, np.asarray(rate_relative))
        return {
            "balance_relative_residual": np.asarray(balance_relative).tolist(),
            "rate_relative_residual": rate_relative.tolist(),
            "energy_dual_norms": {
                name: np.asarray(value).tolist()
                for name, value in zip(
                    ("volume", "sheet", "upper", "residual"), norms, strict=True
                )
            },
        }

    return {
        **norm_report(xp.arange(gram.shape[0])),
        "energy_dual_norm_units": "sqrt(J)/s",
        "groups": {name: norm_report(xp.asarray(indices)) for name, indices in groups.items()},
        "moments_W_per_T": {
            name: np.asarray(value).tolist()
            for name, value in (
                ("volume", volume),
                ("sheet", sheet),
                ("upper", upper),
                ("residual", residual),
            )
        },
    }


def junction_convergence(degrees, *, quadrature_order=64):
    """CPU diagnostic: fixed-sphere field changes and relative div(B).

    There is no exact finite-degree field reference. Report successive
    field changes separately from the exact L2 divergence-source tail
    (Parseval), for m=1,2 at r=1.4a, R=2a. The latter uses independent
    associated Legendre quadrature rather than differentiating the
    reconstructed field. Numerical tests check that derivative too.
    """
    radius, U, orders = 1.4, 2.0, [1, 2]
    cap = np.sqrt(1 - radius / U)
    nodes, weights = roots_legendre(max(degrees) + 4)
    edges = np.array([-1, -cap, cap, 1])
    mu = (edges[:-1, None] + edges[1:, None]) / 2 + np.diff(edges)[:, None] * nodes / 2
    areas = np.diff(edges)[:, None] * weights / 2
    longitude = np.arange(5) * 360 / 5
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(mu.ravel())), longitude.size),
        phi=np.tile(longitude, mu.size),
    )
    areas = np.repeat(areas.ravel(), longitude.size) * 2 * np.pi / longitude.size
    source_norm = cap / (1 - cap**2) + np.arctanh(cap)
    previous, results = None, []
    for degree in degrees:
        start = perf_counter()
        field = np.asarray(
            junction_current_field_operator(
                SHBasis(degree, max(orders)),
                orders,
                grid,
                radius,
                inner_radius=1,
                outer_radius=U,
                quadrature_order=quadrature_order,
            ).to_array()
        )
        report = {"degree": degree, "setup_s": perf_counter() - start}
        residuals = []
        for m in orders:
            n = np.arange(m, degree + 1)[:, None]
            integrals = cap * (lpmv(m, n, cap * nodes) @ (weights / (1 - (cap * nodes) ** 2)))
            norms = (
                2 / (2 * n[:, 0] + 1) * np.exp(gammaln(n[:, 0] + m + 1) - gammaln(n[:, 0] - m + 1))
            )
            residuals.append(float(np.sqrt(1 - np.sum(integrals**2 / norms) / source_norm)))
        report["relative_divergence_source_tail"] = residuals
        if previous is not None:
            difference = field - previous
            report["relative_field_change"] = np.sqrt(
                np.einsum("cpk,p,cpk->k", difference, areas, difference)
                / np.einsum("cpk,p,cpk->k", field, areas, field)
            ).tolist()
        results.append(report)
        previous = field
    return {"orders": orders, "radius_over_a": radius, "comparisons": results}


def benchmark(cells, *, point_count=512):
    """Compare setup, materialized application, and field errors."""
    modes = [(0, 0), (1, 0), (-1, 0), (2, 0), (-2, 1), (1, 2), (-2, 3)]
    a, R = 6.5e6, 13e6
    basis = SHBasis(9, 2)
    solid = SolidHarmonicOperators(basis)
    rng = np.random.default_rng(834)
    radii = rng.uniform(a * 1.01, R * 0.99, point_count)
    grid = SphericalGrid(
        theta=rng.uniform(10, 170, point_count), phi=rng.uniform(0, 360, point_count)
    )
    start = perf_counter()
    source = current_potential_source(basis, modes)
    candidate = current_potential_field_operator(
        basis, modes, source, grid, radii, inner_radius=a, outer_radius=R
    )
    exact = np.asarray(candidate.to_matrix())
    candidate_setup = perf_counter() - start
    transform = SphericalTransform(basis, gauss_legendre_grid(10), area_weighted=True)
    output = []
    for count in cells:
        start = perf_counter()
        edges = np.linspace(a, R, count + 1)
        jr, df = gap_current_projection_operators(
            lambda r: smooth_current_operator(modes, transform.grid, r, inner_radius=a),
            transform,
            shell_edges=edges,
        )
        previous = (
            gap_radial_current_field_operator(solid, grid, radii, edges) @ jr
            + gap_shell_current_field_operator(solid, grid, radii, edges) @ df
        )
        matrix = np.asarray(previous.to_matrix())
        elapsed = perf_counter() - start
        output.append(
            {
                "radial_cells": count,
                "setup_s": elapsed,
                "relative_field_error": (
                    np.linalg.norm(matrix - exact, axis=0) / np.linalg.norm(exact, axis=0)
                ).tolist(),
            }
        )
    values = rng.normal(size=(len(modes), 16))
    times = []
    # Equal explicit layouts isolate the application cost from operator
    # composition and storage layout. Both are the same-sized dense map.
    for field_matrix in (exact, matrix):
        op = as_linear_map(np.ascontiguousarray(field_matrix))
        op(values)
        start = perf_counter()
        for _ in range(200):
            op(values)
        times.append((perf_counter() - start) / 200)
    return {
        "modes": modes,
        "points": point_count,
        "candidate_setup_s": candidate_setup,
        "candidate_dense_apply_s": times[0],
        "radial_cells_dense_apply_s": times[1],
        "comparisons": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--junction-degrees", type=int, nargs="+")
    parser.add_argument("--quadrature-order", type=int, default=64)
    args = parser.parse_args()
    set_backend("numpy")
    result = (
        benchmark(args.cells)
        if args.junction_degrees is None
        else junction_convergence(args.junction_degrees, quadrature_order=args.quadrature_order)
    )
    print(json.dumps(result))
