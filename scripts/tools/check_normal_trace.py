"""Refine inner Br in a conditional native sheet equilibrium.

Read a selected case from a check_mage_impedance JSON/NPZ pair. Freeze
its first reference state's currents, junction field and outer Br.
Solve only curl_S(R K)=0 at the requested inner-normal SH degrees, NOT a
coupled gap equilibrium or a native trajectory convergence calculation.
This CPU diagnostic smooths no fields and refits no currents.
No energy matrix enters.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.gap_field import (
    gap_boundary_field_operator,
    gap_shell_current_field_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def divergence_free_electric_trace(
    electric_field, grid, *, max_order, quadrature_order, cosine_breaks=()
):
    """Recover E's whole-sphere DF part by independent integration.

    This CPU diagnostic integrates the spherical Helmholtz Green kernel
    directly, without a latitude SH cutoff or differentiation of E.
    ``electric_field(points)`` returns (theta/phi,point,*batch) in V/m;
    it must be Fourier limited to ``max_order``. ``grid`` contains the
    off-pole evaluation points. Split at known discontinuities using
    their colatitude cosines. Square-distance Gaussian quadrature on
    both sides resolves integrable footprint singularities; refine its
    order separately from the evolving magnetic space.

    Write E_DF=rhat cross grad_Omega(T). For exp(i*m*phi), x=cos(theta),
    L_m T=-d_x(sin(theta)*E_phi)-i*m*E_theta/sin(theta). Integrating by
    parts against the Green function gives, for m>0,

      T_lo/hi = -1/2 integral_lo/hi exp(-m*|atanh(x)-atanh(t)|)
                          * (+/-E_phi-i*E_theta)/sqrt(1-t*t) dt,
      E_DF_theta = -i*m*(T_lo+T_hi)/sqrt(1-x*x),
      E_DF_phi = E_phi + m*(T_lo-T_hi)/sqrt(1-x*x).

    The local E_phi term is the derivative jump of the Green function,
    not a numerical correction. For m=0, E_DF=(0,E_phi). Return the
    physical DF trace, not a filtered replacement for the boundary law.
    Subtract it from E only for CF error attribution.
    """
    if (
        not isinstance(max_order, (int, np.integer))
        or max_order < 0
        or not isinstance(quadrature_order, (int, np.integer))
        or quadrature_order < 1
        or np.any((grid.theta <= 0) | (grid.theta >= 180))
    ):
        raise ValueError("Use nonnegative Fourier order, positive quadrature and off-pole probes.")
    breaks = np.asarray(cosine_breaks)
    if breaks.ndim != 1 or np.any(~np.isfinite(breaks) | (abs(breaks) >= 1)):
        raise ValueError("Interior cosine breaks must be finite and strictly between -1 and 1.")
    x, inverse = np.unique(np.cos(np.deg2rad(grid.theta)), return_inverse=True)
    edges = np.unique(np.r_[-1, breaks, x, 1])
    nodes, weights = roots_legendre(quadrature_order)
    t, dt = (nodes + 1) / 2, weights / 2
    half = np.diff(edges)[:, None] / 2
    mu = np.concatenate((edges[:-1, None] + half * t**2, edges[1:, None] - half * t**2)).ravel()
    measure = np.tile(2 * half * t * dt, (2, 1)).ravel()
    orders = np.arange(max_order + 1)
    count = 2 * max_order + 1
    phi = np.arange(count) * (2 * np.pi / count)
    angles = np.rad2deg(np.arccos(np.r_[mu, x]))
    points = SphericalGrid(
        theta=np.repeat(angles, count), phi=np.tile(np.rad2deg(phi), angles.size)
    )
    values = np.asarray(electric_field(points))
    if values.shape[:2] != (2, points.size) or not np.all(np.isfinite(values)):
        raise ValueError("The electric callback must return finite (2,point,*batch) values.")
    batch = values.shape[2:]
    values = values.reshape(2, angles.size, count, -1)
    fourier = np.exp(-1j * phi[:, None] * orders) * np.where(orders == 0, 1, 2) / count
    coefficients = np.einsum("clpb,pm->clmb", values, fourier)
    sampled, endpoint = coefficients[:, : mu.size], coefficients[:, mu.size :]
    result = np.zeros_like(endpoint)
    result[1, :, 0] = endpoint[1, :, 0]
    sine = np.sqrt(1 - x**2)
    lower = mu[None] < x[:, None]
    distance = abs(np.arctanh(x)[:, None] - np.arctanh(mu)[None])
    for m in range(1, max_order + 1):
        kernel = -0.5 * np.exp(-m * distance) * (measure / np.sqrt(1 - mu**2))[None]
        lo = (kernel * lower) @ (sampled[1, :, m] - 1j * sampled[0, :, m])
        hi = (kernel * ~lower) @ (-sampled[1, :, m] - 1j * sampled[0, :, m])
        result[0, :, m] = -1j * m / sine[:, None] * (lo + hi)
        result[1, :, m] = endpoint[1, :, m] + m / sine[:, None] * (lo - hi)
    phase = np.exp(1j * np.deg2rad(grid.phi)[:, None] * orders)
    return np.einsum("cpmb,pm->cpb", result[:, inverse], phase).real.reshape(
        (2, grid.size) + batch
    )


def sheet_electric_field(grid, current, dipole_moment, etaP, etaH):
    """Return tangential E in V/m from K in A/m, retaining batch axes.

    In spherical (theta,phi) components, the dipole sheet law is
    E_theta=etaP*h_r²*K_theta+etaH*h_r*K_phi and
    E_phi=-etaH*h_r*K_theta+etaP*K_phi. No wind is added.
    """
    mu = np.cos(np.deg2rad(grid.theta))
    hr = np.sign(dipole_moment) * 2 * mu / np.sqrt(1 + 3 * mu**2)
    hr = hr.reshape((grid.size,) + (1,) * (current.ndim - 2))
    return np.stack(
        (
            etaP * hr**2 * current[0] + etaH * hr * current[1],
            -etaH * hr * current[0] + etaP * current[1],
        )
    )


def footprint_test_grid(
    *,
    inner_radius,
    outer_radius,
    longitude_order,
    quadrature_order,
    band_half_width_degrees=5.0,
    coordinate="sqrt-distance",
    extra_colatitudes=(),
):
    """Independent solid-angle quadrature for fixed footprint tests.

    Split at each footprint and both edges of each test band. The
    default uses squared distance in mu=cos(theta) on both sides of
    each footprint, with its exact Jacobian; this resolves integrable
    square-root cusps. ``coordinate="cosine"`` retains ordinary
    Gaussian mu panels for independent quadrature comparisons.
    Uniform longitude integrates bandlimited Fourier products;
    longitude_order must resolve fields as well as tests. No physical
    point is shifted and no magnetic or electric field is smoothed.
    extra_colatitudes adds fixed test-band centres in degrees. Bands
    may overlap; their edges are all resolved by the shared quadrature.
    """
    if not np.isfinite([inner_radius, outer_radius]).all() or not (
        0 < inner_radius < outer_radius
    ):
        raise ValueError("Use finite increasing positive radii.")
    if (
        not isinstance(longitude_order, (int, np.integer))
        or longitude_order < 0
        or not isinstance(quadrature_order, (int, np.integer))
        or quadrature_order < 1
    ):
        raise ValueError("Use nonnegative longitude and positive quadrature orders.")
    if coordinate not in ("cosine", "sqrt-distance"):
        raise ValueError("coordinate must be 'cosine' or 'sqrt-distance'.")
    theta_c = np.arcsin(np.sqrt(inner_radius / outer_radius))
    band = np.deg2rad(band_half_width_degrees)
    if not np.isfinite(band) or not 0 < band < min(theta_c, np.pi / 2 - theta_c):
        raise ValueError("Footprint bands must be separate and exclude the poles.")
    extra = np.deg2rad(np.asarray(extra_colatitudes))
    if (
        extra.ndim != 1
        or not np.isfinite(extra).all()
        or np.any((extra < band) | (extra > np.pi - band))
    ):
        raise ValueError("Additional latitude bands must remain on the sphere.")
    centres = np.r_[theta_c, np.pi - theta_c, extra]
    angles = np.r_[0, centres - band, centres, centres + band, np.pi / 2, np.pi]
    mu_edges = np.unique(np.cos(angles))
    nodes, weights = roots_legendre(quadrature_order)
    mu = ((mu_edges[:-1] + mu_edges[1:])[:, None] + np.diff(mu_edges)[:, None] * nodes) / 2
    panel_weights = np.diff(mu_edges)[:, None] * weights / 2
    if coordinate == "sqrt-distance":
        t = (nodes + 1) / 2
        # Only the panels adjacent to the physical footprints need
        # the square-root coordinate, irrespective of test centres.
        for edge in np.searchsorted(mu_edges, np.cos([theta_c, np.pi - theta_c])):
            for interval, other in ((edge - 1, edge - 1), (edge, edge + 1)):
                width = mu_edges[other] - mu_edges[edge]
                mu[interval] = mu_edges[edge] + width * t**2
                panel_weights[interval] = abs(width) * t * weights
    theta = np.rad2deg(np.arccos(mu.ravel()))
    longitude_count = 2 * longitude_order + 1
    phi = np.arange(longitude_count) * 360 / longitude_count
    return SphericalGrid(
        theta=np.repeat(theta, longitude_count),
        phi=np.tile(phi, theta.size),
        area_weights=np.repeat(panel_weights.ravel(), longitude_count)
        * 2
        * np.pi
        / longitude_count,
    )


def footprint_weak_faraday(
    grid,
    normal_rate,
    electric,
    *,
    inner_radius,
    outer_radius,
    max_order,
    band_half_width_degrees=5.0,
    extra_colatitudes=(),
):
    """Independent signed tests of Br_dot+curl_S(E) on the inner sphere.

    normal_rate is (point,*history) in T/s; electric is
    (theta/phi,point,*history) in V/m. Use positive solid-angle
    quadrature resolving both bands, their edges and footprints,
    e.g. footprint_test_grid. Points outside the bands may be omitted:
    both tests and their gradients vanish there. C2 tests are
    (1-xi²)^3 inside each fixed band, times Fourier cosine/sine.
    They are diagnostic test functions, not smoothing of the fields.

    Integration by parts gives the curl term as
    -integral(rotgrad_Omega(test).E dOmega)/inner_radius. Normalize
    both terms by integral(abs(test) dOmega), with the analytic
    longitude norm (2*pi for m=0, 4 otherwise), not sampled abs(sin).
    Return (labels, residual, normal_part, curl_part), each numeric
    result shaped (test,*history), in T/s. A small finite collection
    of these tests is not a bound on a complete residual dual norm.
    The same linear identity accepts a normal-field change in T and
    time-integrated E in V*s/m; its output then has units T. No time
    differentiation or quadrature is performed by this function.
    Before the curl integral, subtract a locally curl-free azimuthal
    field A*f(phi)/sin(theta). Its exact contribution is zero because
    the test vanishes at both band edges. This reduces cancellation
    in narrow bands, without dropping an electric jump or modifying
    either physical field. Quadrature must still be refined.
    extra_colatitudes adds bands away from the footprints, in degrees;
    their labels give their colatitude rather than a hemisphere name.
    """
    normal_rate, electric = np.asarray(normal_rate), np.asarray(electric)
    area = np.asarray(grid.area_weights)
    if (
        normal_rate.ndim < 1
        or normal_rate.shape[0] != grid.size
        or electric.shape != (2, *normal_rate.shape)
        or area.shape != (grid.size,)
        or not np.all(area > 0)
        or not np.isfinite(normal_rate).all()
        or not np.isfinite(electric).all()
    ):
        raise ValueError("Use finite compatible fields and positive solid-angle weights.")
    if (
        not np.isfinite([inner_radius, outer_radius]).all()
        or not 0 < inner_radius < outer_radius
        or not isinstance(max_order, (int, np.integer))
        or max_order < 0
    ):
        raise ValueError("Use finite increasing radii and nonnegative integer max_order.")
    theta_c = np.arcsin(np.sqrt(inner_radius / outer_radius))
    band = np.deg2rad(band_half_width_degrees)
    if not np.isfinite(band) or not 0 < band < min(theta_c, np.pi / 2 - theta_c):
        raise ValueError("Footprint bands must be separate and exclude the poles.")
    extra = np.deg2rad(np.asarray(extra_colatitudes))
    if (
        extra.ndim != 1
        or not np.isfinite(extra).all()
        or np.any((extra < band) | (extra > np.pi - band))
    ):
        raise ValueError("Additional latitude bands must remain on the sphere.")
    th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    normal_parts, curl_parts, labels = [], [], []
    centres = [("north", theta_c), ("south", np.pi - theta_c)]
    centres += [
        (f"theta{angle:g}", centre) for angle, centre in zip(extra_colatitudes, extra, strict=True)
    ]
    for label, centre in centres:
        xi = (th - centre) / band
        inside = abs(xi) < 1
        envelope = np.where(inside, (1 - xi**2) ** 3, 0)
        derivative = np.where(inside, -6 * xi * (1 - xi**2) ** 2 / band, 0)
        latitude_norm = np.sum(envelope * area) / (2 * np.pi)
        if latitude_norm <= 0:
            raise ValueError("The grid must resolve every requested test band.")
        for m in range(max_order + 1):
            for phase in ("cos", "sin") if m else ("cos",):
                f = np.cos(m * ph) if phase == "cos" else np.sin(m * ph)
                df = -m * np.sin(m * ph) if phase == "cos" else m * np.cos(m * ph)
                sine = np.sin(th)
                trailing = (1,) * (normal_rate.ndim - 1)
                sin_Ephi = sine.reshape((-1,) + trailing) * electric[1]
                mean = np.einsum("p,p...,p->...", envelope * f, sin_Ephi, area) / np.sum(
                    envelope * f**2 * area
                )
                centered = sin_Ephi - f.reshape((-1,) + trailing) * mean
                norm = latitude_norm * (2 * np.pi if m == 0 else 4)
                normal_parts.append(
                    np.einsum("p,p...,p->...", envelope * f, normal_rate, area) / norm
                )
                curl_parts.append(
                    (
                        np.einsum("p,p...,p->...", envelope * df / sine, electric[0], area)
                        - np.einsum("p,p...,p->...", derivative * f / sine, centered, area)
                    )
                    / (inner_radius * norm)
                )
                labels.append(f"{label}_{phase}{m}")
    normal_parts, curl_parts = np.asarray(normal_parts), np.asarray(curl_parts)
    return labels, normal_parts + curl_parts, normal_parts, curl_parts


def spherical_weak_faraday(grid, normal_rate, electric, *, inner_radius, degree, max_order):
    """Project Br_dot+curl_S(E) onto independent SH test functions.

    Inputs are normal_rate (point,*history), in T/s, and electric
    (theta/phi,point,*history), in V/m, on a full-sphere positive
    solid-angle quadrature. Tests are mean-free SH of the explicitly
    requested degree/order, not the evolving state's basis. Resolve
    both their products with the fields and all singular interfaces
    by independently refining the supplied quadrature.

    For N_lm=integral(Y_lm² dOmega), the signed coefficients are
      rate_lm = integral(Y_lm*Br_dot dOmega)/N_lm,
      curl_lm = -integral(rotgrad(Y_lm).E dOmega)/(a*N_lm).
    The homogeneous angular H^-1 RMS is
      sqrt(sum(N_lm*abs(rate_lm+curl_lm)²/[l(l+1)])/(4*pi)).
    Its units are T/s; no extra radius belongs in this angular norm.
    Coefficients use Kompe's default real SH normalization and order.
    Negative returned orders label sine phases; zero/positive label
    cosine phases. Numeric outputs retain any trailing history axes.

    With converged quadrature, this finite-test norm is a lower bound
    on the mean-free dual norm, not a bound on its untested tail.
    Increase test degree and order independently from state resolution.
    The monopole is
    excluded from H^-1 and reported as mean_normal_rate_T_per_s.
    No source mode is filtered and no induction matrix is used.
    """
    normal_rate, electric = np.asarray(normal_rate), np.asarray(electric)
    area = np.asarray(grid.area_weights)
    if (
        normal_rate.ndim < 1
        or normal_rate.shape[0] != grid.size
        or electric.shape != (2, *normal_rate.shape)
        or area.shape != (grid.size,)
        or not np.all(np.isfinite(area) & (area > 0))
        or not np.isfinite(normal_rate).all()
        or not np.isfinite(electric).all()
    ):
        raise ValueError("Use finite compatible fields and positive solid-angle weights.")
    if not np.isfinite(inner_radius) or inner_radius <= 0:
        raise ValueError("inner_radius must be finite and positive, in metres.")
    if (
        not isinstance(degree, (int, np.integer))
        or not isinstance(max_order, (int, np.integer))
        or not 0 <= max_order <= degree
        or degree < 1
    ):
        raise ValueError("Use integer degree>=1 and 0<=max_order<=degree.")
    basis = SHBasis(degree, max_order)
    n = np.asarray(basis.n)
    angular_eigenvalue = n * (n + 1)
    norms = 4 * np.pi * np.asarray(basis.scalar_smoothness_operator().diagonal()) ** 2
    norms /= angular_eigenvalue
    history_shape = normal_rate.shape[1:]
    normal = np.zeros((basis.coefficient_count, normal_rate.reshape(grid.size, -1).shape[1]))
    curl = np.zeros_like(normal)
    for start in range(0, grid.size, 700):
        stop = min(start + 700, grid.size)
        points = SphericalGrid(theta=grid.theta[start:stop], phi=grid.phi[start:stop])
        scalar = np.asarray(basis.scalar_evaluation_array(points, persist=False))
        rotated = np.asarray(basis.rhat_cross_gradient_operator(points, persist=False).to_array())
        normal += scalar.T @ (
            area[start:stop, None] * normal_rate[start:stop].reshape(stop - start, -1)
        )
        curl -= (
            sum(
                rotated[component].T
                @ (
                    area[start:stop, None]
                    * electric[component, start:stop].reshape(stop - start, -1)
                )
                for component in range(2)
            )
            / inner_radius
        )
    normal /= norms[:, None]
    curl /= norms[:, None]
    residual = normal + curl
    result = {
        "test_degree": degree,
        "test_max_order": max_order,
        "coefficient_degrees": n,
        "coefficient_orders": np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()],
        "mean_normal_rate_T_per_s": np.einsum("p,p...->...", area, normal_rate) / (4 * np.pi),
    }
    for name, coefficients in (
        ("normal_rate", normal),
        ("electric_curl", curl),
        ("residual", residual),
    ):
        result[f"{name}_coefficients_T_per_s"] = coefficients.reshape(
            (basis.coefficient_count, *history_shape)
        )
        result[f"{name}_H_minus_1_angular_rms_T_per_s"] = np.sqrt(
            np.sum((norms / angular_eigenvalue)[:, None] * abs(coefficients) ** 2, axis=0)
            / (4 * np.pi)
        ).reshape(history_shape)
    return result


def conditional_normal_equilibrium(
    basis, grid, fixed_current, degrees, *, inner_radius, outer_radius, dipole_moment, etaP, etaH
):
    """Solve the complete conditional sheet equation in Fourier blocks.

    The fixed K and returned auxiliary potential p have units A/m;
    returned inner Br coefficients q are in T. The exact potential
    continuation to fixed outer Br, including the below-sheet field,
    gives K_q=-rhat_cross_grad_Omega(p), p_n=C_n*q_n/mu0, where
    C_n=(2n+1)/(n(n+1)*(1-(RI/RM)**(2n+1))).

    Integration by parts gives
      integral(rotgrad(Y_i).R.rotgrad(Y_j)) p_j
        = integral(rotgrad(Y_i).R.K_fixed).
    Every degree coupling is retained, including Hall's cosine/sine
    coupling. Only longitude orthogonality is used: the grid must be
    a latitude-by-uniform-longitude product and R is axisymmetric.
    No diagonal relaxation or truncated inverse is substituted.

    Return (q, p, linear_residuals), one column per requested degree
    in the common basis. Input arrays are not modified.
    """
    longitude_count = 2 * basis.max_order + 1
    if (
        grid.size % longitude_count
        or fixed_current.shape != (2, grid.size)
        or grid.area_weights is None
        or np.any(grid.area_weights <= 0)
        or not np.all(np.isfinite(fixed_current))
    ):
        raise ValueError("Use finite (2,point) current and positive product-grid weights.")
    theta = np.asarray(grid.theta).reshape(-1, longitude_count)
    phi = np.arange(longitude_count) * 2 * np.pi / longitude_count
    if not np.all(theta == theta[:, :1]) or not np.allclose(
        np.asarray(grid.phi).reshape(-1, longitude_count), np.rad2deg(phi), rtol=0, atol=1e-12
    ):
        raise ValueError("Use latitude rows with 2*M+1 uniform longitudes starting at zero.")
    area = np.asarray(grid.area_weights).reshape(-1, longitude_count)
    if not np.all(area == area[:, :1]):
        raise ValueError("Each latitude row must have identical longitude weights.")
    if (
        not basis.omits_constant_mode()
        or not np.isfinite([inner_radius, outer_radius]).all()
        or not (0 < inner_radius < outer_radius)
        or not np.isfinite(dipole_moment)
        or dipole_moment == 0
    ):
        raise ValueError("Use mean-free SH, finite increasing radii and a nonzero dipole moment.")
    if not np.isfinite([etaP, etaH]).all() or etaP <= 0:
        raise ValueError("Use positive Pedersen and finite Hall resistance in ohms.")
    degrees = np.asarray(degrees)
    if (
        degrees.ndim != 1
        or not degrees.size
        or degrees.dtype.kind not in "iu"
        or np.any(degrees < 1)
        or np.any(np.diff(degrees) <= 0)
        or degrees[-1] > basis.max_degree
    ):
        raise ValueError("Degrees must be strictly increasing positive integers within the basis.")
    if theta.shape[0] < np.count_nonzero((basis.m == 0) & (basis.n <= degrees[-1])):
        raise ValueError(
            "The latitude grid cannot resolve the requested axisymmetric normal space."
        )

    theta = theta[:, 0]
    weights = area.sum(axis=1) / (2 * np.pi)
    mu = np.cos(np.deg2rad(theta))
    hr = np.sign(dipole_moment) * 2 * mu / np.sqrt(1 + 3 * mu**2)
    meridian = SphericalGrid(theta=theta, phi=np.zeros_like(theta))
    cosine_count = basis.cosine_degree.size
    values = basis.scalar_evaluation_array(meridian, persist=False)[:, :cosine_count]
    derivative = basis.scalar_evaluation_array(
        meridian, gradient_component="theta", persist=False
    )[:, :cosine_count]
    cosine_degree, cosine_order = basis.cosine_degree.ravel(), basis.cosine_order.ravel()
    electric = sheet_electric_field(grid, fixed_current, dipole_moment, etaP, etaH)
    electric = electric.reshape(2, -1, longitude_count)
    p = np.zeros((basis.coefficient_count, degrees.size))
    residuals = np.zeros(degrees.size)
    for m in range(basis.max_order + 1):
        indices = np.flatnonzero(cosine_order == m)
        D = derivative[:, indices]
        P = m * values[:, indices] / np.sin(np.deg2rad(theta))[:, None]
        Ec = np.einsum("clp,p->cl", electric, np.cos(m * phi)) * (2 * np.pi / longitude_count)
        Es = np.einsum("clp,p->cl", electric, np.sin(m * phi)) * (2 * np.pi / longitude_count)
        rhs_cos = D.T @ (weights * Ec[1]) + P.T @ (weights * Es[0])
        phase_norm = 2 * np.pi if m == 0 else np.pi
        pedersen = phase_norm * (
            (D.T * (weights * etaP)) @ D + (P.T * (weights * etaP * hr**2)) @ P
        )
        if m:
            hall = np.pi * ((P.T * (weights * etaH * hr)) @ D + (D.T * (weights * etaH * hr)) @ P)
            matrix = pedersen - 1j * hall
            rhs = rhs_cos + 1j * (D.T @ (weights * Es[1]) - P.T @ (weights * Ec[0]))
            sine_indices = cosine_count + np.flatnonzero(basis.sine_order.ravel() == m)
        else:
            matrix, rhs = pedersen, rhs_cos
        for column, degree in enumerate(degrees):
            selected = cosine_degree[indices] <= degree
            if not np.any(selected):
                continue
            block, forcing = matrix[np.ix_(selected, selected)], rhs[selected]
            solution = np.linalg.solve(block, forcing)
            norm = np.linalg.norm(forcing)
            error = np.linalg.norm(block @ solution - forcing)
            residuals[column] = max(residuals[column], error / norm if norm else error)
            p[indices[selected], column] = solution.real
            if m:
                p[sine_indices[selected], column] = solution.imag
    n = basis.n
    normal_to_stream = (2 * n + 1) / (
        MU0 * n * (n + 1) * (1 - (inner_radius / outer_radius) ** (2 * n + 1))
    )
    return p / normal_to_stream[:, None], p, residuals


def main(argv=None):
    """Compare normal degrees for one explicitly selected history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report",
        type=Path,
        help="check_mage_impedance JSON with the selected saved case; sibling NPZ required.",
    )
    parser.add_argument("--case", required=True, help="Exact case key in that report.")
    parser.add_argument(
        "--reconstruction",
        default="linear",
        help="Saved magnetic reconstruction key (default: linear).",
    )
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument(
        "--assembly-order",
        type=int,
        required=True,
        help="Gaussian order per physical assembly interval.",
    )
    parser.add_argument(
        "--diagnostic-order",
        type=int,
        required=True,
        help="Independent Gaussian order per diagnostic interval.",
    )
    parser.add_argument(
        "--pedersen-conductance",
        type=float,
        default=5.0,
        help="Uniform sheet Pedersen conductance in S.",
    )
    parser.add_argument(
        "--hall-conductance", type=float, default=3.0, help="Uniform sheet Hall conductance in S."
    )
    parser.add_argument(
        "--band-half-width",
        type=float,
        default=5.0,
        help="Diagnostic footprint half-width in degrees; not a physical layer.",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional diagnostic JSON; otherwise print it."
    )
    args = parser.parse_args(argv)
    if min(args.assembly_order, args.diagnostic_order) < 1:
        parser.error("Quadrature orders must be positive.")
    if not args.degrees or min(args.degrees) < 1 or np.any(np.diff(args.degrees) <= 0):
        parser.error("Normal degrees must be strictly increasing and positive.")
    started = perf_counter()
    report = json.loads(args.report.read_text())
    if report.get("current_coordinates") != DipoleCurrentBasis.coordinate_convention:
        parser.error(
            "Saved current coordinates are missing or incompatible. Regenerate the native "
            "diagnostic with the current DipoleCurrentBasis; old coefficients cannot be reused."
        )
    if args.case not in report.get("cases", {}):
        parser.error("Select an existing case with a matching saved NPZ state.")
    native, case = report["native"], report["cases"][args.case]
    normal_degree, current_degree, auxiliary_degree, shells, current_order = case["settings"]
    order = report["input_order"]
    if max(args.degrees) < order:
        parser.error("The largest normal degree must retain the source longitude order.")
    a, R, M = (native[key] for key in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    theta_c = np.arcsin(np.sqrt(a / R))
    band = np.deg2rad(args.band_half_width)
    if not 0 < band < min(theta_c, np.pi / 2 - theta_c):
        parser.error("Diagnostic bands must be positive, disjoint and away from the poles.")
    with backend_context("numpy"):
        etaP, etaH = conductance_to_resistance(args.pedersen_conductance, args.hall_conductance)
        currents = DipoleCurrentBasis(
            current_degree, order, inner_radius=a, outer_radius=R, dipole_moment=M
        )
        original_basis = SHBasis(normal_degree, order)
        original_solid = SolidHarmonicOperators(original_basis)
        auxiliary = SHBasis(auxiliary_degree, order)
        junction_basis = SHBasis(max(normal_degree, auxiliary_degree), order)
        solid = SolidHarmonicOperators(auxiliary)
        if "shell_edges_m" in case:
            edges = np.asarray(case["shell_edges_m"])
            if edges.shape != (shells + 1,) or edges[0] != a or edges[-1] != R:
                raise ValueError("Saved radial cells do not match the declared gap.")
        else:
            # Older diagnostic reports used only uniform radial cells.
            if case.get("radial_grid", "uniform") != "uniform":
                raise ValueError("Nonuniform radial cells require saved shell_edges_m.")
            edges = np.linspace(a, R, shells + 1)
        with np.load(args.report.with_suffix(".npz")) as history:
            key = f"{args.case}/{args.reconstruction}/reference/state"
            if key not in history:
                parser.error(f"The saved history does not contain {key!r}.")
            state = history[key][:, 0]
        n, k, j = (
            original_basis.coefficient_count,
            currents.coefficient_count,
            currents.orders.size,
        )
        if state.shape != (2 * n + k + j,):
            parser.error(
                "Saved state does not match the declared dynamic-normal/current/junction spaces."
            )
        q_original = state[:n]
        beta, junction, outer = state[n : n + k], state[n + k : n + k + j], state[-n:]
        jdf = currents.projection_operator(
            auxiliary,
            (edges[:-1] + edges[1:]) / 2,
            component="divergence_free",
            quadrature_order=current_order,
        )(beta)

        def fixed_current(grid):
            """Evaluate fixed source fields in bounded CPU batches."""
            pieces = []
            for start in range(0, grid.size, 700):
                points = SphericalGrid(
                    theta=grid.theta[start : start + 700], phi=grid.phi[start : start + 700]
                )
                B = currents.toroidal_field_operator(points, a, quadrature_order=current_order)(
                    beta
                )
                B += gap_shell_current_field_operator(solid, points, a, edges)(jdf)
                B += junction_current_field_operator(
                    junction_basis,
                    currents.orders,
                    points,
                    a,
                    inner_radius=a,
                    outer_radius=R,
                    quadrature_order=current_order,
                )(junction)
                B += gap_boundary_field_operator(
                    original_solid, points, a, inner_radius=a, outer_radius=R
                )(np.stack((np.zeros_like(outer), outer)))
                pieces.append(np.stack((-B[2], B[1])) / MU0)
            return np.concatenate(pieces, axis=1)

        basis = SHBasis(max(args.degrees), order)
        assembly = dipole_boundary_grid(currents, args.assembly_order, 2 * order + 1)
        q, p, residuals = conditional_normal_equilibrium(
            basis,
            assembly,
            fixed_current(assembly),
            args.degrees,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            etaP=etaP,
            etaH=etaH,
        )

        # Independent point derivatives at the same nine native probes.
        fc = a / R
        flux = np.r_[
            fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])
        ]
        theta = np.rad2deg(np.arcsin(np.sqrt(flux)))
        theta[3:6] = 180 - theta[3:6]
        longitude = np.array([17, 133, 243, 47, 183, 303, 43, 157, 277])
        curls = []
        for step in (1e-4, 5e-5):
            delta = np.rad2deg(step) * np.array([-2, -1, 1, 2])
            tt = np.concatenate(
                (theta[None] + delta[:, None], np.broadcast_to(theta, (4, theta.size)))
            )
            pp = np.concatenate(
                (np.broadcast_to(longitude, (4, theta.size)), longitude[None] + delta[:, None])
            )
            points = SphericalGrid(theta=tt.ravel(), phi=pp.ravel())
            K = fixed_current(points)[..., None] - basis.rhat_cross_gradient_operator(
                points, persist=False
            )(p)
            E = sheet_electric_field(points, K, M, etaP, etaH).reshape(
                2, 8, theta.size, len(args.degrees)
            )
            curl = np.einsum(
                "q,qpi->pi",
                [1, -8, 8, -1],
                np.sin(np.deg2rad(tt[:4]))[..., None] * E[1, :4] - E[0, 4:],
            ) / (12 * step * a * np.sin(np.deg2rad(theta))[:, None])
            curls.append(curl * 1e9)

        diagnostic = footprint_test_grid(
            inner_radius=a,
            outer_radius=R,
            longitude_order=order,
            quadrature_order=args.diagnostic_order,
            band_half_width_degrees=args.band_half_width,
        )
        Br = np.empty((diagnostic.size, len(args.degrees)))
        K = np.empty((2, diagnostic.size, len(args.degrees)))
        for start in range(0, diagnostic.size, 700):
            stop = min(start + 700, diagnostic.size)
            points = SphericalGrid(
                theta=diagnostic.theta[start:stop], phi=diagnostic.phi[start:stop]
            )
            Br[start:stop] = basis.scalar_evaluation_operator(points, persist=False)(q)
            K[:, start:stop] = fixed_current(points)[
                ..., None
            ] - basis.rhat_cross_gradient_operator(points, persist=False)(p)
        E = sheet_electric_field(diagnostic, K, M, etaP, etaH)
        th = np.deg2rad(diagnostic.theta)
        area = diagnostic.area_weights
        labels, weak, _, _ = footprint_weak_faraday(
            diagnostic,
            np.zeros_like(Br),
            E,
            inner_radius=a,
            outer_radius=R,
            max_order=order,
            band_half_width_degrees=args.band_half_width,
        )
        weak = weak.T * 1e9
        interface = (abs(th - theta_c) < band) | (abs(th - (np.pi - theta_c)) < band)
        result = {
            "scope": "conditional inner sheet-normal equilibrium only; not a coupled gap re-solve or trajectory",
            "source_report": str(args.report.resolve()),
            "source_case": args.case,
            "source_reconstruction": args.reconstruction,
            "source_state_index": 0,
            "source_time_seconds": native["time_seconds"][0],
            "source_input_degree": report["input_degree"],
            "longitude_order": order,
            "source_settings": case["settings"],
            "current_coordinates": DipoleCurrentBasis.coordinate_convention,
            "fixed_junction_degree": junction_basis.max_degree,
            "conductance_S": {
                "pedersen": args.pedersen_conductance,
                "hall": args.hall_conductance,
            },
            "assembly_order_per_interval": args.assembly_order,
            "diagnostic_order_per_interval": args.diagnostic_order,
            "diagnostic_coordinate": "sqrt-distance",
            "band_half_width_degrees": args.band_half_width,
            "derivative_steps_radians": [1e-4, 5e-5],
            "weak_test_definition": "C2 compact (1-xi²)^3 footprint bumps times Fourier cos/sin; normalized by integral abs(test); diagnostic weights only, no physical smoothing",
            "weak_sign_convention": "normalized positive radial curl(E), not an evolved Br rate",
            "source_comparison_norm": "unweighted coefficient 2-norm, not field RMS",
            "weak_labels": labels,
            "point_colatitudes_degrees": theta.tolist(),
            "point_longitudes_degrees": longitude.tolist(),
            "cases": {},
        }
        for i, degree in enumerate(args.degrees):
            values = {
                "linear_relative_residual": float(residuals[i]),
                "point_curl_nT_s": curls[0][:, i].tolist(),
                "point_curl_rms_nT_s": float(np.linalg.norm(curls[0][:, i]) / np.sqrt(theta.size)),
                "point_step_halving_difference_nT_s": float(
                    np.linalg.norm(curls[0][:, i] - curls[1][:, i]) / np.sqrt(theta.size)
                ),
                "weak_band_rate_nT_s": weak[i].tolist(),
                "max_abs_weak_band_rate_nT_s": float(np.max(abs(weak[i]))),
                "Br_rms_nT": float(np.sqrt(np.sum(area * Br[:, i] ** 2) / (4 * np.pi)) * 1e9),
                "K_rms_mA_m": float(
                    np.sqrt(np.sum(area * np.sum(K[..., i] ** 2, axis=0)) / (4 * np.pi)) * 1e3
                ),
            }
            if degree == normal_degree:
                difference = q[basis.n <= normal_degree, i] - q_original
                values["q_difference_from_source_relative"] = (
                    float(np.linalg.norm(difference) / np.linalg.norm(q_original))
                    if np.any(q_original)
                    else None
                )
            if i:
                values["change_from_previous"] = {}
                for name, fields, unit_scale in [("Br_nT", Br[None], 1e9), ("K_mA_m", K, 1e3)]:
                    error = np.sum((fields[..., i] - fields[..., i - 1]) ** 2, axis=0)
                    norm = np.sum(fields[..., i] ** 2, axis=0)
                    changes = {}
                    for label, mask in [
                        ("global", np.ones_like(interface)),
                        ("interface_bands", interface),
                        ("bulk", ~interface),
                    ]:
                        squared_error = np.sum(area[mask] * error[mask])
                        squared_norm = np.sum(area[mask] * norm[mask])
                        changes[label] = {
                            "absolute_rms": float(
                                np.sqrt(squared_error / np.sum(area[mask])) * unit_scale
                            ),
                            "relative_rms": float(np.sqrt(squared_error / squared_norm))
                            if squared_norm
                            else None,
                        }
                    values["change_from_previous"][name] = changes
            result["cases"][str(degree)] = values
    result["elapsed_seconds"] = perf_counter() - started
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.write_text(output)
        print(f"Wrote conditional normal-trace diagnostic to {args.output}")


if __name__ == "__main__":
    main()
