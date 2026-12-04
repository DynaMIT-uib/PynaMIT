"""Manufactured current-bearing gap: check ribbons or an exact history.

The default diagnostic checks ribbon induction, current reconstruction
and off-grid sheet Faraday initially, or after --time seconds.
--interior also reconstructs E inside the gap and differentiates all
three components of Faraday at fixed, off-grid probes.
--history instead compares Hall-free torsional decay with an independent
solution of the absorbing boundary model, including its current sheet.
Neither check validates general curved-gap or native MAGE evolution.
"""

import argparse
import json

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map, prepare_linear_evolution
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    dipole_segment_current_operator,
    ribbon_electric_field_operators,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.gap_field import _radial_flux_weights
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def boundary_quadrature(cosine_edges, order, longitude_count):
    """Integrate declared latitude intervals with their exact areas."""
    nodes, weights = roots_legendre(order)
    edges = np.asarray(cosine_edges)
    mu = ((edges[:-1] + edges[1:])[:, None] + np.diff(edges)[:, None] * nodes) / 2
    weights = (np.diff(edges)[:, None] * weights / 2).ravel()
    theta, phi = np.meshgrid(
        np.rad2deg(np.arccos(mu.ravel())),
        np.arange(longitude_count) * 360 / longitude_count,
        indexing="ij",
    )
    area = np.broadcast_to(weights[:, None] * 2 * np.pi / longitude_count, theta.shape)
    return SphericalGrid(theta=theta, phi=phi, area_weights=area)


def sheet_resistance(grid):
    """Uniform etaP=0.1, etaH=0.03 Ohm, with full dipole inclination."""
    theta = np.deg2rad(grid.theta)
    direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction /= np.linalg.norm(direction, axis=0)
    return perpendicular_resistance_tensor(0.1, 0.03, direction)


def _volume_current_curl(gap, states, grid, radius, step):
    """Differentiate the actual volume-current magnetic field.

    Four-point centred angular/radial differences are independent of
    the magnetic reconstruction formula. At a radial-cell edge, use
    the outward five-point radial derivative: the cell's poloidal
    source has a jump there. Neither normal-field nor junction fields
    contribute volume curl away from their boundaries.
    """
    xp = get_array_module(states)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    r_sample = np.full((13, grid.size), radius)
    theta_sample = np.broadcast_to(theta, r_sample.shape).copy()
    phi_sample = np.broadcast_to(phi, r_sample.shape).copy()
    angular_offsets = np.array([-2, -1, 1, 2])
    if radius in gap.shell_edges:
        r_sample[:5] += np.arange(5)[:, None] * radius * step
        radial_weights = np.array([-25, 48, -36, 16, -3])
    else:
        r_sample[1:5] += angular_offsets[:, None] * radius * step
        radial_weights = np.array([0, 1, -8, 8, -1])
    theta_sample[5:9] += angular_offsets[:, None] * step
    phi_sample[9:13] += angular_offsets[:, None] * step
    samples = SphericalGrid(theta=np.rad2deg(theta_sample), phi=np.rad2deg(phi_sample))
    field = gap._volume_current_field_operator(samples, r_sample.ravel())(
        gap.volume_current_coordinates(states)
    ).reshape(3, 13, grid.size, states.shape[-1])
    radial = xp.einsum(
        "s,sp,cspt->cpt", xp.asarray(radial_weights), xp.asarray(r_sample[:5]), field[:, :5]
    ) / (12 * radius * step)
    weights = xp.asarray([1, -8, 8, -1]) / (12 * step)
    dtheta = xp.einsum("s,cspt->cpt", weights, field[:, 5:9])
    dphi = xp.einsum("s,cspt->cpt", weights, field[:, 9:13])
    dtheta_sine = xp.einsum(
        "s,sp,cspt->cpt", weights, xp.asarray(np.sin(theta_sample[5:9])), field[:, 5:9]
    )
    sine = xp.asarray(np.sin(theta))[:, None]
    return xp.stack(
        ((dtheta_sine[2] - dphi[1]) / sine, dphi[0] / sine - radial[2], radial[1] - dtheta[0])
    ) / (MU0 * radius)


def current_reconstruction_residuals(gap, states, *, order, derivative_step=1e-5):
    """Compare curl(B)/mu0 with alpha*B0 on three interior spheres.

    Integrate within each bounded current patch, not across jumps.
    The cap basis permits integrable, non-L2 volume current at grazing;
    for that space use fixed off-interface probes, NOT a current norm
    or a Parseval estimate of the angular tail.
    For a current basis, independently difference the actual volume
    magnetic field; vary derivative_step to check that diagnostic.
    For SH patches, use the analytic radial-flux derivative; at radial
    cell edges use the outward derivative/current trace. For the exact
    axisymmetric field, independently difference b_phi.
    Neither check infers curl from magnetic-energy balance. Return
    relative RMS errors for each radius and state.
    RMS values have the units of each state column's current: A/m²
    for a state, A/(m² s) for a state rate. This is a sampled local
    check, not a volume error certificate.
    """
    xp = get_array_module(states)
    edges = np.asarray(gap.shell_edges)
    radii = gap.inner_radius + np.array([0.15, 0.45, 0.8]) * (gap.outer_radius - gap.inner_radius)
    axisymmetric = gap._axisymmetric
    basis = gap.current_field_basis
    probes = gap.current_basis is not None
    integrate_moments = not axisymmetric and not probes
    if integrate_moments:
        jr = gap.radial_current(gap.volume_current_coordinates(states))
        jdf = gap.horizontal_current(gap.volume_current_coordinates(states))
    if integrate_moments:
        # Exact SH mode norms on a product grid. The current moments
        # below use separate, patch-aligned quadrature.
        mu_norm, w_norm = roots_legendre(basis.max_degree + 1)
        phi_norm = np.arange(2 * basis.max_order + 1) * 360 / (2 * basis.max_order + 1)
        norm_grid = SphericalGrid(
            theta=np.broadcast_to(
                np.rad2deg(np.arccos(mu_norm))[:, None], (mu_norm.size, phi_norm.size)
            ),
            phi=np.broadcast_to(phi_norm, (mu_norm.size, phi_norm.size)),
            area_weights=np.broadcast_to(
                w_norm[:, None] * 2 * np.pi / phi_norm.size, (mu_norm.size, phi_norm.size)
            ),
        )
        Y = basis.scalar_evaluation_array(norm_grid)
        scalar_norm = xp.einsum("p,pk,pk->k", xp.asarray(norm_grid.area_weights), Y, Y)
        N = xp.asarray(basis.n * (basis.n + 1))
        metric = xp.stack((scalar_norm, scalar_norm * N, scalar_norm * N))
        angular_energy, radial_errors = [], []
    if probes:
        count = 2 * basis.max_order + 1
        phi, dphi = np.arange(count) * 360 / count, np.full(count, 2 * np.pi / count)
    else:
        nodes, weights = np.polynomial.legendre.leggauss(order)
        longitude_edges = np.asarray(gap.segments["longitude_edges"])
        phi = (longitude_edges[:-1, None] + longitude_edges[1:, None]) / 2
        phi = (phi + np.diff(longitude_edges)[:, None] * nodes / 2).ravel()
        dphi = (np.deg2rad(np.diff(longitude_edges))[:, None] * weights / 2).ravel()
    if axisymmetric:
        phi, dphi = np.array([0.0]), np.array([2 * np.pi])
    projection_errors, perpendicular_errors, reconstructed_rms, segment_rms = [], [], [], []
    for radius in radii:
        limit = gap.inner_radius / radius
        if probes:
            fc = gap.inner_radius / gap.outer_radius
            flux = np.r_[
                fc * np.array([0.15, 0.5, 0.85, 0.98]),
                fc + (limit - fc) * np.array([0.15, 0.5, 0.85]),
            ]
            mu = np.sqrt(1 - flux / limit)
            mu = np.r_[-mu, mu]
            # Normalization gives an ordinary probe RMS, not area
            # quadrature. Probe locations do not move with degree.
            dmu = np.full(mu.size, 2 / mu.size)
        else:
            flux = np.asarray(gap.segments["flux_edges"])
            mu_edges = np.sqrt(1 - np.r_[flux[flux < limit], limit] / limit)[::-1]
            mu_edges = np.r_[-mu_edges[:0:-1], mu_edges]
            mu = (mu_edges[:-1, None] + mu_edges[1:, None]) / 2
            mu = (mu + np.diff(mu_edges)[:, None] * nodes / 2).ravel()
            dmu = (np.diff(mu_edges)[:, None] * weights / 2).ravel()
        if integrate_moments:
            cell = np.searchsorted(edges, radius, side="right") - 1
            indices, flux_weights, derivative = _radial_flux_weights(
                xp.asarray([radius]), xp.asarray(edges)
            )
            edge_current = jr[indices[:, 0]]
            radial = xp.einsum("s,skt->kt", flux_weights[:, 0], edge_current) / radius**2
            N = xp.asarray(basis.n * (basis.n + 1))
            curl_free = xp.einsum("s,skt->kt", derivative[:, 0], edge_current) / (
                radius * N[:, None]
            )
        # Bound point-by-harmonic storage for patch-aligned quadrature.
        integrals = xp.zeros((4, states.shape[-1]))
        if integrate_moments:
            moments = xp.zeros((3, basis.coefficient_count, states.shape[-1]))
        for start in range(0, mu.size, 64):
            band = mu[start : start + 64]
            grid = SphericalGrid(
                theta=np.broadcast_to(np.rad2deg(np.arccos(band))[:, None], (band.size, phi.size)),
                phi=np.broadcast_to(phi, (band.size, phi.size)),
                area_weights=dmu[start : start + 64, None] * dphi,
            )
            if probes:
                reconstructed = _volume_current_curl(gap, states, grid, radius, derivative_step)
            elif axisymmetric:
                # The Gaussian points are interior to current patches.
                # Differentiate the field, not its alpha input; use a
                # small radian / relative-radius step away from edges.
                step = 2e-6
                theta = np.deg2rad(grid.theta)
                dtheta = xp.zeros((grid.size, states.shape[-1]))
                dr = xp.zeros_like(dtheta)
                for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
                    angle = theta + offset * step
                    shifted = SphericalGrid(theta=np.rad2deg(angle), phi=grid.phi)
                    field = gap._current_field_operator(shifted, radius)(states)[2]
                    dtheta += weight * xp.asarray(np.sin(angle))[:, None] * field
                    r = radius * (1 + offset * step)
                    dr -= weight * r * gap._current_field_operator(grid, r)(states)[2]
                reconstructed = xp.stack(
                    (
                        dtheta / (12 * step * MU0 * radius * xp.asarray(np.sin(theta)))[:, None],
                        dr / (12 * step * MU0 * radius**2),
                        xp.zeros_like(dr),
                    )
                )
            else:
                gradient = basis.surface_gradient_operator(grid, persist=False)
                scalar = basis.scalar_evaluation_operator(grid, persist=False)
                df_gradient = gradient(jdf[cell])
                tangential = gradient(curl_free) + xp.stack((-df_gradient[1], df_gradient[0]))
                reconstructed = xp.concatenate((scalar(radial)[None], tangential))
            exact = gap.current_operator(grid, radius)(states)
            if integrate_moments:
                w = xp.asarray(grid.area_weights)
                moments += xp.stack(
                    (
                        xp.einsum("pk,p,pt->kt", scalar.to_array(), w, exact[0]),
                        xp.einsum("cpk,p,cpt->kt", gradient.to_array(), w, exact[1:]),
                        xp.einsum(
                            "cpk,p,cpt->kt",
                            gradient.to_array(),
                            w,
                            xp.stack((exact[2], -exact[1])),
                        ),
                    )
                )
            theta = xp.deg2rad(xp.asarray(grid.theta))
            direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
            direction /= xp.linalg.norm(direction, axis=0)
            perpendicular = reconstructed - direction[..., None] * xp.sum(
                direction[..., None] * reconstructed, axis=0
            )
            integrals += xp.stack(
                [
                    xp.einsum("cpt,p,cpt->t", value, xp.asarray(grid.area_weights), value)
                    for value in (reconstructed - exact, exact, perpendicular, reconstructed)
                ]
            )
        projection_errors.append(np.sqrt(integrals[0] / integrals[1]))
        perpendicular_errors.append(np.sqrt(integrals[2] / integrals[3]))
        segment_rms.append(np.sqrt(integrals[1] / (4 * np.pi)))
        reconstructed_rms.append(np.sqrt(integrals[3] / (4 * np.pi)))
        if integrate_moments:
            projected = moments / metric[..., None]
            retained = xp.einsum("ckt,ck,ckt->t", projected, metric, projected)
            # Keep this squared fraction signed: a negative value
            # exposes insufficient projection quadrature, rather than
            # silently reporting zero truncation error.
            angular_energy.append(1 - retained / integrals[1])
            difference = xp.stack((radial, curl_free, jdf[cell])) - projected
            radial_errors.append(
                xp.sqrt(xp.einsum("ckt,ck,ckt->t", difference, metric, difference) / integrals[1])
            )
    return {
        "sampling": "fixed off-interface probes; not a current L2 norm"
        if probes
        else "patch-aligned surface quadrature",
        "radii_m": radii.tolist(),
        "projection_relative_rms": np.asarray(projection_errors).tolist(),
        "perpendicular_relative_rms": np.asarray(perpendicular_errors).tolist(),
        "reconstructed_rms": np.asarray(reconstructed_rms).tolist(),
        "segment_current_rms": np.asarray(segment_rms).tolist(),
        **(
            {}
            if not integrate_moments
            else {
                "angular_unresolved_energy_fraction": np.asarray(angular_energy).tolist(),
                "radial_reconstruction_relative_rms": np.asarray(radial_errors).tolist(),
            }
        ),
    }


def sheet_faraday_residual(gap, state, rate, *, derivative_step=1e-4):
    """Differentiate the unprojected sheet E off the assembly grid.

    The diagnostic's uniform 0.1/0.03 Ohm sheet and zero wind apply.
    Dynamic outer flux is included in the state field; prescribed
    outer flux is zero in this diagnostic.
    Use fourth-order differences with a step in radians; refine that
    step separately from SH resolution. All diagnostics run on CPU.
    """
    state, rate = np.asarray(state), np.asarray(rate)
    mu, weights = roots_legendre(2 * gap.basis.max_degree + 7)
    longitude_count = 4 * gap.basis.max_order + 7
    theta, phi = np.meshgrid(
        np.rad2deg(np.arccos(mu)),
        (np.arange(longitude_count) + 0.37) * 360 / longitude_count,
        indexing="ij",
    )
    theta, phi = theta.ravel(), phi.ravel()
    weights = np.repeat(weights, longitude_count) * 2 * np.pi / longitude_count
    q = gap.inner_Br_operator(state)

    def electric(theta, phi):
        grid = SphericalGrid(theta=theta, phi=phi)
        field = gap.field_operator(grid, gap.inner_radius)
        below = gap.basis.surface_gradient_operator(grid)(q / gap.basis.n)
        jump = np.asarray(field(state))[1:] - np.asarray(below)
        K = np.stack((-jump[1], jump[0])) / MU0
        return np.einsum("cdp,dp->cp", sheet_resistance(grid)[1:, 1:], K)

    curl = np.zeros(theta.size)
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shift = np.rad2deg(offset * derivative_step)
        curl += weight * (
            np.sin(np.deg2rad(theta + shift)) * electric(theta + shift, phi)[1]
            - electric(theta, phi + shift)[0]
        )
    curl /= 12 * derivative_step * gap.inner_radius * np.sin(np.deg2rad(theta))
    output = SphericalGrid(theta=theta, phi=phi)
    Br_rate = np.asarray(gap.basis.scalar_evaluation_operator(output)(gap.inner_Br_operator(rate)))
    signal = np.sqrt(np.dot(weights, curl**2) / weights.sum())
    error = np.sqrt(np.dot(weights, (Br_rate + curl) ** 2) / weights.sum())
    return {
        "relative_rms": float(error / signal),
        "residual_rms_T_per_s": float(error),
        "curl_rms_T_per_s": float(signal),
        "Br_rate_rms_T_per_s": float(np.sqrt(np.dot(weights, Br_rate**2) / weights.sum())),
    }


def interior_faraday_residual(gap, state, rate, *, ribbon_order, derivative_step=1e-4):
    """Check reconstructed E on both branches and through closed apices.

    Use the same uniform sheet and zero wind as check_ribbons.
    Dynamic outer flux and its rate belong to the supplied state;
    separately prescribed outer flux is zero in this diagnostic.
    E is continued from a real ionospheric footpoint,
    not fitted to the upper load. The other-end mismatch is measured
    separately by check_ribbons. These fixed probes are NOT volume
    quadrature or a test of distributional currents at patch edges.
    Refine the finite-difference step and ribbon quadrature separately.
    ribbon_order is per interval split at known radial cell boundaries.
    """
    a, R, M = gap.inner_radius, gap.outer_radius, gap.dipole_moment
    # Two cap lines in each hemisphere and two full closed lines.
    cap = a / R * np.array([0.246, 0.634])
    f = np.r_[cap, cap, a / R + (1 - a / R) * np.array([0.282, 0.654])]
    start = np.arcsin(np.sqrt(f))
    end = np.arcsin(np.sqrt(R / a * f[:2]))
    end = np.r_[end, np.pi - end, np.pi - start[4:]]
    start[2:4] = np.pi - start[2:4]
    theta = (start[:, None] + (end - start)[:, None] * np.array([0.25, 0.5, 0.75])).ravel()
    r = a * np.sin(theta) ** 2 / np.repeat(f, 3)
    theta = np.rad2deg(theta)
    phi = np.tile([23.0, 112.0, 208.0], f.size)
    q = gap.inner_Br_operator(state)

    def sheet_electric(theta, phi):
        source = SphericalGrid(theta=theta, phi=phi)
        field = gap.field_operator(source, a)
        below = gap.basis.surface_gradient_operator(source)(q / gap.basis.n)
        jump = np.asarray(field(state))[1:] - np.asarray(below)
        K = np.stack((-jump[1], jump[0])) / MU0
        return np.einsum("cdp,dp->cp", sheet_resistance(source)[:, 1:], K)

    def electric(r, theta, phi):
        flux = a / r * np.sin(np.deg2rad(theta)) ** 2
        foot = np.rad2deg(np.arcsin(np.sqrt(flux)))
        foot = np.where((theta > 90) & (flux < a / R), 180 - foot, foot)
        E_start = sheet_electric(foot, phi)
        ribbon = dipole_ribbon_quadrature(
            M / a * flux,
            phi,
            foot,
            theta,
            dipole_moment=M,
            quadrature_order=ribbon_order,
            radial_breaks=gap.shell_edges[1:-1],
        )
        transport, induction = ribbon_electric_field_operators(ribbon)
        samples = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
        field = gap.field_operator(samples, ribbon["r"].ravel())
        return np.asarray(transport(E_start) + induction(field(rate)))

    dr, dt, dp = (np.zeros((3, r.size)) for _ in range(3))
    sine, cosine = np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta))
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shifted_r = r * (1 + offset * derivative_step)
        dr += weight * shifted_r * electric(shifted_r, theta, phi)
        angle = theta + np.rad2deg(offset * derivative_step)
        E = electric(r, angle, phi)
        dt += weight * np.stack((E[0], E[1], np.sin(np.deg2rad(angle)) * E[2]))
        dp += weight * electric(r, theta, phi + np.rad2deg(offset * derivative_step))
    dr /= 12 * derivative_step * r
    dt /= 12 * derivative_step
    dp /= 12 * derivative_step
    curl = np.stack(
        ((dt[2] - dp[1]) / (r * sine), (dp[0] / sine - dr[2]) / r, (dr[1] - dt[0]) / r)
    )
    field = gap.field_operator(SphericalGrid(theta=theta, phi=phi), r)
    magnetic_rate = np.asarray(field(rate))
    residual = curl + magnetic_rate
    direction = np.stack((2 * cosine, sine, np.zeros_like(sine)))
    direction /= np.linalg.norm(direction, axis=0)
    perpendicular = residual - direction * np.sum(direction * residual, axis=0)
    E = electric(r, theta, phi)
    # For div(B_dot)=0 the residual is lambda*B0, with lambda constant
    # along a line. Differentiate the starting sheet E independently
    # to distinguish its truncation error from electric transport error.
    foot = np.rad2deg(np.arcsin(np.sqrt(np.repeat(f, 3))))
    foot = np.where((theta > 90) & (np.repeat(f, 3) < a / R), 180 - foot, foot)
    sheet_curl = np.zeros(r.size)
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shift = np.rad2deg(offset * derivative_step)
        sheet_curl += weight * (
            np.sin(np.deg2rad(foot + shift)) * sheet_electric(foot + shift, phi)[2]
            - sheet_electric(foot, phi + shift)[1]
        )
    sheet_curl /= 12 * derivative_step * a * np.sin(np.deg2rad(foot))
    source = SphericalGrid(theta=foot, phi=phi)
    normal_rate = gap.basis.scalar_evaluation_operator(source)(gap.inner_Br_operator(rate))
    B0 = M / r**3 * np.stack((2 * cosine, sine, np.zeros_like(sine)))
    expected = B0 * (normal_rate + sheet_curl) / (2 * M / a**3 * np.cos(np.deg2rad(foot)))
    return {
        "probe_count": r.size,
        "ribbon_order": ribbon_order,
        "derivative_step": derivative_step,
        "relative_rms": float(np.linalg.norm(residual) / np.linalg.norm(magnetic_rate)),
        "perpendicular_relative_rms": float(
            np.linalg.norm(perpendicular) / np.linalg.norm(magnetic_rate)
        ),
        "residual_rms_T_per_s": float(np.linalg.norm(residual) / np.sqrt(r.size)),
        "rate_rms_T_per_s": float(np.linalg.norm(magnetic_rate) / np.sqrt(r.size)),
        "E_parallel_relative_rms": float(
            np.linalg.norm(np.sum(E * direction, axis=0)) / np.linalg.norm(E)
        ),
        "sheet_error_transport_relative_rms": float(
            np.linalg.norm(residual - expected) / np.linalg.norm(magnetic_rate)
        ),
    }


def check_ribbons(
    degree,
    flux_count,
    shells,
    *,
    axisymmetric,
    ribbon_order,
    current_order,
    residual_order=8,
    time=0.0,
    interior=False,
    interior_order=6,
):
    """Check caps and closed lines in the prescribed-normal model.

    This diagnostic retains the scalar voltage load; it does not
    construct or test a full-impedance boundary.
    """
    a, R, moment = 6.5e6, 13e6, 8e15
    max_order, longitude_count = (0, 1) if axisymmetric else (2, 5)
    segments = dipole_gap_segments(
        np.r_[np.linspace(0, 0.5, flux_count + 1), np.linspace(0.5, 1, flux_count + 1)[1:]],
        np.linspace(0, 360, longitude_count + 1),
        inner_radius=a,
        outer_radius=R,
        dipole_moment=moment,
    )
    if axisymmetric:
        grid = dipole_boundary_grid(segments, current_order, 1)
    else:
        grid = boundary_quadrature([-1, 0, 1], max(24, degree + 3), 4 * (max_order + 1))
    basis = SHBasis(degree, max_order)
    gap = DipoleGap(
        segments,
        basis,
        grid,
        np.linspace(a, R, shells + 1),
        current_quadrature_order=current_order,
        radial_quadrature_order=4,
    )
    theta = np.deg2rad(grid.theta)
    B_squared = (moment / R**3) ** 2 * (1 + 3 * np.cos(theta) ** 2)
    boundary = gap.boundary_operators(B_squared / (MU0 * (8e5) ** 2))
    ops = gap.evolution_operators(
        pointwise_component_map(sheet_resistance(grid)[1:, 1:]), boundary
    )

    # A bounded current on every connected segment; longitude symmetry
    # gives exactly zero net current. sqrt(f)*cos(phi) is regular at the
    # magnetic axis before its explicit piecewise-constant sampling.
    label = a * np.asarray(segments["psi"]) / moment
    beta = np.full(label.shape, 1e-9)
    if not axisymmetric:
        beta *= 1 + 0.3 * np.sqrt(label) * np.cos(np.deg2rad(segments["phi"]))
    embedding = np.asarray(gap.alpha_operator.to_matrix()) * (MU0 * moment / a**2)
    state = embedding.T @ beta
    np.testing.assert_allclose(embedding @ state, beta, rtol=2e-13, atol=1e-22)
    state[: basis.coefficient_count] = ((basis.n == 2) & (basis.m == 1)) * 1e-9
    if time != 0:
        advance = prepare_linear_evolution(
            ops["state"], np.zeros_like(state), method="exponential"
        )
        state = np.asarray(np.concatenate(list(advance(state, [0, time])), axis=-1)[:, -1])
    rate = ops["state"](state)  # zero incoming drive, wind and outer Br
    current = boundary["current_moments"](gap.outer_field(state))
    voltage = np.linalg.solve(boundary["admittance"].to_matrix(), current)

    ribbon = dipole_ribbon_quadrature(
        segments["psi"],
        segments["phi"],
        *segments["endpoint_theta"],
        dipole_moment=moment,
        quadrature_order=ribbon_order,
    )
    sampled = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    field = gap.field_operator(sampled, ribbon["r"].ravel())
    magnetic_rate = field(rate)
    flux_rate = np.asarray(ribbon_flux_operator(ribbon["area_weights"])(magnetic_rate))

    endpoints = SphericalGrid(
        theta=ribbon["endpoint_theta"].ravel(), phi=ribbon["endpoint_phi"].ravel()
    )
    field = gap.field_operator(endpoints, segments["endpoint_r"].ravel())
    B = field(state)
    below = basis.surface_gradient_operator(endpoints)(gap.inner_Br_operator(state) / basis.n)
    jump = B[1:] - below
    K = np.stack((-jump[1], jump[0])) / MU0
    E_sheet = np.einsum("cdp,dp->cp", sheet_resistance(endpoints)[:, 1:], K)
    E_upper = np.zeros_like(E_sheet)
    E_upper[1:] = (
        -gap.voltage_basis.surface_gradient_operator(endpoints)(gap.voltage_embedding(voltage)) / R
    )
    theta = np.deg2rad(endpoints.theta)
    E_upper[0] = -np.sin(theta) / (2 * np.cos(theta)) * E_upper[1]
    is_sheet = np.r_[np.ones(label.size, dtype=bool), segments["hemisphere"] == 0]
    E = np.where(is_sheet[None], E_sheet, E_upper).reshape(3, 2, -1).transpose(1, 0, 2)
    covectors = np.einsum("elcp,ecp->elp", ribbon["endpoint_tangents"], E)
    endpoint_difference = covectors[0] - covectors[1]
    transport, induction = ribbon_electric_field_operators(ribbon)
    reconstructed_E = transport(E[0]) + induction(magnetic_rate)

    result = {"degree": degree, "flux_count": flux_count, "shells": shells, "time_s": time}
    energy_eigenvalues = np.linalg.eigvalsh(gap.energy_metric.to_matrix())
    result["energy_metric_condition"] = float(energy_eigenvalues[-1] / energy_eigenvalues[0])
    for name, selected in (
        ("all", np.ones(label.size, dtype=bool)),
        ("closed", segments["hemisphere"] == 0),
        ("caps", segments["hemisphere"] != 0),
    ):
        difference = flux_rate[:, selected] - endpoint_difference[:, selected]
        signal = np.linalg.norm(endpoint_difference[:, selected], axis=1)
        # Different covector components have different units. Never
        # combine their norms into one residual or hide a small signal.
        result[name] = {
            "relative_rms": (np.linalg.norm(difference, axis=1) / signal).tolist(),
            "endpoint_rms": (signal / np.sqrt(selected.sum())).tolist(),
            "electric_relative_rms": float(
                np.linalg.norm(np.asarray(reconstructed_E)[:, selected] - E[1][:, selected])
                / np.linalg.norm(E[1][:, selected])
            ),
        }
    result["current_reconstruction"] = current_reconstruction_residuals(
        gap, np.stack((state, rate), axis=-1), order=residual_order
    )
    result["current_reconstruction"]["columns"] = ["state", "state_rate"]
    result["sheet_faraday"] = sheet_faraday_residual(gap, state, rate)
    result["sheet_faraday_half_step"] = sheet_faraday_residual(
        gap, state, rate, derivative_step=5e-5
    )
    if interior:
        result["interior_faraday"] = [
            interior_faraday_residual(
                gap, state, rate, ribbon_order=interior_order, derivative_step=step
            )
            for step in (1e-4, 5e-5)
        ]
    return result


def absorbing_twist_decay_rate(flux_label, *, inner_radius, outer_radius, etaP, alfven_speed):
    """Exact Hall-free torsional decay rate, in s^-1, on the CPU.

    f=RI*psi/M=sin(theta_I)^2. Closed lines have two sheet loads;
    each cap segment has one sheet and one independent absorbing load.
    This reference admits a jump of F=r*sin(theta)*b_phi at f=RI/RM.
    It is not a regularization or an alternative evolution algorithm.
    """
    f = np.asarray(flux_label)
    a, ratio = inner_radius, outer_radius / inner_radius
    rate = np.asarray(2 * etaP * f / (MU0 * a * (4 - 3 * f)))
    cap = f < 1 / ratio
    inner_cosine = np.sqrt(1 - f[cap])
    outer_cosine = np.sqrt(1 - ratio * f[cap])
    # Rationalize cI-cM=(ratio-1)*f/(cI+cM). This retains the exact
    # finite polar limit without an epsilon, cutoff or shifted point.
    rate[cap] = (
        (
            2 * etaP * inner_cosine / (MU0 * (4 - 3 * f[cap]))
            + alfven_speed / np.sqrt(4 - 3 * ratio * f[cap])
        )
        * (inner_cosine + outer_cosine)
        / (a * (ratio - 1))
    )
    return rate


def check_torsional_history(degree, flux_count, shells, *, current_order):
    """Measure finite fields and weak FAC observables.

    Fixed outer Br, zero incoming drive and wind; q(0)=0 and constant
    alpha(0). NumPy evaluates the independent analytic reference and
    diagnostics; the assembled evolution uses the configured backend.
    """
    xp = get_array_module()
    a, R, moment, etaP, speed, beta0 = 6.5e6, 13e6, 8e15, 0.1, 8e5, 1e-9
    times = np.array([0.0, 5.0, 20.0, 60.0])
    segments = dipole_gap_segments(
        np.r_[np.linspace(0, 0.5, flux_count + 1), np.linspace(0.5, 1, flux_count + 1)[1:]],
        [0, 360],
        inner_radius=a,
        outer_radius=R,
        dipole_moment=moment,
    )
    grid = dipole_boundary_grid(segments, current_order, 1)
    mu = np.cos(np.deg2rad(grid.theta))
    basis = SHBasis(degree, 0)
    gap = DipoleGap(
        segments,
        basis,
        grid,
        np.linspace(a, R, shells + 1),
        current_quadrature_order=current_order,
        radial_quadrature_order=4,
    )
    direction = xp.asarray(np.stack((2 * mu, np.sqrt(1 - mu**2), np.zeros_like(mu))))
    direction /= xp.linalg.norm(direction, axis=0)
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(etaP, 0, direction)[1:, 1:]
    )
    boundary = gap.boundary_operators((moment / R**3) ** 2 * (1 + 3 * mu**2) / (MU0 * speed**2))
    ops = gap.evolution_operators(resistance, boundary)
    embedding = gap.alpha_operator.to_matrix() * (MU0 * moment / a**2)
    initial = embedding.T @ xp.full(embedding.shape[0], beta0)
    advance = prepare_linear_evolution(ops["state"], xp.zeros_like(initial), method="exponential")
    states = xp.concatenate(list(advance(initial, times)), axis=-1)

    def exact_twist(theta):
        f = np.sin(np.deg2rad(theta)) ** 2
        rate = absorbing_twist_decay_rate(
            f, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
        )
        return a * beta0 * f[:, None] * np.exp(-rate[:, None] * times)

    # An independent output quadrature with exact breaks at the two
    # junctions and at the fixed +/-3 degree exclusion-band edges.
    nodes, weights = roots_legendre(128)
    edges = np.sort(np.cos(np.deg2rad([0, 42, 45, 48, 90, 132, 135, 138, 180])))
    mu = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * nodes).ravel() / 2
    weights = (np.diff(edges)[:, None] * weights / 2).ravel()
    output = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=np.zeros_like(mu))
    field = gap.field_operator(output, a)
    B = np.asarray(field(states))
    q = gap.inner_Br_operator(states)
    below = np.asarray(basis.surface_gradient_operator(output)(q / xp.asarray(basis.n)[:, None]))
    K = np.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
    direction = np.stack((2 * mu, np.sqrt(1 - mu**2), np.zeros_like(mu)))
    direction /= np.linalg.norm(direction, axis=0)
    tensor = np.asarray(perpendicular_resistance_tensor(etaP, 0, xp.asarray(direction)))
    E = np.einsum("cdp,dpt->cpt", tensor[:, 1:], K)
    F_exact = exact_twist(output.theta)
    K_theta = -F_exact / (MU0 * a * np.sqrt(1 - mu**2)[:, None])
    K_exact = np.stack((K_theta, np.zeros_like(K_theta)))
    E_exact = (
        np.stack(
            (
                -2 * mu[:, None] * np.sqrt(1 - mu**2)[:, None] * K_theta,
                4 * mu[:, None] ** 2 * K_theta,
                np.zeros_like(K_theta),
            )
        )
        * (etaP / (1 + 3 * mu**2))[None, :, None]
    )
    jr = np.asarray(
        dipole_segment_current_operator(segments, a, output.theta, output.phi)(
            gap.alpha_operator(states)
        )
    )[0]
    result = {
        "degree": degree,
        "flux_count": flux_count,
        "shells": shells,
        "time_s": times.tolist(),
        "max_abs_alpha": np.max(abs(np.asarray(gap.alpha_operator(states))), axis=0).tolist(),
        "max_abs_jr_A_per_m2": np.max(abs(jr), axis=0).tolist(),
        "max_abs_inner_Br_T": np.max(abs(B[0]), axis=0).tolist(),
    }
    for name, selected in (
        ("all", np.ones(mu.size, dtype=bool)),
        ("away_3deg", (abs(output.theta - 45) > 3) & (abs(output.theta - 135) > 3)),
        ("closed_away_3deg", (output.theta > 48) & (output.theta < 132)),
    ):
        weight = weights * selected
        result[name] = {
            key: np.sqrt(
                np.einsum("cpt,p,cpt->t", actual - exact, weight, actual - exact)
                / np.einsum("cpt,p,cpt->t", exact, weight, exact)
            ).tolist()
            for key, actual, exact in (("K", K, K_exact), ("E", E, E_exact))
        }

    # Integrating jr*cos(theta) by parts gives 2*pi/mu0*integral F dmu.
    # It includes a possible sheet current without resolving its peak.
    F = a * np.sqrt(1 - mu**2)[:, None] * B[2]
    result["cosine_weighted_fac_A"] = (2 * np.pi / MU0 * (weights @ F)).tolist()
    result["exact_cosine_weighted_fac_A"] = (2 * np.pi / MU0 * (weights @ F_exact)).tolist()
    # A sharper observable: total FAC in a fixed northern 43--47 deg
    # band, from Ampere's law at its edges, including the current sheet.
    ends = SphericalGrid(theta=[43.0, 47.0], phi=[0.0, 0.0])
    field = gap.field_operator(ends, a)
    F = a * np.sin(np.deg2rad(ends.theta))[:, None] * np.asarray(field(states))[2]
    result["band_current_A"] = (2 * np.pi / MU0 * np.diff(F, axis=0)[0]).tolist()
    result["exact_band_current_A"] = (
        2 * np.pi / MU0 * np.diff(exact_twist(ends.theta), axis=0)[0]
    ).tolist()
    return result


def main():
    """Run the selected spatial and quadrature resolutions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=3,
        action="append",
        metavar=("DEGREE", "FLUX_COUNT", "SHELLS"),
    )
    parser.add_argument(
        "--history", action="store_true", help="Check exact Hall-free torsional decay."
    )
    parser.add_argument("--axisymmetric", action="store_true")
    parser.add_argument(
        "--interior", action="store_true", help="Check full volume Faraday at off-grid probes."
    )
    parser.add_argument("--ribbon-order", type=int, default=128)
    parser.add_argument(
        "--interior-order",
        type=int,
        default=6,
        help="Interior Gauss order per radial-cell interval.",
    )
    parser.add_argument("--current-order", type=int, default=48)
    parser.add_argument("--residual-order", type=int, default=8)
    parser.add_argument(
        "--time",
        type=float,
        default=0.0,
        help="Evaluate ribbon residuals after this many seconds of evolution.",
    )
    args = parser.parse_args()
    for resolution in args.resolution or ((12, 3, 32), (20, 6, 32), (40, 12, 64)):
        if args.history:
            result = check_torsional_history(*resolution, current_order=args.current_order)
        else:
            result = check_ribbons(
                *resolution,
                axisymmetric=args.axisymmetric,
                ribbon_order=args.ribbon_order,
                current_order=args.current_order,
                residual_order=args.residual_order,
                time=args.time,
                interior=args.interior,
                interior_order=args.interior_order,
            )
        print(
            json.dumps(
                {
                    "diagnostic": "torsional_history" if args.history else "ribbons",
                    "axisymmetric": args.history or args.axisymmetric,
                    **(
                        {}
                        if args.history
                        else {
                            "components": ["psi", "phi"],
                            "ribbon_order": args.ribbon_order,
                            "residual_order": args.residual_order,
                        }
                    ),
                    "current_order": args.current_order,
                    **result,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
