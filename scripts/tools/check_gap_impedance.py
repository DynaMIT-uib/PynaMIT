"""Nonaxisymmetric convergence of the dynamic dipole termination.

This diagnostic uses a smooth manufactured initial magnetic current,
not native inputs. It compares both electric ribbon covectors on fixed
off-grid lines and curl(B)/mu0 against alpha*B0 away from interfaces.
Energy decay alone cannot establish either identity. Run with e.g.
``python -m scripts.tools.check_gap_impedance --resolution 8,2,16``.
"""

import argparse
import json

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map, take_linear_map
from scipy.linalg import cholesky, eigh, eigvals, expm, solve_triangular, svdvals
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import current_reconstruction_residuals
from scripts.tools.check_gap_reconstruction import spherical_vector_derivatives
from scripts.tools.check_normal_trace import divergence_free_electric_trace

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def check_nonaxisymmetric_impedance(
    degree, current_degree, shells, *, order=24, ribbon_order=6, polarity=1, junction=True
):
    """Return local residuals for fixed physical initial data.

    Initial alpha is proportional to sqrt(f)*cos(phi), identically in
    both caps and the connected region. It has no artificial interface
    discontinuity. The inner and outer normal fields also have m=1
    content. Resistance is 0.1 Ohm Pedersen, 0.03 Ohm Hall; the constant
    Alfvén speed is 1e6 m/s. The evolving current representation permits
    the distinct upper and conjugate loads to generate a junction sheet.
    """
    if current_degree < 1:
        raise ValueError("This smooth manufactured current requires current_degree >= 1.")
    xp = get_array_module()
    a, R, M, speed = 6.5e6, 13e6, polarity * 8e15, 1e6
    currents = DipoleCurrentBasis(
        current_degree, 1, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    grid = dipole_boundary_grid(currents, max(order, degree + 2), 5)
    gap = DipoleGap(
        currents,
        SHBasis(degree, 1),
        grid,
        np.linspace(a, R, shells + 1),
        current_quadrature_order=order,
        radial_quadrature_order=4,
        include_junction_current=junction,
        outer_normal="dynamic",
    )
    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = M / R**3 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction = B0 / xp.linalg.norm(B0, axis=0)
    density = xp.sum(B0**2, axis=0) / (MU0 * speed**2)
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    impedance = alfven_impedance_operator(B0, density, normal)
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(0.1, 0.03, direction)[1:, 1:]
    )
    evolution = gap.impedance_evolution_operators(resistance, impedance)["state"]
    raw = np.zeros(currents.raw_shape)
    raw[0, 1, 0] = 1e-9
    # In the normalized m=1 cap basis, u=Q0/(3*sqrt(2))+Q1/6.
    raw[1:, 1, :2] = 1e-9 * np.array([1 / (3 * np.sqrt(2)), 1 / 6])
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    state = gap.volume_current_coordinates.adjoint()(coefficients)
    basis = gap.basis
    inner = ((basis.n == 2) & (basis.m == 1)) * 0.3e-9
    outer = ((basis.n == 3) & (basis.m == 1)) * -0.2e-9
    state += gap.inner_Br_operator.adjoint()(xp.asarray(inner))
    state += gap.outer_Br_operator.adjoint()(xp.asarray(outer))
    rate = evolution(state)

    def sheet_electric(endpoints, current):
        angle = xp.deg2rad(xp.asarray(endpoints.theta))
        direction = polarity * xp.stack((2 * xp.cos(angle), xp.sin(angle), xp.zeros_like(angle)))
        direction /= xp.linalg.norm(direction, axis=0)
        return xp.einsum(
            "cdp,dp->cp", perpendicular_resistance_tensor(0.1, 0.03, direction)[:, 1:], current
        )

    def boundary_electric(endpoints, B):
        angle = xp.deg2rad(xp.asarray(endpoints.theta))
        C = xp.abs(2 * xp.cos(angle)) / xp.sqrt(1 + 3 * xp.cos(angle) ** 2)
        # Explicit dipole impedance: Z_theta=mu0*vA*|bhat_r|,
        # Z_phi=mu0*vA. Complete the vector with E dot B0=0.
        upper_theta = speed * C * B[2]
        return xp.stack((-xp.tan(angle) / 2 * upper_theta, upper_theta, -speed * B[1]))

    results = {
        "degree": degree,
        "current_degree": current_degree,
        "shells": shells,
        "polarity": polarity,
        "junction_current": junction,
        "quadrature_order": order,
        **impedance_ribbon_residuals(
            gap,
            state,
            rate,
            sheet_electric=sheet_electric,
            boundary_electric=boundary_electric,
            order=ribbon_order,
        ),
    }
    results["current_reconstruction"] = current_reconstruction_residuals(
        gap, xp.stack((state, rate), axis=-1), order=8
    )
    results["current_reconstruction"]["columns"] = ["initial_state", "initial_rate"]
    results.update(
        impedance_work_balance(
            gap,
            state,
            rate,
            sheet_E=resistance(gap.sheet_current(state)),
            upper_E=impedance(gap.outer_magnetic_load(state)),
        )
    )
    return results


def magnetic_energy_stability(energy_metric, evolution, *, times=()):
    """Audit unforced growth in the physical magnetic-energy norm.

    For xdot=A*x and U=x.T*H*x/2, return the largest possible Udot/U,
    the largest eigenvalue real part, and max U(t)/U(0) at each time.
    The energy coordinates are u=L.T*x with H=L*L.T. No eigenvalue
    is removed, and negative eigenvalue real parts alone do not imply
    monotone physical-energy decay. This is an explicit CPU diagnostic:
    it materializes A/H and uses dense factorizations, never during
    evolution.
    """
    H = np.asarray(energy_metric.to_matrix(backend="numpy"))
    A = np.asarray(evolution.to_matrix(backend="numpy"))
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or np.any(~np.isfinite(times) | (times < 0)):
        raise ValueError("Stability times must be finite, nonnegative seconds.")
    L = cholesky(H, lower=True)
    energy_evolution = solve_triangular(L, (L.T @ A).T, lower=True).T
    growth = eigh(
        energy_evolution + energy_evolution.T,
        eigvals_only=True,
        subset_by_index=[A.shape[0] - 1, A.shape[0] - 1],
    )[0]
    return {
        "max_eigenvalue_real_per_s": float(eigvals(energy_evolution).real.max()),
        "max_relative_energy_growth_rate_per_s": float(growth),
        "energy_amplification": [
            {
                "time_seconds": float(t),
                "max_energy_ratio": float(svdvals(expm(t * energy_evolution))[0] ** 2),
            }
            for t in times
        ],
    }


def impedance_work_balance(gap, state, rate, *, sheet_E, upper_E):
    """Report boundary work and the signed volume-induction correction.

    Electric samples are horizontal (2,N,...) at the sheet and
    tangential spherical (3,N,...) at the upper boundary, in V/m.
    The magnetic energy remains state.H.state/2. A reconstruction
    correction C changes induction to (H+C)*rate=boundary_work;
    state.C.rate is volume work, NOT dissipation or stored energy.
    Retain the uncorrected energy residual as well as the corrected
    equation residual so finite-space work is never concealed.
    Diagnostic serialization is an explicit NumPy/CPU boundary.
    """
    xp = get_array_module(state, rate, sheet_E, upper_E)
    areas = xp.asarray(gap.grid.area_weights)
    sheet_area = areas.reshape((1, areas.size) + (1,) * (sheet_E.ndim - 2))
    upper_area = areas.reshape((1, areas.size) + (1,) * (upper_E.ndim - 2))
    sheet_work = gap.inner_radius**2 * gap.sheet_current.adjoint()(sheet_area * sheet_E)
    upper_work = gap.outer_radius**2 * gap.outer_magnetic_load.adjoint()(upper_area * upper_E)
    energy_rate_vector = gap.energy_metric(rate)
    volume_rate_vector = (
        xp.zeros_like(energy_rate_vector)
        if gap.volume_induction is None
        else gap.volume_induction(rate)
    )
    equation = energy_rate_vector + volume_rate_vector + sheet_work + upper_work
    powers = {
        "magnetic_energy_rate_W": xp.sum(state * energy_rate_vector, axis=0),
        "sheet_power_W": xp.sum(state * sheet_work, axis=0),
        "upper_boundary_power_W": xp.sum(state * upper_work, axis=0),
        "volume_induction_work_W": xp.sum(state * volume_rate_vector, axis=0),
    }
    boundary_only = (
        powers["magnetic_energy_rate_W"]
        + powers["sheet_power_W"]
        + powers["upper_boundary_power_W"]
    )
    energy_residual = boundary_only + powers["volume_induction_work_W"]
    energy_scale = float(xp.max(sum(xp.abs(value) for value in powers.values())))
    equation_scale = float(
        xp.linalg.norm(energy_rate_vector)
        + xp.linalg.norm(volume_rate_vector)
        + xp.linalg.norm(sheet_work)
        + xp.linalg.norm(upper_work)
    )
    return {
        **{name: np.asarray(value).tolist() for name, value in powers.items()},
        "boundary_only_energy_residual_W": np.asarray(boundary_only).tolist(),
        "energy_balance_residual_W": np.asarray(energy_residual).tolist(),
        "energy_balance_relative_error": float(xp.max(xp.abs(energy_residual))) / energy_scale
        if energy_scale
        else None,
        "induction_equation_relative_error": float(xp.linalg.norm(equation)) / equation_scale
        if equation_scale
        else None,
        "volume_work_meaning": "signed state.C.rate; finite-space induction work, not dissipation or an energy metric",
    }


def boundary_faraday_fluxes(
    centers, radii, radial_rate, electric_field, *, half_width, quadrature_order
):
    """Compare magnetic flux rate and circulation on spherical patches.

    Each patch is a (theta, phi) rectangle centred at one point of
    centers. half_width is a scalar, (theta,phi) pair, or (2,Npatch)
    array, in radians. radii is in metres.
    Callbacks
    receive (SphericalGrid, radii) and return Br_dot in T/s or full
    (r,theta,phi) E in V/m. Return one value per patch, in Wb/s = V,
    using the OUTWARD radial orientation:

        flux_rate = integral Br_dot r² sin(theta) dtheta dphi,
        circulation = integral_boundary E . dl.

    Faraday requires their SUM to vanish. No derivative, harmonic fit,
    smoothing, or energy equation enters this independent check. Refine
    quadrature at fixed patches before reducing their size; a finite
    patch test does not replace pointwise convergence. Patches may cross
    longitude zero, but must avoid the poles. The caller must split any
    material/interface discontinuities before using Gaussian quadrature.
    Geometry is CPU setup; field contractions use xp.
    Trailing history/load axes are retained. The same linear identity
    accepts magnetic changes in T and electric integrals in V*s/m,
    returning flux and circulation in Wb instead of Wb/s.
    quadrature_order is a scalar or (theta,phi) pair. Refining latitude
    need not multiply the cost of a smooth longitude integral.
    """
    theta, phi = np.deg2rad(centers.theta), np.deg2rad(centers.phi)
    radii = np.broadcast_to(np.asarray(radii, dtype=float), (centers.size,))
    widths = np.asarray(half_width, dtype=float)
    if widths.ndim == 0:
        widths = np.full((2, centers.size), widths)
    elif widths.shape == (2,):
        widths = np.broadcast_to(widths[:, None], (2, centers.size))
    else:
        widths = np.broadcast_to(widths, (2, centers.size))
    dt, dp = widths
    if (
        not np.isfinite(widths).all()
        or np.any((widths <= 0) | (widths >= np.pi))
        or np.any((theta <= dt) | (theta >= np.pi - dt))
        or np.any(~np.isfinite(radii) | (radii <= 0))
    ):
        raise ValueError("Use positive radii and patches strictly between the poles.")
    ntheta, nphi = np.broadcast_to(quadrature_order, (2,))
    theta_nodes, theta_weights = roots_legendre(ntheta)
    phi_nodes, phi_weights = roots_legendre(nphi)
    t = theta[None] + dt * theta_nodes[:, None]
    p = phi[None] + dp * phi_nodes[:, None]
    shape = (ntheta, nphi, centers.size)
    area_theta = np.broadcast_to(t[:, None], shape)
    area_phi = np.broadcast_to(p[None], shape)
    area_radii = np.broadcast_to(radii, shape).ravel()
    samples = SphericalGrid(theta=np.rad2deg(area_theta), phi=np.rad2deg(area_phi))
    values = []
    for start in range(0, samples.size, 512):
        part = slice(start, start + 512)
        grid = SphericalGrid(theta=samples.theta[part], phi=samples.phi[part])
        values.append(radial_rate(grid, area_radii[part]))
    xp = get_array_module(*values)
    batch = values[0].shape[1:]
    trailing = (1,) * len(batch)
    rate = xp.concatenate(values).reshape(shape + batch)
    flux_rate = xp.einsum(
        "i,j,ijp...->p...",
        xp.asarray(theta_weights),
        xp.asarray(phi_weights),
        xp.asarray(np.sin(area_theta)).reshape(shape + trailing) * rate,
    ) * xp.asarray(radii**2 * dt * dp).reshape((centers.size,) + trailing)

    # North/south edges run in phi; west/east edges run in theta.
    # Increasing (theta,phi) has outward orientation.
    edge_theta = np.concatenate(
        (np.broadcast_to(theta - dt, p.shape), np.broadcast_to(theta + dt, p.shape), t, t)
    )
    edge_phi = np.concatenate(
        (p, p, np.broadcast_to(phi - dp, t.shape), np.broadcast_to(phi + dp, t.shape))
    )
    edge_radii = np.broadcast_to(radii, edge_theta.shape).ravel()
    samples = SphericalGrid(theta=np.rad2deg(edge_theta), phi=np.rad2deg(edge_phi))
    values = []
    for start in range(0, samples.size, 512):
        part = slice(start, start + 512)
        grid = SphericalGrid(theta=samples.theta[part], phi=samples.phi[part])
        values.append(electric_field(grid, edge_radii[part]))
    electric = xp.concatenate(values, axis=1).reshape((3,) + edge_theta.shape + batch)
    # Arc-length quadratures carry the four oriented edge signs.
    theta_line = np.r_[np.zeros(2 * nphi), theta_weights, -theta_weights][:, None] * (radii * dt)
    phi_line = np.r_[-phi_weights, phi_weights, np.zeros(2 * ntheta)][:, None] * (radii * dp)
    phi_line *= np.sin(edge_theta)
    circulation = xp.einsum("ip,ip...->p...", xp.asarray(theta_line), electric[1])
    circulation += xp.einsum("ip,ip...->p...", xp.asarray(phi_line), electric[2])
    return flux_rate, circulation


def _ribbon_field_values(field, ribbon):
    """Sample weighted ribbon nodes in bounded, radius-grouped batches.

    Padding has exactly zero area and need not evaluate the field.
    Sorting active nodes by radius lets Green evaluators reuse repeated
    radii within each batch. Restore the original node order before
    integrating; no nonzero weight or physical sample is removed.
    Numerical field values remain on their configured array backend.
    """
    theta, phi, radius = (np.asarray(ribbon[name]).ravel() for name in ("theta", "phi", "r"))
    active = np.flatnonzero(np.any(np.asarray(ribbon["area_weights"]) != 0, axis=(0, 1)))
    active = active[np.argsort(radius[active], kind="stable")]
    if not active.size:
        return get_array_module(ribbon["area_weights"]).zeros((3, radius.size))
    values = []
    for first in range(0, active.size, 256):
        selected = active[first : first + 256]
        points = SphericalGrid(theta=theta[selected], phi=phi[selected])
        values.append(field(points, radius[selected]))
    xp = get_array_module(*values)
    restore = take_linear_map((3, radius.size), active).adjoint()
    return restore(xp.concatenate(values, axis=1))


def surface_electric_curl(electric_field, grid, radii, *, derivative_step):
    """Independently differentiate physical E on each sampling sphere.

    electric_field(grid,radii) returns (r,theta,phi) E in V/m with
    shape (3,Npoints,...). Trailing axes can compare several total
    fields without subtracting a shared defect before checking it.
    Return outward radial curl in T/s, shaped (Npoints,...).
    All stencils stay on their original sphere. The caller keeps
    probes off interfaces and refines this angular step independently.
    Eighth-order centered differences permit a wider angular step
    without losing resolved short scales. This matters when field
    quadrature noise would be amplified by a very small step. No
    field filtering or extrapolation enters the returned derivative.
    Differences and returned samples are an explicit CPU diagnostic.
    """
    theta, phi = np.asarray(grid.theta), np.asarray(grid.phi)
    r = np.broadcast_to(np.asarray(radii), theta.shape)
    h = float(derivative_step)
    if (
        not np.isfinite(h)
        or h <= 0
        or np.any((np.deg2rad(theta) <= 4 * h) | (np.deg2rad(theta) >= np.pi - 4 * h))
        or np.any(~np.isfinite(r) | (r <= 0))
    ):
        raise ValueError("Use positive radii and an angular stencil strictly off the poles.")
    offsets = np.rad2deg(h) * np.array([-4, -3, -2, -1, 1, 2, 3, 4])[:, None]
    shifted_theta = np.concatenate((theta + offsets, np.broadcast_to(theta, (8, grid.size))))
    shifted_phi = np.concatenate((np.broadcast_to(phi, (8, grid.size)), phi + offsets))
    samples = SphericalGrid(theta=shifted_theta, phi=shifted_phi)
    values = np.asarray(electric_field(samples, np.broadcast_to(r, shifted_theta.shape).ravel()))
    trailing = (1,) * (values.ndim - 2)
    E = values.reshape((3, 16, grid.size) + values.shape[2:])
    numerator = np.sin(np.deg2rad(shifted_theta[:8])).reshape((8, grid.size) + trailing) * E[2, :8]
    numerator -= E[1, 8:]
    denominator = (840 * h * r * np.sin(np.deg2rad(theta))).reshape((grid.size,) + trailing)
    return (
        np.einsum("q,qp...->p...", [3, -32, 168, -672, 672, -168, 32, -3], numerator) / denominator
    )


def dipole_mapped_electric_field(
    magnetic_rate,
    sheet_electric,
    grid,
    radii,
    *,
    inner_radius,
    outer_radius,
    dipole_moment,
    quadrature_order,
    radial_breaks=None,
    theta_breaks=None,
):
    """Reconstruct ideal E from the sheet and full magnetic ribbon rate.

    Closed lines start at their northern footpoint; caps start in their
    own hemisphere. Callbacks use spherical components and preserve
    trailing batch axes. Equally valid for delta B and integral(E dt),
    by linearity. This enforces the along-line induction equations, not
    the independent seed Faraday or other endpoint boundary condition.
    """
    a, R, M = inner_radius, outer_radius, dipole_moment
    flux = a / np.asarray(radii) * np.sin(np.deg2rad(grid.theta)) ** 2
    start = np.rad2deg(np.arcsin(np.sqrt(flux)))
    start = np.where((flux < a / R) & (grid.theta > 90), 180 - start, start)
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        grid.phi,
        start,
        grid.theta,
        dipole_moment=M,
        quadrature_order=quadrature_order,
        radial_breaks=radial_breaks,
        theta_breaks=theta_breaks,
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    seed = sheet_electric(SphericalGrid(theta=start, phi=grid.phi))
    return transport(seed) + induction(_ribbon_field_values(magnetic_rate, ribbon))


def dipole_faraday_residuals(
    magnetic_rate,
    sheet_electric,
    grid,
    radii,
    *,
    inner_radius,
    outer_radius,
    dipole_moment,
    quadrature_order,
    derivative_step,
    radial_breaks=None,
    theta_breaks=None,
    seed_normal_rate=None,
):
    """Differentiate the ribbon-reconstructed interior electric field.

    magnetic_rate(grid,radii) returns full spherical B_dot in T/s,
    shaped (3,Npoints,...). Trailing field/history axes are retained
    in both samples and relative errors, never combined into one norm.
    sheet_electric(grid) returns full ideal sheet E in V/m, including
    its radial component. Closed lines start at the northern footpoint;
    cap lines start in their own hemisphere. Reconstruct E using the
    full magnetic rate, then independently differentiate in r,theta,phi.
    The caller must keep probes and derivative offsets off the axes,
    separating sheets and radial boundaries. Refine quadrature and
    derivative step independently, at fixed physical probes.

    For a solenoidal rate, the ribbon equations imply
    B_dot+curl(E)=lambda*B0, with lambda constant along each line and
    lambda=(B_dot_r+curl_S(E_sheet))/B0r at the starting sphere.
    Return both the actual Faraday residual and disagreement with this
    transported boundary residual. The latter can be tiny while the
    former is not: reconstruction must not hide an incompatible seed.
    This check does not impose or change either boundary law.

    Callback arithmetic may use either backend; diagnostic differences,
    norms and output arrays are explicitly on the CPU.

    An optional seed_normal_rate(grid) supplies the actual inner-sphere
    radial trace when the volume quadrature is not a stable boundary
    evaluator. It must represent the SAME magnetic field. For example,
    a zero-normal current reconstruction contributes exactly zero there.
    This callback affects only the seed defect and its transported
    prediction, never reconstructed E or the measured volume residual.
    Volume-to-boundary convergence remains a separate check.
    """
    a, R, M = inner_radius, outer_radius, dipole_moment
    if not 0 < a < R < np.inf:
        raise ValueError("Use increasing positive gap radii.")
    r = np.broadcast_to(np.asarray(radii, dtype=float), (grid.size,))
    h = float(derivative_step)
    if np.any((r * (1 - 2 * h) <= a) | (r * (1 + 2 * h) >= R)):
        raise ValueError("Interior derivative probes must remain strictly inside the gap.")

    def electric(points, radius):
        return dipole_mapped_electric_field(
            magnetic_rate,
            sheet_electric,
            points,
            radius,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            quadrature_order=quadrature_order,
            radial_breaks=radial_breaks,
            theta_breaks=theta_breaks,
        )

    E = np.asarray(electric(grid, r))
    curl, _ = spherical_vector_derivatives(electric, grid, r, derivative_step=h)
    rate = np.asarray(magnetic_rate(grid, r))
    magnetic_curl, divergence = spherical_vector_derivatives(
        magnetic_rate, grid, r, derivative_step=h
    )
    flux = a / r * np.sin(np.deg2rad(grid.theta)) ** 2
    start = np.rad2deg(np.arcsin(np.sqrt(flux)))
    start = np.where((flux < a / R) & (grid.theta > 90), 180 - start, start)
    seeds = SphericalGrid(theta=start, phi=grid.phi)
    seed_curl = surface_electric_curl(
        lambda points, radius: sheet_electric(points), seeds, a, derivative_step=h
    )
    seed_rate = (
        np.asarray(magnetic_rate(seeds, a))[0]
        if seed_normal_rate is None
        else np.asarray(seed_normal_rate(seeds))
    )
    seed_residual = seed_rate + seed_curl
    angle = np.deg2rad(grid.theta)
    direction = np.stack((2 * np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    B0 = M / r**3 * direction
    trailing = (1,) * (rate.ndim - 2)
    B0 = B0.reshape(B0.shape + trailing)
    seed_Br = (2 * M / a**3 * np.cos(np.deg2rad(start))).reshape((grid.size,) + trailing)
    predicted = B0 * seed_residual / seed_Br
    residual = rate + curl
    unit = (np.sign(M) * direction / np.linalg.norm(direction, axis=0)).reshape(
        direction.shape + trailing
    )
    perpendicular = np.cross(residual, unit, axis=0)
    scale = np.linalg.norm(rate, axis=(0, 1))

    def relative(error, denominator=scale):
        # Exactly zero rates have no relative error; do not introduce
        # a floor or let another history supply their denominator.
        error, denominator = np.broadcast_arrays(error, denominator)
        ratio = np.empty(error.shape, dtype=object)
        nonzero = denominator != 0
        ratio[nonzero] = error[nonzero] / denominator[nonzero]
        ratio[~nonzero] = None
        return ratio.tolist()

    return {
        "theta_deg": np.asarray(grid.theta),
        "phi_deg": np.asarray(grid.phi),
        "radii_m": r,
        "seed_theta_deg": start,
        "derivative_step": h,
        "ribbon_order_per_interval": quadrature_order,
        "magnetic_rate_T_per_s": rate,
        "electric_field_V_m": E,
        "parallel_electric_V_m": np.sum(E * unit, axis=0),
        "curl_E_T_per_s": curl,
        "curl_B_rate_T_per_s_m": magnetic_curl,
        "div_B_rate_T_per_s_m": divergence,
        "seed_radial_residual_T_per_s": seed_residual,
        "residual_T_per_s": residual,
        "transported_seed_residual_T_per_s": predicted,
        "relative_scale": "magnetic-rate norm on the same probes; None if exactly zero",
        "faraday_relative": relative(np.linalg.norm(residual, axis=(0, 1))),
        "pointwise_faraday_relative": relative(
            np.linalg.norm(residual, axis=0), np.linalg.norm(rate, axis=0)
        ),
        "perpendicular_relative": relative(np.linalg.norm(perpendicular, axis=(0, 1))),
        "propagation_relative": relative(np.linalg.norm(residual - predicted, axis=(0, 1))),
        "divergence_relative_scale": "norm of r*div(B_dot) divided by norm of B_dot",
        "radially_scaled_divergence_relative": relative(
            np.linalg.norm(r.reshape((grid.size,) + trailing) * divergence, axis=0)
        ),
    }


def impedance_ribbon_residuals(
    gap,
    state,
    rate,
    *,
    sheet_electric,
    boundary_electric,
    order=24,
    derivative_step=1e-4,
    trace_order=None,
    theta_breaks=None,
):
    """Independent endpoint induction on nine fixed dipole field lines.

    ``sheet_electric(grid,K)`` receives horizontal sheet current (A/m).
    ``boundary_electric(grid,B)`` receives the upper magnetic field (T).
    Both callbacks return full spherical E in V/m, including its ideal
    radial component. They may include forcing/reference fields and
    spatially varying material properties. Each is evaluated at all
    endpoint angles; only its own boundary's values are then selected.
    Quadrature is split at every radial reconstruction cell boundary.
    Optional theta_breaks (degrees) also resolve angular structure near
    an apex; radial subdivision does not guarantee angular resolution.

    Electric error is relative to the full endpoint field. Covector
    error is relative to the endpoint difference, which can be much
    smaller: nearly electrostatic transport is not evidence that the
    inductive correction is resolved. Keep both and their absolute
    residuals; psi and phi carry different units. Also compare the
    physical-vector residual with the required inductive endpoint
    change E_end - transport(E_start), in V/m. A zero reference scale
    has no relative error; report None without introducing a floor.

    Independently differentiate the physical endpoint E on each sphere
    to measure Br_dot+curl(E)_r. Fourth-order centered differences use
    derivative_step radians; refine this separately from the ribbon.
    Signed arrays use the outward radial direction at BOTH endpoints,
    not the gap's outward normal at its lower boundary. Diagnostics
    serialize to NumPy; magnetic maps still use the configured backend.

    Optional ``trace_order`` performs a direct, latitude-untruncated
    Helmholtz decomposition of boundary E. It attributes the ribbon
    residual to unrepresented normal Faraday and the remaining gap/
    current error. This is a signed diagnostic subtraction ONLY, not
    a change to E, the boundary law, magnetic state or evolution.
    It requires dynamic outer Br and Fourier-limited boundary laws:
    their order must not exceed gap.basis.max_order. Refine its Gaussian
    order independently. The ordinary residuals remain unchanged.
    """
    if not np.isfinite(derivative_step) or derivative_step <= 0:
        raise ValueError("derivative_step must be a finite positive angle in radians.")
    xp = get_array_module(state, rate)
    a, R, M = gap.inner_radius, gap.outer_radius, gap.dipole_moment
    fc = a / R
    basis = gap.basis
    # Fixed off-grid cap (both directions) and closed lines, away from
    # the separating sheet. These probes do not move under refinement.
    flux = np.r_[fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])]
    phi = np.array([17, 133, 243, 47, 183, 303, 43, 157, 277])
    closed = flux > fc
    start = np.arcsin(np.sqrt(flux))
    end = np.where(closed, np.pi - start, np.arcsin(np.sqrt(np.minimum(flux / fc, 1))))
    start[3:6], end[3:6] = np.pi - start[3:6], np.pi - end[3:6]
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        phi,
        np.rad2deg(start),
        np.rad2deg(end),
        dipole_moment=M,
        quadrature_order=order,
        radial_breaks=gap.shell_edges[1:-1],
        theta_breaks=theta_breaks,
    )
    magnetic_rate = _ribbon_field_values(
        lambda points, radius: gap.field_operator(points, radius)(rate), ribbon
    )
    flux_rate = np.asarray(ribbon_flux_operator(ribbon["area_weights"])(magnetic_rate))
    endpoints = SphericalGrid(
        theta=ribbon["endpoint_theta"].ravel(), phi=ribbon["endpoint_phi"].ravel()
    )
    radii = np.stack((np.full(flux.size, a), np.where(closed, a, R)))
    endpoint_field = gap.field_operator(endpoints, radii.ravel())
    B = endpoint_field(state)
    below = basis.surface_gradient_operator(endpoints)(gap.inner_Br_operator(state) / basis.n)
    current = xp.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
    sheet_E = sheet_electric(endpoints, current)
    upper_E = boundary_electric(endpoints, B)
    E = np.asarray(xp.where(xp.asarray(radii.ravel() == a)[None], sheet_E, upper_E))
    E = E.reshape(3, 2, flux.size).transpose(1, 0, 2)
    covectors = np.einsum("elcp,ecp->elp", ribbon["endpoint_tangents"], E)
    difference = covectors[0] - covectors[1]
    transport, induction = ribbon_electric_field_operators(ribbon)
    transported_E = np.asarray(transport(xp.asarray(E[0])))
    inductive_change = np.asarray(induction(magnetic_rate))
    required_change = E[1] - transported_E
    endpoint_E = transported_E + inductive_change
    electric_residual = inductive_change - required_change

    # Differentiate the actual boundary laws, not their SH projection:
    # r*sin(theta)*curl(E)_r=d_theta(sin(theta)*E_phi)-d_phi(E_theta).
    # All offsets stay on the same physical sphere as their endpoint.
    def endpoint_electric(points, radius):
        B = gap.field_operator(points, radius)(state)
        below = basis.surface_gradient_operator(points)(gap.inner_Br_operator(state) / basis.n)
        K = xp.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
        return xp.where(
            xp.asarray(radius == a)[None], sheet_electric(points, K), boundary_electric(points, B)
        )

    radial_curl = surface_electric_curl(
        endpoint_electric, endpoints, radii.ravel(), derivative_step=derivative_step
    )
    radial_rate = np.asarray(endpoint_field(rate)[0]).reshape(2, flux.size)
    radial_curl = radial_curl.reshape(2, flux.size)
    radial_residual = radial_rate + radial_curl
    boundary_faraday = {
        "derivative_step_radians": derivative_step,
        "endpoint_order": ["start", "end"],
        "radial_direction": "outward from Earth's center at both endpoints",
        "relative_scale": "curl(E)_r RMS on the same endpoints; None for exactly zero curl",
        "radial_rate_T_per_s": radial_rate.tolist(),
        "radial_curl_E_T_per_s": radial_curl.tolist(),
        "radial_residual_T_per_s": radial_residual.tolist(),
    }
    results = {
        "ribbon_order_per_interval": order,
        "ribbon_theta_breaks_deg": None
        if theta_breaks is None
        else np.asarray(theta_breaks).tolist(),
        "flux_labels": flux.tolist(),
        "longitudes_deg": phi.tolist(),
        "covector_order": ["psi", "phi"],
        "covector_units": ["s^-1", "V"],
        "normalization": {
            "electric_relative_rms": "full electric field at the end of each ribbon",
            "covector_relative_rms": "start-minus-end covector difference, not the full field",
            "inductive_relative_rms": "required physical E_end minus ideal transport(E_start), not the full endpoint field; None for exactly zero change",
        },
        "ribbon_flux_rate": flux_rate.tolist(),
        "endpoint_covector_difference": difference.tolist(),
        "endpoint_E_V_m": E.tolist(),
        "transported_endpoint_E_V_m": transported_E.tolist(),
        "required_inductive_change_V_m": required_change.tolist(),
        "reconstructed_inductive_change_V_m": inductive_change.tolist(),
        "reconstructed_endpoint_E_V_m": endpoint_E.tolist(),
        "boundary_faraday": boundary_faraday,
    }
    for name, selected in (("caps", ~closed), ("closed", closed)):
        count = np.sqrt(selected.sum())
        covector_error = np.linalg.norm((flux_rate - difference)[:, selected], axis=1)
        covector_scale = np.linalg.norm(difference[:, selected], axis=1)
        electric_error = np.linalg.norm(electric_residual[:, selected])
        electric_scale = np.linalg.norm(E[1][:, selected])
        required_norm = np.linalg.norm(required_change[:, selected])
        reconstructed_norm = np.linalg.norm(inductive_change[:, selected])
        faraday_error = np.linalg.norm(radial_residual[:, selected], axis=1)
        faraday_scale = np.linalg.norm(radial_curl[:, selected], axis=1)
        boundary_faraday[name] = {
            "residual_rms_T_per_s": (faraday_error / count).tolist(),
            "curl_rms_T_per_s": (faraday_scale / count).tolist(),
            "rate_rms_T_per_s": (
                np.linalg.norm(radial_rate[:, selected], axis=1) / count
            ).tolist(),
            "relative_rms": [
                float(error / scale) if scale else None
                for error, scale in zip(faraday_error, faraday_scale, strict=True)
            ],
        }
        results[name] = {
            # psi and phi have different units: never combine them.
            "covector_residual_rms": (covector_error / count).tolist(),
            "covector_relative_rms": [
                float(error / scale) if scale else None
                for error, scale in zip(covector_error, covector_scale, strict=True)
            ],
            "electric_relative_rms": float(electric_error / electric_scale)
            if electric_scale
            else None,
            "electric_residual_rms_V_m": float(electric_error / count),
            "endpoint_electric_rms_V_m": float(electric_scale / count),
            "required_inductive_change_rms_V_m": float(required_norm / count),
            "reconstructed_inductive_change_rms_V_m": float(reconstructed_norm / count),
            "inductive_relative_rms": float(electric_error / required_norm)
            if required_norm
            else None,
        }
    if trace_order is not None:
        if gap.outer_Br_operator is None:
            raise ValueError("Normal-trace attribution requires dynamic outer Br.")
        delta = np.zeros((3, endpoints.size))
        for radius, normal_rate in (
            (a, gap.inner_Br_operator(rate)),
            (R, gap.outer_Br_operator(rate)),
        ):
            selected = radii.ravel() == radius
            probes = SphericalGrid(theta=endpoints.theta[selected], phi=endpoints.phi[selected])

            def electric_trace(points, radius=radius):
                # Apply state maps in bounded batches; do not retain a
                # full quadrature-by-state array for this one-off check.
                values = []
                for start in range(0, points.size, 512):
                    part = SphericalGrid(
                        theta=points.theta[start : start + 512],
                        phi=points.phi[start : start + 512],
                    )
                    B = gap.field_operator(part, radius)(state)
                    if radius == a:
                        below = basis.surface_gradient_operator(part, persist=False)(
                            gap.inner_Br_operator(state) / basis.n
                        )
                        K = xp.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
                        values.append(np.asarray(sheet_electric(part, K))[1:])
                    else:
                        values.append(np.asarray(boundary_electric(part, B))[1:])
                return np.concatenate(values, axis=1)

            c = np.sqrt(1 - a / R)
            physical_df = divergence_free_electric_trace(
                electric_trace,
                probes,
                max_order=basis.max_order,
                quadrature_order=trace_order,
                cosine_breaks=[-c, 0, c] if radius == a else [0],
            )
            # curl_S(rotgrad_Omega(Y))=-n(n+1)*Y/r. Thus normal
            # Faraday fixes exactly this DF part of the tangential E.
            faraday_df = basis.rhat_cross_gradient_operator(probes, persist=False)(
                radius * normal_rate / (basis.n * (basis.n + 1))
            )
            delta[1:, selected] = physical_df - np.asarray(faraday_df)
        delta[0] = -0.5 * np.tan(np.deg2rad(endpoints.theta)) * delta[1]
        delta = delta.reshape(3, 2, flux.size).transpose(1, 0, 2)
        start_contribution = np.asarray(transport(xp.asarray(delta[0])))
        end_contribution = -delta[1]
        contribution = start_contribution + end_contribution
        remainder = electric_residual - contribution
        attribution = {
            "quadrature_order": trace_order,
            "meaning": "diagnostic decomposition only; original E and ribbon residual are unchanged",
            "endpoint_meaning": "start is ionospheric; end is upper boundary on caps and conjugate ionosphere on closed lines; contributions are signed in the end-point frame",
            "transported_start_contribution_V_m": start_contribution.tolist(),
            "negative_end_contribution_V_m": end_contribution.tolist(),
            "normal_trace_contribution_V_m": contribution.tolist(),
            "remaining_gap_residual_V_m": remainder.tolist(),
        }
        for name, selected in (("caps", ~closed), ("closed", closed)):
            count = np.sqrt(np.sum(selected))
            attribution[name] = {
                "transported_start_rms_V_m": float(
                    np.linalg.norm(start_contribution[:, selected]) / count
                ),
                "end_rms_V_m": float(np.linalg.norm(end_contribution[:, selected]) / count),
                "normal_trace_rms_V_m": float(np.linalg.norm(contribution[:, selected]) / count),
                "remaining_gap_rms_V_m": float(np.linalg.norm(remainder[:, selected]) / count),
                "normal_trace_component_rms_V_m": (
                    np.linalg.norm(contribution[:, selected], axis=1) / count
                ).tolist(),
                "remaining_gap_component_rms_V_m": (
                    np.linalg.norm(remainder[:, selected], axis=1) / count
                ).tolist(),
            }
        results["normal_trace_attribution"] = attribution
    return results


def main():
    """Print the independent refinement diagnostics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolution",
        action="append",
        default=[],
        help="Magnetic degree,current polynomial degree,radial cells; repeat to compare.",
    )
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--ribbon-order", type=int, default=6)
    parser.add_argument("--polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--no-junction", action="store_true")
    args = parser.parse_args()
    for setting in args.resolution or ["8,2,16", "16,4,32", "24,6,48"]:
        print(
            json.dumps(
                check_nonaxisymmetric_impedance(
                    *map(int, setting.split(",")),
                    order=args.order,
                    ribbon_order=args.ribbon_order,
                    polarity=args.polarity,
                    junction=not args.no_junction,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
