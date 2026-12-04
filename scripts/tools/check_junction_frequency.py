"""Settled Hall-coupled dipole response, without a startup transient.

Solve (i*omega*H-W)x=f with regional potentials, continuous currents
and the same independent absorber as the native pilot. A prescribed m=1
electric drive replaces native data; neither the load nor initial state
changes. This is a CPU diagnostic, not a new Simulation boundary model.

The footprint check integrates E and magnetic vector potential around
spherical rectangles. The latter comes from the actual regional
Newton layer, not a truncated harmonic Br or the evolution matrix.
Both Fourier phases, all current sheets and both normal fields remain.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_impedance import (
    _ribbon_field_values,
    dipole_faraday_residuals,
    surface_electric_curl,
)
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    continuous_current_energy,
    continuous_poloidal_coefficients,
    dipole_current_log_coefficients,
    poloidal_field_interpolator,
    potential_trace_operators,
    spherical_vector_derivatives,
)
from scripts.tools.check_grazing_current import (
    grazing_current_field_operator,
    grazing_volume_current_operator,
)
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    prepare_regional_potential_field,
    regional_newton_trace,
    regional_potential_traces,
    regional_sheet_energy,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def harmonic_response(metric, work, forcing, frequencies):
    """Solve H*x_dot=W*x+f*exp(i*omega*t) in energy coordinates.

    Frequencies are positive angular frequencies in rad/s. H is the
    physical positive magnetic metric, not adjustable mass or damping.
    No inverse, pseudoinverse, eigenmode truncation or startup is used.
    Return complex amplitudes (coordinate,frequency). This SciPy solve
    is an explicit CPU boundary; the real spatial maps can act on its
    real and imaginary parts when an evaluator requires real input.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    if frequencies.ndim != 1 or np.any(~np.isfinite(frequencies) | (frequencies <= 0)):
        raise ValueError("Use positive finite angular frequencies in rad/s.")
    L = cholesky(np.asarray(metric), lower=True)
    left = solve_triangular(L, np.asarray(work), lower=True)
    A = solve_triangular(L, left.T, lower=True).T
    f = solve_triangular(L, np.asarray(forcing), lower=True)
    z = np.column_stack([solve(1j * w * np.eye(len(f)) - A, f) for w in frequencies])
    return solve_triangular(L.T, z, lower=False)


def spherical_loop(theta, phi, half_width, radius, *, order, interfaces=()):
    """Integrate an outward-oriented rectangle; all angles in radians.

    Split north/south-going edges at every interface, without sampling
    the interface or displacing it. Return points and vector arc-length
    weights (r,theta,phi), in metres. The same contour can integrate E
    in V/m or A in T*m; its circulation has units V or Wb respectively.
    """
    dt, dp = np.broadcast_to(half_width, (2,))
    if not (0 < dt < theta < np.pi - dt and 0 < dp < np.pi and radius > 0):
        raise ValueError("Use positive radii and rectangles strictly between the poles.")
    nodes, weights = roots_legendre(order)
    angles, arcs = [], []
    for t, sign in ((theta - dt, -1), (theta + dt, 1)):
        angles.append(np.stack((np.full(order, t), phi + dp * nodes)))
        arcs.append(
            np.stack((np.zeros(order), np.zeros(order), sign * radius * np.sin(t) * dp * weights))
        )
    cuts = [theta - dt, *sorted(t for t in interfaces if theta - dt < t < theta + dt), theta + dt]
    for p, sign in ((phi - dp, 1), (phi + dp, -1)):
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            t = (hi + lo + (hi - lo) * nodes) / 2
            angles.append(np.stack((t, np.full(order, p))))
            arcs.append(
                np.stack(
                    (np.zeros(order), sign * radius * (hi - lo) / 2 * weights, np.zeros(order))
                )
            )
    t, p = np.concatenate(angles, axis=1)
    return SphericalGrid(theta=np.rad2deg(t), phi=np.rad2deg(p)), np.concatenate(arcs, axis=1)


def junction_boundary_field(currents, *, field_degree, order):
    """Prepare Green boundary fields separately from volume energy."""
    basis = SHBasis(field_degree, currents.max_order)

    def source(radii):
        return currents.projection_operator(
            basis, radii, component="divergence_free", quadrature_order=order
        ).to_array()

    boundary = boundary_poloidal_coefficients(
        basis,
        source,
        inner_radius=currents.inner_radius,
        outer_radius=currents.outer_radius,
        quadrature_order=order,
        logarithmic_coefficients=lambda radii: dipole_current_log_coefficients(
            currents, basis, radii
        ),
    )
    return prepare_current_boundary_field(
        currents,
        basis,
        boundary,
        quadrature_order=order,
        grazing_orders=currents.orders,
        singularities=True,
    )


def junction_current_geometry(*, current_degree, field_degree, order, panels):
    """Prepare the continuous-current field and its magnetic Gram.

    Fixed physical benchmark: a=6500 km, R=2a, positive centered dipole.
    Quadrature panels are not radial state cells. Evaluate the boundary
    with direct Green integrals and analytic singular tails. Tabulate
    the volume field independently for the energy quadrature.
    """
    a, R, M = 6.5e6, 13e6, 8e15
    currents = DipoleCurrentBasis(
        current_degree, 1, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    basis = SHBasis(field_degree, 1)

    def source(radii):
        return currents.projection_operator(
            basis, radii, component="divergence_free", quadrature_order=order
        ).to_array()

    def logarithm(radii):
        return dipole_current_log_coefficients(currents, basis, radii)

    options = dict(
        inner_radius=a, outer_radius=R, quadrature_order=order, logarithmic_coefficients=logarithm
    )
    radii = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, panels + 1))) / 2
    br, bt = continuous_poloidal_coefficients(basis, source, radii, **options)
    poloidal = poloidal_field_interpolator(basis, radii, br, bt)
    field = junction_boundary_field(currents, field_degree=field_degree, order=order)
    H = continuous_current_energy(
        currents,
        basis,
        poloidal,
        radii,
        source_order=order,
        angular_order=order,
        radial_order=6,
        grazing_orders=currents.orders,
    )

    def volume(grid, radius, coefficients):
        """Contract the same volume, paired and half-sheet fields."""
        radius = np.broadcast_to(radius, (grid.size,))
        k, nj = currents.coefficient_count, len(currents.orders)
        br, bt = poloidal(radius)
        B = np.concatenate(
            (
                np.einsum(
                    "pn,pnk,kw->pw",
                    basis.scalar_evaluation_array(grid, persist=False),
                    br,
                    coefficients[:k],
                )[None],
                np.einsum(
                    "cpn,pnk,kw->cpw",
                    basis.surface_gradient_array(grid, persist=False),
                    bt,
                    coefficients[:k],
                ),
            )
        )
        B += currents.toroidal_field_operator(grid, radius, quadrature_order=order)(
            coefficients[:k]
        )
        B += junction_current_field_operator(
            basis,
            currents.orders,
            grid,
            radius,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=order,
        )(coefficients[k : k + nj])
        B += grazing_current_field_operator(
            basis,
            currents.orders,
            grid,
            radius,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=order,
        )(coefficients[k + nj :])
        return B

    return currents, field, np.asarray(H), volume, radii


def assemble_junction(
    currents,
    current_field,
    current_energy,
    *,
    degree,
    continuation,
    outer_degree,
    order,
    etaP=0.1,
    etaH=0.06,
):
    """Assemble energy, sheet work, upper work and one fixed drive.

    u is the lower magnetic-potential jump/a, v is upper potential/R.
    K=-rhat cross grad(u)/mu0+K_current;
    g=+rhat cross grad(v)/mu0+g_current.
    H*x_dot=-(K^T R_I K+G^T Z G)x-G^T d, with physical area weights.
    No electric-continuity constraint is imposed on the coordinates.
    """
    a, R = currents.inner_radius, currents.outer_radius
    basis = SHBasis(continuation, 1)
    Pu, grad_u, _, jumps, _ = regional_potential_traces(
        basis,
        degree,
        inner_radius=a,
        outer_radius=R,
        cap_degree=degree,
        energy_degree=continuation,
        quadrature_order=order,
    )
    Pv, grad_v, outer_tail = equatorial_potential_traces(
        basis, outer_degree, outer_radius=R, energy_degree=4 * continuation
    )
    nu, nc, nv = Pu.shape[1], current_energy.shape[0], Pv.shape[1]
    n = basis.n
    norms = 4 * np.pi / (2 * n + 1)
    H = np.zeros((nu + nc + nv, nu + nc + nv))
    H[:nu, :nu] = regional_sheet_energy(
        grad_u,
        degree,
        1,
        inner_radius=a,
        outer_radius=R,
        cap_degree=degree,
        quadrature_order=order,
    )
    H[:nu, :nu] += Pu.T @ (
        (a**3 / MU0 * n**2 / (2 * n + 1) * (a / R) ** (2 * n + 1) * norms)[:, None] * Pu
    )
    H[:nu, -nv:] = Pu.T @ ((-(a**3) / MU0 * n * (a / R) ** (n - 1) * norms)[:, None] * Pv)
    H[-nv:, :nu] = H[:nu, -nv:].T
    H[-nv:, -nv:] = Pv.T @ ((R**3 / MU0 * n * norms)[:, None] * Pv) + outer_tail
    H[nu : nu + nc, nu : nu + nc] = current_energy
    speed, amplitude = 1e6, 1e-3

    def fields(grid):
        """Evaluate currents and both electric boundary laws."""
        theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
        s, c = np.sin(theta), np.cos(theta)
        direction = np.stack((2 * c, s, np.zeros_like(c))) / np.sqrt(1 + 3 * c**2)
        gu, gv = grad_u(grid), grad_v(grid)
        bi, bm = current_field(grid, a).to_array(), current_field(grid, R).to_array()
        K = (
            np.concatenate(
                (
                    np.stack((gu[1], -gu[0])),
                    np.stack((-bi[2], bi[1])),
                    np.zeros((2, grid.size, nv)),
                ),
                axis=-1,
            )
            / MU0
        )
        G = (
            np.concatenate(
                (
                    np.zeros((3, grid.size, nu)),
                    np.stack((np.zeros_like(bm[0]), bm[2], -bm[1])),
                    np.concatenate((np.zeros((1, grid.size, nv)), np.stack((-gv[1], gv[0])))),
                ),
                axis=-1,
            )
            / MU0
        )
        electric = np.einsum(
            "cdp,dpn->cpn", perpendicular_resistance_tensor(etaP, etaH, direction)[:, 1:], K
        )
        B0 = currents.dipole_moment / R**3 * np.stack((2 * c, s, np.zeros_like(c)))
        Z = alfven_impedance_operator(
            B0,
            np.sum(B0**2, axis=0) / (MU0 * speed**2),
            np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
        )
        # Smooth m=1 ideal vector; E_theta vanishes at grazing.
        # E_r=-sin(theta)*E_theta/(2*cos(theta)).
        drive = amplitude * np.stack(
            (-0.5 * s * c * np.cos(phi), c**2 * np.cos(phi), -c * np.sin(phi))
        )
        return K, G, electric, Z(G), drive

    grid = dipole_boundary_grid(currents, order, 5)
    WI, WM, f = np.zeros_like(H), np.zeros_like(H), np.zeros(len(H))
    # Bound workspace without reducing quadrature or materializing
    # every boundary map at every point simultaneously.
    for first in range(0, grid.size, 256):
        part = slice(first, first + 256)
        points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
        K, G, EI, ZG, drive = fields(points)
        weights = grid.area_weights[part]
        WI -= np.einsum("cpi,cpj,p->ij", K, EI[1:], a**2 * weights, optimize=True)
        WM -= np.einsum("cpi,cpj,p->ij", G, ZG, R**2 * weights, optimize=True)
        f -= np.einsum("cpi,cp,p->i", G, drive, R**2 * weights, optimize=True)
    return dict(
        H=H,
        W=WI + WM,
        WI=WI,
        WM=WM,
        f=f,
        Pu=np.asarray(Pu),
        Pv=np.asarray(Pv),
        basis=basis,
        fields=fields,
        jumps=np.asarray(jumps),
        degree=degree,
        etaP=etaP,
        etaH=etaH,
    )


def audit_junction(
    problem, currents, state, frequencies, *, loop_order, newton_tolerance, upper_only=False
):
    """Check complex Faraday phasors, including their relative phase.

    The free lower field is evaluated by the regional Newton layer.
    Only its smooth finite-gap images use the harmonic continuation.
    Flux through a loop is calculated as integral A.dl independently
    of E, H, W and f. Keep signed real/imaginary terms, not just norms.
    """
    a, R = currents.inner_radius, currents.outer_radius
    Pu, Pv, basis = (problem[k] for k in ("Pu", "Pv", "basis"))
    nu, nv = Pu.shape[1], Pv.shape[1]
    u, v = state[:nu], state[-nv:]
    n = basis.n
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    q = np.asarray(normal(np.stack((Pu @ u, Pv @ v))))
    image = (n**2 / (2 * n + 1) * (a / R) ** (2 * n + 1))[:, None] * (Pu @ u)
    image -= (n * (a / R) ** (n - 1))[:, None] * (Pv @ v)
    tc = np.arcsin(np.sqrt(a / R))
    rows = []
    widths = [4.0, 1.0, 0.25]
    for surface, center in (("north", tc), ("south", np.pi - tc), ("upper", np.pi / 2)):
        if upper_only and surface != "upper":
            continue
        radius = R if surface == "upper" else a
        for width in widths:
            grid, dl = spherical_loop(
                center,
                np.deg2rad(37),
                np.deg2rad([width, 12]),
                radius,
                order=loop_order,
                interfaces=[center],
            )
            K, G, EI, ZG, drive = problem["fields"](grid)
            E = np.einsum("cpn,nw->cpw", ZG if surface == "upper" else EI, state)
            if surface == "upper":
                E += drive[:, :, None]
            circulation = np.einsum("cp,cpw->w", dl, E)
            coefficients = q[1] if surface == "upper" else image
            gradient = basis.surface_gradient_array(grid, persist=False) @ (
                coefficients / (n * (n + 1))[:, None]
            )
            A = radius * np.stack((np.zeros_like(gradient[0]), gradient[1], -gradient[0]))
            newton_error = 0.0
            if surface != "upper":
                # Batch real/imaginary parts for the real integrator.
                value, estimate = regional_newton_trace(
                    np.stack((u.real, u.imag), axis=-1),
                    grid,
                    problem["degree"],
                    1,
                    inner_radius=a,
                    outer_radius=R,
                    cap_degree=problem["degree"],
                    relative_tolerance=newton_tolerance,
                    quantity="vector_potential",
                )
                A[1:] += a * (value[..., 0] + 1j * value[..., 1])
                newton_error = float(
                    a * np.sum(np.linalg.norm(dl[1:], axis=0) * np.sum(estimate, axis=1))
                )
            flux = np.einsum("cp,cpw->w", dl, A)
            flux_rate = 1j * frequencies * flux
            # Ampere circulation gives outward integrated FAC, including
            # any separating sheet. Potential gradients add no curl.
            tangential_B_over_mu0 = (
                np.stack((-G[2], G[1])) if surface == "upper" else np.stack((K[1], -K[0]))
            )
            fac = np.einsum("cp,cpn,nw->w", dl[1:], tangential_B_over_mu0, state)
            rows.append(
                dict(
                    surface=surface,
                    theta_half_width_deg=width,
                    phi_half_width_deg=12,
                    phi_center_deg=37,
                    flux_Wb=complex_values(flux),
                    flux_rate_V=complex_values(flux_rate),
                    circulation_V=complex_values(circulation),
                    residual_V=complex_values(flux_rate + circulation),
                    integrated_FAC_A=complex_values(fac),
                    term_scale_V=(abs(flux_rate) + abs(circulation)).tolist(),
                    newton_flux_error_estimate_Wb=newton_error,
                )
            )

    # Exact increasing-theta traces; no narrowing-offset fit.
    current = state[nu:-nv]
    k, nj = currents.coefficient_count, currents.orders.size
    bjump = (np.array([1, -1])[:, None, None] * current[k : k + nj] - current[k + nj :]) / np.sqrt(
        a / R
    )
    mu = np.sqrt(1 - a / R) * np.array([1, -1])
    hr = 2 * mu / np.sqrt(1 + 3 * mu**2)
    ujump = np.einsum("hpn,nw->hpw", problem["jumps"], u)
    jump = (problem["etaH"] * hr[:, None, None] * bjump - problem["etaP"] * ujump) / MU0
    # Phasor-average powers require complex conjugation.
    power = {
        name: (-0.5 * np.einsum("iw,ij,jw->w", state.conj(), problem[name], state).real).tolist()
        for name in ("WI", "WM")
    }
    incoming = -0.5 * np.einsum("iw,i->w", state.conj(), problem["f"]).real
    equation = (
        1j * frequencies * (problem["H"] @ state) - problem["W"] @ state - problem["f"][:, None]
    )
    return dict(
        loops=rows,
        jump_fourier_V_m=complex_values(jump),
        jump_phase_order=currents.orders.tolist(),
        average_sheet_power_W=power["WI"],
        average_upper_load_power_W=power["WM"],
        average_drive_power_W=incoming.tolist(),
        average_work_residual_W=(np.asarray(power["WI"]) + power["WM"] + incoming).tolist(),
        algebraic_relative_residual=(
            np.linalg.norm(equation, axis=0)
            / (
                np.linalg.norm(problem["f"])
                + np.linalg.norm(problem["W"] @ state, axis=0)
                + np.linalg.norm(1j * frequencies * (problem["H"] @ state), axis=0)
            )
        ).tolist(),
    )


def complex_values(values):
    """Keep signed phasor parts in the JSON audit record."""
    values = np.asarray(values)
    return dict(real=values.real.tolist(), imag=values.imag.tolist())


def audit_gap(
    problem,
    currents,
    volume_current,
    radial_edges,
    state,
    frequencies,
    *,
    order,
    newton_tolerance,
    interior=False,
):
    """Check full ribbon induction and local magnetic constraints.

    Three fixed lines: northern cap, southern cap and conjugate pair.
    The lower potential uses its direct Newton field; only the smooth
    image and upper continuation use SH. No endpoint residual is fitted
    away. This does not prove consistency at every volume point.
    """
    a, R, M = currents.inner_radius, currents.outer_radius, currents.dipole_moment
    Pu, Pv, basis = (problem[k] for k in ("Pu", "Pv", "basis"))
    nu, nv, n = Pu.shape[1], Pv.shape[1], basis.n
    u, current, v = state[:nu], state[nu:-nv], state[-nv:]
    free = prepare_regional_potential_field(
        np.stack((u.real, u.imag), axis=-1),
        problem["degree"],
        1,
        inner_radius=a,
        outer_radius=R,
        relative_tolerance=newton_tolerance,
    )
    image = (n / (2 * n + 1) * (a / R) ** (n + 2))[:, None] * (Pu @ u) - Pv @ v
    max_error = np.zeros(len(frequencies))

    def magnetic(grid, radius):
        """Full complex B, using the actual lower potential layer."""
        r = np.broadcast_to(radius, (grid.size,))
        B, error = free(grid, r)
        max_error[:] = np.maximum(
            max_error, np.linalg.norm(error.sum(axis=1), axis=-1).max(axis=0)
        )
        B = B[..., 0] + 1j * B[..., 1]
        radial = (r[:, None] / R) ** (n - 1)
        B[0] += np.einsum(
            "pn,pn,nw->pw", basis.scalar_evaluation_array(grid, persist=False) * n, radial, image
        )
        B[1:] += np.einsum(
            "cpn,pn,nw->cpw", basis.surface_gradient_array(grid, persist=False), radial, image
        )
        B += volume_current(grid, r, current)
        return B

    def boundary(grid, radius):
        _, _, EI, ZG, drive = problem["fields"](grid)
        inner = np.einsum("cpn,nw->cpw", EI, state)
        upper = np.einsum("cpn,nw->cpw", ZG, state) + drive[..., None]
        upper[0] = -0.5 * np.tan(np.deg2rad(grid.theta))[:, None] * upper[1]
        return np.where((np.asarray(radius) == a)[None, :, None], inner, upper)

    fc = a / R
    flux, phi = np.array([0.88 * fc, 0.88 * fc, fc + 0.12 * (1 - fc)]), np.array([17, 133, 243])
    start = np.rad2deg(np.arcsin(np.sqrt(flux)))
    end = np.r_[np.rad2deg(np.arcsin(np.sqrt(flux[:2] / fc))), 180 - start[2]]
    start[1], end[1] = 180 - start[1], 180 - end[1]
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        phi,
        start,
        end,
        dipole_moment=M,
        quadrature_order=order,
        radial_breaks=radial_edges[1:-1],
        theta_breaks=np.linspace(0, 180, 25)[1:-1],
    )
    points = SphericalGrid(theta=np.r_[start, end], phi=np.tile(phi, 2))
    radii = np.r_[np.full(3, a), R, R, a]
    E = boundary(points, radii).reshape(3, 2, 3, -1).swapaxes(0, 1)
    transport, induction = ribbon_electric_field_operators(ribbon)
    rate = _ribbon_field_values(lambda grid, r: magnetic(grid, r) * (1j * frequencies), ribbon)
    mapped = transport(E[0]) + induction(rate)
    normal_rate = magnetic(points, radii)[0] * (1j * frequencies)
    curls = [
        surface_electric_curl(boundary, points, radii, derivative_step=h) for h in (1e-4, 5e-5)
    ]
    probe = SphericalGrid(theta=[35, 75, 145], phi=[17, 133, 243])
    probe_r = np.array([1.3, 1.4, 1.3]) * a
    curl, div = spherical_vector_derivatives(magnetic, probe, probe_r, derivative_step=5e-5)
    theta = np.deg2rad(probe.theta)
    direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros(3)))
    direction /= np.linalg.norm(direction, axis=0)
    perpendicular = np.cross(curl, direction[..., None], axis=0)
    # Check the magnitude as well as the direction of Ampere's law.
    # The paired sheet has no current away from its interface; the
    # terminating half-sheet also carries a regular cap volume current.
    k, nj = currents.coefficient_count, currents.orders.size
    source = MU0 * (
        currents.current_operator(probe, probe_r)(current[:k])
        + grazing_volume_current_operator(
            currents.orders, probe, probe_r, inner_radius=a, outer_radius=R
        )(current[k + nj :])
    )
    B = magnetic(probe, probe_r)
    result = dict(
        ribbon_order=order,
        endpoint_theta_deg=np.stack((start, end)).tolist(),
        phi_deg=phi.tolist(),
        required_electric_V_m=complex_values(E[1]),
        mapped_electric_V_m=complex_values(mapped),
        ribbon_residual_V_m=complex_values(mapped - E[1]),
        ribbon_relative_norm=(
            np.linalg.norm(mapped - E[1], axis=(0, 1)) / np.linalg.norm(E[1], axis=(0, 1))
        ).tolist(),
        normal_rate_T_s=complex_values(normal_rate),
        normal_curl_E_T_s=[complex_values(c) for c in curls],
        normal_faraday_residual_T_s=complex_values(normal_rate + curls[-1]),
        normal_faraday_relative_norm=(
            np.linalg.norm(normal_rate + curls[-1], axis=0)
            / (np.linalg.norm(normal_rate, axis=0) + np.linalg.norm(curls[-1], axis=0))
        ).tolist(),
        normal_curl_step_change_T_s=complex_values(curls[-1] - curls[0]),
        perpendicular_curl_relative=(
            np.linalg.norm(perpendicular, axis=(0, 1)) / np.linalg.norm(curl, axis=(0, 1))
        ).tolist(),
        curl_B_T_m=complex_values(curl),
        curl_source_T_m=complex_values(source),
        curl_source_relative=(
            np.linalg.norm(curl - source, axis=(0, 1)) / np.linalg.norm(source, axis=(0, 1))
        ).tolist(),
        divergence_relative=(
            np.linalg.norm(probe_r[:, None] * div, axis=0) / np.linalg.norm(B, axis=(0, 1))
        ).tolist(),
        max_newton_error_estimate_T=max_error.tolist(),
    )
    if interior:
        result["volume_faraday"] = []
        for step in (1e-4, 5e-5):
            audit = dipole_faraday_residuals(
                lambda points, r: magnetic(points, r) * (1j * frequencies),
                lambda points: boundary(points, np.full(points.size, a)),
                probe,
                probe_r,
                inner_radius=a,
                outer_radius=R,
                dipole_moment=M,
                quadrature_order=order,
                derivative_step=step,
                radial_breaks=radial_edges[1:-1],
                theta_breaks=np.linspace(0, 180, 25)[1:-1],
            )
            result["volume_faraday"].append(
                {
                    key: complex_values(value)
                    if np.iscomplexobj(value)
                    else value.tolist()
                    if isinstance(value, np.ndarray)
                    else value
                    for key, value in audit.items()
                }
            )
    return result


def main():
    """Refine potentials with physical inputs and currents fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument(
        "--frequencies",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0],
        help="Angular frequencies in rad/s; not a physical propagation-time assertion.",
    )
    parser.add_argument("--current-degree", type=int, default=4)
    parser.add_argument("--field-degree", type=int, default=96)
    parser.add_argument("--continuation", type=int, default=192)
    parser.add_argument("--outer-degree", type=int, default=24)
    parser.add_argument("--source-order", type=int, default=48)
    parser.add_argument(
        "--boundary-field-degree",
        type=int,
        help="Refine boundary evaluation with the volume-energy field fixed.",
    )
    parser.add_argument(
        "--boundary-source-order",
        type=int,
        help="Independent Green quadrature for boundary evaluation.",
    )
    parser.add_argument("--panels", type=int, default=16)
    parser.add_argument("--assembly-order", type=int, default=192)
    parser.add_argument("--loop-orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--newton-tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--upper-only",
        action="store_true",
        help="Audit only upper loops when isolating upper-boundary errors; still solve both boundaries.",
    )
    parser.add_argument(
        "--gap-orders",
        type=int,
        nargs="+",
        help="Check gap ribbons at these orders for the finest trial only.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--interior-faraday",
        action="store_true",
        help="Independently differentiate ribbon-reconstructed E in the gap.",
    )
    args = parser.parse_args()
    if (
        min(*args.degrees, args.current_degree) < 0
        or min(
            args.field_degree,
            args.continuation,
            args.outer_degree,
            args.source_order,
            args.panels,
            args.assembly_order,
            *args.loop_orders,
        )
        < 1
        or any(
            value is not None and value < 1
            for value in (args.boundary_field_degree, args.boundary_source_order)
        )
    ):
        parser.error("Use nonnegative trial degrees and positive evaluation orders.")
    started = perf_counter()
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    result = dict(
        settings=settings,
        completed=False,
        model="Fixed dipole, regional magnetic potentials, all paired/half-sheet phases, independent full upper impedance; no exterior transmission or startup.",
        cases=[],
    )
    result["physical_parameters"] = dict(
        inner_radius_m=6.5e6,
        outer_radius_m=13e6,
        dipole_moment_T_m3=8e15,
        pedersen_resistance_ohm=0.1,
        hall_resistance_ohm=0.06,
        alfven_speed_m_s=1e6,
        drive_amplitude_V_m=1e-3,
    )
    result["source_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            Path(__file__),
            *map(
                Path,
                [
                    "scripts/tools/check_current_boundary.py",
                    "scripts/tools/check_gap_reconstruction.py",
                    "scripts/tools/check_regional_traces.py",
                    "scripts/tools/check_grazing_current.py",
                    "scripts/tools/check_gap_impedance.py",
                    "src/pynamit/simulation/electrodynamics/dipole_currents.py",
                    "src/pynamit/simulation/electrodynamics/dipole_junction.py",
                    "src/pynamit/simulation/electrodynamics/alfven.py",
                    "src/pynamit/simulation/electrodynamics/field_line_induction.py",
                    "src/pynamit/simulation/electrodynamics/ionospheric_closure.py",
                ],
            ),
        ]
    }
    with backend_context("numpy"):
        currents, field, Hc, volume, radial_edges = junction_current_geometry(
            current_degree=args.current_degree,
            field_degree=args.field_degree,
            order=args.source_order,
            panels=args.panels,
        )
        print("Current geometry ready", perf_counter() - started, flush=True)
        if args.boundary_field_degree is not None or args.boundary_source_order is not None:
            field = junction_boundary_field(
                currents,
                field_degree=args.boundary_field_degree or args.field_degree,
                order=args.boundary_source_order or args.source_order,
            )
            print("Boundary field refined", perf_counter() - started, flush=True)
        for degree in args.degrees:
            problem = assemble_junction(
                currents,
                field,
                Hc,
                degree=degree,
                continuation=args.continuation,
                outer_degree=args.outer_degree,
                order=args.assembly_order,
            )
            frequencies = np.asarray(args.frequencies)
            state = harmonic_response(problem["H"], problem["W"], problem["f"], frequencies)
            print(
                "Solved degree",
                degree,
                "coordinates",
                len(state),
                "seconds",
                perf_counter() - started,
                flush=True,
            )
            case = dict(
                degree=degree, coordinates=len(state), state=complex_values(state), audits=[]
            )
            result["cases"].append(case)
            for order in args.loop_orders:
                case["audits"].append(
                    dict(
                        loop_order=order,
                        **audit_junction(
                            problem,
                            currents,
                            state,
                            frequencies,
                            loop_order=order,
                            newton_tolerance=args.newton_tolerance,
                            upper_only=args.upper_only,
                        ),
                    )
                )
                print(
                    "Audited degree",
                    degree,
                    "loop order",
                    order,
                    "seconds",
                    perf_counter() - started,
                    flush=True,
                )
                args.output.write_text(json.dumps(result, indent=2) + "\n")
            if args.gap_orders and degree == max(args.degrees):
                case["gap_audits"] = []
                for order in args.gap_orders:
                    case["gap_audits"].append(
                        audit_gap(
                            problem,
                            currents,
                            volume,
                            radial_edges,
                            state,
                            frequencies,
                            order=order,
                            newton_tolerance=args.newton_tolerance,
                            interior=args.interior_faraday,
                        )
                    )
                    print("Gap audited", degree, order, perf_counter() - started, flush=True)
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
    result["completed"] = True
    result["elapsed_seconds"] = perf_counter() - started
    source = Path(__file__)
    result["driver_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
