"""Independent signs, phasors and interface-loop checks."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from scipy.integrate import solve_ivp
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_junction_evaluation import replay_upper, upper_loop_flux
from scripts.tools.check_junction_frequency import (
    assemble_junction,
    complex_values,
    harmonic_response,
    junction_current_geometry,
    spherical_loop,
)
from scripts.tools.check_regional_traces import regional_newton_trace

from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def test_harmonic_response_matches_time_integration_with_hall_coupling():
    """A skew Hall term rotates the response without average work."""
    H = np.array([[2.0, 0.3], [0.3, 1.0]])
    W = np.array([[-0.8, 0.7], [-0.7, -0.4]])
    f = np.array([0.6 + 0.3j, -0.2 + 0.8j])
    omega = 0.9
    x = harmonic_response(H, W, f, [omega])[:, 0]
    times = np.linspace(0, 2 * np.pi / omega, 73)
    solution = solve_ivp(
        lambda t, y: np.linalg.solve(H, W @ y + (f * np.exp(1j * omega * t)).real),
        (0, times[-1]),
        x.real,
        t_eval=times,
        rtol=2e-11,
        atol=1e-13,
    )
    assert solution.success
    np.testing.assert_allclose(
        solution.y, (x[:, None] * np.exp(1j * omega * times)).real, atol=8e-12
    )
    np.testing.assert_allclose(np.vdot(x, W @ x).real + np.vdot(x, f).real, 0, atol=4e-16)

    # Change coordinates by a nonorthogonal congruence, not a similarity
    # of H alone. This detects incorrect Cholesky orientation.
    C = np.array([[2.0, 0.3], [-0.2, 0.7]])
    z = harmonic_response(C.T @ H @ C, C.T @ W @ C, C.T @ f, [omega])[:, 0]
    np.testing.assert_allclose(C @ z, x, rtol=2e-15, atol=2e-16)


@pytest.mark.parametrize("omega", [0, -1, np.inf, np.nan])
def test_harmonic_response_requires_nonzero_finite_frequency(omega):
    """A settled oscillation requires a real positive frequency."""
    with pytest.raises(ValueError, match="positive finite"):
        harmonic_response(np.eye(2), -np.eye(2), np.ones(2), [omega])


def test_loop_orientation_units_and_complex_faraday():
    """A uniform axial B has an independent analytic spherical flux."""
    r, t, p, dt, dp = 3.2, 0.8, 0.4, 0.17, 0.23
    grid, dl = spherical_loop(t, p, [dt, dp], r, order=12, interfaces=[t])
    theta = np.deg2rad(grid.theta)
    Bz, omega = 0.3 + 0.7j, 0.8
    A = np.stack((0 * theta, 0 * theta, 0.5 * r * np.sin(theta))) * Bz
    flux = np.sum(dl * A)
    expected = Bz * r**2 * dp * (np.sin(t + dt) ** 2 - np.sin(t - dt) ** 2)
    np.testing.assert_allclose(flux, expected, rtol=8e-15)
    E = -1j * omega * A
    np.testing.assert_allclose(np.sum(dl * E) + 1j * omega * flux, 0, atol=5e-17)
    # Maxwell circulation is linear, not a Hermitian inner product.
    assert abs(np.sum(dl * E) - 1j * omega * flux) > 0.1


def test_loop_detects_a_tangential_electric_jump_without_flux():
    """An unmatched jump survives a shrinking-width contour."""
    r, t, p, dp, amplitude = 2.3, 0.8, 0.4, 0.2, 0.4 + 0.1j
    for dt in [0.1, 0.01, 0.001]:
        grid, dl = spherical_loop(t, p, [dt, dp], r, order=10, interfaces=[t])
        theta = np.deg2rad(grid.theta)
        assert np.all(theta != t)
        Ephi = amplitude * (theta > t) / np.sin(theta)
        circulation = np.sum(dl[2] * Ephi)
        np.testing.assert_allclose(circulation, 2 * r * dp * amplitude, rtol=5e-15)


def test_loop_current_orientation_matches_ampere_and_sheet_continuity():
    """Outward FAC equals circulation of (K_phi,-K_theta)."""
    r, t, p, dt, dp, jz = 3.2, 0.8, 0.4, 0.17, 0.23, 0.3 + 0.7j
    grid, dl = spherical_loop(t, p, [dt, dp], r, order=12, interfaces=[t])
    # B_phi/mu0=jz*r*sin(theta)/2; K_theta=-B_phi/mu0.
    Kt = -0.5 * jz * r * np.sin(np.deg2rad(grid.theta))
    current = np.sum(-dl[2] * Kt)
    expected = jz * r**2 * dp * (np.sin(t + dt) ** 2 - np.sin(t - dt) ** 2)
    np.testing.assert_allclose(current, expected, rtol=8e-15)


def test_regional_magnetic_flux_matches_analytic_m1_harmonic():
    """Newton magnetic flux retains both complex phases."""
    a, R, degree = 2.0, 4.0, 2
    width = 2 + 3 * (degree + 1)
    u = np.zeros((3 * width - 1, 1), dtype=complex)
    u[width - 1, 0] = 0.3 + 0.7j  # sin(theta)*cos(phi), ell=1
    tc, dp, dt = np.pi / 4, 0.23, 0.1
    grid, dl = spherical_loop(tc, 0.4, [dt, dp], a, order=12, interfaces=[tc])
    A, _ = regional_newton_trace(
        np.stack((u.real, u.imag), axis=-1),
        grid,
        degree,
        1,
        inner_radius=a,
        outer_radius=R,
        quantity="vector_potential",
        relative_tolerance=1e-10,
    )
    flux = a * np.einsum("cp,cpw->w", dl[1:], A[..., 0] + 1j * A[..., 1])
    # Br=ell*(ell+1)/(2*ell+1)*u=2*u/3 for this free sheet.
    phi_integral = 2 * np.cos(0.4) * np.sin(dp)
    theta_integral = dt - (np.sin(2 * (tc + dt)) - np.sin(2 * (tc - dt))) / 4
    expected = a**2 * (2 / 3) * (0.3 + 0.7j) * phi_integral * theta_integral
    np.testing.assert_allclose(flux, expected, rtol=2e-10)


def test_upper_phasor_vector_potential_has_correct_spherical_curl():
    """The harmonic image uses -r*rhat cross grad(q/l(l+1))."""
    basis = SHBasis(3, 1)
    r, theta, phi = 2.0, 0.9, 0.5
    rng = np.random.default_rng(2501)
    q = rng.normal(size=basis.coefficient_count) + 1j * rng.normal(size=basis.coefficient_count)
    h = 1e-5
    grid = SphericalGrid(
        theta=np.rad2deg([theta + h, theta - h, theta, theta, theta]),
        phi=np.rad2deg([phi, phi, phi + h, phi - h, phi]),
    )
    g = basis.surface_gradient_array(grid) @ (q / (basis.n * (basis.n + 1)))
    At, Ap = r * g[1], -r * g[0]
    curl = ((np.sin(theta + h) * Ap[0] - np.sin(theta - h) * Ap[1]) - (At[2] - At[3])) / (
        2 * h * r * np.sin(theta)
    )
    expected = (basis.scalar_evaluation_array(grid) @ q)[-1]
    np.testing.assert_allclose(curl, expected, rtol=3e-10)


def test_upper_flux_replay_matches_uniform_axial_field():
    """Integrate a known field, not an assembled equation."""
    r, t, p, dt, dp = 3.2, 0.8, 0.4, 0.17, 0.23
    basis = SHBasis(3, 1)
    q = np.zeros((basis.coefficient_count, 1), dtype=complex)
    q[0] = Bz = 0.3 + 0.7j  # Schmidt Y_10=cos(theta).
    grid, dl = spherical_loop(t, p, [dt, dp], r, order=12)
    flux = upper_loop_flux(basis, q, grid, dl, r)
    expected = Bz * r**2 * dp * (np.sin(t + dt) ** 2 - np.sin(t - dt) ** 2)
    np.testing.assert_allclose(flux, expected, rtol=8e-15)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_curved_harmonic_assembly_keeps_ideal_drive_and_passive_work():
    """Exercise actual operators, without mistaking work for Faraday."""
    currents, boundary, Hc, _, _ = junction_current_geometry(
        current_degree=1, field_degree=16, order=12, panels=4
    )
    problem = assemble_junction(
        currents, boundary, Hc, degree=2, continuation=24, outer_degree=4, order=32
    )
    quadrature = dipole_boundary_grid(currents, 32, 5)
    Kq, Gq, Eq, Zq, dq = problem["fields"](quadrature)
    wi = -np.einsum(
        "cpi,cpj,p->ij", Kq, Eq[1:], currents.inner_radius**2 * quadrature.area_weights
    )
    wm = -np.einsum("cpi,cpj,p->ij", Gq, Zq, currents.outer_radius**2 * quadrature.area_weights)
    f = -np.einsum("cpi,cp,p->i", Gq, dq, currents.outer_radius**2 * quadrature.area_weights)
    for actual, expected in [(problem["WI"], wi), (problem["WM"], wm), (problem["f"], f)]:
        assert np.linalg.norm(actual - expected) < 4e-15 * np.linalg.norm(expected)
    grid = SphericalGrid(theta=[20, 40, 70, 110, 140, 160], phi=[13, 34, 81, 140, 201, 298])
    K, G, EI, ZG, drive = problem["fields"](grid)
    theta = np.deg2rad(grid.theta)
    direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros(grid.size)))
    direction /= np.linalg.norm(direction, axis=0)
    np.testing.assert_allclose(np.sum(direction * drive, axis=0), 0, atol=2e-19)
    np.testing.assert_allclose(np.einsum("cp,cpn->pn", direction, EI), 0, atol=2e-10)
    from kompe.constants import MU0

    eigenvalues = (
        MU0 * 1e6 * np.stack((np.zeros(grid.size), abs(direction[0]), np.ones(grid.size)))
    )
    np.testing.assert_allclose(ZG, eigenvalues[:, :, None] * G, rtol=5e-15, atol=5e-10)
    omega = np.array([0.01, 0.1, 1.0])
    state = harmonic_response(problem["H"], problem["W"], problem["f"], omega)
    residual = 1j * omega * (problem["H"] @ state) - problem["W"] @ state - problem["f"][:, None]
    assert np.linalg.norm(residual) < 2e-14 * np.linalg.norm(problem["f"])
    for name in ["WI", "WM"]:
        power = -np.einsum("iw,ij,jw->w", state.conj(), problem[name], state).real
        assert np.all(power > 0)
    # Pointwise Pedersen work is positive; Hall has zero self-work.
    current = K @ state
    electric = EI[1:] @ state
    expected = problem["etaP"] * (
        abs(current[1]) ** 2 + direction[0, :, None] ** 2 * abs(current[0]) ** 2
    )
    np.testing.assert_allclose(
        np.sum(current.conj() * electric, axis=0).real, expected, rtol=4e-15
    )

    # The frozen replay must reproduce the original flux and electric
    # circulation before it is trusted to separate their refinements.
    record = dict(
        completed=True,
        settings=dict(
            current_degree=1,
            continuation=24,
            outer_degree=4,
            assembly_order=32,
            frequencies=omega.tolist(),
        ),
        physical_parameters=dict(
            inner_radius_m=currents.inner_radius,
            outer_radius_m=currents.outer_radius,
            dipole_moment_T_m3=currents.dipole_moment,
            alfven_speed_m_s=1e6,
            drive_amplitude_V_m=1e-3,
        ),
        cases=[dict(degree=2, state=complex_values(state))],
    )
    audit = replay_upper(
        record, continuations=[24, 48], field_degrees=[16], source_orders=[12], loop_order=12
    )
    flux = audit["potential_evaluations"][0]["flux_Wb"]
    circulation = audit["current_evaluations"][0]["circulation_V"]
    flux = np.asarray(flux["real"]) + 1j * np.asarray(flux["imag"])
    circulation = np.asarray(circulation["real"]) + 1j * np.asarray(circulation["imag"])
    normal, _ = potential_trace_operators(
        problem["basis"], inner_radius=currents.inner_radius, outer_radius=currents.outer_radius
    )
    Pu, Pv = problem["Pu"], problem["Pv"]
    q = normal(np.stack((Pu @ state[: Pu.shape[1]], Pv @ state[-Pv.shape[1] :])))[1]
    for i, width in enumerate([4.0, 1.0, 0.25]):
        grid, dl = spherical_loop(
            np.pi / 2,
            np.deg2rad(37),
            np.deg2rad([width, 12]),
            currents.outer_radius,
            order=12,
            interfaces=[np.pi / 2],
        )
        _, _, _, ZG, drive = problem["fields"](grid)
        expected = np.einsum("cp,cpw->w", dl, ZG @ state + drive[..., None])
        np.testing.assert_allclose(circulation[i], expected, rtol=2e-13)
        np.testing.assert_allclose(
            flux[i],
            upper_loop_flux(problem["basis"], q, grid, dl, currents.outer_radius),
            rtol=2e-13,
        )
