"""Boundary replay with magnetic flux, FAC and Hall coupling.

A radial background and one zonal harmonic give three coordinates:
Br(a)=q*Y, Br(R)=z*Y, and b_toroidal=(a/r)*T*rhat x grad_Omega(Y).
The potential is regular below a and has both solid-harmonic branches
in the gap. Neither normal trace is clamped. This radial benchmark tests
the full tangential load, not the curved MAGE gap.

The oracle uses scalar Faraday/ribbon equations and SciPy exponentials;
the replay uses spherical field reconstruction, volume magnetic energy,
boundary work and the sampled-input workflow. Only E-Z*g is supplied at
the upper boundary, never the oracle's responding magnetic traces.
"""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, pointwise_component_map
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import eval_legendre, roots_legendre

from pynamit.simulation.electrodynamics.alfven import (
    alfven_impedance_operator,
    impedance_boundary_traces,
)
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators
from pynamit.workflows.mage.gap import evolve_gap_history

INNER_RADIUS, OUTER_RADIUS, ALFVEN_SPEED = 6.5e6, 1e7, 8e5


def _branches(degree, state):
    """Br=[A*(r/a)^(l-1)+B*(r/a)^(-l-2)] Y_l0, in tesla."""
    q, z, _ = state
    ratio = OUTER_RADIUS / INNER_RADIUS
    A = (z - q * ratio ** (-degree - 2)) / (ratio ** (degree - 1) - ratio ** (-degree - 2))
    return A, q - A


def _rate(degree, state, drive, *, pedersen=5.0, hall=3.0):
    """Surface Faraday at both spheres and the toroidal ribbon law."""
    a, R, ell = INNER_RADIUS, OUTER_RADIUS, degree
    N, C = ell * (ell + 1), (2 * ell + 1) / (ell * (ell + 1))
    A, B = _branches(ell, state)
    etaP, etaH = np.array([pedersen, hall]) / (pedersen**2 + hall**2)
    T = state[2]
    # K=-(T grad(Y)+C*B rhat x grad(Y))/mu0; E=etaP*K+etaH*K x rhat.
    e_I, w_I = (-etaP * T - etaH * C * B) / MU0, (-etaP * C * B + etaH * T) / MU0
    L_M = A / ell * (R / a) ** (ell - 1) - B / (ell + 1) * (R / a) ** (-ell - 2)
    e_M, w_M = ALFVEN_SPEED * a / R * T + drive[0], -ALFVEN_SPEED * L_M + drive[1]
    return np.array([N / a * w_I, N / R * w_M, (a * e_I - R * e_M) / (a * (R - a))])


def _fields(degree, radius, theta, state, rate, *, pedersen=5.0, hall=3.0):
    """Analytic B and E from Legendre polynomials, not field operators.

    Points use metres/radians; states and rates have shape (3,time).
    Return orthonormal (r,theta,phi) arrays with shape (3,point,time).
    E_theta follows the ribbon law; E_phi follows radial Faraday.
    """
    ell, a = degree, INNER_RADIUS
    r, mu = np.asarray(radius)[:, None], np.cos(theta)[:, None]
    Y = eval_legendre(ell, mu)
    dY = ell * (mu * Y - eval_legendre(ell - 1, mu)) / np.sin(theta)[:, None]
    A, B = _branches(ell, state)
    Adot, Bdot = _branches(ell, rate)
    radial = A * (r / a) ** (ell - 1) + B * (r / a) ** (-ell - 2)
    tangential = A / ell * (r / a) ** (ell - 1) - B / (ell + 1) * (r / a) ** (-ell - 2)
    radial_rate = Adot * (r / a) ** (ell - 1) + Bdot * (r / a) ** (-ell - 2)
    etaP, etaH = np.array([pedersen, hall]) / (pedersen**2 + hall**2)
    C = (2 * ell + 1) / (ell * (ell + 1))
    e_I = (-etaP * state[2] - etaH * C * B) / MU0
    magnetic = np.stack((radial * Y, tangential * dY, a / r * state[2] * dY))
    electric = np.stack(
        (
            np.zeros_like(radial),
            a / r * (e_I - (r - a) * rate[2]) * dY,
            radial_rate * r / (ell * (ell + 1)) * dY,
        )
    )
    return magnetic, electric


def _boundary_samples(degree, grid, state, drive, *, pedersen=5.0, hall=3.0):
    """Sample a known history as physical upper E/B, in V/m and T."""
    rate = _rate(degree, state, drive, pedersen=pedersen, hall=hall)
    theta = np.deg2rad(grid.theta)
    magnetic, electric = _fields(
        degree, np.full(grid.size, OUTER_RADIUS), theta, state, rate, pedersen=pedersen, hall=hall
    )
    return electric, magnetic


def _constant_history(degree, initial, drive, times, **load):
    """Solve three affine modes without production maps."""
    matrix = np.zeros((4, 4))
    matrix[:3, :3] = _rate(degree, np.eye(3), np.zeros((2, 1)), **load)
    matrix[:3, 3] = _rate(degree, np.zeros(3), drive, **load)
    return np.stack([(expm(t * matrix) @ np.r_[initial, 1])[:3] for t in times], axis=-1)


@pytest.fixture(params=[1, 2], ids=lambda ell: f"degree={ell}")
def replay(request):
    """Assemble boundary work using volume energy quadrature."""
    xp = get_array_module()
    ell, a, R = request.param, INNER_RADIUS, OUTER_RADIUS
    basis = SHBasis(ell, 0)
    mode = int(np.flatnonzero(basis.n == ell)[0])
    solid, grid = SolidHarmonicOperators(basis), gauss_legendre_grid(ell + 4)
    normals = np.zeros((2, basis.coefficient_count, 3))
    normals[0, mode, 0], normals[1, mode, 1] = 1, 1

    def field(points, radius):
        normal = gap_boundary_field_operator(solid, points, radius, inner_radius=a, outer_radius=R)
        values = normal(xp.asarray(normals))
        gradient = basis.surface_gradient_array(points)[..., mode]
        toroidal = xp.stack((xp.zeros(points.size), -gradient[1], gradient[0]))
        values = values + toroidal[..., None] * (a / xp.asarray(radius))[..., None] * xp.asarray(
            [0.0, 0.0, 1.0]
        )
        return as_linear_map(values, input_shape=(3,))

    inner, outer = field(grid, a).to_array(), field(grid, R).to_array()
    gradient = basis.surface_gradient_array(grid)[..., mode]
    below = gradient[..., None] / ell * xp.asarray([1.0, 0.0, 0.0])
    jump = inner[1:] - below
    K = as_linear_map(xp.stack((-jump[1], jump[0])) / MU0, input_shape=(3,))
    G = as_linear_map(
        xp.stack((xp.zeros_like(outer[0]), outer[2], -outer[1])) / MU0, input_shape=(3,)
    )
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    Z = alfven_impedance_operator(4e-5 * normal, (4e-5 / ALFVEN_SPEED) ** 2 / MU0, normal)
    nodes, weights = roots_legendre(32)
    radii = a + (R - a) * (nodes + 1) / 2
    volume_grid = SphericalGrid(
        theta=np.broadcast_to(grid.theta, (nodes.size, grid.size)),
        phi=np.broadcast_to(grid.phi, (nodes.size, grid.size)),
    )
    radii_at_points = np.repeat(radii, grid.size)
    B = field(volume_grid, radii_at_points).to_array()
    volume = xp.asarray((radii**2 * weights * (R - a) / 2)[:, None] * grid.area_weights).ravel()
    H = xp.einsum("cpi,p,cpj->ij", B, volume, B) / MU0
    # Below the sheet: integral B^2 dV=a^3*q^2*integral(Y^2)/l.
    Y = basis.scalar_evaluation_array(grid)[:, mode]
    H = H + a**3 * xp.sum(xp.asarray(grid.area_weights) * Y**2) / (MU0 * ell) * xp.diag(
        xp.asarray([1.0, 0.0, 0.0])
    )

    def assemble(*, pedersen=5.0, hall=3.0):
        etaP, etaH = np.array([pedersen, hall]) / (pedersen**2 + hall**2)
        resistance = pointwise_component_map(
            perpendicular_resistance_tensor(etaP, etaH, normal)[1:, 1:]
        )
        A, _, boundary = magnetic_energy_evolution_operators(
            H,
            K,
            resistance,
            a**2 * grid.area_weights,
            boundary_magnetic_load=G,
            boundary_impedance=Z,
            boundary_area_weights=R**2 * grid.area_weights,
        )
        return A, boundary, resistance

    return ell, grid, field, K, G, Z, H, assemble


def test_spherical_storage_boundary_reduces_to_two_existing_magnetic_states(replay):
    """Eliminate outer Br while retaining exterior magnetic energy."""
    xp = get_array_module()
    ell, grid, field, K, G, _, H_gap_below, assemble = replay
    a, R, speed, N = INNER_RADIUS, OUTER_RADIUS, ALFVEN_SPEED, ell * (ell + 1)
    # Matching the fast magnetic trace to decaying exterior potential
    # removes the regular gap branch: z=(a/R)^(l+2)*q. This is not z=0.
    embedding = xp.asarray([[1.0, 0.0], [(a / R) ** (ell + 2), 0.0], [0.0, 1.0]])
    normal_trace = field(grid, R)(embedding)[0]
    exterior_energy = (
        R**3
        / (MU0 * (ell + 1))
        * xp.einsum("pi,p,pj->ij", normal_trace, xp.asarray(grid.area_weights), normal_trace)
    )
    reduced_gap_energy = embedding.T @ H_gap_below @ embedding
    H = reduced_gap_energy + exterior_energy
    reduced_current = K @ as_linear_map(embedding)
    norm = 4 * np.pi / (2 * ell + 1)
    moments = as_linear_map(xp.asarray([[0.0, -a * N * norm / MU0]]))
    admittance = as_linear_map(xp.asarray([[N * norm / (MU0 * speed)]]))
    _, _, resistance = assemble()
    rate, _, incoming = magnetic_energy_evolution_operators(
        H,
        reduced_current,
        resistance,
        a**2 * grid.area_weights,
        boundary_current=moments,
        boundary_admittance=admittance,
    )
    etaP, etaH, C = 5 / 34, 3 / 34, (2 * ell + 1) / N
    expected = np.array(
        [
            [-N * C * etaP / (MU0 * a), N * etaH / (MU0 * a)],
            [-C * etaH / (MU0 * (R - a)), -(speed + etaP / MU0) / (R - a)],
        ]
    )
    np.testing.assert_allclose(rate.to_matrix(), expected, rtol=3e-13, atol=2e-15)
    np.testing.assert_allclose(
        incoming.to_matrix(), [[0], [1 / (a * (R - a))]], rtol=3e-13, atol=1e-29
    )
    np.testing.assert_allclose(
        H, np.diag([a**3 * C, a**2 * (R - a) * N]) * norm / MU0, rtol=3e-13, atol=1e10
    )

    state = xp.asarray([3e-9, -2e-9])
    derivative = rate(state)
    B, E = _fields(
        ell,
        np.full(grid.size, R),
        np.deg2rad(grid.theta),
        np.asarray(embedding @ state)[:, None],
        np.asarray(embedding @ derivative)[:, None],
    )
    B, E = B[..., 0], E[..., 0]
    g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
    # No extra endpoint-E fit: the gap Faraday reconstruction already
    # has the correct shear load and magnetic-storage power.
    np.testing.assert_allclose(E[1] / (MU0 * speed), g[1], rtol=3e-13, atol=1e-22)
    upper_power = R**2 * np.sum(grid.area_weights * np.sum(E * g, axis=0))
    storage_rate = float(state @ exterior_energy @ derivative)
    radiation = a**2 * N * norm * speed / MU0 * float(state[1]) ** 2
    np.testing.assert_allclose(upper_power, storage_rate + radiation, rtol=3e-13)
    np.testing.assert_allclose(G(embedding @ state), g, rtol=3e-13, atol=1e-22)

    # Omitting exterior storage produces a different Br evolution,
    # even though the boundary constraints and all loads are unchanged.
    missing_storage, _, _ = magnetic_energy_evolution_operators(
        reduced_gap_energy,
        reduced_current,
        resistance,
        a**2 * grid.area_weights,
        boundary_current=moments,
        boundary_admittance=admittance,
    )
    assert abs(float(missing_storage.to_matrix()[0, 0] / expected[0, 0]) - 1) > 0.01


@pytest.mark.parametrize("materialized", [False, True])
def test_boundary_replay_recovers_known_history_without_clamping_normal_flux(replay, materialized):
    """Incoming-only samples recover both responding fluxes and FAC."""
    xp = get_array_module()
    ell, grid, field, _, _, Z, _, assemble = replay
    initial, drive = np.array([2, -0.7, -1]) * 1e-9, np.array([0.6, -0.3]) * 1e-3
    inputs = np.array([0, 0.7, 2.2, 5.6, 12.0])
    times = np.array([0, 0.3, 0.7, 1.4, 2.2, 3.8, 5.6, 8, 12])
    reference = _constant_history(ell, initial, drive, inputs)
    E, B = _boundary_samples(ell, grid, reference, drive[:, None])
    g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
    incoming = xp.asarray(E) - Z(xp.asarray(g))
    A, boundary, _ = assemble()
    if materialized:
        A.to_matrix()
        boundary.to_matrix()
    actual = evolve_gap_history(A, inputs, boundary(incoming), xp.asarray(initial), times)
    expected = _constant_history(ell, initial, drive, times)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-22)
    # The upper flux is a solution, not an imposed zero correction.
    assert abs(float(actual[1, -1] - initial[1])) > 1e-10
    probe = SphericalGrid(theta=[23, 57, 113, 151], phi=[17, 91, 207, 319])
    radii = np.linspace(INNER_RADIUS, OUTER_RADIUS, probe.size)
    exact_B, _ = _fields(
        ell, radii, np.deg2rad(probe.theta), expected, _rate(ell, expected, drive[:, None])
    )
    np.testing.assert_allclose(field(probe, radii)(actual), exact_B, rtol=3e-11, atol=1e-22)


def test_changed_sheet_preserves_the_drive_and_has_the_correct_boundary_work(replay):
    """The changed ionosphere changes outgoing fields, not the drive."""
    xp = get_array_module()
    ell, grid, _, K, G, Z, H, assemble = replay
    initial, drive = np.array([2, -0.7, -1]) * 1e-9, np.array([0.6, -0.3]) * 1e-3
    times = np.array([0, 0.7, 2.2, 5.6, 12])
    reference = _constant_history(ell, initial, drive, times)
    E_ref, B_ref = _boundary_samples(ell, grid, reference, drive[:, None])
    g_ref = np.stack((np.zeros_like(B_ref[0]), B_ref[2], -B_ref[1])) / MU0
    incoming = xp.asarray(E_ref) - Z(xp.asarray(g_ref))
    A, boundary, resistance = assemble(pedersen=8.0, hall=2.0)
    forcing = boundary(incoming)
    actual = evolve_gap_history(A, times, forcing, xp.asarray(initial), times)
    expected = _constant_history(ell, initial, drive, times, pedersen=8.0, hall=2.0)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-22)
    delta = actual - xp.asarray(reference)
    assert float(xp.linalg.norm(delta[:, -1])) > 1e-10
    g, current = G(actual), K(actual)
    E = Z(g) + incoming
    np.testing.assert_allclose(E - E_ref, Z(g - g_ref), rtol=3e-12, atol=2e-18)
    assert float(xp.linalg.norm((E + Z(g)) - (E_ref + Z(g_ref)))) > 1e-4
    rate = A(actual) + forcing
    area = xp.asarray(grid.area_weights)[None, :, None]
    power = INNER_RADIUS**2 * xp.sum(area * current * resistance(current), axis=(0, 1))
    power += OUTER_RADIUS**2 * xp.sum(area * g * E, axis=(0, 1))
    np.testing.assert_allclose(xp.sum(actual * (H @ rate), axis=0), -power, rtol=2e-12, atol=1e-8)
    correction_power = xp.sum(area * G(delta) * Z(G(delta)), axis=(0, 1))
    assert bool(xp.all(correction_power >= 0))


def test_interval_work_preserves_magnetic_state_across_a_driving_jump(replay):
    """Work crosses the sphere between updates, without state resets."""
    xp = get_array_module()
    ell, grid, field, K, G, Z, H, assemble = replay
    A, boundary, resistance = assemble()
    inputs = np.array([0.0, 1.3, 4.6])
    drives = np.array([[0.6, -0.9, 800], [-0.3, 0.7, 600]]) * 1e-3
    initial = np.array([2, -0.7, -1]) * 1e-9
    endpoints = [initial]
    for i, duration in enumerate(np.diff(inputs)):
        endpoints.append(_constant_history(ell, endpoints[-1], drives[:, i], [duration])[:, 0])
    endpoints = np.stack(endpoints, axis=-1)
    E, b = _boundary_samples(ell, grid, endpoints, drives)
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    areas = OUTER_RADIUS**2 * xp.asarray(grid.area_weights)
    incoming = impedance_boundary_traces(xp.asarray(E), xp.asarray(b), Z, normal, areas)[
        "incoming_electric"
    ]
    forcing = boundary(incoming)
    B = field(grid, OUTER_RADIUS)
    energies, balance_errors = [], []
    for order in (4, 8, 16):
        nodes, weights = roots_legendre(order)
        duration = np.diff(inputs)[:, None]
        instants = inputs[:-1, None] + duration * (nodes + 1) / 2
        times = np.unique(np.r_[inputs, instants.ravel()])
        history = evolve_gap_history(A, inputs, forcing, xp.asarray(initial), times)
        actual_endpoints = history[:, np.searchsorted(times, inputs)]
        np.testing.assert_allclose(actual_endpoints, endpoints, rtol=3e-12, atol=1e-22)
        state = history[:, np.searchsorted(times, instants)]
        electric = Z(G(state)) + incoming[..., :-1, None]
        traces = impedance_boundary_traces(electric, B(state), Z, normal, areas)
        work = xp.sum(xp.asarray(duration * weights / 2) * traces["power"], axis=-1)
        energies.append(np.asarray(work))
        current = K(state)
        sheet_power = INNER_RADIUS**2 * xp.einsum(
            "cpij,p,cpij->ij", current, xp.asarray(grid.area_weights), resistance(current)
        )
        sheet_work = xp.sum(xp.asarray(duration * weights / 2) * sheet_power, axis=-1)
        energy = xp.sum(actual_endpoints * (H @ actual_endpoints), axis=0) / 2
        balance_errors.append(
            float(
                xp.linalg.norm(xp.diff(energy) + work + sheet_work)
                / xp.linalg.norm(xp.diff(energy))
            )
        )
    assert balance_errors[-1] < 2e-12
    assert balance_errors[-1] < balance_errors[0] / 1000
    np.testing.assert_allclose(energies[-2], energies[-1], rtol=2e-12, atol=1e-6)
    # The same magnetic state gives distinct left/right electric limits.
    knot_state = xp.asarray(endpoints[:, 1])
    left = impedance_boundary_traces(
        Z(G(knot_state)) + incoming[..., 0], B(knot_state), Z, normal, areas
    )
    right = impedance_boundary_traces(
        Z(G(knot_state)) + incoming[..., 1], B(knot_state), Z, normal, areas
    )
    np.testing.assert_array_equal(left["magnetic_field"], right["magnetic_field"])
    assert float(xp.linalg.norm(left["tangential_electric"] - right["tangential_electric"])) > 1e-3
    assert abs(float(left["power"] - right["power"])) > 1


def test_replay_oracle_satisfies_volume_faraday_ampere_and_divergence(replay):
    """Independently differentiate all components inside the gap."""
    ell = replay[0]
    state = np.array([[2.0], [-0.7], [-1.0]]) * 1e-9
    rate = _rate(ell, state, np.array([[0.6], [-0.3]]) * 1e-3)
    r = np.array([1.04, 1.16, 1.29, 1.45]) * INNER_RADIUS
    theta = np.deg2rad([24, 71, 108, 149])
    B, E = _fields(ell, r, theta, state, rate)
    Bdot = _fields(ell, r, theta, rate, np.zeros_like(rate))[0]
    step = 1e-4
    dr_B, dr_E, dt_B, dt_E = (np.zeros_like(B) for _ in range(4))
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        radius = r * (1 + offset * step)
        magnetic, electric = _fields(ell, radius, theta, state, rate)
        dr_B += (
            weight * np.stack((radius[:, None] ** 2, radius[:, None], radius[:, None])) * magnetic
        )
        dr_E += weight * radius[:, None] * electric
        angle = theta + offset * step
        magnetic, electric = _fields(ell, r, angle, state, rate)
        factors = np.stack((np.ones((r.size, 1)), np.sin(angle)[:, None], np.sin(angle)[:, None]))
        dt_B += weight * factors * magnetic
        dt_E += weight * factors * electric
    dr_B /= 12 * step * r[:, None]
    dr_E /= 12 * step * r[:, None]
    dt_B /= 12 * step
    dt_E /= 12 * step
    curl_E = np.stack((dt_E[2] / np.sin(theta)[:, None], -dr_E[2], dr_E[1] - dt_E[0])) / r[:, None]
    curl_B = np.stack((dt_B[2] / np.sin(theta)[:, None], -dr_B[2], dr_B[1] - dt_B[0])) / r[:, None]
    expected_curl = np.zeros_like(B)
    expected_curl[0] = (
        -ell
        * (ell + 1)
        * INNER_RADIUS
        / r[:, None] ** 2
        * state[2]
        * eval_legendre(ell, np.cos(theta))[:, None]
    )
    np.testing.assert_allclose(curl_E + Bdot, 0, atol=3e-21)
    np.testing.assert_allclose(curl_B, expected_curl, rtol=2e-10, atol=3e-26)
    divergence = dr_B[0] / r[:, None] ** 2 + dt_B[1] / (r * np.sin(theta))[:, None]
    np.testing.assert_allclose(divergence, 0, atol=3e-26)
    np.testing.assert_array_equal(E[0], 0)  # E.B0=0 for the radial background.


def test_input_cadence_converges_to_an_independent_continuous_driver(replay):
    """Integration refinement cannot restore missing input samples."""
    xp = get_array_module()
    ell, grid, _, _, _, Z, H, assemble = replay
    initial = np.array([2, -0.7, -1]) * 1e-9
    times = np.linspace(0, 24, 49)

    def drive(t):
        return np.array([0.6 * np.sin(0.3 * t), -0.3 * np.cos(0.3 * t)]) * 1e-3

    # Solve scalar equations in nT with an independent tolerance.
    truth = solve_ivp(
        lambda t, y: _rate(ell, y * 1e-9, drive(t)) / 1e-9,
        (times[0], times[-1]),
        initial / 1e-9,
        method="DOP853",
        rtol=2e-12,
        atol=1e-12,
        dense_output=True,
    )
    assert truth.success
    expected = truth.sol(times) * 1e-9
    A, boundary, _ = assemble()
    scale = np.sqrt(np.max(np.sum(expected * (np.asarray(H) @ expected), axis=0)))
    errors = []
    for intervals in (12, 24, 48):
        inputs = np.linspace(0, 24, intervals + 1)
        reference = truth.sol(inputs) * 1e-9
        E, B = _boundary_samples(ell, grid, reference, drive(inputs))
        g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
        forcing = boundary(xp.asarray(E) - Z(xp.asarray(g)))
        actual = evolve_gap_history(A, inputs, forcing, xp.asarray(initial), times)
        difference = np.asarray(actual) - expected
        errors.append(
            np.sqrt(np.max(np.sum(difference * (np.asarray(H) @ difference), axis=0))) / scale
        )
        if intervals == 12:
            adaptive = evolve_gap_history(
                A,
                inputs,
                forcing,
                xp.asarray(initial),
                times,
                method="DOP853",
                rtol=2e-12,
                atol=1e-22,
            )
            np.testing.assert_allclose(adaptive, actual, rtol=2e-10, atol=2e-21)
    # Left-held smooth input is first-order in input cadence, not an
    # integration defect. This does not claim accuracy beyond the data.
    assert 0.01 < errors[0] < 0.5
    assert np.all(np.array(errors[1:]) < 0.6 * np.array(errors[:-1]))
    assert np.all(np.array(errors[1:]) > 0.4 * np.array(errors[:-1]))
