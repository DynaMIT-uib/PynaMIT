"""Weak induction checked against radial and dipole equations."""

import numpy as np
import pytest
from kompe import gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    get_backend,
    pointwise_component_map,
    prepare_linear_evolution,
)
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import absorbing_twist_decay_rate
from scripts.tools.check_gap_impedance import magnetic_energy_stability

from pynamit import Simulation
from pynamit.simulation.electrodynamics.alfven import alfven_surface_admittance_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


@pytest.mark.parametrize("coupling", ["skew", "nonnormal"])
def test_energy_stability_audit_distinguishes_modal_decay_from_transient_growth(coupling):
    """Exact propagators in a nonorthogonal physical-energy metric.

    A passive skew coupling decays monotonically. The triangular
    counterexample has two negative eigenvalues but can gain energy.
    A change of coordinates must not change either diagnosis.
    """
    xp = get_array_module()
    coordinates = np.array([[2.0, 0.4], [-0.3, 3.0]])
    physical_A = np.array([[-1.0, 3.0], [-3.0, -1.0]])
    if coupling == "nonnormal":
        physical_A = np.array([[-1.0, 4.0], [0.0, -2.0]])
    H = coordinates.T @ coordinates
    A = np.linalg.solve(coordinates, physical_A @ coordinates)
    times = np.array([0.0, 0.25, 1.0, 10.0])
    result = magnetic_energy_stability(
        as_linear_map(xp.asarray(H)), as_linear_map(xp.asarray(A)), times=times
    )
    np.testing.assert_allclose(result["max_eigenvalue_real_per_s"], -1, rtol=2e-14)
    expected_growth = -2 if coupling == "skew" else -3 + np.sqrt(17)
    np.testing.assert_allclose(
        result["max_relative_energy_growth_rate_per_s"], expected_growth, rtol=2e-14
    )
    for time, measured in zip(times, result["energy_amplification"], strict=True):
        if coupling == "skew":
            expected_ratio = np.exp(-2 * time)
        else:
            first, second = np.exp(-time), np.exp(-2 * time)
            propagator = np.array([[first, 4 * (first - second)], [0, second]])
            expected_ratio = np.linalg.svd(propagator, compute_uv=False)[0] ** 2
        assert measured["time_seconds"] == time
        np.testing.assert_allclose(measured["max_energy_ratio"], expected_ratio, rtol=3e-12)
    if coupling == "nonnormal":
        assert result["energy_amplification"][1]["max_energy_ratio"] > 1


@pytest.mark.parametrize("shielding", [False, True])
def test_weak_induction_recovers_radial_equations_with_nonuniform_sheet(shielding):
    """Weak induction recovers the modal Faraday/ribbon system."""
    xp = get_array_module()
    grid = gauss_legendre_grid(10)
    a, R, speed = 6.5e6, 1e7, 8e5
    simulation = Simulation(
        Nmax=3,
        Mmax=2,
        model_grid=grid,
        RI=a,
        RM=R,
        main_field_kind="radial",
        alfven_speed=speed,
        magnetic_boundary_shielding=shielding,
        area_weighted_least_squares=True,
    )
    theta, phi = xp.deg2rad(grid.theta), xp.deg2rad(grid.phi)
    simulation.inputs.set_conductance(
        pedersen=5 * xp.exp(0.7 * xp.sin(theta) * xp.cos(phi)),
        hall=3 * xp.exp(-0.3 * xp.cos(theta)),
        grid=grid,
    )
    basis, response = simulation.geometry.poloidal_basis, simulation.response
    n = xp.asarray(basis.n)
    N = n * (n + 1)
    C = (2 * n + 1) / N
    if shielding:
        C = C / (1 - (a / R) ** (2 * n + 1))
    Y = basis.scalar_evaluation_array(grid)
    norms = xp.einsum("p,pi,pi->i", grid.area_weights, Y, Y)
    H = diagonal_linear_map(xp.concatenate((a**3 * C * norms, a**2 * (R - a) * N * norms)) / MU0)
    gradient = basis.surface_gradient_array(grid)
    rotated = xp.stack((-gradient[1], gradient[0]))
    K = as_linear_map(
        -xp.concatenate((rotated * C, gradient), axis=-1) / MU0,
        input_shape=H.input_shape,
        output_shape=(2, grid.size),
    )
    # The upper current is integrated against Y, not expanded in Y.
    J = as_linear_map(
        xp.concatenate((xp.zeros((n.size, n.size)), xp.diag(-a * N * norms / MU0)), axis=1)
    )
    gradient_upper = as_linear_map(
        xp.concatenate((xp.zeros((1, grid.size, n.size)), gradient / R)),
        input_shape=(n.size,),
        output_shape=(3, grid.size),
    )
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    strength = 4e-5
    admittance = alfven_surface_admittance_operator(
        gradient_upper,
        strength * normal,
        strength**2 / (MU0 * speed**2),
        normal,
        R**2 * grid.area_weights,
    )
    np.testing.assert_allclose(
        admittance.to_matrix(), xp.diag(N * norms / (MU0 * speed)), rtol=2e-13, atol=3e-14
    )
    actual = magnetic_energy_evolution_operators(
        H,
        K,
        pointwise_component_map(response.resistance_tensor_on_grid),
        a**2 * grid.area_weights,
        boundary_current=J,
        boundary_admittance=admittance,
    )
    expected = response.radial_alfven_operators
    electric_synthesis = simulation.geometry.horizontal_transform.helmholtz_synthesis_operator
    for computed, reference in zip(
        (actual[0], actual[1] @ electric_synthesis, actual[2]), expected, strict=True
    ):
        np.testing.assert_allclose(
            computed.to_matrix(), reference.to_matrix(), rtol=5e-12, atol=2e-14
        )


@pytest.mark.parametrize("polarity", [-1, 1])
def test_closed_dipole_twist_recovers_inductance_resistance_and_wind_drive(polarity):
    """An exact curved, closed-line model has no magnetospheric load.

    For b=F(psi)/varpi e_phi and E=-Omega grad(psi),
    J_line Fdot + (R_N+R_S) F = Omega_u,S - Omega_u,N.
    Integrate per unit d|psi| dphi. These independent tubes are exact
    in the axisymmetric, Hall-free torsional sector.
    """
    xp = get_array_module()
    a, moment = 6.5e6, polarity * 8e15
    r_eq = np.array([1.4, 2.0, 3.0]) * a
    theta = np.arcsin(np.sqrt(a / r_eq))
    varpi = a * np.sin(theta)
    Br = 2 * moment / a**3 * np.stack((np.cos(theta), -np.cos(theta)))
    B_squared = (moment / a**3) ** 2 * (1 + 3 * np.cos(theta) ** 2)
    etaP = np.array([[0.1, 0.2, 0.15], [0.3, 0.12, 0.2]])
    J_line = 2 * r_eq**2 * np.cos(theta) / abs(moment)
    # K_theta=-F/(mu0*varpi) at BOTH feet from rhat x b_phi.
    K_theta = np.tile(np.diag(-1 / (MU0 * varpi)), (2, 1))
    K = as_linear_map(
        xp.asarray(np.stack((K_theta, np.zeros_like(K_theta)))),
        input_shape=(3,),
        output_shape=(2, 6),
    )
    resistance = np.zeros((2, 2, 6))
    resistance[0, 0] = (etaP * Br**2 / B_squared).ravel()
    resistance[1, 1] = etaP.ravel()
    H = diagonal_linear_map(xp.asarray(J_line / MU0))
    A, electric_rate, incoming_rate = magnetic_energy_evolution_operators(
        H, K, pointwise_component_map(xp.asarray(resistance)), xp.asarray(1 / abs(Br).ravel())
    )
    assert incoming_rate is None
    R_feet = etaP * abs(Br) / (MU0 * varpi**2 * B_squared)
    decay_rate = np.sum(R_feet, axis=0) / J_line
    np.testing.assert_allclose(A.to_matrix(), -np.diag(decay_rate), rtol=3e-14, atol=0)

    # E_forcing=-Omega_u grad(psi); reversing signed dipole flux
    # reverses the oriented driving difference, not the damping.
    Omega_u = np.array([[1.0, -2.0, 3.0], [-1.0, 2.0, 0.5]]) * 1e-5
    electric = np.stack(((-Omega_u * varpi * Br).ravel(), np.zeros(6)))
    forcing = electric_rate(xp.asarray(electric))
    expected_forcing = polarity * (Omega_u[1] - Omega_u[0]) / J_line
    np.testing.assert_allclose(forcing, expected_forcing, rtol=3e-14)

    initial = xp.asarray([0.01, -0.02, 0.03])  # F is in T m, not T.
    times = np.linspace(0, 12, 7)
    advance = prepare_linear_evolution(A, forcing, method="exponential")
    actual = np.concatenate(list(advance(initial, times, batch_size=3)), axis=-1)
    equilibrium = expected_forcing / decay_rate
    expected = equilibrium[:, None] + (np.asarray(initial) - equilibrium)[:, None] * np.exp(
        -decay_rate[:, None] * times
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=1e-15)


@pytest.mark.parametrize("radius_ratio", [1.2, 2.0, 5.0])
def test_absorbing_twist_reference_obeys_ribbons_and_local_energy_balance(radius_ratio):
    """Verify the analytic history independently of magnetic assembly.

    Integrate the geometric ribbon inductance, apply the full sheet
    tensor and vector outgoing characteristic, and compare their power
    with d(J*F^2/(2*mu0))/dt per unit dipole flux and longitude.
    """
    xp = get_array_module()
    a, moment, etaP, speed = 6.5e6, 8e15, 0.1, 8e5
    R, fc = radius_ratio * a, 1 / radius_ratio
    labels = np.r_[fc * np.array([0.04, 0.5, 0.99]), fc + (1 - fc) * np.array([0.01, 0.5, 0.9])]
    rates = absorbing_twist_decay_rate(
        labels, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
    )
    nodes, weights = roots_legendre(64)
    for f, rate in zip(labels, rates, strict=True):
        F = 0.006 * f  # T m; no assumption about dF/dpsi is needed.
        theta_I = np.arcsin(np.sqrt(f))
        cap = f < fc
        theta_end = np.arcsin(np.sqrt(radius_ratio * f)) if cap else np.pi - theta_I
        theta = (theta_I + theta_end + (theta_end - theta_I) * nodes) / 2
        r = a / f * np.sin(theta) ** 2
        arc_length = r * np.sqrt(1 + 4 / np.tan(theta) ** 2)
        B_magnitude = moment / r**3 * np.sqrt(1 + 3 * np.cos(theta) ** 2)
        inductance = (
            (theta_end - theta_I)
            / 2
            * np.sum(weights * arc_length / ((r * np.sin(theta)) ** 2 * B_magnitude))
        )

        Omega, power = [], []
        for end, (theta, r) in enumerate(((theta_I, a), (theta_end, R if cap else a))):
            s, c = np.sin(theta), np.cos(theta)
            B0 = moment / r**3 * np.array([2 * c, s, 0.0])
            direction = B0 / np.linalg.norm(B0)
            if cap and end == 1:
                b = np.array([0.0, 0.0, F / (r * s)])
                E = -np.sign(B0[0]) * speed * np.cross(direction, b)
                power.append(np.cross(E, b)[0] / (MU0 * abs(B0[0])))
            else:
                K = np.array([0.0, -F / (MU0 * r * s), 0.0])
                tensor = perpendicular_resistance_tensor(etaP, 0, xp.asarray(direction[:, None]))
                E = np.asarray(tensor[:, :, 0]) @ K
                power.append(K @ E / abs(B0[0]))
            grad_psi = moment / r**2 * np.array([-(s**2), 2 * s * c, 0.0])
            Omega.append(-E @ grad_psi / (grad_psi @ grad_psi))
            np.testing.assert_allclose(E @ direction, 0, atol=1e-18)
        Fdot = (Omega[1] - Omega[0]) / inductance
        np.testing.assert_allclose(Fdot, -rate * F, rtol=3e-13)
        np.testing.assert_allclose(inductance * F * Fdot / MU0, -sum(power), rtol=3e-13)
        assert min(power) > 0

    pole = absorbing_twist_decay_rate(
        0.0, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
    )
    np.testing.assert_allclose(pole, (speed + etaP / MU0) / (R - a), rtol=3e-15)


@pytest.mark.parametrize("radius_ratio", [1.2, 2.0, 5.0])
def test_absorbing_twist_obeys_integral_faraday_across_the_current_sheet(radius_ratio):
    """Check a loop crossing the separator, not just off-sheet lines.

    The meridional surface has coordinates (f,theta), with
    r=a*sin(theta)**2/f and oriented area x_f cross x_theta.
    Boundary Ohm/absorber laws determine E independently of Fdot;
    the loop must enclose the changing flux on BOTH sides.
    """
    xp = get_array_module()
    a, moment, etaP, speed, time = 6.5e6, 8e15, 0.1, 8e5, 20.0
    R, fc = radius_ratio * a, 1 / radius_ratio
    left, right = 0.95 * fc, fc + 0.05 * (1 - fc)
    # One rectangle fits inside both the cap and closed-line regions.
    sine_squared = right + (radius_ratio * left - right) * np.array([0.25, 0.75])
    theta_edges = np.arcsin(np.sqrt(sine_squared))
    nodes, weights = roots_legendre(48)
    u, du = (nodes + 1) / 2, weights / 2
    circulation, flux_rate = 0.0, 0.0
    for cap in (True, False):
        if cap:
            # This change of variables resolves the square-root cusp;
            # it neither moves nor smooths the separating surface.
            f = fc - (fc - left) * u**2
            df = 2 * (fc - left) * u * du
        else:
            f, df = fc + (right - fc) * u, (right - fc) * du
        rate = absorbing_twist_decay_rate(
            f, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
        )
        F = 0.006 * f * (1 + 0.2 * f) * np.exp(-rate * time)
        theta_I = np.arcsin(np.sqrt(f))
        theta_end = np.arcsin(np.sqrt(radius_ratio * f)) if cap else np.pi - theta_I
        Omega = []
        for end, (r, theta) in enumerate(((a, theta_I), (R if cap else a, theta_end))):
            s, c = np.sin(theta), np.cos(theta)
            direction = np.stack((2 * c, s, np.zeros_like(s))) / np.sqrt(1 + 3 * c**2)
            if cap and end == 1:
                b = np.stack((np.zeros_like(s), np.zeros_like(s), F / (r * s)))
                E = -speed * np.cross(direction, b, axis=0)
            else:
                K = np.stack((np.zeros_like(s), -F / (MU0 * r * s), np.zeros_like(s)))
                tensor = perpendicular_resistance_tensor(etaP, 0, xp.asarray(direction))
                E = np.einsum("cdp,dp->cp", tensor, K)
            grad_psi = moment / r**2 * np.stack((-(s**2), 2 * s * c, np.zeros_like(s)))
            Omega.append(-np.sum(E * grad_psi, axis=0) / np.sum(grad_psi**2, axis=0))

        # E=-Omega grad(psi). Interpolate between the actual loads in
        # geometric ribbon distance, not using the analytic decay rate.
        fraction = (np.cos(theta_I) - np.cos(theta_edges[:, None])) / (
            np.cos(theta_I) - np.cos(theta_end)
        )
        Omega_edges = Omega[0] + fraction * (Omega[1] - Omega[0])
        circulation += moment / a * np.sum(df * (Omega_edges[1] - Omega_edges[0]))
        flux_rate += (
            a * (np.cos(theta_edges[0]) - np.cos(theta_edges[1])) * np.sum(df * rate * F / f**2)
        )
    assert flux_rate > 0
    np.testing.assert_allclose(circulation, -flux_rate, rtol=3e-13)

    # At the fixed interface, [b] is tangential but [E] is normal.
    # There is a field-aligned delta current, not a delta curl(E),
    # magnetic monopole sheet, or unaccounted interface dissipation.
    cI = np.sqrt(1 - fc)
    lambda_I = 2 * etaP / (MU0 * R * (1 + 3 * cI**2))
    rates = np.array([lambda_I + speed / (R * cI), lambda_I])
    F = 0.006 * fc * (1 + 0.2 * fc) * np.exp(-rates * time)
    theta = np.mean(theta_edges)
    s, c = np.sin(theta), np.cos(theta)
    r = a * s**2 / fc
    grad_psi = moment / r**2 * np.array([-(s**2), 2 * s * c, 0.0])
    normal = grad_psi / np.linalg.norm(grad_psi)
    direction = np.array([2 * c, s, 0.0]) / np.sqrt(1 + 3 * c**2)
    Omega_I = 2 * etaP * a * cI * F / (MU0 * moment * fc * (4 - 3 * fc))
    Omega = Omega_I - a**2 / (moment * fc**2) * (cI - c) * rates * F
    E = -grad_psi[:, None] * Omega
    jump_E = E[:, 1] - E[:, 0]
    jump_b = np.array([0.0, 0.0, (F[1] - F[0]) / (r * s)])
    current_sheet = np.cross(normal, jump_b) / MU0
    assert np.linalg.norm(jump_E) > 0
    assert np.linalg.norm(current_sheet) > 0
    np.testing.assert_allclose(np.cross(normal, jump_E), 0, atol=1e-20)
    np.testing.assert_allclose(normal @ jump_b, 0, atol=1e-25)
    np.testing.assert_allclose(np.cross(current_sheet, direction), 0, atol=1e-19)
    np.testing.assert_allclose(current_sheet @ E, 0, atol=1e-24)


@pytest.mark.parametrize("radius_ratio", [1.2, 2.0, 5.0])
def test_torsional_energy_weight_matches_full_volume_integration(radius_ratio):
    """The contraction norm counts both caps and the closed region.

    Compare flux-coordinate energy with an independent (r,cos(theta))
    volume integral of b_phi**2/(2*mu0), before and after a sheet forms.
    """
    a, etaP, speed = 6.5e6, 0.1, 8e5
    R, fc = radius_ratio * a, 1 / radius_ratio
    times = np.array([0.0, 20.0, 60.0])
    nodes, weights = roots_legendre(128)
    u, du = (nodes + 1) / 2, weights / 2

    def twist(f):
        rate = absorbing_twist_decay_rate(
            f, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
        )
        return 0.006 * (f * (1 + 0.2 * f))[..., None] * np.exp(-rate[..., None] * times)

    f_cap, f_closed = fc * (1 - u**2), 1 - (1 - fc) * u**2
    f = np.r_[f_cap, f_closed]
    df = np.r_[2 * fc * u * du, 2 * (1 - fc) * u * du]
    # Rationalize cI-cM on caps to retain its finite polar limit.
    measure = np.r_[
        2 * (R - a) / (f_cap * (np.sqrt(1 - f_cap) + u)),
        2 * a * np.sqrt(1 - f_closed) / f_closed**2,
    ]
    flux_energy = np.pi / MU0 * np.sum((df * measure)[:, None] * twist(f) ** 2, axis=0)

    r, dr = R - (R - a) * u**2, 2 * (R - a) * u * du
    junction_mu = np.sqrt(1 - r / R)[:, None]
    mu_cap = np.sqrt(junction_mu**2 + (1 - junction_mu**2) * u**2)
    mu_closed = junction_mu * u
    mu = np.concatenate((mu_cap, mu_closed), axis=1)
    dmu = np.concatenate(((1 - junction_mu**2) * u / mu_cap * du, junction_mu * du), axis=1)
    f = a / r[:, None] * (1 - mu**2)
    # Integrate longitude and the identical southern half explicitly.
    volume_energy = (
        2 * np.pi / MU0 * np.einsum("r,rp,rpt->t", dr, dmu / (1 - mu**2), twist(f) ** 2)
    )
    np.testing.assert_allclose(flux_energy, volume_energy, rtol=8e-12)
    assert np.all(flux_energy > 0)
    assert np.all(np.diff(flux_energy) < 0)


def test_hall_work_is_bounded_by_pedersen_work_even_at_grazing():
    """The weak Hall coupling needs no inverse of the sheet tensor.

    For tangential test currents v,w, |v.R_H.w| <=
    (|etaH|/etaP)*sqrt((v.R_P.v)*(w.R_P.w)). These particular
    directions attain equality, including near and at exactly Br=0.
    """
    xp = get_array_module()
    radial = xp.asarray([-1.0, -0.3, -1e-12, 0.0, 1e-12, 0.3, 1.0])
    direction = xp.stack((radial, xp.sqrt(1 - radial**2), xp.zeros_like(radial)))
    etaP, etaH = 0.1, -0.6
    pedersen = perpendicular_resistance_tensor(etaP, 0, direction)[1:, 1:]
    hall = perpendicular_resistance_tensor(0, etaH, direction)[1:, 1:]
    np.testing.assert_allclose(pedersen[0, 0], etaP * radial**2, rtol=2e-15, atol=0)
    np.testing.assert_allclose(pedersen[1, 1], etaP, rtol=2e-15)
    np.testing.assert_allclose(
        xp.abs(hall[0, 1]),
        abs(etaH) / etaP * xp.sqrt(pedersen[0, 0] * pedersen[1, 1]),
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_array_equal(hall, -xp.swapaxes(hall, 0, 1))
    # The complexified form is sectorial, not merely passive for
    # real self-work. This polarization attains |Im a|=C_H Re a.
    current = xp.stack((xp.ones_like(radial), 1j * radial))
    work = xp.einsum("cp,cdp,dp->p", xp.conj(current), pedersen + hall, current)
    np.testing.assert_allclose(work.real, 2 * etaP * radial**2, rtol=2e-15, atol=0)
    np.testing.assert_allclose(xp.abs(work.imag), abs(etaH) / etaP * work.real, rtol=2e-15, atol=0)


def test_hall_driven_planar_current_step_has_the_expected_inductive_response():
    """An independent Fourier solution resolves the Hall jump mechanism.

    At z=0 prescribe K_x=A H(sin(x/L)), with potential magnetic fields
    in both half-spaces. For q=q_n cos(n*x/L), Ampere gives
    K_y=2*q_n*sin(n*x/L)/mu0. Faraday then gives
    qdot_n + 2*etaP*(n/L)*q_n/mu0 = 2*etaH*b_normal*A/(pi*L)
    for odd n, and zero forcing for even n. The resulting 1/n tail
    is logarithmic in q but has finite magnetic energy. This local
    benchmark prescribes K_x; it is not a full curved-gap solution.
    """
    xp = get_array_module()
    length, etaP, etaH, normal, amplitude = 3e5, 0.1, 0.03, 0.8, 1e-3
    n = np.arange(1, 17)
    k = n / length
    nodes, weights = roots_legendre(64)
    # Separate integration at both steps; do not smooth the forcing.
    angle = np.concatenate(((nodes - 1) * np.pi / 2, (nodes + 1) * np.pi / 2))
    areas = np.tile(weights * np.pi * length / 2, 2)  # per metre along y
    K = np.zeros((2, angle.size, n.size))
    K[1] = 2 * np.sin(angle[:, None] * n) / MU0
    H = diagonal_linear_map(xp.asarray(2 * np.pi * length / (MU0 * k)))
    direction = xp.asarray(np.array([normal, 0.6, 0.0])[:, None])
    resistance = xp.broadcast_to(
        perpendicular_resistance_tensor(etaP, etaH, direction)[1:, 1:], (2, 2, angle.size)
    )
    R = pointwise_component_map(resistance)
    A, electric_rate, _ = magnetic_energy_evolution_operators(
        H,
        as_linear_map(xp.asarray(K), input_shape=(n.size,), output_shape=(2, angle.size)),
        R,
        xp.asarray(areas),
    )
    prescribed_current = xp.asarray(np.stack((amplitude * (angle > 0), np.zeros_like(angle))))
    forcing = electric_rate(R(prescribed_current))
    decay = 2 * etaP * k / MU0
    expected_forcing = 2 * etaH * normal * amplitude / (np.pi * length) * (n % 2)
    np.testing.assert_allclose(A.to_matrix(), -np.diag(decay), rtol=3e-12, atol=3e-13)
    np.testing.assert_allclose(forcing, expected_forcing, rtol=3e-12, atol=1e-22)
    times = np.array([0.0, 0.4, 2.0])
    advance = prepare_linear_evolution(A, forcing, method="exponential")
    actual = np.concatenate(list(advance(xp.zeros(n.size), times)), axis=-1)
    expected = expected_forcing[:, None] / decay[:, None] * -np.expm1(-decay[:, None] * times)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=2e-21)


def test_weak_induction_energy_balance_is_basis_covariant_and_backend_native():
    """Hall cancels without state whitening or a numerical cutoff."""
    xp = get_array_module()
    rng = np.random.default_rng(456)
    field = rng.normal(size=(12, 4))
    H = field.T @ field
    K = rng.normal(size=(2, 5, 4))
    resistance = np.stack(
        (np.stack((np.ones(5), -np.arange(5))), np.stack((np.arange(5), 2 * np.ones(5))))
    )
    areas = np.linspace(0.5, 1.5, 5)
    J = rng.normal(size=(3, 4))
    Y = np.diag([2.0, 3.0, 4.0])
    electric = rng.normal(size=(2, 5))
    chi = rng.normal(size=3)
    state = rng.normal(size=4)
    operators = magnetic_energy_evolution_operators(
        xp.asarray(H),
        as_linear_map(xp.asarray(K), input_shape=(4,), output_shape=(2, 5)),
        pointwise_component_map(xp.asarray(resistance)),
        xp.asarray(areas),
        boundary_current=xp.asarray(J),
        boundary_admittance=xp.asarray(Y),
    )
    A, electric_rate, incoming_rate = operators
    rate = (
        A(xp.asarray(state)) + electric_rate(xp.asarray(electric)) + incoming_rate(xp.asarray(chi))
    )
    current = K @ state
    voltage = np.linalg.solve(Y, J @ state) + chi
    E = np.einsum("ijp,jp->ip", resistance, current) + electric
    expected_power = -np.sum(areas * current * E) - (J @ state) @ voltage
    np.testing.assert_allclose(state @ H @ rate, expected_power, rtol=3e-14)

    change = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    transformed = magnetic_energy_evolution_operators(
        xp.asarray(change.T @ H @ change),
        as_linear_map(xp.asarray(K @ change), input_shape=(4,), output_shape=(2, 5)),
        pointwise_component_map(xp.asarray(resistance)),
        xp.asarray(areas),
        boundary_current=xp.asarray(J @ change),
        boundary_admittance=xp.asarray(Y),
    )
    np.testing.assert_allclose(
        change @ transformed[0].to_matrix(), A.to_matrix() @ change, rtol=5e-13, atol=3e-14
    )
    for op in operators:
        values = xp.asarray(rng.normal(size=(*op.input_shape, 2, 3)))
        dual = xp.asarray(rng.normal(size=(*op.output_shape, 2, 3)))
        result = op(values)
        np.testing.assert_allclose(xp.vdot(result, dual), xp.vdot(values, op.adjoint()(dual)))
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(op)(values), result, rtol=2e-13, atol=1e-14)
        matrix = op.to_matrix()
        np.testing.assert_allclose(
            op(values),
            (matrix @ values.reshape(matrix.shape[1], -1)).reshape(result.shape),
            rtol=2e-13,
            atol=1e-14,
        )


def test_diagonal_energy_and_admittance_are_not_materialized(monkeypatch):
    """Known diagonal structure survives both setup solves."""
    xp = get_array_module()
    H, Y = diagonal_linear_map(xp.asarray([2.0, 3.0])), diagonal_linear_map(xp.asarray([4.0]))
    original = type(H).to_matrix

    def no_dense_metrics(self, *args, **kwargs):
        if self is H or self is Y:
            raise AssertionError("A declared diagonal metric needs only division.")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(H), "to_matrix", no_dense_metrics)
    K = as_linear_map(xp.eye(2), input_shape=(2,), output_shape=(2, 1))
    R = pointwise_component_map(xp.eye(2)[:, :, None])
    A, _, _ = magnetic_energy_evolution_operators(
        H, K, R, [1.0], boundary_current=xp.asarray([[1.0, 2.0]]), boundary_admittance=Y
    )
    loss = np.eye(2) + np.outer([1.0, 2.0], [1.0, 2.0]) / 4
    np.testing.assert_allclose(A.to_matrix(), -loss / np.array([2.0, 3.0])[:, None])


@pytest.mark.parametrize("boundary", [None, "voltage", "impedance"])
def test_volume_induction_retains_nonsymmetric_mass_and_physical_energy(boundary):
    """C corrects the induction equation, not the energy definition."""
    xp = get_array_module()
    rng = np.random.default_rng(368)
    H = np.array([[3, 0.2, 0.1], [0.2, 2, 0.3], [0.1, 0.3, 1.5]])
    C = np.array([[0, 0.4, -0.1], [-0.2, 0.1, 0.3], [0.15, -0.1, 0]])
    K = rng.normal(size=(2, 2, 3))
    resistance = np.array([[[1, 2], [-0.3, -0.4]], [[0.3, 0.4], [1.5, 1]]])
    area = np.array([0.6, 1.4])
    state, forcing = rng.normal(size=(3, 2)), rng.normal(size=(2, 2, 2))
    current = np.einsum("cpk,kt->cpt", K, state)
    electric = np.einsum("cdp,dpt->cpt", resistance, current) + forcing
    work = -np.einsum("cpk,p,cpt->kt", K, area, electric)
    kwargs, drive = {}, None
    if boundary == "voltage":
        J, Y = rng.normal(size=(2, 3)), np.array([[2, 0.2], [0.2, 3]])
        drive = rng.normal(size=(2, 2))
        work -= J.T @ (np.linalg.solve(Y, J @ state) + drive)
        kwargs = {"boundary_current": xp.asarray(J), "boundary_admittance": xp.asarray(Y)}
    elif boundary == "impedance":
        G = np.concatenate((np.zeros((1, 2, 3)), rng.normal(size=(2, 2, 3))))
        Z, outer_area = np.diag([0, 2, 3])[:, :, None] * np.ones(2), np.array([1.2, 0.8])
        drive = np.concatenate((np.zeros((1, 2, 2)), rng.normal(size=(2, 2, 2))))
        load = np.einsum("cpk,kt->cpt", G, state)
        outer_electric = np.einsum("cdp,dpt->cpt", Z, load) + drive
        work -= np.einsum("cpk,p,cpt->kt", G, outer_area, outer_electric)
        kwargs = {
            "boundary_magnetic_load": as_linear_map(xp.asarray(G), input_shape=(3,)),
            "boundary_impedance": pointwise_component_map(xp.asarray(Z)),
            "boundary_area_weights": xp.asarray(outer_area),
        }
    operators = magnetic_energy_evolution_operators(
        xp.asarray(H),
        as_linear_map(xp.asarray(K), input_shape=(3,)),
        pointwise_component_map(xp.asarray(resistance)),
        xp.asarray(area),
        volume_induction=xp.asarray(C),
        **kwargs,
    )
    A, electric_rate, boundary_rate = operators
    rate = A(xp.asarray(state)) + electric_rate(xp.asarray(forcing))
    if boundary is None:
        assert boundary_rate is None
    else:
        rate += boundary_rate(xp.asarray(drive))
    np.testing.assert_allclose((H + C) @ rate, work, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(rate, np.linalg.solve(H + C, work), rtol=2e-14, atol=2e-14)
    physical_power = np.sum(state * (H @ rate), axis=0)
    volume_power = np.sum(state * (C @ rate), axis=0)
    np.testing.assert_allclose(
        physical_power, np.sum(state * work, axis=0) - volume_power, rtol=2e-14, atol=2e-14
    )
    assert np.linalg.norm(volume_power) > 0.1
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(A)(xp.asarray(state)), A(xp.asarray(state)), rtol=2e-14)


def test_diagonal_volume_induction_keeps_elementwise_solve(monkeypatch):
    """A diagonal correction need not densify either input operator."""
    xp = get_array_module()
    H = diagonal_linear_map(xp.asarray([2.0, 3.0]))
    C = diagonal_linear_map(xp.asarray([0.5, -0.25]))
    original = type(H).to_matrix

    def no_dense_induction(self, *args, **kwargs):
        if self.is_diagonal:
            raise AssertionError("Diagonal induction needs only division.")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(H), "to_matrix", no_dense_induction)
    K = as_linear_map(xp.eye(2), input_shape=(2,), output_shape=(2, 1))
    R = pointwise_component_map(xp.eye(2)[:, :, None])
    A, electric, _ = magnetic_energy_evolution_operators(H, K, R, [1.0], volume_induction=C)
    expected = -np.diag(1 / np.array([2.5, 2.75]))
    np.testing.assert_allclose(A(xp.eye(2)), expected)
    np.testing.assert_allclose(electric(xp.eye(2).reshape(2, 1, 2)), expected)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (1, 2, 2)])
def test_volume_induction_checks_the_magnetic_state_shape(shape):
    """Equal flat size alone does not identify scientific state axes."""
    xp = get_array_module()
    K = as_linear_map(xp.eye(2), input_shape=(2,), output_shape=(2, 1))
    with pytest.raises(ValueError, match="volume_induction must act on the magnetic state"):
        magnetic_energy_evolution_operators(
            xp.eye(2),
            K,
            pointwise_component_map(xp.eye(2)[:, :, None]),
            [1.0],
            volume_induction=as_linear_map(xp.zeros(shape), input_shape=(shape[-1],)),
        )
