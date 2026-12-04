"""One magnetic rate must close sheet Faraday, gap mapping and the load.

An independent smooth axisymmetric manufactured solution has two states:
inner dipolar Br=q*cos(theta), and b_phi=beta*(a/r)^3*sin(theta)^3/2.
Both states and their rates can be nonzero. Prescribed sheet forcing and
incoming drive make this history an exact solution, not an unforced
two-mode approximation to arbitrary conductances or MAGE data.

The upper voltage functions follow from the manufactured induction and
the Alfvén response. They are supplied as ordinary LinearMaps: no new
basis class, volume electric state, SVD or equation-residual fit.
"""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    get_backend,
    pointwise_component_map,
)
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
)
from scripts.tools.check_dipole_gap import boundary_quadrature

from pynamit.simulation.electrodynamics.alfven import alfven_reference_operators
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


def _fields(radius, theta, state, rate, a, R):
    """Analytic spherical B and E; metres, radians, T, T/s."""
    xp = get_array_module(state, rate)
    radius, theta = xp.asarray(radius), xp.asarray(theta)
    q, beta = state
    qdot, betadot = rate
    sine, cosine = xp.sin(theta), xp.cos(theta)
    ratio, denominator = (a / R) ** 3, 1 - (a / R) ** 3
    radial = ((a / radius) ** 3 - ratio) / denominator
    B = xp.stack(
        (
            q * radial * cosine,
            q * ((a / radius) ** 3 / 2 + ratio) / denominator * sine,
            beta * (a / radius) ** 3 * sine**3 / 2,
        )
    )
    E = xp.stack(
        (
            -betadot * a**3 / (2 * radius**2) * sine**2 * cosine,
            betadot * a**3 / radius**2 * sine * cosine**2,
            -qdot * radius * radial * sine / 2,
        )
    )
    return B, E


def _voltage_derivatives(theta):
    """Radian theta derivatives of dimensionless upper voltages.

    V1=mu^3/3 supplies induction. V2=sign(mu)*(mu^2/2-mu^4/4)
    supplies the outgoing response to beta for constant mass density.
    V2 is C1 across grazing, has finite Alfvén energy, and is not a
    finite SH expansion. Neither function is a constant voltage gauge.
    """
    xp = get_array_module(theta)
    sine, mu = xp.sin(theta), xp.cos(theta)
    return -xp.stack((mu**2 * sine, xp.abs(mu) * sine**3), axis=-1)


@pytest.fixture
def closure():
    """Assemble the numerical magnetic space, not the expected rates."""
    xp = get_array_module()
    a, R, moment, speed = 6.5e6, 13e6, 8e15, 8e5
    basis = SHBasis(3, 0)
    solid = SolidHarmonicOperators(basis)
    modes = [(0, 1)]
    source = current_potential_source(basis, modes)
    normal_trace = xp.asarray(np.stack((basis.n == 1, np.zeros(basis.coefficient_count))))

    def field(grid, radius):
        potential = gap_boundary_field_operator(
            solid, grid, radius, inner_radius=a, outer_radius=R
        )(normal_trace)
        current = current_potential_field_operator(
            basis, modes, source, grid, radius, inner_radius=a, outer_radius=R
        ).to_array()[..., 0]
        return as_linear_map(
            xp.stack((potential, current), axis=-1), input_shape=(2,), output_shape=(3, grid.size)
        )

    # Splitting at mu=0 integrates the absolute value in the load;
    # the physical fields and both voltage functions remain unchanged.
    grid = boundary_quadrature([-1, 0, 1], 20, 1)
    theta = xp.deg2rad(xp.asarray(grid.theta))
    below = xp.stack((xp.zeros_like(theta), -xp.sin(theta), xp.zeros_like(theta)))
    jump = field(grid, a).to_array() - xp.stack((below, xp.zeros_like(below)), axis=-1)
    K = as_linear_map(
        xp.stack((-jump[2], jump[1])) / MU0, input_shape=(2,), output_shape=(2, grid.size)
    )
    # Analytic volume integrals, including the lower potential field.
    H = diagonal_linear_map(
        a**3
        / MU0
        * xp.asarray([2 * xp.pi / (1 - (a / R) ** 3), 16 * xp.pi / 105 * (1 - (a / R) ** 3)])
    )
    derivative = _voltage_derivatives(theta)
    gradient = as_linear_map(
        xp.stack((xp.zeros_like(derivative), derivative / R, xp.zeros_like(derivative))),
        input_shape=(2,),
        output_shape=(3, grid.size),
    )
    return a, R, moment, speed, grid, field, K, H, gradient


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("rate", [(2e-11, 0.0), (0.0, -3e-11), (2e-11, -3e-11)])
def test_one_rate_closes_sheet_gap_and_upper_boundary(closure, polarity, rate):
    """Recover the prescribed rate, then check both endpoints."""
    xp = get_array_module()
    a, R, moment, speed, grid, field, K, H, gradient = closure
    moment *= polarity
    theta = xp.deg2rad(xp.asarray(grid.theta))
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    B0 = moment / R**3 * direction
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    density = moment**2 / (R**6 * MU0 * speed**2)
    boundary = alfven_reference_operators(
        gradient, B0, density, normal, R**2 * xp.asarray(grid.area_weights)
    )
    resistance = perpendicular_resistance_tensor(
        0.1, 0.03, polarity * direction / xp.linalg.norm(direction, axis=0)
    )
    J = boundary["current_moments"] @ field(grid, R)
    A, electric_rate, incoming_rate = magnetic_energy_evolution_operators(
        H,
        K,
        pointwise_component_map(resistance[1:, 1:]),
        a**2 * xp.asarray(grid.area_weights),
        boundary_current=J,
        boundary_admittance=boundary["admittance"],
    )
    state, expected = xp.asarray([1.7e-9, -0.9e-9]), xp.asarray(rate)
    _, E_sheet = _fields(a, theta, state, expected, a, R)
    # This is prescribed manufactured forcing, not a correction computed
    # from a numerical residual. It can equally be supplied as -u x B0.
    E_forcing = E_sheet[1:] - xp.einsum("cdp,dp->cp", resistance[1:, 1:], K(state))
    # Derived directly from E_M and the outgoing Alfvén wave, without
    # using J, Y_A^{-1}, the energy assembly, or its computed rate.
    chi = xp.stack((expected[1] * a**3 / R, -state[1] * speed * a**3 / R**2))
    actual = A(state) + electric_rate(E_forcing) + incoming_rate(chi)
    np.testing.assert_allclose(actual, expected, rtol=4e-12, atol=2e-23)

    # The upper closure must affect the rate in this example.
    no_upper_drive = A(state) + electric_rate(E_forcing)
    assert abs(float(no_upper_drive[1] - expected[1])) > 1e-12
    voltage = xp.linalg.solve(boundary["admittance"].to_matrix(), J(state)) + chi
    np.testing.assert_allclose(voltage, [expected[1] * a**3 / R, 0], rtol=4e-13, atol=5e-12)
    np.testing.assert_allclose(
        -gradient(voltage),
        _fields(R, theta, state, expected, a, R)[1] * xp.asarray([[0.0], [1.0], [1.0]]),
        atol=3e-17,
    )
    # An off-grid check of the physical shear load, not just Y_A*V=J.
    upper_theta = xp.asarray([0.25, 0.91, 1.41, 1.73, 2.09, 2.83])
    dV = _voltage_derivatives(upper_theta)
    B_upper = _fields(R, upper_theta, state, expected, a, R)[0]
    E_upper = -(dV @ voltage) / R
    E_incoming = -(dV @ chi) / R
    outgoing = 2 * speed * xp.abs(xp.cos(upper_theta)) * B_upper[2]
    np.testing.assert_allclose(E_upper - E_incoming, outgoing, rtol=4e-13, atol=3e-17)

    # Include northern/southern caps and closed lines crossing the apex.
    f = xp.asarray([0.12, 0.31, 0.12, 0.31, 0.63, 0.81])
    start = xp.arcsin(xp.sqrt(f))
    end = xp.arcsin(xp.sqrt(R / a * f[:2]))
    end = xp.concatenate((end, xp.pi - end, xp.pi - start[4:]))
    start = xp.where(xp.asarray([False, False, True, True, False, False]), xp.pi - start, start)
    ribbon = dipole_ribbon_quadrature(
        moment / a * f,
        xp.zeros_like(f),
        xp.rad2deg(start),
        xp.rad2deg(end),
        dipole_moment=moment,
        quadrature_order=32,
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    samples = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    Bdot = field(samples, ribbon["r"].ravel())(actual)
    E_start = _fields(a, start, state, expected, a, R)[1]
    r_end = xp.asarray([R, R, R, R, a, a])
    E_end = _fields(r_end, end, state, expected, a, R)[1]
    np.testing.assert_allclose(transport(E_start) + induction(Bdot), E_end, rtol=4e-12, atol=3e-17)

    # Check the same computed rate at interior points as well,
    # including both closed-line apices.
    middle = (start + end) / 2
    ribbon = dipole_ribbon_quadrature(
        moment / a * f,
        xp.zeros_like(f),
        xp.rad2deg(start),
        xp.rad2deg(middle),
        dipole_moment=moment,
        quadrature_order=32,
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    samples = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    reconstructed = transport(E_start) + induction(field(samples, ribbon["r"].ravel())(actual))
    expected_E = _fields(a * xp.sin(middle) ** 2 / f, middle, state, expected, a, R)[1]
    np.testing.assert_allclose(reconstructed, expected_E, rtol=4e-12, atol=3e-17)

    if get_backend() == "jax":
        from jax import jit

        solve_rate = jit(lambda x, E, drive: A(x) + electric_rate(E) + incoming_rate(drive))
        np.testing.assert_allclose(solve_rate(state, E_forcing, chi), expected, atol=2e-23)


def test_manufactured_field_matches_reconstruction_and_full_volume_faraday(closure):
    """Differentiate E without using an induction operator."""
    xp = get_array_module()
    a, R, _, _, _, field, *_ = closure
    r = a * xp.asarray([1.08, 1.36, 1.62, 1.87, 1.42])
    theta = xp.asarray([0.31, 1.02, xp.pi / 2, 2.13, 2.77])
    state, rate = xp.asarray([1.7e-9, -0.9e-9]), xp.asarray([2e-11, -3e-11])
    grid = SphericalGrid(theta=xp.rad2deg(theta), phi=xp.zeros_like(theta))
    B, E = _fields(r, theta, state, rate, a, R)
    np.testing.assert_allclose(field(grid, r)(state), B, rtol=3e-14, atol=1e-24)
    Bdot = field(grid, r)(rate)
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    np.testing.assert_allclose(xp.sum(direction * E, axis=0), 0, atol=3e-20)
    for step in (2e-4, 1e-4):
        dr, dt = xp.zeros_like(E), xp.zeros_like(E)
        for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            radius = r * (1 + offset * step)
            dr += weight * radius * _fields(radius, theta, state, rate, a, R)[1]
            t = theta + offset * step
            shifted = _fields(r, t, state, rate, a, R)[1]
            dt += weight * xp.stack((shifted[0], shifted[1], xp.sin(t) * shifted[2]))
        dr /= 12 * step * r
        dt /= 12 * step
        curl = xp.stack((dt[2] / (r * xp.sin(theta)), -dr[2] / r, (dr[1] - dt[0]) / r))
        np.testing.assert_allclose(curl + Bdot, 0, atol=5e-22)


def test_segment_current_space_converges_to_the_same_coupled_rate():
    """Refine DipoleGap against the same exact driven history.

    Keep normal-field degree, voltage functions and forcing fixed. The
    forcing uses the analytic sheet current, NOT its numerical value:
    no discrete error is fed back into the manufactured data. Only the
    approximation of alpha(f) by constant patches is being refined.
    """
    xp = get_array_module()
    a, R, M, speed = 6.5e6, 13e6, 8e15, 8e5
    state_exact, rate_exact = xp.asarray([1.7e-9, -0.9e-9]), xp.asarray([2e-11, -3e-11])
    output = boundary_quadrature([-1, 0, 1], 80, 1)
    output_theta = xp.deg2rad(xp.asarray(output.theta))
    errors = []
    for bins in (3, 6, 12):
        segments = dipole_gap_segments(
            np.r_[np.linspace(0, 0.5, bins + 1), np.linspace(0.5, 1, bins + 1)[1:]],
            [0, 360],
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
        )
        grid = dipole_boundary_grid(segments, 24, 1)
        gap = DipoleGap(
            segments,
            SHBasis(8, 0),
            grid,
            [a, R],
            current_quadrature_order=32,
            radial_quadrature_order=4,
        )
        theta = xp.deg2rad(xp.asarray(grid.theta))
        dV = _voltage_derivatives(theta)
        gradient = as_linear_map(
            xp.stack((xp.zeros_like(dV), dV / R, xp.zeros_like(dV))),
            input_shape=(2,),
            output_shape=(3, grid.size),
        )
        direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
        normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), direction.shape)
        boundary = alfven_reference_operators(
            gradient,
            M / R**3 * direction,
            M**2 / (R**6 * MU0 * speed**2),
            normal,
            R**2 * xp.asarray(grid.area_weights),
        )
        tensor = perpendicular_resistance_tensor(
            0.1, 0.03, direction / xp.linalg.norm(direction, axis=0)
        )
        ops = gap.evolution_operators(pointwise_component_map(tensor[1:, 1:]), boundary)
        embedding = gap.alpha_operator.to_matrix() * MU0 * M / a**2
        state = embedding.T @ (state_exact[1] * a / M * xp.asarray(segments["psi"]))
        state += gap.inner_Br_operator.adjoint()(state_exact[0] * xp.asarray(gap.basis.n == 1))
        B, E = _fields(a, theta, state_exact, rate_exact, a, R)
        below = xp.stack((-state_exact[0] * xp.sin(theta), xp.zeros_like(theta)))
        jump = B[1:] - below
        K = xp.stack((-jump[1], jump[0])) / MU0
        forcing = E[1:] - xp.einsum("cdp,dp->cp", tensor[1:, 1:], K)
        chi = xp.stack((rate_exact[1] * a**3 / R, -state_exact[1] * speed * a**3 / R**2))
        rate = ops["state"](state) + ops["electric"](forcing) + ops["incoming"](chi)
        errors.append([])
        for radius in (a, 1.4 * a, R):
            actual = gap.field_operators(output, radius)[0](rate)
            exact = _fields(radius, output_theta, rate_exact, xp.zeros(2), a, R)[0]
            weight = xp.asarray(output.area_weights)
            errors[-1].append(
                float(xp.sqrt(xp.sum(weight * (actual - exact) ** 2) / xp.sum(weight * exact**2)))
            )
    errors = np.asarray(errors)
    # Approximately second-order field convergence at all three radii,
    # not merely zero residual in the assembled energy equation.
    assert np.all(errors[1:] < 0.3 * errors[:-1])
    assert np.max(errors[-1]) < 0.006
