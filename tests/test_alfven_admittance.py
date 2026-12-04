"""Oblique FAC/voltage loads and grazing-field energy."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid, SphericalTransform, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, get_backend
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.alfven import (
    alfven_boundary_operators,
    alfven_reference_operators,
    alfven_surface_admittance_operator,
    dipole_boundary_induction_operator,
    dipole_boundary_voltage_embedding,
)
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def test_changing_normal_field_has_compatible_faraday_and_grazing_traces():
    """Changing Br has a finite ideal E, including at the equator."""
    xp = get_array_module()
    normal_basis, voltage_basis = SHBasis(4, 4), SHBasis(5, 4)
    grid, radius = gauss_legendre_grid(11), 1.3e7
    induction = dipole_boundary_induction_operator(normal_basis, voltage_basis, grid, radius)
    rng = np.random.default_rng(521)
    rate = xp.asarray(rng.normal(size=(normal_basis.coefficient_count, 2, 3)) * 1e-10)
    E = induction(rate)
    transform = SphericalTransform(voltage_basis, grid, area_weighted=True)
    coefficients = transform.helmholtz_analysis_operator(E[1:])
    # Helmholtz coefficients here multiply angular gradients (V/m),
    # not dimensional voltage gradients: curl has one factor of 1/R.
    curl = voltage_basis.helmholtz_radial_curl_operator()(coefficients) / radius
    np.testing.assert_allclose(
        voltage_basis.scalar_evaluation_operator(grid)(curl),
        -normal_basis.scalar_evaluation_operator(grid)(rate),
        rtol=2e-12,
        atol=1e-22,
    )
    equator = SphericalGrid(theta=np.full(17, 90.0), phi=np.arange(17) * 360 / 17)
    equatorial_E = voltage_basis.helmholtz_synthesis_operator(equator)(coefficients)
    np.testing.assert_allclose(equatorial_E[0], 0, atol=2e-17)

    # The particular field fixes only the inhomogeneous trace, leaving
    # every admissible homogeneous voltage free in the boundary load.
    embedding = dipole_boundary_voltage_embedding(voltage_basis)
    gradient = voltage_basis.surface_gradient_operator(grid) @ embedding
    work = gradient.adjoint()(E[1:] * xp.asarray(grid.area_weights)[None, :, None, None])
    np.testing.assert_allclose(work, 0, atol=3e-17)
    dual = xp.asarray(rng.normal(size=induction.output_shape + (2, 3)))
    np.testing.assert_allclose(
        xp.vdot(dual, E), xp.vdot(induction.adjoint()(dual), rate), rtol=2e-12
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(induction)(rate), E, rtol=2e-12, atol=1e-17)


def test_normal_induction_rejects_a_voltage_space_missing_grazing_trace_modes():
    """Highest-order normal modes need one extra voltage degree."""
    basis = SHBasis(4, 4)
    with pytest.raises(ValueError, match="odd-parity modes"):
        dipole_boundary_induction_operator(basis, basis, gauss_legendre_grid(9), 1.3e7)


@pytest.mark.parametrize("boris_speed", [None, 9e5])
def test_surface_admittance_matches_outgoing_wave_power_and_current_moments(boris_speed):
    """Derive the weak current from n×b/mu0 of a pure outgoing wave."""
    xp = get_array_module()
    rng = np.random.default_rng(736)
    B = rng.normal(size=(3, 8)) * 3e-5
    normal = rng.normal(size=B.shape)
    normal /= np.linalg.norm(normal, axis=0)
    direction = B / np.linalg.norm(B, axis=0)
    bn = np.sum(direction * normal, axis=0)
    density = np.geomspace(1e-19, 1e-17, 8)
    speed = (
        MU0 * density / np.sum(B**2, axis=0) + (0 if boris_speed is None else 1 / boris_speed**2)
    ) ** -0.5
    areas = np.linspace(0.5, 2.5, 8) * 1e10
    gradient = rng.normal(size=(3, 8, 4)) / 1e7
    gradient -= normal[:, :, None] * np.einsum("cp,cpk->pk", normal, gradient)
    voltage = rng.normal(size=(4, 2, 3)) * 1e4
    G = as_linear_map(xp.asarray(gradient), input_shape=(4,), output_shape=(3, 8))
    Y = alfven_surface_admittance_operator(
        G,
        xp.asarray(B),
        xp.asarray(density),
        xp.asarray(normal),
        xp.asarray(areas),
        boris_speed=boris_speed,
    )
    electric_t = -np.einsum("cpk,kij->cpij", gradient, voltage)
    # Away from grazing, ideal E determines its normal component.
    electric = electric_t - normal[:, :, None, None] * (
        np.einsum("cp,cpij->pij", direction, electric_t) / bn[:, None, None]
    )
    magnetic = (
        np.sign(bn)[None, :, None, None]
        * np.cross(direction[:, :, None, None], electric, axis=0)
        / speed[None, :, None, None]
    )
    surface_current = np.cross(normal[:, :, None, None], magnetic, axis=0) / MU0
    # div_S(n×b)=-mu0*j_out. Integrating by parts gives
    # J_k=integral(grad(Y_k)·(n×b)/mu0 dS).
    expected_J = np.einsum("cpk,cpij,p->kij", gradient, surface_current, areas)
    np.testing.assert_allclose(Y(xp.asarray(voltage)), expected_J, rtol=2e-13, atol=1e-11)
    power = np.einsum("cpij,cp,p->ij", np.cross(electric, magnetic, axis=0), normal, areas) / MU0
    np.testing.assert_allclose(np.einsum("kij,kij->ij", voltage, expected_J), power, rtol=2e-13)
    assert np.all(power > 0)
    np.testing.assert_allclose(Y.to_matrix(), Y.adjoint().to_matrix(), rtol=2e-13, atol=1e-13)
    np.testing.assert_allclose(Y(xp.asarray(voltage)), expected_J, rtol=2e-13, atol=1e-11)


def _dipole_boundary(order, *, inadmissible=False, basis=None):
    """Integrate open hemispheres without moving tangent nodes."""
    z, weights = roots_legendre(order)
    z, weights = (z + 1) / 2, weights / 2
    z, weights = np.r_[z, -z], np.tile(weights, 2)
    longitude = 2 * np.pi * np.arange(12) / 12
    z, phi = np.meshgrid(z, longitude, indexing="ij")
    z, phi = z.ravel(), phi.ravel()
    sin_theta = np.sqrt(1 - z**2)
    radius, field_scale, speed = 1e7, 8e-6, 8e5
    B = field_scale * np.stack((2 * z, sin_theta, np.zeros_like(z)))
    normal = np.broadcast_to([[1.0], [0.0], [0.0]], B.shape)
    density = np.sum(B**2, axis=0) / (MU0 * speed**2)
    areas = radius**2 * np.repeat(weights, longitude.size) * (2 * np.pi / longitude.size)
    if inadmissible:
        # V=cos(theta) has nonzero gradient at the grazing circle.
        gradient = np.stack((np.zeros_like(z), -sin_theta, np.zeros_like(z)))[:, :, None]
    else:
        # V=(cos²(theta)-1/3, sin(theta)cos(phi),
        #    sin(theta)sin(phi), cos³(theta)).
        # All have d_theta V=0 at the equator, with no constant gauge.
        gradient = np.stack(
            (
                np.zeros((z.size, 4)),
                np.stack(
                    (-2 * z * sin_theta, z * np.cos(phi), z * np.sin(phi), -3 * z**2 * sin_theta),
                    axis=1,
                ),
                np.stack((np.zeros_like(z), -np.sin(phi), np.cos(phi), np.zeros_like(z)), axis=1),
            )
        )
    xp = get_array_module()
    gradient = as_linear_map(
        xp.asarray(gradient / radius), input_shape=(gradient.shape[-1],), output_shape=B.shape
    )
    if basis is not None:
        grid = SphericalGrid(theta=np.rad2deg(np.arccos(z)), phi=np.rad2deg(phi))
        gradient = as_linear_map(
            xp.concatenate(
                (
                    xp.zeros((1, z.size, basis.coefficient_count)),
                    basis.surface_gradient_array(grid) / radius,
                )
            ),
            input_shape=(basis.coefficient_count,),
            output_shape=B.shape,
        ) @ dipole_boundary_voltage_embedding(basis)
    return alfven_surface_admittance_operator(
        gradient, xp.asarray(B), xp.asarray(density), xp.asarray(normal), xp.asarray(areas)
    )


def test_admissible_dipole_voltages_have_convergent_positive_grazing_energy():
    """The physical trace condition makes the oblique load finite."""
    matrices = [np.asarray(_dipole_boundary(order).to_matrix()) for order in (12, 24, 48)]
    assert np.linalg.eigvalsh(matrices[-1]).min() > 0
    np.testing.assert_allclose(matrices[0], matrices[-1], rtol=3e-9, atol=1e-12)
    np.testing.assert_allclose(matrices[1], matrices[-1], rtol=3e-13, atol=1e-12)


def test_finite_grazing_energy_does_not_imply_a_regular_pointwise_current():
    """The weak load includes the equatorial surface-flux jump."""
    z, weights = roots_legendre(48)
    mu, weights = np.r_[(z + 1) / 2, -(z + 1) / 2], np.tile(weights / 2, 2)
    conductance = 1 / (MU0 * 8e5)
    voltage = mu**2 - 1 / 3
    # For this voltage, F=(1-mu²)*Sigma_theta*V' is
    # sign(mu)*(1-mu²)*sqrt(1+3*mu²)/(mu0*vA).
    # j_r=-F'/R² has BOTH a bulk part and -[F]*delta(mu)/R².
    bulk = -conductance * abs(mu) * (1 - 9 * mu**2) / np.sqrt(1 + 3 * mu**2)
    flux_jump = 2 * conductance
    bulk_moment = 2 * np.pi * np.sum(weights * voltage * bulk)
    equatorial_moment = -2 * np.pi * (-1 / 3) * flux_jump
    weak_moment = np.asarray(_dipole_boundary(48).to_matrix())[0, 0]
    np.testing.assert_allclose(weak_moment, bulk_moment + equatorial_moment, rtol=3e-13)
    assert abs(equatorial_moment) > 0.1 * weak_moment
    # The distributional current, unlike its two bulk pieces alone,
    # has zero total current through the closed sphere.
    np.testing.assert_allclose(2 * np.pi * np.sum(weights * bulk), 2 * np.pi * flux_jump)


def test_grazing_voltage_converges_to_the_analytic_regular_current_solution():
    """A smooth FAC can require a nonanalytic, finite-energy voltage."""
    xp = get_array_module()
    z, weights = roots_legendre(96)
    mu, weights = np.r_[(z + 1) / 2, -(z + 1) / 2], np.tile(weights / 2, 2)
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=np.zeros_like(mu))
    radius, speed = 1e7, 8e5
    # Exact solution of -d_mu[(1-mu²)*Sigma_theta*V']/R²=j_r
    # for j_r=mu/(mu0*vA*R²), with regular poles and no equatorial
    # delta current: F=(1-mu²)/(2*mu0*vA), continuous at mu=0.
    exact_voltage = np.sign(mu) * (np.sqrt(1 + 3 * mu**2) - 1) / 3
    exact_gradient = -np.sqrt(1 - mu**2) * abs(mu) / np.sqrt(1 + 3 * mu**2) / radius
    sigma_theta = np.sqrt(1 + 3 * mu**2) / (2 * abs(mu) * MU0 * speed)
    voltage_errors, energy_errors = [], []
    for degree in (3, 7, 15):
        basis = SHBasis(degree, 0)
        embedding = dipole_boundary_voltage_embedding(basis)
        Y = _dipole_boundary(96, basis=basis)
        values = basis.scalar_evaluation_array(grid)
        moments = values.T @ xp.asarray(2 * np.pi * weights * mu / (MU0 * speed))
        coefficients = embedding(xp.linalg.solve(Y.to_matrix(), embedding.adjoint()(moments)))
        voltage = np.asarray(values @ coefficients)
        gradient = np.asarray(basis.surface_gradient_operator(grid)(coefficients))[0] / radius
        voltage_errors.append(
            np.sqrt(
                np.sum(weights * (voltage - exact_voltage) ** 2)
                / np.sum(weights * exact_voltage**2)
            )
        )
        energy_errors.append(
            np.sqrt(
                np.sum(weights * sigma_theta * (gradient - exact_gradient) ** 2)
                / np.sum(weights * sigma_theta * exact_gradient**2)
            )
        )
    assert np.all(np.diff(voltage_errors) < 0)
    assert np.all(np.diff(energy_errors) < 0)
    assert voltage_errors[-1] < 0.015
    assert energy_errors[-1] < 0.11


@pytest.mark.parametrize("normal_cosine", [0.6, 1.0])
@pytest.mark.parametrize("polarity", [-1, 1])
def test_scalar_load_does_not_impose_the_oblique_vector_characteristic(normal_cosine, polarity):
    """Positive boundary work does not make a trace purely outgoing."""
    xp = get_array_module()
    c, speed, magnitude, voltage = normal_cosine, 8e5, 4e-5, 1e3
    sine = np.sqrt(1 - c**2)
    phase = xp.arange(64) * (2 * xp.pi / 64)
    k = 2 * xp.pi / 1e6
    zero = xp.zeros_like(phase)
    # Local Cartesian surface n=z, h=(sin(angle),0,cos(angle)).
    # Phi=V*cos(k*y), E=(0,V*k*sin(k*y),0) is also ideal.
    gradient = as_linear_map(
        xp.stack((zero, -k * xp.sin(phase), zero))[..., None],
        input_shape=(1,),
        output_shape=(3, phase.size),
    )
    normal = xp.broadcast_to(xp.asarray([[0.0], [0.0], [1.0]]), gradient.output_shape)
    direction = xp.broadcast_to(xp.asarray([[sine], [0.0], [c]]), gradient.output_shape)
    B0 = polarity * magnitude * direction
    density, area = magnitude**2 / (MU0 * speed**2), xp.full(phase.size, 1e12 / phase.size)
    boundary = alfven_reference_operators(gradient, B0, density, normal, area)
    E = -gradient(xp.asarray([voltage]))
    # Fix b_n=0, retaining the tangential part of the outgoing wave.
    b = xp.stack((-c * E[1] / speed, zero, zero))
    J = boundary["current_moments"](b)
    np.testing.assert_allclose(J, boundary["admittance"](xp.asarray([voltage])), rtol=2e-14)
    np.testing.assert_allclose(boundary["incoming_voltage"](xp.stack((E, b))), 0, atol=2e-12)
    np.testing.assert_allclose(xp.sum(E * direction, axis=0), 0, atol=1e-20)
    incoming, _ = alfven_boundary_operators(B0, density, normal)
    np.testing.assert_allclose(incoming(xp.stack((E, b))), sine**2 * E, atol=2e-17)
    power = xp.sum(area * xp.cross(E, b, axis=0)[2] / MU0)
    np.testing.assert_allclose(power, voltage * J[0], rtol=2e-14)
    assert power > 0


def test_independent_radiation_loads_do_not_match_the_closed_line_limit():
    """Record an analytic junction counterexample.

    Initially alpha is constant, b_phi=mu0*alpha*M*sin(theta)/r².
    The outgoing scalar load gives Omega_M -> -mu0*alpha*vA at the
    northern grazing endpoint, whereas a vanishing exterior
    connector would require the two upper endpoint covectors to agree.
    """
    xp = get_array_module()
    a, R, moment, alpha, speed, etaP = 6.5e6, 13e6, 8e15, 1e-6, 8e5, 0.1
    # Approach the last gap-closed line from each side, without
    # placing a quadrature node exactly on the grazing circle.
    label = (a / R) * np.array([1 - 1e-12, 1 + 1e-12])
    theta_start = np.arcsin(np.sqrt(label))
    theta_end = np.array([np.arcsin(np.sqrt(label[0] * R / a)), np.pi - theta_start[1]])
    geometry = dipole_ribbon_quadrature(
        moment / a * label,
        [0, 0],
        np.rad2deg(theta_start),
        np.rad2deg(theta_end),
        dipole_moment=moment,
    )
    r, theta = geometry["r"], xp.deg2rad(geometry["theta"])
    unit_twist = xp.stack((xp.zeros_like(r), xp.zeros_like(r), 1 / (r * xp.sin(theta))))
    inductance = ribbon_flux_operator(geometry["area_weights"])(unit_twist.reshape(3, -1))[0]

    # Compute ionospheric endpoint E from the actual full tensor/jump
    # law, independently of the scalar torsional load formula.
    theta = xp.deg2rad(geometry["endpoint_theta"]).ravel()
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction /= xp.linalg.norm(direction, axis=0)
    K = xp.stack((-alpha * moment / a**2 * xp.sin(theta), xp.zeros_like(theta)))
    electric = xp.einsum(
        "cdp,dp->cp", perpendicular_resistance_tensor(etaP, 0, direction)[:, 1:], K
    )
    covectors = xp.einsum(
        "elcp,ecp->elp",
        geometry["endpoint_tangents"],
        electric.reshape(3, 2, 2).transpose(1, 0, 2),
    )
    endpoint_difference = np.asarray(covectors[0, 0] - covectors[1, 0]).copy()
    # Replace the first line's upper endpoint by the exact outgoing
    # voltage solution: e_psi=-Omega_M, E=-Omega_M*grad(psi).
    omega_upper = -MU0 * alpha * speed / np.sqrt(1 + 3 * np.cos(theta_end[0]) ** 2)
    endpoint_difference[0] = float(covectors[0, 0, 0]) + omega_upper
    # Here b_phi is a pure transverse wave perturbation. The same E
    # satisfies the vector incoming characteristic, so the mismatch
    # is not a peculiarity of the scalar reduction or potential field.
    cosine, sine = np.cos(theta_end[0]), np.sin(theta_end[0])
    B0 = xp.asarray([[2 * cosine], [sine], [0.0]]) * moment / R**3
    b = xp.asarray([[0.0], [0.0], [MU0 * alpha * moment * sine / R**2]])
    psi = moment / a * label[0]
    E_upper = -omega_upper * xp.asarray([[-psi / R], [2 * psi * cosine / (R * sine)], [0.0]])
    incoming, _ = alfven_boundary_operators(
        B0, xp.sum(B0**2) / (MU0 * speed**2), xp.asarray([[1.0], [0.0], [0.0]])
    )
    np.testing.assert_allclose(incoming(xp.stack((E_upper, b))), 0, atol=3e-19)
    rates = endpoint_difference / np.asarray(inductance)
    cosine_inner = np.sqrt(1 - a / R)
    closed_limit = -2 * etaP * alpha * moment / (R**2 * (1 + 3 * cosine_inner**2))
    jump = -MU0 * alpha * moment * speed / (R**2 * cosine_inner)
    np.testing.assert_allclose(rates[1], closed_limit, rtol=3e-11)
    np.testing.assert_allclose(rates[0] - rates[1], jump, rtol=3e-6)
    assert abs(jump) > 10 * abs(closed_limit)


def test_unrestricted_grazing_voltage_does_not_acquire_a_false_finite_limit():
    """An arbitrary SH voltage can hide a logarithmic divergence."""
    energies = [
        float(np.asarray(_dipole_boundary(order, inadmissible=True).to_matrix())[0, 0])
        for order in (12, 24, 48, 96)
    ]
    increments = np.diff(energies)
    assert np.all(increments > 1)
    np.testing.assert_allclose(increments[1:] / increments[:-1], 1, rtol=0.04)


def test_admittance_rejects_tangent_nodes_instead_of_displacing_them():
    """A shifted point would silently alter the physical boundary."""
    xp = get_array_module()
    gradient = as_linear_map(xp.ones((3, 1, 1)), input_shape=(1,), output_shape=(3, 1))
    with pytest.raises(ValueError, match="tangent"):
        alfven_surface_admittance_operator(
            gradient, [[0], [1e-5], [0]], 1e-18, [[1], [0], [0]], [1]
        )


@pytest.mark.parametrize("max_order", [0, 3])
def test_dipole_voltage_space_enforces_the_trace_without_deleting_odd_parity(max_order):
    """Keep cos³(theta) and even parity, without a voltage gauge."""
    xp = get_array_module()
    basis = SHBasis(6, max_order)
    embedding = dipole_boundary_voltage_embedding(basis)
    longitude = np.linspace(0, 360, 47, endpoint=False)
    equator = SphericalGrid(theta=np.full(longitude.size, 90.0), phi=longitude)
    derivative = basis.surface_gradient_array(equator)[0]
    matrix = embedding.to_matrix()
    np.testing.assert_allclose(derivative @ matrix, 0, atol=3e-14)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(matrix.shape[1]), atol=3e-14)
    # cos³(theta) = 3/5 P_1(cos(theta)) + 2/5 P_3(cos(theta)).
    cubic = xp.asarray(((basis.n == 1) * 3 / 5 + (basis.n == 3) * 2 / 5) * (basis.m == 0))
    np.testing.assert_allclose(embedding(embedding.adjoint()(cubic)), cubic, atol=3e-14)
    even = np.diag(((basis.n - basis.m) % 2 == 0).astype(float))
    np.testing.assert_allclose(embedding(embedding.adjoint()(xp.asarray(even))), even, atol=3e-14)
    assert embedding.input_shape == (basis.coefficient_count - (2 * max_order + 1),)


def test_dipole_voltage_embedding_rejects_a_retained_gauge_or_empty_space():
    """Remove real gauges explicitly instead of pseudoinverting them."""
    with pytest.raises(ValueError, match="mean-free"):
        dipole_boundary_voltage_embedding(SHBasis(3, 2, mean_free=False))
    with pytest.raises(ValueError, match="no nonconstant"):
        dipole_boundary_voltage_embedding(SHBasis(1, 0))


def test_constrained_sh_admittance_converges_and_recovers_the_cubic_voltage_energy():
    """The usable SH boundary space has positive, finite energy."""
    xp = get_array_module()
    basis = SHBasis(6, 3)
    embedding = dipole_boundary_voltage_embedding(basis)
    matrices = [
        np.asarray(_dipole_boundary(order, basis=basis).to_matrix()) for order in (12, 24, 48)
    ]
    assert np.linalg.eigvalsh(matrices[-1]).min() > 0
    np.testing.assert_allclose(matrices[0], matrices[-1], rtol=3e-9, atol=2e-9)
    np.testing.assert_allclose(matrices[1], matrices[-1], rtol=3e-13, atol=3e-13)
    cubic = xp.asarray(((basis.n == 1) * 3 / 5 + (basis.n == 3) * 2 / 5) * (basis.m == 0))
    voltage = embedding.adjoint()(cubic)
    polynomial_energy = np.asarray(_dipole_boundary(48).to_matrix())[3, 3]
    np.testing.assert_allclose(voltage @ matrices[-1] @ voltage, polynomial_energy, rtol=3e-14)


@pytest.mark.parametrize("dipole", [False, True])
@pytest.mark.parametrize("boris_speed", [None, 9e5])
def test_reference_drive_is_unchanged_by_superposed_outgoing_fields(dipole, boris_speed):
    """Extract only the incident part of the reference field."""
    xp = get_array_module()
    basis, grid = SHBasis(3, 2), gauss_legendre_grid(9)
    radius = 1e7
    gradient = as_linear_map(
        xp.concatenate(
            (
                xp.zeros((1, grid.size, basis.coefficient_count)),
                basis.surface_gradient_array(grid) / radius,
            )
        ),
        input_shape=(basis.coefficient_count,),
        output_shape=(3, grid.size),
    )
    theta = xp.deg2rad(grid.theta)
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    if dipole:
        gradient = gradient @ dipole_boundary_voltage_embedding(basis)
        B = 8e-6 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    else:
        B = -2e-5 * normal
    density = xp.linspace(3e-19, 2e-18, grid.size)
    strength = xp.linalg.norm(B, axis=0)
    direction = B / strength
    bn = xp.sum(direction * normal, axis=0)
    speed = (
        MU0 * density / strength**2 + (0 if boris_speed is None else 1 / boris_speed**2)
    ) ** -0.5
    boundary = alfven_reference_operators(
        gradient, B, density, normal, radius**2 * grid.area_weights, boris_speed=boris_speed
    )
    rng = np.random.default_rng(902)
    potentials = xp.asarray(rng.normal(size=(3, *gradient.input_shape, 2, 3)) * 1e4)

    # First two fields are a reference with incident AND outgoing waves.
    # Third is an independent outgoing ionospheric correction.
    fields = []
    for potential, sign in zip(potentials, [-1, 1, 1], strict=True):
        electric_t = -gradient(potential)
        electric = electric_t - normal[..., None, None] * (
            xp.sum(direction[..., None, None] * electric_t, axis=0) / bn[:, None, None]
        )
        magnetic = (
            sign
            * xp.sign(bn)[None, :, None, None]
            * xp.cross(direction[..., None, None], electric, axis=0)
            / speed[None, :, None, None]
        )
        fields.append(xp.stack((electric, magnetic)))
    reference = fields[0] + fields[1]
    correction = fields[2]
    incoming = boundary["incoming_voltage"]
    np.testing.assert_allclose(incoming(reference), 2 * potentials[0], rtol=3e-12, atol=1e-9)
    np.testing.assert_allclose(incoming(correction), 0, atol=1e-9)
    np.testing.assert_allclose(
        incoming(reference + correction), incoming(reference), rtol=3e-12, atol=1e-9
    )
    np.testing.assert_allclose(boundary["electric_remainder"](reference[0]), 0, atol=2e-16)
    np.testing.assert_allclose(
        boundary["current_moments"](correction[1]),
        boundary["admittance"](potentials[2]),
        rtol=3e-12,
        atol=1e-8,
    )
    # It is a radiating correction, not a clamp to zero E or B.
    assert float(xp.linalg.norm(correction[0])) > 1e-3
    assert float(xp.linalg.norm(correction[1])) > 1e-9
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(
            jit(incoming)(reference), incoming(reference), rtol=3e-12, atol=1e-9
        )
    dual = xp.asarray(rng.normal(size=incoming.output_shape + (2, 3)))
    np.testing.assert_allclose(
        xp.vdot(dual, incoming(reference)),
        xp.vdot(incoming.adjoint()(dual), reference),
        rtol=3e-13,
    )
    matrix = incoming.to_matrix()
    expected = (matrix @ reference.reshape(incoming.shape[1], -1)).reshape(
        incoming.output_shape + (2, 3)
    )
    np.testing.assert_allclose(incoming(reference), expected, rtol=3e-13, atol=1e-9)


def test_reference_rotational_electric_field_is_retained_as_an_explicit_remainder():
    """Retain the reference's rotational electric field."""
    xp = get_array_module()
    basis, grid = SHBasis(3, 2), gauss_legendre_grid(7)
    radius, speed = 1e7, 8e5
    G = basis.surface_gradient_array(grid) / radius
    gradient = as_linear_map(
        xp.concatenate((xp.zeros((1, grid.size, basis.coefficient_count)), G)),
        input_shape=(basis.coefficient_count,),
        output_shape=(3, grid.size),
    )
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    boundary = alfven_reference_operators(
        gradient, 4e-5 * normal, (4e-5 / speed) ** 2 / MU0, normal, radius**2 * grid.area_weights
    )
    potential = xp.arange(1, basis.coefficient_count + 1) * 1e3
    curl_free = -gradient(potential)
    rotational = xp.cross(normal, gradient(0.4 * potential), axis=0)
    electric = curl_free + rotational + normal * 0.001
    np.testing.assert_allclose(
        boundary["electric_remainder"](electric), rotational, rtol=3e-12, atol=1e-16
    )
    incoming = boundary["incoming_voltage"](xp.stack((electric, xp.zeros_like(electric))))
    np.testing.assert_allclose(incoming, potential, rtol=3e-12, atol=1e-9)
    # A potential magnetic trace has no radial curl/current moment.
    np.testing.assert_allclose(
        boundary["current_moments"](gradient(potential) * 1e-6), 0, atol=1e-7
    )
