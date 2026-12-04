"""Causal magnetic storage and radiation in the slow uniform exterior.

The boundary normal is +z and Fourier amplitudes vary as exp(i k dot x).
These planar identities do not establish a curved dipole boundary model.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import (
    cold_plasma_half_space_admittance,
    quasistatic_half_space_response_operators,
)


@pytest.mark.parametrize("normal_sign", [-1, 1])
def test_normal_trace_has_the_decaying_potential_continuation(normal_sign):
    """Storage has the signs required by divergence and curl."""
    xp = get_array_module()
    k = np.array([1.2e-6, -0.8e-6])
    K = np.linalg.norm(k)
    magnetic, _ = quasistatic_half_space_response_operators(
        [2e-5, -1e-5, normal_sign * 3e-5], 2e-18, k
    )
    b_n = 7e-9 + 2e-9j
    g = np.asarray(magnetic(xp.asarray(b_n)))
    b = np.array([-MU0 * g[1], MU0 * g[0], b_n])
    derivative = np.r_[1j * k, -K]
    np.testing.assert_allclose(b[:2], -1j * k / K * b_n, rtol=2e-14)
    np.testing.assert_allclose(np.cross(derivative, b), 0, atol=2e-29)
    np.testing.assert_allclose(derivative @ b, 0, atol=2e-29)
    # Integrating |b(z)|²/(2 mu0), with b(z)=b(0) exp(-K z),
    # recovers the energy carried by this physical normal trace.
    volume_energy = np.vdot(b, b).real / (4 * MU0 * K)
    np.testing.assert_allclose(volume_energy, abs(b_n) ** 2 / (2 * MU0 * K), rtol=2e-14)


@pytest.mark.parametrize("normal_sign", [-1, 1])
@pytest.mark.parametrize("boris_speed", [None, 9e5])
def test_boundary_power_is_magnetic_energy_rate_plus_radiated_power(normal_sign, boris_speed):
    """Faraday closes a passive boundary without fitted relaxation."""
    xp = get_array_module()
    B = np.array([2e-5, -1e-5, normal_sign * 3e-5])
    density = 2e-18
    k = np.array([1.2e-6, -0.8e-6])
    K = np.linalg.norm(k)
    magnetic, electric = quasistatic_half_space_response_operators(
        B, density, k, boris_speed=boris_speed
    )
    h = B / np.linalg.norm(B)
    speed = (
        MU0 * density / np.dot(B, B) + (0 if boris_speed is None else boris_speed**-2)
    ) ** -0.5
    w = h[:2] - 1j * h[2] * k / K
    E = np.array([1.2e-3 + 0.8e-3j, -0.9e-3 + 1.4e-3j])
    b_n = 7e-9 + 2e-9j
    b_n_rate = -1j * (k[0] * E[1] - k[1] * E[0])
    energy_rate = (b_n.conjugate() * b_n_rate).real / (MU0 * K)
    dissipated_power = abs(np.vdot(w, E)) ** 2 / (MU0 * speed * abs(h[2]))
    g = magnetic(xp.asarray(b_n)) + electric(xp.asarray(E))
    np.testing.assert_allclose(np.vdot(E, g).real, energy_rate + dissipated_power, rtol=3e-14)
    np.testing.assert_allclose(
        np.vdot(E, electric(xp.asarray(E))).real, dissipated_power, rtol=3e-14
    )
    assert dissipated_power > 0
    D = np.asarray(electric.to_matrix())
    np.testing.assert_allclose(D, D.conj().T, rtol=2e-14)
    np.testing.assert_allclose(D @ (np.eye(2) - np.outer(w, w.conj())), 0, atol=5e-16)


@pytest.mark.parametrize("normal_sign", [-1, 1])
def test_voltage_load_retains_its_coupling_to_inductive_electric_field(normal_sign):
    """Scalar conductance is one projection, not the full map."""
    xp = get_array_module()
    direction = np.array([0.48, -0.64, normal_sign * 0.6])
    B, density = 4e-5 * direction, 2e-18
    k = np.array([0.8, 0.6]) * 1e-6
    u = k / np.linalg.norm(k)
    v = np.array([-u[1], u[0]])
    frame = np.column_stack((u, v))
    _, electric = quasistatic_half_space_response_operators(B, density, k)
    response = frame.T @ np.asarray(electric(xp.asarray(frame)))
    speed = np.linalg.norm(B) / np.sqrt(MU0 * density)
    a, b = frame.T @ direction[:2]
    c, C = direction[2], abs(direction[2])
    expected = np.array([[a * a + c * c, b * (a - 1j * c)], [b * (a + 1j * c), b * b]])
    expected /= MU0 * speed * C
    np.testing.assert_allclose(response, expected, rtol=3e-14, atol=2e-16)
    # For E=-i k phi, j_n=i k·g equals the scalar Alfvén load.
    scalar_conductance = (C + a * a / C) / (MU0 * speed)
    np.testing.assert_allclose(response[0, 0], scalar_conductance, rtol=3e-14)
    assert abs(response[0, 1]) > 0.1 * scalar_conductance
    assert abs(response[1, 0]) > 0.1 * scalar_conductance


@pytest.mark.parametrize("frequency_direction", [1.0, 0.3 + 0.8j])
def test_first_omitted_term_and_complex_frequency_convergence(frequency_direction):
    """Check error orders, including errors hidden by large storage."""
    xp = get_array_module()
    direction = np.array([0.5, -0.3, np.sqrt(0.66)])
    B, density = 3e-5 * direction, 2e-18
    k = np.array([0.6, 0.8]) * 1e-6
    K = np.linalg.norm(k)
    u, v = k / K, np.array([-k[1], k[0]]) / K
    speed = np.linalg.norm(B) / np.sqrt(MU0 * density)
    magnetic, electric = quasistatic_half_space_response_operators(B, density, k)
    w = direction[:2] - 1j * direction[2] * u
    first_omitted = np.eye(2) - np.outer(w, w.conj()) - 0.5 * np.outer(v, v)
    # A further Taylor term is not automatically positive storage.
    np.testing.assert_allclose(
        np.linalg.det(first_omitted), -0.5 * (direction[:2] @ v) ** 2, atol=2e-16
    )
    assert np.linalg.eigvalsh(first_omitted).min() < 0
    absolute_errors, gradient_errors, relative_errors = [], [], []
    for magnitude in (1e-2, 1e-3, 1e-4):
        epsilon = magnitude * frequency_direction
        p = epsilon * speed * K
        exact = np.asarray(cold_plasma_half_space_admittance(B, density, k, p)(xp.eye(2)))
        # Surface Faraday supplies b_n, without a timestep-based load.
        normal_trace = xp.asarray(-1j * K * v / p)
        approximation = np.asarray(magnetic(normal_trace) + electric(xp.eye(2)))
        difference = MU0 * speed * (exact - approximation)
        absolute_errors.append(np.linalg.norm(difference))
        gradient_errors.append(np.linalg.norm(difference @ u))
        relative_errors.append(np.linalg.norm(exact - approximation) / np.linalg.norm(exact))
    np.testing.assert_allclose(difference / epsilon, first_omitted, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(np.array(absolute_errors[:-1]) / absolute_errors[1:], 10, rtol=0.02)
    np.testing.assert_allclose(np.array(gradient_errors[:-1]) / gradient_errors[1:], 10, rtol=0.02)
    np.testing.assert_allclose(
        np.array(relative_errors[:-1]) / relative_errors[1:], 100, rtol=0.02
    )


def test_radial_shear_is_exact_but_a_constant_load_misses_fast_magnetic_storage():
    """A radial field also needs more than a constant load."""
    xp = get_array_module()
    B, density, k = np.array([0, 0, 3e-5]), 2e-18, np.array([1e-6, 0])
    speed = np.linalg.norm(B) / np.sqrt(MU0 * density)
    epsilon = 0.01
    p = epsilon * speed * k[0]
    magnetic, electric = quasistatic_half_space_response_operators(B, density, k)
    exact = np.asarray(cold_plasma_half_space_admittance(B, density, k, p)(xp.eye(2)))
    approximation = np.asarray(magnetic(xp.asarray([0, -1j * k[0] / p])) + electric(xp.eye(2)))
    np.testing.assert_allclose(MU0 * speed * approximation, np.diag([1, 1 / epsilon]), atol=2e-14)
    np.testing.assert_allclose(exact[:, 0], approximation[:, 0], rtol=2e-14, atol=1e-16)
    constant_load_error = abs(exact[1, 1] - 1 / (MU0 * speed)) / abs(exact[1, 1])
    assert constant_load_error > 0.98
    np.testing.assert_allclose(
        MU0 * speed * (exact[1, 1] - approximation[1, 1]) / epsilon, 0.5, rtol=3e-5
    )


@pytest.mark.parametrize("normal_sign", [-1, 1])
def test_exact_response_uses_one_shared_scalar_memory_kernel(normal_sign):
    """Retain exact frequency dependence without extra fluid fields."""
    xp = get_array_module()
    h = np.array([0.8, 0, normal_sign * 0.6])
    B, density = 3e-5 * h, 2e-18
    speed = np.linalg.norm(B) / np.sqrt(MU0 * density)
    u = np.array([0.6, 0.8])
    k = 1e-6 * u
    v, Jt = np.array([-u[1], u[0]]), np.array([-h[1], h[0]])
    C = abs(h[2])
    epsilon = np.array([1e-3, 0.1, 1, 10, 0.02 + 0.8j, 1e-4 + 1j, 0.1 - 3j])
    kernel = 1 / (np.sqrt(1 + epsilon**2) + C * epsilon)
    instantaneous = C * np.eye(2) + np.outer(h[:2], h[:2]) / C
    rotated = np.outer(h[:2], u) - np.outer(u, h[:2])
    expected = instantaneous + kernel[:, None, None] * (
        epsilon[:, None, None] * np.outer(Jt, Jt)
        + np.outer(v, v) / epsilon[:, None, None]
        + 1j * normal_sign * rotated
    )
    response = cold_plasma_half_space_admittance(B, density, k, epsilon * speed * 1e-6)
    columns = xp.broadcast_to(xp.eye(2)[:, None, :], (2, epsilon.size, 2))
    actual = np.moveaxis(np.asarray(response(columns)), 1, 0)
    np.testing.assert_allclose(MU0 * speed * actual, expected, rtol=3e-13, atol=2e-13)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_accuracy_audit_resolves_radial_and_mixed_polarization_errors():
    """The audit must not hide error in a small response direction."""
    from scripts.tools.check_boundary_response import response_errors

    epsilon = np.array([0.01, 0.1, 1, 10])
    report = response_errors([0, 0, 1], 1 / MU0, [1, 0], epsilon)
    expected = {
        "constant": 1 - epsilon / np.sqrt(1 + epsilon**2),
        "quasistatic": 1 - 1 / np.sqrt(1 + epsilon**2),
    }
    for name, error in expected.items():
        np.testing.assert_allclose(report[name]["gradient_relative_action"], 0, atol=3e-14)
        np.testing.assert_allclose(report[name]["coexact_relative_action"], error, rtol=3e-11)
        np.testing.assert_allclose(report[name]["worst_output_relative"], error, rtol=3e-11)

    # Near grazing, separate gradient/rotational probes alone can
    # materially understate the error of mixed complex fields.
    B = np.array([np.sqrt(0.96), 0, 0.2])
    report = response_errors(B, 1 / MU0, [0, 1], 0.1 * (0.01 + 1j))["quasistatic"]
    assert report["worst_output_relative"][0] > 0.6
    assert max(report["gradient_relative_action"][0], report["coexact_relative_action"][0]) < 0.1


def test_real_field_conjugacy_polarity_and_tangential_frame_covariance():
    """Spatial quadrature phase must preserve real boundary fields."""
    B, k = np.array([2e-5, -1e-5, 3e-5]), np.array([1e-6, 2e-6])
    density = 2e-18
    magnetic, electric = quasistatic_half_space_response_operators(B, density, k)
    M, D = np.asarray(magnetic.to_matrix()), np.asarray(electric.to_matrix())
    negative_k = quasistatic_half_space_response_operators(B, density, -k)
    reversed_B = quasistatic_half_space_response_operators(-B, density, k)
    for operator, conjugate, reversed_field in zip((M, D), negative_k, reversed_B, strict=True):
        np.testing.assert_allclose(conjugate.to_matrix(), operator.conj(), rtol=3e-14)
        np.testing.assert_allclose(reversed_field.to_matrix(), operator, rtol=3e-14)
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated_B = np.r_[rotation @ B[:2], B[2]]
    rotated = quasistatic_half_space_response_operators(rotated_B, density, rotation @ k)
    np.testing.assert_allclose(rotated[0].to_matrix(), rotation @ M, rtol=3e-14)
    np.testing.assert_allclose(rotated[1].to_matrix(), rotation @ D @ rotation.T, rtol=3e-14)


def test_sampled_modes_batches_adjoints_materialization_and_jit():
    """Preserve sampled axes and trailing experiments in both maps."""
    xp = get_array_module()
    rng = np.random.default_rng(144)
    k = rng.normal(size=(2, 2, 3)) * 1e-6
    magnetic, electric = quasistatic_half_space_response_operators([2e-5, -1e-5, 3e-5], 2e-18, k)
    assert magnetic.input_shape == (2, 3)
    assert magnetic.output_shape == electric.input_shape == electric.output_shape == (2, 2, 3)
    for response in (magnetic, electric):
        values = xp.asarray(
            rng.normal(size=response.input_shape + (2, 3))
            + 1j * rng.normal(size=response.input_shape + (2, 3))
        )
        result = response(values)
        dual = xp.asarray(rng.normal(size=result.shape) + 1j * rng.normal(size=result.shape))
        np.testing.assert_allclose(
            xp.vdot(dual, result), xp.vdot(response.adjoint()(dual), values), rtol=3e-13
        )
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(response)(values), result, rtol=3e-13, atol=1e-9)
        matrix = response.to_matrix()
        expected = (matrix @ values.reshape(matrix.shape[1], -1)).reshape(result.shape)
        np.testing.assert_allclose(expected, result, rtol=3e-13, atol=1e-9)
        np.testing.assert_allclose(response(values), result, rtol=3e-13, atol=1e-9)
        np.testing.assert_allclose(
            xp.vdot(dual, response(values)), xp.vdot(response.adjoint()(dual), values), rtol=3e-13
        )


@pytest.mark.parametrize("wavevector", [[0, 0], [np.nan, 1], [1j, 0], [1, 2, 3]])
def test_unsupported_or_invalid_modes_are_rejected(wavevector):
    """Invent no zero-mode direction, wavenumber floor or cutoff."""
    with pytest.raises(ValueError):
        quasistatic_half_space_response_operators([0, 0, 3e-5], 2e-18, wavevector)
