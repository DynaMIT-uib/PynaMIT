"""Independent cold-plasma equations for the uniform exterior response.

The plasma occupies z > 0. Fourier amplitudes vary as exp(i k dot x),
Laplace frequencies have positive real part, and the normal is +z.
These checks do not substitute a planar response for a curved exterior.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module
from scipy.linalg import solve_continuous_lyapunov

from pynamit.simulation.electrodynamics.alfven import cold_plasma_half_space_admittance


def _fourier_curl(field, normal_derivative, wavevector):
    """Cartesian curl with prescribed normal derivatives."""
    kx, ky = wavevector
    return np.array(
        [
            1j * ky * field[2] - normal_derivative[1],
            normal_derivative[0] - 1j * kx * field[2],
            1j * kx * field[1] - 1j * ky * field[0],
        ]
    )


def _boundary_fields_and_decay(B_ref, wavevector, frequency, admittance):
    """Lift tangential E using ideality and surface Faraday."""
    direction = B_ref / np.linalg.norm(B_ref)
    electric = np.vstack((np.eye(2), -direction[:2] / direction[2]))
    velocity = np.cross(electric.T, B_ref).T / np.dot(B_ref, B_ref)
    # g = -n cross b_t / mu0, hence b_t = mu0 n cross g.
    magnetic = np.vstack(
        (
            -MU0 * admittance[1],
            MU0 * admittance[0],
            -1j * np.array([-wavevector[1], wavevector[0]]) / frequency,
        )
    )
    # Tangential Faraday: E_t' = i k E_n - mu0 p g = -Q E_t.
    decay = MU0 * frequency * admittance + 1j * np.outer(wavevector, direction[:2] / direction[2])
    return electric, velocity, magnetic, decay


def _assert_bulk_equations(B_ref, density, wavevector, frequency, fields):
    """Check the bulk equations for all boundary columns."""
    electric, velocity, magnetic, decay = fields
    electric_derivative = -electric @ decay
    magnetic_derivative = -magnetic @ decay
    current = _fourier_curl(magnetic, magnetic_derivative, wavevector) / MU0
    force = np.cross(current.T, B_ref).T
    inertia = density * frequency * velocity
    assert np.linalg.norm(inertia - force) < 3e-13 * np.linalg.norm(inertia)
    induction = _fourier_curl(electric, electric_derivative, wavevector)
    assert np.linalg.norm(frequency * magnetic + induction) < (
        3e-13 * np.linalg.norm(frequency * magnetic)
    )
    divergence = 1j * wavevector @ magnetic[:2] + magnetic_derivative[2]
    divergence_scale = np.linalg.norm(wavevector) * np.linalg.norm(magnetic)
    divergence_scale += np.linalg.norm(magnetic_derivative)
    assert np.linalg.norm(divergence) < 3e-13 * divergence_scale
    np.testing.assert_allclose(electric + np.cross(velocity.T, B_ref).T, 0, atol=3e-15)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("boris_speed", [None, 1e6])
def test_outgoing_modes_obey_momentum_faraday_and_boundary_trace(polarity, boris_speed):
    """Construct each wave independently from its polarization."""
    xp = get_array_module()
    strength, density, length = 4e-5, 3e-19, 2e6
    direction = np.array([0.48, -0.64, polarity * 0.6])
    B_ref = strength * direction
    effective_density = density
    if boris_speed is not None:
        effective_density += strength**2 / (MU0 * boris_speed**2)
    speed = strength / np.sqrt(MU0 * effective_density)
    wavevector = np.array([1.3, -0.7]) / length
    for frequency in speed / length * np.array([0.7, 0.4 + 2j, 2 - 0.5j]):
        response = cold_plasma_half_space_admittance(
            xp.asarray(B_ref), density, xp.asarray(wavevector), frequency, boris_speed=boris_speed
        )
        shear_decay = frequency / (speed * abs(direction[2]))
        shear_decay += 1j * np.dot(wavevector, direction[:2]) / direction[2]
        fast_decay = np.sqrt(np.dot(wavevector, wavevector) + (frequency / speed) ** 2)
        for branch, decay in (("shear", shear_decay), ("fast", fast_decay)):
            assert decay.real > 0
            derivative = np.array([1j * wavevector[0], 1j * wavevector[1], -decay])
            if branch == "shear":
                electric = derivative - direction * np.dot(direction, derivative)
            else:
                electric = np.cross(direction, derivative)
            electric /= np.linalg.norm(electric)
            velocity = np.cross(electric, B_ref) / strength**2
            magnetic = -np.cross(derivative, electric) / frequency
            current = np.cross(derivative, magnetic) / MU0
            np.testing.assert_allclose(
                effective_density * frequency * velocity,
                np.cross(current, B_ref),
                rtol=5e-13,
                atol=1e-28,
            )
            np.testing.assert_allclose(electric + np.cross(velocity, B_ref), 0, atol=5e-16)
            assert abs(np.dot(derivative, magnetic)) < (
                3e-15 * np.linalg.norm(derivative) * np.linalg.norm(magnetic)
            )
            expected_traction = np.array([magnetic[1], -magnetic[0]]) / MU0
            np.testing.assert_allclose(
                response(xp.asarray(electric[:2])), expected_traction, rtol=8e-14, atol=2e-16
            )
            np.testing.assert_allclose(
                frequency * magnetic[2],
                -1j * (wavevector[0] * electric[1] - wavevector[1] * electric[0]),
                rtol=3e-14,
                atol=1e-21,
            )


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("boris_speed", [None, 1e6])
def test_full_boundary_graph_solves_bulk_equations(polarity, boris_speed):
    """Arbitrary tangential E evolves outward consistently."""
    xp = get_array_module()
    strength, density, length = 4e-5, 3e-19, 2e6
    direction = np.array([0.48, -0.64, polarity * 0.6])
    B_ref = strength * direction
    effective_density = density
    if boris_speed is not None:
        effective_density += strength**2 / (MU0 * boris_speed**2)
    speed = strength / np.sqrt(MU0 * effective_density)
    wavevector = np.array([0.9, 1.3]) / length
    frequency = (0.4 - 1.7j) * speed / length
    response = cold_plasma_half_space_admittance(
        xp.asarray(B_ref), density, xp.asarray(wavevector), frequency, boris_speed=boris_speed
    )
    fields = _boundary_fields_and_decay(
        B_ref, wavevector, frequency, np.asarray(response.to_matrix())
    )
    _assert_bulk_equations(B_ref, effective_density, wavevector, frequency, fields)
    decay = fields[-1]
    expected_roots = np.array(
        [
            frequency / (speed * abs(direction[2]))
            + 1j * np.dot(wavevector, direction[:2]) / direction[2],
            np.sqrt(np.dot(wavevector, wavevector) + (frequency / speed) ** 2),
        ]
    )
    assert np.all(np.linalg.eigvals(decay).real > 0)
    np.testing.assert_allclose(np.trace(decay), expected_roots.sum(), rtol=2e-14)
    np.testing.assert_allclose(np.linalg.det(decay), expected_roots.prod(), rtol=2e-14)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_coalesced_modes_retain_the_generalized_decaying_solution(polarity):
    """A defective root retains E_t(z)=exp(-q z)(I-z N)E_t(0)."""
    xp = get_array_module()
    strength, speed, length = 4e-5, 8e5, 2e6
    density = strength**2 / (MU0 * speed**2)
    B_ref = strength * np.array([0.8, 0, polarity * 0.6])
    wavevector = np.array([0.0, 1.0]) / length
    frequency = 0.75 * speed / length
    response = cold_plasma_half_space_admittance(
        xp.asarray(B_ref), density, xp.asarray(wavevector), frequency
    )
    fields = _boundary_fields_and_decay(
        B_ref, wavevector, frequency, np.asarray(response.to_matrix())
    )
    _assert_bulk_equations(B_ref, density, wavevector, frequency, fields)
    nilpotent = length * fields[-1] - 1.25 * np.eye(2)
    assert np.linalg.norm(nilpotent) > 0.1
    np.testing.assert_allclose(nilpotent @ nilpotent, 0, atol=8e-16)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_positive_real_admittance_equals_integrated_exterior_energy(polarity):
    """Boundary power satisfies the bulk complex Poynting identity."""
    xp = get_array_module()
    strength, speed, length = 4e-5, 8e5, 2e6
    density = strength**2 / (MU0 * speed**2)
    B_ref = strength * np.array([0.48, -0.64, polarity * 0.6])
    wavevector = np.array([1.3, -0.7]) / length
    for frequency in speed / length * np.array([0.7, 0.02 + 1.5j, 0.4 - 2j]):
        response = cold_plasma_half_space_admittance(
            xp.asarray(B_ref), density, xp.asarray(wavevector), frequency
        )
        admittance = np.asarray(response.to_matrix())
        _, velocity, magnetic, decay = _boundary_fields_and_decay(
            B_ref, wavevector, frequency, admittance
        )
        energy_density = (
            density * velocity.conj().T @ velocity + magnetic.conj().T @ magnetic / MU0
        )
        # The Lyapunov equation integrates exp(-Q*z)^H H exp(-Q*z)
        # over z > 0, without diagonalizing the physical modes.
        integrated_energy = solve_continuous_lyapunov(decay.conj().T, energy_density)
        dissipative_part = (admittance + admittance.conj().T) / 2
        assert np.linalg.eigvalsh(dissipative_part).min() > 0
        np.testing.assert_allclose(
            dissipative_part, frequency.real * integrated_energy, rtol=3e-13, atol=3e-15
        )
        if frequency.imag == 0:
            np.testing.assert_allclose(admittance, admittance.conj().T, atol=2e-15)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("wavenumber", [0.0, 1.0])
def test_radial_field_separates_shear_and_fast_admittance(polarity, wavenumber):
    """Recover both impedances, including their common root at k=0."""
    xp = get_array_module()
    strength, speed, length = 4e-5, 8e5, 2e6
    density = strength**2 / (MU0 * speed**2)
    B_ref = np.array([0, 0, polarity * strength])
    along_k = np.array([0.6, 0.8])
    wavevector = wavenumber * along_k / length
    across_k = np.array([-along_k[1], along_k[0]])
    for frequency in speed / length * np.array([0.7, 0.1 + 2j]):
        response = cold_plasma_half_space_admittance(
            xp.asarray(B_ref), density, xp.asarray(wavevector), frequency
        )
        fast_decay = np.sqrt(np.dot(wavevector, wavevector) + (frequency / speed) ** 2)
        np.testing.assert_allclose(
            response(xp.asarray(along_k)), along_k / (MU0 * speed), rtol=3e-14
        )
        np.testing.assert_allclose(
            response(xp.asarray(across_k)), fast_decay * across_k / (MU0 * frequency), rtol=3e-14
        )


@pytest.mark.parametrize("polarity", [-1, 1])
def test_normal_incidence_and_high_frequency_have_distinct_wave_impedances(polarity):
    """Fast normal-incidence impedance has no shear cosine factor."""
    xp = get_array_module()
    strength, speed, length = 4e-5, 8e5, 2e6
    density = strength**2 / (MU0 * speed**2)
    direction = np.array([0.48, -0.64, polarity * 0.6])
    B_ref = strength * direction
    along_t = direction[:2] / np.linalg.norm(direction[:2])
    across_t = np.array([-along_t[1], along_t[0]])
    expected = (np.outer(along_t, along_t) / abs(direction[2]) + np.outer(across_t, across_t)) / (
        MU0 * speed
    )
    response = cold_plasma_half_space_admittance(
        xp.asarray(B_ref), density, xp.zeros(2), (0.7 + 2j) * speed / length
    )
    np.testing.assert_allclose(response.to_matrix(), expected, rtol=3e-14, atol=1e-15)
    response = cold_plasma_half_space_admittance(
        xp.asarray(B_ref), density, xp.asarray([0.6, 0.8]) / length, (1e7 + 2e7j) * speed / length
    )
    np.testing.assert_allclose(response.to_matrix(), expected, rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_oblique_slow_limit_retains_potential_and_current_carrying_sectors(polarity):
    """The divergent fast sector has decaying potential continuation."""
    xp = get_array_module()
    strength, speed, length = 4e-5, 8e5, 2e6
    density = strength**2 / (MU0 * speed**2)
    direction = np.array([0.48, -0.64, polarity * 0.6])
    B_ref = strength * direction
    along_k = np.array([0.6, 0.8])
    across_k = np.array([-along_k[1], along_k[0]])
    wavevector = along_k / length
    frequency = 1e-5 * speed / length
    response = cold_plasma_half_space_admittance(
        xp.asarray(B_ref), density, xp.asarray(wavevector), frequency
    )
    admittance = np.asarray(response.to_matrix())
    potential_sector = np.outer(across_k, across_k) / (MU0 * frequency * length)
    z = direction[:2] - 1j * direction[2] * along_k
    finite_sector = np.outer(z, z.conj()) / (MU0 * speed * abs(direction[2]))
    np.testing.assert_allclose(
        admittance - potential_sector, finite_sector, rtol=0, atol=2e-5 / (MU0 * speed)
    )
    # Hold b_n=1 instead of holding E_t while p tends to zero.
    electric_t = 1j * frequency * length * across_k
    traction = admittance @ electric_t
    magnetic_t = MU0 * np.array([-traction[1], traction[0]])
    normal_magnetic = (
        -1j * (wavevector[0] * electric_t[1] - wavevector[1] * electric_t[0]) / frequency
    )
    np.testing.assert_allclose(normal_magnetic, 1, atol=2e-15)
    np.testing.assert_allclose(magnetic_t, -1j * along_k, atol=2e-5)
    assert np.linalg.norm(finite_sector) > 0.1 / (MU0 * speed)
