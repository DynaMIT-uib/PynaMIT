"""Spherical cold-plasma response and its magnetic-storage limit."""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend
from scipy.integrate import quad
from scipy.special import eval_legendre, spherical_kn

from pynamit.simulation.electrodynamics.alfven import radial_cold_plasma_admittance


@pytest.mark.parametrize(
    "argument,value,message",
    [
        ("degree", 0, "positive integer"),
        ("degree", 1.5, "positive integer"),
        ("radius", 0, "positive scalar"),
        ("alfven_speed", np.inf, "positive scalar"),
        ("laplace_frequency", 1j, "positive real part"),
    ],
)
def test_spherical_response_requires_its_declared_physical_domain(argument, value, message):
    """Reject modes and parameters outside this exterior model."""
    inputs = dict(degree=1, radius=1e7, alfven_speed=8e5, laplace_frequency=0.1)
    inputs[argument] = value
    with pytest.raises(ValueError, match=message):
        radial_cold_plasma_admittance(**inputs)


@pytest.mark.parametrize("degree", [1, 2, 7, 30])
def test_spherical_response_matches_independent_bessel_derivative(degree):
    """Check the outgoing logarithmic derivative, not its recurrence."""
    radius, speed = 1e7, 8e5
    x = np.array([0.2, 0.3 + 0.7j, 4 - 2j, 40.0])
    response = radial_cold_plasma_admittance(degree, radius, speed, x * speed / radius)
    actual = np.asarray(response.diagonal()).reshape(2, -1)
    expected = -(1 / x + spherical_kn(degree, x, derivative=True) / spherical_kn(degree, x))
    np.testing.assert_allclose(MU0 * speed * actual[0], 1, rtol=3e-14)
    np.testing.assert_allclose(MU0 * speed * actual[1], expected, rtol=3e-13)
    assert np.all(actual.real > 0)


@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("frequency_scale", [0.7, 0.3 + 0.8j])
def test_upper_power_equals_integrated_magnetic_and_kinetic_energy(degree, frequency_scale):
    """Integrate the eliminated exterior's actual fields to infinity."""
    R, speed, ell = 1e7, 8e5, degree
    p, N = frequency_scale * speed / R, ell * (ell + 1)
    electric = np.array([0.6 + 0.2j, -0.4 + 0.5j])
    Y = radial_cold_plasma_admittance(ell, R, speed, p)
    power = R**2 * N * np.vdot(electric, Y(electric)).real
    normalization = spherical_kn(ell, p * R / speed)

    def energy_density(s):
        r = s * R
        shear = electric[0] * np.exp(-p * (r - R) / speed) / s
        fast = electric[1] * spherical_kn(ell, p * r / speed) / normalization
        fast_dr = (
            electric[1]
            * p
            / speed
            * spherical_kn(ell, p * r / speed, derivative=True)
            / normalization
        )
        br, bcf, bdf = N * fast / (p * r), (fast + r * fast_dr) / (p * r), shear / speed
        magnetic = abs(br) ** 2 + N * (abs(bcf) ** 2 + abs(bdf) ** 2)
        kinetic = N * (abs(shear) ** 2 + abs(fast) ** 2) / speed**2
        return r**2 * R * (magnetic + kinetic) / MU0

    integral, uncertainty = quad(energy_density, 1, np.inf, epsabs=0, epsrel=2e-11)
    assert uncertainty < 3e-10 * integral
    np.testing.assert_allclose(power, p.real * integral, rtol=3e-11)


def _fields(ell, radius, theta, p, R, speed):
    """Independent axisymmetric spherical E and b, using SciPy waves."""
    r = np.asarray(radius)
    Y = eval_legendre(ell, np.cos(theta))
    gradient = ell * (np.cos(theta) * Y - eval_legendre(ell - 1, np.cos(theta))) / np.sin(theta)
    shear = (0.6 + 0.2j) * R / r * np.exp(-p * (r - R) / speed)
    scale = (-0.4 + 0.5j) / spherical_kn(ell, p * R / speed)
    fast = scale * spherical_kn(ell, p * r / speed)
    fast_dr = scale * p / speed * spherical_kn(ell, p * r / speed, derivative=True)
    E = np.stack((np.zeros_like(shear), shear * gradient, fast * gradient))
    b = np.stack(
        (
            ell * (ell + 1) * fast / (p * r) * Y,
            (fast + r * fast_dr) / (p * r) * gradient,
            shear / speed * gradient,
        )
    )
    return E, b


@pytest.mark.parametrize("degree", [1, 3])
def test_exterior_fields_obey_all_volume_equations(degree):
    """Independent spherical differentiation checks the plasma model."""
    R, speed = 1e7, 8e5
    p = (0.3 + 0.8j) * speed / R
    r, theta = R * np.array([1.0, 1.3, 2.0, 3.0]), np.deg2rad([27, 63, 109, 148])
    E, b = _fields(degree, r, theta, p, R, speed)
    derivatives = np.zeros((2, 2, 3, r.size), dtype=complex)
    step = 1e-4
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        derivatives[0] += weight * np.asarray(
            _fields(degree, r * (1 + offset * step), theta, p, R, speed)
        )
        derivatives[1] += weight * np.asarray(
            _fields(degree, r, theta + offset * step, p, R, speed)
        )
    dr, dt = derivatives[0] / (12 * step * r), derivatives[1] / (12 * step)
    curls = []
    for i, value in enumerate((E, b)):
        curls.append(
            np.stack(
                (
                    (dt[i, 2] + value[2] / np.tan(theta)) / r,
                    -(value[2] / r + dr[i, 2]),
                    value[1] / r + dr[i, 1] - dt[i, 0] / r,
                )
            )
        )
    np.testing.assert_allclose(curls[0], -p * b, rtol=3e-9, atol=1e-19)
    divergence = dr[1, 0] + 2 * b[0] / r + (dt[1, 1] + b[1] / np.tan(theta)) / r
    assert np.linalg.norm(divergence) < 2e-10 * np.linalg.norm(b / r)
    current = curls[1] / MU0
    for polarity in (-1, 1):
        B0 = np.stack((polarity * 3e-5 * (R / r) ** 2, np.zeros_like(r), np.zeros_like(r)))
        density = np.sum(B0**2, axis=0) / (MU0 * speed**2)
        velocity = np.cross(E, B0, axis=0) / np.sum(B0**2, axis=0)
        np.testing.assert_allclose(
            density * p * velocity, np.cross(current, B0, axis=0), rtol=3e-9, atol=1e-22
        )
        np.testing.assert_allclose(E + np.cross(velocity, B0, axis=0), 0, atol=2e-15)


def test_slow_limit_is_spherical_storage_and_is_not_a_planar_wavenumber_substitution():
    """The normal trace carries storage without extra state."""
    ell, R, speed = np.array([1, 2, 7, 200]), 1e7, 8e5
    x = np.array([1e-4, 1e-5])
    response = radial_cold_plasma_admittance(ell[:, None], R, speed, x[None, :] * speed / R)
    values = np.asarray(response.diagonal()).reshape(2, ell.size, x.size)
    # The first omitted term is x/(2*l-1); compare before cancellation.
    np.testing.assert_allclose(
        MU0 * speed * values[1] * x, ell[:, None] + x**2 / (2 * ell[:, None] - 1), rtol=2e-12
    )
    assert np.all(np.isfinite(values))
    # For l=1, sqrt(l(l+1)) would give a 41% larger leading term.
    assert np.sqrt(ell[0] * (ell[0] + 1)) / ell[0] - 1 > 0.4
    normal = np.array([2, -1, 3, 4]) * 1e-9
    normal_rate = np.array([-3, 2, 1, -2]) * 1e-10
    electric_df = R * normal_rate / (ell * (ell + 1))
    g_df = normal / (MU0 * (ell + 1))
    exterior_energy_rate = R**3 * normal * normal_rate / (MU0 * (ell + 1))
    np.testing.assert_allclose(
        R**2 * ell * (ell + 1) * electric_df * g_df, exterior_energy_rate, rtol=3e-14
    )


def test_sampled_spherical_modes_keep_diagonal_batches_adjoints_and_jit():
    """Field application stays on the selected backend and diagonal."""
    xp = get_array_module()
    response = radial_cold_plasma_admittance(
        xp.asarray([1, 3, 7])[:, None], 1e7, 8e5, xp.asarray([0.1, 0.3 + 0.8j])[None, :]
    )
    assert response.input_shape == response.output_shape == (2, 3, 2)
    rng = np.random.default_rng(602)
    E = xp.asarray(rng.normal(size=(2, 3, 2, 2, 3)) + 1j * rng.normal(size=(2, 3, 2, 2, 3)))
    dual = xp.asarray(rng.normal(size=E.shape) + 1j * rng.normal(size=E.shape))
    expected = response(E)
    np.testing.assert_allclose(
        xp.vdot(dual, expected), xp.vdot(response.adjoint()(dual), E), rtol=3e-13
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(response)(E), expected, rtol=3e-13)
    matrix = response.to_matrix()
    assert response.is_diagonal
    np.testing.assert_allclose((matrix @ E.reshape(12, -1)).reshape(E.shape), expected, rtol=3e-13)
    np.testing.assert_allclose(response(E), expected, rtol=3e-13)
