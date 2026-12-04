"""Electric/magnetic radiation loads with a prescribed reference."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import alfven_boundary_operators
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("boris_speed", [None, 1e6])
def test_radial_outgoing_load_has_positive_poynting_flux(polarity, boris_speed):
    """An outward traveling wave satisfies E + v_A n×b = 0."""
    xp = get_array_module()
    field_strength, density = 4e-5, 3e-19
    inverse_speed_squared = MU0 * density / field_strength**2
    if boris_speed is not None:
        inverse_speed_squared += 1 / boris_speed**2
    speed = inverse_speed_squared**-0.5
    normal = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    electric = np.array([[1, -3, 2], [2, 1, -1], [0, 0, 0]]) * 0.002
    magnetic = np.cross(normal.T, electric.T).T / speed
    incoming, outgoing = alfven_boundary_operators(
        xp.asarray(polarity * field_strength * normal),
        density,
        xp.asarray(normal),
        boris_speed=boris_speed,
    )
    values = xp.asarray(np.stack((electric, magnetic)))

    np.testing.assert_allclose(incoming(values), 0, atol=1e-17)
    np.testing.assert_allclose(outgoing(values), 2 * electric, rtol=1e-14, atol=1e-17)
    flux = np.sum(np.cross(electric.T, magnetic.T).T * normal, axis=0) / MU0
    np.testing.assert_allclose(flux, np.sum(electric**2, axis=0) / (MU0 * speed))
    assert np.all(flux > 0)


def test_fixed_incident_reference_allows_an_outgoing_correction():
    """The reference's outgoing field is not a second incident wave."""
    xp = get_array_module()
    rng = np.random.default_rng(741)
    B_ref = np.array([[1, 2, -1], [2, -1, 2], [3, -3, 4]]) * 1e-5
    normal = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    density = np.array([1e-18, 3e-19, 2e-18])
    direction = B_ref / np.linalg.norm(B_ref, axis=0)
    speed = np.linalg.norm(B_ref, axis=0) / np.sqrt(MU0 * density)
    sign = np.sign(np.sum(B_ref * normal, axis=0))
    delta_E = np.cross(direction.T, rng.normal(size=(3, 3))).T * 0.001
    delta_b = sign * np.cross(direction.T, delta_E.T).T / speed
    correction = xp.asarray(np.stack((delta_E, delta_b)))
    reference = xp.asarray(rng.normal(size=(2, 3, 3)) * np.array([0.003, 1e-9])[:, None, None])
    incoming, outgoing = alfven_boundary_operators(
        xp.asarray(B_ref), xp.asarray(density), xp.asarray(normal)
    )

    np.testing.assert_allclose(incoming(reference + correction), incoming(reference), atol=1e-17)
    np.testing.assert_allclose(incoming(correction), 0, atol=1e-17)
    np.testing.assert_allclose(outgoing(correction), 2 * delta_E, atol=1e-17)


@pytest.mark.parametrize("boris_speed", [None, 8e5])
def test_oblique_load_uses_field_aligned_channels_and_correct_normal_flux(boris_speed):
    """The transverse plane follows the field, not the boundary."""
    xp = get_array_module()
    rng = np.random.default_rng(321)
    B_ref = rng.normal(size=(3, 7)) * 4e-5
    strength = np.linalg.norm(B_ref, axis=0)
    direction = B_ref / strength
    normal = rng.normal(size=B_ref.shape)
    normal /= np.linalg.norm(normal, axis=0)
    density = np.geomspace(1e-19, 1e-17, 7)
    inverse_speed_squared = MU0 * density / strength**2
    if boris_speed is not None:
        inverse_speed_squared += 1 / boris_speed**2
    speed = inverse_speed_squared**-0.5
    electric = rng.normal(size=B_ref.shape) * 0.002
    magnetic = rng.normal(size=B_ref.shape) * 1e-9
    E_perp = electric - direction * np.sum(electric * direction, axis=0)
    b_perp = magnetic - direction * np.sum(magnetic * direction, axis=0)
    normal_projection = np.sum(direction * normal, axis=0)
    magnetic_term = np.sign(normal_projection) * speed * np.cross(direction.T, magnetic.T).T
    incoming, outgoing = alfven_boundary_operators(
        xp.asarray(B_ref), xp.asarray(density), xp.asarray(normal), boris_speed=boris_speed
    )
    values = xp.asarray(np.stack((electric, magnetic)))
    C_in, C_out = np.asarray(incoming(values)), np.asarray(outgoing(values))

    np.testing.assert_allclose(C_in, E_perp + magnetic_term, atol=1e-17)
    np.testing.assert_allclose(C_out, E_perp - magnetic_term, atol=1e-17)
    flux = np.sum(np.cross(E_perp.T, b_perp.T).T * normal, axis=0) / MU0
    characteristic_flux = (
        abs(normal_projection) * np.sum(C_out**2 - C_in**2, axis=0) / (4 * MU0 * speed)
    )
    np.testing.assert_allclose(characteristic_flux, flux, rtol=1e-12, atol=1e-20)
    for operator in (incoming, outgoing):
        longitudinal = xp.asarray(np.stack((direction * 0.004, direction * 1e-9)))
        np.testing.assert_allclose(operator(longitudinal), 0, atol=1e-17)


def test_oblique_shear_characteristic_does_not_control_longitudinal_magnetic_power():
    """Zero incoming shear does not close the full oblique boundary."""
    xp = get_array_module()
    strength, density, amplitude = 4e-5, 3e-19, 1e-9
    speed = strength / np.sqrt(MU0 * density)
    direction = np.array([[1.0], [0.0], [1.0]]) / np.sqrt(2)
    normal = np.array([[0.0], [0.0], [1.0]])
    b_perp = amplitude * np.array([[1.0], [0.0], [-1.0]]) / np.sqrt(2)
    # Both states satisfy the same outgoing shear channel with this E.
    electric = np.array([[0.0], [-speed * amplitude], [0.0]])
    magnetic = np.concatenate((b_perp, b_perp - 2 * amplitude * direction), axis=1)
    electric = np.broadcast_to(electric, magnetic.shape)
    incoming, outgoing = alfven_boundary_operators(
        xp.asarray(np.broadcast_to(strength * direction, magnetic.shape)),
        density,
        xp.asarray(np.broadcast_to(normal, magnetic.shape)),
    )
    values = xp.asarray(np.stack((electric, magnetic)))
    np.testing.assert_allclose(incoming(values) / (speed * amplitude), 0, atol=2e-14)
    np.testing.assert_allclose(outgoing(values), 2 * electric, rtol=2e-14, atol=1e-17)

    # Maxwell power uses the full b, not only its shear projection.
    # The longitudinal addition leaves the characteristic unchanged but
    # reverses this power through its oblique-boundary cross term.
    flux = np.sum(np.cross(electric.T, magnetic.T).T * normal, axis=0) / MU0
    shear_flux = speed * amplitude**2 / (np.sqrt(2) * MU0)
    np.testing.assert_allclose(flux, shear_flux * np.array([1.0, -1.0]), rtol=2e-14)


def test_full_radial_outgoing_load_evolves_the_outer_normal_field():
    """The full outgoing load requires evolving outer normal field."""
    xp = get_array_module()
    inner_radius, outer_radius = 6.5e6, 1e7
    normal_amplitude, strength, density = 3e-9, 4e-5, 3e-19
    speed = strength / np.sqrt(MU0 * density)
    theta, step = np.deg2rad([35.0, 73.0, 128.0]), 1e-5
    angles = np.concatenate((theta, theta + step, theta - step))
    grid = SphericalGrid(theta=np.rad2deg(angles), phi=np.zeros_like(angles))
    basis = SHBasis(max_degree=1, max_order=0)
    field_operator = gap_boundary_field_operator(
        SolidHarmonicOperators(basis),
        grid,
        outer_radius,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
    )
    magnetic = np.asarray(field_operator(xp.asarray([[normal_amplitude], [0.0]])))
    # V=A*(r + RM^3/(2*r^2))*cos(theta), B=-grad(V).
    # Its normal field is q*cos(theta) at RI and zero at RM.
    potential_amplitude = normal_amplitude / ((outer_radius / inner_radius) ** 3 - 1)
    np.testing.assert_allclose(magnetic[0], 0, atol=1e-24)
    np.testing.assert_allclose(magnetic[1], 1.5 * potential_amplitude * np.sin(angles))
    normal = np.broadcast_to(np.array([[1.0], [0.0], [0.0]]), magnetic.shape)
    electric = -speed * np.cross(normal.T, magnetic.T).T
    incoming, _ = alfven_boundary_operators(
        xp.asarray(strength * normal), density, xp.asarray(normal)
    )
    np.testing.assert_allclose(
        incoming(xp.asarray(np.stack((electric, magnetic)))) / (speed * normal_amplitude),
        0,
        atol=2e-14,
    )

    # Faraday: Br_dot = -d_theta(sin(theta)*E_phi)/(RM*sin(theta)).
    _, E_plus, E_minus = electric[2].reshape(3, theta.size)
    normal_rate = -(np.sin(theta + step) * E_plus - np.sin(theta - step) * E_minus) / (
        2 * step * outer_radius * np.sin(theta)
    )
    expected = 3 * speed * potential_amplitude / outer_radius * np.cos(theta)
    np.testing.assert_allclose(normal_rate, expected, rtol=2e-9)


def test_boundary_maps_preserve_batches_adjoints_materialization_and_jit():
    """Structured application retains scientific axes and backend."""
    xp = get_array_module()
    rng = np.random.default_rng(118)
    B_ref = xp.asarray([[1e-5, -2e-5], [2e-5, 1e-5], [4e-5, -5e-5]])
    normal = xp.asarray([[0, 0], [0, 0], [1, 1]])
    values = xp.asarray(
        rng.normal(size=(2, 3, 2, 2, 3)) * np.array([0.002, 1e-9])[:, None, None, None, None]
    )
    dual = xp.asarray(rng.normal(size=(3, 2, 2, 3)))
    for operator in alfven_boundary_operators(B_ref, 2e-18, normal, boris_speed=1e6):
        assert operator.input_shape == (2, 3, 2)
        assert operator.output_shape == (3, 2)
        result = operator(values)
        adjoint_result = operator.adjoint()(dual)
        np.testing.assert_allclose(
            np.vdot(result, dual), np.vdot(values, adjoint_result), rtol=1e-13
        )
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(operator)(values), result, rtol=1e-13, atol=1e-17)
        matrix = operator.to_matrix()
        expected = (matrix @ values.reshape(12, -1)).reshape(result.shape)
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-17)
        np.testing.assert_allclose(operator(values), result, rtol=1e-13, atol=1e-17)
        np.testing.assert_allclose(operator.adjoint()(dual), adjoint_result, rtol=1e-13, atol=1e-8)


def test_boundary_map_uses_the_same_reference_validation():
    """Both characteristic forms share their plasma validation."""
    with pytest.raises(ValueError, match="tangent"):
        alfven_boundary_operators([[1e-5], [0], [0]], 1e-18, [[0], [0], [1]])
    with pytest.raises(ValueError, match="positive"):
        alfven_boundary_operators([[0], [0], [1e-5]], 0, [[0], [0], [1]])
