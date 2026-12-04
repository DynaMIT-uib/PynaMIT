"""Traveling waves, energy flux, and reusable local Alfvén operators."""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import alfven_characteristic_operators


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("boris_speed", [None, 1e6])
def test_traveling_wave_has_only_its_propagating_characteristic(polarity, direction, boris_speed):
    """Induction fixes b/v for the traveling profile f(z-c*t)."""
    xp = get_array_module()
    field_strength, density = 4e-5, 3e-19
    inverse_speed_squared = MU0 * density / field_strength**2
    if boris_speed is not None:
        inverse_speed_squared += 1 / boris_speed**2
    phase_speed = direction / np.sqrt(inverse_speed_squared)
    z, t = np.linspace(-1e6, 1e6, 7), 0.4
    velocity = np.zeros((3, z.size))
    velocity[0] = 150 * np.exp(-(((z - phase_speed * t) / 2e5) ** 2))
    # ∂t b = Bz ∂z v gives b = -Bz v/c for a traveling profile.
    magnetic = -polarity * field_strength * velocity / phase_speed
    normal = np.broadcast_to([[0], [0], [1]], velocity.shape)
    B_ref = polarity * field_strength * normal
    incoming, outgoing = alfven_characteristic_operators(
        xp.asarray(B_ref), density, xp.asarray(normal), boris_speed=boris_speed
    )
    wave = xp.asarray(np.stack((velocity, magnetic)))
    active, absent = (incoming, outgoing) if direction < 0 else (outgoing, incoming)

    np.testing.assert_allclose(active(wave), 2 * velocity, rtol=2e-14, atol=1e-13)
    np.testing.assert_allclose(absent(wave), 0, atol=1e-13)


@pytest.mark.parametrize("boris_speed", [None, 8e5])
def test_characteristics_reconstruct_transverse_fields_and_poynting_flux(boris_speed):
    """Wave energies reproduce kinetic/magnetic energy and E×b flux."""
    xp = get_array_module()
    rng = np.random.default_rng(734)
    B_ref = 4e-5 * rng.normal(size=(3, 9))
    direction = B_ref / np.linalg.norm(B_ref, axis=0)
    normal = rng.normal(size=B_ref.shape)
    normal /= np.linalg.norm(normal, axis=0)
    density = np.geomspace(1e-19, 1e-17, B_ref.shape[1])
    velocity = np.cross(direction.T, rng.normal(size=B_ref.T.shape)).T * 120
    magnetic = np.cross(direction.T, rng.normal(size=B_ref.T.shape)).T * 1e-9
    incoming, outgoing = alfven_characteristic_operators(
        xp.asarray(B_ref), xp.asarray(density), xp.asarray(normal), boris_speed=boris_speed
    )
    wave = xp.asarray(np.stack((velocity, magnetic)))
    w_in, w_out = np.asarray(incoming(wave)), np.asarray(outgoing(wave))
    rho_eff = density.copy()
    if boris_speed is not None:
        rho_eff += np.sum(B_ref**2, axis=0) / (MU0 * boris_speed**2)
    a = np.sqrt(MU0 * rho_eff)
    B_normal = np.sum(B_ref * normal, axis=0)

    np.testing.assert_allclose((w_in + w_out) / 2, velocity, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(
        np.sign(B_normal) * a * (w_in - w_out) / 2, magnetic, rtol=1e-10, atol=1e-22
    )
    energy = rho_eff * np.sum(velocity**2, axis=0) / 2 + np.sum(magnetic**2, axis=0) / (2 * MU0)
    wave_energy = rho_eff * np.sum(w_in**2 + w_out**2, axis=0) / 4
    np.testing.assert_allclose(wave_energy, energy, rtol=1e-13)
    electric = -np.cross(velocity.T, B_ref.T).T
    outward_flux = np.sum(np.cross(electric.T, magnetic.T).T * normal, axis=0) / MU0
    channel_flux = np.abs(B_normal) * a * np.sum(w_out**2 - w_in**2, axis=0) / (4 * MU0)
    np.testing.assert_allclose(channel_flux, outward_flux, rtol=1e-10, atol=1e-20)


def test_characteristics_are_rotation_covariant_and_remove_longitudinal_fields():
    """Rotation and longitudinal fields do not change the wave split."""
    xp = get_array_module()
    rng = np.random.default_rng(992)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    B_ref = 4e-5 * rng.normal(size=(3, 5))
    normal = rng.normal(size=B_ref.shape)
    normal /= np.linalg.norm(normal, axis=0)
    values = rng.normal(size=(2, 3, 5)) * np.array([100, 1e-8])[:, None, None]
    rotated = np.einsum("ij,ajn->ain", rotation, values)
    original_maps = alfven_characteristic_operators(xp.asarray(B_ref), 2e-18, xp.asarray(normal))
    rotated_maps = alfven_characteristic_operators(
        xp.asarray(rotation @ B_ref), 2e-18, xp.asarray(rotation @ normal)
    )
    longitudinal = (
        (B_ref / np.linalg.norm(B_ref, axis=0))[None]
        * rng.normal(size=(2, 1, 5))
        * np.array([100, 1e-9])[:, None, None]
    )
    reversed_maps = alfven_characteristic_operators(xp.asarray(B_ref), 2e-18, xp.asarray(-normal))

    for original_map, rotated_map, reversed_map in zip(
        original_maps, rotated_maps, reversed_maps[::-1], strict=True
    ):
        expected = rotation @ np.asarray(original_map(xp.asarray(values)))
        np.testing.assert_allclose(
            rotated_map(xp.asarray(rotated)), expected, rtol=1e-12, atol=1e-11
        )
        np.testing.assert_allclose(original_map(xp.asarray(longitudinal)), 0, atol=1e-12)
        np.testing.assert_allclose(
            reversed_map(xp.asarray(values)), original_map(xp.asarray(values)), rtol=1e-14
        )


def test_boris_inertia_has_physical_and_low_density_limits():
    """Weak limiting recovers MHD; low density gives v_A_eff -> c_a."""
    xp = get_array_module()
    B_ref = xp.asarray([[0], [0], [4e-5]])
    normal = xp.asarray([[0], [0], [1]])
    magnetic_wave = xp.asarray([[[0], [0], [0]], [[0], [5e-10], [0]]])
    physical = alfven_characteristic_operators(B_ref, 2e-18, normal)
    unlimited = alfven_characteristic_operators(B_ref, 2e-18, normal, boris_speed=1e20)
    for physical_map, unlimited_map in zip(physical, unlimited, strict=True):
        np.testing.assert_allclose(
            unlimited_map(magnetic_wave), physical_map(magnetic_wave), rtol=1e-14
        )
    incoming, outgoing = alfven_characteristic_operators(B_ref, 1e-30, normal, boris_speed=1e6)
    # For a pure magnetic disturbance, |w|/|b| tends to c_a/|B_ref|.
    expected = np.array([[0], [1e6 * 5e-10 / 4e-5], [0]])
    np.testing.assert_allclose(incoming(magnetic_wave), expected, rtol=1e-14)
    np.testing.assert_allclose(outgoing(magnetic_wave), -expected, rtol=1e-14)


def test_characteristic_maps_reuse_component_structure_with_batches_and_adjoints():
    """Pointwise, dense and adjoint paths preserve domain axes."""
    xp = get_array_module()
    rng = np.random.default_rng(892)
    B_ref = xp.asarray([[1e-5, -2e-5], [2e-5, 1e-5], [4e-5, -5e-5]])
    normal = xp.asarray([[0, 0], [0, 0], [1, 1]])
    values = xp.asarray(
        rng.normal(size=(2, 3, 2, 2, 3)) * np.array([100, 1e-9])[:, None, None, None, None]
    )
    dual = xp.asarray(rng.normal(size=(3, 2, 2, 3)))
    for operator in alfven_characteristic_operators(B_ref, 2e-18, normal):
        assert operator.input_shape == (2, 3, 2)
        assert operator.output_shape == (3, 2)
        result = operator(values)
        assert (
            type(result).__module__.split(".")[0] == type(xp.asarray(0)).__module__.split(".")[0]
        )
        adjoint_result = operator.adjoint()(dual)
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(operator)(values), result, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(
            np.vdot(result, dual), np.vdot(values, adjoint_result), rtol=1e-13
        )
        matrix = operator.to_matrix()
        dense_result = (matrix @ values.reshape(12, -1)).reshape(result.shape)
        np.testing.assert_allclose(dense_result, result, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(operator(values), result, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(operator.adjoint()(dual), adjoint_result, rtol=1e-13, atol=1e-4)


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("B_ref", [0, 0, 4e-5], "shape"),
        ("B_ref", [[0], [0], [0]], "nonzero"),
        ("B_ref", [[0], [0], [np.inf]], "finite"),
        ("B_ref", [[1e-5], [0], [0]], "tangent"),
        ("mass_density", 0, "positive"),
        ("mass_density", np.nan, "finite"),
        ("mass_density", [[1e-18]], "shape"),
        ("outward_normal", [[0], [0], [2]], "unit"),
        ("outward_normal", [[0], [0], [np.nan]], "finite"),
        ("outward_normal", [0, 0, 1], "shape"),
        ("boris_speed", -1, "positive"),
        ("boris_speed", np.inf, "finite"),
        ("boris_speed", [1e6], "scalar"),
    ],
)
def test_invalid_reference_plasma_is_rejected_at_operator_construction(argument, value, message):
    """Invalid references fail before repeated map application."""
    inputs = dict(B_ref=[[0], [0], [4e-5]], mass_density=2e-18, outward_normal=[[0], [0], [1]])
    inputs[argument] = value
    with pytest.raises(ValueError, match=message):
        alfven_characteristic_operators(**inputs)
