"""Inspectable one-way boundary traces, signs and energy accounting."""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import LinearMap, get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import (
    alfven_impedance_operator,
    impedance_boundary_traces,
)


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
@pytest.mark.parametrize("materialized", [False, True])
def test_boundary_traces_retain_full_fields_and_signed_poynting_work(batch_shape, materialized):
    """Check work independently using Cartesian cross products."""
    xp = get_array_module()
    rng = np.random.default_rng(284)
    normal = rng.normal(size=(3, 5))
    normal /= np.linalg.norm(normal, axis=0)
    B0 = 3e-5 * rng.normal(size=normal.shape)
    areas = np.arange(1, 6) * 1e8
    E = rng.normal(size=(3, 5) + batch_shape) * 1e-3
    b = rng.normal(size=E.shape) * 1e-9
    load = alfven_impedance_operator(xp.asarray(B0), 1e-18, xp.asarray(normal))
    if materialized:
        load.to_matrix()
    traces = impedance_boundary_traces(xp.asarray(E), xp.asarray(b), load, normal, areas)
    n = normal.reshape(normal.shape + (1,) * len(batch_shape))
    poynting = np.sum(n * np.cross(E, b, axis=0), axis=0) / MU0
    np.testing.assert_allclose(traces["power_density"], poynting, atol=1e-21)
    np.testing.assert_allclose(traces["power"], np.einsum("p,p...->...", areas, poynting))
    np.testing.assert_array_equal(traces["magnetic_field"], b)
    np.testing.assert_allclose(
        (traces["incoming_electric"] + traces["outgoing_electric"]) / 2,
        E - n * np.sum(n * E, axis=0),
        atol=1e-18,
    )
    assert np.shape(traces["power"]) == batch_shape
    if get_backend() == "jax":
        import jax

        assert all(isinstance(value, jax.Array) for value in traces.values())


def test_radial_signals_are_twice_the_incident_and_reflected_wave_amplitudes():
    """An inward wave has negative power; do not clip the output."""
    xp = get_array_module()
    normal = xp.asarray([[0.0], [0.0], [1.0]])
    speed, strength, area = 8e5, 4e-5, 2e8
    Z = alfven_impedance_operator(strength * normal, strength**2 / (MU0 * speed**2), normal)
    inward = xp.asarray([[2e-3], [-3e-3], [0.0]])
    outward = 0.2 * inward
    E = inward + outward
    g = (outward - inward) / (MU0 * speed)
    b = MU0 * xp.cross(normal, g, axis=0)
    traces = impedance_boundary_traces(E, b, Z, normal, [area])
    np.testing.assert_allclose(traces["incoming_electric"], 2 * inward, atol=1e-18)
    np.testing.assert_allclose(traces["outgoing_electric"], 2 * outward, atol=1e-18)
    expected = area * xp.sum(outward**2 - inward**2) / (MU0 * speed)
    np.testing.assert_allclose(traces["power"], expected)
    assert float(traces["power"]) < 0


def test_grazing_load_needs_no_inverse_and_power_change_retains_cross_terms():
    """Correction self-power is not the change in total power."""
    xp = get_array_module()
    normal = xp.asarray([[0.0], [0.0], [1.0]])
    Z = alfven_impedance_operator(xp.asarray([[3e-5], [0.0], [0.0]]), 1e-18, normal)
    # Even this matrix-free wrapper must remain unmaterialized.
    load = LinearMap(
        shape=Z.shape,
        input_shape=Z.input_shape,
        output_shape=Z.output_shape,
        dtype=Z.dtype,
        matvec=Z.matvec,
        rmatvec=Z.rmatvec,
        backend_operands=Z.backend_operands,
    )
    b_ref = xp.asarray([[2e-9], [3e-9], [-4e-9]])
    E_ref = xp.asarray([[0.0], [2e-3], [0.0]])
    delta_b = xp.asarray([[-1e-9], [2e-9], [7e-9]])
    delta_g = -xp.cross(normal, delta_b, axis=0) / MU0
    delta_E = load(delta_g)
    reference = impedance_boundary_traces(E_ref, b_ref, load, normal, [2e8])
    response = impedance_boundary_traces(E_ref + delta_E, b_ref + delta_b, load, normal, [2e8])
    correction = impedance_boundary_traces(delta_E, delta_b, load, normal, [2e8])
    np.testing.assert_allclose(reference["incoming_electric"], response["incoming_electric"])
    np.testing.assert_allclose(correction["incoming_electric"], 0, atol=1e-18)
    assert float(correction["power"]) >= 0
    cross = 2e8 * xp.sum(E_ref * delta_g + delta_E * reference["magnetic_load"])
    np.testing.assert_allclose(response["power"] - reference["power"], correction["power"] + cross)
    assert abs(float(cross)) > 1e-3
    assert load.materialized_matrix is None
    np.testing.assert_array_equal(response["magnetic_field"][2], (b_ref + delta_b)[2])


@pytest.mark.parametrize("invalid", ["shape", "normal", "areas", "complex", "complex_load", "nan"])
def test_boundary_trace_contract_rejects_ambiguous_or_invalid_values(invalid):
    """Reject bad shapes, geometry and noninstantaneous fields."""
    xp = get_array_module()
    normal = xp.asarray([[0.0], [0.0], [1.0]])
    Z = alfven_impedance_operator(3e-5 * normal, 1e-18, normal)
    E, b, areas = xp.ones((3, 1)), xp.ones((3, 1)), [1.0]
    if invalid == "shape":
        b = b[..., None]
    elif invalid == "normal":
        normal = 2 * normal
    elif invalid == "areas":
        areas = [0.0]
    elif invalid == "complex":
        E = E + 1j
    elif invalid == "complex_load":
        Z = 1j * Z
    else:
        b = b * xp.nan
    with pytest.raises(ValueError):
        impedance_boundary_traces(E, b, Z, normal, areas)
