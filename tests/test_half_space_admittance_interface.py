"""Fourier/Laplace sampling and reusable array-backend boundary maps."""

import numpy as np
import pytest
from kompe.math import get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import cold_plasma_half_space_admittance


def test_frequency_and_wavevector_broadcast_with_batched_fields():
    """Retain sampled axes and experiment batches in every map path."""
    xp = get_array_module()
    B = xp.asarray([2e-5, -1e-5, 3e-5])
    density = 2e-18
    k = xp.asarray([[1e-6, 0, -2e-6], [3e-6, 0, 1e-6]])[:, :, None]
    p = xp.asarray([0.1, 0.3 + 0.8j, 2 - 1j, 3.0])[None, :]
    response = cold_plasma_half_space_admittance(B, density, k, p)
    assert response.input_shape == response.output_shape == (2, 3, 4)
    rng = np.random.default_rng(368)
    E = xp.asarray(rng.normal(size=(2, 3, 4, 2, 3)) + 1j * rng.normal(size=(2, 3, 4, 2, 3)))
    g = response(E)
    # Each Fourier/Laplace pair is independent; the two trailing axes
    # label experiments, not another set of boundary coordinates.
    for i in range(3):
        for j in range(4):
            single = cold_plasma_half_space_admittance(B, density, k[:, i, 0], p[0, j])
            np.testing.assert_allclose(single(E[:, i, j]), g[:, i, j], rtol=2e-13, atol=1e-14)
    dual = xp.asarray(rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape))
    np.testing.assert_allclose(xp.vdot(dual, g), xp.vdot(response.adjoint()(dual), E), rtol=2e-13)
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(response)(E), g, rtol=2e-13, atol=1e-14)
    matrix = response.to_matrix()
    np.testing.assert_allclose(
        (matrix @ E.reshape(24, -1)).reshape(g.shape), g, rtol=2e-13, atol=1e-14
    )
    np.testing.assert_allclose(response(E), g, rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(
        xp.vdot(dual, response(E)), xp.vdot(response.adjoint()(dual), E), rtol=2e-13
    )


def test_real_fields_polarity_and_tangential_frame_covariance():
    """Respect real fields, B reversal and Cartesian frame rotation."""
    B = np.array([2e-5, -1e-5, 3e-5])
    k, p = np.array([3e-6, -2e-6]), 0.3 + 0.8j
    density = 2e-18
    Y = np.asarray(cold_plasma_half_space_admittance(B, density, k, p).to_matrix())
    conjugate = cold_plasma_half_space_admittance(B, density, -k, p.conjugate())
    np.testing.assert_allclose(conjugate.to_matrix(), Y.conj(), rtol=2e-13)
    reversed_field = cold_plasma_half_space_admittance(-B, density, k, p)
    np.testing.assert_allclose(reversed_field.to_matrix(), Y, rtol=2e-13)
    angle = 0.63
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated_B = np.r_[rotation @ B[:2], B[2]]
    rotated = cold_plasma_half_space_admittance(rotated_B, density, rotation @ k, p)
    np.testing.assert_allclose(rotated.to_matrix(), rotation @ Y @ rotation.T, rtol=2e-13)


def test_integer_wavenumbers_are_promoted_before_squaring():
    """Integer input units must not cause integer overflow."""
    inputs = dict(B_ref=[0, 0, 1e-5], mass_density=1e-18, laplace_frequency=1)
    integer = cold_plasma_half_space_admittance(
        wavevector=np.array([20, 0], dtype=np.int8), **inputs
    )
    floating = cold_plasma_half_space_admittance(wavevector=[20.0, 0.0], **inputs)
    np.testing.assert_allclose(integer.to_matrix(), floating.to_matrix(), rtol=2e-14)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"B_ref": [[0], [0], [1e-5]]}, "uniform exterior"),
        ({"mass_density": [1e-18]}, "uniform exterior"),
        ({"B_ref": [1e-5, 0, 0]}, "tangent"),
        ({"wavevector": [1, 2, 3]}, "shape"),
        ({"wavevector": [1j, 0]}, "real"),
        ({"wavevector": [np.nan, 0]}, "finite"),
        ({"laplace_frequency": 1j}, "positive real part"),
        ({"laplace_frequency": -1}, "positive real part"),
        ({"laplace_frequency": np.inf}, "finite"),
    ],
)
def test_half_space_rejects_inputs_outside_its_physical_contract(overrides, message):
    """Reject unsupported plasma and exterior boundary problems."""
    inputs = dict(B_ref=[0, 0, 1e-5], mass_density=1e-18, wavevector=[0, 0], laplace_frequency=1)
    with pytest.raises(ValueError, match=message):
        cold_plasma_half_space_admittance(**(inputs | overrides))
