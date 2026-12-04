"""One-way superposition, reference residuals, and interval timing."""

import numpy as np
import pytest
from kompe.math import as_linear_map, diagonal_linear_map, get_array_module, get_backend
from scipy.linalg import expm

from pynamit.simulation.electrodynamics.induction import prepare_magnetic_correction


def _exact_total(A, forcing, initial, times, *, dt=None):
    """Independent exponential and discrete Euler formulas."""
    augmented = np.zeros((initial.size + 1, initial.size + 1))
    augmented[:-1, :-1] = A
    augmented[:-1, -1] = forcing
    if dt is None:
        propagators = [expm(t * augmented) for t in times]
    else:
        identity = np.eye(initial.size + 1)
        counts = np.floor(np.asarray(times) / dt).astype(int)
        propagators = [
            (identity + (time - count * dt) * augmented)
            @ np.linalg.matrix_power(identity + dt * augmented, int(count))
            for time, count in zip(times, counts, strict=True)
        ]
    return np.stack([(P @ np.r_[initial, 1])[:-1] for P in propagators], axis=-1)


@pytest.mark.parametrize("method", ["exponential", "euler", "RK45"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_moving_reference_and_load_event_preserve_superposition_and_timing(method, batch_size):
    """Reference slopes must not change physical forcing times."""
    xp = get_array_module()
    # Two magnetic coordinates and nonzero Hall-like off-diagonal terms.
    matrices = np.array([[[-0.3, 0.2], [-0.1, -0.4]], [[-0.5, 0.3], [-0.15, -0.6]]])
    forcing = np.array([[2e-10, -3e-10], [-4e-10, 2e-10]])
    times = [np.array([0, 0.13, 0.369999, 0.37]), np.array([0, 1e-6, 0.22, 0.8])]
    reference = np.array([[2e-9, -1e-9], [2.4e-9, -0.7e-9], [2.1e-9, -0.9e-9]])
    initial_correction = np.array([1e-10, -2e-10])
    total = reference[0] + initial_correction
    correction = xp.asarray(initial_correction)
    for interval in range(2):
        duration = times[interval][-1]
        slope = (reference[interval + 1] - reference[interval]) / duration
        advance = prepare_magnetic_correction(
            xp.asarray(matrices[interval]),
            xp.asarray(forcing[interval]),
            xp.asarray(reference[interval]),
            reference_rate=xp.asarray(slope),
            method=method,
            dt=2e-4 if method == "euler" else None,
            rtol=1e-11,
            atol=1e-21,
        )
        blocks = list(advance(correction, times[interval], batch_size=batch_size))
        assert (
            type(blocks[0]).__module__.split(".")[0]
            == type(xp.asarray(0)).__module__.split(".")[0]
        )
        actual = np.concatenate(blocks, axis=-1)
        expected = _exact_total(
            matrices[interval],
            forcing[interval],
            total,
            times[interval],
            dt=2e-4 if method == "euler" else None,
        )
        ref_samples = reference[interval, :, None] + slope[:, None] * times[interval]
        np.testing.assert_allclose(actual + ref_samples, expected, rtol=3e-11, atol=2e-21)
        np.testing.assert_array_equal(actual[:, 0], correction)
        correction = xp.asarray(actual[:, -1])
        total = actual[:, -1] + reference[interval + 1]


@pytest.mark.parametrize("method", ["exponential", "euler", "RK45"])
def test_consistent_stationary_reference_does_not_get_added_twice(method):
    """An unchanged driven reference needs exactly zero correction."""
    xp = get_array_module()
    A = as_linear_map(xp.asarray([[-0.3, 0.2], [-0.1, -0.4]]))
    reference = xp.asarray([2e-9, -3e-9])
    forcing = -A(reference)
    advance = prepare_magnetic_correction(
        A,
        forcing,
        reference,
        reference_rate=xp.zeros(2),
        method=method,
        dt=0.02 if method == "euler" else None,
        rtol=1e-11,
        atol=1e-21,
    )
    correction = np.concatenate(list(advance(xp.zeros(2), [0, 0.1, 0.7])), axis=-1)
    np.testing.assert_array_equal(correction, 0)


def test_diagonal_shaped_state_remains_structured_and_retains_the_reference_derivative(
    monkeypatch,
):
    """Keep shaped states, zero modes, and the -xref_dot term."""
    xp = get_array_module()
    rates = xp.asarray([[0.0, -0.2], [-0.3, -0.5]])
    A = diagonal_linear_map(rates.ravel(), input_shape=(2, 2), output_shape=(2, 2))
    original = type(A).to_matrix

    def no_dense_diagonal(self, *args, **kwargs):
        if self.is_diagonal:
            raise AssertionError("Diagonal correction evolution must stay vector-backed.")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(A), "to_matrix", no_dense_diagonal)
    reference = xp.asarray([[1.0, 2.0], [-1.0, 0.5]]) * 1e-9
    slope = xp.asarray([[3.0, -4.0], [2.0, 1.0]]) * 1e-10
    initial = xp.full((2, 2), 2e-10)
    advance = prepare_magnetic_correction(A, -A(reference), reference, reference_rate=slope)
    times = np.array([0, 0.2, 0.5, 1.0])
    actual = np.concatenate(list(advance(initial, times, batch_size=2)), axis=-1)
    expected = np.asarray(initial)[..., None] * np.exp(np.asarray(rates)[..., None] * times)
    expected -= np.asarray(slope)[..., None] * times
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=1e-23)


def test_reference_is_a_coordinate_choice_not_a_second_physical_drive():
    """Changing the decomposition preserves the physical trajectory."""
    xp = get_array_module()
    A = as_linear_map(xp.asarray([[-0.3, 0.2], [-0.1, -0.4]]))
    forcing = xp.asarray([2e-10, -3e-10])
    total_initial = xp.asarray([2e-9, -1e-9])
    references = [xp.asarray([1e-9, 0.0]), xp.asarray([4e-9, -2e-9])]
    slopes = [xp.asarray([1e-10, -2e-10]), xp.asarray([-3e-10, 1e-10])]
    times = xp.asarray([0, 0.23, 0.9])
    totals = []
    for reference, slope in zip(references, slopes, strict=True):
        advance = prepare_magnetic_correction(A, forcing, reference, reference_rate=slope)
        delta = xp.concatenate(list(advance(total_initial - reference, times)), axis=-1)
        totals.append(delta + reference[:, None] + slope[:, None] * times)
    np.testing.assert_allclose(totals[0], totals[1], rtol=3e-14, atol=1e-23)


def test_reference_jump_is_rebased_without_releasing_magnetic_energy():
    """A new reference snapshot is not a physical magnetic reset."""
    xp = get_array_module()
    A = xp.asarray([[-0.3, 0.2], [-0.1, -0.4]])
    forcing = xp.asarray([2e-10, -3e-10])
    initial = xp.asarray([2e-9, -1e-9])
    before = xp.asarray([1e-9, 3e-9])
    after = xp.asarray([-4e-9, 6e-9])
    first = prepare_magnetic_correction(A, forcing, before, reference_rate=xp.zeros(2))
    delta_before = list(first(initial - before, [0.7]))[0][:, -1]
    # Preserve x=reference+correction when the coordinate origin jumps.
    delta_after = delta_before - (after - before)
    np.testing.assert_allclose(before + delta_before, after + delta_after, atol=1e-24)
    second = prepare_magnetic_correction(A, forcing, after, reference_rate=xp.zeros(2))
    offsets = np.array([0.0, 0.2, 0.8])
    total = (
        np.concatenate(list(second(delta_after, offsets)), axis=-1) + np.asarray(after)[:, None]
    )
    expected = _exact_total(np.asarray(A), np.asarray(forcing), np.asarray(initial), offsets + 0.7)
    np.testing.assert_allclose(total, expected, rtol=3e-14, atol=1e-23)
    # Energy refers to the total state, not a reset correction norm.
    H = np.array([[3e20, 1e20], [1e20, 4e20]])
    np.testing.assert_allclose(
        np.einsum("it,ij,jt->t", total, H, total) / 2,
        np.einsum("it,ij,jt->t", expected, H, expected) / 2,
        rtol=5e-14,
    )


def test_reference_setup_owns_its_rate_without_modifying_caller_arrays():
    """A prepared interval is independent of later input mutations."""
    xp = get_array_module()
    rate = np.array([1e-10, -2e-10])
    saved = rate.copy()
    reference = np.array([1e-9, 2e-9])
    advance = prepare_magnetic_correction(
        xp.zeros((2, 2)), xp.zeros(2), reference, reference_rate=rate
    )
    np.testing.assert_array_equal(rate, saved)
    rate[:] = 0
    np.testing.assert_array_equal(reference, [1e-9, 2e-9])
    result = np.concatenate(list(advance(xp.zeros(2), [0, 1])), axis=-1)
    np.testing.assert_allclose(result[:, 1], -saved, atol=1e-25)


def test_matrix_free_correction_uses_native_operator_application():
    """Euler requires no hidden materialization or host transfer."""
    from kompe.math import LinearMap

    xp = get_array_module()
    diagonal = xp.asarray([-0.2, -0.4])
    A = LinearMap(
        shape=(2, 2),
        dtype=diagonal.dtype,
        matvec=lambda x: diagonal * x,
        rmatvec=lambda x: diagonal * x,
        backend_operands=(diagonal,),
    )
    reference = xp.asarray([2e-9, -1e-9])
    advance = prepare_magnetic_correction(
        A, -A(reference), reference, reference_rate=xp.zeros(2), method="euler", dt=0.01
    )
    initial = xp.asarray([1e-10, -2e-10])
    result = list(advance(initial, [0.1]))[0][:, 0]
    np.testing.assert_allclose(result, initial * (1 + 0.01 * diagonal) ** 10, rtol=3e-14)
    assert A.materialized_matrix is None
    if get_backend() == "jax":
        import jax

        assert isinstance(result, jax.Array)


@pytest.mark.parametrize("field", ["forcing", "reference_state", "reference_rate"])
def test_reference_shapes_are_not_silently_broadcast(field):
    """Magnetic coordinates are explicit at the coupling boundary."""
    inputs = dict(forcing=[0.0, 0.0], reference_state=[0.0, 0.0], reference_rate=[0.0, 0.0])
    inputs[field] = [0.0]
    with pytest.raises(ValueError, match="magnetic-state shape"):
        prepare_magnetic_correction(np.eye(2), **inputs)
