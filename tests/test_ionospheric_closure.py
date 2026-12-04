"""Tests for height-integrated ionospheric closure equations."""

import numpy as np
import pytest
from kompe.math import (
    LeastSquaresSolver,
    LinearMap,
    as_linear_map,
    backend_context,
    get_array_module,
    get_backend,
    set_backend,
)

from pynamit.simulation.electrodynamics.ionospheric_closure import (
    Q_eff_on_grid_from_wind,
    build_Q_eff_coefficient_solver,
    conductance_from_log_coordinates,
    conductance_to_log_coordinates,
    conductance_to_resistance,
    electric_field_from_weighted_winds,
    electric_field_on_grid,
    hall_geometry_tensor,
    joule_heating_from_current,
    pedersen_geometry_tensor,
    resistance_from_log_conductance_coordinates,
    resistance_tensor_on_grid,
    resistance_to_conductance,
    resistance_to_log_conductance_coordinates,
    solve_Q_eff_coefficients,
    wind_motional_E_tensor,
)


def test_pedersen_hall_inversion_is_reversible():
    """Finite Pedersen/Hall pairs invert to their original values."""
    hall = np.array([3.0, 4.0])
    pedersen = np.array([4.0, 3.0])

    etaP, etaH = conductance_to_resistance(pedersen, hall)
    SigmaP, SigmaH = resistance_to_conductance(etaP, etaH)

    np.testing.assert_allclose(SigmaP, pedersen)
    np.testing.assert_allclose(SigmaH, hall)


def test_log_conductance_coordinates_preserve_positive_tensor_and_reciprocal_pair():
    """Magnitude/ratio reconstruct conductance and resistance."""
    pedersen = np.array([1.0, 2.0, 8.0])
    hall = np.array([0.5, 3.0, 16.0])

    log_magnitude, log_ratio = conductance_to_log_coordinates(pedersen, hall)
    reconstructed = conductance_from_log_coordinates(log_magnitude, log_ratio)
    resistance = resistance_from_log_conductance_coordinates(log_magnitude, log_ratio)
    expected_resistance = conductance_to_resistance(pedersen, hall)

    np.testing.assert_allclose(reconstructed[0], pedersen)
    np.testing.assert_allclose(reconstructed[1], hall)
    np.testing.assert_allclose(resistance[0], expected_resistance[0])
    np.testing.assert_allclose(resistance[1], expected_resistance[1])
    np.testing.assert_allclose(log_ratio, np.log(hall / pedersen))


def test_pedersen_hall_inversion_avoids_intermediate_overflow():
    """A representable inverse must not disappear through overflow."""
    xp = get_array_module()
    values = xp.asarray([1e-300, 1e300])
    pedersen, hall = conductance_to_resistance(values, values)
    np.testing.assert_allclose(pedersen * values, 0.5, rtol=1e-14, atol=0)
    np.testing.assert_allclose(hall * values, 0.5, rtol=1e-14, atol=0)
    # JAX devices may flush subnormal results to zero. NumPy also
    # preserves the representable inverse at the floating-point limit.
    with backend_context("numpy"):
        result = conductance_to_resistance(1e308, 1e308)
    np.testing.assert_allclose(result, [5e-309, 5e-309], rtol=1e-14, atol=0)


def test_log_coordinates_do_not_require_a_representable_magnitude():
    """Logs remain finite even when the physical norm overflows."""
    xp = get_array_module()
    values = xp.asarray([1e-300, 1.6e308])
    log_norm = np.log(np.asarray(values)) + 0.5 * np.log(2.0)
    conductance = conductance_to_log_coordinates(values, values)
    resistance = resistance_to_log_conductance_coordinates(values, values)
    np.testing.assert_allclose(conductance[0], log_norm, atol=0, rtol=1e-14)
    np.testing.assert_allclose(resistance[0], -log_norm, atol=0, rtol=1e-14)
    np.testing.assert_allclose(conductance[1], 0, atol=0)
    np.testing.assert_allclose(resistance[1], 0, atol=0)


def test_resistance_maps_directly_to_the_same_log_conductance_coordinates():
    """Match direct resistance and reciprocal conductance routes."""
    etaP = np.array([0.4, 0.2, 0.01])
    etaH = np.array([0.3, 0.1, 0.02])
    pedersen, hall = resistance_to_conductance(etaP, etaH)

    direct = resistance_to_log_conductance_coordinates(etaP, etaH)
    via_conductance = conductance_to_log_coordinates(pedersen, hall)

    np.testing.assert_allclose(direct[0], via_conductance[0])
    np.testing.assert_allclose(direct[1], via_conductance[1])
    reconstructed = resistance_from_log_conductance_coordinates(*direct)
    np.testing.assert_allclose(reconstructed[0], etaP)
    np.testing.assert_allclose(reconstructed[1], etaH)


def test_log_coordinate_maps_remain_finite_across_extreme_ratios():
    """Log differences avoid overflow in component ratios."""
    etaP = np.array([1e-300, 1e300])
    etaH = np.array([1e300, 1e-300])

    log_magnitude, log_ratio = resistance_to_log_conductance_coordinates(etaP, etaH)

    assert np.all(np.isfinite(log_magnitude))
    assert np.all(np.isfinite(log_ratio))
    reconstructed = resistance_from_log_conductance_coordinates(log_magnitude, log_ratio)
    np.testing.assert_allclose(reconstructed[0], etaP, rtol=1e-13)
    np.testing.assert_allclose(reconstructed[1], etaH, rtol=1e-13)

    log_magnitude, log_ratio = conductance_to_log_coordinates(etaP, etaH)
    assert np.all(np.isfinite(log_magnitude))
    assert np.all(np.isfinite(log_ratio))
    reconstructed = conductance_from_log_coordinates(log_magnitude, log_ratio)
    np.testing.assert_allclose(reconstructed[0], etaP, rtol=1e-13)
    np.testing.assert_allclose(reconstructed[1], etaH, rtol=1e-13)


@pytest.mark.parametrize(
    ("etaP", "etaH", "message"),
    [
        ([0.0, 1.0], [1.0, 1.0], "Pedersen"),
        ([1.0, 1.0], [0.0, 1.0], "Hall"),
        ([1.0, np.nan], [1.0, 1.0], "Pedersen"),
    ],
)
def test_log_conductance_coordinates_require_positive_resistance(etaP, etaH, message):
    """Resistance log coordinates require positive finite components."""
    with pytest.raises(ValueError, match=message):
        resistance_to_log_conductance_coordinates(etaP, etaH)


def test_log_conductance_reference_only_shifts_magnitude():
    """A unit-reference change adds a magnitude-coordinate shift."""
    pedersen = np.array([1.0, 2.0])
    hall = np.array([3.0, 4.0])

    unit_magnitude, unit_ratio = conductance_to_log_coordinates(pedersen, hall)
    scaled_magnitude, scaled_ratio = conductance_to_log_coordinates(
        pedersen, hall, reference_conductance=2.5
    )

    np.testing.assert_allclose(scaled_magnitude, unit_magnitude - np.log(2.5))
    np.testing.assert_allclose(scaled_ratio, unit_ratio)
    reconstructed = conductance_from_log_coordinates(
        scaled_magnitude, scaled_ratio, reference_conductance=2.5
    )
    np.testing.assert_allclose(reconstructed[0], pedersen)
    np.testing.assert_allclose(reconstructed[1], hall)


@pytest.mark.parametrize("reference", [0.0, -1.0, np.nan, np.inf])
def test_log_conductance_coordinates_require_a_physical_reference(reference):
    """Every conversion rejects a nonphysical logarithm reference."""
    with pytest.raises(ValueError, match="reference_conductance"):
        conductance_to_log_coordinates(1.0, 1.0, reference_conductance=reference)
    with pytest.raises(ValueError, match="reference_conductance"):
        conductance_from_log_coordinates(0.0, 0.0, reference_conductance=reference)
    with pytest.raises(ValueError, match="reference_conductance"):
        resistance_from_log_conductance_coordinates(0.0, 0.0, reference_conductance=reference)
    with pytest.raises(ValueError, match="reference_conductance"):
        resistance_to_log_conductance_coordinates(1.0, 1.0, reference_conductance=reference)


@pytest.mark.parametrize(
    ("pedersen", "hall", "message"),
    [
        ([0.0, 1.0], [1.0, 1.0], "Pedersen"),
        ([1.0, 1.0], [0.0, 1.0], "Hall"),
        ([1.0, np.nan], [1.0, 1.0], "Pedersen"),
    ],
)
def test_log_conductance_coordinates_require_positive_finite_inputs(pedersen, hall, message):
    """Log coordinates reject values outside their physical domain."""
    with pytest.raises(ValueError, match=message):
        conductance_to_log_coordinates(pedersen, hall)


def test_pedersen_hall_inversion_broadcasts_and_marks_zero_pair_invalid():
    """Hall values broadcast and a zero tensor has no finite inverse."""
    with np.errstate(invalid="ignore"):
        etaP, etaH = conductance_to_resistance(np.array([2.0, 0.0]), 0.0)

    np.testing.assert_allclose(etaP[0], 0.5)
    np.testing.assert_allclose(etaH[0], 0.0)
    assert np.isnan(etaP[1])
    assert np.isnan(etaH[1])


def test_pedersen_hall_inversion_does_not_discard_small_finite_values():
    """A small representable tensor remains invertible."""
    pedersen = 0.75 * np.sqrt(np.finfo(float).tiny)

    etaP, etaH = conductance_to_resistance(pedersen, 0.0)

    assert np.isfinite(etaP)
    assert etaP > 0.0
    assert etaH == 0.0


def test_geometry_tensors_encode_horizontal_ohms_law():
    """Closure geometry follows the magnetic-field direction."""
    btheta = np.array([0.3, -0.4])
    bphi = np.array([0.4, 0.1])
    br = np.sqrt(1.0 - btheta**2 - bphi**2)
    Br = np.array([3.0, -2.0])

    pedersen = pedersen_geometry_tensor(btheta, bphi, br)
    hall = hall_geometry_tensor(br)
    wind_map = wind_motional_E_tensor(Br)

    np.testing.assert_allclose(pedersen, np.swapaxes(pedersen, 0, 1))
    np.testing.assert_allclose(hall, -np.swapaxes(hall, 0, 1))
    wind = np.array([[2.0, 5.0], [7.0, 11.0]])
    np.testing.assert_allclose(
        np.einsum("ijg,jg->ig", wind_map, wind),
        np.array([[-Br[0] * 7.0, -Br[1] * 11.0], [Br[0] * 2.0, Br[1] * 5.0]]),
    )


def test_resistance_tensor_combines_pedersen_and_hall_parts():
    """The sheet resistance is etaP P plus etaH H pointwise."""
    etaP = np.array([2.0, 3.0])
    etaH = np.array([5.0, -7.0])
    pedersen = np.array([[[2.0, 4.0], [1.0, 0.0]], [[1.0, 0.0], [3.0, 5.0]]])
    hall = np.array([[[0.0, 0.0], [1.0, 2.0]], [[-1.0, -2.0], [0.0, 0.0]]])

    resistance = resistance_tensor_on_grid(etaP, etaH, pedersen, hall)

    expected = etaP * pedersen + etaH * hall
    np.testing.assert_allclose(resistance, expected)


def test_pointwise_ohms_law_has_a_regular_radial_electric_field_limit():
    """The full perpendicular E is finite even at br=0."""
    xp = get_array_module()
    br = xp.asarray([0.0, 1e-8, -1e-8, 1e-4, -1e-4, 0.3])
    btheta, bphi = 0.6 * xp.sqrt(1 - br**2), 0.8 * xp.sqrt(1 - br**2)
    b = xp.stack((br, btheta, bphi))
    B = 4e-5 * b
    current = xp.broadcast_to(xp.asarray([0.0, 0.08, -0.03])[:, None], b.shape)
    wind = xp.broadcast_to(xp.asarray([0.0, 200.0, -130.0])[:, None], b.shape)
    etaP, etaH = 5 / 34, 3 / 34
    resistance = resistance_tensor_on_grid(
        etaP, etaH, pedersen_geometry_tensor(btheta, bphi, br), hall_geometry_tensor(br)
    )
    actual = electric_field_on_grid(
        current[1:], resistance, wind=wind[1:], wind_to_E=wind_motional_E_tensor(B[0])
    )
    # Three-dimensional Ohm's law provides the finite radial component
    # independently of the horizontal tensor or its singular inverse.
    perpendicular_current = current - b * xp.sum(b * current, axis=0)
    expected = (
        etaP * perpendicular_current
        + etaH * xp.cross(current, b, axis=0)
        - xp.cross(wind, B, axis=0)
    )
    np.testing.assert_allclose(actual, expected[1:], atol=1e-17)
    np.testing.assert_allclose(xp.sum(b[1:] * actual, axis=0), -br * expected[0], atol=1e-17)
    assert bool(xp.all(xp.isfinite(expected)))


def test_grid_electric_field_combines_resistive_and_wind_terms():
    """Direct closure evaluation follows E = R J - u cross B."""
    current = np.array([[1.0, 2.0], [3.0, 4.0]])
    resistance = np.array([[[2.0, 3.0], [1.0, -1.0]], [[-1.0, 1.0], [4.0, 5.0]]])
    wind = np.array([[5.0, 6.0], [7.0, 8.0]])
    wind_to_E = np.array([[[0.0, 0.0], [-2.0, 3.0]], [[2.0, -3.0], [0.0, 0.0]]])

    electric_field = electric_field_on_grid(current, resistance, wind=wind, wind_to_E=wind_to_E)

    expected = np.einsum("ijg,jg->ig", resistance, current)
    expected += np.einsum("ijg,jg->ig", wind_to_E, wind)
    np.testing.assert_allclose(electric_field, expected)


def test_joule_heating_is_the_pedersen_part_of_resistive_work():
    """The antisymmetric Hall closure contributes no dissipation."""
    current = np.array([[1.0, 2.0], [3.0, 4.0]])
    etaP = np.array([2.0, 3.0])
    etaH = np.array([5.0, -7.0])
    pedersen = np.array([[[2.0, 4.0], [1.0, 0.0]], [[1.0, 0.0], [3.0, 5.0]]])
    hall = np.array([[[0.0, 0.0], [1.0, 2.0]], [[-1.0, -2.0], [0.0, 0.0]]])
    resistance = resistance_tensor_on_grid(etaP, etaH, pedersen, hall)

    heating = joule_heating_from_current(current, etaP, pedersen)
    resistive_work = np.einsum("ig,ijg,jg->g", current, resistance, current)

    np.testing.assert_allclose(heating, resistive_work)
    assert np.all(heating >= 0.0)


def test_Q_eff_inverts_wind_electric_field_through_resistance():
    """Q_eff reproduces wind E through the resistive closure."""
    wind = np.array([[2.0, -1.0], [3.0, 4.0]])
    wind_to_E = np.array([[[0.0, 0.0], [2.0, 3.0]], [[-2.0, -3.0], [0.0, 0.0]]])
    resistance = np.array([[[4.0, 5.0], [1.0, -2.0]], [[-1.0, 2.0], [3.0, 4.0]]])

    Q_eff = Q_eff_on_grid_from_wind(wind, wind_to_E, resistance)
    E_wind = np.einsum("abg,bg->ag", wind_to_E, wind)
    reconstructed = np.einsum("abg,bg->ag", resistance, Q_eff)

    np.testing.assert_allclose(reconstructed, E_wind)


@pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3), (2, 3, 4)])
def test_pointwise_closure_retains_grid_and_time_axes(sample_shape):
    """Ohm's law, wind equivalence, and Joule work share one layout."""
    rng = np.random.default_rng(12)
    current = rng.normal(size=(2,) + sample_shape)
    wind = rng.normal(size=(2,) + sample_shape)
    b = rng.normal(size=(3,) + sample_shape)
    b[0] += 5.0
    b /= np.linalg.norm(b, axis=0)
    pedersen = pedersen_geometry_tensor(b[1], b[2], b[0])
    hall = hall_geometry_tensor(b[0])
    etaP = np.full(sample_shape, 2.0)
    etaH = np.full(sample_shape, 3.0)
    resistance = resistance_tensor_on_grid(etaP, etaH, pedersen, hall)
    wind_to_E = rng.normal(size=(2, 2) + sample_shape)

    expected_wind_E = np.einsum("ij...,j...->i...", wind_to_E, wind)
    resistive_E = np.einsum("ij...,j...->i...", resistance, current)
    actual_E = electric_field_on_grid(current, resistance, wind=wind, wind_to_E=wind_to_E)
    np.testing.assert_allclose(actual_E, resistive_E + expected_wind_E)
    assert actual_E.shape == (2,) + sample_shape

    Q_eff = Q_eff_on_grid_from_wind(wind, wind_to_E, resistance)
    assert Q_eff.shape == (2,) + sample_shape
    np.testing.assert_allclose(electric_field_on_grid(Q_eff, resistance), expected_wind_E)
    heating = joule_heating_from_current(current, etaP, pedersen)
    assert heating.shape == sample_shape
    np.testing.assert_allclose(heating, np.sum(current * resistive_E, axis=0), rtol=1e-13)


@pytest.mark.parametrize("sample_shape", [(), (4,), (2, 3)])
def test_weighted_winds_preserve_sample_axes_and_broadcast_conductance(sample_shape):
    """A height-independent wind gives -u cross B on any sample grid."""
    rng = np.random.default_rng(17)
    wind = rng.normal(size=(2,) + sample_shape)
    magnetic_field = rng.normal(size=(3,) + sample_shape)
    magnetic_unit_vector = magnetic_field / np.linalg.norm(magnetic_field, axis=0)
    etaP, etaH = conductance_to_resistance(4.0, 3.0)

    E_r, E_theta, E_phi = electric_field_from_weighted_winds(
        SigmaP=4.0,
        SigmaH=3.0,
        u_p_theta=wind[0],
        u_p_phi=wind[1],
        u_h_theta=wind[0],
        u_h_phi=wind[1],
        magnetic_field=magnetic_field,
        magnetic_unit_vector=magnetic_unit_vector,
        etaP=etaP,
        etaH=etaH,
    )

    assert E_r.shape == E_theta.shape == E_phi.shape == sample_shape
    np.testing.assert_allclose(
        E_r, wind[1] * magnetic_field[1] - wind[0] * magnetic_field[2], rtol=1e-13
    )
    np.testing.assert_allclose(E_theta, -wind[1] * magnetic_field[0], rtol=1e-13)
    np.testing.assert_allclose(E_phi, wind[0] * magnetic_field[0], rtol=1e-13)


@pytest.mark.parametrize("algorithm", LeastSquaresSolver.VALID_SOLVERS)
def test_Q_eff_coefficient_solve_recovers_exact_response(algorithm):
    """Recover an exactly representable Q_eff response."""
    matrix = np.array([[2.0, 1.0], [-1.0, 3.0], [4.0, -2.0]])
    expected = np.array([1.5, -0.5])
    operator = as_linear_map(matrix)

    coefficients = solve_Q_eff_coefficients(
        operator, matrix @ expected, solver=LeastSquaresSolver(algorithm)
    )

    np.testing.assert_allclose(coefficients, expected)


@pytest.mark.parametrize("algorithm", LeastSquaresSolver.VALID_SOLVERS)
def test_Q_eff_regularization_weights_the_squared_coefficient_norm(algorithm):
    """reg_lambda weights ||Q_eff||² in the fitted objective."""
    matrix = np.array([[2.0, 1.0], [-1.0, 3.0], [4.0, -2.0]])
    rhs = np.array([1.0, -0.5, 2.0])
    reg_lambda = 0.25

    coefficients = solve_Q_eff_coefficients(
        as_linear_map(matrix), rhs, reg_lambda=reg_lambda, solver=LeastSquaresSolver(algorithm)
    )
    expected = np.linalg.solve(
        matrix.T @ matrix + reg_lambda * np.eye(matrix.shape[1]), matrix.T @ rhs
    )

    np.testing.assert_allclose(coefficients, expected)


@pytest.mark.parametrize("rhs_shape", [(4,), (2, 4)])
@pytest.mark.parametrize("matrix_kind", ["tall", "wide", "rank_deficient"])
def test_Q_eff_regularized_solver_handles_rhs_blocks(rhs_shape, matrix_kind):
    """The absolute penalty preserves the solution and RHS axes."""
    xp = get_array_module()
    matrix = np.array([[2.0, 1.0], [-1.0, 3.0], [4.0, -2.0]])
    if matrix_kind == "wide":
        matrix = matrix.T
    elif matrix_kind == "rank_deficient":
        matrix[:, 1] = 2 * matrix[:, 0]
    data_size, coefficient_size = matrix.shape
    rhs = (
        np.arange(data_size * int(np.prod(rhs_shape)), dtype=float).reshape(data_size, -1) / 4
        - 0.5
    )
    reg_lambda = 0.25
    solve = build_Q_eff_coefficient_solver(as_linear_map(matrix), reg_lambda=reg_lambda)
    expected = np.linalg.solve(
        matrix.T @ matrix + reg_lambda * np.eye(matrix.shape[1]), matrix.T @ rhs
    )

    # One prepared solver accepts both coefficient fields and blocks.
    single = solve(xp.asarray(rhs[:, 0]))
    block = solve(xp.asarray(rhs.reshape((data_size,) + rhs_shape)))

    assert isinstance(single, xp.ndarray)
    assert isinstance(block, xp.ndarray)
    assert block.shape == (coefficient_size,) + rhs_shape
    np.testing.assert_allclose(single, expected[:, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(block, expected.reshape(block.shape), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("reg_lambda", [0.0, 0.25])
@pytest.mark.parametrize("algorithm", ["lsmr", "cgls"])
def test_Q_eff_solver_reuses_a_matrix_free_operator(monkeypatch, reg_lambda, algorithm):
    """Iterative fits retain structure, including the penalty."""
    matrix = np.array([[2.0, 1.0], [-1.0, 3.0], [4.0, -2.0]])

    def fail_dense(_xp):
        raise AssertionError("Q_eff fitting must remain matrix-free")

    operator = LinearMap(
        shape=matrix.shape,
        dtype=matrix.dtype,
        matvec=lambda values: matrix @ values,
        rmatvec=lambda values: matrix.T @ values,
        matmat=lambda values: matrix @ values,
        rmatmat=lambda values: matrix.T @ values,
        dense_array=fail_dense,
    )
    original_solve = LeastSquaresSolver.solve

    def solve_without_materialization(self, problem, rhs, **kwargs):
        assert problem.data_operators[0] is operator
        if reg_lambda:
            assert problem.regularization_operators[0].is_diagonal
        return original_solve(self, problem, rhs, **kwargs)

    monkeypatch.setattr(LeastSquaresSolver, "solve", solve_without_materialization)
    solve = build_Q_eff_coefficient_solver(
        operator, solver=LeastSquaresSolver(algorithm), reg_lambda=reg_lambda
    )

    for coefficients in (np.array([1.5, -0.5]), np.array([-0.25, 2.0])):
        rhs = matrix @ coefficients
        expected = np.linalg.solve(
            matrix.T @ matrix + reg_lambda * np.eye(matrix.shape[1]), matrix.T @ rhs
        )
        np.testing.assert_allclose(solve(rhs), expected)


@pytest.mark.parametrize("reg_lambda", [0.0, 0.25])
@pytest.mark.parametrize("algorithm", LeastSquaresSolver.VALID_SOLVERS)
def test_Q_eff_fit_preserves_exact_gauge_and_absolute_penalty_meaning(reg_lambda, algorithm):
    """A gauge or coefficient penalty fixes the unobservable offset."""
    from scipy.linalg import null_space

    matrix = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    gauge = np.array([[0.2, 0.3, 0.5]])
    rhs = np.array([2.0, -0.5])
    if reg_lambda:
        expected = np.linalg.solve(matrix.T @ matrix + reg_lambda * np.eye(3), matrix.T @ rhs)
    else:
        Z = null_space(gauge)
        expected = Z @ np.linalg.lstsq(matrix @ Z, rhs, rcond=None)[0]
    solve = build_Q_eff_coefficient_solver(
        as_linear_map(matrix),
        reg_lambda=reg_lambda,
        gauge_constraints=gauge,
        solver=LeastSquaresSolver(algorithm, tolerance=1e-12),
    )
    np.testing.assert_allclose(solve(rhs), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.requires_jax
@pytest.mark.parametrize("backend", ["numpy"], ids=["backend=numpy"])
@pytest.mark.parametrize("data_source", ["fallback"], ids=["data=fallback"])
def test_closure_math_preserves_explicit_jax_arrays(backend, data_source):
    """Keep explicit JAX data out of NumPy during closure algebra."""
    import jax.numpy as jnp

    previous_backend = get_backend()
    try:
        set_backend("numpy")
        pedersen = jnp.asarray([2.0, 3.0])
        hall = jnp.asarray([1.0, 4.0])
        log_magnitude, log_ratio = conductance_to_log_coordinates(pedersen, hall)
        etaP, etaH = conductance_to_resistance(pedersen, hall)

        wind = jnp.asarray([[2.0, -1.0], [3.0, 4.0]])
        wind_to_E = jnp.asarray([[[0.0, 0.0], [2.0, 3.0]], [[-2.0, -3.0], [0.0, 0.0]]])
        resistance = jnp.asarray([[[4.0, 5.0], [1.0, -2.0]], [[-1.0, 2.0], [3.0, 4.0]]])
        Q_eff = Q_eff_on_grid_from_wind(wind, wind_to_E, resistance)

        matrix = jnp.asarray([[2.0, 1.0], [-1.0, 3.0], [4.0, -2.0]])
        expected = jnp.asarray([1.5, -0.5])
        coefficients = solve_Q_eff_coefficients(
            as_linear_map(np.asarray(matrix)), matrix @ expected
        )
        regularized_coefficients = solve_Q_eff_coefficients(
            as_linear_map(np.asarray(matrix)), matrix @ expected, reg_lambda=0.25
        )
    finally:
        set_backend(previous_backend)

    for values in (
        log_magnitude,
        log_ratio,
        etaP,
        etaH,
        Q_eff,
        coefficients,
        regularized_coefficients,
    ):
        assert "jax" in type(values).__module__
    np.testing.assert_allclose(np.asarray(coefficients), np.asarray(expected), rtol=1e-6)
    matrix_np = np.asarray(matrix)
    regularized_expected = np.linalg.solve(
        matrix_np.T @ matrix_np + 0.25 * np.eye(matrix_np.shape[1]),
        matrix_np.T @ (matrix_np @ np.asarray(expected)),
    )
    np.testing.assert_allclose(regularized_coefficients, regularized_expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"reg_lambda": -1.0}, ValueError, "reg_lambda"),
        ({"reg_lambda": np.nan}, ValueError, "reg_lambda"),
    ],
)
def test_Q_eff_coefficient_solve_rejects_invalid_controls(kwargs, error, message):
    """Invalid solver controls must not silently change behavior."""
    operator = as_linear_map(np.eye(2))

    with pytest.raises(error, match=message):
        solve_Q_eff_coefficients(operator, np.ones(2), **kwargs)
