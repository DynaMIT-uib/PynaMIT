"""A prescribed dynamic IGRF solution, not just a mapping identity."""

import numpy as np
import pytest
from kompe import SphericalGrid, gauss_legendre_grid
from kompe.math import as_linear_map, backend_context, get_array_module, get_backend
from scipy.linalg import eigvalsh
from scripts.tools.check_igrf_evolution import (
    INNER_RADIUS_M,
    OUTER_RADIUS_M,
    REFERENCE_RADIUS_M,
    advance_history,
    boundary_assembly,
    cartesian_equations,
    current_reconstruction,
    grazing_quadrature,
    load_quadrature_check,
    magnetic_norm,
    manufactured_history,
    mapped_rotation,
    rotation_benchmark,
    spherical_frame,
    volume_energy,
)

from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


@pytest.fixture(scope="module")
def igrf_benchmark():
    """Prepare provider geometry once at an explicit CPU boundary."""
    with backend_context("numpy"):
        benchmark = rotation_benchmark()
        assembly = boundary_assembly(benchmark, gauss_legendre_grid(16))
    return benchmark, assembly


def test_boundary_work_recovers_all_rates_without_spurious_fac(igrf_benchmark):
    """Compile the actual physical work solve on NumPy and JAX."""
    xp = get_array_module()
    benchmark, assembly = igrf_benchmark
    H = benchmark["energy_metric"]
    K, G = assembly["K"], assembly["G"]
    A, sheet_rate, upper_rate = magnetic_energy_evolution_operators(
        xp.asarray(H),
        as_linear_map(xp.asarray(K)),
        assembly["R"],
        xp.asarray(INNER_RADIUS_M**2 * assembly["grid"].area_weights),
        boundary_magnetic_load=as_linear_map(xp.asarray(G)),
        boundary_impedance=assembly["Z"],
        boundary_area_weights=xp.asarray(OUTER_RADIUS_M**2 * assembly["grid"].area_weights),
    )
    rate_scale = magnetic_norm(manufactured_history(0)[1], H)

    def solve(state, sheet, upper):
        return A(state) + sheet_rate(sheet) + upper_rate(upper)

    if get_backend() == "jax":
        from jax import jit

        solve = jit(solve)
    for time in (-1, 0, 1.2, 2.4, 3.6, 4.8):
        state, expected = manufactured_history(time)
        # Manufactured drives never depend on the solved rate.
        with backend_context("numpy"):
            sheet, upper = assembly["forcing"](state, expected)
        computed = solve(xp.asarray(state), xp.asarray(sheet), xp.asarray(upper))
        assert magnetic_norm(computed - expected, H) / rate_scale < 1e-11
        assert abs(float(computed[3])) < 1e-17
        if time == 1.2:
            omitted = A(xp.asarray(state)) + sheet_rate(xp.asarray(sheet))
            assert magnetic_norm(omitted - expected, H) / rate_scale > 0.01

    # Passivity of this exactly aligned finite space is separate from
    # recovering a manufactured rate or proving a complete space.
    matrix = np.asarray(A.to_matrix())
    assert eigvalsh(matrix.T @ H + H @ matrix, H)[-1] < 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_volume_and_both_boundary_faraday_are_independent(igrf_benchmark):
    """Cartesian curls do not reuse the ODE or its surface equations."""
    benchmark, _ = igrf_benchmark
    errors = []
    for step in (3e-3, 1.5e-3, 7.5e-4):
        terms = cartesian_equations(benchmark, step)
        rate = terms["magnetic_modes_T"][..., :3]
        residual = rate + terms["curl_electric_T"]
        errors.append(np.linalg.norm(residual) / np.linalg.norm(rate))
        expected_curl = np.zeros_like(terms["magnetic_modes_T"])
        expected_curl[..., 3] = terms["expected_current_curl_T_per_m"]
        scale = np.linalg.norm(expected_curl)
        assert np.linalg.norm(terms["curl_magnetic_T_per_m"] - expected_curl) / scale < 2e-7
        assert np.linalg.norm(terms["divergence_magnetic_T_per_m"]) / scale < 2e-7
        np.testing.assert_allclose(terms["electric_dot_background"], 0, atol=1e-17)
    assert errors[-1] < 1e-9
    assert errors[-1] < 0.03 * errors[0]
    # A deliberately wrong magnetic rate is detected at ALL three
    # radii, not only in the averaged boundary-work equation.
    for actual, curl in zip(
        rate.reshape(3, -1, 3, 3), terms["curl_electric_T"].reshape(3, -1, 3, 3), strict=True
    ):
        np.testing.assert_allclose(
            np.linalg.norm(0.7 * actual + curl) / np.linalg.norm(actual), 0.3, rtol=1e-8
        )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_reconstruction_and_independent_energy(igrf_benchmark):
    """Check both normal traces, off-grid B and energy cross terms."""
    benchmark, _ = igrf_benchmark
    grid = SphericalGrid(theta=[21, 55, 89, 121, 159], phi=[31, 81, 168, 235, 317])
    for radius in (INNER_RADIUS_M, 0.5 * (INNER_RADIUS_M + OUTER_RADIUS_M), OUTER_RADIUS_M):
        np.testing.assert_allclose(
            benchmark["field"](grid, radius),
            benchmark["analytic_field"](grid, radius),
            rtol=3e-12,
            atol=3e-19,
        )
    H = benchmark["energy_metric"]
    scale = np.sqrt(np.diag(H))
    errors = []
    for order in (4, 8, 16):
        error = (volume_energy(benchmark, 16, order) - H) / (scale[:, None] * scale)
        errors.append(np.max(np.abs(error)))
    assert errors[1] < 1e-4 * errors[0]
    assert errors[2] < 1e-12
    assert np.linalg.eigvalsh(H)[0] > 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_radial_current_field_converges_for_all_igrf_degrees(igrf_benchmark):
    """Check radial interpolation beyond its exact dipole limit."""
    results = [current_reconstruction(igrf_benchmark[0], cells) for cells in (4, 8, 16, 32)]
    for key, tolerance in (("relative_field_error", 1e-8), ("relative_current_error", 1e-6)):
        errors = [result[key] for result in results]
        assert np.all(np.diff(errors) < 0)
        assert errors[-1] < tolerance
        assert errors[-1] < 0.01 * errors[0]


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_exponential_history_converges_across_electric_field_steps(igrf_benchmark):
    """Retain B continuity and use each input's proper side."""
    benchmark, assembly = igrf_benchmark
    H = benchmark["energy_metric"]
    errors = []
    for step in (0.8, 0.4, 0.2):
        times, state = advance_history(assembly, step)
        exact = np.array([manufactured_history(time)[0] for time in times])
        errors.append(
            np.max(magnetic_norm(state - exact, H)) / magnetic_norm(exact[-1] - exact[0], H)
        )
        np.testing.assert_array_equal(state[0], exact[0])
        assert np.count_nonzero(times == 2.4) == 1
    np.testing.assert_allclose(np.array(errors[1:]) / errors[:-1], 0.25, rtol=0.001)
    assert errors[-1] < 1e-4
    state, right_rate = manufactured_history(2.4)
    _, left_rate = manufactured_history(1.2)
    before, before_upper = assembly["forcing"](state, left_rate)
    after, after_upper = assembly["forcing"](state, right_rate)
    assert np.linalg.norm(before - after) > 1e-3
    assert np.linalg.norm(before_upper - after_upper) > 1e-3


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("latitude,longitude", [(60, 90), (20, 0), (-20, 90), (-60, 210)])
def test_solved_igrf_rate_maps_to_both_types_of_endpoint(igrf_benchmark, latitude, longitude):
    """Use solved rates, SI ribbon units and independent endpoint E."""
    benchmark, assembly = igrf_benchmark
    A, Q, T = assembly["operators"]
    state, rate = manufactured_history(1.2)
    sheet, upper = assembly["forcing"](state, rate)
    computed = A(state) + Q(sheet) + T(upper)
    errors = []
    for step in (1e-3, 5e-4, 2.5e-4):
        mapped = mapped_rotation(benchmark, latitude, longitude, step)
        exact = mapped["exact_electric"] @ rate[:3]
        actual = mapped["mapped_electric"] @ rate[:3] + mapped["magnetic_induction"] @ computed
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
    assert errors[-1] < 5e-6
    np.testing.assert_allclose(np.array(errors[1:]) / errors[:-1], 0.25, rtol=0.025)
    wrong = mapped["mapped_electric"] @ rate[:3] - mapped["magnetic_induction"] @ computed
    assert np.linalg.norm(wrong - exact) > 1000 * np.linalg.norm(actual - exact)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_grazing_quadrature_resolves_load_without_smoothing(igrf_benchmark):
    """Refine the load independently of the manufactured drive."""
    benchmark, _ = igrf_benchmark
    grid = grazing_quadrature(benchmark, 32, 65)
    np.testing.assert_allclose(np.sum(grid.area_weights), 4 * np.pi, rtol=3e-15)
    assert np.all(np.asarray(grid.area_weights) > 0)
    normal = spherical_frame(grid)[0].T
    background = benchmark["background"](normal * OUTER_RADIUS_M / REFERENCE_RADIUS_M)[0]
    radial = np.einsum("pc,pc->p", normal, background).reshape(2, 65, 32)
    # For this snapshot, neither panel straddles another Br zero.
    assert np.all(radial[0] > 0)
    assert np.all(radial[1] < 0)
    result = load_quadrature_check(benchmark)
    assert result["passed"]
    assert result["empirical_relative_uncertainty"] < 1e-4
    assert (
        result["empirical_relative_uncertainty"]
        < 0.05 * result["unsplit_rules"][-1]["relative_difference_from_split"]
    )
