"""Tests for electrodynamic response construction and application."""

from types import SimpleNamespace

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M
from kompe.math import (
    JAX_AVAILABLE,
    LeastSquaresSolver,
    LinearMap,
    as_linear_map,
    get_array_module,
    get_backend,
    set_backend,
)

from pynamit.simulation.electrodynamics.ionospheric_closure import (
    resistance_from_log_conductance_coordinates,
)
from pynamit.simulation.geometry import SimulationGeometry
from pynamit.simulation.response import ElectrodynamicResponse
from pynamit.simulation.simulation import Simulation


@pytest.mark.parametrize("horizontal", ["SH", "CS"])
@pytest.mark.parametrize("coupling", [False, True])
@pytest.mark.parametrize("wind", ["u", "Q_eff", "E_neutral_wind"])
def test_forcing_batches_broadcast_and_match_independent_closures(horizontal, coupling, wind):
    """Two scientific component axes are not mistaken for batch axes."""
    simulation = Simulation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        RM=2 * EARTH_RADIUS_M,
        main_field_kind="dipole",
        horizontal_basis_kind=horizontal,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=coupling,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    response = simulation.response
    xp = get_array_module()
    n = simulation.geometry.horizontal_basis.coefficient_count
    wind_values = (
        xp.arange(2 * n, dtype=float).reshape(2, n, 1, 1)
        * xp.array([1.0, 2.0, 3.0])[None, None, None, :]
        * 1e-5
    )
    current = xp.linspace(-1e-9, 1e-9, n)[:, None, None] * xp.array([1.0, 2.0])[None, :, None]
    magnetic = xp.linspace(-1e-9, 1e-9, simulation.geometry.poloidal_basis.coefficient_count)
    magnetic = magnetic[:, None] * xp.array([1.0, 2.0, 3.0])[None, :]
    radial = {}
    if wind == "E_neutral_wind":
        radial["E_neutral_wind_r"] = xp.linspace(
            -1e-5, 1e-5, simulation.geometry.radial_electric_field_basis.coefficient_count
        )
    E, jr = response.solve_noninductive_response(
        **{wind: wind_values}, **radial, boundary_jr=current, boundary_Br=magnetic
    )
    assert E.shape == (2, n, 2, 3) and jr.shape == (n, 2, 3)
    for i in range(2):
        for j in range(3):
            expected = response.solve_noninductive_response(
                **{wind: wind_values[..., 0, j]},
                **radial,
                boundary_jr=current[..., i, 0],
                boundary_Br=magnetic[..., j],
            )
            for actual, scalar in zip((E[..., i, j], jr[..., i, j]), expected, strict=True):
                # BLAS batches can cancel differently near zero.
                # Scale absolute error by the field, not a fixed
                # tolerance shared by E and jr.
                scale = np.max(np.abs(np.asarray(scalar)))
                np.testing.assert_allclose(actual, scalar, rtol=1e-9, atol=1e-12 * scale)


@pytest.mark.parametrize("horizontal", ["SH", "CS"])
def test_response_owns_single_conductance_fields(backend, horizontal):
    """Closure arrays are fixed single fields, not time histories."""
    simulation = Simulation(
        Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind=horizontal, enable_pfac_coupling=False
    )
    space = simulation.results.schema.input_field_spaces["conductance"]
    values = {
        "log_conductance_magnitude": np.ones((space.size, 1)),
        "log_hall_to_pedersen_ratio": np.zeros(space.shape),
    }
    response = ElectrodynamicResponse(
        simulation.geometry, simulation.config, conductance_space=space, conductance_values=values
    )
    for name, original in values.items():
        stored = getattr(response, name)
        assert stored.shape == space.shape
        np.testing.assert_array_equal(stored, original.reshape(space.shape))
        expected = np.asarray(stored).copy()
        original[:] = 42.0
        np.testing.assert_array_equal(stored, expected)
        if isinstance(stored, np.ndarray):
            assert not stored.flags.writeable

    values["log_conductance_magnitude"] = np.ones((space.size, 2))
    with pytest.raises(ValueError, match="one field"):
        ElectrodynamicResponse(
            simulation.geometry,
            simulation.config,
            conductance_space=space,
            conductance_values=values,
        )


@pytest.mark.parametrize("horizontal", ["SH", "CS"])
@pytest.mark.parametrize("solver", LeastSquaresSolver.VALID_SOLVERS)
def test_induced_outputs_reuse_the_compact_feedback_fit(backend, horizontal, solver, monkeypatch):
    """Evolution and batched outputs share one fixed closure map."""
    simulation = Simulation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        main_field_kind="dipole",
        horizontal_basis_kind=horizontal,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        least_squares_solver=solver,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=5 + np.cos(np.deg2rad(grid.theta)),
        hall=3 + np.sin(np.deg2rad(grid.theta)),
        grid=grid,
    )
    response = simulation.response
    geometry = simulation.geometry
    xp = get_array_module()
    Br = xp.linspace(-1e-9, 2e-9, geometry.poloidal_basis.coefficient_count)
    expected_E, expected_jr = response._solve_electric_closure(
        response.induced_Br_to_E_coeffs_operator(Br),
        None,
        response._electric_constraint_operator("induced_poloidal_potential")(
            geometry.induced_Br_to_poloidal_potential_operator(Br)
        ),
    )
    original = response._toroidal_potential_response_solver
    calls = []

    def solve(rhs):
        calls.append(rhs[1].shape[-1])
        return original(rhs)

    monkeypatch.setattr(response, "_toroidal_potential_response_solver", solve)
    feedback = response.induced_poloidal_potential_feedback_operator
    assert calls == [geometry.poloidal_basis.coefficient_count]
    E, jr = response.solve_induced_response(Br)
    np.testing.assert_allclose(E, expected_E, rtol=1e-7, atol=1e-11)
    np.testing.assert_allclose(jr, expected_jr, rtol=1e-7, atol=1e-18)
    batched_E, batched_jr = response.solve_induced_response(xp.stack([Br, 2 * Br], axis=-1))
    np.testing.assert_allclose(batched_E[..., 1], 2 * E, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(batched_jr[..., 1], 2 * jr, rtol=1e-12, atol=1e-20)
    actual_W = geometry.surface_to_poloidal_operator(
        geometry.helmholtz_divergence_free_potential_operator(E)
    )
    potential = geometry.induced_Br_to_poloidal_potential_operator(Br)
    np.testing.assert_allclose(feedback(potential), actual_W, rtol=1e-11, atol=1e-12)
    assert calls == [geometry.poloidal_basis.coefficient_count]


@pytest.mark.parametrize("solver_name", LeastSquaresSolver.VALID_SOLVERS)
@pytest.mark.parametrize("reg_lambda", [0.0, 0.03])
def test_toroidal_potential_solvers_match_the_direct_physical_solution(
    tmp_path, backend, solver_name, reg_lambda
):
    """Every solver recovers the same constrained boundary current."""
    simulation = Simulation(
        simulation_directory=tmp_path / solver_name,
        Nmax=2,
        Mmax=1,
        Ncs=4,
        main_field_kind="radial",
        horizontal_basis_kind="CS",
        enable_pfac_coupling=False,
        least_squares_solver=solver_name,
        least_squares_preconditioner="jacobi" if solver_name in {"lsmr", "cgls"} else None,
        toroidal_potential_regularization_lambda=reg_lambda,
        artifact_storage="netcdf",
    )
    response = simulation.response
    geometry = simulation.geometry
    boundary_jr = geometry.horizontal_basis.project_scalar_mean_free(
        np.linspace(-1.0, 1.0, geometry.horizontal_basis.coefficient_count)
    )

    problem = response._toroidal_potential_problem
    assert problem.solution_shape == (geometry.horizontal_basis.coefficient_count,)
    rhs_entries = [None] * len(problem.data_operators)
    rhs_entries[0] = geometry.radial_current_constraint_operator.matvec(boundary_jr)
    rhs, _, _ = problem.assemble_rhs_block(rhs_entries)
    system = problem.system_operator.to_matrix(backend="numpy")
    from scipy.linalg import null_space

    Z = null_space(problem.constraints)
    expected_potential = Z @ np.linalg.lstsq(system @ Z, np.asarray(rhs), rcond=None)[0]

    potential = response._toroidal_potential_response_solver(rhs_entries)
    expected_boundary_jr = geometry.toroidal_potential_to_boundary_jr_operator.matvec(
        expected_potential
    )
    solved_boundary_jr = geometry.toroidal_potential_to_boundary_jr_operator.matvec(potential)

    assert response._toroidal_potential_solver.method == solver_name
    np.testing.assert_allclose(
        np.asarray(potential).reshape(-1), expected_potential.reshape(-1), rtol=1e-8, atol=1e-11
    )
    np.testing.assert_allclose(geometry.horizontal_basis.scalar_mean(potential), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(solved_boundary_jr), np.asarray(expected_boundary_jr), rtol=1e-8, atol=1e-11
    )


@pytest.mark.parametrize("horizontal_basis_kind", ["SH", "CS"])
def test_response_prepares_one_canonical_operator(
    tmp_path, monkeypatch, backend, horizontal_basis_kind
):
    """Compile compact maps once; keep CS maps structured."""
    simulation = Simulation(
        simulation_directory=tmp_path,
        Nmax=2,
        Mmax=1,
        Ncs=4,
        main_field_kind="radial",
        enable_pfac_coupling=False,
        horizontal_basis_kind=horizontal_basis_kind,
        artifact_storage="netcdf",
    )
    space = simulation.results.schema.input_field_spaces["conductance"]
    simulation.inputs.set_coefficients(
        "conductance",
        {
            "log_conductance_magnitude": np.zeros(space.shape),
            "log_hall_to_pedersen_ratio": np.zeros(space.shape),
        },
        time=0.0,
    )
    response = simulation.response_at_time(0.0)
    materialized = []
    original_to_matrix = LinearMap.to_matrix

    def to_matrix(operator, **kwargs):
        materialized.append(operator)
        return original_to_matrix(operator, **kwargs)

    monkeypatch.setattr(LinearMap, "to_matrix", to_matrix)
    induced = response.induced_Br_to_E_coeffs_operator
    toroidal = response.toroidal_potential_to_E_coeffs_operator
    xp = get_array_module()
    induced(xp.ones(induced.input_shape))
    toroidal(xp.ones(toroidal.input_shape))

    assert response.induced_Br_to_E_coeffs_operator is induced
    assert response.toroidal_potential_to_E_coeffs_operator is toroidal
    assert sum(operator is induced for operator in materialized) == 1
    assert sum(operator is toroidal for operator in materialized) == (
        horizontal_basis_kind == "SH"
    )
    assert bool(toroidal._dense_cache) == (horizontal_basis_kind == "SH")


def test_response_caches_absent_optional_operators_and_preconditioners(monkeypatch):
    """None is a reusable result, not a second readiness flag."""
    response = Simulation(Nmax=2, Mmax=1, Ncs=4, enable_pfac_coupling=False).response
    calls = []

    def no_boundary_field(transform=None):
        calls.append("boundary")
        return None

    def no_preconditioner(*, problem):
        calls.append("preconditioner")
        return None

    monkeypatch.setattr(response.geometry, "boundary_Br_to_gridded_JS_operator", no_boundary_field)
    response._toroidal_potential_solver = SimpleNamespace(
        method="lsmr", build_preconditioner=no_preconditioner
    )
    response._toroidal_potential_problem = object()
    for _ in range(2):
        assert response.boundary_Br_to_E_coeffs_operator is None
        assert response._toroidal_potential_preconditioner is None
    assert calls == ["boundary", "preconditioner"]


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed.")
def test_u_coeffs_to_E_coeffs_is_linear_map_on_jax():
    """Wind-to-E is exposed as a shaped LinearMap."""
    import jax.numpy as jnp

    previous_backend = get_backend()
    n = 3
    helmholtz_analysis = np.arange(2 * n * 2 * 4, dtype=float).reshape(2, n, 2, 4) / 10.0
    bu = np.arange(2 * 2 * 4, dtype=float).reshape(2, 2, 4) / 20.0
    helmholtz_synthesis = np.arange(2 * 4 * 2 * n, dtype=float).reshape(2, 4, 2, n) / 30.0
    coeffs = np.arange(2 * n, dtype=float).reshape(2, n) / 40.0

    u_to_uxB_grid = np.einsum("pqg,qgrs->pgrs", bu, helmholtz_synthesis, optimize=True)
    expected = np.tensordot(helmholtz_analysis, u_to_uxB_grid, axes=([2, 3], [0, 1]))
    expected = np.tensordot(expected, coeffs, axes=([2, 3], [0, 1]))

    geometry = object.__new__(SimulationGeometry)
    geometry.__dict__.update(
        horizontal_basis=SimpleNamespace(
            coefficient_count=n, project_scalar_mean_free=lambda coeffs: coeffs
        ),
        wind_motional_E_tensor=jnp.asarray(bu),
        horizontal_transform=SimpleNamespace(
            helmholtz_analysis_operator=as_linear_map(
                jnp.asarray(helmholtz_analysis), input_shape=(2, 4), output_shape=(2, n)
            ),
            helmholtz_synthesis_operator=as_linear_map(
                jnp.asarray(helmholtz_synthesis), input_shape=(2, n), output_shape=(2, 4)
            ),
        ),
    )

    try:
        set_backend("jax")
        operator = geometry.u_coeffs_to_E_coeffs_operator
        result = operator(jnp.asarray(coeffs))
    finally:
        set_backend(previous_backend)

    assert isinstance(operator, LinearMap)
    assert operator.output_shape == (2, n)
    assert operator.input_shape == (2, n)
    assert "jax" in type(result).__module__
    np.testing.assert_allclose(np.asarray(result), expected)


def test_Q_eff_coeffs_to_E_coeffs_uses_resistance_tensor_operator():
    """Evaluate full Ohm's law, then project only horizontal E."""
    simulation = Simulation(Nmax=3, Mmax=2, Ncs=4, enable_pfac_coupling=False)
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    response, geometry = simulation.response, simulation.geometry
    transform = geometry.horizontal_transform
    xp = get_array_module()
    coefficients = xp.asarray(
        np.random.default_rng(7).normal(size=(2, geometry.horizontal_basis.coefficient_count))
    )
    current = np.asarray(transform.synthesize_helmholtz(coefficients))
    current = np.vstack((np.zeros(grid.size), current))
    b = np.asarray(geometry.main_field.unit_vector(grid, geometry.RI))
    expected_field = 5 / 34 * (current - b * np.sum(b * current, axis=0))
    expected_field += 3 / 34 * np.cross(current.T, b.T).T
    pointwise = response._pointwise_E_operator("Q_eff", transform)
    np.testing.assert_allclose(pointwise(coefficients), expected_field, atol=1e-14)
    operator = response.Q_eff_to_E_coeffs_operator
    expected = geometry.helmholtz_analysis_operator(xp.asarray(expected_field[1:]))
    np.testing.assert_allclose(operator(coefficients), expected, atol=1e-14)
    assert response._pointwise_E_operator("Q_eff", transform) is pointwise


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed.")
def test_induction_matrix_assembly_stays_on_jax():
    """The actual JAX feedback agrees with the NumPy construction."""
    previous_backend = get_backend()
    matrices = []
    try:
        for backend in ("numpy", "jax"):
            set_backend(backend)
            simulation = Simulation(
                Nmax=2,
                Mmax=1,
                Ncs=4,
                enable_pfac_coupling=False,
                enable_interhemispheric_coupling=True,
            )
            grid = simulation.model_grid
            simulation.inputs.set_conductance(
                pedersen=5 + np.cos(np.deg2rad(grid.theta)),
                hall=3 + np.sin(np.deg2rad(grid.theta)),
                grid=grid,
            )
            matrices.append(
                simulation.response.induced_poloidal_potential_feedback_operator.to_matrix()
            )
    finally:
        set_backend(previous_backend)
    assert "jax" in type(matrices[1]).__module__
    # Zero entries retain solve roundoff at the full matrix scale.
    difference = np.asarray(matrices[1]) - matrices[0]
    assert np.linalg.norm(difference) < 1e-12 * np.linalg.norm(matrices[0])


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed.")
def test_equilibrium_operator_preserves_jax_matrix():
    """Equilibrium map should use LinearMap without forcing NumPy."""
    import jax.numpy as jnp

    previous_backend = get_backend()
    matrix = np.array([[1.0, 2.0], [3.0, 5.0]])
    coeffs = np.array([7.0, 11.0])

    response = object.__new__(ElectrodynamicResponse)
    response.geometry = SimpleNamespace(
        poloidal_basis=SimpleNamespace(coefficient_count=2),
        surface_to_poloidal_operator=as_linear_map(jnp.eye(2)),
    )
    response.induced_poloidal_potential_feedback_operator = as_linear_map(-jnp.linalg.inv(matrix))

    try:
        set_backend("jax")
        result = response.noninductive_W_to_equilibrium_induced_poloidal_potential_operator.matvec(
            jnp.asarray(coeffs)
        )
    finally:
        set_backend(previous_backend)

    assert "jax" in type(result).__module__
    np.testing.assert_allclose(np.asarray(result), matrix @ coeffs)


def test_equilibrium_operator_keeps_cross_space_bridge_structured():
    """Ordinary equilibrium application avoids a dense surface map."""
    surface_matrix = np.arange(10, dtype=float).reshape(2, 5) / 10.0
    feedback_matrix = np.array([[2.0, 0.25], [-0.5, 1.5]])

    def apply_surface(values):
        xp = get_array_module(values)
        return xp.asarray(surface_matrix) @ xp.asarray(values)

    def apply_surface_adjoint(values):
        xp = get_array_module(values)
        return xp.asarray(surface_matrix.T) @ xp.asarray(values)

    surface_operator = LinearMap(
        shape=surface_matrix.shape,
        dtype=surface_matrix.dtype,
        matvec=apply_surface,
        rmatvec=apply_surface_adjoint,
        matmat=apply_surface,
        rmatmat=apply_surface_adjoint,
        input_shape=(5,),
        output_shape=(2,),
    )
    response = object.__new__(ElectrodynamicResponse)
    response.geometry = SimpleNamespace(
        poloidal_basis=SimpleNamespace(coefficient_count=2),
        surface_to_poloidal_operator=surface_operator,
    )
    response.induced_poloidal_potential_feedback_operator = as_linear_map(feedback_matrix)

    probe = np.linspace(-1.0, 1.0, 5)
    operator = response.noninductive_W_to_equilibrium_induced_poloidal_potential_operator
    actual = operator.matvec(probe)
    expected = -np.linalg.pinv(feedback_matrix, rtol=1e-15) @ surface_matrix @ probe

    assert np not in surface_operator._dense_cache
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)

    explicit = (
        response.noninductive_W_to_equilibrium_induced_poloidal_potential_operator.to_matrix()
    )
    expected_matrix = -np.linalg.pinv(feedback_matrix, rtol=1e-15) @ surface_matrix
    np.testing.assert_allclose(explicit, expected_matrix, rtol=1e-13, atol=1e-13)


def test_toroidal_potential_runtime_solve_uses_one_physical_rhs(monkeypatch):
    """Combine full-E and cap-current RHS before one closure solve."""
    simulation = Simulation(
        Nmax=2, Mmax=1, Ncs=4, enable_pfac_coupling=False, enable_interhemispheric_coupling=True
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    response, geometry = simulation.response, simulation.geometry
    xp = get_array_module()
    n = geometry.horizontal_basis.coefficient_count
    wind = xp.ones((2, n))
    current = xp.linspace(-1e-8, 1e-8, n)
    captured = []
    original = response._toroidal_potential_response_solver

    def solve(rhs):
        captured.append(rhs)
        return original(rhs)

    monkeypatch.setattr(response, "_toroidal_potential_response_solver", solve)
    response.solve_noninductive_response(u=wind, boundary_jr=current)
    assert len(captured) == 1
    np.testing.assert_allclose(
        captured[0][0], geometry.prescribed_radial_current_operator(current)
    )
    residual = response._electric_constraint_operator("u")(wind)
    np.testing.assert_allclose(
        captured[0][1], -simulation.config.interhemispheric_electric_field_weight * residual
    )
    assert (
        captured[0][1].shape
        == geometry.interhemispheric_electric_field_residual_maps[0].output_shape
    )


def test_induced_poloidal_potential_E_response_solves_only_poloidal_source_columns(monkeypatch):
    """Interhemispheric feedback omits unrelated surface-E columns."""
    simulation = Simulation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        horizontal_basis_kind="CS",
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    response = simulation.response
    original = response._toroidal_potential_response_solver
    captured = []

    def solve(rhs):
        captured.append(rhs)
        return original(rhs)

    monkeypatch.setattr(response, "_toroidal_potential_response_solver", solve)
    operator = response.induced_poloidal_potential_to_W_operator
    n_poloidal = simulation.geometry.poloidal_basis.coefficient_count
    assert len(captured) == 1 and captured[0][0] is None
    assert captured[0][1].shape[-1] == n_poloidal
    constraint = response._electric_constraint_operator("induced_poloidal_potential")
    np.testing.assert_allclose(
        captured[0][1],
        -simulation.config.interhemispheric_electric_field_weight * constraint.to_array(),
    )
    assert operator.input_shape == (n_poloidal,)
    assert operator is response.induced_poloidal_potential_to_W_operator


def test_toroidal_potential_problem_uses_radial_current_constraint_operator_directly():
    """The radial-current constraint should retain its LinearMap."""
    n = 3
    radial_current_constraint = np.arange(n * n, dtype=float).reshape(n, n) / 10.0
    toroidal_potential_to_boundary_jr = np.diag(np.array([2.0, 3.0, 5.0]))

    class GeometryStub:
        horizontal_basis = SimpleNamespace(coefficient_count=n, omits_constant_mode=lambda: True)
        radial_current_constraint_operator = as_linear_map(
            radial_current_constraint, input_shape=(n,), output_shape=(n,)
        )
        toroidal_potential_to_boundary_jr_operator = as_linear_map(
            toroidal_potential_to_boundary_jr
        )

        @property
        def radial_current_constraint_matrix(self):
            raise AssertionError("toroidal_potential problem should use the LinearMap operator")

    response = object.__new__(ElectrodynamicResponse)
    response.geometry = GeometryStub()
    response._interhemispheric_electric_field_constraint = None
    response.config = SimpleNamespace(
        enable_interhemispheric_coupling=False, toroidal_potential_regularization_lambda=0.0
    )

    problem = response._toroidal_potential_problem

    np.testing.assert_allclose(
        problem.system_operator.to_matrix(backend="numpy"),
        radial_current_constraint @ toroidal_potential_to_boundary_jr,
    )


def test_interhemispheric_constraint_uses_pointwise_fields_before_projection(monkeypatch):
    """Model-grid projection cannot change the E constraint."""
    simulation = Simulation(
        Nmax=2, Mmax=1, Ncs=4, enable_pfac_coupling=False, enable_interhemispheric_coupling=True
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    response, geometry = simulation.response, simulation.geometry

    def forbidden(_self):
        raise AssertionError("Field-line matching must not analyze horizontal E.")

    monkeypatch.setattr(SimulationGeometry, "helmholtz_analysis_operator", property(forbidden))
    constraint = response._interhemispheric_electric_field_constraint
    assert constraint._dense_cache == {}
    xp = get_array_module()
    potential = xp.linspace(-1e-8, 1e-8, geometry.horizontal_basis.coefficient_count)
    residuals = geometry.interhemispheric_electric_field_residual_maps
    fields = [
        response._pointwise_E_operator("toroidal_potential", transform)(potential)
        for transform in geometry.constraint_transforms[1:]
    ]
    np.testing.assert_allclose(
        constraint(potential), residuals[0](fields[0]) + residuals[1](fields[1]), atol=1e-18
    )


@pytest.mark.parametrize("sampling_degree", [9, 19])
def test_internal_E_projection_preserves_retained_modes_without_smoothing(sampling_degree):
    """Retain resolved W without damping when Ohm's law adds finer E."""
    from kompe import SHBasis, SphericalTransform, gauss_legendre_grid

    xp = get_array_module()
    grid = gauss_legendre_grid(sampling_degree)
    geometry = SimulationGeometry.from_bases(
        SHBasis(3, 0, mean_free=False),
        conductance_basis=SHBasis(0, 0, mean_free=False),
        model_grid=grid,
        main_field_kind="radial",
        enable_pfac_coupling=False,
        area_weighted_least_squares=True,
    )
    simulation = Simulation.from_geometry(geometry)
    simulation.inputs.set_conductance(
        pedersen=xp.full(grid.size, 5.0), hall=xp.full(grid.size, 3.0), grid=grid
    )
    fine_basis = SHBasis(7, 0)
    n = xp.asarray(fine_basis.n)
    full_coefficients = xp.stack(
        (1e-3 * (n == 2) + 2e-3 * (n == 6), -3e-3 * (n == 3) + 1e-3 * (n == 7))
    )
    pointwise_E = SphericalTransform(fine_basis, grid).synthesize_helmholtz(full_coefficients)
    # Manufacture J = SigmaP E + SigmaH b x E. No field projection
    # enters this constitutive identity; b is purely radial here.
    br = geometry.main_field.unit_vector(grid, geometry.RI)[0]
    sheet_current = xp.stack(
        (
            5 * pointwise_E[0] - 3 * br * pointwise_E[1],
            5 * pointwise_E[1] + 3 * br * pointwise_E[0],
        )
    )
    response = simulation.response
    np.testing.assert_allclose(
        response._pointwise_E_operator("sheet_current", geometry.horizontal_transform)(
            sheet_current
        )[1:],
        pointwise_E,
        atol=1e-16,
    )
    n = xp.asarray(geometry.horizontal_basis.n)
    expected = xp.stack((1e-3 * (n == 2), -3e-3 * (n == 3)))
    projection = response._project_source_E_operator("sheet_current")
    actual = projection(sheet_current)
    np.testing.assert_allclose(actual, expected, atol=1e-16)
    projection.to_array()
    np.testing.assert_allclose(projection(sheet_current), expected, atol=1e-16)
    resolved = geometry.horizontal_transform.synthesize_helmholtz(actual)
    assert float(xp.linalg.norm(resolved - pointwise_E)) > 0.01
    # The unresolved field is genuinely absent from output, but there
    # is no additional attenuation of the retained Faraday-driving W.
    rate = (
        geometry.induced_poloidal_potential_to_Br_operator(
            geometry.surface_to_poloidal_operator(actual[1])
        )
        / geometry.RI
    )
    np.testing.assert_allclose(rate, n * (n + 1) * expected[1] / geometry.RI, atol=1e-22)


def test_resistance_tensor_uses_conductance_synthesis_operator_without_matrix():
    """Avoid grid-evaluation matrices during log synthesis."""
    n_grid = 4
    n_coeffs = 3
    synthesis = np.arange(n_grid * n_coeffs, dtype=float).reshape(n_grid, n_coeffs) / 10.0
    log_magnitude = np.array([0.1, 0.2, 0.3])
    log_ratio = np.array([-0.4, 0.5, 0.6])
    bP = np.arange(2 * 2 * n_grid, dtype=float).reshape(2, 2, n_grid) / 20.0
    bH = np.arange(2 * 2 * n_grid, dtype=float).reshape(2, 2, n_grid) / 30.0
    model_grid = object()

    class ConductanceBasis:
        def coefficients_are_compatible_with(self, _basis):
            return False

        def scalar_evaluation_operator(self, grid):
            assert grid is model_grid
            return as_linear_map(synthesis, input_shape=(n_coeffs,), output_shape=(n_grid,))

        def scalar_evaluation_array(self, _grid):
            raise AssertionError("conductance synthesis should use the operator API")

    conductance_basis = ConductanceBasis()
    response = object.__new__(ElectrodynamicResponse)
    response.geometry = SimpleNamespace(
        model_grid=model_grid, pedersen_geometry_tensor=bP, hall_geometry_tensor=bH
    )
    field_space = SimpleNamespace(basis=conductance_basis)
    response._conductance_space = field_space
    response.log_conductance_magnitude = log_magnitude
    response.log_hall_to_pedersen_ratio = log_ratio

    log_coordinates_on_grid = synthesis @ np.stack([log_magnitude, log_ratio], axis=1)
    resistance_on_grid = np.stack(
        resistance_from_log_conductance_coordinates(
            log_coordinates_on_grid[:, 0], log_coordinates_on_grid[:, 1]
        ),
        axis=1,
    )
    expected = np.einsum(
        "sijk,sk->ijk", np.stack([bP, bH], axis=0), resistance_on_grid.T, optimize=True
    )

    np.testing.assert_allclose(response.resistance_tensor_on_grid, expected)


@pytest.mark.parametrize("horizontal", ["SH", "CS"])
@pytest.mark.parametrize("coupling", [False, True])
def test_model_operator_accessors_match_runtime_operator_chain(horizontal, coupling):
    """All exported source maps match the runtime closure."""
    simulation = Simulation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        RM=2 * EARTH_RADIUS_M,
        horizontal_basis_kind=horizontal,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=coupling,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=5 + np.cos(np.deg2rad(grid.theta)),
        hall=3 + np.sin(np.deg2rad(grid.theta)),
        grid=grid,
    )
    response, geometry = simulation.response, simulation.geometry
    operators = response.source_to_W_operators()
    rates = response.source_to_induced_Br_rate_operators()
    assert set(operators) == {
        "u",
        "Q_eff",
        "E_neutral_wind",
        "E_neutral_wind_r",
        "boundary_jr",
        "boundary_Br",
        "induced_Br",
    }
    xp = get_array_module()
    rng = np.random.default_rng(17)
    for source, operator in operators.items():
        values = xp.asarray(rng.normal(size=operator.input_shape)) * 1e-8
        if source == "induced_Br":
            E, _ = response.solve_induced_response(values)
        else:
            inputs = {source: values}
            if source == "E_neutral_wind":
                inputs["E_neutral_wind_r"] = xp.zeros(
                    (geometry.radial_electric_field_basis.coefficient_count,)
                )
            elif source == "E_neutral_wind_r":
                inputs["E_neutral_wind"] = xp.zeros(
                    (2, geometry.horizontal_basis.coefficient_count)
                )
            E, _ = response.solve_noninductive_response(**inputs)
        expected = E[1]
        np.testing.assert_allclose(operator(values), expected, rtol=2e-8, atol=1e-13)
        materialized = operator.to_matrix()
        np.testing.assert_allclose(materialized @ values.ravel(), expected, rtol=2e-8, atol=1e-13)
        expected_rate = (
            geometry.induced_poloidal_potential_faraday_rate_scale
            * geometry.induced_poloidal_potential_to_Br_operator(
                geometry.surface_to_poloidal_operator(expected)
            )
        )
        np.testing.assert_allclose(rates[source](values), expected_rate, rtol=2e-8, atol=1e-19)


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed.")
def test_model_operators_materialize_on_explicit_jax_backend():
    """Materialization retains Kompe's explicit backend selection."""
    previous_backend = get_backend()
    try:
        set_backend("numpy")
        simulation = Simulation(Nmax=2, Mmax=1, Ncs=4, enable_pfac_coupling=False)
        grid = simulation.model_grid
        simulation.inputs.set_conductance(
            pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
        )
        operators = simulation.response.source_to_W_operators(include_boundary_Br=False)
        matrices = {
            name: operator.to_matrix(backend="jax") for name, operator in operators.items()
        }
    finally:
        set_backend(previous_backend)
    assert all("jax" in type(matrix).__module__ for matrix in matrices.values())
