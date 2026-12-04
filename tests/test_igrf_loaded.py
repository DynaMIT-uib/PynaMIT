"""Independent contracts for the experimental loaded IGRF assembly."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context, pointwise_component_map
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply
from scipy.special import roots_legendre
from scripts.tools import check_igrf_loaded as loaded
from scripts.tools.check_igrf_currents import (
    INNER,
    OUTER,
    apex_chart,
    apex_position,
    apex_sphere_samples,
)
from scripts.tools.check_igrf_evolution import (
    MAGNETIC_SCALE_T,
    REFERENCE_RADIUS_M,
    spherical_frame,
)
from scripts.tools.check_igrf_loaded import (
    boundary_fields,
    current_moments,
    drive_amplitude,
    energy_matrix,
    magnetic_modes,
    sampled_field,
    trajectory,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot

from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


def dipole(position):
    """Return a unit dipole for analytic source integrals."""
    x = np.asarray(position)
    r = np.linalg.norm(x, axis=-1)
    return (
        3 * x * x[..., 2, None] / r[..., None] ** 5 - np.array([0, 0, 1]) / r[..., None] ** 3,
        None,
        None,
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_every_audit_trajectory_rejects_unresolved_positive_energy():
    """Positive Cholesky pivots do not establish numerical rank."""
    H = np.array([[1.0, 1.0], [1.0, 1.0 + 2 * np.finfo(float).eps]])
    original = H.copy()
    assert np.linalg.eigvalsh(H)[0] > 0
    with pytest.raises(ArithmeticError, match="cannot resolve"):
        trajectory(dict(H=H, A=-np.eye(2), forcing=np.ones(2)), [0, 1])
    np.testing.assert_array_equal(H, original)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_batched_apex_roots_match_independent_scalar_brackets():
    """Batch field evaluation without changing the labelled roots."""
    field = igrf_snapshot()
    u = np.array([1.04, 1.5, 3.0, 5000.0])[:, None]
    v = np.array([0.1, 1.8, 3.5, 5.2])[None]
    actual = apex_position(field, u, v)
    expected = np.empty_like(actual)
    for i, radius in enumerate(u[:, 0]):
        for j, longitude in enumerate(v[0]):

            def position(mu, radius=radius, longitude=longitude):
                horizontal = np.sqrt(1 - mu**2)
                return radius * np.array(
                    [horizontal * np.cos(longitude), horizontal * np.sin(longitude), mu]
                )

            mu = brentq(lambda z: field(position(z))[0] @ position(z), -0.8, 0.8, xtol=2e-14)
            expected[i, j] = position(mu)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_multisphere_geometry_reuses_traces_without_changing_measure():
    """Match analytic dipole intersections, including remote apices."""
    u = np.repeat([1.6, 2.5, 100.0], 3)
    v = np.tile([0.2, 1.5, 3.0], 3)
    radii = np.array([1.1, 1.49, 1.3])
    position, B, area = apex_sphere_samples(dipole, u, v, radii)
    r = radii[:, None]
    theta = np.arcsin(np.sqrt(r / u))
    expected = r[..., None] * np.stack(
        (np.sin(theta) * np.cos(v), np.sin(theta) * np.sin(v), np.cos(theta)), axis=-1
    )
    np.testing.assert_allclose(position[0], expected, rtol=2e-8, atol=2e-9)
    expected[..., 2] *= -1
    np.testing.assert_allclose(position[1], expected, rtol=2e-8, atol=2e-9)
    expected_area = r / (2 * u**2 * np.sqrt(1 - r / u))
    np.testing.assert_allclose(area, np.broadcast_to(expected_area, area.shape), rtol=2e-8)
    np.testing.assert_allclose(B, dipole(position)[0])


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("apex_radius", [1.500001, 1.7, 5000.0])
def test_batched_igrf_traces_match_individual_adaptive_solves(apex_radius):
    """Independent step choices preserve both sphere intersections."""
    field = igrf_snapshot()
    u = np.full(4, apex_radius)
    v = np.array([0.1, 1.8, 3.5, 5.2])
    radii = np.array([1.04, 1.3, 1.5])
    together = apex_sphere_samples(field, u, v, radii)
    separate = [
        apex_sphere_samples(field, u[i : i + 1], v[i : i + 1], radii) for i in range(len(u))
    ]
    for quantity, values in enumerate(together):
        expected = np.concatenate([case[quantity] for case in separate], axis=2)
        np.testing.assert_allclose(values, expected, rtol=3e-8, atol=2e-9)
    np.testing.assert_allclose(
        np.linalg.norm(together[0], axis=-1),
        np.broadcast_to(radii[None, :, None], together[0].shape[:-1]),
        rtol=2e-10,
        atol=2e-11,
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_source_geometry_can_be_reprojected_without_tracing(monkeypatch):
    """Changing magnetic degree keeps the tubes and retained moments."""
    options = dict(radial_order=4, radial_degree=0, longitude_degree=0, order=6, longitudes=8)
    low = loaded.prepare_currents(dipole, SHBasis(2, 2), **options)

    def unexpected(*args, **kwargs):
        pytest.fail("Reprojection must reuse the source geometry.")

    monkeypatch.setattr(loaded, "apex_sphere_samples", unexpected)
    high = loaded.prepare_currents(unexpected, SHBasis(4, 4), geometry=low["geometry"], **options)
    keep = np.asarray(high["basis"].n) <= 2
    np.testing.assert_allclose(
        high["coefficients"][:, :, keep], low["coefficients"], rtol=2e-12, atol=2e-14
    )
    np.testing.assert_array_equal(high["current_coordinates"], low["current_coordinates"])

    # Current-amplitude refinement is independent of magnetic degree.
    # Restricting the enlarged source space recovers the original one,
    # including its explicit zero-net-current constraint.
    enlarged = loaded.prepare_currents(
        unexpected,
        SHBasis(2, 2),
        geometry=low["geometry"],
        **dict(options, radial_degree=1, longitude_degree=1),
    )
    restricted = loaded.restrict_current_space(
        enlarged, dict(radial_degree=1, longitude_degree=1), 0, 0
    )
    np.testing.assert_allclose(
        restricted["coefficients"], low["coefficients"], rtol=2e-12, atol=2e-14
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_independent_caps_and_half_sheets_have_explicit_net_current():
    """Match analytic dipole fluxes, including unequal half sheets."""
    with backend_context("numpy"):
        basis = SHBasis(4, 0)
        reference = 2 * np.pi / OUTER
        sheet = 2 * np.pi / OUTER**2
        for radius in (1.1, 1.3, 1.49):
            moments, row = current_moments(
                dipole, basis, radius, radial_degree=0, longitude_degree=0, order=16, longitudes=8
            )
            np.testing.assert_allclose(
                row, [0, reference, -reference, sheet, -sheet], rtol=2e-8, atol=2e-10
            )
            # A common alpha=1 on all three regions recovers B0,
            # not only its zero total radial flux.
            expected = np.zeros((3, 4))
            expected[:, 0] = [2 / radius**3, -1 / radius**3, 0]
            np.testing.assert_allclose(moments[..., :3].sum(axis=-1), expected, atol=2e-7)
            # Separate half-sheet columns survive; balancing is a
            # restriction on states, not projection of each column.
            assert np.linalg.norm(moments[..., -1] - moments[..., -2]) > 0.1


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_grazing_cap_current_has_finite_normal_trace_and_integrable_flux():
    """A dipole cap with alpha=1/t has flux 4*pi/R, not 2*pi/R."""
    with backend_context("numpy"):
        basis = SHBasis(4, 0)
        for radius in (1.1, 1.3, 1.49):
            _, row = current_moments(
                dipole,
                basis,
                radius,
                radial_degree=0,
                longitude_degree=0,
                order=20,
                longitudes=8,
                cap_profile="grazing",
            )
            np.testing.assert_allclose(
                row,
                [
                    0,
                    4 * np.pi / OUTER,
                    -4 * np.pi / OUTER,
                    2 * np.pi / OUTER**2,
                    -2 * np.pi / OUTER**2,
                ],
                rtol=3e-8,
                atol=2e-10,
            )
    t = np.array([1e-2, 1e-3, 1e-4])
    u = OUTER / (1 - t**2)
    alpha = loaded.source_profile("cap", u, np.zeros_like(u), 0, 0, cap_profile="grazing")[:, 0]
    np.testing.assert_allclose(alpha * (2 * t / OUTER**3), 2 / OUTER**3, rtol=1e-8)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_grazing_source_quadrature_resolves_analytic_logarithm():
    """Subtract the cap logarithm without increasing the source grid.

    For dipole caps with alpha=sqrt(R/u)*cos(v)/sqrt(1-R/u), the
    (l=1,m=1,sin) DF current moment has a closed elementary integral.
    This tests the polar factor as well as the upper grazing limit.
    """
    for distance in (1e-2, 1e-4, 1e-6, 1e-8):
        radius = OUTER - distance
        m = radius / OUTER
        exact = -3 * ((1 + m) * np.arcsinh(np.sqrt(m / (1 - m))) - np.sqrt(m)) / (8 * radius**3)
        geometry = {}
        for region in ("closed", "cap", "sheet"):
            u, v, weight = loaded.source_quadrature(region, radius, 28, 8)
            theta = np.arcsin(np.sqrt(radius / u))
            x = radius * np.stack(
                (np.sin(theta) * np.cos(v), np.sin(theta) * np.sin(v), np.cos(theta)), axis=-1
            )
            x = np.stack((x, x * [1, 1, -1]))
            area = radius / (2 * u**2 * np.sqrt(1 - radius / u))
            geometry[region] = (x, dipole(x)[0], np.broadcast_to(area, (2, len(u))))
            if region == "cap":
                raw = (
                    -3
                    / (4 * radius**3)
                    * np.sum(
                        weight / (2 * np.pi) * np.sin(theta) * area * np.sqrt(OUTER / (u - OUTER))
                    )
                )
        moments, _ = current_moments(
            dipole,
            SHBasis(1, 1),
            radius,
            radial_degree=0,
            longitude_degree=1,
            order=28,
            longitudes=8,
            geometry=geometry,
            cap_profile="grazing",
        )
        actual = moments[2, 2, 4] + moments[2, 2, 7]
        np.testing.assert_allclose(actual, exact, rtol=3e-8)
        if distance == 1e-8:
            assert abs(raw / exact - 1) > 0.2


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_grazing_current_reconstruction_matches_analytic_magnetic_moments():
    """Project the analytic toroidal field independently of j."""
    radius = 1.2
    basis = SHBasis(24, 0)
    moments, _ = current_moments(
        dipole,
        basis,
        radius,
        radial_degree=0,
        longitude_degree=0,
        order=40,
        longitudes=4,
        cap_profile="grazing",
    )
    n = np.asarray(basis.n)
    bdf = -radius * (moments[0, :, 1] + moments[0, :, 2]) / (n * (n + 1))
    nodes, weights = roots_legendre(64)
    c = np.sqrt(1 - radius / OUTER)
    t, dt = (nodes + 1) / 2, weights / 2
    cap_mu = np.sqrt(c * c + radius / OUTER * t * t)
    cap_weight = radius / OUTER * t / cap_mu * dt
    mu = np.r_[-cap_mu, c * nodes, cap_mu]
    area = 2 * np.pi * np.r_[cap_weight, c * weights, cap_weight]
    polar_t = np.r_[t, np.zeros_like(t), t]
    bphi = 2 * (1 - polar_t) / (OUTER * radius * np.sqrt(1 - mu * mu))
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=np.zeros_like(mu))
    gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))[0]
    norm = 4 * np.pi * n * (n + 1) / (2 * n + 1)
    expected = (area * bphi) @ gradient / norm
    np.testing.assert_allclose(bdf, expected, rtol=1e-5, atol=2e-8)
    exact_energy = area @ bphi**2
    tails = [
        exact_energy - (norm[n <= degree] * bdf[n <= degree] ** 2).sum() for degree in (4, 12, 24)
    ]
    assert tails[0] > tails[1] > tails[2] > 0
    assert tails[-1] < 0.002 * exact_energy


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_finite_patch_ampere_integrates_grazing_cap_without_cutoff(monkeypatch):
    """An exact continuous B has singular FAC, but no delta sheet."""
    current = dict(
        basis=SHBasis(1, 0),
        source="independent-segments",
        coefficients=np.zeros((1, 3, 1, 1)),
        current_coordinates=np.array([[0], [1], [1], [0], [0]]),
    )

    def field(_currents, _modes, grid):
        theta = np.deg2rad(grid.theta)
        sin_theta = np.sin(theta)
        cap = 1 - OUTER * sin_theta**2 / 1.16
        # The positive part specifies the exact closed/cap piecewise
        # solution, not clipping a numerical discriminant.
        t = np.sqrt(np.maximum(cap, 0))
        B = np.zeros((3, grid.size, 3))
        B[2, :, -1] = 2 * (1 - t) / (OUTER * 1.16 * sin_theta)
        return B

    monkeypatch.setattr(loaded, "sampled_field", field)
    results = loaded.ampere_loop_check(
        dipole,
        current,
        1,
        dict(radial_degree=0, longitude_degree=0, cap_profile="grazing"),
        np.array([[0, 0, 1]]),
        np.array([[0, 0, 0.2]]),
        order=20,
    )
    for patch in results:
        np.testing.assert_allclose(
            patch["circulation_T_L"], patch["current_flux_T_L"], rtol=5e-7, atol=2e-12
        )
        if patch["apex_radius_range"][1] < OUTER:
            assert patch["state_relative_residual"] is None
            assert patch["state_absolute_residual_T_L"] < 2e-12


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_normal_modes_match_production_two_boundary_reconstruction():
    """Check state ordering, signs, scales and both normal traces."""
    with backend_context("numpy"):
        basis = SHBasis(3, 3)
        current = dict(
            basis=basis,
            coefficients=np.zeros((1, 3, basis.coefficient_count, 1)),
            source="independent-segments",
        )
        grid = SphericalGrid(theta=[27, 79, 142], phi=[19, 171, 308])
        keep = np.flatnonzero(np.asarray(basis.n) <= 2)
        coefficients = np.zeros((2, basis.coefficient_count, 2 * len(keep)))
        for end in (0, 1):
            coefficients[end, keep, end * len(keep) + np.arange(len(keep))] = 1
        for r in (INNER, 1.25, OUTER):
            actual = sampled_field(current, magnetic_modes(current, 2, r)[0], grid)[..., :-1]
            expected = gap_boundary_field_operator(
                SolidHarmonicOperators(basis), grid, r, inner_radius=INNER, outer_radius=OUTER
            )(coefficients)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=2e-15)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_natural_current_traces_are_an_exact_complete_space_coordinate_change():
    """Compare fields, the lower continuation, work and histories."""
    with backend_context("numpy"):
        basis = SHBasis(2, 2)
        rng = np.random.default_rng(310)
        zero = dict(
            basis=basis,
            source="independent-segments",
            current_field="zero-normal",
            coefficients=0.02 * rng.normal(size=(4, 3, basis.coefficient_count, 2)),
        )
        free = dict(zero, current_field="free")
        count = basis.coefficient_count
        change = np.eye(2 * count + 2)
        traces = magnetic_modes(free, 2, [INNER, OUTER])[:, 0, :, 2 * count :]
        change[: 2 * count, 2 * count :] = traces.reshape(2 * count, 2)
        radii = [INNER, 1.13, 1.38, OUTER]
        np.testing.assert_allclose(
            magnetic_modes(free, 2, radii),
            magnetic_modes(zero, 2, radii) @ change,
            rtol=2e-12,
            atol=2e-15,
        )
        field = igrf_snapshot()
        A0 = loaded.assemble(field, zero, 2, quadrature_degree=6)
        A1 = loaded.assemble(field, free, 2, quadrature_degree=6)
        np.testing.assert_allclose(A1["H"], change.T @ A0["H"] @ change, rtol=2e-12, atol=0.002)
        np.testing.assert_allclose(
            A1["A"], np.linalg.solve(change, A0["A"] @ change), rtol=2e-10, atol=2e-13
        )
        np.testing.assert_allclose(
            A1["forcing"], np.linalg.solve(change, A0["forcing"]), rtol=2e-10, atol=1e-15
        )
        times = np.array([0, 1, 20])
        states0, rates0 = trajectory(A0, times)
        states1, rates1 = trajectory(A1, times)
        np.testing.assert_allclose(states1 @ change.T, states0, rtol=2e-10, atol=1e-12)
        np.testing.assert_allclose(rates1 @ change.T, rates0, rtol=2e-9, atol=1e-13)
        for key in ("K", "G", "EI", "EM"):
            np.testing.assert_allclose(
                boundary_fields(field, free, 2, A1["grid"])[key],
                boundary_fields(field, zero, 2, A0["grid"])[key] @ change,
                rtol=2e-11,
                atol=1e-15,
            )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_natural_current_traces_retain_unresolved_potential_boundary_structure():
    """Retain current Br beyond the independent potential degrees."""
    basis = SHBasis(3, 0)
    coefficients = np.zeros((1, 3, 3, 1))
    coefficients[0, 2, -1, 0] = 0.2
    free = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    zero = dict(free, current_field="zero-normal")
    natural = magnetic_modes(free, 1, [INNER, OUTER])
    clamped = magnetic_modes(zero, 1, [INNER, OUTER])
    assert np.linalg.norm(natural[:, 0, -1, -1]) > 0.01
    np.testing.assert_allclose(clamped[:, 0, -1, -1], 0, atol=1e-15)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_green_integration_can_contract_known_states_first():
    """Preserve all cross terms and both normal traces exactly."""
    basis = SHBasis(3, 3)
    rng = np.random.default_rng(82)
    currents = dict(
        basis=basis,
        source="independent-segments",
        coefficients=rng.normal(size=(5, 3, basis.coefficient_count, 4)),
    )
    amplitudes = rng.normal(size=(2 * 8 + 4, 3))
    radii = [INNER, 1.23, OUTER]
    expected = magnetic_modes(currents, 2, radii) @ amplitudes
    actual = magnetic_modes(currents, 2, radii, amplitudes=amplitudes)
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=1e-14)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_loaded_energy_includes_lower_ball_and_current_cross_terms():
    """Toroidal energy and potential orthogonality have exact values."""
    with backend_context("numpy"):
        basis = SHBasis(1, 0)
        coefficients = np.zeros((1, 3, 1, 1))
        coefficients[0, 0, 0, 0] = 0.2
        current = dict(basis=basis, coefficients=coefficients, source="independent-segments")
        H = energy_matrix(current, 1, order=16)
        refined = energy_matrix(current, 1, order=24)
    scale = MAGNETIC_SCALE_T**2 * REFERENCE_RADIUS_M**3 / MU0
    np.testing.assert_allclose(H, refined, rtol=1e-12, atol=scale * 1e-14)
    np.testing.assert_allclose(
        H[-1, -1], scale * 2 * np.pi / 15 * (OUTER**5 - INNER**5) * 0.2**2, rtol=2e-13
    )
    np.testing.assert_allclose(H[-1, :-1], 0, atol=scale * 1e-14)
    assert np.linalg.eigvalsh(H).min() > 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_loaded_boundary_traces_are_ideal_and_upper_load_is_passive():
    """Check the normal E contribution without dividing by Br."""
    with backend_context("numpy"):
        basis = SHBasis(2, 2)
        coefficients = np.zeros((1, 3, basis.coefficient_count, 1))
        coefficients[0, 0, 0, 0] = 0.2
        current = dict(basis=basis, coefficients=coefficients, source="independent-segments")
        grid = SphericalGrid(theta=[23, 61, 94, 129, 157], phi=[13, 80, 177, 253, 331])
        data = boundary_fields(igrf_snapshot(), current, 2, grid)
    for index, key in enumerate(("EI", "EM")):
        np.testing.assert_allclose(
            np.einsum("cp,cpm->pm", data["backgrounds"][index], data[key]), 0, atol=1e-19
        )
    np.testing.assert_allclose(
        np.sum(data["backgrounds"][1] * data["drive"], axis=0), 0, atol=1e-20
    )
    state = np.linspace(-0.1, 0.2, data["EM"].shape[-1])
    assert np.sum((data["EM"] @ state) * (data["G"] @ state)) > 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_loaded_assembly_contracts_the_drive_before_the_induction_solve():
    """Retain the generic work equation, including the Hall sign."""
    with backend_context("numpy"):
        coefficients = np.zeros((1, 3, 1, 1))
        coefficients[0, 0, 0, 0] = 0.2
        current = dict(
            basis=SHBasis(1, 0), source="independent-segments", coefficients=coefficients
        )
        assembly = loaded.assemble(igrf_snapshot(), current, 1, quadrature_degree=4)
        grid = assembly["grid"]
        data = boundary_fields(igrf_snapshot(), current, 1, grid)
        batched = loaded.assemble(igrf_snapshot(), current, 1, quadrature_degree=4, batch_size=7)
        np.testing.assert_allclose(batched["A"], assembly["A"], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(batched["forcing"], assembly["forcing"], rtol=1e-12, atol=1e-15)
        operators = magnetic_energy_evolution_operators(
            assembly["H"],
            as_linear_map(data["K"]),
            pointwise_component_map(data["resistance"]),
            (INNER * REFERENCE_RADIUS_M) ** 2 * grid.area_weights,
            boundary_magnetic_load=as_linear_map(data["G"]),
            boundary_impedance=data["impedance"],
            boundary_area_weights=(OUTER * REFERENCE_RADIUS_M) ** 2 * grid.area_weights,
        )
        np.testing.assert_allclose(assembly["A"], operators[0].to_matrix(), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(
            assembly["forcing"], operators[2](data["drive"]), rtol=1e-12, atol=1e-15
        )
        times = np.array([0, 1, 5, 20, 60])
        states, rates = trajectory(assembly, times)
        check = loaded.independent_work_check(
            igrf_snapshot(), current, 1, assembly, states, rates, times, quadrature_degree=4
        )
        assert check["relative_power_residual"] < 1e-10
        assert check["relative_integrated_energy_residual"] < 1e-10


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_boundary_faraday_check_includes_modes_outside_potential_space():
    """Do not mistake retained weak equations for the full trace law."""
    current = dict(
        basis=SHBasis(4, 2),
        source="independent-segments",
        coefficients=np.zeros((1, 3, SHBasis(4, 2).coefficient_count, 1)),
        current_field="free",
    )
    current["coefficients"][0, 0, -1, 0] = 0.2
    field = igrf_snapshot()
    assembly = loaded.assemble(field, current, 1, quadrature_degree=12)
    times = np.array([0, 1, 5])
    states, rates = trajectory(assembly, times)
    check = loaded.independent_work_check(
        field, current, 1, assembly, states, rates, times, quadrature_degree=12
    )
    for boundary in check["normal_faraday_moments"]:
        moments = np.asarray(boundary["curl_moments"])
        assert moments.shape == (len(times), current["basis"].coefficient_count)
        assert boundary["magnetic_degree"] == 4
        assert boundary["independent_potential_degree"] == 1
        assert boundary["retained_l2_relative_residual"] < 1e-8
        assert boundary["l2_relative_residual"] > 0.01


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize(
    "times", [[0, 1, 5, 20, 60], [0, 2, 10, 40, 120], [0, 0.7, 3.9, 17.2, 60]]
)
def test_loaded_trajectory_matches_independent_ode_and_starts_steady(times):
    """The forcing exponential is prescribed, not an exterior state."""
    assembly = dict(
        A=np.array([[-0.1, 0.2], [-0.3, -0.4]]), forcing=np.array([0.02, -0.03]), H=np.eye(2)
    )
    times = np.array(times)
    state, rate = trajectory(assembly, times)
    independent = solve_ivp(
        lambda t, x: assembly["A"] @ x + drive_amplitude(t) * assembly["forcing"],
        (0, times[-1]),
        state[0],
        t_eval=times,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    assert independent.success
    np.testing.assert_allclose(rate[0], 0, atol=1e-17)
    np.testing.assert_allclose(state, independent.y.T, rtol=2e-10, atol=1e-12)
    scale = np.array([1e4, 1e-4])
    scaled = dict(
        A=scale[:, None] * assembly["A"] / scale[None],
        forcing=scale * assembly["forcing"],
        H=np.diag(1 / scale**2),
    )
    scaled_state, scaled_rate = trajectory(scaled, times)
    np.testing.assert_allclose(scaled_state / scale, state, rtol=5e-12, atol=1e-13)
    np.testing.assert_allclose(scaled_rate / scale, rate, rtol=5e-12, atol=1e-14)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_dense_trajectory_matches_exponential_action_for_stiff_hall_coupling():
    """Keep fast passive modes and Hall coupling without filtering."""
    A = np.array([[-1000.0, 7.0, 0.0], [-7.0, -0.3, 0.2], [0.0, -0.2, -0.1]])
    f = np.array([0.02, -0.03, 0.01])
    times = np.array([0.0, 0.01, 0.1, 1.0])
    initial = np.linalg.solve(A, -f)
    augmented = np.zeros((5, 5))
    augmented[:3, :3] = A
    augmented[:3, 3:] = f[:, None] * [1.5, -0.5]
    augmented[-1, -1] = -1 / 20
    expected = np.array([expm_multiply(t * augmented, np.r_[initial, 1, 1])[:3] for t in times])
    scale = np.array([1e3, 1e-3, 2.0])
    state, rate = trajectory(
        dict(A=scale[:, None] * A / scale, forcing=scale * f, H=np.diag(1 / scale**2)), times
    )
    np.testing.assert_allclose(state / scale, expected, rtol=2e-12, atol=2e-14)
    np.testing.assert_allclose(
        rate / scale, expected @ A.T + drive_amplitude(times)[:, None] * f, rtol=2e-8, atol=2e-13
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_current_restriction_preserves_physical_columns_and_flux_constraint():
    """Restrict the functions, not QR coordinate indices."""
    rng = np.random.default_rng(31)
    # P=M=2: three 15-column volumes and two 5-column half sheets.
    balance = rng.normal(size=55)
    Q = np.linalg.qr(balance[:, None], mode="complete")[0][:, 1:]
    raw = rng.normal(size=(2, 3, 8, 55))
    current = dict(
        coefficients=raw @ Q, current_coordinates=Q, current_balance=np.tile(balance, (2, 1))
    )
    result = loaded.restrict_current_space(
        current, dict(radial_degree=2, longitude_degree=2), 1, 1
    )
    indices = np.array(
        [0, 1, 2, 5, 6, 7, 15, 16, 17, 20, 21, 22, 30, 31, 32, 35, 36, 37, 45, 46, 47, 50, 51, 52]
    )
    np.testing.assert_allclose(
        result["coefficients"], raw[..., indices] @ result["current_coordinates"], atol=2e-15
    )
    np.testing.assert_allclose(
        result["current_balance"] @ result["current_coordinates"], 0, atol=2e-15
    )
    with pytest.raises(ValueError, match="smaller"):
        loaded.restrict_current_space(current, dict(radial_degree=2, longitude_degree=2), 3, 1)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_finite_patch_ampere_loops_match_exact_dipole_current():
    """Check both contour orientations against curl(x cross B0)=B0."""
    nodes = np.cos(np.pi * (np.arange(28) + 0.5) / 28)
    t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
    radius = OUTER - t**2
    values = np.stack((2 / radius**3, -t / radius**3, np.zeros_like(radius)), axis=1)
    coefficients = np.linalg.solve(cheb.chebvander(nodes, 27), values)[:, :, None, None]
    current = dict(
        basis=SHBasis(1, 0),
        source="independent-segments",
        coefficients=coefficients,
        current_coordinates=np.array([[1], [1], [1], [0], [0]]),
    )
    result = loaded.ampere_loop_check(
        dipole,
        current,
        1,
        dict(radial_degree=0, longitude_degree=0),
        np.array([[0, 0, 1]]),
        np.array([[0, 0, 0.2]]),
    )
    for patch in result:
        np.testing.assert_allclose(
            patch["circulation_T_L"], patch["current_flux_T_L"], rtol=2e-7, atol=1e-13
        )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_finite_patch_ampere_includes_the_exact_sheet_current(monkeypatch):
    """Use a discontinuous analytic B, never a broadened delta sheet."""
    sigma = 0.4
    current = dict(
        basis=SHBasis(1, 0),
        source="independent-segments",
        coefficients=np.zeros((1, 3, 1, 1)),
        current_coordinates=np.array([[1], [1], [1], [sigma], [sigma]]),
    )

    def field(_currents, _modes, grid):
        theta = np.deg2rad(grid.theta)
        u = 1.16 / np.sin(theta) ** 2
        B = np.zeros((3, grid.size, 3))
        B[2, :, -1] = np.sin(theta) / 1.16**2 + sigma / OUTER**2 * (u < OUTER) / (
            1.16 * np.sin(theta)
        )
        return B

    monkeypatch.setattr(loaded, "sampled_field", field)
    result = loaded.ampere_loop_check(
        dipole,
        current,
        1,
        dict(radial_degree=0, longitude_degree=0),
        np.array([[0, 0, 1]]),
        np.array([[0, 0, 0.2]]),
    )
    for patch in result:
        np.testing.assert_allclose(
            patch["circulation_T_L"], patch["current_flux_T_L"], rtol=2e-7, atol=1e-13
        )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_loaded_interface_reconstructs_rotation_and_detects_incompatible_load(monkeypatch):
    """Use an exact rotating dipole, not the Galerkin work equation."""

    def electric(x):
        return -REFERENCE_RADIUS_M * np.cross(np.cross([1, 0, 0], x), dipole(x)[0])

    def boundary(_field, _currents, _normal_degree, grid):
        frame = spherical_frame(grid)
        fields = [
            np.einsum("icp,pc->ip", frame, electric(r * frame[0].T))[..., None]
            for r in (INNER, OUTER)
        ]
        return dict(EI=fields[0], EM=fields[1], drive=np.zeros((3, grid.size)))

    def magnetic(_currents, _normal_degree, x, *, amplitudes=None):
        # d/d(angle_x) of the dipole is the dipole with moment -ey.
        r = np.linalg.norm(x, axis=1)
        result = (
            -3 * x * x[:, 1, None] / r[:, None] ** 5 + np.array([0, 1, 0]) / r[:, None] ** 3
        )[..., None]
        return result if amplitudes is None else result @ amplitudes

    monkeypatch.setattr(loaded, "boundary_fields", boundary)
    monkeypatch.setattr(loaded, "cartesian_magnetic_modes", magnetic)
    state = np.ones((1, 1))
    cases = loaded.separator_check(dipole, {}, 1, state, state, np.array([0]), order=16)
    for case in cases:
        expected = []
        for longitude, fraction in ((0.0, 0.35), (np.pi / 2, 0.65)):
            for direction in (-1, 1):
                sides = []
                for side in (-1, 1):
                    chart = apex_chart(
                        dipole,
                        OUTER + side * case["offset_reference_radii"],
                        longitude,
                        direction,
                        [fraction],
                        step=1e-4,
                    )
                    sides.append(
                        np.einsum(
                            "pc,pc->p", electric(chart["positions"]), chart["frame"][:, :, 1]
                        )
                    )
                expected.append(sides)
        np.testing.assert_allclose(case["covectors_V_per_m"], expected, rtol=3e-7, atol=1e-4)

    # Change ONLY the prescribed upper load. A test seeded from the
    # lower boundary on both sides would miss this incompatibility.
    def incompatible(*args):
        data = boundary(*args)
        data["EM"] *= 1.2
        return data

    monkeypatch.setattr(loaded, "boundary_fields", incompatible)
    wrong = loaded.separator_check(dipole, {}, 1, state, state, np.array([0]), order=16)
    assert wrong[-1]["relative_jump"] > 10 * cases[-1]["relative_jump"]
