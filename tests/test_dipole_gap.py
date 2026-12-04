"""Curved magnetic states and prescribed outer-field induction."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid, SphericalTransform, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend, pointwise_component_map
from numpy.polynomial.legendre import Legendre
from scipy.linalg import expm
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import (
    check_torsional_history,
    current_reconstruction_residuals,
    interior_faraday_residual,
    sheet_faraday_residual,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_current_projection_operators,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    dipole_segment_current_operator,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.induction import prepare_gap_evolution
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def _segments(*, flux_count=2, longitude_count=2):
    return dipole_gap_segments(
        np.r_[np.linspace(0, 0.5, flux_count + 1), np.linspace(0.5, 1, flux_count + 1)[1:]],
        np.linspace(0, 360, longitude_count + 1),
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=8e15,
    )


@pytest.fixture
def gap():
    """Small curved space with open and closed segments."""
    return DipoleGap(
        _segments(),
        SHBasis(4, 1),
        gauss_legendre_grid(7),
        np.linspace(6.5e6, 13e6, 9),
        current_quadrature_order=10,
        radial_quadrature_order=3,
    )


def _resistance(grid):
    xp = get_array_module()
    theta = xp.deg2rad(xp.asarray(grid.theta))
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction /= xp.linalg.norm(direction, axis=0)
    return perpendicular_resistance_tensor(
        xp.full(grid.size, 0.1), xp.full(grid.size, 0.03), direction
    )


@pytest.mark.parametrize("outer_normal", ["prescribed", "dynamic"])
@pytest.mark.parametrize("matched_basis", ["normal", "current", "neither"])
def test_streamed_volume_induction_matches_dense_angular_pairing(
    outer_normal, matched_basis, monkeypatch
):
    """Retain all C columns and nodes without dense SH diagonals."""
    currents = DipoleCurrentBasis(2, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    basis = SHBasis(
        6 if matched_basis == "normal" else 4,
        1,
        schmidt_quasi_normalized=matched_basis == "normal",
    )
    field_basis = SHBasis(
        4 if matched_basis == "normal" else 6,
        1,
        schmidt_quasi_normalized=matched_basis == "current",
    )
    projection = currents.projection_operator
    sampled_radii = []

    def record_projection(basis, radii, **kwargs):
        sampled_radii.append(np.atleast_1d(radii).copy())
        return projection(basis, radii, **kwargs)

    monkeypatch.setattr(currents, "projection_operator", record_projection)
    radial_order, source_order = 3, 16
    gap = DipoleGap(
        currents,
        basis,
        dipole_boundary_grid(currents, source_order, 3),
        [1, 1.3, 2],
        current_field_basis=field_basis,
        current_quadrature_order=source_order,
        radial_quadrature_order=radial_order,
        include_junction_current=True,
        outer_normal=outer_normal,
    )
    integration_basis = gap._integration_basis
    if matched_basis == "normal":
        assert integration_basis is basis
    elif matched_basis == "current":
        assert integration_basis is field_basis
    else:
        assert integration_basis is not basis and integration_basis is not field_basis
    # The first projection prepares the radial cells; each subsequent
    # call is one original C quadrature node, not an approximate batch.
    assert sampled_radii[0].size == 2
    assert all(radii.size == 1 for radii in sampled_radii[1:])
    evaluated_radii = np.concatenate(sampled_radii[1:])

    # Integrate D_v(r,theta,phi)*Br_w directly on an independent sphere
    # grid. This uses physical field synthesis, not production's SH
    # embedding, diagonal contractions or poloidal coefficient pairing.
    mu, angular_weights = roots_legendre(integration_basis.max_degree + 1)
    points = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(mu)), 3), phi=np.tile([0, 120, 240], mu.size)
    )
    area = np.repeat(angular_weights, 3) * 2 * np.pi / 3
    actual_synthesis = np.asarray(integration_basis.scalar_evaluation_array(points))
    represented_synthesis = np.asarray(field_basis.scalar_evaluation_array(points))
    cells = np.asarray(gap.horizontal_current.to_array())
    reference = np.zeros((currents.coefficient_count, gap.state_shape[0]))
    outer_reference = np.zeros((currents.coefficient_count, basis.coefficient_count))
    nodes, weights = roots_legendre(radial_order)
    expected_radii = []
    R = gap.outer_radius
    for cell, (lower, upper) in enumerate(
        zip(gap.shell_edges[:-1], gap.shell_edges[1:], strict=True)
    ):
        c0, c1 = np.sqrt(1 - np.array([upper, lower]) / R)
        c = (c0 + c1 + (c1 - c0) * nodes) / 2
        radii = R * (1 - c**2)
        dr = R * c * (c1 - c0) * weights
        if upper == R:
            coordinate = (nodes + 1) / 2
            radii = R - (R - lower) * coordinate**4
            dr = 2 * (R - lower) * coordinate**3 * weights
        expected_radii.extend(radii)
        actual = np.asarray(
            projection(
                integration_basis,
                radii,
                component="divergence_free",
                quadrature_order=source_order,
            ).to_array()
        )
        represented = represented_synthesis @ cells[cell]
        for i, (radius, radial_weight) in enumerate(zip(radii, dr, strict=True)):
            defect = represented - actual_synthesis @ actual[i]
            pairing = radius**3 * radial_weight * defect.T * area[None]
            radial_field = np.asarray(gap.field_operator(points, radius).to_array())[0]
            reference += pairing @ radial_field
            if outer_normal == "prescribed":
                outer_field = np.asarray(gap.field_operators(points, radius)[1].to_array())[0]
                outer_reference += pairing @ outer_field
    np.testing.assert_array_equal(evaluated_radii, expected_radii)
    actual = np.asarray(gap.volume_current_coordinates(gap.volume_induction.to_matrix()))
    np.testing.assert_allclose(MU0 * actual, MU0 * reference, rtol=2e-11, atol=2e-13)
    for coordinate in (
        gap.inner_Br_operator,
        gap.volume_current_coordinates,
        gap.junction_amplitude_operator,
    ):
        assert np.linalg.norm(MU0 * reference @ coordinate.adjoint().to_matrix()) > 1e-9
    full = np.asarray(gap.volume_induction.to_matrix())
    assert np.linalg.norm(full - full.T) > 0.1 * np.linalg.norm(full)
    if outer_normal == "prescribed":
        actual = gap.volume_current_coordinates(gap.outer_volume_induction.to_matrix())
        np.testing.assert_allclose(MU0 * actual, MU0 * outer_reference, rtol=2e-11, atol=2e-13)
        assert np.linalg.norm(MU0 * outer_reference) > 1e-9
    else:
        assert gap.outer_volume_induction is None


@pytest.mark.parametrize("current_model", ["axisymmetric", "patch", "connected"])
@pytest.mark.parametrize(
    "edges",
    [
        [],
        [6.5e6],
        [[6.5e6, 13e6]],
        [6.5e6, np.nan, 13e6],
        [6.5e6, 6.5e6, 13e6],
        [6.5e6, 14e6, 13e6],
        [6.6e6, 13e6],
        [6.5e6, 12e6],
    ],
)
def test_shell_geometry_is_validated_for_every_current_reconstruction(current_model, edges):
    """Every reconstruction needs finite increasing shell boundaries."""
    currents = (
        DipoleCurrentBasis(1, 1, inner_radius=6.5e6, outer_radius=13e6, dipole_moment=8e15)
        if current_model == "connected"
        else _segments(longitude_count=1 if current_model == "axisymmetric" else 3)
    )
    with pytest.raises(ValueError, match="shell_edges must increase"):
        DipoleGap(
            currents,
            SHBasis(4, 1),
            gauss_legendre_grid(7),
            edges,
            current_quadrature_order=8,
            radial_quadrature_order=2,
        )


def test_interior_faraday_residual_is_the_transported_sheet_residual():
    """Retain the unresolved sheet curl without reprojecting its E."""
    xp = get_array_module()
    segments = _segments(flux_count=2, longitude_count=1)
    grid = dipole_boundary_grid(segments, 16, 1)
    gap = DipoleGap(
        segments,
        SHBasis(4, 0),
        grid,
        [6.5e6, 13e6],
        current_quadrature_order=16,
        radial_quadrature_order=4,
    )
    boundary = gap.boundary_operators(xp.full(grid.size, 2e-20))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(grid)[1:, 1:]), boundary)
    embedding = gap.alpha_operator.to_matrix() * (MU0 * gap.dipole_moment / gap.inner_radius**2)
    state = embedding.T @ xp.full(embedding.shape[0], 1e-9)
    rate = ops["state"](state)
    result = interior_faraday_residual(gap, state, rate, ribbon_order=32)
    # The inclined Hall source is not a degree-four polynomial.
    assert result["relative_rms"] > 1000 * result["sheet_error_transport_relative_rms"]
    assert result["E_parallel_relative_rms"] < 1e-14
    assert result["perpendicular_relative_rms"] < 1e-7
    assert result["sheet_error_transport_relative_rms"] < 1e-7


def test_interior_cell_quadrature_preserves_the_faraday_transport_identity(gap):
    """The identity also holds for the SH/radial-cell reconstruction."""
    xp = get_array_module()
    rng = np.random.default_rng(517)
    state = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    rate = xp.asarray(rng.normal(size=gap.state_shape) * 1e-11)
    result = interior_faraday_residual(gap, state, rate, ribbon_order=8, derivative_step=5e-5)
    assert result["E_parallel_relative_rms"] < 1e-14
    assert result["perpendicular_relative_rms"] < 2e-6
    assert result["sheet_error_transport_relative_rms"] < 2e-6


def test_unresolved_current_space_is_rejected_without_truncating_states():
    """A finite matrix solve must not hide null magnetic coordinates."""
    with pytest.raises(ValueError, match="magnetic energy is numerically unresolved"):
        DipoleGap(
            _segments(flux_count=3, longitude_count=2),
            SHBasis(4, 1),
            gauss_legendre_grid(9),
            np.linspace(6.5e6, 13e6, 13),
            current_quadrature_order=20,
            radial_quadrature_order=3,
        )


def test_patch_radial_projection_matches_exact_legendre_antiderivatives():
    """Patch edges move smoothly, without grid-cell crossing noise."""
    segments, basis = _segments(), SHBasis(6, 0)
    edges = np.linspace(6.5e6, 13e6, 11)
    jr, df = dipole_current_projection_operators(
        segments, basis, shell_edges=edges, quadrature_order=5
    )
    expected = np.zeros(jr.output_shape + jr.input_shape)
    longitude_width = np.deg2rad(np.diff(segments["longitude_edges"]))
    for e, radius in enumerate(edges):
        limit = float(segments["inner_radius"]) / radius
        for k, n in enumerate(basis.n):
            primitive = (Legendre.basis(int(n)) * Legendre.basis(1)).integ()
            norm = 4 * np.pi / (2 * n + 1)
            for f, (lower, upper) in enumerate(
                zip(segments["flux_edges"][:-1], segments["flux_edges"][1:], strict=True)
            ):
                if lower >= limit:
                    continue
                mu_lower = np.sqrt((limit - min(upper, limit)) / limit)
                mu_upper = np.sqrt((limit - lower) / limit)
                for branch, sign in enumerate((1, -1)):
                    integral = sign * (primitive(sign * mu_upper) - primitive(sign * mu_lower))
                    for p, width in enumerate(longitude_width):
                        index = int(segments["segment_indices"][branch, f, p])
                        expected[e, k, index] += (
                            2
                            * float(segments["dipole_moment"])
                            / radius**3
                            * width
                            * integral
                            / norm
                        )
    np.testing.assert_allclose(jr.to_array(), expected, rtol=3e-13, atol=3e-20)
    np.testing.assert_array_equal(df.to_array(), 0)


def test_nested_patches_retain_old_currents_and_their_magnetic_projection():
    """Refinement embeds the old physical space without refitting."""
    xp = get_array_module()
    coarse, fine = _segments(), _segments(flux_count=4, longitude_count=4)
    inherited = np.repeat(np.repeat(coarse["segment_indices"], 2, axis=1), 2, axis=2)
    embedding = np.zeros((fine["psi"].size, coarse["psi"].size))
    embedding[np.asarray(fine["segment_indices"]).ravel(), inherited.ravel()] = 1
    np.testing.assert_allclose(
        fine["current_balance_weights"] @ embedding, coarse["current_balance_weights"], rtol=2e-15
    )
    rng = np.random.default_rng(393)
    alpha = xp.asarray(rng.normal(size=(coarse["psi"].size, 2)) * 0.01)
    theta, phi, radius = rng.uniform(0, 180, 200), rng.uniform(0, 360, 200), 9.3e6
    original = dipole_segment_current_operator(coarse, radius, theta, phi)(alpha)
    refined = dipole_segment_current_operator(fine, radius, theta, phi)(
        xp.asarray(embedding) @ alpha
    )
    np.testing.assert_array_equal(refined, original)
    basis, edges = SHBasis(8, 2), np.linspace(6.5e6, 13e6, 7)
    old_maps = dipole_current_projection_operators(
        coarse, basis, shell_edges=edges, quadrature_order=48
    )
    new_maps = dipole_current_projection_operators(
        fine, basis, shell_edges=edges, quadrature_order=48
    )
    for old, new in zip(old_maps, new_maps, strict=True):
        original, refined = old(alpha), new(xp.asarray(embedding) @ alpha)
        # The m=1 polar integral contains sqrt(1-mu²). Its finite
        # Gaussian error is not a failure of physical-space nesting.
        assert float(xp.linalg.norm(refined - original) / xp.linalg.norm(original)) < 2e-6


@pytest.mark.parametrize("sectors, rank", [(6, 1), (7, 2)])
def test_longitude_nyquist_limits_current_phases_even_at_higher_degree(sectors, rank):
    """Six sectors retain only one of the two m=3 current phases."""
    segments = _segments(flux_count=1, longitude_count=sectors)
    for degree in (3, 7):
        basis = SHBasis(degree, 3)
        radial, _ = dipole_current_projection_operators(
            segments, basis, shell_edges=[6.5e6, 13e6], quadrature_order=16
        )
        modes = np.flatnonzero((basis.n == 3) & (basis.m == 3))
        north_cap = np.asarray(segments["segment_indices"])[0, 0]
        moments = np.asarray(radial.to_array())[-1, modes][:, north_cap]
        assert np.linalg.matrix_rank(moments) == rank


def test_patch_azimuthal_current_projection_has_independent_sign_and_normalization():
    """Analytically integrate the two real degree-one m=1 modes."""
    segments = _segments(flux_count=1, longitude_count=4)
    basis = SHBasis(1, 1)
    errors = []
    expected = np.zeros((basis.coefficient_count, segments["psi"].size))
    radius = 9.75e6
    limit = float(segments["inner_radius"]) / radius
    longitude_edges = np.deg2rad(segments["longitude_edges"])
    norm = 2 * 4 * np.pi / 3  # integral |grad Y_1m|²

    def primitive(mu):
        return 0.5 * (mu * np.sqrt(1 - mu**2) + np.arcsin(mu))

    for f, (lower, upper) in enumerate(
        zip(segments["flux_edges"][:-1], segments["flux_edges"][1:], strict=True)
    ):
        if lower >= limit:
            continue
        lo = np.sqrt((limit - min(upper, limit)) / limit)
        hi = np.sqrt((limit - lower) / limit)
        integral = primitive(hi) - primitive(lo)
        for branch in (0, 1):
            for p, (left, right) in enumerate(
                zip(longitude_edges[:-1], longitude_edges[1:], strict=True)
            ):
                index = int(segments["segment_indices"][branch, f, p])
                scale = float(segments["dipole_moment"]) / radius**3 * integral / norm
                expected[1, index] += scale * (np.cos(left) - np.cos(right))
                expected[2, index] -= scale * (np.sin(right) - np.sin(left))
    for order in (12, 24):
        _, df = dipole_current_projection_operators(
            segments, basis, shell_edges=[6.5e6, 13e6], quadrature_order=order
        )
        errors.append(np.linalg.norm(df.to_array()[0] - expected) / np.linalg.norm(expected))
    assert errors[1] < errors[0] / 5
    assert errors[1] < 3e-5


def test_gap_fields_keep_both_normal_traces_and_explicit_current_balance(gap):
    """Currents do not alter either prescribed normal-field trace."""
    xp = get_array_module()
    rng = np.random.default_rng(111)
    x = xp.asarray(rng.normal(size=gap.state_shape + (2, 3)) * 1e-9)
    z = xp.asarray(rng.normal(size=(gap.basis.coefficient_count, 2, 3)) * 1e-9)
    Y = gap.basis.scalar_evaluation_operator(gap.grid)
    for r, trace in ((gap.inner_radius, gap.inner_Br_operator(x)), (gap.outer_radius, z)):
        field, prescribed = gap.field_operators(gap.grid, r)
        B = field(x) + prescribed(z)
        np.testing.assert_allclose(B[0], Y(trace), rtol=4e-13, atol=1e-22)
    alpha = gap.alpha_operator(x)
    np.testing.assert_allclose(
        np.einsum("s,spq->pq", gap.segments["current_balance_weights"], alpha), 0, atol=3e-9
    )
    indices = np.asarray(gap.segments["segment_indices"])
    closed = np.asarray(gap.segments["flux_edges"][:-1]) >= gap.inner_radius / gap.outer_radius
    np.testing.assert_array_equal(indices[0, closed], indices[1, closed])


def test_moving_outer_normal_field_retains_both_terms_of_weak_faraday(gap):
    """Check Faraday and each boundary-work term independently."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    R = pointwise_component_map(_resistance(gap.grid)[1:, 1:])
    ops = gap.evolution_operators(R, boundary)
    rng = np.random.default_rng(223)
    x = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    z = xp.asarray(rng.normal(size=gap.outer_to_sheet_current.input_shape) * 1e-9)
    zdot = xp.asarray(rng.normal(size=z.shape) * 1e-10)
    Ef = xp.asarray(rng.normal(size=gap.sheet_current.output_shape) * 1e-4)
    chi = xp.asarray(rng.normal(size=ops["incoming"].input_shape) * 1e3)
    rate = (
        ops["state"](x)
        + ops["outer_normal"](z)
        + ops["outer_normal_rate"](zdot)
        + ops["electric"](Ef)
        + ops["incoming"](chi)
    )
    Kx = gap.sheet_current(x)
    E = R(Kx + gap.outer_to_sheet_current(z)) + Ef
    J = boundary["current_moments"](gap.outer_field(x))
    voltage = xp.linalg.solve(boundary["admittance"].to_matrix(), J) + chi
    expected = (
        -xp.sum(gap.inner_radius**2 * xp.asarray(gap.grid.area_weights) * Kx * E) - J @ voltage
    )
    expected += x @ gap.outer_electric_work(gap.outer_rate_to_E(zdot))
    actual = x @ (gap.energy_metric(rate) + gap.outer_cross_metric(zdot))
    np.testing.assert_allclose(actual, expected, rtol=2e-12)

    # Also test the TOTAL magnetic energy, including the prescribed
    # normal-field continuation and both cross derivatives.
    total_energy_rate = actual + z @ (
        gap.outer_cross_metric.adjoint()(rate) + gap.outer_energy_metric(zdot)
    )
    outer_B = gap.outer_field(x) + gap.outer_trace_field(z)
    outer_E = -gap.voltage_gradient(voltage) + gap.outer_rate_to_E(zdot)
    outgoing_power = (
        xp.sum(
            gap.outer_radius**2
            * xp.asarray(gap.grid.area_weights)
            * xp.cross(outer_E, outer_B, axis=0)[0]
        )
        / MU0
    )
    sheet_work = xp.sum(
        gap.inner_radius**2
        * xp.asarray(gap.grid.area_weights)
        * (Kx + gap.outer_to_sheet_current(z))
        * E
    )
    np.testing.assert_allclose(total_energy_rate, -sheet_work - outgoing_power, rtol=3e-12)

    # The boundary-work and magnetic-continuation terms cancel for q;
    # no changing external normal field is silently copied into Br(RI).
    n = gap.basis.coefficient_count
    np.testing.assert_allclose(ops["outer_normal_rate"].to_matrix()[:n], 0, atol=1e-13)
    assert np.linalg.norm(ops["outer_normal_rate"].to_matrix()[n:]) > 1e-3
    transform = SphericalTransform(gap.basis, gap.grid, area_weighted=True)
    electric_coeffs = transform.helmholtz_analysis_operator(E)
    expected_qdot = (
        xp.asarray(gap.basis.n * (gap.basis.n + 1)) / gap.inner_radius * electric_coeffs[1]
    )
    np.testing.assert_allclose(rate[:n], expected_qdot, rtol=3e-12, atol=1e-22)


def test_global_field_line_potential_does_not_drive_spurious_induction():
    """E=-grad(V*a/r*sin²(theta)*cos(2phi)) is ideal and curl-free.

    Starting from zero current, impose this E as the sheet's electric
    forcing and its voltage at the upper sphere. Both hemispheres
    share the same field-line potential; the magnetic rate is zero.
    """
    xp = get_array_module()
    gap = DipoleGap(
        _segments(flux_count=2, longitude_count=5),
        SHBasis(6, 2),
        gauss_legendre_grid(10),
        np.linspace(6.5e6, 13e6, 9),
        current_quadrature_order=20,
        radial_quadrature_order=4,
    )
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(gap.grid)[1:, 1:]), boundary)
    theta, phi = np.deg2rad(gap.grid.theta), np.deg2rad(gap.grid.phi)
    voltage_scale = 1e3
    E = (
        voltage_scale
        / gap.inner_radius
        * np.stack(
            (
                -2 * np.sin(theta) * np.cos(theta) * np.cos(2 * phi),
                2 * np.sin(theta) * np.sin(2 * phi),
            )
        )
    )
    upper_voltage = (
        voltage_scale * gap.inner_radius / gap.outer_radius * np.sin(theta) ** 2 * np.cos(2 * phi)
    )
    Y = gap.voltage_basis.scalar_evaluation_operator(gap.grid) @ gap.voltage_embedding
    chi = xp.asarray(np.linalg.lstsq(Y.to_matrix(), upper_voltage, rcond=None)[0])
    np.testing.assert_allclose(Y(chi), upper_voltage, rtol=2e-13, atol=2e-12)
    sheet_rate, upper_rate = ops["electric"](xp.asarray(E)), ops["incoming"](chi)
    assert float(xp.linalg.norm(sheet_rate + upper_rate) / xp.linalg.norm(sheet_rate)) < 1e-11


def test_hall_current_sheet_forcing_retains_its_distributional_faraday_source():
    """Integrate the smooth curl AND the two junction delta functions.

    Prescribe a unit junction-current mode as electric forcing rather
    than changing the model's magnetic space. The exact Hall source
    has positive smooth curl in the closed band and negative delta
    functions at its two boundaries. Omitting either gives incorrect
    induction, including a nonzero monopole. Potential q fields supply
    the independent, diagonal Pedersen relaxation of this response.
    """
    xp = get_array_module()
    segments = _segments(flux_count=2, longitude_count=1)
    grid = dipole_boundary_grid(segments, 32, 1)
    gap = DipoleGap(
        segments,
        SHBasis(12, 0),
        grid,
        [6.5e6, 13e6],
        current_quadrature_order=32,
        radial_quadrature_order=3,
    )
    a, R, etaP, etaH, beta = gap.inner_radius, gap.outer_radius, 0.1, 0.03, 1e-9
    boundary = gap.boundary_operators(xp.full(grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(grid)[1:, 1:]), boundary)
    theta = np.deg2rad(grid.theta)
    K = np.stack(
        (-beta / (MU0 * np.sin(theta)) * (np.sin(theta) ** 2 > a / R), np.zeros_like(theta))
    )
    E = np.einsum("cdp,dp->cp", _resistance(grid)[1:, 1:], K)
    rate = ops["electric"](xp.asarray(E))[: gap.basis.coefficient_count]

    c = np.sqrt(1 - a / R)
    nodes, weights = roots_legendre(80)
    mu, dmu = c * nodes, c * weights
    # Include n=0 here to test global flux conservation independently.
    expected, smooth = [], []
    for n in range(gap.basis.max_degree + 1):
        polynomial = Legendre.basis(n)
        norm = 4 * np.pi / (2 * n + 1)
        regular = np.sum(dmu * 2 / (1 + 3 * mu**2) ** 1.5 * polynomial(mu))
        jumps = -2 * c / np.sqrt(1 + 3 * c**2) * (polynomial(c) + polynomial(-c))
        scale = 2 * np.pi * etaH * beta / (MU0 * a * norm)
        smooth.append(scale * regular)
        expected.append(scale * (regular + jumps))
    assert abs(expected[0]) < 1e-24
    assert abs(smooth[0]) > 1e-13
    np.testing.assert_allclose(rate, expected[1:], rtol=5e-12, atol=1e-23)

    n = np.asarray(gap.basis.n)
    decay = etaP * (2 * n + 1) / (MU0 * a * (1 - (a / R) ** (2 * n + 1)))
    q_block = ops["state"].to_matrix()[: n.size, : n.size]
    np.testing.assert_allclose(q_block, -np.diag(decay), rtol=5e-12, atol=3e-14)


@pytest.mark.parametrize("longitude_count", [1, 2])
def test_gap_operators_retain_batch_adjoint_and_backend_semantics(longitude_count):
    """The assembled maps retain ordinary LinearMap behavior."""
    xp = get_array_module()
    gap = DipoleGap(
        _segments(longitude_count=longitude_count),
        SHBasis(4, 1),
        gauss_legendre_grid(7),
        np.linspace(6.5e6, 13e6, 9),
        current_quadrature_order=10,
        radial_quadrature_order=3,
    )
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(gap.grid)[1:, 1:]), boundary)
    rng = np.random.default_rng(349)
    for op in (*ops.values(), gap.alpha_operator, *gap.field_operators(gap.grid, 1e7)):
        x = xp.asarray(rng.normal(size=op.input_shape + (2, 3)))
        dual = xp.asarray(rng.normal(size=op.output_shape + (2, 3)))
        result = op(x)
        np.testing.assert_allclose(
            xp.vdot(result, dual), xp.vdot(x, op.adjoint()(dual)), rtol=1e-11, atol=1e-12
        )
        if get_backend() == "jax":
            import jax

            np.testing.assert_allclose(jax.jit(op)(x), result, rtol=2e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["exponential", "euler", "RK45"])
def test_changing_normal_boundary_is_integrated_on_its_physical_intervals(gap, method):
    """Outer Br changes continuously on its physical intervals."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(gap.grid)[1:, 1:]), boundary)
    rng = np.random.default_rng(483)
    magnetic = rng.normal(size=gap.state_shape) * 1e-9
    z_samples = rng.normal(size=(3, gap.basis.coefficient_count)) * 1e-9
    nx, nz = magnetic.size, z_samples.shape[1]
    for interval, duration in enumerate((0.37, 0.63)):
        z0 = z_samples[interval]
        zdot = (z_samples[interval + 1] - z0) / duration
        Ef = xp.asarray(rng.normal(size=ops["electric"].input_shape) * 1e-4)
        chi = xp.asarray(rng.normal(size=ops["incoming"].input_shape) * 1e3)
        advance = prepare_gap_evolution(
            ops,
            Ef,
            chi,
            z0,
            outer_Br_rate=zdot,
            method=method,
            dt=0.01 if method == "euler" else None,
            rtol=1e-11,
            atol=1e-22,
        )
        times = np.array([0, duration / 3, duration])
        actual = np.concatenate(list(advance(xp.asarray(magnetic), times, batch_size=2)), axis=-1)
        augmented = np.zeros((nx + nz + 1, nx + nz + 1))
        augmented[:nx, :nx] = ops["state"].to_matrix()
        augmented[:nx, nx : nx + nz] = ops["outer_normal"].to_matrix()
        augmented[:nx, -1] = (
            ops["electric"](Ef) + ops["incoming"](chi) + ops["outer_normal_rate"](xp.asarray(zdot))
        )
        augmented[nx : nx + nz, -1] = zdot
        initial = np.r_[magnetic, z0, 1]
        if method == "euler":
            identity = np.eye(augmented.shape[0])
            expected = np.stack(
                [
                    (
                        (identity + (t - int(t / 0.01) * 0.01) * augmented)
                        @ np.linalg.matrix_power(identity + 0.01 * augmented, int(t / 0.01))
                        @ initial
                    )[:nx]
                    for t in times
                ],
                axis=-1,
            )
        else:
            expected = np.stack([(expm(t * augmented) @ initial)[:nx] for t in times], axis=-1)
        np.testing.assert_allclose(actual, expected, rtol=4e-11, atol=2e-21)
        magnetic = actual[:, -1]


def test_patch_aligned_assembly_satisfies_both_ribbon_equations():
    """A smooth q state drives currents as well as its own evolution."""
    xp = get_array_module()
    segments = _segments(flux_count=6, longitude_count=1)
    grid = dipole_boundary_grid(segments, 16, 1)
    gap = DipoleGap(
        segments,
        SHBasis(12, 0),
        grid,
        np.linspace(6.5e6, 13e6, 33),
        current_quadrature_order=14,
        radial_quadrature_order=4,
    )
    theta = xp.deg2rad(xp.asarray(grid.theta))
    B2 = (gap.dipole_moment / gap.outer_radius**3) ** 2 * (1 + 3 * xp.cos(theta) ** 2)
    boundary = gap.boundary_operators(B2 / (MU0 * (8e5) ** 2))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(grid)[1:, 1:]), boundary)
    x = xp.asarray(
        np.r_[
            np.asarray(gap.basis.n == 2) * 1e-9,
            np.zeros(gap.state_shape[0] - gap.basis.coefficient_count),
        ]
    )
    xdot = ops["state"](x)
    ribbon = dipole_ribbon_quadrature(
        segments["psi"],
        segments["phi"],
        *segments["endpoint_theta"],
        dipole_moment=gap.dipole_moment,
        quadrature_order=32,
    )
    sampled = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    field, _ = gap.field_operators(sampled, ribbon["r"].ravel())
    flux_rate = ribbon_flux_operator(ribbon["area_weights"])(field(xdot))
    endpoints = SphericalGrid(
        theta=ribbon["endpoint_theta"].ravel(), phi=ribbon["endpoint_phi"].ravel()
    )
    Be, _ = gap.field_operators(endpoints, segments["endpoint_r"].ravel())
    B = Be(x)
    below = gap.basis.surface_gradient_operator(endpoints)(
        gap.inner_Br_operator(x) / xp.asarray(gap.basis.n)
    )
    jump = B[1:] - below
    K = xp.stack((-jump[1], jump[0])) / MU0
    E = xp.einsum("cdp,dp->cp", _resistance(endpoints)[:, 1:], K)
    # Initially there is no FAC, hence homogeneous incoming data gives
    # zero upper scalar voltage. Closed-line endpoints remain sheets.
    is_sheet = np.r_[
        np.ones(segments["psi"].size, dtype=bool), np.asarray(segments["hemisphere"]) == 0
    ]
    E = xp.where(xp.asarray(is_sheet)[None], E, 0).reshape(3, 2, -1).transpose(1, 0, 2)
    covectors = xp.einsum("elcp,ecp->elp", ribbon["endpoint_tangents"], E)
    expected = covectors[0] - covectors[1]
    errors = xp.linalg.norm(flux_rate - expected, axis=1) / xp.linalg.norm(expected, axis=1)
    assert float(errors[0]) < 0.02
    assert float(errors[1]) < 1e-11


def test_absorbing_torsional_history_converges_in_fields_and_weak_current():
    """A separating FAC layer does not imply divergent surface fields.

    This is a small exact-solution convergence check, not a claim that
    the finest model resolves the FAC peak or general Hall/MAGE fields.
    """
    coarse = check_torsional_history(16, 6, 24, current_order=32)
    fine = check_torsional_history(32, 12, 48, current_order=32)
    for result in (coarse, fine):
        # Axisymmetric Hall-free twist has no changing radial field.
        np.testing.assert_allclose(result["max_abs_inner_Br_T"], 0, atol=1e-22)
        for field in ("K", "E"):
            assert result["all"][field][0] < 1e-11
        np.testing.assert_allclose(
            result["band_current_A"][0], result["exact_band_current_A"][0], rtol=2e-12
        )
    for field in ("K", "E"):
        assert np.all(
            np.asarray(fine["all"][field])[1:] < 0.75 * np.asarray(coarse["all"][field])[1:]
        )
        assert np.all(
            np.asarray(fine["away_3deg"][field])[1:]
            < 0.6 * np.asarray(coarse["away_3deg"][field])[1:]
        )
    reference = np.asarray(fine["exact_cosine_weighted_fac_A"])
    fine_error = abs(np.asarray(fine["cosine_weighted_fac_A"]) / reference - 1)[1:]
    coarse_error = abs(np.asarray(coarse["cosine_weighted_fac_A"]) / reference - 1)[1:]
    assert np.all(fine_error < coarse_error)
    assert np.max(fine_error) < 0.03


def test_off_grid_faraday_diagnostic_recovers_a_resolved_poloidal_mode(gap):
    """Differentiate physical E independently of Helmholtz analysis."""
    xp = get_array_module()
    coefficients = np.zeros(gap.state_shape)
    coefficients[: gap.basis.coefficient_count] = ((gap.basis.n == 1) & (gap.basis.m == 0)) * 1e-9
    state = xp.asarray(coefficients)
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(gap.grid)[1:, 1:]), boundary)
    rate = ops["state"](state)
    # K is azimuthal: E_phi=etaP*K_phi. Hall changes the meridional
    # electric field but cannot alter this axisymmetric radial curl.
    for step in (1e-3, 5e-4):
        residual = sheet_faraday_residual(gap, state, rate, derivative_step=step)
        assert residual["curl_rms_T_per_s"] > 0
        assert residual["relative_rms"] < 2e-9


def test_current_reconstruction_diagnostic_recovers_exact_dipole_current(gap):
    """Retain constant-alpha alignment between radial edges."""
    xp = get_array_module()
    alpha = np.full(gap.segments["psi"].size, 0.02)
    state = xp.asarray(np.linalg.lstsq(gap.alpha_operator.to_matrix(), alpha, rcond=None)[0])
    residuals = current_reconstruction_residuals(gap, state[:, None], order=12)
    np.testing.assert_allclose(residuals["projection_relative_rms"], 0, atol=2e-12)
    np.testing.assert_allclose(residuals["perpendicular_relative_rms"], 0, atol=2e-12)
    np.testing.assert_allclose(residuals["angular_unresolved_energy_fraction"], 0, atol=2e-12)
    np.testing.assert_allclose(residuals["radial_reconstruction_relative_rms"], 0, atol=2e-12)


def test_off_grid_faraday_diagnostic_recovers_hall_projection_residual(gap):
    """Check Hall's non-polynomial curl for a constant-alpha twist."""
    xp = get_array_module()
    alpha = 0.02
    state = xp.asarray(
        np.linalg.lstsq(
            gap.alpha_operator.to_matrix(), np.full(gap.segments["psi"].size, alpha), rcond=None
        )[0]
    )

    def exact_rate(mu):
        # K_theta=-alpha*M*sin(theta)/a², E_phi=-etaH*b_r*K_theta.
        return (
            2
            * 0.03
            * alpha
            * gap.dipole_moment
            / gap.inner_radius**3
            * (1 - 3 * mu**2 - 6 * mu**4)
            / (1 + 3 * mu**2) ** 1.5
        )

    # Independent Legendre projection of the analytic curl, not the
    # model's evolution/Helmholtz operators. The unresolved modes
    # deliberately give a nonzero diagnostic residual.
    mu, weights = roots_legendre(120)
    rate = np.zeros(gap.state_shape)
    for index in np.flatnonzero(gap.basis.m == 0):
        n = int(gap.basis.n[index])
        rate[index] = (2 * n + 1) / 2 * np.dot(weights, exact_rate(mu) * Legendre.basis(n)(mu))
    mu, weights = roots_legendre(2 * gap.basis.max_degree + 7)
    represented = sum(
        rate[index] * Legendre.basis(int(gap.basis.n[index]))(mu)
        for index in np.flatnonzero(gap.basis.m == 0)
    )
    expected = np.sqrt(
        np.dot(weights, (represented - exact_rate(mu)) ** 2) / np.dot(weights, exact_rate(mu) ** 2)
    )
    assert expected > 0.01
    curl_rms = np.sqrt(np.dot(weights, exact_rate(mu) ** 2) / weights.sum())
    rate_rms = np.sqrt(np.dot(weights, represented**2) / weights.sum())
    for step in (1e-3, 5e-4):
        residual = sheet_faraday_residual(gap, state, xp.asarray(rate), derivative_step=step)
        assert residual["relative_rms"] == pytest.approx(expected, rel=2e-9)
        assert residual["curl_rms_T_per_s"] == pytest.approx(curl_rms, rel=2e-9, abs=0)
        assert residual["Br_rate_rms_T_per_s"] == pytest.approx(rate_rms, rel=2e-12, abs=0)
        assert residual["residual_rms_T_per_s"] == pytest.approx(
            expected * curl_rms, rel=2e-9, abs=0
        )


@pytest.mark.parametrize("polarity", [-1, 1])
def test_axisymmetric_patch_field_has_exact_ampere_current(polarity):
    """Differentiate b for unequal, globally balanced cap currents."""
    xp = get_array_module()
    segments = dipole_gap_segments(
        [0, 0.2, 0.5, 0.7, 1],
        [0, 360],
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=polarity * 8e15,
    )
    gap = DipoleGap(
        segments,
        SHBasis(2, 0),
        gauss_legendre_grid(8),
        [6.5e6, 13e6],
        current_quadrature_order=24,
        radial_quadrature_order=4,
        include_junction_current=True,
    )
    states = np.random.default_rng(816).normal(size=(gap.state_shape[0], 3)) * 1e-9
    states[: gap.basis.coefficient_count] = 0
    states = xp.asarray(states)
    endpoints = np.asarray(segments["endpoint_theta"])
    theta = endpoints[0, :, None] + (endpoints[1] - endpoints[0])[:, None] * [0.17, 0.51, 0.83]
    theta = np.deg2rad(theta.reshape(-1))
    radius = float(segments["dipole_moment"]) / np.repeat(segments["psi"], 3) * np.sin(theta) ** 2
    step = 2e-4

    def field(r, t):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.zeros_like(t))
        return np.asarray(gap._current_field_operator(grid, r)(states))[2]

    curl_r = np.zeros((theta.size, 3))
    curl_theta = np.zeros_like(curl_r)
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        t = theta + offset * step
        r = radius * (1 + offset * step)
        curl_r += weight * np.sin(t)[:, None] * field(radius, t)
        curl_theta -= weight * r[:, None] * field(r, theta)
    current = np.stack(
        (
            curl_r / (12 * step * MU0 * radius * np.sin(theta))[:, None],
            curl_theta / (12 * step * MU0 * radius**2)[:, None],
            np.zeros_like(curl_r),
        )
    )
    expected = dipole_segment_current_operator(segments, radius, np.rad2deg(theta), 0)(
        gap.alpha_operator(states)
    )
    np.testing.assert_allclose(current, expected, rtol=2e-8, atol=1e-20)


@pytest.mark.parametrize("include_junction_current", [False, True])
def test_axisymmetric_evolution_satisfies_integrated_ribbon_induction(include_junction_current):
    """Check retained current modes against independent line geometry.

    Pointwise ribbon residuals need not vanish in a finite space.
    Their integral against each retained F must vanish. This test uses
    neither the energy matrix nor a volume boundary-work expression.
    """
    xp = get_array_module()
    segments = _segments(flux_count=3, longitude_count=1)
    grid = dipole_boundary_grid(segments, 32, 1)
    gap = DipoleGap(
        segments,
        SHBasis(6, 0),
        grid,
        [6.5e6, 13e6],
        current_quadrature_order=32,
        radial_quadrature_order=4,
        include_junction_current=include_junction_current,
    )
    boundary = gap.boundary_operators(xp.full(grid.size, 1e-18))
    ops = gap.evolution_operators(pointwise_component_map(_resistance(grid)[1:, 1:]), boundary)
    state = xp.asarray(np.random.default_rng(450).normal(size=gap.state_shape) * 1e-9)
    rate = ops["state"](state)
    voltage = xp.linalg.solve(
        boundary["admittance"].to_matrix(), boundary["current_moments"](gap.outer_field(state))
    )
    a, R, M = gap.inner_radius, gap.outer_radius, gap.dipole_moment
    edges = np.asarray(segments["flux_edges"])
    indices = np.asarray(segments["segment_indices"])[..., 0]
    alpha = np.asarray(gap.alpha_operator(rate))
    # Each column is an admissible current test, with zero radial field.
    trials = np.eye(gap.state_shape[0])[:, gap.basis.coefficient_count :] * 1e-9
    trial_alpha = np.asarray(gap.alpha_operator(xp.asarray(trials)))
    nodes, weights = roots_legendre(48)
    flux_work, electric_work = [], []
    for branch in (0, 1):
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            closed = lo >= a / R
            if closed and branch == 1:
                continue  # A closed line is one N-to-S segment, not two.
            endpoint_radius = a if closed else R
            # Integrate in endpoint cosine to resolve apex square roots.
            c0, c1 = np.sqrt(1 - np.array([hi, lo]) * endpoint_radius / a)
            cosine = (c0 + c1 + (c1 - c0) * nodes) / 2
            f = a / endpoint_radius * (1 - cosine**2)
            df = a / endpoint_radius * cosine * (c1 - c0) * weights
            mu_I = np.sqrt(1 - f)
            mu_start = mu_I if branch == 0 else -mu_I
            mu_end = -mu_I if closed else (-cosine if branch else cosine)
            theta = np.rad2deg(np.arccos(np.stack((mu_start, mu_end))))
            radii = np.broadcast_to([[a], [endpoint_radius]], theta.shape).ravel()
            endpoints = SphericalGrid(theta=theta.ravel(), phi=np.zeros(theta.size))
            field, _ = gap.field_operators(endpoints, radii)
            below = gap.basis.surface_gradient_operator(endpoints)(
                gap.inner_Br_operator(state) / xp.asarray(gap.basis.n)
            )
            jump = field(state)[1:] - below
            K = xp.stack((-jump[1], jump[0])) / MU0
            sheet_E = xp.einsum("cdp,dp->cp", _resistance(endpoints)[1:, 1:], K)
            outer_E = -xp.einsum(
                "cpk,k->cp",
                gap.voltage_basis.surface_gradient_array(endpoints) / R,
                gap.voltage_embedding(voltage),
            )
            E_theta = np.asarray(xp.where(xp.asarray(radii == a)[None], sheet_E, outer_E)[0])
            angle = np.deg2rad(endpoints.theta)
            covectors = (E_theta * radii**2 / (2 * M * np.sin(angle) * np.cos(angle))).reshape(
                2, -1
            )
            # F=mu0*M/a*integral_0^f alpha df, integrated exactly in
            # each constant-alpha patch, without the field evaluator.
            widths = np.minimum(np.maximum(f[:, None] - edges[:-1], 0), np.diff(edges))
            Fdot = MU0 * M / a * (widths @ alpha[indices[branch]])
            Ftest = MU0 * M / a * (widths @ trial_alpha[indices[branch]])
            if include_junction_current and closed:
                Fdot += a * np.asarray(gap.junction_amplitude_operator(rate))[0]
                Ftest += a * np.asarray(gap.junction_amplitude_operator(xp.asarray(trials)))
            J = a**2 / (M * f**2) * (mu_start - mu_end)
            orientation = -1 if branch else 1
            measure = orientation * M / a * df
            flux_work.append(Ftest.T @ (measure * J * Fdot))
            electric_work.append(Ftest.T @ (measure * (covectors[0] - covectors[1])))
    actual, expected = np.sum(flux_work, axis=0), np.sum(electric_work, axis=0)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-10


@pytest.mark.parametrize("include_junction_current", [False, True])
def test_axisymmetric_current_energy_matches_independent_volume_integral(include_junction_current):
    """Integrate b² in r and cos(theta), not in field-line variables."""
    xp = get_array_module()
    segments = _segments(flux_count=2, longitude_count=1)
    gap = DipoleGap(
        segments,
        SHBasis(2, 0),
        gauss_legendre_grid(8),
        [6.5e6, 13e6],
        current_quadrature_order=32,
        radial_quadrature_order=4,
        include_junction_current=include_junction_current,
    )
    states = np.random.default_rng(384).normal(size=(gap.state_shape[0], 2)) * 1e-9
    states[: gap.basis.coefficient_count] = 0
    nodes, weights = roots_legendre(48)
    flux = np.asarray(segments["flux_edges"])
    edges = np.sort(gap.inner_radius / flux[flux >= 0.5])
    radii, theta, volume = [], [], []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        # The sheet's latitude extent vanishes as sqrt(R-r) at the
        # apex. Integrate in s=sqrt(R-r), retaining spherical volume,
        # so this independent quadrature resolves that endpoint.
        s0, s1 = np.sqrt(gap.outer_radius - np.array([upper, lower]))
        s = (s0 + s1 + (s1 - s0) * nodes) / 2
        for radius, dr in zip(gap.outer_radius - s**2, s * (s1 - s0) * weights, strict=True):
            limit = gap.inner_radius / radius
            mu_edges = np.sqrt(1 - np.r_[flux[flux < limit], limit] / limit)[::-1]
            mu_edges = np.r_[-mu_edges[:0:-1], mu_edges]
            mu = (
                (mu_edges[:-1, None] + mu_edges[1:, None]) + np.diff(mu_edges)[:, None] * nodes
            ) / 2
            dmu = np.diff(mu_edges)[:, None] * weights / 2
            theta.append(np.rad2deg(np.arccos(mu.reshape(-1))))
            radii.append(np.full(mu.size, radius))
            volume.append((2 * np.pi / MU0 * radius**2 * dr * dmu).reshape(-1))
    theta = np.concatenate(theta)
    grid = SphericalGrid(theta=theta, phi=np.zeros_like(theta))
    field = np.asarray(
        gap._current_field_operator(grid, np.concatenate(radii))(xp.asarray(states))
    )
    expected = np.einsum("cpi,p,cpj->ij", field, np.concatenate(volume), field)
    actual = states.T @ np.asarray(gap.energy_metric(states))
    np.testing.assert_allclose(actual, expected, rtol=2e-9)


def test_current_diagnostic_uses_one_sided_curl_at_radial_cell_edges():
    """Check the volume-current diagnostic against the full-field curl.

    All three diagnostic radii coincide with cell edges. The field is
    continuous there, but its radial derivative has one-sided traces.
    Use the outward trace for BOTH current components, consistently
    with the magnetic reconstruction's radial interpolation. Random
    states include both normal fields, whose curls must cancel here.
    """
    xp = get_array_module()
    a, R, M = 6.5e6, 13e6, 8e15
    gap = DipoleGap(
        DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=M),
        SHBasis(4, 1),
        gauss_legendre_grid(7),
        np.linspace(a, R, 21),
        current_quadrature_order=16,
        radial_quadrature_order=4,
        outer_normal="dynamic",
    )
    states = xp.asarray(np.random.default_rng(419).normal(size=(gap.state_shape[0], 2)) * 1e-9)
    diagnostic = current_reconstruction_residuals(gap, states, order=8, derivative_step=3e-5)
    projection, perpendicular = [], []
    for radius in diagnostic["radii_m"]:
        assert radius in gap.shell_edges
        flux = np.r_[
            (a / R) * np.array([0.15, 0.5, 0.85, 0.98]),
            a / R + (a / radius - a / R) * np.array([0.15, 0.5, 0.85]),
        ]
        mu = np.sqrt(1 - flux * radius / a)
        theta, phi = np.meshgrid(np.arccos(np.r_[-mu, mu]), np.arange(3) * 2 * np.pi / 3)
        theta, phi = theta.ravel(), phi.ravel()
        h, angle_step = radius * 1e-5, 1e-5
        r_sample = np.full((13, theta.size), radius)
        theta_sample = np.broadcast_to(theta, r_sample.shape).copy()
        phi_sample = np.broadcast_to(phi, r_sample.shape).copy()
        r_sample[:5] += np.arange(5)[:, None] * h
        theta_sample[5:9] += np.array([-2, -1, 1, 2])[:, None] * angle_step
        phi_sample[9:13] += np.array([-2, -1, 1, 2])[:, None] * angle_step
        samples = SphericalGrid(theta=np.rad2deg(theta_sample), phi=np.rad2deg(phi_sample))
        B = np.asarray(gap.field_operator(samples, r_sample.ravel())(states)).reshape(
            3, 13, theta.size, states.shape[-1]
        )
        dr_rB = np.einsum(
            "s,spt,cspt->cpt",
            np.array([-25, 48, -36, 16, -3]) / (12 * h),
            r_sample[:5, :, None],
            B[:, :5],
        )
        weights = np.array([1, -8, 8, -1]) / (12 * angle_step)
        dtheta_B = np.einsum("s,cspt->cpt", weights, B[:, 5:9])
        dphi_B = np.einsum("s,cspt->cpt", weights, B[:, 9:13])
        dtheta_sinB = np.einsum("s,sp,cspt->cpt", weights, np.sin(theta_sample[5:9]), B[:, 5:9])
        sine = np.sin(theta)[:, None]
        current = np.stack(
            (
                (dtheta_sinB[2] - dphi_B[1]) / sine,
                dphi_B[0] / sine - dr_rB[2],
                dr_rB[1] - dtheta_B[0],
            )
        ) / (MU0 * radius)
        grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
        exact = np.asarray(gap.current_operator(grid, radius)(states))
        direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        direction /= np.linalg.norm(direction, axis=0)
        transverse = current - direction[..., None] * np.sum(
            direction[..., None] * current, axis=0
        )
        projection.append(
            np.linalg.norm(current - exact, axis=(0, 1)) / np.linalg.norm(exact, axis=(0, 1))
        )
        perpendicular.append(
            np.linalg.norm(transverse, axis=(0, 1)) / np.linalg.norm(current, axis=(0, 1))
        )
    np.testing.assert_allclose(diagnostic["projection_relative_rms"], projection, rtol=2e-7)
    np.testing.assert_allclose(diagnostic["perpendicular_relative_rms"], perpendicular, rtol=2e-7)
