"""Physical identities of interface-aligned regular upper potentials."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.math import LinearMap
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_rule
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    harmonic_potential_field,
    interface_potential_traces,
    lower_boundary_potential_field,
    lower_interface_traces,
    potential_energy_pairings,
    potential_harmonics,
    regional_refinement_traces,
    scalar_jump_energy,
    scalar_jump_energy_density,
    scalar_jump_field,
    scalar_jump_normal_field,
    sheet_potential_energy,
    spherical_sheet_normal_field,
)
from scripts.tools.check_igrf_loaded import energy_resolution
from scripts.tools.check_igrf_source_solve import spherical_arrays

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_scalar_normal_quadrature_rejects_a_rounded_coincidence():
    """Never turn a failed singular quadrature into NaN evidence."""
    point = np.array([0.0, 0.0, 1.0])
    with pytest.raises(FloatingPointError, match="Coincident source"):
        scalar_jump_normal_field(
            point, np.zeros(1), np.zeros((3, 1)), point[None], np.zeros((1, 1)), np.ones(1)
        )


@pytest.mark.parametrize("radial_factor", [0.6, 1.4, 2.2])
def test_scalar_jump_volume_field_matches_solid_harmonics(radial_factor):
    """Check components, both sides, scalar gauge and Taylor addback."""
    radius = 1.7
    z, wz = roots_legendre(64)
    phi = np.arange(128) * 2 * np.pi / 128
    points = radius * np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(wz, len(phi)) * radius**2 * 2 * np.pi / len(phi)
    basis = SHBasis(4, 4, legendre_method="scipy")
    ell = np.asarray(basis.n)
    source_values = spherical_arrays(points, basis, include_gradient=False)[2]
    direction = np.array([0.3, -0.4, np.sqrt(0.75)])
    origin = radius * direction
    point = radial_factor * origin
    _, n, Y, G = spherical_arrays(point[None], basis)
    if radial_factor > 1:
        factor = ell / (2 * ell + 1) / (radius * radial_factor ** (ell + 2))
        expected = (G[0] - n[0, :, None] * ((ell + 1) * Y[0])) * factor
    else:
        factor = -(ell + 1) / (2 * ell + 1) * radial_factor ** (ell - 1) / radius
        expected = (G[0] + n[0, :, None] * (ell * Y[0])) * factor
    _, _, value, gradient = spherical_arrays(origin[None], basis)
    for slope in (np.zeros_like(gradient[0]), gradient[0] / radius + direction[:, None]):
        actual = scalar_jump_field(
            point,
            points,
            source_values + 19.0,
            weights,
            reference_point=origin,
            value=value[0] + 19.0,
            gradient=slope,
        )
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize("with_gradient", [False, True])
@pytest.mark.parametrize("batch_size", [1, 13, 100])
def test_scalar_energy_kernel_action_matches_explicit_pair_differences(with_gradient, batch_size):
    """Check the accelerated assembly on an arbitrary surface rule."""
    rng = np.random.default_rng(42)
    points = rng.normal(size=(37, 3))
    points *= 1.7 / np.linalg.norm(points, axis=1)[:, None]
    weights = rng.uniform(0.1, 0.5, len(points))
    values = rng.normal(size=(len(points), 6))
    values[:, 0] = 3.0
    gradient = rng.normal(size=(len(points), 3, 6)) if with_gradient else None
    if with_gradient:
        gradient[:, :, 0] = 0
    expected = np.zeros((6, 6))
    for i, point in enumerate(points):
        selected = np.arange(len(points)) != i
        offset = points[selected] - point
        chord = np.linalg.norm(offset, axis=1) / 1.7
        kernel = weights[i] * weights[selected] * (chord**-3 + 0.25 / chord) / (8 * np.pi * 1.7**3)
        difference = values[selected] - values[i]
        expected += difference.T @ (kernel[:, None] * difference)
        if with_gradient:
            tangent = offset @ gradient[i]
            expected -= tangent.T @ (kernel[:, None] * tangent)
    if with_gradient:
        expected += 1.7 / 5 * np.einsum("pci,pcj,p->ij", gradient, gradient, weights)
    actual = scalar_jump_energy(points, weights, values, gradient=gradient, batch_size=batch_size)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_array_equal(actual[0], np.zeros(6))


def test_empty_closed_refinement_retains_the_original_space():
    """The unrefined control adds no scalar or current columns."""
    labels = np.array([[1.1, 0.3, 1], [1.3, 1.7, 1]])
    legs = np.array([0, 1])
    _, jac = sphere(labels, legs)
    value, gradient = regional_refinement_traces(
        labels,
        np.zeros(2, int),
        legs,
        jac,
        knots=[],
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=3,
    )
    assert value.shape == (2, 0)
    assert gradient.shape == (2, 3, 0)


def test_closed_knot_refinement_has_an_independent_scalar_gradient_and_no_cap_load():
    """Check independent scalar derivatives in both chart directions."""
    labels = np.array([[1.1, 0.3, 1], [1.3, 1.7, 1], [1.4, 2.4, 1]])
    legs = np.array([0, 1, 0])
    options = dict(knots=[0.875, 0.9375], radial_degree=5, radial_intervals=4, longitude_degree=3)

    def evaluate(q, regions):
        _, jac = sphere(q, legs)
        return regional_refinement_traces(q, regions, legs, jac, **options)

    value, gradient = evaluate(labels, np.zeros(3, int))
    _, jac = sphere(labels, legs)
    for axis in (0, 1):
        offset = np.eye(3)[axis] * 1e-6
        derivative = (
            evaluate(labels + offset, np.zeros(3, int))[0]
            - evaluate(labels - offset, np.zeros(3, int))[0]
        ) / 2e-6
        np.testing.assert_allclose(
            np.einsum("pc,pck->pk", jac[:, axis], gradient), derivative, atol=2e-8
        )
    cap_value, cap_gradient = evaluate(labels, np.ones(3, int))
    np.testing.assert_array_equal(cap_value, np.zeros_like(value))
    np.testing.assert_array_equal(cap_gradient, np.zeros_like(gradient))


@pytest.mark.parametrize(
    "knots", [[0.875, 0.9375], [0.125, 0.375, 0.625, 0.875], [0.0625, 0.03125], [0.9375, 0.875]]
)
def test_closed_knot_refinement_is_the_full_nested_spline_space(knots):
    """Knot insertion spans the fine spline space, without fitting."""
    from scipy.interpolate import BSpline

    mu = np.linspace(0.01, 0.99, 200)
    angle = np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))
    labels = np.column_stack((angle, np.zeros(len(mu)), np.ones(len(mu))))
    legs = np.zeros(len(mu), int)
    _, jac = sphere(labels, legs)
    values, _ = regional_refinement_traces(
        labels,
        legs,
        legs,
        jac,
        knots=knots,
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=0,
    )
    old_knots = np.r_[np.zeros(5), np.linspace(0, 1, 5), np.ones(5)]
    old = BSpline(old_knots, np.eye(9), 5)(mu)[:, 2:-2]
    fine_knots = np.sort(np.r_[old_knots, knots])
    fine = BSpline(fine_knots, np.eye(9 + len(knots)), 5)(mu)[:, 2:-2]
    enlarged = np.column_stack((old, values[:, : len(knots)]))
    coordinates, _, rank, _ = np.linalg.lstsq(enlarged, fine, rcond=None)
    assert rank == fine.shape[1]
    # Measure the identity against the whole basis norm: individual
    # zero entries are recovered by cancellation in this basis change.
    assert np.linalg.norm(enlarged @ coordinates - fine) / np.linalg.norm(fine) < 1e-12


def test_closed_knot_refinement_preserves_endpoint_value_and_gradient():
    """Leave both interface transmission traces unchanged."""
    labels = np.array([[0, 0.3, 1], [np.pi / 2, 1.7, 1]] * 2)
    legs = np.repeat([0, 1], 2)
    _, jac = sphere(labels, legs)
    value, gradient = regional_refinement_traces(
        labels,
        np.zeros(4, int),
        legs,
        jac,
        knots=[0.0625, 0.375, 0.875, 0.9375],
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=3,
    )
    np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(gradient, 0)


def test_closed_refinement_surface_current_adds_no_fac():
    """Independently differentiate K=n cross grad(chi) on the sphere."""
    labels = np.array([[1.1, 0.3, 1], [1.3, 1.7, 1], [1.4, 2.4, 1]])
    legs = np.array([0, 1, 0])

    def current(q):
        points, jac = sphere(q, legs)
        _, gradient = regional_refinement_traces(
            q,
            np.zeros(3, int),
            legs,
            jac,
            knots=[0.875, 0.9375],
            radial_degree=5,
            radial_intervals=4,
            longitude_degree=3,
        )
        return np.cross(points[..., None] / OUTER, gradient, axis=1)

    _, jac = sphere(labels, legs)
    dual = np.linalg.solve(jac @ jac.transpose(0, 2, 1), jac)
    divergence = np.zeros((len(labels), 28))
    for axis in (0, 1):
        offset = np.eye(3)[axis] * 2e-6
        derivative = (current(labels + offset) - current(labels - offset)) / 4e-6
        divergence += np.einsum("pc,pck->pk", dual[:, axis], derivative)
    np.testing.assert_allclose(divergence, 0, atol=1e-7)


def sphere(labels, legs):
    """Exact hemisphere chart independent of traced IGRF geometry."""
    a, v = labels[:, :2].T
    sign = 1 - 2 * legs
    n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), sign * np.sin(a)))
    ja = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), sign * np.cos(a)))
    jv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros(len(a))))
    return OUTER * n, OUTER * np.stack((ja, jv), axis=1)


@pytest.mark.parametrize("radius", [0.7, 2.3])
def test_gradient_projection_recovers_a_cartesian_dipole_without_a_scalar_gauge(radius):
    """Integration by parts includes physical area and gradient units.

    chi=z/r plus any constant has the Cartesian surface gradient
    (ez-nz*n)/r. Its only nonzero mean-free coefficient is Y10.
    No sampled scalar gauge is needed by the projection.
    """
    basis = SHBasis(5, 5, legendre_method="scipy")
    z, weights = roots_legendre(20)
    longitude = np.arange(24) * 2 * np.pi / 24
    n = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(longitude),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(longitude),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(weights, 24) * 2 * np.pi / 24 * radius**2
    gradient = (np.array([0, 0, 1]) - n[:, 2, None] * n) / radius
    ell = np.asarray(basis.n)
    actual = potential_harmonics(radius * n, weights, gradient, basis, batch_size=73)
    expected = ((ell == 1) & (np.asarray(basis.m) == 0)).astype(float)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-15)


def test_potential_projection_has_no_gauge_leakage_on_inexact_quadrature():
    """Give a constant zero field, even with imperfect area weights."""
    z, w = roots_legendre(12)
    longitude = np.arange(32) * 2 * np.pi / 32
    n = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(longitude),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(longitude),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(w, 32) * 2 * np.pi / 32 * OUTER**2
    weights *= 1 + 1e-7 * n[:, 2]
    gradient = (np.eye(3)[None] - n[..., None] * n[:, None]) / OUTER
    # Batched potentials: three coordinate functions, and three large
    # constant gauges. Only the physical gradients define their fields.
    gradient = np.stack((gradient, np.zeros_like(gradient)), axis=-1)
    basis = SHBasis(5, 5, legendre_method="scipy")
    C = potential_harmonics(OUTER * n, weights, gradient, basis)
    np.testing.assert_array_equal(C[..., 1], 0)
    B = harmonic_potential_field(np.array([[0.3, 0.4, 0.5]]), basis, C[..., 0])
    np.testing.assert_allclose(B[0], np.eye(3) / OUTER, atol=1e-7)


@pytest.mark.parametrize("radius", [0.7, 2.3])
def test_direct_sheet_normal_field_matches_all_harmonics_and_component_axes(radius):
    """Independent Biot--Savart evaluation of the scalar jump spectrum.

    Polar quadrature is centered on a rotated observation, not on a
    harmonic pole. The l=1 subtraction is evaluated at the same point;
    its analytic normal field there is zero. No B_n data enter the sum.
    """
    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    normal = np.array([0.3, -0.4, np.sqrt(0.75)])
    e1 = np.cross(normal, [0, 0, 1])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    z, w = roots_legendre(32)
    angle = (z + 1) * np.pi / 2
    longitude = np.arange(48) * 2 * np.pi / 48
    directions = (
        np.cos(angle)[:, None, None] * normal
        + np.sin(angle)[:, None, None]
        * (np.cos(longitude)[None, :, None] * e1 + np.sin(longitude)[None, :, None] * e2)
    ).reshape(-1, 3)
    positions = radius * directions
    weights = np.repeat(w * np.sin(angle), 48) * np.pi / 2 * 2 * np.pi / 48 * radius**2
    gradient = spherical_arrays(positions, basis)[3] / radius
    _, _, Y, G = spherical_arrays((radius * normal)[None], basis)
    expected = -ell * (ell + 1) / (radius * (2 * ell + 1)) * Y[0]
    actual = spherical_sheet_normal_field(
        radius * normal, positions, gradient, G[0] / radius, weights
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)
    # The same operation handles one field and arbitrary batch axes.
    single = spherical_sheet_normal_field(
        radius * normal, positions, gradient[..., 3], G[0, :, 3] / radius, weights
    )
    np.testing.assert_allclose(single, expected[3], atol=2e-12)
    batched = spherical_sheet_normal_field(
        radius * normal,
        positions,
        gradient.reshape(-1, 3, 5, 7),
        G[0].reshape(3, 5, 7) / radius,
        weights,
    )
    np.testing.assert_allclose(batched, expected.reshape(5, 7), rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("radius", [0.7, 2.3])
def test_surface_energy_converges_to_independent_solid_harmonic_energy(radius):
    """The Green form includes the ball, exterior and all cross terms.

    The exact eigenvalue follows from radial solid-harmonic integration,
    not from the sampled kernel. The weakly singular product quadrature
    is third order for these smooth fields; it is not claimed exact.
    """
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(941)
    amplitudes = rng.normal(size=(len(ell), 4))
    amplitudes[:, -1] = 0  # Arbitrary constant scalar gauge: no field.
    metric = 4 * np.pi * radius * ell * (ell + 1) / (2 * ell + 1) ** 2
    exact = amplitudes.T @ (metric[:, None] * amplitudes)
    errors = []
    for order in (12, 24):
        z, w = roots_legendre(order)
        phi = np.arange(2 * order) * np.pi / order
        n = np.stack(
            np.broadcast_arrays(
                np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
                np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
                z[:, None],
            ),
            axis=-1,
        ).reshape(-1, 3)
        weights = np.repeat(w, 2 * order) * radius**2 * np.pi / order
        gradient = spherical_arrays(radius * n, basis)[3] @ amplitudes / radius
        actual = sheet_potential_energy(radius * n, weights, gradient, batch_size=97)
        np.testing.assert_allclose(actual, actual.T, atol=2e-13)
        np.testing.assert_array_equal(actual[-1], 0)
        assert np.linalg.eigvalsh(actual[:3, :3])[0] > 0
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
        contracted = sheet_potential_energy(
            radius * n, weights, gradient @ np.ones((4, 1)), batch_size=139
        )
        np.testing.assert_allclose(contracted[0, 0], np.sum(actual), rtol=3e-14)
    assert errors[1] < errors[0] / 7
    assert errors[1] < 8e-4


@pytest.mark.parametrize("subtract_tangent", [False, True])
def test_scalar_difference_energy_and_tangent_subtraction(subtract_tangent):
    """Two exact integral identities, with distinct quadrature errors.

    Neither a positive form nor a local singularity subtraction alone
    certifies resolution. Check both against independent solid harmonics
    with arbitrary mixtures, their cross terms and scalar gauges.
    """
    radius = 1.3
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    amplitudes = np.random.default_rng(942).normal(size=(len(ell), 3))
    metric = 4 * np.pi * radius * ell * (ell + 1) / (2 * ell + 1) ** 2
    exact = amplitudes.T @ (metric[:, None] * amplitudes)
    errors = []
    for order in (12, 24):
        z, w = roots_legendre(order)
        phi = np.arange(2 * order) * np.pi / order
        n = np.stack(
            np.broadcast_arrays(
                np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
                np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
                z[:, None],
            ),
            axis=-1,
        ).reshape(-1, 3)
        points = radius * n
        weights = np.repeat(w, 2 * order) * radius**2 * np.pi / order
        _, _, Y, G = spherical_arrays(points, basis)
        values, gradient = Y @ amplitudes, G @ amplitudes / radius
        actual = scalar_jump_energy(
            points, weights, values, gradient=gradient if subtract_tangent else None
        )
        shifted = scalar_jump_energy(
            points,
            weights,
            values + [0.8, -2.1, 4.9],
            gradient=gradient if subtract_tangent else None,
            batch_size=47,
        )
        np.testing.assert_allclose(actual, shifted, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(actual, actual.T, atol=2e-13)
        assert np.linalg.eigvalsh(actual)[0] > 0
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0] / (7 if subtract_tangent else 1.8)
    assert errors[1] < (2e-4 if subtract_tangent else 0.07)


def test_tangent_subtraction_adds_the_exact_local_integral():
    """The a/5 term is an analytic integral, not a stabilization."""
    z, w = roots_legendre(20)
    distance = z + 1
    # Integrate source azimuth analytically: integral cos(phi)^2=pi.
    # Tangent Taylor difference squared = |g_Omega|^2 sin(theta)^2.
    sine_squared = distance**2 * (1 - distance**2 / 4)
    for radius in (0.7, 2.3):
        value = radius / 8 * np.sum(w * sine_squared * (1 / distance**2 + 1 / 4))
        np.testing.assert_allclose(value, radius / 5, rtol=2e-15)


@pytest.mark.parametrize("radius", [0.7, 2.3])
def test_source_conforming_energy_density_includes_all_cross_terms(radius):
    """The l=1 density follows independently from the l=1,2 multipliers.

    For chi_i=q_i.dot(n), its local value is
    [chi_i*chi_j/15 + q_i.dot(q_j)/5]/a. Both hemispheres, a rotated
    observation and arbitrary gauges test the source-conforming rule.
    No target/source pair is omitted, softened or sampled twice.
    """
    angle, longitude = 0.63, 1.2
    normal = np.array(
        [np.cos(angle) * np.cos(longitude), np.cos(angle) * np.sin(longitude), np.sin(angle)]
    )
    amplitudes = np.random.default_rng(943).normal(size=(3, 4))
    amplitudes[:, -1] = 0
    gauge = np.array([0.8, -2.1, 4.9, 2.3])
    value = normal @ amplitudes
    exact = (np.outer(value, value) / 15 + amplitudes.T @ amplitudes / 5) / radius
    errors = []
    for order in (8, 16):
        labels, weight = endpoint_rule(angle, longitude, order=order)
        a, v = labels.T
        xy = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v)))
        actual = np.zeros_like(exact)
        for leg in (1, -1):
            positions = radius * np.column_stack((xy, leg * np.sin(a)))
            values = positions @ amplitudes / radius + gauge
            actual += scalar_jump_energy_density(
                radius * normal, value + gauge, positions, values, radius**2 * weight * np.cos(a)
            )
        np.testing.assert_array_equal(actual[-1], 0)
        np.testing.assert_allclose(actual, actual.T, atol=1e-15)
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0] / 100
    assert errors[1] < 1e-9


@pytest.mark.parametrize("radius", [0.7, 2.3])
@pytest.mark.parametrize("representation", ["array", "map", "blocks"])
def test_scalar_normal_field_matches_solid_harmonics_and_gradient_green_form(
    radius, representation
):
    """Check normal eigenvalues, signs, units and scalar gauges."""
    angle, longitude = 0.63, 1.2
    n = np.array(
        [np.cos(angle) * np.cos(longitude), np.cos(angle) * np.sin(longitude), np.sin(angle)]
    )
    point = radius * n
    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    amplitudes = np.random.default_rng(941).normal(size=(len(ell), 3))
    _, _, Y, G = spherical_arrays(point[None], basis)
    value, gradient = (Y @ amplitudes)[0], (G @ amplitudes)[0] / radius
    exact = -(Y * (ell * (ell + 1) / (radius * (2 * ell + 1)))) @ amplitudes
    errors = []
    for order in (4, 8, 16):
        q, w = endpoint_rule(angle, longitude, order=order)
        a, v = q.T
        xy = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v)))
        normal, from_gradient = np.zeros(3), np.zeros(3)
        for leg in (1, -1):
            points = radius * np.column_stack((xy, leg * np.sin(a)))
            _, _, Y, G = spherical_arrays(points, basis)
            values, gradients = Y @ amplitudes, G @ amplitudes / radius
            weights = radius**2 * w * np.cos(a)
            sources = values + [0.8, -2.1, 4.9]
            if representation != "array":
                block = sources[:, 1:] if representation == "blocks" else sources
                operator = LinearMap(
                    block.shape,
                    float,
                    matvec=lambda v, a=block: a @ v,
                    rmatvec=lambda v, a=block: a.T @ v,
                )
                sources = (sources[:, :1], operator) if representation == "blocks" else operator
            normal += scalar_jump_normal_field(
                point, value + [0.8, -2.1, 4.9], gradient, points, sources, weights
            )
            from_gradient += spherical_sheet_normal_field(
                point, points, gradients, gradient, weights
            )
        errors.append(np.linalg.norm(normal - exact[0]) / np.linalg.norm(exact))
        if order == 16:
            np.testing.assert_allclose(normal, from_gradient, rtol=2e-7, atol=2e-7)
    assert errors[-1] < errors[0] / 100
    assert errors[-1] < 1e-10


def test_lower_boundary_potential_preserves_sheet_current_and_zero_upper_trace():
    """The regular correction changes neither FAC nor the lower K."""
    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    direction = np.array([[0.3, 0.4, np.sqrt(0.75)], [-0.6, 0.5, np.sqrt(0.39)]])
    B = lower_boundary_potential_field(OUTER * direction, basis)
    np.testing.assert_allclose(
        B - direction[..., None] * np.einsum("pc,pck->pk", direction, B)[:, None], 0, atol=8e-16
    )
    B = lower_boundary_potential_field(INNER * direction, basis)
    _, n, Y, G = spherical_arrays(INNER * direction, basis)
    normal_factor = 1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1)
    below = (n[..., None] * Y[:, None] + G / ell) * normal_factor
    jump = np.cross(n, (B - below).transpose(2, 0, 1)).transpose(1, 2, 0)
    expected = -np.cross(
        n, (G * ((2 * ell + 1) / (ell * (ell + 1)))).transpose(2, 0, 1)
    ).transpose(1, 2, 0)
    np.testing.assert_allclose(jump, expected, atol=2e-15)
    point = np.array([[1.12, 0.18, 0.34]])
    h = 2e-5
    derivative = np.stack(
        [
            (
                lower_boundary_potential_field(point + h * e, basis)
                - lower_boundary_potential_field(point - h * e, basis)
            )
            / (2 * h)
            for e in np.eye(3)
        ],
        axis=1,
    )
    np.testing.assert_allclose(derivative, derivative.swapaxes(1, 2), atol=2e-8)
    np.testing.assert_allclose(np.einsum("piik->pk", derivative), 0, atol=2e-8)


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("shared_footprints", [False, True])
@pytest.mark.parametrize("hermite_traces", [False, True])
def test_lower_interface_gradient_differentiates_the_scalar_jump(
    logarithmic, shared_footprints, hermite_traces
):
    """Check both regional functions by independent differences."""
    labels = np.array([[0.13, 0.4, 1], [0.7, 2.1, 1], [1.2, 4.3, 1], [0.31, 1.2, 1]])
    regions, legs = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    _, jac = sphere(labels, legs)
    value, gradient = lower_interface_traces(
        labels,
        regions,
        legs,
        jac,
        radial_degree=2,
        longitude_degree=3,
        logarithmic=logarithmic,
        shared_footprints=shared_footprints,
        hermite_traces=hermite_traces,
    )
    scalar_only, omitted = lower_interface_traces(
        labels,
        regions,
        legs,
        None,
        radial_degree=2,
        longitude_degree=3,
        logarithmic=logarithmic,
        shared_footprints=shared_footprints,
        hermite_traces=hermite_traces,
        include_gradient=False,
    )
    np.testing.assert_array_equal(scalar_only, value)
    assert omitted is None
    h = 1e-5
    for direction in (0, 1):
        shifted = []
        for sign in (-1, 1):
            q = labels + sign * h * np.eye(3)[direction]
            _, j = sphere(q, legs)
            shifted.append(
                lower_interface_traces(
                    q,
                    regions,
                    legs,
                    j,
                    radial_degree=2,
                    longitude_degree=3,
                    logarithmic=logarithmic,
                    shared_footprints=shared_footprints,
                    hermite_traces=hermite_traces,
                )[0]
            )
        np.testing.assert_allclose(
            np.einsum("pc,pck->pk", jac[:, direction], gradient),
            (shifted[1] - shifted[0]) / (2 * h),
            atol=2e-8,
        )
    width = 3 * 7
    for row in range(len(labels)):
        active = (2 * regions[row] + legs[row]) * width
        np.testing.assert_array_equal(
            np.delete(value[row, : 4 * width], np.s_[active : active + width]), 0
        )


@pytest.mark.parametrize("logarithmic", [False, True])
def test_lower_interface_modes_preserve_transmission_conditions(logarithmic):
    """Potential and first derivative vanish at both footprint sides."""
    for region, angle in ((0, np.pi / 2), (1, 0.0)):
        labels = np.array([[angle, 0.7, 1], [angle, 2.1, 1]])
        legs = np.array([0, 1])
        # A nonsingular chart isolates the analytic boundary factors.
        jac = np.broadcast_to(np.eye(3)[:2], (len(labels), 2, 3))
        value, gradient = lower_interface_traces(
            labels,
            np.full(2, region),
            legs,
            jac,
            radial_degree=3,
            longitude_degree=2,
            logarithmic=logarithmic,
        )
        np.testing.assert_allclose(value, 0, atol=1e-28)
        np.testing.assert_allclose(gradient, 0, atol=1e-15)


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("shared_footprints", [False, True])
@pytest.mark.parametrize("hermite_traces", [False, True])
def test_lower_interface_has_shared_equatorial_value_and_gradient(
    logarithmic, shared_footprints, hermite_traces
):
    """The two closed legs are one belt, not separate boundary loads."""
    labels = np.array([[0, 0.7, 1], [0, 2.1, 1]])
    traces = []
    for leg in (0, 1):
        legs = np.full(2, leg)
        _, jac = sphere(labels, legs)
        traces.append(
            lower_interface_traces(
                labels,
                np.zeros(2, dtype=int),
                legs,
                jac,
                radial_degree=3,
                longitude_degree=2,
                logarithmic=logarithmic,
                shared_footprints=shared_footprints,
                hermite_traces=hermite_traces,
            )
        )
    np.testing.assert_allclose(traces[0][0], traces[1][0], atol=1e-15)
    np.testing.assert_allclose(traces[0][1], traces[1][1], atol=1e-15)


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("shared_footprints", [False, True])
def test_lower_interface_refinement_is_a_nested_space(logarithmic, shared_footprints):
    """Refinement adds modes without changing the retained fields."""
    labels = np.array([[0.13, 0.4, 1], [0.7, 2.1, 1], [1.2, 4.3, 1], [0.31, 1.2, 1]])
    regions, legs = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    _, jac = sphere(labels, legs)
    coarse, fine = [
        lower_interface_traces(
            labels,
            regions,
            legs,
            jac,
            radial_degree=p,
            longitude_degree=2,
            logarithmic=logarithmic,
            shared_footprints=shared_footprints,
        )
        for p in (2, 3)
    ]
    selected = np.concatenate(
        [i * 20 + np.arange(15) for i in range(4)] + [np.arange(80, fine[0].shape[1])]
    )
    for low, high in zip(coarse, fine, strict=True):
        np.testing.assert_array_equal(low, high[..., selected])


def test_local_lower_curvature_is_nested_and_differentiates_its_potential():
    """Knot refinement preserves values and their exact derivatives."""
    angle = np.linspace(0.01, np.pi / 2 - 0.01, 67)
    labels = np.column_stack((angle, np.full_like(angle, 0.7), np.ones_like(angle)))
    jac = np.broadcast_to(np.eye(3)[:2], (len(angle), 2, 3))
    for region in (0, 1):

        def trace(q, intervals, region=region):
            return lower_interface_traces(
                q,
                np.full(len(q), region),
                np.zeros(len(q), dtype=int),
                jac[: len(q)],
                radial_degree=5,
                longitude_degree=0,
                radial_intervals=intervals,
            )

        coarse, fine = trace(labels, 2), trace(labels, 4)
        # Each regional radial block has intervals + degree - 4 modes.
        coarse_block, fine_block = (
            slice(6 * region, 6 * region + 3),
            slice(10 * region, 10 * region + 5),
        )
        C = np.linalg.lstsq(fine[0][:, fine_block], coarse[0][:, coarse_block], rcond=None)[0]
        np.testing.assert_allclose(
            fine[0][:, fine_block] @ C, coarse[0][:, coarse_block], atol=1e-14
        )
        np.testing.assert_allclose(
            fine[1][..., fine_block] @ C, coarse[1][..., coarse_block], atol=2e-14
        )
        h = 1e-6
        derivative = (trace(labels + [h, 0, 0], 4)[0] - trace(labels - [h, 0, 0], 4)[0]) / (2 * h)
        np.testing.assert_allclose(fine[1][:, 0], derivative, atol=5e-9)


def test_local_lower_curvature_preserves_footprint_value_and_physical_slope():
    """Local cap splines start at s^4=x^2, not s^2=x."""
    for region, angle in ((0, np.pi / 2), (1, 0)):
        labels = np.array([[angle, 0.7, 1.0]])
        jac = np.eye(3)[:2][None]
        value, gradient = lower_interface_traces(
            labels,
            np.array([region]),
            np.array([0]),
            jac,
            radial_degree=5,
            longitude_degree=2,
            radial_intervals=4,
        )
        np.testing.assert_allclose(value, 0, atol=1e-28)
        np.testing.assert_allclose(gradient, 0, atol=1e-13)
    values = []
    for angle in (1e-4, 5e-5):
        labels = np.array([[angle, 0, 1.0]])
        _, gradient = lower_interface_traces(
            labels,
            np.array([1]),
            np.array([0]),
            np.eye(3)[:2][None],
            radial_degree=5,
            longitude_degree=0,
            radial_intervals=4,
        )
        # x=sin(angle)^2: use the physical-distance derivative.
        values.append(np.linalg.norm(gradient[:, 0] / (2 * np.sin(angle) * np.cos(angle))))
    assert values[1] / values[0] == pytest.approx(0.25, rel=0.003)


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("hermite_traces", [False, True])
def test_lower_footprint_traces_share_physical_value_and_slope(leg, hermite_traces):
    """Both square-root charts represent the same C1 function of radius.

    A flat (u,v) surface gives an independently known physical gradient.
    This checks the limiting
    value, transverse derivative, and derivative along the footprint.
    """
    v = np.array([0.3, 1.7, 4.1])
    m = 3
    width = 2 * m + 1
    F = np.column_stack(
        [np.ones(len(v))] + [f(k * v) for k in range(1, m + 1) for f in (np.cos, np.sin)]
    )
    Fv = np.column_stack(
        [np.zeros(len(v))]
        + [h for k in range(1, m + 1) for h in (-k * np.sin(k * v), k * np.cos(k * v))]
    )
    errors = []
    for epsilon in (1e-5, 1e-7):
        error = []
        for region in (0, 1):
            u = OUTER + (2 * region - 1) * epsilon
            angle = (
                np.arccos(np.sqrt(OUTER / u))
                if region
                else np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
            )
            labels = np.column_stack((np.full(len(v), angle), v, np.ones(len(v))))
            jac = np.zeros((len(v), 2, 3))
            jac[:, 0, 0] = (
                2 * OUTER * np.sin(angle) / np.cos(angle) ** 3
                if region
                else 2 * (OUTER - INNER) * np.sin(angle) * np.cos(angle)
            )
            jac[:, 1, 1] = 1
            values, gradients = lower_interface_traces(
                labels,
                np.full(len(v), region),
                np.full(len(v), leg),
                jac,
                radial_degree=2,
                longitude_degree=m,
                shared_footprints=True,
                hermite_traces=hermite_traces,
            )
            start = values.shape[1] - 4 * width + 2 * leg * width
            value, slope = (
                values[:, start : start + width],
                values[:, start + width : start + 2 * width],
            )
            gv, gs = (
                gradients[..., start : start + width],
                gradients[..., start + width : start + 2 * width],
            )
            error.extend(
                [
                    np.max(abs(value - F)),
                    np.max(abs(slope)),
                    np.max(abs(gv[:, 0])),
                    np.max(abs(gv[:, 1] - Fv)),
                    np.max(abs(gs[:, 0] - F / (OUTER - INNER))),
                    np.max(abs(gs[:, 1])),
                ]
            )
            np.testing.assert_array_equal(gv[:, 2], 0)
            np.testing.assert_array_equal(gs[:, 2], 0)
        errors.append(max(error))
    assert errors[1] < 0.011 * errors[0]
    assert errors[1] < 3e-6


@pytest.mark.parametrize("intervals", [None, 4, 8])
def test_hermite_trace_gauge_is_an_exact_partition_of_unity(intervals):
    """The omitted column is redundant by grad(1)=0, not a small SVD.

    Reconstruct its complement from footprint values and cap t^4.
    Both the scalar identity and its independently known derivative
    hold off grid, on every region and leg.
    """
    from scipy.interpolate import BSpline

    rng = np.random.default_rng(143)
    labels = np.column_stack(
        (rng.uniform(0.01, 1.56, 40), rng.uniform(0, 2 * np.pi, 40), np.ones(40))
    )
    regions = np.tile([0, 0, 1, 1], 10)
    legs = np.tile([0, 1, 0, 1], 10)
    jac = np.broadcast_to(np.eye(3)[:2], (40, 2, 3))
    value, gradient = lower_interface_traces(
        labels,
        regions,
        legs,
        jac,
        radial_degree=5,
        longitude_degree=2,
        radial_intervals=intervals,
        logarithmic=True,
        shared_footprints=True,
        hermite_traces=True,
    )
    if intervals is None:
        cap_coefficients = np.r_[1.0, np.zeros(5)]
    else:
        knots = np.r_[np.zeros(6), np.arange(1, intervals) / intervals, np.ones(6)]
        n = intervals + 5
        greville = np.array([np.mean(knots[i + 1 : i + 6]) for i in range(n)])
        cap_coefficients = np.linalg.solve(BSpline(knots, np.eye(n), 5)(greville), greville**4)[4:]
    width = 5
    block = len(cap_coefficients) * width
    coefficients = np.zeros(value.shape[1] + 1)
    for leg in (0, 1):
        coefficients[(2 + leg) * block + np.arange(len(cap_coefficients)) * width] = (
            cap_coefficients
        )
        coefficients[4 * block + 6 * width + 2 * leg * width] = 1
    coefficients = np.delete(coefficients, 4 * block)
    a = labels[:, 0]
    r = INNER + (OUTER - INNER) * np.sin(a) ** 2
    mu = np.sin(a) * np.sqrt(OUTER / r)
    dmu = INNER * np.sqrt(OUTER) * np.cos(a) / r**1.5
    omitted = np.where(regions == 0, 1 - 3 * mu**2 + 2 * mu**3, 0)
    omitted_gradient = np.zeros((40, 3))
    omitted_gradient[:, 0] = np.where(regions == 0, -6 * mu * (1 - mu) * dmu, 0)
    np.testing.assert_allclose(value @ coefficients + omitted, 1, atol=3e-14)
    np.testing.assert_allclose(gradient @ coefficients + omitted_gradient, 0, atol=3e-14)


def test_lower_logarithmic_trace_supplies_the_sheet_faraday_singularity():
    """Manufactured flat principal part: curl(E)=log(x)+3/2.

    With unit transverse resistance, chi=x^2 log(x)/2 gives
    E_y=dchi/dx. Its curl balances the specified normal magnetic rate.
    The electric field remains continuous as x tends to the footprint.
    """
    x = np.array([0.01, 0.005, 0.0025])

    def trace(x):
        angle = np.arcsin(np.sqrt(x))
        labels = np.column_stack((angle, np.zeros_like(x), np.ones_like(x)))
        jac = np.zeros((len(x), 2, 3))
        jac[:, 0, 0] = 2 * np.sqrt(x * (1 - x))
        jac[:, 1, 1] = 1
        return lower_interface_traces(
            labels,
            np.ones(len(x), dtype=int),
            np.zeros(len(x), dtype=int),
            jac,
            radial_degree=1,
            longitude_degree=0,
            logarithmic=True,
        )

    value, gradient = trace(x)
    np.testing.assert_allclose(value[:, -2], x**2 * np.log(x) / 2, rtol=2e-15)
    np.testing.assert_allclose(gradient[:, 0, -2], x * (np.log(x) + 0.5), rtol=2e-15)
    h = 1e-5 * x
    curl = (trace(x + h)[1][:, 0, -2] - trace(x - h)[1][:, 0, -2]) / (2 * h)
    normal_rate = -np.log(x) - 1.5
    np.testing.assert_allclose(normal_rate + curl, 0, atol=1e-9)


def test_exterior_scalar_identity_recovers_the_full_adapted_normal_field():
    """Combine a decaying multipole and a regular cusp surrogate."""
    basis = SHBasis(7, 7, legendre_method="scipy")
    point = OUTER * np.array([[0.3, 0.4, np.sqrt(0.75)], [-0.6, 0.5, np.sqrt(0.39)]])
    _, n, Y, G = spherical_arrays(point, basis)
    ell = np.asarray(basis.n)
    exterior = -n[..., None] * ((ell + 1) * Y)[:, None] / OUTER + G / OUTER
    regular = harmonic_potential_field(point, basis, np.eye(len(ell)))
    half = 0.17 * regular
    adapted = exterior + 2 * half - regular
    actual = np.einsum("pc,pck->pk", n, adapted)
    expected = 2 * np.einsum("pc,pck->pk", n, exterior + half) + Y / OUTER
    np.testing.assert_allclose(actual, expected, atol=2e-15)


def test_boundary_history_energy_check_rejects_roundoff_rank_without_changing_the_form():
    """Distinguish positive roundoff from different coordinate units."""
    H = np.array([[1.0, 1.0], [1.0, 1.0 + 2 * np.finfo(float).eps]])
    original = H.copy()
    assert np.linalg.eigvalsh(H)[0] > 0
    assert energy_resolution(H)["unresolved_coordinates"] == 1
    assert not energy_resolution(H)["numerically_resolved"]
    np.testing.assert_array_equal(H, original)
    assert energy_resolution(np.diag([1e-30, 1e30]))["numerically_resolved"]
    assert energy_resolution(np.array([[1.0, 0.2], [0.2, 1.0]]))["numerically_resolved"]


def test_lower_boundary_potential_energy_includes_the_regular_lower_ball():
    """Independent radial integration checks the whole magnetic metric.

    Check the lower self-energy AND its pairing with a regular upper
    multipole. Angular orthogonality is exact for individual modes.
    No boundary-work or time-evolution identity is used.
    """
    ell = np.arange(1, 13, dtype=float)
    norm = 4 * np.pi / (2 * ell + 1)
    z, w = roots_legendre(64)
    r = INNER + (OUTER - INNER) * (z[:, None] + 1) / 2
    weights = w[:, None] * (OUTER - INNER) / 2
    decaying = (INNER / r) ** (ell + 2)
    regular = (INNER / OUTER) ** (ell + 2) * (r / OUTER) ** (ell - 1)
    radial = decaying + ell / (ell + 1) * regular
    tangential = (regular - decaying) / (ell + 1)
    inner = 1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1)
    gap = norm * np.sum(weights * r**2 * (radial**2 + ell * (ell + 1) * tangential**2), axis=0)
    ball = norm * INNER**3 / ell * inner**2
    factor = 4 * np.pi * INNER**3 / (ell * (ell + 1))
    np.testing.assert_allclose(gap + ball, factor * inner, rtol=5e-14)
    upper = (r / OUTER) ** ell / r
    gap_cross = norm * np.sum(
        weights * r**2 * (radial * ell * upper + ell * (ell + 1) * tangential * upper), axis=0
    )
    ball_cross = norm * INNER**2 * inner * (INNER / OUTER) ** ell
    inner_regular = ell / INNER * (INNER / OUTER) ** ell
    np.testing.assert_allclose(gap_cross + ball_cross, factor * inner_regular, rtol=5e-14)


def test_interface_value_and_gradient_are_shared_without_a_penalty():
    """Both charts give identical scalar and vector interface traces."""
    v = np.array([0.17, 1.9, 4.1])
    labels = np.column_stack((np.zeros_like(v), v, np.zeros_like(v)))
    traces = []
    for leg in (0, 1):
        legs = np.full(len(v), leg)
        _, jac = sphere(labels, legs)
        traces.append(
            interface_potential_traces(labels, legs, jac, radial_degree=4, longitude_degree=3)
        )
    np.testing.assert_allclose(traces[0][0], traces[1][0], atol=1e-15)
    np.testing.assert_allclose(traces[0][1], traces[1][1], atol=2e-15)


def test_surface_gradient_matches_independent_scalar_differences():
    """The physical gradient differentiates the scalar in both axes."""
    labels = np.array([[0.1, 0.4, 0], [0.7, 2.1, 0], [1.2, 4.3, 0]])
    legs = np.array([0, 1, 0])
    _, jac = sphere(labels, legs)
    _, gradient = interface_potential_traces(
        labels, legs, jac, radial_degree=5, longitude_degree=3
    )
    h = 1e-5
    for direction in (0, 1):
        traces = []
        for sign in (-1, 1):
            shifted = labels + sign * h * np.eye(3)[direction]
            _, j = sphere(shifted, legs)
            traces.append(
                interface_potential_traces(shifted, legs, j, radial_degree=5, longitude_degree=3)[
                    0
                ]
            )
        derivative = (traces[1] - traces[0]) / (2 * h)
        np.testing.assert_allclose(
            np.einsum("pc,pck->pk", jac[:, direction], gradient), derivative, atol=2e-8
        )


def test_harmonic_continuation_and_energy_recover_uniform_fields():
    """Recover a known whole-ball field and its exact energy."""
    z, w = roots_legendre(20)
    mu = (z + 1) / 2
    v = np.arange(48) * 2 * np.pi / 48
    a, longitude = np.broadcast_arrays(np.arcsin(mu[:, None]), v)
    labels = np.tile(np.column_stack((a.ravel(), longitude.ravel(), np.zeros(a.size))), (2, 1))
    legs = np.repeat([0, 1], a.size)
    points, jac = sphere(labels, legs)
    _, gradient = interface_potential_traces(
        labels, legs, jac, radial_degree=4, longitude_degree=2
    )
    weights = np.tile(np.repeat(w / 2, len(v)) * 2 * np.pi / len(v) * OUTER**2, 2)
    basis = SHBasis(12, 12, legendre_method="scipy")
    # Common modes n_x,n_y and shared signed-mu=n_z.
    C = potential_harmonics(points, weights, gradient[..., [0, 1, 4]], basis)
    probes = np.array([[0.4, 0.2, 0.5], [-0.7, 0.3, -0.4], [0.2, -0.9, 0.7]])
    B = harmonic_potential_field(probes, basis, C)
    np.testing.assert_allclose(B, np.broadcast_to(np.eye(3) / OUTER, B.shape), atol=2e-13)
    normal = np.asarray(basis.n)[:, None] / OUTER * C
    H, cross = potential_energy_pairings(C, basis, normal)
    expected = np.eye(3) * 4 * np.pi * OUTER / 3
    np.testing.assert_allclose(H, expected, atol=2e-13)
    np.testing.assert_allclose(cross, expected, atol=2e-13)


def test_nontrivial_continuation_is_curl_free_and_solenoidal():
    """Check vacuum identities in Cartesian coordinates."""
    basis = SHBasis(8, 8, legendre_method="scipy")
    rng = np.random.default_rng(6)
    C = rng.normal(size=(basis.coefficient_count, 2)) / np.asarray(basis.n)[:, None] ** 2
    point = np.array([[0.3, -0.4, 0.7]])
    h = 1e-5
    derivative = np.stack(
        [
            (
                harmonic_potential_field(point + h * e, basis, C)
                - harmonic_potential_field(point - h * e, basis, C)
            )
            / (2 * h)
            for e in np.eye(3)
        ],
        axis=1,
    )[0]
    np.testing.assert_allclose(derivative, derivative.swapaxes(0, 1), atol=3e-10)
    np.testing.assert_allclose(np.trace(derivative, axis1=0, axis2=1), 0, atol=3e-10)


def test_enriched_space_retains_physical_harmonics_in_a_rotated_chart():
    """Retain physical SH functions independently of the chart."""
    labels = np.array([[0.03, 0.4, 0], [0.7, 2.1, 0], [1.2, 4.3, 0]])
    legs = np.array([0, 1, 0])
    points, jac = sphere(labels, legs)
    angle = 0.37
    rotation = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    points, jac = points @ rotation.T, jac @ rotation.T
    basis = SHBasis(5, 5, legendre_method="scipy")
    value, gradient = enriched_potential_traces(
        points, labels, legs, jac, basis, interface_order=3, longitude_degree=4
    )
    r, _, Y, G = spherical_arrays(points, basis)
    count = basis.coefficient_count
    np.testing.assert_array_equal(value[:, :count], Y)
    np.testing.assert_array_equal(gradient[..., :count], G / r[:, None, None])


def test_enriched_shapes_add_no_interface_value_or_gradient_jump():
    """Edge shapes leave the prescribed transmission law unchanged."""
    labels = np.array([[0.0, 0.4, 0], [0.0, 2.1, 0]])
    basis = SHBasis(3, 3, legendre_method="scipy")
    traces = []
    for leg in (0, 1):
        legs = np.full(len(labels), leg)
        points, jac = sphere(labels, legs)
        traces.append(
            enriched_potential_traces(
                points, labels, legs, jac, basis, interface_order=4, longitude_degree=3
            )
        )
        assert np.isfinite(traces[-1][0]).all()
        assert np.isfinite(traces[-1][1]).all()
        np.testing.assert_array_equal(traces[-1][0][:, basis.coefficient_count :], 0)
        np.testing.assert_array_equal(traces[-1][1][..., basis.coefficient_count :], 0)
    np.testing.assert_allclose(traces[0][0], traces[1][0], atol=1e-15)
    np.testing.assert_allclose(traces[0][1], traces[1][1], atol=1e-15)


def test_enriched_gradient_differentiates_the_same_scalar_trace():
    """Check both chart derivatives, including near the logarithm."""
    labels = np.array([[0.015, 0.4, 0], [0.7, 2.1, 0], [1.2, 4.3, 0]])
    legs = np.array([0, 1, 0])
    points, jac = sphere(labels, legs)
    basis = SHBasis(4, 4, legendre_method="scipy")
    _, gradient = enriched_potential_traces(
        points, labels, legs, jac, basis, interface_order=4, longitude_degree=3
    )
    h = 1e-6
    for direction in (0, 1):
        values = []
        for sign in (-1, 1):
            shifted = labels + sign * h * np.eye(3)[direction]
            x, j = sphere(shifted, legs)
            values.append(
                enriched_potential_traces(
                    x, shifted, legs, j, basis, interface_order=4, longitude_degree=3
                )[0]
            )
        expected = np.einsum("pc,pck->pk", jac[:, direction], gradient)
        np.testing.assert_allclose(
            (values[1] - values[0]) / (2 * h), expected, atol=1e-8, rtol=1e-7
        )
