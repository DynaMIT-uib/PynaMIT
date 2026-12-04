"""Independent checks of analytic dipole boundary-tail evaluation."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.math import as_linear_map, backend_context, get_array_module
from scipy.special import eval_jacobi, gammaln, roots_legendre
from scripts.tools.check_current_boundary import (
    _log_footprint_coefficients,
    _power_footprint_coefficients,
    current_boundary_potential,
    inner_current_singularities,
    outer_grazing_singularity,
    prepare_current_boundary_field,
)
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    dipole_current_log_coefficients,
    potential_trace_operators,
)
from scripts.tools.check_grazing_current import (
    grazing_current_field_operator,
    grazing_poloidal_coefficients,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import (
    _junction_neumann_coefficients,
    _junction_toroidal_field,
    junction_current_field_operator,
)


def test_boundary_potential_lifting_preserves_fields_and_energy_cross_terms():
    """Check signs at BOTH spheres and the full coordinate congruence.

    In a complete finite SH trace space the lift is just an invertible
    change of coordinates, not an improvement in physical accuracy.
    The synthetic current Gram isolates that algebraic fact. Native
    non-SH spaces require a re-solve and separate convergence checks.
    """
    from kompe.constants import MU0
    from scripts.tools.check_boundary_lifting import lifted_magnetic_energy
    from scripts.tools.check_grazing_current import grazing_toroidal_field

    xp = get_array_module()
    a, R = 1.3, 2.4
    basis = SHBasis(8, 2)
    currents = DipoleCurrentBasis(2, 2, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    orders = currents.orders
    rng = np.random.default_rng(759)
    volume = xp.asarray(rng.normal(size=(2, basis.coefficient_count, currents.coefficient_count)))
    p = current_boundary_potential(
        currents, basis, volume, quadrature_order=32, grazing_orders=orders
    )
    chosen = np.array([2, 0])
    subset = current_boundary_potential(
        currents, basis, volume[..., chosen], quadrature_order=32, grazing_orders=orders
    )
    np.testing.assert_allclose(
        subset,
        np.concatenate(
            (np.asarray(p)[..., chosen], np.asarray(p)[..., currents.coefficient_count :]), axis=-1
        ),
        rtol=3e-13,
        atol=1e-13,
    )
    field = prepare_current_boundary_field(
        currents, basis, volume, quadrature_order=32, grazing_orders=orders
    )
    n, k = basis.coefficient_count, p.shape[-1]
    j = xp.asarray(rng.normal(size=(k, 3)))
    traces = xp.asarray(rng.normal(size=(2, n, 3)))
    physical_traces = traces + p @ j
    points = SphericalGrid(theta=[17, 48, 76, 112, 151, 168], phi=[11, 62, 121, 217, 252, 310])
    theta, phi = xp.deg2rad(points.theta), xp.deg2rad(points.phi)
    gradient = basis.surface_gradient_operator(points)
    for i, r in enumerate((a, R)):
        toroidal = xp.concatenate(
            (
                currents.toroidal_field_operator(points, r, quadrature_order=32).to_array(),
                _junction_toroidal_field(orders, theta, phi, xp.full(points.size, r / a), R / a),
                grazing_toroidal_field(orders, theta, phi, xp.full(points.size, r / a), R / a),
            ),
            axis=-1,
        )
        old = field(points, r)(j)[1:] - gradient(physical_traces[i])
        lifted = (toroidal @ j)[1:] - gradient(traces[i])
        # K=+rhat cross jump/mu0; upper g has the opposite sign.
        orientation = 1 if i == 0 else -1
        old = orientation * xp.stack((-old[1], old[0])) / MU0
        lifted = orientation * xp.stack((-lifted[1], lifted[0])) / MU0
        np.testing.assert_allclose(lifted, old, atol=2e-7, rtol=4e-13)

    _, energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    Hp = np.asarray(energy.to_matrix())
    P = np.asarray(p).reshape(2 * n, k)
    T = np.block([[np.eye(2 * n), P], [np.zeros((k, 2 * n)), np.eye(k)]])
    H = np.zeros_like(T)
    H[: 2 * n, : 2 * n], H[2 * n :, 2 * n :] = Hp, np.eye(k)
    H_lifted = T.T @ H @ T
    ordering = np.r_[np.arange(n), np.arange(2 * n, 2 * n + k), np.arange(n, 2 * n)]
    actual = lifted_magnetic_energy(
        H[np.ix_(ordering, ordering)], np.eye(n), np.eye(n), np.asarray(p), energy
    )
    np.testing.assert_allclose(actual, H_lifted[np.ix_(ordering, ordering)], rtol=5e-13, atol=1e-8)
    # Retain both potential energy and mixed potential-current work.
    np.testing.assert_allclose(H_lifted[: 2 * n, 2 * n :], Hp @ P, rtol=3e-13, atol=1e-8)
    np.testing.assert_allclose(
        H_lifted[2 * n :, 2 * n :], np.eye(k) + P.T @ Hp @ P, rtol=3e-13, atol=1e-8
    )
    x = np.concatenate((np.asarray(traces).reshape(2 * n, 3), np.asarray(j)))
    transformed = T @ x
    np.testing.assert_allclose(
        x.T @ H_lifted @ x, transformed.T @ H @ transformed, rtol=3e-13, atol=1e-7
    )


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("grazing", [False, True])
@pytest.mark.parametrize("singularities", [False, True])
def test_prepared_boundary_field_reuses_green_integrals(
    order, grazing, singularities, monkeypatch
):
    """Retain the field and its LinearMap contract after preparation."""
    import scripts.tools.check_current_boundary as boundary

    xp = get_array_module()
    a, R, Q = 1.3, 2.4, 40
    basis = SHBasis(12, order)
    currents = DipoleCurrentBasis(2, order, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    orders = currents.orders if grazing else np.array([], dtype=int)
    k, nj = currents.coefficient_count, currents.orders.size
    volume = xp.asarray(np.random.default_rng(117).normal(size=(2, basis.coefficient_count, k)))
    grid = SphericalGrid(theta=[18, 48, 75, 115, 151, 167], phi=[13, 77, 103, 225, 267, 311])
    expected = []
    for i, r in enumerate((a, R)):
        value = currents.toroidal_field_operator(grid, r, quadrature_order=Q).to_array()
        gradient = basis.surface_gradient_operator(grid)
        value = value + xp.concatenate((xp.zeros_like(value[:1]), gradient(volume[i])))
        sheet = junction_current_field_operator(
            basis, currents.orders, grid, r, inner_radius=a, outer_radius=R, quadrature_order=Q
        ).to_array()
        blocks = [value, sheet]
        if grazing:
            blocks.append(
                grazing_current_field_operator(
                    basis, orders, grid, r, inner_radius=a, outer_radius=R, quadrature_order=Q
                ).to_array()
            )
        value = xp.concatenate(blocks, axis=-1)
        if singularities:
            if i == 0:
                coefficients, exact_gradient = inner_current_singularities(
                    currents, basis, grazing_orders=orders
                )
                correction = exact_gradient(grid) - gradient(coefficients)
            elif grazing:
                coefficients, exact_gradient = outer_grazing_singularity(
                    basis, orders, inner_radius=a, outer_radius=R
                )
                correction = xp.concatenate(
                    (
                        xp.zeros((2, grid.size, k + nj)),
                        exact_gradient(grid) - gradient(coefficients),
                    ),
                    axis=-1,
                )
            else:
                correction = xp.zeros_like(value[1:])
            value = value + xp.concatenate((xp.zeros_like(value[:1]), correction))
        expected.append(value)

    calls = []
    for name in ("_junction_neumann_coefficients", "grazing_poloidal_coefficients"):
        original = getattr(boundary, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(boundary, name, counted)
    field = prepare_current_boundary_field(
        currents,
        basis,
        volume,
        quadrature_order=Q,
        grazing_orders=orders,
        singularities=singularities,
    )
    prepared_calls = calls.copy()
    assert prepared_calls == ["_junction_neumann_coefficients"] + (
        ["grazing_poloidal_coefficients"] if grazing else []
    )
    history = xp.asarray(np.random.default_rng(118).normal(size=(k + nj + orders.size, 3)))
    projected = prepare_current_boundary_field(
        currents,
        basis,
        volume,
        quadrature_order=Q,
        grazing_orders=orders,
        singularities=singularities,
        current_map=as_linear_map(history),
    )
    assert calls == prepared_calls * 2
    prepared_calls = calls.copy()
    for r, values in zip((a, R), expected, strict=True):
        operator = field(grid, r)
        np.testing.assert_allclose(operator(history), values @ history, rtol=2e-12, atol=2e-12)
        probes = xp.asarray(np.random.default_rng(119).normal(size=(3, grid.size, 2)))
        np.testing.assert_allclose(
            operator.adjoint()(probes),
            values.reshape(-1, values.shape[-1]).T @ probes.reshape(-1, 2),
            rtol=2e-12,
            atol=2e-12,
        )
        np.testing.assert_allclose(operator.to_array(), values, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(operator(history), values @ history, rtol=2e-12, atol=2e-12)
        np.testing.assert_array_equal(operator.to_array()[0], 0)
        reduced = projected(grid, r)
        expected_reduced = values @ history
        weights = xp.asarray([[1, 2], [-3, 0.5], [0.7, -0.2]])
        assert reduced.input_shape == (3,)
        np.testing.assert_allclose(
            reduced(weights), expected_reduced @ weights, rtol=2e-12, atol=2e-12
        )
        np.testing.assert_allclose(
            reduced.adjoint()(probes),
            expected_reduced.reshape(-1, 3).T @ probes.reshape(-1, 2),
            rtol=2e-12,
            atol=2e-12,
        )
        np.testing.assert_allclose(reduced.to_array(), expected_reduced, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            reduced(weights), expected_reduced @ weights, rtol=2e-12, atol=2e-12
        )
    assert calls == prepared_calls
    with pytest.raises(ValueError, match="inner or outer"):
        field(grid, (a + R) / 2)


@pytest.mark.parametrize("center", [-0.57, 0.57])
@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_log_and_fractional_moments_match_split_quadrature(center, m):
    """Integrate the actual profiles rather than their SH series."""
    basis = SHBasis(10, m)
    selected = np.flatnonzero(basis.cosine_order.ravel() == m)
    degrees = basis.n[selected]
    z, w = roots_legendre(256)
    mu = np.r_[-1 + (center + 1) * (z + 1) / 2, center + (1 - center) * (z + 1) / 2]
    weights = np.r_[(center + 1) * w / 2, (1 - center) * w / 2]
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=0)
    Y = np.asarray(basis.scalar_evaluation_array(grid))[:, selected]
    d = mu - center
    profiles = [d**power * np.log(abs(d)) for power in (2, 3)]
    profiles += [np.maximum(side * d, 0) ** power for power in (2.5, 3) for side in (1, -1)]
    exact = [_log_footprint_coefficients(degrees, m, center, power) for power in (2, 3)]
    exact += [
        _power_footprint_coefficients(degrees, m, center, side, power)
        for power in (2.5, 3)
        for side in (1, -1)
    ]
    for values, expected in zip(profiles, exact, strict=True):
        measured = Y.T @ (weights * (1 - mu**2) ** (m / 2) * values)
        measured *= (2 * degrees + 1) / (4 if m else 2)
        np.testing.assert_allclose(measured, expected, atol=2e-12, rtol=2e-10)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("power", [2.5, 3])
def test_power_moment_recurrence_matches_high_degree_jacobi(side, power):
    """Retain tiny high-degree tails with a linear-cost recurrence."""
    n = np.array([127, 128, 511, 1024, 4096, 12288])
    c, alpha = 0.57, power + 1
    expected = (
        np.exp(gammaln(alpha) + gammaln(n + 1) - gammaln(n + alpha + 1))
        * (1 - side * c) ** alpha
        * eval_jacobi(n, alpha, -alpha, side * c)
        * side**n
        * (2 * n + 1)
        / 2
    )
    measured = _power_footprint_coefficients(n, 0, c, side, power)
    np.testing.assert_allclose(measured, expected, rtol=1e-9, atol=1e-25)


@pytest.mark.parametrize("boundary", ["inner", "outer"])
def test_singular_gradients_preserve_every_retained_coefficient(boundary):
    """The added tail has zero projection onto the retained space."""
    xp = get_array_module()
    a, R = 1.3, 2.4
    basis = SHBasis(8, 2)
    currents = DipoleCurrentBasis(2, 2, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    if boundary == "inner":
        coefficients, gradient = inner_current_singularities(
            currents, basis, grazing_orders=currents.orders
        )
    else:
        coefficients, gradient = outer_grazing_singularity(
            basis, currents.orders, inner_radius=a, outer_radius=R
        )
    c = np.sqrt(1 - a / R)
    nodes, weights = roots_legendre(256)
    edges = np.array([-1, -c, 0, c, 1])
    intervals = np.column_stack((edges[:-1], edges[1:]))
    mu = (intervals[:, 0, None] + intervals[:, 1, None] + np.diff(intervals, axis=1) * nodes) / 2
    weight = (np.diff(intervals, axis=1) * weights / 2).ravel()
    shape = (mu.size, 5)
    grid = SphericalGrid(
        theta=np.broadcast_to(np.rad2deg(np.arccos(mu.ravel()))[:, None], shape),
        phi=np.broadcast_to(np.arange(5) * 72, shape),
    )
    weight = xp.asarray(np.broadcast_to(weight[:, None] * 2 * np.pi / 5, shape).ravel())
    G = basis.surface_gradient_array(grid)
    measured = xp.einsum("cpn,cpk,p->nk", G, gradient(grid), weight)
    norm = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    measured /= norm[:, None]
    np.testing.assert_allclose(measured, coefficients, atol=4e-10, rtol=3e-8)
    probes = SphericalGrid(
        theta=[0, np.rad2deg(np.arccos(c)), 90, np.rad2deg(np.arccos(-c)), 180],
        phi=[0, 11, 120, 223, 280],
    )
    assert np.isfinite(gradient(probes)).all()


@pytest.mark.parametrize("outer_ratio", [1.47, 2.4 / 1.3])
def test_sheet_asymptotics_converge_to_independent_green_coefficients(outer_ratio):
    """Curvature leaves a second-order relative tail in each sector."""
    a, R = 1.3, 1.3 * outer_ratio
    basis = SHBasis(512, 3)
    currents = DipoleCurrentBasis(1, 3, inner_radius=a, outer_radius=R, dipole_moment=1.0)
    coefficients, _ = inner_current_singularities(currents, basis, grazing_orders=currents.orders)
    selected, value, _, angular, phase = _junction_neumann_coefficients(
        basis, currents.orders, np.array([1.0]), R / a, 512
    )
    paired = np.zeros((basis.coefficient_count, currents.orders.size))
    paired[selected] = (np.asarray(angular[0]) - np.asarray(value[0]))[:, None] * np.asarray(phase)
    _, grazing = grazing_poloidal_coefficients(
        basis, currents.orders, np.array([a]), inner_radius=a, outer_radius=R, quadrature_order=512
    )
    expected = np.concatenate((paired, np.asarray(grazing[0])), axis=-1)
    approximate = np.asarray(coefficients)[:, currents.coefficient_count :]
    for sector in np.array_split(np.arange(expected.shape[1]), 2):
        errors = []
        for lo, hi in ((128, 256), (256, 512)):
            band = np.ix_((basis.n > lo) & (basis.n <= hi), sector)
            errors.append(
                np.linalg.norm((approximate - expected)[band]) / np.linalg.norm(expected[band])
            )
        assert errors[1] < 0.35 * errors[0]
        assert errors[1] < 0.003


def test_axisymmetric_current_has_no_poloidal_tail():
    """The exact torsional sector does not require an enrichment."""
    currents = DipoleCurrentBasis(3, 0, inner_radius=1.0, outer_radius=2.0, dipole_moment=1.0)
    coefficients, gradient = inner_current_singularities(
        currents, SHBasis(12, 0), grazing_orders=[0]
    )
    assert not np.any(coefficients)
    assert not np.any(gradient(SphericalGrid(theta=[0, 45, 90, 135, 180], phi=0)))


def test_axisymmetric_current_trace_does_not_depend_on_harmonic_field_degree():
    """The exact toroidal evaluator also retains both current sheets."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(6, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    grid = SphericalGrid(theta=[17, 32, 58, 87, 108, 134, 163], phi=13)
    weights = xp.asarray(
        np.random.default_rng(437).normal(size=(currents.coefficient_count + 2, 3))
    )
    operators = []
    for degree in (1, 24):
        basis = SHBasis(degree, 0)
        operators.append(
            prepare_current_boundary_field(
                currents,
                basis,
                xp.zeros((2, basis.coefficient_count, currents.coefficient_count)),
                quadrature_order=48,
                grazing_orders=[0],
                singularities=True,
                current_map=weights,
            )
        )
    for radius in (1, 2):
        low, high = [field(grid, radius).to_array() for field in operators]
        np.testing.assert_allclose(low, high, atol=2e-14, rtol=2e-14)
        np.testing.assert_array_equal(low[:2], 0)  # Only azimuthal B, no poloidal field.


def test_boundary_trace_remains_accurate_at_native_junction_distances():
    """A smooth force-free field stays regular at the junction.

    Use a globally smooth m=1 current and an independent polynomial
    Poisson solution, not the volume double-layer boundary evaluator.
    These distances occur at actual native work-quadrature nodes.
    """
    from scripts.tools.check_current_potential import (
        current_potential_field_operator,
        current_potential_source,
    )

    xp = get_array_module()
    a, R = 1.0, 9567149.797516344 / 6500000
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    basis = SHBasis(8, 1)
    raw = np.zeros(currents.raw_shape + (2,))
    for column, phase in enumerate((1, 2)):
        raw[0, phase, 0, column] = 1
        raw[1:, phase, :, column] = [1 / (3 * np.sqrt(2)), 1 / 6]
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, 2)))
    volume = boundary_poloidal_coefficients(
        basis,
        lambda r: currents.projection_operator(
            basis, r, component="divergence_free", quadrature_order=64
        ).to_array(),
        inner_radius=a,
        outer_radius=R,
        quadrature_order=64,
        logarithmic_coefficients=lambda r: dipole_current_log_coefficients(currents, basis, r),
    )
    field = prepare_current_boundary_field(
        currents, basis, volume, quadrature_order=64, singularities=True
    )
    coefficients = xp.concatenate((coefficients, xp.zeros((currents.orders.size, 2))))
    footprint = np.rad2deg(np.arcsin(np.sqrt(a / R)))
    points = SphericalGrid(
        theta=np.r_[
            0.70620295,
            footprint + np.array([-1e-5, -3e-7, 3e-7, 1e-5]),
            89.99553825,
            90.00446175,
            180 - footprint + np.array([-3e-7, 3e-7]),
        ],
        phi=37,
    )
    modes = [(1, 0), (-1, 0)]
    source = current_potential_source(basis, modes)
    for radius in (a, R):
        expected = current_potential_field_operator(
            basis, modes, source, points, radius, inner_radius=a, outer_radius=R
        ).to_array()
        actual = field(points, radius)(coefficients)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-11)
        np.testing.assert_array_equal(actual[0], 0)


def test_cap_cusp_matches_continuous_volume_current_green_integral():
    """An independent radial Green integral fixes the cusp amplitude."""
    a, R = 1.3, 2.4
    basis = SHBasis(512, 1)
    # The Green integral is a CPU reference; the moment and gradient
    # contracts themselves are exercised on the configured backend.
    with backend_context("numpy"):
        currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
        raw = np.zeros(currents.raw_shape + (3,))
        # Include a finite regular endpoint jump, not just P(0)/u.
        raw[1, 1, 1, 0] = raw[2, 2, 1, 1] = raw[0, 1, 0, 2] = 1.0
        amplitudes = currents.embedding.adjoint()(raw.reshape(-1, 3))

        def source(radii):
            return (
                currents.projection_operator(
                    basis, radii, component="divergence_free", quadrature_order=1024
                ).to_array()
                @ amplitudes
            )

        expected = boundary_poloidal_coefficients(
            basis,
            source,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=128,
            logarithmic_coefficients=lambda r: (
                dipole_current_log_coefficients(currents, basis, r) @ amplitudes
            ),
        )[0]
    coefficients, _ = inner_current_singularities(currents, basis)
    approximate = np.asarray(coefficients[:, : currents.coefficient_count]) @ amplitudes
    for i in range(3):
        errors = []
        for lo, hi in ((128, 256), (256, 512)):
            selected = (basis.n > lo) & (basis.n <= hi)
            errors.append(
                np.linalg.norm((approximate - expected)[selected, i])
                / np.linalg.norm(expected[selected, i])
            )
        assert errors[1] < 0.6 * errors[0]
        assert errors[1] < 0.04


def test_upper_grazing_tail_matches_neumann_reconstruction():
    """The upper contact is parabolic rather than a wedge."""
    a, R = 1.3, 2.4
    basis = SHBasis(256, 2)
    orders = np.array([0, 1, 2, -1, -2])
    coefficients, gradient = outer_grazing_singularity(
        basis, orders, inner_radius=a, outer_radius=R
    )
    _, tangential = grazing_poloidal_coefficients(
        basis, orders, np.array([R]), inner_radius=a, outer_radius=R, quadrature_order=256
    )
    expected = np.asarray(tangential[0])
    errors = []
    for lo, hi in ((64, 128), (128, 256)):
        selected = (basis.n > lo) & (basis.n <= hi)
        errors.append(
            np.linalg.norm((coefficients - expected)[selected])
            / np.linalg.norm(expected[selected])
        )
    assert errors[1] < 0.6 * errors[0]
    assert errors[1] < 0.04
    assert np.isfinite(gradient(SphericalGrid(theta=[0, 90, 180], phi=[0, 97, 180]))).all()
