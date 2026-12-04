"""Physical gap equations are invariant under polynomial coordinates."""

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map
from numpy.polynomial.legendre import legvander
from scipy.linalg import block_diag, expm
from scipy.special import eval_jacobi, roots_legendre

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


class _LegendreCoordinates(DipoleCurrentBasis):
    """Independent, unnormalized coordinates for the same currents."""

    def _polynomial_values(self, z, m):
        # Override the common polynomial source, so point samples AND
        # integrated magnetic fields use these independent coordinates.
        xp = get_array_module(z)
        latitude = np.broadcast_arrays(np.asarray(z), np.asarray(m))[0]
        values = xp.asarray(legvander(latitude, self.degree).reshape(*latitude.shape, -1))
        yield from (values[..., n] for n in range(self.degree + 1))


def test_gap_induction_and_history_are_invariant_under_current_coordinates():
    """No current, magnetic energy, drive, or history is discarded.

    Independent Gaussian moments give old=T*new. Fields transform
    on their input; H and nonsymmetric C transform by congruence;
    the complete evolution transforms by similarity. Inner/outer
    normal fields and the separate junction coordinates stay fixed.
    """
    xp = get_array_module()
    degree, order = 2, 1
    options = dict(inner_radius=1.0, outer_radius=2.0, dipole_moment=-1.0)
    old = _LegendreCoordinates(degree, order, **options)
    new = DipoleCurrentBasis(degree, order, **options)
    nodes, weights = roots_legendre(degree + 1)
    legendre = legvander(nodes, degree)
    k = np.arange(degree + 1)
    blocks = [np.diag(np.sqrt(2 * k + 1)) for _ in old.orders]
    for _ in range(2):
        for m in abs(old.orders):
            jacobi = eval_jacobi(k[None], m, 0, nodes[:, None]) * np.sqrt(2 * k + m + 1)
            blocks.append((2 * k[:, None] + 1) / 2 * (legendre.T @ (weights[:, None] * jacobi)))
    embedding = np.asarray(old.embedding.to_matrix())
    raw = block_diag(*blocks)
    current_change = embedding.T @ raw @ embedding
    np.testing.assert_allclose(embedding @ current_change, raw @ embedding, atol=2e-14)
    assert np.linalg.matrix_rank(current_change) == old.coefficient_count
    grid = dipole_boundary_grid(new, 16, 3)
    basis = SHBasis(5, order)
    gaps = [
        DipoleGap(
            currents,
            basis,
            grid,
            np.linspace(1, 2, 4),
            current_quadrature_order=16,
            radial_quadrature_order=8,
            include_junction_current=True,
            outer_normal="dynamic",
        )
        for currents in (old, new)
    ]
    transform = block_diag(
        np.eye(basis.coefficient_count),
        current_change,
        np.eye(old.orders.size),
        np.eye(basis.coefficient_count),
    )
    for name in ("energy_metric", "volume_induction"):
        expected = transform.T @ np.asarray(getattr(gaps[0], name).to_matrix()) @ transform
        np.testing.assert_allclose(
            getattr(gaps[1], name).to_matrix(), expected, rtol=2e-11, atol=2e-8
        )
    probes = SphericalGrid(theta=[17, 39, 74, 101, 146, 168], phi=[11, 91, 139, 213, 289, 347])
    for method in ("field_operator", "current_operator"):
        first, second = [np.asarray(getattr(g, method)(probes, 1.4).to_array()) for g in gaps]
        np.testing.assert_allclose(second, first @ transform, rtol=3e-12, atol=2e-9)
    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = -xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta))) / 8
    direction = B0 / xp.linalg.norm(B0, axis=0)
    impedance = alfven_impedance_operator(
        B0,
        xp.sum(B0**2, axis=0) / MU0,
        xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape),
    )
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(0.1, 0.03, direction)[1:, 1:]
    )
    operators = [g.impedance_evolution_operators(resistance, impedance) for g in gaps]
    for name in ("state", "electric", "boundary_electric"):
        first, second = [np.asarray(ops[name].to_matrix()) for ops in operators]
        rhs = first @ transform if name == "state" else first
        np.testing.assert_allclose(transform @ second, rhs, rtol=2e-9, atol=2e-5)
    # Compare physical trajectories, not scaled coefficient norms.
    state = np.random.default_rng(71).normal(size=gaps[1].state_shape)
    evolved = [
        expm(1e-5 * np.asarray(ops["state"].to_matrix())) @ initial
        for ops, initial in zip(operators, (transform @ state, state), strict=True)
    ]
    fields = [
        np.asarray(g.field_operator(probes, 1.4)(xp.asarray(s)))
        for g, s in zip(gaps, evolved, strict=True)
    ]
    np.testing.assert_allclose(fields[0], fields[1], rtol=2e-10, atol=2e-11)


def test_axisymmetric_loads_preserve_independent_longitude_sectors():
    """A lower Fourier band is invariant, not a filtered rate.

    Keep both real phases: Hall conductance can mix sine and cosine
    of the same order. It must not couple different orders when the
    geometry, conductances and upper load have no longitude dependence.
    This permits controlled native-input sector tests without changing
    their dynamics. It does not justify dropping modes for a general
    longitude-dependent material law.
    """
    xp = get_array_module()
    options = dict(inner_radius=1.0, outer_radius=2.0, dipole_moment=-1.0)
    currents = [DipoleCurrentBasis(2, order, **options) for order in (1, 2)]
    bases = [SHBasis(5, order) for order in (1, 2)]
    grid = dipole_boundary_grid(currents[1], 16, 5)
    gaps = [
        DipoleGap(
            current,
            basis,
            grid,
            np.linspace(1, 2, 4),
            current_quadrature_order=16,
            radial_quadrature_order=8,
            include_junction_current=True,
            outer_normal="dynamic",
        )
        for current, basis in zip(currents, bases, strict=True)
    ]
    normal = np.eye(bases[1].coefficient_count)[:, bases[1].m <= 1]
    np.testing.assert_array_equal(bases[1].n[bases[1].m <= 1], bases[0].n)
    np.testing.assert_array_equal(bases[1].m[bases[1].m <= 1], bases[0].m)
    phases = np.flatnonzero(abs(currents[1].orders) <= 1)
    np.testing.assert_array_equal(currents[1].orders[phases], currents[0].orders)
    raw = np.zeros(currents[1].raw_shape + (currents[0].coefficient_count,))
    raw[:, phases] = np.asarray(currents[0].embedding.to_matrix()).reshape(
        currents[0].raw_shape + (currents[0].coefficient_count,)
    )
    raw = raw.reshape(-1, currents[0].coefficient_count)
    current_embedding = np.asarray(currents[1].embedding.to_matrix())
    current = current_embedding.T @ raw
    np.testing.assert_allclose(current_embedding @ current, raw, atol=2e-15)
    junction = np.eye(currents[1].orders.size)[:, phases]
    P = block_diag(normal, current, junction, normal)
    np.testing.assert_allclose(P.T @ P, np.eye(P.shape[1]), atol=2e-15)

    # Invariance is stronger than P.T*large*P == small: nothing leaks
    # into the omitted longitude sectors before the projection either.
    for name in ("energy_metric", "volume_induction"):
        low, high = [np.asarray(getattr(gap, name).to_matrix()) for gap in gaps]
        np.testing.assert_allclose(high @ P, P @ low, rtol=2e-11, atol=3e-8)
    points = SphericalGrid(theta=[24, 49, 76, 109, 137, 163], phi=[31, 91, 129, 237, 289, 343])
    fields = [np.asarray(gap.field_operator(points, 1.4).to_array()) for gap in gaps]
    np.testing.assert_allclose(fields[1] @ P, fields[0], rtol=2e-12, atol=2e-13)

    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = -xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta))) / 8
    direction = B0 / xp.linalg.norm(B0, axis=0)
    Z = alfven_impedance_operator(
        B0,
        xp.sum(B0**2, axis=0) / MU0,
        xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape),
    )
    R = pointwise_component_map(perpendicular_resistance_tensor(0.1, 0.03, direction)[1:, 1:])
    evolution = [
        np.asarray(gap.impedance_evolution_operators(R, Z)["state"].to_matrix()) for gap in gaps
    ]
    np.testing.assert_allclose(evolution[1] @ P, P @ evolution[0], rtol=3e-10, atol=2e-7)
