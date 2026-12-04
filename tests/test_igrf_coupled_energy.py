"""Coupled magnetic mass with the same sources and two free traces."""

import numpy as np
import pytest
from experiments.igrf.current_harmonics import radial_current_operator, shell_current_operator
from experiments.igrf.spectral_energy import potential_modes, radial_energy_blocks
from kompe import SHBasis
from scipy.linalg import eigh
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings

from tests.test_igrf_boundary_current import sources as sources
from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_positive_field_difference_bounds_an_independent_resolve(basis_module):
    """Check mutual energy with unchanged physical forcing."""
    from closed_source_energy_control import field_change_bounds, refined_magnetic_gram

    rng = np.random.default_rng(918)
    F = rng.normal(size=(23, 8))
    F[:, 0] += 4 * F[:, 2]
    jj = [1, 3, 5]
    dF = rng.normal(size=(23, 3)) * 0.004
    new = F.copy()
    new[:, jj] += dF
    forcing, observer = rng.normal(size=(8, 5)), rng.normal(size=(4, 8))
    H = F.T @ F
    # Some raw coordinates need not belong to the independent solve.
    ix = np.array([0, 1, 3, 4, 5, 7])
    change = dict(raw_columns=jj, nominal_mutual_delta=F.T @ dF, delta_field_gram=dF.T @ dF)
    np.testing.assert_allclose(
        refined_magnetic_gram(H[np.ix_(ix, ix)], ix, change), new[:, ix].T @ new[:, ix]
    )
    x = np.linalg.solve(H, forcing)
    corrected = np.linalg.solve(new.T @ new, forcing)
    estimate = field_change_bounds(H, jj, dF.T @ dF, x, observer)
    known = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(H), (new - F).T).T, compute_uv=False)[
        0
    ]
    np.testing.assert_allclose(estimate["worst_trial_relative_field_change"], known, rtol=1e-12)
    actual = np.linalg.norm(observer @ (x - corrected), axis=1)
    assert np.all(actual <= estimate["per_loop_resolved_voltage_change_bound_V"])


def test_closed_test_projection_separates_saved_rate_error(basis_module):
    """A deliberately inexact stored rate is not a projection error."""
    from closed_footprint_work import dyadic, dyadic_float, projection_work
    from scipy.linalg import cholesky

    # Each double is represented exactly, even across cancellation.
    integers, power = dyadic(np.array([[2.0**53, 1.0, -(2.0**53)]]))
    np.testing.assert_array_equal(dyadic_float((integers.sum(axis=1), power)), [1.0])
    H = np.array([[3.0, 1.0], [1.0, 2.0]])
    W = np.array([[0.5, -1.0], [2.0, 0.25]])
    E = np.array([[1.0, 0.4], [-0.3, 2.0]])
    perturb = np.array([[0.01, -0.003], [-0.02, 0.04]])
    rate = np.linalg.solve(H, -E) + perturb
    d = np.sqrt(H.diagonal())
    C = cholesky(H / np.outer(d, d), lower=True)
    c, upper, fit, stored, _ = projection_work(H, C, d, W, rate, E, 1.0, np.eye(2))
    np.testing.assert_allclose(H @ c, W, atol=1e-14)
    np.testing.assert_allclose(upper, -c.T @ E, atol=1e-14)
    np.testing.assert_allclose(stored, W.T @ perturb, atol=1e-14)
    np.testing.assert_allclose(W.T @ rate, upper + fit + stored, atol=1e-14)


def test_closed_circuit_poloidal_flux_uses_the_zero_normal_green_field(basis_module):
    """Recover a known radial field without using its magnetic work."""
    from grazing_closed_flux import poloidal_weights

    ell = np.array([1, 2, 2, 7, 24])
    N = ell * (ell + 1)
    sample = INNER + (OUTER - INNER) * np.array([[0, 0.2, 0.8, 1], [0.01, 0.3, 0.6, 0.9]])
    # Each perimeter selects its own signed combination of Br modes.
    moment = np.random.default_rng(7).normal(size=(*sample.shape, len(N)))
    r, weight = poloidal_weights(ell, sample, moment, radial=36)
    # s=(r-I)(M-r), so Br=N*s/r² and -s''+N*s/r² = -r*j_DF.
    s = (r - INNER) * (OUTER - r)
    source = -(2 + (s / r**2)[:, None] * N) / r[:, None]
    exact_br = ((sample - INNER) * (OUTER - sample) / sample**2)[..., None] * N
    np.testing.assert_allclose(
        np.einsum("rhj,rh->j", weight, source),
        (moment * exact_br).sum((1, 2)),
        rtol=2e-12,
        atol=1e-12,
    )


def test_closed_circuit_toroidal_flux_is_signed_shell_potential(basis_module):
    """A Y20 shell potential has a known difference on two legs."""
    pytest.importorskip("ducc0")
    from types import SimpleNamespace

    from grazing_closed_flux import toroidal_weights

    h = SHBasis(2, 2, legendre_method="scipy")
    radius, dr = 1.25, 0.03
    n = np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0]])
    # Tangential line motion does not contribute to the radial
    # vector potential used for the toroidal-flux measurement.
    dl = np.array([n[0] + [0, 4, 0], -n[1] + [0, 0, 5]])
    probe = SimpleNamespace(shell_crossings=lambda geo, r, q: [(r * n, dl, None)])
    W = toroidal_weights(None, h, radius, dr, [probe], 1)
    jr = ((h.n == 2) & (h.m == 0)) * (6 / radius**2)
    Y20 = (3 * n[:, 2] ** 2 - 1) / 2
    np.testing.assert_allclose(jr @ W[:, 0], dr * (Y20[0] - Y20[1]), rtol=2e-11)


def test_closed_refinement_is_balanced_at_every_longitude(basis_module):
    """Each new closed FAC is the derivative of its actual return."""
    from closed_current_completion import trial_modes
    from experiments.igrf.closed_tube_currents import meridional_transport

    take, _, _ = trial_modes()
    x, w = roots_legendre(12)
    for lon in (0.37, 3.13, 4.71):
        for a, b in ((INNER, OUTER), (INNER + 0.1, OUTER - 0.05)):
            u = (a + b + (b - a) * x) / 2
            density = meridional_transport(u, lon, 5, 5)[1][:, take]
            ends = meridional_transport(np.array([a, b]), lon, 5, 5)[0][:, take]
            np.testing.assert_allclose((b - a) / 2 * (w @ density), ends[1] - ends[0], atol=2e-14)
            if a == INNER:
                np.testing.assert_allclose(ends, 0, atol=2e-15)


def test_integrated_closed_fac_matches_work_on_a_manufactured_longitude(basis_module):
    """Opposite endpoint densities act on a potential by subtraction."""
    from closed_switch_work import longitude_weights
    from experiments.igrf.closed_tube_currents import longitude_transport
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle

    order, v, span = 6, 4.6, 0.14
    b = ClosedRibbonBundle(1.35, v, span, 0.055, 0.025)
    c = longitude_weights([b], order)[:, 0]
    # Independent average over centre longitudes. For every shift the
    # integral of the endpoint FAC against cos(6v) is its potential
    # difference, including its sign, not a differentiated flux.
    z, w = roots_legendre(24)
    centre = v + b.dv * z
    expectation = (35 / 32 * w * (1 - z**2) ** 3) @ (
        np.cos(order * (centre - span / 2)) - np.cos(order * (centre + span / 2))
    )
    np.testing.assert_allclose(np.pi * c[-2], expectation, atol=3e-15)
    u = (INNER + OUTER + (OUTER - INNER) * z) / 2
    density = longitude_transport(u, 0.27, order)[1] @ c
    m = np.arange(1, order + 1)
    phases = np.column_stack((np.cos(0.27 * m), np.sin(0.27 * m))).ravel()
    np.testing.assert_allclose((OUTER - INNER) / 2 * (w @ density), phases @ c, atol=1e-14)


def test_unit_voltage_drive_preserves_the_physical_gradient_metric(basis_module):
    """Correlated voltage patterns are not orthogonal unit drives."""
    from closed_switch_work import unit_drive_operator

    G = np.array([[3.0, 0.9], [0.9, 0.8]])
    v = np.array([[[0.5, -2.0], [1.3, 0.3]], [[1.0, 0.7], [-0.2, 0.6]]])
    unit = unit_drive_operator(v, np.linalg.cholesky(G))
    for raw, normalized in zip(v, unit, strict=True):
        np.testing.assert_allclose(normalized @ normalized.T, raw @ np.linalg.solve(G, raw.T))


@pytest.mark.parametrize("complete_toroidal", [False, True])
def test_full_current_and_boundary_energy_matches_independent_field_integrals(
    sources, basis_module, geometry, complete_toroidal, record_property, tmp_path
):
    """Check actual sources, full scalar energies, signs and mixed work.

    Integrate the continued magnetic field through the gap and lower
    ball, independently of the radial energy blocks. Scalar self-energy
    completion is checked against a dense generalized eigensolve of
    the physical Laplacian, not the shifted-solve implementation.
    These small dipole tests check composition, not IGRF convergence.
    """
    from coupled_energy import assemble_energy
    from fractional_igrf_check import sphere_form
    from shell_current import toroidal_gap_form
    from surface_form import SurfaceForm
    from surface_resolvent import prolong, sphere_operators

    current_basis = basis_module.CurrentBasis(
        geometry, closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    coordinates = current_basis.coordinates()
    rule = (2, 2, 16, 12)
    boundaries = (
        sources.lower_current(
            {"trial_lower_interface_intervals": 2}, geometry, coordinates, dipole, rule, degree=3
        ),
        sources.upper_current(geometry, coordinates, rule, degree=3),
    )
    scalars, auxiliary, projections, scalar_free = [], [], [], []
    for upper, boundary in enumerate(boundaries):
        form = boundary.form
        form.factor()
        scalar = SurfaceForm(
            form.patch,
            form.q,
            form.dual,
            form.normal,
            form.weights,
            charts=form.charts,
            intervals=1,
            m=1,
            degree=3,
        )
        scalars.append(scalar)
        scalar_free.append(np.setdiff1d(np.arange(np.prod(scalar.shape)), scalar.fixed))
        # Different grids and different nested spaces must describe
        # the same trace, not a refit of it or the wrong basis knots.
        auxiliary.append(
            sphere_form(geometry, upper=upper, intervals=4, m=2, degree=3, order=10, longitudes=20)
        )
        projections.append(
            sphere_form(geometry, upper=upper, intervals=8, m=3, degree=3, order=12, longitudes=32)
        )

    harmonics = SHBasis(5, 5, legendre_method="scipy")
    ell, nr = np.asarray(harmonics.n), 6
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    shells = [
        shell_current_operator(
            geometry,
            harmonics,
            OUTER - value**2,
            coordinates,
            order=16,
            longitudes=24,
            method="direct",
        )[0]
        for value in t
    ]
    currents = radial_current_operator(shells)
    blocks = radial_energy_blocks(np.unique(ell), nr, green_order=48, energy_order=48)
    toroidal = (
        toroidal_gap_form(
            geometry, coordinates, (8, 3, 24, 10), radial_order=8, poisson_rtol=1e-12, degree=3
        )
        if complete_toroidal
        else None
    )
    H, Q = assemble_energy(
        boundaries,
        scalars,
        auxiliary,
        projections,
        harmonics,
        currents,
        blocks,
        toroidal=toroidal,
        resolvent_order=256,
        rtol=2e-12,
        harmonic_method="direct",
    )
    nc, nl, nu = current_basis.count, len(scalar_free[0]), len(scalar_free[1])
    rng = np.random.default_rng(177)
    states = rng.normal(size=(nc + nl + nu, 3))
    # Pure source, pure lower scalar and a genuinely mixed state.
    # The final column includes an independent upper free scalar.
    states[nc:, 0] = 0
    states[:nc, 1] = 0
    states[nc + nl :, 1] = 0
    state_parts = (states[nc : nc + nl], states[nc + nl :])
    projected, full_self = [], np.zeros((3, 3))
    norm = 4 * np.pi / (2 * ell + 1)
    for upper, (boundary, scalar, aux, projection, free, values) in enumerate(
        zip(boundaries, scalars, auxiliary, projections, scalar_free, state_parts, strict=True)
    ):
        radius, sign = (OUTER, -1) if upper else (INNER, 1)
        tied = boundary.current(states[:nc])[1][..., 3:]
        flat = np.zeros((np.prod(scalar.shape), 3))
        flat[free] = values
        free_scalar = flat.reshape(*scalar.shape, 3)
        for observer in (projection, aux):
            total = np.zeros((*observer.shape, 3))
            for physical, coefficients, factor in (
                (boundary.form, tied, 1),
                (scalar, free_scalar, sign),
            ):
                refined = prolong(coefficients, physical.bases, observer.bases)
                m, mo = (physical.width - 1) // 2, (observer.width - 1) // 2
                total[:, : m + 1] += factor * refined[:, : m + 1]
                total[:, mo + 1 : mo + 1 + m] += factor * refined[:, m + 1 :]
            if observer is projection:
                samples = projection.values(total).reshape(-1, 3)
                moments = source_pairings(
                    (radius * projection.normal).reshape(-1, 3),
                    harmonics,
                    projection.weights.reshape(-1, 1) * samples,
                    method="direct",
                ) / (radius**2 * norm[:, None])
                projected.append(moments)
            else:
                K, M, _, indices, _ = sphere_operators(aux, radius)
                size = len(indices)
                mass, stiffness = M @ np.eye(size), K @ np.eye(size)
                constant = np.zeros(aux.shape)
                constant[:, 0] = 1
                constant = constant.ravel()[indices]
                mean = mass @ constant
                C = np.eye(size)[:, 1:] - constant[:, None] * (mean[1:] / (mean @ constant))
                eigenvalues, vectors = eigh(C.T @ stiffness @ C, C.T @ mass @ C)
                assert eigenvalues.min() > 0
                modal = vectors.T @ C.T @ mass @ total.reshape(-1, 3)[indices]
                root = np.sqrt(1 + 4 * eigenvalues)
                symbol = radius * (2 * eigenvalues / (root + 1) if upper else eigenvalues / root)
                full_self += modal.T @ (symbol[:, None] * modal)

    modes = Q(states)
    np.testing.assert_allclose(modes[:2], projected, rtol=3e-12, atol=3e-12)
    current_coefficients = currents(states[:nc])
    np.testing.assert_allclose(modes[2 : 2 + nr], current_coefficients[:, 0], atol=2e-13)
    np.testing.assert_allclose(modes[2 + nr :], current_coefficients[:, 2], atol=2e-13)
    magnetic = dict(
        basis=harmonics,
        source="independent-segments",
        current_field="free",
        coefficients=current_coefficients,
    )
    boundary = magnetic_field_coefficients(magnetic, [INNER, OUTER], quadrature_order=64)
    chi, U = projected
    U = U - OUTER * boundary[1, 1]
    ball = boundary[0, 0] + potential_modes(ell, INNER, chi, U)[0]
    expected = ball.T @ ((INNER**3 * norm / ell)[:, None] * ball)
    z, w = roots_legendre(64)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    field = magnetic_field_coefficients(magnetic, radii, quadrature_order=64)
    N = ell * (ell + 1)
    retained_toroidal = np.zeros_like(expected)
    for radius, weight, particular in zip(radii, weights, field, strict=True):
        total = particular + potential_modes(ell, radius, chi, U)
        metric = weight * radius**2 * norm * np.stack((np.ones_like(N), N, N))
        expected += np.einsum("cki,ckj,ck->ij", total, total, metric)
        retained_toroidal += total[2].T @ (metric[2, :, None] * total[2])
    expected += full_self
    expected -= projected[0].T @ ((INNER * norm * N / (2 * ell + 1))[:, None] * projected[0])
    expected -= projected[1].T @ ((OUTER * norm * ell)[:, None] * projected[1])
    if complete_toroidal:
        expected += states[:nc].T @ toroidal(states[:nc]) - retained_toroidal

    work = H(states)
    np.testing.assert_allclose(states.T @ work, expected, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(H.adjoint()(states), work, rtol=3e-9, atol=3e-9)
    assert np.linalg.eigvalsh(expected).min() > 0
    assert H.materialized_matrix is None
    # Free-potential work is present during dynamics, not silently
    # restricted to the statically equilibrated current subspace.
    assert np.linalg.norm(work[nc:, 0]) > 1e-3

    if complete_toroidal:
        # A complete mass must evolve EVERY independent state, not
        # just give reasonable energy to the three sampled fields.
        # Materialization is deliberately limited to this tiny test.
        from coupled_dynamics import boundary_observations, prepare_energy
        from coupled_work import assemble_work, prepare_boundary
        from lower_surface_closure import lower_resistance
        from scipy.linalg import expm, solve
        from scipy.sparse.linalg import aslinearoperator
        from scripts.tools.check_igrf_source_solve import boundary_electric

        mass = H(np.eye(H.shape[0]))
        # Exercise the actual full-state preparation driver, including
        # its read-only geometry/metric backing, against the separately
        # composed and independently integrated magnetic form above.
        controls = dict(
            toroidal=dict(
                radial_order=8, intervals=8, m=3, longitudes=24, order=10, degree=3, rtol=1e-12
            ),
            poloidal=dict(
                degree=5,
                radial_order=nr,
                source_order=16,
                longitudes=24,
                method="direct",
                green_order=48,
                energy_order=48,
            ),
            scalar_self=dict(
                intervals=4, order=10, longitudes=20, resolvent_order=256, rtol=2e-12
            ),
            scalar_projection=dict(intervals=8, order=12, longitudes=32),
        )
        prepared, reconstructed = prepare_energy(
            geometry, coordinates, boundaries, scalars, controls, tmp_path
        )
        np.testing.assert_allclose(prepared(states), work, rtol=3e-9, atol=3e-9)
        np.testing.assert_allclose(reconstructed(states), modes, rtol=3e-12, atol=3e-12)
        scale = np.sqrt(np.diag(mass))
        normalized = mass / scale[:, None] / scale[None, :]
        np.testing.assert_allclose(normalized, normalized.T, atol=2e-9, rtol=2e-9)
        eigenvalues = np.linalg.eigvalsh(normalized)
        assert eigenvalues.min() > 0
        record_property("mass_minimum_scaled_eigenvalue", eigenvalues.min())
        record_property("mass_scaled_condition", eigenvalues[-1] / eigenvalues[0])

        # Drive is evaluated from physical boundary data, NOT chosen
        # as W times a desired state. Integrate both boundary work
        # forms directly, preserving the Hall antisymmetric part.
        load, forcing = np.zeros_like(mass), np.zeros(len(mass))
        boundary_fields = []
        tensors, drives = [], []
        for upper, (boundary, scalar, free) in enumerate(
            zip(boundaries, scalars, scalar_free, strict=True)
        ):
            form = boundary.form
            J = np.zeros((*form.weights.shape, 3, len(mass)))
            J[..., :nc] = boundary.current(np.eye(nc))[0]
            selection = slice(nc + nl, None) if upper else slice(nc, nc + nl)
            coefficients = np.eye(np.prod(scalar.shape))[:, free].reshape(*scalar.shape, -1)
            J[..., selection] = scalar.gradient(coefficients, rotated=True)
            n = form.normal.reshape(-1, 3)
            if upper:
                magnetic = np.cross(n[..., None], np.eye(3)[None], axis=1)
                _, tensor, drive = boundary_electric(dipole, OUTER * n, magnetic)
                drive = drive.reshape(*form.weights.shape, 3)
            else:
                tensor = lower_resistance(dipole, INNER * n)
                drive = np.zeros((*form.weights.shape, 3))
            tensor = tensor.reshape(*form.weights.shape, 3, 3)
            load += np.einsum("qvci,qvcj,qv->ij", J, tensor @ J, form.weights)
            forcing += np.einsum("qvci,qvc,qv->i", J, drive, form.weights)
            boundary_fields.append((J, tensor, drive, form.weights))
            scalar.factor(tensor, rotated=True)
            tensors.append(tensor)
            drives.append(drive)
            other, other_scalar, other_tensor, other_drive = prepare_boundary(
                {"trial_lower_interface_intervals": 2},
                geometry,
                coordinates,
                dipole,
                upper=bool(upper),
                source_rule=(*rule, 3),
                scalar_rule=(1, 1, 3),
            )
            np.testing.assert_array_equal(
                other.current(states[:nc])[0], boundary.current(states[:nc])[0]
            )
            np.testing.assert_array_equal(other_scalar.factorization, scalar.factorization)
            np.testing.assert_array_equal(other_tensor, tensor)
            if upper:
                np.testing.assert_array_equal(other_drive, drive)
            else:
                assert other_drive is None
        # Independently assembled physical work checks every block,
        # including Hall adjoints. An exact tiny current Schur inverse
        # makes the block preconditioner equal the complete inverse;
        # production uses its inexpensive current approximation.
        schur = load[:nc, :nc].copy()
        for indices in (np.arange(nc, nc + nl), np.arange(nc + nl, len(mass))):
            schur -= load[:nc, indices] @ solve(load[np.ix_(indices, indices)], load[indices, :nc])
        current_scale = np.linspace(0.7, 1.6, nc)
        current_inverse = aslinearoperator(
            current_scale[:, None] * solve(schur, np.diag(current_scale))
        )
        W, f, preconditioner, row_scale = assemble_work(
            boundaries, scalars, tensors, drives, current_inverse, current_scale
        )
        np.testing.assert_allclose(W(states), load @ states, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(W.adjoint()(states), load.T @ states, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(f, forcing, rtol=2e-11, atol=2e-11)
        rhs = load @ states
        np.testing.assert_allclose(preconditioner @ rhs, states, rtol=2e-9, atol=2e-9)
        np.testing.assert_allclose(preconditioner @ rhs[:, 0], states[:, 0], rtol=2e-9, atol=2e-9)
        assert np.all(row_scale > 0)
        assert W.materialized_matrix is None
        before = solve(load, -forcing)
        after = solve(load, -1.2 * forcing)
        generator = -solve(mass, load)
        times = np.array([0.0, 5.0, 20.0])
        trajectory = np.column_stack(
            [after + expm(generator * t) @ (before - after) for t in times]
        )
        np.testing.assert_allclose(trajectory[:, 0], before, rtol=2e-14, atol=2e-14)
        rates = generator @ (trajectory - after[:, None])
        assert np.linalg.norm(rates[:nc, 0]) > 0
        assert np.linalg.norm(rates[nc:, 0]) > 0
        energy_rate = np.sum(trajectory * H(rates), axis=0)
        boundary_power = np.zeros(len(times))
        for J, tensor, drive, weights in boundary_fields:
            current = J @ trajectory
            electric = tensor @ current + 1.2 * drive[..., None]
            boundary_power += np.einsum("qvcf,qvcf,qv->f", current, electric, weights)
        relative = np.max(np.abs(energy_rate + boundary_power)) / np.max(abs(boundary_power))
        assert relative < 2e-9
        record_property("dynamic_physical_power_relative_error", relative)
        observed, observed_power = boundary_observations(
            boundaries, scalars, tensors, drives, trajectory, rates, 1.2
        )
        np.testing.assert_allclose(
            observed_power.sum(axis=0), boundary_power, rtol=5e-12, atol=1e-13
        )
        for name, boundary in zip(("lower", "upper"), boundaries, strict=True):
            for j in range(len(times)):
                np.testing.assert_allclose(
                    observed[name + "_source"][..., 0, j],
                    boundary.current(trajectory[:nc, j])[1],
                    atol=1e-14,
                )
                np.testing.assert_allclose(
                    observed[name + "_source"][..., 1, j],
                    boundary.current(rates[:nc, j])[1],
                    atol=1e-14,
                )
