"""Unprojected volume FAC fields and full magnetic energy."""

import json

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.math import backend_context
from scipy.linalg import expm
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_field import current_profile, nonuniform_current
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_volume_field import (
    continuous_volume_field,
    physical_energy_matrix,
    ray_volume_rule,
)

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def dipole_volume_currents(points):
    """Independent alpha=(1,psi), psi=1/u, throughout the shell."""
    r = np.linalg.norm(points, axis=-1)
    psi = (points[..., :2] ** 2).sum(axis=-1) / r**3
    return dipole(points)[0][..., None] * np.stack((np.ones_like(psi), psi), axis=-1)[..., None, :]


def dipole_volume_fields(points):
    """Use curl(F(psi) grad(phi))=F'(psi) B0 independently."""
    r = np.linalg.norm(points, axis=-1)
    psi = (points[..., :2] ** 2).sum(axis=-1) / r**3
    B = np.stack((-points[..., 1], points[..., 0], np.zeros_like(r)), axis=-1) / r[..., None] ** 3
    return np.stack((B, B * psi[..., None] / 2), axis=-1)


def dipole_grazing_fields(points):
    """Two exact singular-cap fields, continued onto closed tubes.

    psi=1/u, curl(F(psi)*grad(phi))=F'(psi)*B0. For t=sqrt(1-R*psi),
    the cap currents alpha=(1,2*t-1)/t integrate to the fields below.
    Constant F on closed tubes has zero current, not zero field.
    """
    points = np.asarray(points)
    r, rho2 = np.linalg.norm(points, axis=-1), np.sum(points[..., :2] ** 2, axis=-1)
    psi = rho2 / r**3
    t = np.sqrt(np.maximum(0, 1 - OUTER * psi))
    F = 2 / OUTER * np.stack((1 - t, t - t**2), axis=-1)
    return np.cross([0, 0, 1], points)[..., None] * (F / rho2[..., None])[..., None, :]


def dipole_composite_fields(points, *, grazing=False):
    """Volume currents, sheets, potentials and optional grazing FACs."""
    r = np.linalg.norm(points, axis=-1)
    rho = np.linalg.norm(points[..., :2], axis=-1)
    ep = np.stack((-points[..., 1], points[..., 0], np.zeros_like(r)), axis=-1) / rho[..., None]
    B = np.zeros(points.shape[:-1] + (3, 5))
    B[..., :2] = dipole_volume_fields(points)
    B[..., 2] = ep * ((rho**2 / r**3 > 1 / OUTER) / (OUTER**2 * rho))[..., None]
    B[..., 2, 3] = 1
    B[..., 4] = dipole(points)[0]
    return np.concatenate((B, dipole_grazing_fields(points)), axis=-1) if grazing else B


def dipole_induction_electric(points, *, grazing=False):
    """Independent ideal E for arbitrary rates in the composite space.

    For twist F(psi), varpi^2 B0.grad(mu)=-psi^2. Thus
    Omega=(mu_ref-mu)*Fdot/psi^2, E=-Omega*grad(psi) gives
    curl(E)=-Fdot*grad(phi). On closed tubes mu_ref=0; on each cap
    mu_ref is its upper endpoint. These choices match continuously
    at the separator and keep the polar E bounded. The potential
    columns use the usual vector potentials, E=-Adot.
    """
    r = np.linalg.norm(points, axis=-1)
    rho2 = (points[..., :2] ** 2).sum(axis=-1)
    psi, mu = rho2 / r**3, points[..., 2] / r
    closed = psi > 1 / OUTER
    mu_ref = np.zeros_like(mu)
    mu_ref[~closed] = np.sign(mu[~closed]) * np.sqrt(1 - OUTER * psi[~closed])
    gradient = 2 * points / r[..., None] ** 3 - 3 * rho2[..., None] * points / r[..., None] ** 5
    gradient[..., 2] -= 2 * points[..., 2] / r**3
    rate = np.stack((psi, psi**2 / 2, closed / OUTER**2), axis=-1)
    E = np.zeros(points.shape[:-1] + (3, 5))
    E[..., :3] = (
        gradient[..., None] * ((mu - mu_ref) / psi**2)[..., None, None] * rate[..., None, :]
    )
    ez_cross_x = np.stack((-points[..., 1], points[..., 0], np.zeros_like(r)), axis=-1)
    E[..., 3] = -ez_cross_x / 2
    E[..., 4] = -ez_cross_x / r[..., None] ** 3
    if grazing:
        t = np.sqrt(np.maximum(0, 1 - OUTER * psi))
        F = 2 / OUTER * np.stack((1 - t, t - t**2), axis=-1)
        singular = (
            gradient[..., None] * ((mu - mu_ref) / psi**2)[..., None, None] * F[..., None, :]
        )
        E = np.concatenate((E, singular), axis=-1)
    return E


def dipole_volume_energy_rule(order, *, grazing=False):
    """Full-field volume samples split at the sheet intersections."""
    z, w = roots_legendre(order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii = OUTER - t**2
    wr = np.sqrt(OUTER - INNER) * t * w
    all_B, all_weights = [], []
    for r, weight in zip(radii, wr, strict=True):
        mu_sheet = np.sqrt(1 - r / OUTER)
        intervals = []
        if grazing:
            q = (z + 1) / 2
            cap = np.sqrt(mu_sheet**2 + (r / OUTER) * q**2)
            measure = (r / OUTER) * q / cap * w / 2
            intervals = [(-cap, measure), (mu_sheet * z, mu_sheet * w), (cap, measure)]
        else:
            intervals = [
                ((lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2)
                for lo, hi in ((-1, -mu_sheet), (-mu_sheet, mu_sheet), (mu_sheet, 1))
            ]
        for mu, measure in intervals:
            x = r * np.column_stack((np.sqrt(1 - mu**2), np.zeros(order), mu))
            all_B.append(dipole_composite_fields(x, grazing=grazing))
            all_weights.append(weight * r**2 * 2 * np.pi * measure)
    return np.concatenate(all_B), np.concatenate(all_weights)


@pytest.mark.parametrize("radius", [INNER, 1.07, 1.26, OUTER])
def test_ray_rule_integrates_the_actual_shell_without_self_cell_excision(radius):
    """Include the complete physical volume, also at both boundaries."""
    x = np.array([radius, 0, 0])
    y, w = ray_volume_rule(x, order=24, longitudes=48)
    s = np.linalg.norm(y - x, axis=-1)
    # |w|=dOmega ds/(4*pi); undo the exact kernel cancellation.
    volume = np.sum(4 * np.pi * np.linalg.norm(w, axis=-1) * s**2)
    np.testing.assert_allclose(volume, 4 * np.pi / 3 * (OUTER**3 - INNER**3), rtol=2e-11)
    assert np.linalg.norm(y, axis=-1).min() >= INNER - 5e-15
    assert np.linalg.norm(y, axis=-1).max() <= OUTER + 5e-15


def test_nonuniform_dipole_volume_field_converges_at_both_boundaries_and_inside():
    """Refine quadrature without changing either current profile."""
    points = np.array([[1.2, 0.1, 0.3], [0, 0, INNER], [OUTER, 0, 0]])
    reference = dipole_volume_fields(points)
    errors = []
    for order in (10, 16, 24):
        computed = continuous_volume_field(
            dipole_volume_currents, points, order=order, longitudes=2 * order
        )
        errors.append(np.linalg.norm(computed - reference) / np.linalg.norm(reference))
    assert errors[2] < errors[1] / 100 < errors[0] / 100
    assert errors[-1] < 5e-10


def test_volume_source_columns_commute_with_state_and_rate_contraction():
    """The same magnetic columns act on states and their ODE rates."""
    points = np.array([[1.2, 0.1, 0.3]])
    amplitudes = np.array([[0.7, -0.1], [-0.2, 0.4]])
    B = continuous_volume_field(dipole_volume_currents, points, order=12, longitudes=24)
    contracted = continuous_volume_field(
        lambda y: dipole_volume_currents(y) @ amplitudes,
        points,
        order=12,
        longitudes=24,
        batch_size=357,
    )
    np.testing.assert_allclose(contracted, B @ amplitudes, atol=2e-15, rtol=2e-14)


def test_prepared_boundary_flux_preserves_units_and_the_same_green_inverse():
    """Integrate endpoint currents once, not once per observation."""
    mu, w = roots_legendre(64)
    phi = np.arange(128) * 2 * np.pi / 128
    n = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    solid_angle = np.repeat(w * 2 * np.pi / 128, 128)
    rule = {}
    for r in (INNER, OUTER):
        x = r * n
        flux = r**2 * np.einsum("pc,pcm->pm", n, dipole_volume_currents(x)) * solid_angle[:, None]
        rule[r] = x, flux
        np.testing.assert_allclose(flux.sum(axis=0), 0, atol=3e-14)
    points = np.array([[1.2, 0.1, 0.3], [0.3, -0.9, 0.8]])
    actual = continuous_volume_field(
        dipole_volume_currents, points, order=24, longitudes=48, boundary_rule=rule
    )
    np.testing.assert_allclose(actual, dipole_volume_fields(points), atol=4e-10, rtol=3e-9)


def test_igrf_volume_field_matches_independent_solid_harmonic_ampere_primitive():
    """Recover sum(x cross B_n/n), not a previous reconstruction."""
    with backend_context("numpy"):
        background = igrf_snapshot()
        points = np.array([[1.2, 0.1, 0.3], [0, 0, INNER], [OUTER, 0, 0]])
        computed = continuous_volume_field(
            lambda y: background(y)[0][..., None], points, order=24, longitudes=48
        )
        reference = background(points)[1][..., :1]
    assert np.linalg.norm(computed - reference) / np.linalg.norm(reference) < 2e-9


def test_unprojected_volume_field_recovers_current_and_divergence_by_differentiation():
    """Differentiate magnetic values independently of the source."""
    x, h = np.array([1.2, 0.1, 0.3]), 2e-3
    points = x + np.array([k * h * e for e in np.eye(3) for k in (-2, -1, 1, 2)])
    B = continuous_volume_field(dipole_volume_currents, points, order=28, longitudes=56)
    B = B.reshape(3, 4, 3, 2)
    dx, dy, dz = (B[:, 0] - 8 * B[:, 1] + 8 * B[:, 2] - B[:, 3]) / (12 * h)
    curl = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
    np.testing.assert_allclose(curl, dipole_volume_currents(x[None])[0], atol=1e-8, rtol=5e-8)
    np.testing.assert_allclose(dx[0] + dy[1] + dz[2], 0, atol=1e-8)


def test_batched_nonuniform_igrf_currents_recover_independent_tube_labels():
    """The reference does not use the inverse tracer's interpolation."""
    with backend_context("numpy"):
        field = igrf_snapshot()
        u = np.repeat([1.2, 1.49, 1.8, 2.25], 4)
        v = np.tile([0.1, 1.3, 2.6, 4.9], 4)
        x, B, _ = apex_sphere_samples(field, u, v, 1.16)
        alpha = current_profile(u, v)
        alpha[u >= 2.2] = 0
        expected = B[..., None] * alpha[None, :, None]
        actual = nonuniform_current(field, x, batch_size=19)
        control = nonuniform_current(field, x, batch_size=7, rtol=2e-11)
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-10)
    np.testing.assert_allclose(actual, control, rtol=2e-7, atol=2e-10)


def test_full_gap_energy_keeps_volume_volume_and_current_potential_cross_terms():
    """A solenoidal polynomial has nonzero normal/current cross work.

    Use b1=(0,x^2/2,0), b2=(0,1,0). This is an independent Gram test,
    not a claim that its curl is IGRF-aligned. The lower normal trace
    is deliberately tested separately below.
    """
    z, wz = roots_legendre(12)
    r = (INNER + OUTER + (OUTER - INNER) * z) / 2
    wr = (OUTER - INNER) * wz / 2
    phi = np.arange(24) * 2 * np.pi / 24
    directions = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    points = (r[:, None, None] * directions).reshape(-1, 3)
    weight = (wr[:, None] * r[:, None] ** 2 * np.repeat(wz * 2 * np.pi / 24, 24)).ravel()
    polynomial = np.zeros((len(points), 3, 2))
    polynomial[:, 1, 0] = points[:, 0] ** 2 / 2
    polynomial[:, 1, 1] = 1
    H, below = physical_energy_matrix(polynomial, weight, np.zeros((1, 2)), [1])
    exact = np.array(
        [
            [np.pi * (OUTER**7 - INNER**7) / 35, 2 * np.pi * (OUTER**5 - INNER**5) / 15],
            [2 * np.pi * (OUTER**5 - INNER**5) / 15, 4 * np.pi * (OUTER**3 - INNER**3) / 3],
        ]
    )
    np.testing.assert_allclose(H, exact, rtol=2e-14)
    np.testing.assert_array_equal(below, 0)
    amplitudes, rates = np.array([0.7, -0.2]), np.array([0.3, 0.1])
    direct = np.einsum("pc,pc,p", polynomial @ amplitudes, polynomial @ rates, weight)
    np.testing.assert_allclose(amplitudes @ H @ rates, direct, rtol=2e-14)
    # Dropping cross terms must be detectably wrong.
    assert abs(amplitudes @ np.diag(np.diag(H)) @ rates - direct) > 0.01


def test_lower_ball_energy_continues_total_normal_trace_including_cross_terms():
    """Compare with a separate volume integral of regular harmonics."""
    with backend_context("numpy"):
        basis = SHBasis(3, 3, legendre_method="scipy")
        z, wz = roots_legendre(10)
        phi = np.arange(20) * 360 / 20
        grid = SphericalGrid(theta=np.rad2deg(np.arccos(z))[:, None], phi=phi[None])
        normal = np.random.default_rng(41).normal(size=(basis.coefficient_count, 3))
        n = np.asarray(basis.n)
        Y = np.asarray(basis.scalar_evaluation_array(grid))
        grad = np.asarray(basis.surface_gradient_array(grid))
        r, wr = INNER * (z + 1) / 2, INNER * wz / 2
        reference = np.zeros((3, 3))
        for radius, weight in zip(r, wr, strict=True):
            coefficients = (radius / INNER) ** (n[:, None] - 1) * normal
            B = np.concatenate(((Y @ coefficients)[None], grad @ (coefficients / n[:, None])))
            reference += (
                weight
                * radius**2
                * np.einsum("cpi,cpj,p->ij", B, B, np.repeat(wz * 2 * np.pi / 20, 20))
            )
        _, actual = physical_energy_matrix(np.zeros((1, 3, 3)), [0], normal, n)
    np.testing.assert_allclose(actual, reference, atol=3e-14, rtol=3e-14)
    with pytest.raises(ValueError, match="monopole"):
        physical_energy_matrix(np.zeros((1, 3, 1)), [0], np.zeros((1, 1)), [0])


def test_volume_sheet_and_potential_energies_are_one_physical_gram_matrix():
    """Include sheet-volume interactions, not just self energies.

    The dipole reference has two volume FAC modes, one paired sheet,
    one uniform potential and one decaying dipole potential. The lower
    ball continues the latter two, not their fictitious Green returns.
    Geometry-aligned quadrature resolves the sheet without smearing it.
    """
    matrices = []
    for order in (6, 12, 24):
        B, weights = dipole_volume_energy_rule(order)
        inner_normal = np.array([[0, 0, 0, 1, 2 / INNER**3]])
        gap, ball = physical_energy_matrix(B, weights, inner_normal, [1])
        H = gap + ball
        matrices.append(H)
    # Analytic whole-shell volume/FAC blocks and lower-ball cross term.
    np.testing.assert_allclose(H[0, 0], 8 * np.pi / 3 * (1 / INNER - 1 / OUTER), rtol=1e-13)
    np.testing.assert_allclose(H[0, 1], 8 * np.pi / 15 * (INNER**-2 - OUTER**-2), rtol=1e-13)
    np.testing.assert_allclose(H[1, 1], 16 * np.pi / 105 * (INNER**-3 - OUTER**-3), rtol=1e-13)
    np.testing.assert_allclose(H[3, 4], 8 * np.pi / 3, rtol=1e-13)
    assert H[0, 2] > 0.1 and H[1, 2] > 0.01
    assert np.linalg.eigvalsh(H).min() > 0
    coarse, fine = (
        np.linalg.norm(matrices[1] - matrices[0]),
        np.linalg.norm(matrices[2] - matrices[1]),
    )
    assert fine < coarse / 100
    assert fine / np.linalg.norm(H) < 1e-10
    # The same evolving amplitudes use ALL terms in U and dU/dt.
    state, rate = np.array([0.7, -0.4, 0.2, 0.1, -0.15]), np.array([0.1, 0.2, -0.3, 0.15, 0.1])
    direct_power = np.einsum("pc,pc,p", B @ state, B @ rate, weights) + state @ ball @ rate
    np.testing.assert_allclose(state @ H @ rate, direct_power, rtol=5e-14)
    assert abs(state @ (H - np.diag(np.diag(H))) @ rate) > 0.1


def test_singular_volume_energy_matches_independent_field_line_inductance():
    """Integrate along dipole lines analytically, not by sampling B.

    For b=F(psi)*grad(phi), integrating in mu=cos(theta) gives
    H_ij=4*pi*int F_i*F_j*Delta(mu)/psi^2 dpsi. This independently
    checks the full smooth/singular/sheet current block and cross terms.
    """
    z, w = roots_legendre(48)
    reference = np.zeros((5, 5))
    for region in ("closed", "cap"):
        q = (z + 1) / 2
        if region == "closed":
            mu = np.sqrt(1 - INNER / OUTER) * q
            psi = (1 - mu**2) / INNER
            measure = 8 * np.pi / INNER * mu**2 * np.sqrt(1 - INNER / OUTER) * w / 2 / psi**2
            F = np.stack(
                (
                    psi,
                    psi**2 / 2,
                    np.full_like(psi, OUTER**-2),
                    np.full_like(psi, 2 / OUTER),
                    np.zeros_like(psi),
                ),
                axis=-1,
            )
        else:
            psi = (1 - q**2) / OUTER
            mu = np.sqrt(1 - INNER * psi)
            length = (OUTER - INNER) * psi / (mu + q)
            measure = 8 * np.pi / OUTER * q * length * w / 2 / psi**2
            F = np.stack(
                (psi, psi**2 / 2, np.zeros_like(psi), 2 / OUTER * (1 - q), 2 / OUTER * (q - q**2)),
                axis=-1,
            )
        reference += np.einsum("pi,pj,p->ij", F, F, measure)
    B, weights = dipole_volume_energy_rule(64, grazing=True)
    gap, _ = physical_energy_matrix(B, weights, np.zeros((1, 7)), [1])
    indices = [0, 1, 2, 5, 6]
    np.testing.assert_allclose(gap[np.ix_(indices, indices)], reference, atol=8e-11, rtol=8e-11)
    assert np.linalg.eigvalsh(reference).min() > 0
    assert np.linalg.norm(reference - np.diag(np.diag(reference))) > 0.1


@pytest.mark.parametrize("grazing", [False, True])
def test_composite_induction_field_is_ideal_and_satisfies_volume_faraday(grazing):
    """Check the varying potential, volume-current and sheet columns."""
    points = np.array([[1.2, 0.1, 0.3], [-0.7, 0.4, 0.9]])
    E = dipole_induction_electric(points, grazing=grazing)
    np.testing.assert_allclose(np.einsum("pc,pcm->pm", dipole(points)[0], E), 0, atol=2e-15)
    h = 1e-4
    derivative = []
    for offset in h * np.eye(3):
        mm, m, p, pp = (
            dipole_induction_electric(points + k * offset, grazing=grazing) for k in (-2, -1, 1, 2)
        )
        derivative.append((mm - 8 * m + 8 * p - pp) / (12 * h))
    dx, dy, dz = derivative
    curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
    np.testing.assert_allclose(
        curl, -dipole_composite_fields(points, grazing=grazing), atol=2e-11, rtol=2e-10
    )


@pytest.mark.parametrize("change_particular_inverse", [False, True])
@pytest.mark.parametrize("grazing", [False, True])
def test_composite_energy_and_boundary_work_close_on_one_resolved_trajectory(
    change_particular_inverse, grazing, record_property
):
    """Re-solve a dipole benchmark from an initially steady state.

    Forcing comes from an independently constructed ideal E, not H.
    This is a manufactured dipole benchmark with five or seven states,
    including singular FACs when grazing=True. It is NOT the
    non-manufactured IGRF boundary-loaded solve. It checks full energy
    and cross terms against boundary and volume induction together.
    Also change the current particular inverse by adding independent
    potential fields. The re-solved physical trajectory must not change.
    This tests represented harmonic freedom, not arbitrary unresolved
    continuation choices in a finite general IGRF space.
    """
    errors = []
    times, tau = np.array([0, 0.1, 0.5, 2, 5]), 0.7
    initial = np.array([0.7, -0.4, 0.2, 0.1, -0.15])
    change = np.array([0.1, 0.2, -0.3, 0.15, 0.1])
    if grazing:
        initial, change = np.r_[initial, 0.13, -0.08], np.r_[change, -0.04, 0.09]
    count = len(initial)
    coordinates = np.eye(count)
    if change_particular_inverse:
        coordinates[3, 0], coordinates[4, 2] = 0.7, -0.4
    physical_initial, physical_change = initial.copy(), change.copy()
    initial, change = np.linalg.solve(coordinates, np.stack((initial, change), axis=-1)).T
    for order in (16, 32, 64) if grazing else (8, 16, 32):
        B, weights = dipole_volume_energy_rule(order, grazing=grazing)
        normal = np.zeros((1, count))
        normal[0, 3:5] = [1, 2 / INNER**3]
        normal = normal @ coordinates
        gap, ball = physical_energy_matrix(B @ coordinates, weights, normal, [1])
        H = gap + ball
        D, W = np.zeros_like(H), np.zeros_like(H)
        boundary_rows = []
        z, w = roots_legendre(order)
        for r in (INNER, OUTER):
            mu_sheet = np.sqrt(1 - r / OUTER)
            mu_cap = np.sqrt(mu_sheet**2 + (1 - mu_sheet**2) * ((z + 1) / 2) ** 2)
            cap_weight = w / 2 * (1 - mu_sheet**2) * (z + 1) / (2 * mu_cap)
            mu = np.r_[-mu_cap, z * mu_sheet, mu_cap]
            area = 2 * np.pi * r**2 * np.r_[cap_weight, w * mu_sheet, cap_weight]
            keep = area > 0
            mu, area = mu[keep], area[keep]
            x = r * np.column_stack((np.sqrt(1 - mu**2), np.zeros(len(mu)), mu))
            n = x / r
            magnetic = dipole_composite_fields(x, grazing=grazing) @ coordinates
            background = dipole(x)[0]
            bhat = background / np.linalg.norm(background, axis=-1)[:, None]
            if r == INNER:
                below = np.zeros_like(magnetic)
                below[:, 2, 3], below[:, 2, 4] = 1, 2 / INNER**3
                below = below @ coordinates
                load = np.cross(n[..., None], magnetic - below, axis=1)
                electric = load - bhat[..., None] * np.einsum("pc,pcm->pm", bhat, load)[:, None]
                electric += 0.3 * np.cross(load, bhat[..., None], axis=1)
            else:
                load = -np.cross(n[..., None], magnetic, axis=1)
                c = np.sum(bhat * n, axis=-1)
                tangent = bhat - c[:, None] * n
                dot = np.einsum("pc,pcm->pm", tangent, load)
                electric = load - tangent[..., None] * (dot / (1 + abs(c[:, None])))[:, None]
                electric -= n[..., None] * (np.sign(c[:, None]) * dot)[:, None]
            induced = dipole_induction_electric(x, grazing=grazing) @ coordinates
            D += np.einsum("pci,pcj,p->ij", load, electric, area)
            W += np.einsum("pci,pcj,p->ij", load, induced, area)
            boundary_rows.append((load, electric, induced, area))
        # Independent integration by parts, including cross terms.
        work_error = np.linalg.norm(H + W) / np.linalg.norm(H)
        A = np.linalg.solve(H, -D)
        forcing = np.stack(
            (D @ (initial + change), -D @ change, -D @ change / tau - W @ change / tau**2), axis=-1
        )
        augmented = np.zeros((count + 3, count + 3))
        augmented[:count, :count], augmented[:count, count:] = A, np.linalg.solve(H, forcing)
        (
            augmented[count + 1, count + 1],
            augmented[count + 2, count + 2],
            augmented[count + 2, count + 1],
        ) = -1 / tau, -1 / tau, 1
        steady = np.linalg.solve(D, forcing[:, 0] + forcing[:, 1])
        state = np.array([(expm(augmented * t) @ np.r_[steady, 1, 1, 0])[:count] for t in times])
        drive = np.stack((np.ones_like(times), np.exp(-times / tau), times * np.exp(-times / tau)))
        rate = state @ A.T + (np.linalg.solve(H, forcing) @ drive).T
        expected = initial + (1 - (1 + times / tau) * np.exp(-times / tau))[:, None] * change
        expected_rate = (times * np.exp(-times / tau) / tau**2)[:, None] * change
        boundary_error = 0.0
        power = np.zeros_like(times)
        for load, electric, induced, area in boundary_rows:
            prescribed = induced @ expected_rate.T - electric @ expected.T
            actual_E = electric @ state.T + prescribed
            boundary_error = max(boundary_error, np.linalg.norm(actual_E - induced @ rate.T))
            power -= np.einsum("pct,pct,p->t", load @ state.T, actual_E, area)
        # Actual solved states/rates, not a separate trajectory.
        energy_rate = np.einsum("ti,ij,tj->t", state, H, rate)
        np.testing.assert_allclose(energy_rate, power, atol=2e-13, rtol=2e-12)
        # A coordinate-invariant zero-rate check, including rescaled
        # and near-correlated current coordinates; no SVD truncation.
        np.testing.assert_allclose(np.linalg.cholesky(H).T @ rate[0], 0, atol=5e-14)
        current_points = np.array([[1.2, 0.1, 0.3], [-0.7, 0.4, 0.9]])
        current = dipole_volume_currents(current_points)
        current_indices = [0, 1]
        if grazing:
            psi = (
                np.sum(current_points[:, :2] ** 2, axis=-1)
                / np.linalg.norm(current_points, axis=-1) ** 3
            )
            cap = psi < 1 / OUTER
            t = np.sqrt(1 - OUTER * psi[cap])
            alpha = np.zeros((len(psi), 2))
            alpha[cap] = np.stack((np.ones_like(t), 2 * t - 1), axis=-1) / t[:, None]
            current = np.concatenate(
                (current, dipole(current_points)[0][..., None] * alpha[:, None]), axis=-1
            )
            current_indices += [5, 6]
        current_error = np.linalg.norm(
            current @ (state[:, current_indices] - expected[:, current_indices]).T
        ) / np.linalg.norm(current @ expected[:, current_indices].T)
        errors.append((work_error, current_error, boundary_error))
    # The grazing case adds an integrable square-root corner to the
    # energy quadrature; its refinement is algebraic, not spectral.
    assert errors[1][0] < errors[0][0] / (30 if grazing else 100)
    assert errors[2][0] < (1e-11 if grazing else 1e-12)
    np.testing.assert_allclose(state, expected, atol=1e-9, rtol=1e-8)
    physical_expected = (
        physical_initial
        + (1 - (1 + times / tau) * np.exp(-times / tau))[:, None] * physical_change
    )
    np.testing.assert_allclose(state @ coordinates.T, physical_expected, atol=1e-9, rtol=1e-8)
    assert max(errors[-1]) < 2e-8
    # Independently check the sheet current on this same solved history,
    # including its rate, rather than checking only volume FACs.
    r = 1.2
    point = np.array([r * np.sqrt(r / OUTER), 0, r * np.sqrt(1 - r / OUTER)])
    grad_psi = 2 * point / r**3 - 3 * point[0] ** 2 * point / r**5
    grad_psi[2] -= 2 * point[2] / r**3
    grad_u = -(OUTER**2) * grad_psi
    normal = grad_u / np.linalg.norm(grad_u)
    amplitudes = np.concatenate((state, rate)) @ coordinates.T
    expected_K = dipole(point)[0][:, None] / np.linalg.norm(grad_u) * amplitudes[:, 2]
    # Finite-area Ampere includes both the delta sheet and the
    # integrable grazing FAC. For an axisymmetric field, rho*b_phi=F;
    # differences equal the current flux integral int alpha dpsi.
    for width in (0.002, 0.0005, 0.000125):
        psi = 1 / OUTER + width * np.array([-1, 1])
        rho = np.sqrt(r**3 * psi)
        band = np.column_stack((rho, np.zeros(2), np.sqrt(r**2 - rho**2)))
        magnetic = dipole_composite_fields(band, grazing=grazing) @ amplitudes.T
        enclosed = rho[1] * magnetic[1, 1] - rho[0] * magnetic[0, 1]
        flux = np.zeros(count)
        flux[:3] = [2 * width, 2 * width / OUTER, 1 / OUTER**2]
        if grazing:
            t = np.sqrt(OUTER * width)
            flux[5:] = 2 / OUTER * np.array([t, t**2 - t])
        np.testing.assert_allclose(enclosed, amplitudes @ flux, atol=2e-14, rtol=2e-13)
    jump_errors = []
    offsets = (0.002, 0.001, 0.0000625, 0.000015625) if grazing else (0.002, 0.001)
    for offset in offsets:
        jump = (
            dipole_composite_fields(point + offset * normal, grazing=grazing)
            - dipole_composite_fields(point - offset * normal, grazing=grazing)
        ) @ amplitudes.T
        measured_K = np.cross(normal[:, None], jump, axis=0)
        jump_errors.append(np.linalg.norm(measured_K - expected_K) / np.linalg.norm(expected_K))
    # A continuous square-root cusp contributes O(sqrt(offset)) to
    # raw paired probes, but does not add a delta-function sheet.
    assert jump_errors[1] < (0.8 if grazing else 0.51) * jump_errors[0]
    assert jump_errors[-1] < 0.02  # Raw finite-offset probes, no correction.
    record_property("work_current_boundary_refinement_errors", json.dumps(errors))
    record_property("raw_sheet_jump_errors", json.dumps(jump_errors))
    record_property("state", json.dumps(state.tolist()))
    record_property("rate", json.dumps(rate.tolist()))
