"""Independent spherical identities for the boundary-work diagnostic."""

import numpy as np
import pytest
from experiments.igrf.boundary_work import harmonic_load_work_grid
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.integrate import quad_vec
from scipy.special import eval_legendre, roots_legendre
from scripts.tools.check_igrf_boundary_work import (
    boundary_work,
    evaluate_lower_source_interpolant,
    interpolate_lower_current,
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
    interpolate_upper_sources,
    lower_loads,
    lower_potential_endpoints,
    lower_source_work,
    source_hermite_breaks,
    source_hermite_weights,
    surface_curl_coefficients,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_lower_space import steady_lower_potential
from scripts.tools.check_igrf_regular_cap import (
    cap_residue_lifting,
    refine_potential_energy,
    regular_cap_coordinates,
)
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_upper_space import (
    enrich_upper_system,
    grazing_potential_array,
    interior_surface_potential_kernel,
    steady_upper_potential,
)

from tests.test_igrf_current_projection import dipole


def test_harmonic_load_work_preserves_hall_and_rejects_unseen_tensor_modes():
    """Degrees above 2L cannot change work between degree-L currents."""
    from scripts.tools.check_igrf_spectral_energy import source_pairings

    degree, radius = 3, 1.6
    basis = SHBasis(2 * degree, 2 * degree, min_degree=0, legendre_method="scipy")
    z, w = roots_legendre(18)
    az = 0.193 + 2 * np.pi * np.arange(41) / 41
    x = np.sqrt(1 - z**2)[:, None] * np.exp(1j * az)
    n = np.column_stack((x.real.ravel(), x.imag.ravel(), np.repeat(z, len(az))))
    area = radius**2 * np.repeat(w * 2 * np.pi / len(az), len(az))

    def currents(normal):
        x, y, z = normal.T
        zero = np.zeros_like(x)
        # Angular rotations of x, y, xy and x^3-3xy^2.
        grad = np.stack(
            (
                np.array([1 + zero, zero, zero]),
                np.array([zero, 1 + zero, zero]),
                np.array([y, x, zero]),
                np.array([3 * (x * x - y * y), -6 * x * y, zero]),
            ),
            axis=-1,
        ).transpose(1, 0, 2)
        return np.cross(normal[..., None], grad, axis=1) / radius

    skew = np.array([[0, -1, 0.4], [1, 0, 0], [-0.4, 0, 0]])
    coeff = 0.7 + n[:, 2] + 0.13 * n[:, 0]
    tensor = np.eye(3)[None] + coeff[:, None, None] * skew
    k = currents(n)
    expected = np.einsum("p,pci,pcj->ij", area, k, tensor @ k)
    # For the two dipoles, (n × ex) × (n × ey) = n_z n.
    # The odd part of the load integrates to zero on the sphere.
    np.testing.assert_allclose(expected[0, 1], -0.7 * 4 * np.pi / 3)
    for added in (0, 100):
        invisible = added * eval_legendre(2 * degree + 1, n[:, 2])
        load = tensor + invisible[:, None, None] * skew
        measured = np.einsum("p,pci,pcj->ij", area, k, load @ k)
        np.testing.assert_allclose(measured, expected, atol=5e-12)
        moments = source_pairings(n, basis, area[:, None] * load.reshape(-1, 9))
        pts, weighted = harmonic_load_work_grid(degree, moments.reshape(-1, 3, 3))
        k_grid = currents(pts)
        work = np.einsum("pci,pcj->ij", k_grid, weighted @ k_grid)
        np.testing.assert_allclose(work, expected, atol=5e-12)


pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_boundary_checks_count_coordinates_not_raw_basis_rows():
    """Rectangular coordinate maps retain the correct current block."""
    from experiments.igrf.boundary_checks import steady_checks, steady_logarithmic_control

    trial = dict(upper_interface_start=0, upper_potential_coordinates=np.eye(8, 2))
    assert (
        steady_checks(
            trial,
            None,
            np.empty((0, 0)),
            np.zeros((350, 1)),
            np.zeros((250, 1)),
            np.ones(3),
            source_order=4,
            step=1e-4,
            lines=(),
        )
        == []
    )
    rng = np.random.default_rng(91)
    trial.update(
        upper_interface_start=5,
        lower_interface_longitude_degree=0,
        lower_interface_intervals=1,
        lower_interface_order=4,
        lower_potential_degree=0,
        lower_interface_coordinates=rng.normal(size=(10, 5)),
    )
    A = rng.normal(size=(10, 10))
    D, f = A.T @ A + np.eye(10), rng.normal(size=10)
    state, report = steady_logarithmic_control(D, f, trial)
    original = np.linalg.solve(D, -f)
    expected = np.linalg.norm(state[7:] - original[7:]) / np.linalg.norm(original[7:])
    assert report["relative_current_coordinate_change"] == pytest.approx(expected)


def test_boundary_observer_counts_rectangular_paired_potentials(monkeypatch):
    """Scalar coordinates are columns, not raw source rows."""
    from experiments.igrf import boundary_checks as checks

    def geometry(_, labels):
        points = np.broadcast_to([0.0, 0.0, INNER], (len(labels), 2, 3)).copy()
        J = np.zeros((len(labels), 3, 2, 3))
        J[:, 0, :, 0], J[:, 1, :, 1] = 1, 1
        return points, J

    def modes(h, g, table, *args, **kwargs):
        result = np.zeros((len(table["points"]), 3, 3))
        result[:, 0] = [1, 2, 4]  # One current and two paired potentials.
        return result

    monkeypatch.setattr(checks, "tube_jacobian", geometry)
    monkeypatch.setattr(
        checks, "igrf_snapshot", lambda: lambda x: (np.tile([0, 0, 1], (len(x), 1)),)
    )
    monkeypatch.setattr(checks, "lower_sheet_current_array", lambda *a, **k: None)
    monkeypatch.setattr(checks, "lower_potential_array", lambda *a, **k: (None, None))
    monkeypatch.setattr(checks, "boundary_modes", modes)
    trial = dict(
        upper_interface_start=0,
        upper_potential_coordinates=np.eye(8, 2),
        paired_lower_coordinates=np.eye(7, 2),
    )
    rows = checks.steady_checks(
        trial,
        {"closed": None},
        None,
        np.zeros((350, 1)),
        None,
        np.array([10.0, 20.0, 3.0, 4.0, 5.0]),
        source_order=2,
        step=1e-4,
        lines=(("closed", 0.8, 1.3),),
    )
    assert len(rows) == 3  # Both boundaries and their mapping comparison.


def test_source_work_reassembles_potentials_and_preserves_both_hall_directions():
    """All lower blocks use the same physical constitutive law."""
    rng = np.random.default_rng(37)
    points = rng.normal(size=(29, 3))
    points *= INNER / np.linalg.norm(points, axis=1)[:, None]
    n = points / INNER
    potential, current = [rng.normal(size=(29, 3, size)) for size in (4, 3)]
    for field in (potential, current):
        field -= n[..., None] * np.einsum("pc,pck->pk", n, field)[:, None]
    weights = rng.uniform(0.1, 1, len(points))
    pp, pc, cp, cc = lower_source_work(dipole, points, weights, potential, current)
    K = np.concatenate((potential, current), axis=-1)
    _, E, _ = boundary_electric(dipole, points, K, sheet_current=K)
    expected = np.einsum("pci,pcj,p->ij", K, E, weights)
    actual = np.block([[pp, pc], [cp, cc]])
    np.testing.assert_allclose(actual, expected, atol=2e-16, rtol=3e-12)
    assert np.linalg.norm(pc - cp.T) > 0.1 * np.linalg.norm(pc)
    # The same contract can separate old lower work from a saved total
    # containing an unchanged upper boundary, with no free potentials.
    pp, pc, cp, cc = lower_source_work(dipole, points, weights, potential[..., :0], current)
    np.testing.assert_allclose(cc, expected[4:, 4:])
    assert pp.shape == (0, 0)
    assert pc.shape == (0, 3)
    assert cp.shape == (3, 0)


def test_source_work_resolves_small_difference_before_quadratic_integration():
    """Combine overlapping trial fields before quadratic integration.

    All physical loads stay fixed as the raw coordinate representation
    becomes nearly dependent. This tests both Hall cross directions,
    not just a Euclidean norm or a positive diagonal.
    """
    rng = np.random.default_rng(831)
    points = rng.normal(size=(43, 3))
    points *= INNER / np.linalg.norm(points, axis=1)[:, None]
    n = points / INNER
    physical = rng.normal(size=(len(points), 3, 2))
    physical -= n[..., None] * np.einsum("pc,pck->pk", n, physical)[:, None]
    weights = rng.uniform(0.1, 1, len(points))
    expected = lower_source_work(dipole, points, weights, physical, physical[..., :0])[0]
    delta = 1e-6
    raw = np.stack((physical[..., 0], physical[..., 0] + delta * physical[..., 1]), axis=-1)
    transform = np.array([[1, -1 / delta], [0, 1 / delta]])
    direct = lower_source_work(dipole, points, weights, raw @ transform, raw[..., :0])[0]
    np.testing.assert_allclose(direct, expected, rtol=2e-9, atol=1e-12)
    # The rejected order of operations loses the small squared term.
    rounded = lower_source_work(dipole, points, weights, raw, raw[..., :0])[0]
    cancelled = transform.T @ rounded @ transform
    assert np.linalg.norm(direct - expected) < 1e-3 * np.linalg.norm(cancelled - expected)


def test_source_current_update_reproduces_rotation_at_target_points():
    """Interpolate grad(chi) before rotating with n(target)."""

    def table(mu, count):
        blocks = []
        for region in (0, 1):
            for leg in (0, 1):
                angle = (
                    np.arcsin(mu)
                    if region
                    else np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))
                )
                a, v = np.broadcast_arrays(angle[:, None], np.arange(count) * 2 * np.pi / count)
                z = np.broadcast_to(mu[:, None], a.shape).ravel() * (-1) ** leg
                n = np.column_stack(
                    (
                        np.sqrt(1 - z**2) * np.cos(v.ravel()),
                        np.sqrt(1 - z**2) * np.sin(v.ravel()),
                        z,
                    )
                )
                blocks.append(
                    dict(
                        points=INNER * n,
                        labels=np.column_stack((a.ravel(), v.ravel(), np.ones(a.size))),
                        region=np.full(a.size, region),
                        leg=np.full(a.size, leg),
                    )
                )
        return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}

    z, _ = roots_legendre(4)
    source, target = table((z + 1) / 2, 12), table(np.array([0.03, 0.35, 0.81]), 24)
    n = source["points"] / INNER
    gradient = (np.array([0, 0, 1]) - n[:, 2, None] * n)[..., None] / INNER
    cf = np.concatenate((0.3 * gradient, -0.7 * gradient), axis=-1)
    actual = interpolate_lower_current(
        np.concatenate((cf, gradient), axis=-1), source, target, current_columns=2
    )
    expected = interpolate_lower_sources(cf, source, target)
    g = interpolate_lower_sources(gradient, source, target)
    expected[..., 0] += np.cross(target["points"] / INNER, g[..., 0])
    np.testing.assert_allclose(actual, expected, atol=3e-15)
    prematurely_rotated = cf.copy()
    prematurely_rotated[..., 0] += np.cross(n, gradient[..., 0])
    wrong = interpolate_lower_sources(prematurely_rotated, source, target)
    assert np.linalg.norm(wrong - expected) > 1e-3 * np.linalg.norm(expected)


def test_cap_residue_lifting_changes_only_the_bounded_potential_part():
    """Keep the physical residue, with no polar density or width."""
    from numpy.polynomial.legendre import legvander

    current = np.random.default_rng(41).normal(size=(2, 4, 3, 2))
    original = current.copy()
    lifting = cap_residue_lifting(current)
    np.testing.assert_array_equal(current, original)
    signs = (-1.0) ** np.arange(4)
    residue = np.einsum("p,lpmt->lmt", signs, current)
    np.testing.assert_allclose(np.einsum("p,lpmt->lmt", signs, lifting), residue, atol=8e-16)
    t = np.linspace(0, 1, 31)
    numerator = np.einsum("qp,lpmt->lqmt", legvander(2 * t - 1, 3), lifting)
    np.testing.assert_allclose(
        numerator, (1 - t**2)[None, :, None, None] * residue[:, None], atol=2e-15
    )
    np.testing.assert_allclose(lifting.sum(axis=1), 0, atol=2e-16)
    # The change lies exactly in the pre-existing bounded cap span.
    basis = regular_cap_coordinates(np.empty((30, 0)), 30, radial_degree=3, longitude_degree=1)
    bounded = (lifting - current)[:, 1:].reshape(18, -1)
    delta = basis @ bounded
    np.testing.assert_allclose(delta[:24], (lifting - current).reshape(24, -1), atol=8e-16)
    np.testing.assert_array_equal(delta[24:], 0)


def test_upper_source_interpolation_preserves_polynomials_fourier_and_cap_jump():
    """Manufactured fields, including the even-grid Nyquist cosine."""
    nodes, _ = roots_legendre(7)
    mu = (nodes + 1) / 2
    v = np.arange(12) * 2 * np.pi / 12

    def values(mu, v):
        a, b = np.broadcast_arrays(mu[:, None], v)
        fields = np.stack(
            (
                np.sqrt(1 - a**2) * a**5 * np.cos(3 * b),
                (1 - a) ** 4 * np.sin(2 * b),
                np.cos(6 * b),
            ),
            axis=-1,
        )
        return np.stack((fields, 3 * fields + 2))

    samples = values(mu, v)
    target = np.array([0, 0.011, 0.37, 0.91, 1])
    actual = interpolate_upper_sources(samples, target, 31)
    np.testing.assert_allclose(actual, values(target, np.arange(31) * 2 * np.pi / 31), atol=8e-15)
    np.testing.assert_allclose(interpolate_upper_sources(samples, mu, 12), samples, atol=4e-15)
    # Fewer observation longitudes must not silently filter modes.
    np.testing.assert_allclose(
        interpolate_upper_sources(samples, target, 7),
        values(target, np.arange(7) * 2 * np.pi / 7),
        atol=8e-15,
    )


def test_upper_source_interpolation_rejects_an_odd_longitude_grid():
    """A half-turn decomposition needs the documented even grid."""
    with pytest.raises(ValueError, match="even longitude"):
        interpolate_upper_sources(np.zeros((2, 4, 7, 3)), np.array([0.2]), 20)


def test_lower_source_interpolation_preserves_each_region_and_polar_factor():
    """Exact tensor polynomials, with independent patch traces."""

    def table(mu, count):
        v = np.arange(count) * 2 * np.pi / count
        blocks, fields = [], []
        for region in (0, 1):
            for leg in (0, 1):
                angle = (
                    np.arcsin(mu)
                    if region
                    else np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))
                )
                a, longitude = np.broadcast_arrays(angle[:, None], v)
                blocks.append(
                    dict(
                        labels=np.column_stack((a.ravel(), longitude.ravel(), np.ones(a.size))),
                        points=np.zeros((a.size, 3)),
                        region=np.full(a.size, region),
                        leg=np.full(a.size, leg),
                    )
                )
                factor = np.sqrt(1 - mu**2) if region else np.ones_like(mu)
                fields.append(
                    (
                        7 * region
                        + 3 * leg
                        + mu[:, None] ** 4 * factor[:, None] * np.cos(3 * v)
                        + mu[:, None] ** 2 * np.cos(6 * v)
                    ).ravel()
                )
        return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, np.concatenate(
            fields
        )

    z, _ = roots_legendre(7)
    source, values = table((z + 1) / 2, 12)
    target, expected = table(np.array([0.01, 0.13, 0.6, 0.94]), 31)
    actual = interpolate_lower_sources(values[:, None, None], source, target)
    np.testing.assert_allclose(actual[:, 0, 0], expected, atol=1e-14)
    # Arbitrary, shuffled probes use precisely the same interpolant.
    selected = np.arange(len(expected) - 1, 0, -7)
    pointwise = evaluate_lower_source_interpolant(
        values[:, None, None],
        source,
        target["labels"][selected],
        target["region"][selected],
        target["leg"][selected],
    )
    np.testing.assert_allclose(pointwise[:, 0, 0], expected[selected], atol=2e-14)
    weights = np.sin(np.arange(len(selected)))
    integral = evaluate_lower_source_interpolant(
        values[:, None, None],
        source,
        target["labels"][selected],
        target["region"][selected],
        target["leg"][selected],
        quadrature_weights=weights,
    )
    np.testing.assert_allclose(integral[0, 0], weights @ expected[selected], atol=5e-14)
    pointwise, derivative = evaluate_lower_source_interpolant(
        values[:, None, None],
        source,
        target["labels"][selected],
        target["region"][selected],
        target["leg"][selected],
        derivatives=True,
    )
    angle, longitude = target["labels"][selected, :2].T
    cap = target["region"][selected].astype(bool)
    radius = INNER + (OUTER - INNER) * np.sin(angle) ** 2
    mu = np.sin(angle) * np.where(cap, 1, np.sqrt(OUTER / radius))
    dmu = np.cos(angle) * np.where(cap, 1, INNER * np.sqrt(OUTER) / radius**1.5)
    factor = np.where(cap, np.sqrt(1 - mu**2), 1)
    dfactor = np.where(cap, -mu / np.sqrt(1 - mu**2), 0)
    da = dmu * (
        (4 * mu**3 * factor + mu**4 * dfactor) * np.cos(3 * longitude)
        + 2 * mu * np.cos(6 * longitude)
    )
    dv = -3 * mu**4 * factor * np.sin(3 * longitude) - 6 * mu**2 * np.sin(6 * longitude)
    np.testing.assert_allclose(pointwise[:, 0, 0], expected[selected], atol=2e-14)
    np.testing.assert_allclose(derivative[..., 0, 0], np.column_stack((da, dv)), atol=2e-12)
    # An actual sphere gives the physical, tangential gradient. Keep
    # scientific source axes and verify batching does not change it.
    tangent = np.stack(
        (
            np.column_stack(
                (
                    np.cos(angle) * np.cos(longitude),
                    np.cos(angle) * np.sin(longitude),
                    -np.sin(angle),
                )
            ),
            np.column_stack(
                (
                    -np.sin(angle) * np.sin(longitude),
                    np.sin(angle) * np.cos(longitude),
                    np.zeros_like(angle),
                )
            ),
        ),
        axis=1,
    )
    samples = {k: v[selected] for k, v in target.items()}
    grad = interpolate_lower_potential_gradient(
        values[:, None, None], source, samples, tangent, batch_size=7
    )
    expected_gradient = (
        tangent[:, 0] * da[:, None] + tangent[:, 1] * (dv / np.sin(angle) ** 2)[:, None]
    )
    np.testing.assert_allclose(grad[..., 0, 0], expected_gradient, atol=2e-12)
    np.testing.assert_allclose(
        interpolate_lower_potential_gradient(values, source, samples, tangent),
        expected_gradient,
        atol=2e-12,
    )


def test_source_hermite_interpolation_preserves_values_and_independent_derivatives():
    """Retain a degree-seven scalar and cap regularity on four nodes."""

    def samples(mu, count):
        blocks, values, slopes, derivatives = [], [], [], []
        v = np.arange(count) * 2 * np.pi / count
        for region in (0, 1):
            for leg in (0, 1):
                a = (
                    np.arcsin(mu)
                    if region
                    else np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))
                )
                a, longitude = np.broadcast_arrays(a[:, None], v)
                rho = np.sqrt(1 - mu**2) if region else np.ones_like(mu)
                drho = -mu / rho if region else np.zeros_like(mu)
                value = mu[:, None] ** 7 * rho[:, None] * np.cos(3 * v) + region + 2 * leg
                slope = (7 * mu**6 * rho + mu**7 * drho)[:, None] * np.cos(3 * v)
                dmu = np.cos(a) * (
                    1
                    if region
                    else INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
                )
                derivatives.append(
                    np.stack(
                        (slope * dmu, -3 * mu[:, None] ** 7 * rho[:, None] * np.sin(3 * v)),
                        axis=-1,
                    ).reshape(-1, 2)
                )
                values.append(value.ravel())
                slopes.append(slope.ravel())
                blocks.append(
                    dict(
                        labels=np.column_stack((a.ravel(), longitude.ravel(), np.ones(a.size))),
                        region=np.full(a.size, region),
                        leg=np.full(a.size, leg),
                    )
                )
        return (
            {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]},
            np.concatenate(values),
            np.concatenate(slopes),
            np.concatenate(derivatives),
        )

    nodes, _ = roots_legendre(4)
    source, values, slopes, _ = samples((nodes + 1) / 2, 8)
    target, expected, _, derivative = samples(np.array([0.01, 0.17, 0.64, 0.97]), 13)
    actual, actual_derivative = evaluate_lower_source_interpolant(
        values,
        source,
        target["labels"],
        target["region"],
        target["leg"],
        derivatives=True,
        mu_derivatives=slopes,
    )
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)
    np.testing.assert_allclose(actual_derivative, derivative, atol=3e-13, rtol=2e-12)
    # Ring reuse is local to one evaluation, independent of ordering
    # and batching. Retain arbitrary scientific axes as well.
    indices = np.arange(len(expected) - 1, -1, -3)
    fields = np.array([[1.0, -2.0], [0.3, 0.7]])
    value, gradient = evaluate_lower_source_interpolant(
        values[:, None, None] * fields,
        source,
        target["labels"][indices],
        target["region"][indices],
        target["leg"][indices],
        derivatives=True,
        mu_derivatives=slopes[:, None, None] * fields,
    )
    np.testing.assert_allclose(value, expected[indices, None, None] * fields, atol=4e-14)
    np.testing.assert_allclose(gradient, derivative[indices, :, None, None] * fields, atol=6e-13)


def test_piecewise_source_hermite_has_exact_derivatives_and_no_distant_pollution():
    """Exact polynomial joins; no remote pollution of a footprint."""
    from numpy.polynomial import Polynomial

    nodes = roots_legendre(24)[0]
    polynomial = Polynomial([0.4, -0.7, 0.0, 0.3, 0.02, 0.1, 0.01, -0.04])
    values, slopes = polynomial(nodes), 2 * polynomial.deriv()(nodes)
    joins = nodes[source_hermite_breaks(len(nodes))[1:-1]]
    target = np.r_[np.linspace(-1, 1, 57), nodes, joins - 1e-8, joins + 1e-8]
    for order in (0, 1, 2):
        w, dw = source_hermite_weights(nodes, target, derivative=order)
        np.testing.assert_allclose(
            w @ values + dw @ slopes, polynomial.deriv(order)(target), atol=2e-10, rtol=2e-10
        )
    # Perturb the opposite endpoint, including its derivative. This
    # cannot alter the local value, gradient or Laplacian calculation.
    for order in (0, 1, 2):
        w, dw = source_hermite_weights(nodes, [-1.0, -0.99], derivative=order)
        np.testing.assert_array_equal(w[:, 6:], 0)
        np.testing.assert_array_equal(dw[:, 6:], 0)


def test_source_grid_refinement_resolves_high_degree_curvature():
    """Source samples must resolve derivatives, not just scalar values.

    A degree-24 FAC trial does not imply that a 24-node piecewise
    scalar interpolant resolves its curvature. Check grid refinement
    against an independent polynomial, with exact supplied slopes.
    """
    from numpy.polynomial import Legendre

    scalar = Legendre.basis(24)
    targets = np.linspace(-1, 1, 1001)
    curvature = scalar.deriv(2)(targets)
    errors = []
    for count in (24, 48, 72, 96):
        nodes = roots_legendre(count)[0]
        values, slopes = scalar(nodes), 2 * scalar.deriv()(nodes)
        value_weights, slope_weights = source_hermite_weights(nodes, targets, derivative=2)
        actual = value_weights @ values + slope_weights @ slopes
        errors.append(np.linalg.norm(actual - curvature) / np.linalg.norm(curvature))
    np.testing.assert_array_less(errors[1:], 0.05 * np.array(errors[:-1]) + 1e-9)
    assert errors[-1] < 1e-7


@pytest.mark.parametrize("order", [4, 5])
@pytest.mark.parametrize("hermite", [False, True])
def test_conforming_scalar_interpolant_preserves_samples_and_shared_traces(order, hermite):
    """Keep samples; exclude jumps and cap sqrt(distance) terms."""
    count = 12
    mu = (roots_legendre(order)[0] + 1) / 2
    phi = np.arange(count) * 2 * np.pi / count
    blocks, values = [], []
    for region in (0, 1):
        for leg in (0, 1):
            angle = np.arcsin(
                mu if region else mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2))
            )
            a, v = np.broadcast_arrays(angle[:, None], phi)
            blocks.append(
                dict(
                    labels=np.column_stack((a.ravel(), v.ravel(), np.ones(a.size))),
                    region=np.full(a.size, region),
                    leg=np.full(a.size, leg),
                )
            )
            # Deliberately inconsistent endpoints and cap slopes. Retain
            # a Nyquist mode, odd polar modes and two scientific axes.
            f = (
                2
                + region
                + leg
                + mu[:, None] * np.cos(2 * phi)
                + mu[:, None] ** 2 * np.cos(6 * phi)
                + (np.sqrt(1 - mu**2) if region else np.ones_like(mu))[:, None] * np.cos(3 * phi)
            )
            values.append(f.ravel())
    source = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    fields = np.array([[1.0, -0.7], [0.2, 1.3]])
    values = np.concatenate(values)[:, None, None] * fields
    slopes = np.sin(np.arange(len(values)))[:, None, None] * fields if hermite else None
    endpoints = lower_potential_endpoints(values, source, mu_derivatives=slopes)
    flux_derivatives = None
    if hermite:
        flux_derivatives = np.broadcast_to(
            (2 + np.cos(phi))[None, None, :, None, None] * fields, (2, 2, count, 2, 2)
        )

    def evaluate(labels, regions, legs, **kwargs):
        return evaluate_lower_source_interpolant(
            values,
            source,
            labels,
            regions,
            legs,
            endpoint_values=endpoints,
            mu_derivatives=slopes,
            footprint_derivatives=flux_derivatives,
            **kwargs,
        )

    np.testing.assert_allclose(
        evaluate(source["labels"], source["region"], source["leg"]), values, atol=2e-14
    )
    # The adjoint must retain all chart/leg, Hermite, interface, polar
    # and Nyquist contributions, including arbitrary scientific axes.
    indices = np.arange(len(values) - 1, -1, -3)
    probes = source["labels"][indices].copy()
    probes[:, 0] = 0.03 + 0.93 * probes[:, 0]
    probes[:, 1] += 0.137
    weights = np.cos(np.arange(len(probes)))
    pointwise = evaluate(probes, source["region"][indices], source["leg"][indices])
    integral = evaluate(
        probes, source["region"][indices], source["leg"][indices], quadrature_weights=weights
    )
    np.testing.assert_allclose(integral, np.einsum("p,pij->ij", weights, pointwise), atol=4e-12)
    if hermite:
        before = evaluate_lower_source_interpolant(
            values,
            source,
            source["labels"],
            source["region"],
            source["leg"],
            mu_derivatives=slopes,
            derivatives=True,
        )[1]
        after = evaluate(source["labels"], source["region"], source["leg"], derivatives=True)[1]
        np.testing.assert_allclose(after, before, atol=3e-13)
    np.testing.assert_array_equal(endpoints[0, 0, 0], endpoints[0, 1, 0])
    np.testing.assert_array_equal(endpoints[0, :, 1], endpoints[1, :, 0])
    for region in (0, 1):
        for leg in (0, 1):
            labels = np.column_stack(
                (np.repeat([0.0, np.pi / 2], count), np.tile(phi, 2), np.ones(2 * count))
            )
            regions, legs = np.full(2 * count, region), np.full(2 * count, leg)
            value, derivative = evaluate(labels, regions, legs, derivatives=True)
            np.testing.assert_allclose(
                value.reshape(endpoints[region, leg].shape), endpoints[region, leg], atol=3e-14
            )
            if region:
                np.testing.assert_allclose(derivative[:count, 0], 0, atol=2e-13)
                np.testing.assert_allclose(
                    value[count:], value[count][None] * np.ones((count, 1, 1)), atol=2e-14
                )
            if hermite:
                # Compare independent one-sided limits in the actual
                # degenerate coordinates, including odd Fourier modes.
                limits = []
                for h in (2e-5, 1e-5, 5e-6):
                    probe = labels[:count].copy()
                    probe[:, 0] = h if region else np.pi / 2 - h
                    d = evaluate(
                        probe, np.full(count, region), np.full(count, leg), derivatives=True
                    )[1][:, 0]
                    divisor = h if region else h * INNER / OUTER
                    limits.append(d / divisor)
                # Remove the known linear and quadratic remainder of
                # this one-sided derivative limit, not a numerical
                # tolerance on an intentionally large third derivative.
                limit = (limits[0] - 6 * limits[1] + 8 * limits[2]) / 3
                np.testing.assert_allclose(
                    limit, flux_derivatives[region, leg], atol=2e-5, rtol=2e-6
                )
            labels[:, 0] = np.linspace(0.11, 1.42, len(labels))
            _, derivative = evaluate(labels, regions, legs, derivatives=True)
            for axis in (0, 1):
                step = np.eye(3)[axis] * 1e-6
                difference = (
                    evaluate(labels + step, regions, legs) - evaluate(labels - step, regions, legs)
                ) / 2e-6
                np.testing.assert_allclose(derivative[:, axis], difference, atol=2e-8, rtol=2e-7)

    constant = np.full(len(values), 1.3)
    constant_endpoints = lower_potential_endpoints(constant, source)
    np.testing.assert_allclose(
        evaluate_lower_source_interpolant(
            constant, source, labels, regions, legs, endpoint_values=constant_endpoints
        ),
        constant[0],
        atol=1e-14,
    )

    # A smooth spherical scalar in dipole chart coordinates:
    # chi = cos(theta)^2 + sin(theta)^2 cos(2 phi). Its two expressions
    # are polynomials in mu and already satisfy every shared trace.
    physical = []
    for region in (0, 1):
        cosine_squared = (
            1 - INNER / OUTER + INNER / OUTER * mu**2 if region else (1 - INNER / OUTER) * mu**2
        )[:, None]
        scalar = cosine_squared + (1 - cosine_squared) * np.cos(2 * phi)
        physical.extend((scalar.ravel(), scalar.ravel()))
    physical = np.concatenate(physical)
    common = lower_potential_endpoints(physical, source)
    for region in (0, 1):
        regions = np.full(len(labels), region)
        before = evaluate_lower_source_interpolant(
            physical, source, labels, regions, legs, derivatives=True
        )
        after = evaluate_lower_source_interpolant(
            physical, source, labels, regions, legs, derivatives=True, endpoint_values=common
        )
        np.testing.assert_allclose(after[0], before[0], atol=2e-14)
        np.testing.assert_allclose(after[1], before[1], atol=8e-14)


def test_regular_surface_green_kernel_matches_solid_harmonics_and_gradient():
    """Check normalization and sign against a convergent series."""
    points = OUTER * np.array([[0.21, 0.37, -0.4], [-0.51, 0.32, 0.21]])
    poles = OUTER * np.array([[0, 0, 1.0], [0, 1.0, 0]])
    r = np.linalg.norm(points, axis=-1)
    cosine = points @ poles.T / (r[:, None] * OUTER)
    actual = interior_surface_potential_kernel(points, poles)
    scalar = sum(
        (2 * ell + 1)
        / (ell * (ell + 1))
        * (r[:, None] / OUTER) ** ell
        * eval_legendre(ell, cosine)
        for ell in range(1, 100)
    ) / (4 * np.pi)
    np.testing.assert_allclose(actual[..., 3], scalar, atol=8e-16)
    step = 1e-5
    derivative = np.stack(
        [
            (
                interior_surface_potential_kernel(points + step * e, poles)
                - interior_surface_potential_kernel(points - step * e, poles)
            )
            / (2 * step)
            for e in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(actual[..., :3], derivative[..., 3, :], atol=2e-11)
    jacobian = derivative[..., :3, :]
    np.testing.assert_allclose(jacobian, jacobian.swapaxes(-1, -2), atol=5e-11)
    np.testing.assert_allclose(np.trace(jacobian, axis1=-2, axis2=-1), 0, atol=8e-11)


def test_scalar_trace_jump_produces_the_predicted_line_current_field():
    """A scalar step adds a wire, not the intended continuous kink."""
    theta0, radius, jump = 0.9, 1.3, 0.7
    errors = []
    for separation in (1e-3, 3e-4, 1e-4):
        theta = theta0 - separation / radius
        normal = np.array([np.sin(theta), 0.0, np.cos(theta)])
        point = radius * normal

        def wire_field(phi, point=point):
            source = radius * np.array(
                [np.sin(theta0) * np.cos(phi), np.sin(theta0) * np.sin(phi), np.cos(theta0)]
            )
            tangent = radius * np.sin(theta0) * np.array([-np.sin(phi), np.cos(phi), 0.0])
            offset = point - source
            # chi=jump on the polar cap: n cross grad(chi) points
            # against increasing phi along the separating latitude.
            return -jump * np.cross(tangent, offset) / (4 * np.pi * np.linalg.norm(offset) ** 3)

        field, _ = quad_vec(wire_field, -np.pi, np.pi, points=[0], epsabs=1e-9, epsrel=1e-10)
        prediction = -jump / (2 * np.pi * separation)
        errors.append(abs(normal @ field / prediction - 1))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 0.002


def test_regular_surface_green_ring_has_the_analytic_cusp_not_a_smoothed_jump():
    """A ring gives psi=constant-log(1+|cos(theta)|)/2."""
    mu = np.array([-0.08, -0.02, 0.02, 0.08])
    points = OUTER * np.stack((np.sqrt(1 - mu**2), np.zeros_like(mu), mu), axis=-1)
    value, _ = quad_vec(
        lambda v: interior_surface_potential_kernel(
            points, OUTER * np.array([[np.cos(v), np.sin(v), 0]])
        )[:, 0],
        0,
        2 * np.pi,
        epsrel=2e-11,
        epsabs=2e-12,
    )
    expected = np.log(2) - 0.5 - 0.5 * np.log1p(abs(mu))
    np.testing.assert_allclose(value[:, 3], expected, atol=2e-12)
    tangent = np.stack((-mu, np.zeros_like(mu), np.sqrt(1 - mu**2)), axis=-1)
    expected_derivative = -np.sign(mu) * np.sqrt(1 - mu**2) / (2 * OUTER * (1 + abs(mu)))
    np.testing.assert_allclose(
        np.sum(tangent * value[:, :3], axis=-1), expected_derivative, atol=2e-12
    )


@pytest.mark.parametrize("obliquity", [0, -0.3, 0.7])
def test_grazing_potential_jump_enforces_tangential_faraday_for_oblique_field(obliquity):
    """Ampere fixes one jump component; Faraday fixes the other."""
    n, t, m = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    B0 = m + obliquity * t
    jump = (t - obliquity * m)[None, :, None]
    _, E, _ = boundary_electric(lambda x: (np.broadcast_to(B0, x.shape),), OUTER * n[None], jump)
    np.testing.assert_allclose(t @ E[0, :, 0], 0, atol=5e-17)
    # The potential correction does not change the boundary line FAC.
    np.testing.assert_allclose(t @ jump[0, :, 0], 1)


def test_tangent_half_sheet_supplies_half_the_required_transverse_jump():
    """Local Biot--Savart limit including the radial return.

    Translational invariance along y reduces the wire integrals to
    elementary arctangents. The horizontal half-sheet x>0,z=0 carries
    K=(1,eta,0); its return x=0,z>0 carries K=(0,0,-1). Probe z=x^2,
    on the gap-boundary side of the sheet. No kernel is softened.
    """
    eta = 0.3
    errors = []
    for distance in (0.02, 0.01, 0.005, 0.0025):
        x = np.array([-distance, distance])
        z = distance**2
        sheet_angle = np.arctan((1 - x) / z) + np.arctan(x / z)
        return_angle = np.arctan((1 - z) / abs(x)) + np.arctan(z / abs(x))
        Bx = eta * sheet_angle / (2 * np.pi)
        By = (-sheet_angle - np.sign(x) * return_angle) / (2 * np.pi)
        jump = np.array([np.diff(Bx)[0], np.diff(By)[0]])
        expected = np.array([eta / 2, -1])
        errors.append(np.linalg.norm(jump - expected))
        # Only half remains for the potential, not the full ideal jump.
        corrected = jump + np.array([eta / 2, 0])
        assert abs(corrected @ np.array([1, eta])) < 2 * distance
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 0.002


def test_regular_surface_green_energy_pairs_with_a_nonpotential_field():
    """Full ball integral for b=(0,0,x), whose curl is nonzero."""
    radius = 0.6 * OUTER
    pole = OUTER * np.array([[0.3, 0.4, np.sqrt(0.75)]])
    directions, angular_weights = sphere_rule(1)
    z, w = roots_legendre(16)
    radii, radial_weights = radius * (z + 1) / 2, radius * w / 2
    points = (radii[:, None, None] * directions).reshape(-1, 3)
    weights = (radial_weights[:, None] * radii[:, None] ** 2 * angular_weights).ravel()
    B = interior_surface_potential_kernel(points, pole)[:, 0, :3]
    integral = weights @ (B[:, 2] * points[:, 0])
    expected = radius**5 * (pole[0, 0] * pole[0, 2]) / (6 * OUTER**4)
    np.testing.assert_allclose(integral, expected, atol=2e-11)


@pytest.mark.parametrize("eta", [0, 0.3])
def test_grazing_curve_integral_uses_the_missing_half_and_vanishes_for_dipole(eta):
    """An exact circular chart has constant B0.t/B0.m=eta."""
    longitude = np.arange(4) * np.pi / 2
    n = np.stack((np.cos(longitude), np.sin(longitude), 0 * longitude), axis=-1)
    t = np.stack((-np.sin(longitude), np.cos(longitude), 0 * longitude), axis=-1)
    along = np.cross(t, n) + eta * t
    direction = np.stack((-along, along))
    coefficients = np.stack((n[None] + direction, direction))
    geometry = dict(
        coefficients=np.fft.fft(coefficients, axis=2) / 4,
        derivatives=np.fft.fft(direction[None], axis=2) / (2 * np.sqrt(OUTER - INNER)),
        orders=np.fft.fftfreq(4, d=0.25),
        flux=np.array([1, 0, 0, 0]),
    )
    points = OUTER * np.array([[0.7, 0.2, 0.1], [-0.6, 0.2, -0.3]])
    actual, _ = grazing_potential_array(geometry, points, longitude_degree=1)
    expected, _ = quad_vec(
        lambda v: (
            interior_surface_potential_kernel(
                points, OUTER * np.array([[np.cos(v), np.sin(v), 0]])
            )[:, 0, :, None]
            * (eta / 2)
            * np.array([1, np.cos(v), np.sin(v)])
        ),
        0,
        2 * np.pi,
        epsabs=2e-12,
        epsrel=2e-11,
    )
    np.testing.assert_allclose(actual, expected, atol=2e-12)


def sphere_rule(radius):
    """Full sphere, independent of the field-line chart quadrature."""
    z, w = roots_legendre(16)
    v = np.arange(40) * 2 * np.pi / 40
    z, v = np.broadcast_arrays(z[:, None], v)
    points = radius * np.stack(
        (np.sqrt(1 - z**2) * np.cos(v), np.sqrt(1 - z**2) * np.sin(v), z), axis=-1
    ).reshape(-1, 3)
    return points, np.broadcast_to(w[:, None] * radius**2 * 2 * np.pi / 40, z.shape).ravel()


@pytest.mark.parametrize("radius", [INNER, 1.5])
def test_weak_surface_curl_has_correct_sign_radius_and_harmonic_norm(radius):
    """curl_S(n cross grad_Omega Y) = -l(l+1)Y/r."""
    points, weights = sphere_rule(radius)
    with backend_context("numpy"):
        basis = SHBasis(6, 6, legendre_method="scipy")
        _, n, _, gradient = spherical_arrays(points, basis)
        amplitude = np.linspace(-0.7, 0.8, basis.coefficient_count)
        electric = np.cross(n, gradient @ amplitude)
        expected = -np.asarray(basis.n) * (np.asarray(basis.n) + 1) * amplitude / radius
        actual = surface_curl_coefficients(points, weights, electric, basis)
        np.testing.assert_allclose(actual, expected, atol=2e-12)
        np.testing.assert_allclose(
            surface_curl_coefficients(points, weights, gradient @ amplitude, basis), 0, atol=3e-13
        )
        factors = np.arange(6).reshape(2, 3) / 5
        batch = electric[..., None, None] * factors
        np.testing.assert_allclose(
            surface_curl_coefficients(points, weights, batch, basis),
            expected[:, None, None] * factors,
            atol=2e-12,
        )


def test_lower_work_load_uses_the_regular_lower_ball_and_direct_currents():
    """Smooth jumps and singular loads have distinct origins."""
    points, _ = sphere_rule(INNER)
    rng = np.random.default_rng(147)
    with backend_context("numpy"):
        basis = SHBasis(3, 3, legendre_method="scipy")
        count = basis.coefficient_count
        _, n, Y, gradient = spherical_arrays(points, basis)
        current = rng.normal(size=(len(points), 3, 4))
        footprint = rng.normal(size=(len(points), 7, 2))
        Q = np.linalg.qr(rng.normal(size=(4, 3)))[0]
        K = lower_loads(
            dict(points=points, sheet_current=current, footprint_potential=footprint), basis, Q
        )
        B = potential_field_array(points, basis)
        lower = np.zeros_like(B)
        lower[..., :count] = n[..., None] * Y[:, None] + gradient / np.asarray(basis.n)
        for i in range(2 * count):
            np.testing.assert_allclose(K[..., i], np.cross(n, B[..., i] - lower[..., i]))
        for i in range(2):
            np.testing.assert_allclose(K[..., 2 * count + i], np.cross(n, footprint[:, 4:7, i]))
        np.testing.assert_allclose(K[..., -3:], current @ Q)


def test_conditional_closure_recovers_manufactured_potential_with_hall():
    """Invert the radial-field resistance of a gradient E by hand."""
    points, weights = sphere_rule(INNER)
    with backend_context("numpy"):
        basis = SHBasis(4, 4, legendre_method="scipy")
        _, n, _, gradient = spherical_arrays(points, basis)
        amplitude = np.linspace(-0.2, 0.3, basis.coefficient_count)
        potential = np.linspace(0.4, -0.7, basis.coefficient_count)
        grad_phi = gradient @ potential
        SP, SH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
        target_K = SP[:, None] * grad_phi + SH[:, None] * np.cross(n, grad_phi)
        fixed_K = target_K - np.cross(n, gradient @ amplitude)
        result, _ = steady_lower_potential(
            lambda x: (x / np.linalg.norm(x, axis=-1)[:, None],), points, weights, fixed_K, basis
        )
        np.testing.assert_allclose(result, amplitude, atol=3e-14)


def test_dipole_steady_closure_has_no_extra_equatorial_constraint():
    """A smooth exact solution passes through B_r=0 without a shift.

    Choose voltage cos(theta)^3. Its ideal electric extension and
    sheet current remain finite at the equator. Invert the tangential
    resistance analytically, not by dividing numerical arrays by B_r.
    Recover a known free magnetic potential using the ordinary weak
    surface equation, with spatially varying Pedersen/Hall conductances.
    """
    points, weights = sphere_rule(INNER)
    with backend_context("numpy"):
        basis = SHBasis(4, 4, legendre_method="scipy")
        _, n, _, gradient = spherical_arrays(points, basis)
        z = n[:, 2]
        sine = np.sqrt(1 - z**2)
        theta = (z[:, None] * n - [0, 0, 1]) / sine[:, None]
        phi = np.cross(n, theta)
        SP, SH = 5 * (1 + 0.2 * z), 3 * (1 + 0.1 * n[:, 0])
        target_K = (3 * SP * sine * (1 + 3 * z**2) / (4 * INNER))[:, None] * theta + (
            3 * SH * sine * z * np.sqrt(1 + 3 * z**2) / (2 * INNER)
        )[:, None] * phi
        target_E = (
            (3 * z**2 * sine / INNER)[:, None] * theta - (1.5 * z * sine**2 / INNER)[:, None] * n
        ) / (MU0 * REFERENCE_RADIUS_M)
        _, E, _ = boundary_electric(
            dipole, points, target_K[..., None], sheet_current=target_K[..., None]
        )
        np.testing.assert_allclose(E[..., 0], target_E, atol=7e-17)
        amplitude = np.linspace(-0.2, 0.3, basis.coefficient_count)
        fixed_K = target_K - np.cross(n, gradient @ amplitude)
        actual, E = steady_lower_potential(dipole, points, weights, fixed_K, basis)
        np.testing.assert_allclose(actual, amplitude, atol=5e-13)
        np.testing.assert_allclose(E, target_E, atol=2e-13)


def test_lower_surface_principal_part_degenerates_only_at_grazing():
    """Its symmetric eigenvalues are etaP and etaP*(b dot n)^2.

    Hall is antisymmetric. Grazing removes a local restoring direction,
    not an extra boundary condition; no epsilon is added to it.
    """
    n = np.array([[0.0, 0, 1.0]])
    J = np.array([[0.0, -1], [1, 0], [0, 0]])[None]
    SP, SH = 6.0, 3.0
    etaP = SP / (SP**2 + SH**2)
    for cosine in (0.0, 0.01, 0.4, 1.0):
        b = np.array([[np.sqrt(1 - cosine**2), 0, cosine]])
        _, E, _ = boundary_electric(lambda x, b=b: (b,), INNER * n, J, sheet_current=J)
        principal = (J[0].T @ E[0]) * (MU0 * REFERENCE_RADIUS_M)
        np.testing.assert_allclose(
            np.linalg.eigvalsh((principal + principal.T) / 2),
            etaP * np.array([cosine**2, 1]),
            atol=4e-17,
        )


@pytest.mark.parametrize("radial_degree", [1, 2, 3])
@pytest.mark.parametrize("longitude_degree", [0, 1])
def test_regular_cap_freedom_preserves_the_grazing_and_sheet_constraints(
    radial_degree, longitude_degree
):
    """The cusp condition fixes only the Legendre endpoint residue."""
    width = 2 * longitude_degree + 1
    count = (radial_degree + 1) * width
    potential_count = 6 + 2 * count + 2 * width
    original = np.zeros((potential_count + 5, 11))
    original[:6, :6] = np.eye(6)
    original[-5:, -5:] = np.eye(5)
    result = regular_cap_coordinates(
        original, potential_count, radial_degree=radial_degree, longitude_degree=longitude_degree
    )
    np.testing.assert_array_equal(result[:, :11], original)
    extra = result[:, 11:]
    assert extra.shape[1] == 2 * radial_degree * width
    np.testing.assert_array_equal(extra[:6], 0)
    np.testing.assert_array_equal(extra[6 + 2 * count :], 0)
    residue = (-1.0) ** np.arange(radial_degree + 1)
    for leg in (0, 1):
        modes = extra[6 + leg * count : 6 + (leg + 1) * count].reshape(
            radial_degree + 1, width, -1
        )
        np.testing.assert_array_equal(np.einsum("p,pmk->mk", residue, modes), 0)
    assert np.linalg.matrix_rank(extra) == extra.shape[1]


def test_refined_potential_energy_includes_the_complete_uniform_field_ball():
    """Uniform-field energy includes the lower ball: Gram=4*pi*R^3/3."""
    with backend_context("numpy"):
        basis = SHBasis(1, 1, legendre_method="scipy")
        tables = {}
        for domain, radius in [("inner", INNER), ("upper", OUTER)]:
            points, weights = sphere_rule(radius)
            potential = np.zeros((len(points), 4, 3))
            potential[:, :3] = np.eye(3)
            if domain == "upper":
                potential[:, 3] = points
            tables[domain] = dict(points=points, weights=weights, footprint_potential=potential)
        rng = np.random.default_rng(781)
        H = rng.normal(size=(11, 11))
        H = H + H.T
        saved = dict(
            H=H,
            potential_count=np.array(9),
            **{f"samples_upper_{k}": v for k, v in tables["upper"].items()},
        )
        result, reciprocity = refine_potential_energy(saved, tables["inner"], basis)
        np.testing.assert_allclose(
            result[6:9, 6:9], 4 * np.pi * OUTER**3 / 3 * np.eye(3), atol=2e-13
        )
        np.testing.assert_allclose(result[6:9, :3], 0, atol=2e-14)
        np.testing.assert_allclose(reciprocity, 0, atol=2e-14)
        np.testing.assert_array_equal(result[:6, :6], H[:6, :6])
        np.testing.assert_array_equal(result[:, 9:], H[:, 9:])
        np.testing.assert_array_equal(result[9:], H[9:])


def test_upper_conditional_closure_recovers_a_manufactured_potential():
    """For radial B0 the scalar load preserves a gradient E."""
    points, weights = sphere_rule(OUTER)
    with backend_context("numpy"):
        basis = SHBasis(5, 5, legendre_method="scipy")
        r, normal, _, gradient = spherical_arrays(points, basis)
        amplitude = np.linspace(-0.2, 0.3, basis.coefficient_count)
        phi = np.linspace(0.7, -0.5, basis.coefficient_count)
        fixed = (-gradient @ amplitude + np.cross(normal, gradient @ phi)) / r[:, None]
        result, E = steady_upper_potential(
            lambda x: (x / np.linalg.norm(x, axis=-1)[:, None],), points, weights, fixed, basis
        )
        np.testing.assert_allclose(result, amplitude, atol=4e-14)
        np.testing.assert_allclose(
            surface_curl_coefficients(points, weights, E, basis), 0, atol=2e-14
        )


def test_regular_upper_harmonics_have_exact_energy_and_no_lower_current():
    """Green's identity includes the ball; no lower current is added."""
    points, weights = sphere_rule(OUTER)
    with backend_context("numpy"):
        basis = SHBasis(5, 5, legendre_method="scipy")
        B, psi = regular_upper_potential(points, basis, above_degree=2)
        n = np.asarray(basis.n)[np.asarray(basis.n) > 2]
        normal = points / OUTER
        actual = psi.T @ (weights[:, None] * np.einsum("pc,pck->pk", normal, B))
        np.testing.assert_allclose(
            actual, np.diag(n * OUTER * 4 * np.pi / (2 * n + 1)), atol=1e-13
        )
        x = points * INNER / OUTER
        lower_B, _ = regular_upper_potential(x, basis, above_degree=2)
        _, normal, Y, grad = spherical_arrays(x, basis)
        keep = np.asarray(basis.n) > 2
        normal_coefficients = n / OUTER * (INNER / OUTER) ** (n - 1)
        continuation = (
            normal[..., None] * Y[:, None, keep] + grad[..., keep] / n
        ) * normal_coefficients
        np.testing.assert_allclose(lower_B, continuation, atol=2e-15)


def test_upper_enrichment_preserves_old_blocks_and_full_cross_terms():
    """New solid harmonics preserve the old blocks, with no penalty."""
    points, weights = sphere_rule(OUTER)
    rng = np.random.default_rng(432)

    def field(x):
        return (x / np.linalg.norm(x, axis=-1)[:, None],)

    with backend_context("numpy"):
        basis, fine = (
            SHBasis(2, 2, legendre_method="scipy"),
            SHBasis(4, 4, legendre_method="scipy"),
        )
        smooth = 2 * basis.coefficient_count
        # Arbitrary sampled source fields expose omitted cross terms.
        table = dict(
            points=points,
            weights=weights,
            footprint_potential=rng.normal(size=(len(points), 4, 2)),
            magnetic=rng.normal(size=(len(points), 3, 3)),
        )
        Q = np.eye(3)
        D, f, _, _ = boundary_work(field, table, basis, Q, domain="upper")
        H = np.eye(len(D))
        saved = dict(
            H=H,
            D=D,
            f=f,
            coordinates=Q,
            potential_count=np.array(smooth + 2),
            evolution_coordinates=np.eye(len(H)),
            normal_coefficients=np.zeros((basis.coefficient_count, len(H))),
        )
        result = enrich_upper_system(field, saved, table, basis, fine)
        count = fine.coefficient_count - basis.coefficient_count
        keep = np.r_[np.arange(smooth), np.arange(smooth, len(H)) + count]
        np.testing.assert_array_equal(result["H"][np.ix_(keep, keep)], H)
        np.testing.assert_array_equal(result["D"][np.ix_(keep, keep)], D)
        np.testing.assert_array_equal(result["f"][keep], f)
        np.testing.assert_array_equal(result["H"][smooth : smooth + count, :smooth], 0)
        extra_B, _ = regular_upper_potential(points, fine, above_degree=2)
        # Direct integration checks both cross directions.
        enlarged = dict(
            table,
            footprint_potential=np.concatenate(
                (
                    np.concatenate((extra_B, np.zeros((len(points), 1, count))), axis=1),
                    table["footprint_potential"],
                ),
                axis=-1,
            ),
        )
        expected_D, expected_f, _, _ = boundary_work(field, enlarged, basis, Q, domain="upper")
        np.testing.assert_allclose(result["D"], expected_D, atol=5e-15)
        np.testing.assert_allclose(result["f"], expected_f, atol=2e-18)
        assert np.linalg.matrix_rank(result["evolution_coordinates"]) == len(result["H"])


def test_upper_green_pairing_matches_volume_energy_of_a_current_field():
    """b=(0,0,x) has nonzero curl and zero divergence in the ball."""
    x, w = sphere_rule(OUTER)

    def field(x):
        return (x / np.linalg.norm(x, axis=-1)[:, None],)

    with backend_context("numpy"):
        basis, fine = (
            SHBasis(1, 1, legendre_method="scipy"),
            SHBasis(3, 3, legendre_method="scipy"),
        )
        B = np.zeros((len(x), 3, 1))
        B[:, 2, 0] = x[:, 0]
        table = dict(points=x, weights=w, magnetic=B, footprint_potential=np.empty((len(x), 4, 0)))
        saved = dict(
            H=np.eye(7),
            D=np.eye(7),
            f=np.zeros(7),
            coordinates=np.ones((1, 1)),
            potential_count=np.array(6),
            evolution_coordinates=np.eye(7),
            normal_coefficients=np.zeros((3, 7)),
        )
        result = enrich_upper_system(field, saved, table, basis, fine)
        z, wr = roots_legendre(8)
        r = (z + 1) * OUTER / 2
        xv = (r[:, None, None] / OUTER * x).reshape(-1, 3)
        weights = (wr[:, None] * OUTER / 2 * (r[:, None] / OUTER) ** 2 * w).ravel()
        potential, _ = regular_upper_potential(xv, fine, above_degree=1)
        # b_z=x is not a potential field. Omitting current cross energy
        # would incorrectly give zero for its degree-two xz component.
        cross = np.einsum("pk,p,p->k", potential[:, 2], xv[:, 0], weights)
        assert np.max(abs(cross)) > 0.1
        np.testing.assert_allclose(result["H"][6:-1, -1], cross, atol=2e-14)
