"""Cached surface equations versus independent fields and forms."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_lower_surface_closure import manufactured_samples
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def form(monkeypatch):
    """Import the experimental surface form, not a public API."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("surface_form")


@pytest.mark.parametrize("charts", [2, 4])
@pytest.mark.parametrize("degree", [3, 7])
def test_nested_scalar_fit_preserves_exact_fields_and_pole_gauge(form, charts, degree):
    """Recover nested fields using independent knot insertion."""
    from experiments.igrf.surface_scalar import splines
    from scalar_resolution_check import nested_scalar_fit

    coarse, fine = splines(3, degree), splines(12, degree)
    inserted = coarse
    for knot in np.unique(fine.t)[1:-1]:
        if not np.any(np.isclose(knot, coarse.t, atol=1e-15, rtol=0)):
            inserted = inserted.insert_knot(knot)
    np.testing.assert_allclose(inserted.t, fine.t, atol=1e-15)
    n, nc = len(fine.c), len(coarse.c)
    rng = np.random.default_rng(953)
    exact = rng.normal(size=(charts * (nc - 1) + 1, 5, 2))
    exact[0], exact[-1, 1:] = 0, 0
    values = np.empty((charts * (n - 1) + 1, 5, 2))
    for patch in range(charts):
        small = patch * (nc - 1) + np.arange(nc)
        large = patch * (n - 1) + np.arange(n)
        C = inserted.c[::-1, ::-1] if patch < charts // 2 else inserted.c
        values[large] = np.einsum("ij,jmf->imf", C, exact[small])
    fitted, difference, identity = nested_scalar_fit(values, 12, 3, degree, charts)
    np.testing.assert_allclose(fitted, exact, atol=4e-14)
    np.testing.assert_allclose(difference, 0, atol=3e-14)
    np.testing.assert_array_equal(fitted[[0, -1]], exact[[0, -1]])
    assert max(identity) < 3e-13
    # Check values/derivatives away from the fit/collocation nodes.
    q = rng.uniform(0, 1, 37)
    for derivative in (0, 1):
        np.testing.assert_allclose(
            fine(q, nu=derivative) @ inserted.c, coarse(q, nu=derivative), rtol=2e-13, atol=2e-13
        )


def test_scalar_fit_requires_nested_spaces_and_retains_poles(form):
    """A diagnostic fit may change interior fields, not the gauge."""
    from scalar_resolution_check import nested_scalar_fit

    values = np.random.default_rng(467).normal(size=(2 * (12 + 3 - 1) + 1, 5, 2))
    with pytest.raises(ValueError, match="nested"):
        nested_scalar_fit(values, 12, 5, 3, 2)
    fitted, difference, _ = nested_scalar_fit(values, 12, 3, 3, 2)
    np.testing.assert_array_equal(fitted[[0, -1]], values[[0, -1]])
    np.testing.assert_array_equal(difference[[0, -1]], 0)
    assert np.linalg.norm(difference) > 0.1 * np.linalg.norm(values)


def test_log_interface_reference_matches_independent_legendre_integrals(form):
    """Do not validate the singular trace with a wrong tail formula."""
    from scalar_energy_check import legendre_reference
    from scipy.integrate import quad_vec
    from scipy.special import eval_legendre, xlogy
    from scripts.tools.check_igrf_currents import INNER, OUTER

    ell = np.arange(2, 13, 2)
    coefficients, error = quad_vec(
        lambda x: eval_legendre(ell, x)[:, None] * [x, xlogy(x, x), x**2, 1],
        0,
        1,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    assert error < 5e-14
    coefficients *= (2 * ell + 1)[:, None]
    norm = 4 * np.pi / (2 * ell + 1)
    symbols = np.array((INNER * ell * (ell + 1) / (2 * ell + 1), OUTER * ell))
    expected = np.einsum("li,lj,kl,l->kij", coefficients, coefficients, symbols, norm)
    actual, _ = legendre_reference(12)
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)


def test_complete_scalar_energy_resolves_logarithmic_interface_without_softening(form):
    """Positive pair quadrature converges to an independent series."""
    from scalar_energy_check import interface_energy, legendre_reference

    reference, tail = legendre_reference(1048576)
    values = [interface_energy(order, split=True, graded=True)[0] for order in (16, 32, 64)]
    errors = [np.linalg.norm(value - reference) for value in values]
    assert errors[1] < errors[0] / 30
    assert errors[2] < errors[1] / 30
    diagonal = np.diagonal(reference, axis1=1, axis2=2)
    scale = np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
    assert np.all(abs(values[-1] - reference) <= tail + 1e-8 * scale)
    for gram in values:
        assert np.min(np.linalg.eigvalsh(gram[:, :3, :3])) > 0
        np.testing.assert_array_equal(gram[:, 3], 0)


def test_fractional_surface_forms_keep_the_sphere_gauge_and_smooth_energy(form):
    """A magnetic gauge must not change the auxiliary Laplacian."""
    from fractional_surface_check import meridional_forms, resolvent_gram, spectral_gram
    from scripts.tools.check_igrf_currents import INNER, OUTER

    M, K, values, projection, gauge = meridional_forms(8, order=24)
    energy, spectrum = spectral_gram(M, K, values)
    # mu^2 = 1/3 + (2/3)*P2; only P2 carries magnetic energy.
    exact = np.array((INNER * 6 / 5, OUTER * 2)) * (4 * np.pi / 5) * (2 / 3) ** 2
    np.testing.assert_allclose(energy[:, 2, 2], exact, rtol=2e-10)
    np.testing.assert_array_equal(energy[:, 3], 0)
    np.testing.assert_allclose(spectrum[:2], [2, 6], rtol=2e-9)
    assert gauge < 1e-14
    assert max(projection[[0, 2, 3]]) < 2e-14
    errors = []
    for order in (64, 128, 256):
        observed = resolvent_gram(M, K, values, order=order)
        errors.append(np.linalg.norm(observed - energy) / np.linalg.norm(energy))
        np.testing.assert_array_equal(observed[:, 3], 0)
    assert errors[-1] < 1e-9
    assert errors[1] < errors[0] / 30


def test_fractional_surface_spatial_error_converges_to_independent_energy(form):
    """Discrete fractional powers are not exact continuum projection."""
    from fractional_surface_check import meridional_forms, spectral_gram
    from scalar_energy_check import legendre_reference

    reference, tail = legendre_reference(1048576)
    errors = []
    for intervals in (8, 16, 32):
        M, K, values, _, _ = meridional_forms(intervals, order=24)
        observed, _ = spectral_gram(M, K, values)
        scale = np.sqrt(np.diagonal(reference, axis1=1, axis2=2)[:, :3])
        difference = (observed - reference)[:, :3, :3] / scale[:, :, None] / scale[:, None, :]
        errors.append(np.max(abs(difference)))
    assert errors[-1] < 5e-6
    assert errors[1] < errors[0] / 5
    assert errors[2] < errors[1] / 5
    normalized_tail = tail[:, :3, :3] / scale[:, :, None] / scale[:, None, :]
    assert np.max(normalized_tail) < errors[-1] / 100


def prepare(form, geometry, hall):
    """Share physical quadrature with the streaming reference."""
    from closed_hodge_check import CHARTS

    rows = [row for row, _, _ in manufactured_samples(None, geometry, hall, order=8)]
    patch = np.array([CHARTS.index(row[0]) for row in rows])
    q, dual, n, W, R, E = (np.array([row[i] for row in rows]) for i in range(1, 7))
    scalar = form.SurfaceForm(patch, q, dual, n, W, charts=CHARTS, intervals=3, m=2, degree=4)
    return scalar, rows, R, E


def test_local_observation_needs_only_the_charts_it_visits(form, geometry):
    """Restrict the full scalar and gradient to the two closed legs."""
    scalar, _, _, _ = prepare(form, geometry, 0)
    sample = np.flatnonzero(np.isin(scalar.patch, [1, 2]))[::-1]
    for derivative, complete in enumerate((scalar.B, scalar.Bq)):
        local = scalar.meridional_values(scalar.patch[sample], scalar.q[sample], derivative)
        np.testing.assert_array_equal(local.toarray(), complete[sample].toarray())


def test_poisson_work_factor_is_cartesian_field_energy(form, geometry):
    """Two nearly cancelling loads have the energy of their sum."""
    scalar, _, _, _ = prepare(form, geometry, 0)
    scalar.factor()
    rng = np.random.default_rng(3942)
    f, delta = rng.normal(size=(2, *scalar.shape))
    sources = np.stack((f, -f + 1e-6 * delta), axis=-1)
    W = scalar.poisson_work_factor(sources)
    # Independent physical route: combine the sources first, solve the
    # full Poisson problem, and integrate the squared Cartesian field.
    g = scalar.gradient(scalar.solve(sources.sum(axis=-1, keepdims=True)))[..., 0]
    energy = np.einsum("qv,qvc,qvc->", scalar.weights, g, g)
    np.testing.assert_allclose(np.sum(W.sum(axis=-1) ** 2), energy, rtol=2e-8, atol=0)
    np.testing.assert_allclose(
        W.T @ W, sources.reshape(-1, 2).T @ scalar.solve(sources).reshape(-1, 2)
    )


def test_local_field_enrichment_recovers_self_and_mutual_work(form, geometry):
    """Add two source fields, then test a third, independent current."""
    from compact_field_work import compact_residual_fields

    fine, _, _, _ = prepare(form, geometry, 0)
    low = form.SurfaceForm(
        fine.patch,
        fine.q,
        fine.dual,
        fine.normal,
        fine.weights,
        charts=fine.charts,
        intervals=3,
        m=1,
        degree=fine.degree,
        bases=fine.bases,
    )
    x, y, z = np.moveaxis(fine.normal, -1, 0)
    # These physical normal currents have zero net flux. The third
    # has a different meridional profile and is not used to enrich.
    rho = np.stack((x + x * x - y * y, y + 2 * x * y, x + z * (x * x - y * y)), axis=-1)
    fine_rhs = fine.flux_work(fine.weights[..., None] * rho)
    coarse_rhs = low.flux_work(low.weights[..., None] * rho)
    basis, overlap = compact_residual_fields(fine, 1, fine_rhs[..., :2])
    low.factor()
    F = fine_rhs.reshape(-1, 3)
    C = coarse_rhs.reshape(-1, 3)
    full = F.T @ fine.solve(fine_rhs).reshape(-1, 3)
    coarse = C.T @ low.solve(coarse_rhs).reshape(-1, 3)
    mutual = basis.reshape(-1, 2).T @ F
    enriched = coarse + mutual.T @ mutual
    np.testing.assert_allclose(overlap, 0, atol=1e-10)
    gradient = fine.gradient(basis)
    np.testing.assert_allclose(
        np.einsum("qv,qvca,qvcb->ab", fine.weights, gradient, gradient), np.eye(2), atol=1e-12
    )
    # Even work of the third current on the first two is recovered.
    np.testing.assert_allclose(enriched[:, :2], full[:, :2], atol=1e-11)
    assert full[2, 2] > enriched[2, 2] + 1e-5
    assert np.linalg.eigvalsh(enriched - coarse).min() > -1e-12
    # Give each physical current independent poloidal storage in both
    # solves. On two distinct upper drives, the mutual magnetic work
    # must predict the full change of upper work, not only its trace.
    drive = np.array([[1.0, -2.0], [0.0, 3.0], [2.0, 1.0]])
    original, changed = (A + np.diag([2.0, 3.0, 1.0]) for A in (coarse, enriched))
    x0, x1 = (np.linalg.solve(A, -drive) for A in (original, changed))
    drop = -drive.T @ (x0 - x1)
    w0, w1 = mutual @ x0, mutual @ x1
    np.testing.assert_allclose(drop, w0.T @ w1, atol=2e-14)
    dx = x0 - x1
    np.testing.assert_allclose(drop - w1.T @ w1, dx.T @ original @ dx, atol=2e-14)
    np.testing.assert_allclose(w0.T @ w0 - drop, dx.T @ changed @ dx, atol=2e-14)


def test_enriched_work_integrates_each_shell_and_uses_physical_current_differences(form, tmp_path):
    """A repeated radial weight changes both induction and energy."""
    from apex_height_solve import compact_field_factors
    from extend_longitude_potentials import write_packet

    radii, dr = np.array([1.1, 1.2]), np.array([0.03, 0.07])
    replaced, paths = np.array([1]), np.array([4, 12])
    control = dict(radii=radii, weights=dr, replaced=replaced)
    options = (
        dict(sha256="solve"),
        dict(sha256="base", geometry_sha256="geometry"),
        dict(sha256="coordinates"),
        control,
        paths,
    )
    packets = []
    for k, weight in enumerate(dr):
        name = tmp_path / f"shell-{k}.npz"
        packets.append(name)
        # Column 1 is deliberately different from its stable physical
        # difference. Using the raw column corrupts the mutual work.
        write_packet(
            name,
            dict(
                **control,
                paths=paths,
                shells=[k],
                current_factor=np.sqrt(weight) * np.array([[[1.0, 1500.0, 3.0]]]),
                difference_factor=np.sqrt(weight) * np.array([[[k + 2.0]]]),
                circuit_factor=np.sqrt(weight) * np.array([[[3.0, -1.0]]]),
            ),
            dict(
                solution_sha256="solve",
                baseline_sha256="base",
                geometry_sha256="geometry",
                coordinates_sha256="coordinates",
                old_rule=[2, 3, 16, 4],
                fine_rule=[2, 5, 16, 4],
            ),
            source=__file__,
        )
    W, F, old, fine = compact_field_factors(packets[::-1], *options, {})
    rows = np.array([[1, 2, 3], [1, 3, 3]])
    np.testing.assert_allclose(W.T @ W, rows.T @ (dr[:, None] * rows))
    np.testing.assert_allclose(F.T @ W, np.outer([3, -1], dr @ rows))
    assert (old[1], fine[1]) == (3, 5)
    for bad in (packets[:1], [*packets, packets[0]]):
        with pytest.raises(ValueError, match="exactly once"):
            compact_field_factors(bad, *options, {})


def test_common_poloidal_field_matches_manufactured_ampere_and_energy(form):
    """Check the signed source and radial energy without a ribbon."""
    from common_poloidal_field import field_work, radial_trial
    from scipy.integrate import quad
    from scripts.tools.check_igrf_currents import INNER, OUTER

    b, r, w = radial_trial(7, [1.22, 1.38], 8)
    V, D = b(r), b(r, nu=1)
    sample = np.linspace(INNER, OUTER, 51)
    for ell in (1, 4, 14, 49, 72):
        N = ell * (ell + 1)
        s = (r - INNER) * (OUTER - r)
        jdf = (-2 - N * s / r**2) / r
        K = D.T @ (w[:, None] * D) + N * V.T @ ((w / r**2)[:, None] * V)
        c, W = field_work(K, V.T @ (-w * r * jdf))
        np.testing.assert_allclose(b(sample) @ c, (sample - INNER) * (OUTER - sample), atol=4e-14)
        energy = quad(
            lambda x, n=N: (
                n * ((INNER + OUTER - 2 * x) ** 2 + n * ((x - INNER) * (OUTER - x) / x) ** 2)
            ),
            INNER,
            OUTER,
        )[0]
        np.testing.assert_allclose(N * (W @ W), energy, rtol=2e-13)


@pytest.mark.parametrize("ell", [1, 7, 24, 72])
def test_two_boundary_fluxes_against_a_singular_manufactured_source(form, ell):
    """Check both boundary signs without a fitted or moved endpoint."""
    from common_poloidal_field import radial_trial
    from experiments.igrf.spectral_energy import (
        poloidal_current_boundary_kernels,
        potential_traces_from_normal,
    )
    from grazing_boundary_traces import radial_trace_weights
    from scripts.tools.check_igrf_currents import INNER, OUTER

    # s=(r-I)(M-r)^(3/2) has zero normal fields but a physical,
    # integrable inverse-square-root singularity in j_DF. Its two
    # slopes are known, including the exactly vanishing upper one.
    fine, r, w = radial_trial(28, [1.24], 8)
    t = np.sqrt(OUTER - r)
    s = (r - INNER) * t**3
    f = 3 * t - 0.75 * (r - INNER) / t + ell * (ell + 1) * s / r**2
    expected = np.array([(OUTER - INNER) ** 1.5, 0])
    degree = np.array([ell])
    normal = poloidal_current_boundary_kernels(degree, r)[:, :, 0] @ (-w * f / r)
    continued = np.stack(potential_traces_from_normal(degree, -normal[:, None, None])).ravel()
    np.testing.assert_allclose(continued, expected, atol=2e-12, rtol=0)
    coarse = radial_trial(14, [], 6)[0]
    delta = []
    for b in (coarse, fine):
        point, work = radial_trace_weights(b, r, w, ell) @ (w * f)
        delta.append(np.abs(point[1] - expected[1]))
        np.testing.assert_allclose(work, expected, atol=1.1e-6, rtol=0)
    assert delta[1] < 0.52 * delta[0]


def test_endpoint_loads_recover_both_nonzero_radial_reactions(form):
    """Check the two omitted Dirichlet rows against an exact cubic."""
    from common_poloidal_field import radial_trial
    from grazing_boundary_traces import radial_trace_weights
    from scipy.interpolate import BSpline
    from scripts.tools.check_igrf_currents import INNER, OUTER

    ell = 9
    b, r, w = radial_trial(14, [], 10)
    all_splines = BSpline(b.t, np.eye(len(b.t) - b.k - 1), b.k)
    V, D = all_splines(r), all_splines(r, nu=1)
    K = D.T @ (w[:, None] * D) + ell * (ell + 1) * V.T @ ((w / r**2)[:, None] * V)
    x, d = r - INNER, OUTER - INNER
    s = x * (d - x) * (1 + 3 * x)
    f = 6 * (3 * x - d) + 2 + ell * (ell + 1) * s / r**2
    loads = V.T @ (w * f)
    coeff = np.linalg.solve(K[1:-1, 1:-1], loads[1:-1])
    reaction = loads[[0, -1]] - K[[0, -1], 1:-1] @ coeff
    slopes = reaction * [1, -1]
    np.testing.assert_allclose(slopes, [d, -d * (1 + 3 * d)], atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        slopes, radial_trace_weights(b, r, w, ell)[1] @ (w * f), atol=2e-12, rtol=0
    )


@pytest.mark.parametrize("count", [9, 10, 16])
@pytest.mark.parametrize("complex_values", [False, True])
def test_poisson_fft_matches_real_fourier_values_and_work(form, count, complex_values):
    """Keep Fourier normalization and the exact work transpose."""
    from experiments.igrf.surface_scalar import fourier
    from surface_form import fourier_values, fourier_work

    rng = np.random.default_rng(348)
    coefficients = rng.normal(size=(3, 9, 2))
    samples = rng.normal(size=(3, count, 2))
    if complex_values:
        coefficients = coefficients + 1j * rng.normal(size=coefficients.shape)
        samples = samples + 1j * rng.normal(size=samples.shape)
    V = fourier(np.arange(count) * 2 * np.pi / count, 4)[0]
    np.testing.assert_allclose(
        fourier_values(coefficients, count),
        np.einsum("qmf,vm->qvf", coefficients, V),
        rtol=2e-14,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        fourier_work(samples, 4), np.einsum("qvf,vm->qmf", samples, V), rtol=2e-14, atol=2e-14
    )


@pytest.mark.parametrize("complex_values", [False, True])
def test_iterative_poisson_is_the_same_physical_quadrature(form, geometry, complex_values):
    """Check the exact action independently of its preconditioner."""
    from scipy.sparse.linalg import cg
    from surface_form import poisson_operators

    scalar, _, _, _ = prepare(form, geometry, 0)
    scalar.factor()
    A, M, storage = poisson_operators(scalar)
    rng = np.random.default_rng(493)
    values = rng.normal(size=(*scalar.shape, 3))
    if complex_values:
        values = values + 1j * rng.normal(size=values.shape)
    values.reshape(-1, 3)[scalar.fixed] = 0
    physical = scalar.gradient_work(scalar.gradient(values)).reshape(-1, 3)
    physical[scalar.fixed] = 0
    actual = A @ values.reshape(-1, 3)
    np.testing.assert_allclose(actual, physical, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(scalar.solve(physical), values, rtol=3e-12, atol=3e-12)
    preconditioned = M @ physical
    assert np.vdot(physical, preconditioned).real > 0
    assert storage["factor_bytes"] < scalar.factorization.nbytes
    solved, info = cg(A, physical[:, 0], M=M, rtol=1e-12, atol=0, maxiter=200)
    assert info == 0
    np.testing.assert_allclose(solved, values[..., 0].ravel(), rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("disk_backed", [False, True])
def test_prepared_poisson_inverse_reuses_geometry_and_preserves_work(
    form, geometry, monkeypatch, complex_values, disk_backed, tmp_path
):
    """Retain batches, pole constraints and work adjoints."""
    scalar, _, _, _ = prepare(form, geometry, 0)
    scalar.factor()
    prepare_operators, preparations = form.poisson_operators, []

    def counted(scalar, **kwargs):
        preparations.append(scalar)
        return prepare_operators(scalar, **kwargs)

    monkeypatch.setattr(form, "poisson_operators", counted)
    metric_path = tmp_path / "metric.npy" if disk_backed else None
    inverse, storage = form.poisson_inverse(scalar, rtol=1e-13, metric_path=metric_path)
    assert storage["mapped_metric_bytes"] == (storage["metric_bytes"] if disk_backed else 0)
    rng = np.random.default_rng(351)
    exact = rng.normal(size=(*scalar.shape, 2, 3))
    if complex_values:
        exact = exact + 1j * rng.normal(size=exact.shape)
    exact.reshape(-1, 6)[scalar.fixed] = 0
    load = scalar.gradient_work(scalar.gradient(exact.reshape(*scalar.shape, -1)))
    load = load.reshape(exact.shape)
    saved = load.copy()
    observed = inverse(load)
    np.testing.assert_allclose(observed, exact, rtol=2e-9, atol=2e-10)
    np.testing.assert_array_equal(load, saved)
    np.testing.assert_array_equal(observed.reshape(-1, 6)[scalar.fixed], 0)
    np.testing.assert_allclose(inverse(load[..., 0, 0]), observed[..., 0, 0], rtol=1e-12)
    np.testing.assert_allclose(inverse.adjoint()(load), observed, rtol=1e-12)
    np.testing.assert_array_equal(inverse(np.zeros(scalar.shape)), 0)
    np.testing.assert_allclose(
        inverse(3 * load[..., 0, 0] - 2 * load[..., 1, 2]),
        3 * observed[..., 0, 0] - 2 * observed[..., 1, 2],
        rtol=2e-9,
        atol=2e-10,
    )
    work = np.vdot(load[..., 0, 0], observed[..., 1, 2])
    np.testing.assert_allclose(work, np.vdot(observed[..., 0, 0], load[..., 1, 2]), rtol=2e-11)
    assert inverse.input_shape == inverse.output_shape == scalar.shape
    assert storage["factor_bytes"] < scalar.factorization.nbytes
    assert preparations == [scalar]


@pytest.mark.parametrize("axisymmetric", [False, True])
def test_separable_metric_bounds_every_current_mixture(form, geometry, axisymmetric):
    """Check the Loewner bound against an independent Cartesian Gram."""
    scalar, _, _, _ = prepare(form, geometry, 0)
    if axisymmetric:
        # A diagonal ring metric is an equality case, not just a bound.
        dual = np.zeros_like(scalar.dual)
        h = 0.6 + scalar.q[:, None]
        dual[..., 0, 0] = np.sqrt(h / scalar.weights)
        dual[..., 1, 1] = np.sqrt(1 / (scalar.weights * h))
        scalar.dual = dual
    n = np.prod(scalar.shape)
    free = np.delete(np.arange(n), scalar.fixed)
    independent = np.eye(n)[:, free].reshape(*scalar.shape, -1)
    grad = scalar.gradient(independent)
    exact = np.einsum("qv,qvki,qvkj->ij", scalar.weights, grad, grad, optimize=True)
    load = np.random.default_rng(507).normal(size=(*scalar.shape, 7))
    rhs = load.reshape(n, -1)[free]
    work = rhs.T @ np.linalg.solve(exact, rhs)
    bounded, ratio = form.poisson_source_work_floor(scalar, load)
    np.testing.assert_allclose(bounded, bounded.T, atol=2e-12)
    assert np.linalg.eigvalsh(bounded)[0] > 0
    if axisymmetric:
        np.testing.assert_allclose(ratio, 1, atol=2e-13)
        np.testing.assert_allclose(bounded, work, rtol=3e-12, atol=2e-12)
    else:
        assert max(ratio) > 1
        assert np.linalg.eigvalsh(work - bounded)[0] >= -3e-12 * np.linalg.norm(work)


def test_prepared_poisson_reports_nonconvergence(form, geometry, monkeypatch):
    """An unconverged inverse must not silently enter dynamics."""
    scalar, _, _, _ = prepare(form, geometry, 0)
    inverse, _ = form.poisson_inverse(scalar, rtol=1e-12)
    monkeypatch.setattr(form, "cg", lambda A, b, **kwargs: (b, 120))
    with pytest.raises(ArithmeticError, match="CG failed"):
        inverse(np.ones(scalar.shape))
    for tolerance in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive finite"):
            form.poisson_inverse(scalar, rtol=tolerance)


@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_scalar_harmonic_map_preserves_the_physical_trial_and_adjoint(form, geometry, method):
    """Compare with explicit SH values and independent weighted sums."""
    from experiments.igrf.spectral_energy import scalar_harmonic_operator
    from kompe import SHBasis
    from scripts.tools.check_igrf_currents import INNER
    from scripts.tools.check_igrf_source_solve import spherical_arrays

    if method == "ducc":
        pytest.importorskip("ducc0")
    scalar, _, _, _ = prepare(form, geometry, 0)
    basis = SHBasis(9, 4, legendre_method="scipy")
    operator, free = scalar_harmonic_operator(scalar, basis, radius=INNER, method=method)
    rng = np.random.default_rng(745)
    full = rng.normal(size=(*scalar.shape, 3))
    full.reshape(-1, 3)[scalar.fixed] = 0
    amplitudes = full.reshape(-1, 3)[free]
    points = (INNER * scalar.normal).reshape(-1, 3)
    Y = spherical_arrays(points, basis, include_gradient=False)[2]
    values = scalar.values(full).reshape(len(points), -1)
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    expected = (Y.T @ (scalar.weights.reshape(-1, 1) * values)) / (INNER**2 * norm[:, None])
    actual = operator(amplitudes)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-13)
    work = rng.normal(size=actual.shape)
    np.testing.assert_allclose(
        amplitudes.T @ operator.adjoint()(work), expected.T @ work, rtol=2e-12, atol=5e-13
    )
    np.testing.assert_allclose(operator(amplitudes[:, 0]), expected[:, 0], rtol=3e-12, atol=3e-13)
    assert len(free) + len(scalar.fixed) == np.prod(scalar.shape)
    assert not np.intersect1d(free, scalar.fixed).size


def test_harmonic_projection_rejects_an_aliased_boundary_work_grid(form, geometry):
    """The load grid is not automatically a resolved SH observer."""
    from experiments.igrf.spectral_energy import scalar_harmonic_operator
    from kompe import SHBasis
    from scripts.tools.check_igrf_currents import INNER

    scalar, _, _, _ = prepare(form, geometry, 0)
    nyquist = scalar.weights.shape[1] // 2
    with pytest.raises(ValueError, match="observer longitude"):
        scalar_harmonic_operator(scalar, SHBasis(nyquist, nyquist), radius=INNER, method="direct")


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("degree", [3, 7])
def test_unstructured_scalar_trace_keeps_values_curls_and_exact_adjoint(
    form, geometry, upper, degree
):
    """Change the energy quadrature, not the physical scalar trial."""
    from closed_hodge_check import CHARTS, dual_vectors, hodge_fields, meridian
    from experiments.igrf.spectral_energy import scalar_trace_operator
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from upper_chart_hodge import CHARTS as UPPER_CHARTS
    from upper_chart_hodge import meridian as upper_meridian

    charts, coordinate, radius = (
        (UPPER_CHARTS, upper_meridian, OUTER) if upper else (CHARTS, meridian, INNER)
    )
    rng = np.random.default_rng(384)
    parts = []
    for region, leg in charts:
        # Arbitrary paths, including beyond a complete evaluation block.
        a, v = rng.uniform(0.09, 1.48, 1031), rng.uniform(-0.4, 7, 1031)
        labels = np.column_stack((a, v, np.full_like(a, not upper)))
        x, J = tube_jacobian(geometry[region], labels)
        parts.append(
            dict(
                points=x[:, leg],
                surface_jacobian=J[:, :2, leg],
                labels=labels,
                region=np.full(len(a), region == "cap"),
                leg=np.full(len(a), leg),
            )
        )
    table = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    # A separate physical ring form supplies the space and its gauge.
    from scipy.special import roots_legendre

    z, w = roots_legendre(8)
    q = (z + 1) / 2
    longitude = 2 * np.pi * np.arange(16) / 16
    rings = []
    for patch, (region, leg) in enumerate(charts):
        a = (
            q * np.pi / 2
            if upper
            else (
                2 * np.arcsin(np.sqrt(q / 2))
                if region == "cap"
                else np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
            )
        )
        aa, vv = np.broadcast_arrays(a[:, None], longitude)
        labels = np.column_stack((aa.ravel(), vv.ravel(), np.full(aa.size, not upper)))
        x, J = tube_jacobian(geometry[region], labels)
        tangents = J[:, :2, leg].reshape(8, 16, 2, 3).copy()
        tangents[..., 0, :] /= coordinate(a, region)[1][:, None, None]
        dual, area = dual_vectors(tangents)
        rings.append(
            (
                np.full(8, patch),
                q,
                dual,
                x[:, leg].reshape(8, 16, 3) / radius,
                area * w[:, None] / 2 * (2 * np.pi / 16),
            )
        )
    scalar = form.SurfaceForm(
        *(np.concatenate(parts) for parts in zip(*rings, strict=True)),
        charts=charts,
        intervals=3,
        m=2,
        degree=degree,
    )
    operator, free = scalar_trace_operator(scalar, table, coordinate=coordinate, radius=radius)
    full = rng.normal(size=(*scalar.shape, 3)) + 1j * rng.normal(size=(*scalar.shape, 3))
    full.reshape(-1, 3)[scalar.fixed] = 0
    amplitudes = full.reshape(-1, 3)[free]
    expected = []
    for values in (full.real, full.imag):
        potential, _, curl = hodge_fields(
            np.concatenate((np.zeros_like(values), values), axis=-1),
            table,
            3,
            2,
            charts=charts,
            coordinate=coordinate,
            radius=radius,
            degree=degree,
        )
        expected.append(np.concatenate((potential[:, None, 3:], radius * curl), axis=1))
    expected = expected[0] + 1j * expected[1]
    actual = operator(amplitudes)
    np.testing.assert_allclose(actual, expected, rtol=4e-13, atol=3e-12)
    np.testing.assert_allclose(
        operator(amplitudes[:, 0]), expected[..., 0], rtol=4e-13, atol=3e-12
    )
    work = rng.normal(size=actual.shape) + 1j * rng.normal(size=actual.shape)
    left = amplitudes.conj().T @ operator.adjoint()(work)
    right = expected.reshape(-1, 3).conj().T @ work.reshape(-1, 3)
    np.testing.assert_allclose(left, right, rtol=8e-13, atol=2e-10)
    np.testing.assert_allclose(
        operator.adjoint()(work[..., 0]), operator.adjoint()(work)[:, 0], atol=2e-11
    )
    assert len(free) + len(scalar.fixed) == np.prod(scalar.shape)

    # An affine joined meridian is represented exactly by Greville
    # coefficients, giving an independent analytic field on every chart.
    knots = scalar.bases[0].t
    greville = np.array([knots[i + 1 : i + degree + 1].mean() for i in range(scalar.local_count)])
    full = np.zeros(scalar.shape)
    for patch in range(len(charts)):
        full[
            patch * (scalar.local_count - 1) : patch * (scalar.local_count - 1)
            + scalar.local_count,
            0,
        ] = patch + greville
    actual = operator(full.ravel()[free])
    for patch, (region, leg) in enumerate(charts):
        take = (table["region"] == (region == "cap")) & (table["leg"] == leg)
        q, dq = coordinate(table["labels"][take, 0], region)
        reverse = patch < len(charts) // 2
        np.testing.assert_allclose(actual[take, 0], patch + (1 - q if reverse else q), atol=4e-14)
        dual = dual_vectors(table["surface_jacobian"][take])[0][:, 0]
        expected = (
            (1 - 2 * reverse)
            * radius
            * np.cross(table["points"][take] / radius, dual * dq[:, None])
        )
        np.testing.assert_allclose(actual[take, 1:], expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("rotated", [False, True])
def test_cached_gradient_and_trace_are_true_adjoint_pairs(form, geometry, rotated):
    """Keep gradient, flux and interface pairings mutually adjoint."""
    scalar, _, _, E = prepare(form, geometry, 0.7)
    rng = np.random.default_rng(39)
    coefficients = rng.normal(size=(*scalar.shape, 3))
    gradient = scalar.gradient(coefficients, rotated=rotated)
    work = scalar.gradient_work(E[..., None], rotated=rotated)
    chunks = np.array_split(np.arange(len(E)), 3)
    np.testing.assert_allclose(
        np.concatenate([scalar.gradient(coefficients, rotated=rotated, rings=i) for i in chunks]),
        gradient,
        rtol=2e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        sum(scalar.gradient_work(E[i, ..., None], rotated=rotated, rings=i) for i in chunks),
        work,
        rtol=8e-13,
        atol=1e-13,
    )
    expected = np.einsum("qvcf,qvc,qv->f", gradient, E, scalar.weights)
    actual = np.einsum("imf,imk->f", coefficients, work)
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-12)
    flux = rng.normal(size=(*scalar.weights.shape, 2))
    np.testing.assert_allclose(
        np.einsum("imf,img->fg", coefficients, scalar.flux_work(flux)),
        np.einsum("qvf,qvg->fg", scalar.values(coefficients), flux),
        rtol=3e-14,
        atol=3e-12,
    )
    line = rng.normal(size=(scalar.weights.shape[1], 2))
    for chart in scalar.charts:
        for q in (0.0, 0.37, 1.0):
            np.testing.assert_allclose(
                np.einsum("imf,img->fg", coefficients, scalar.trace_work(chart, q, line)),
                scalar.trace_values(coefficients, chart, q).T @ line,
                rtol=2e-14,
                atol=2e-14,
            )


def test_chart_specific_knots_keep_joined_values_and_traces(form, geometry):
    """Different knots cannot split a shared interface scalar."""
    from scipy.interpolate import BSpline

    template, _, _, _ = prepare(form, geometry, 0.7)
    bases = tuple(
        BSpline(basis.t ** (1 + i / 2), basis.c, basis.k) for i, basis in enumerate(template.bases)
    )
    scalar = form.SurfaceForm(
        template.patch,
        template.q,
        template.dual,
        template.normal,
        template.weights,
        charts=template.charts,
        intervals=template.local_count - template.degree,
        m=(template.width - 1) // 2,
        degree=template.degree,
        bases=bases,
    )
    rng = np.random.default_rng(356)
    C = rng.normal(size=(*scalar.shape, 3)) + 1j * rng.normal(size=(*scalar.shape, 3))
    order = rng.permutation(len(scalar.q))
    for derivative in (0, 1):
        expected = np.empty((len(scalar.q), scalar.width, 3), dtype=complex)
        for patch, basis in enumerate(bases):
            rows = scalar.patch == patch
            block = C[
                patch * (scalar.local_count - 1) : patch * (scalar.local_count - 1)
                + scalar.local_count
            ]
            if patch < len(bases) // 2:
                block = block[::-1]
            expected[rows] = np.einsum("qi,imf->qmf", basis(scalar.q[rows], nu=derivative), block)
        B = scalar.meridional_values(scalar.patch[order], scalar.q[order], derivative)
        actual = (B @ C.reshape(scalar.nodes, -1)).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected[order], rtol=3e-13, atol=2e-12)
    for patch in range(len(bases) - 1):
        q_left = 0 if patch < len(bases) // 2 else 1
        q_right = 1 if patch + 1 < len(bases) // 2 else 0
        np.testing.assert_allclose(
            scalar.trace_values(C, scalar.charts[patch], q_left),
            scalar.trace_values(C, scalar.charts[patch + 1], q_right),
            atol=3e-15,
        )
    work = rng.normal(size=(scalar.weights.shape[1], 3))
    for chart in scalar.charts:
        np.testing.assert_allclose(
            np.einsum("imf,img->fg", C.conj(), scalar.trace_work(chart, 0.37, work)),
            scalar.trace_values(C, chart, 0.37).conj().T @ work,
            rtol=3e-13,
            atol=3e-13,
        )


@pytest.mark.parametrize("source", ["current_flux", "electric"])
def test_cached_poisson_matches_streaming_with_line_sources(form, geometry, source, tmp_path):
    """Reuse the same factor for multiple physical right-hand sides."""
    from closed_hodge_check import surface_poisson

    scalar, rows, _, E = prepare(form, geometry, 0.7)
    scalar.factor()
    if source == "electric":
        data = np.stack((E, 2 * E), axis=-1)
        rhs = np.concatenate(
            (scalar.gradient_work(data), scalar.gradient_work(data, rotated=True)), axis=-1
        )
        lines = ()
    else:
        data = scalar.weights[..., None] * np.stack(
            (scalar.normal[..., 0], scalar.normal[..., 2]), axis=-1
        )
        data -= scalar.weights[..., None] * (data.sum(axis=(0, 1)) / scalar.weights.sum())
        line = 0.01 * scalar.V[:, 1:3]
        lines = ((scalar.charts[0], 0.0, line), (scalar.charts[-1], 0.0, -line))
        rhs = scalar.flux_work(data)
        for chart, q, flux in lines:
            rhs += scalar.trace_work(chart, q, flux)
    expected = surface_poisson(
        ((*row[:5], d) for row, d in zip(rows, data, strict=True)),
        3,
        2,
        16,
        source=source,
        line_sources=lines,
        degree=4,
    )
    factor = scalar.factorization.copy()
    actual = scalar.solve(rhs)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(scalar.solve(2 * rhs), 2 * expected, rtol=2e-11, atol=4e-12)
    np.testing.assert_array_equal(scalar.factorization, factor)
    from experiments.igrf.prepared_arrays import disk_array

    scalar.factorization = disk_array(scalar.factorization, tmp_path / "poisson.npy")
    assert scalar.factorization.flags.f_contiguous
    np.testing.assert_array_equal(scalar.solve(rhs), actual)
    np.testing.assert_array_equal(scalar.factorization, factor)


def test_batched_shell_energy_keeps_the_gauge_and_all_cross_terms(form, geometry):
    """Compare work factors and a separate inverse on a strided bank."""
    scalar, _, _, _ = prepare(form, geometry, 0.0)
    scalar.factor()
    rng = np.random.default_rng(712)
    storage = rng.normal(size=(np.prod(scalar.shape), 51))
    keep = storage[:, 47:].copy()
    loads = storage[:, :47].copy()
    expected = scalar.poisson_work_factor(loads)
    inverse = scalar.solve(loads.reshape(*scalar.shape, -1)).reshape(loads.shape)
    actual = scalar.poisson_work_factor(storage[:, :47], overwrite_loads=True)
    assert np.shares_memory(actual, storage)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=3e-14)
    np.testing.assert_allclose(actual.T @ actual, loads.T @ inverse, rtol=3e-13, atol=2e-12)
    np.testing.assert_array_equal(actual[scalar.fixed], 0)
    np.testing.assert_array_equal(storage[:, 47:], keep)


def test_nested_shell_work_against_degree_two_fields(form, geometry):
    """Two degree-two sources give exact self and signed mutual work."""
    from closed_shell_energy_bounds import shell_gram
    from current_basis import CurrentBasis
    from fixed_current_shell import nested_shell_field
    from shared_switch_work import shell_work
    from shell_current import shell_current_source, shell_scalar_bases

    r, degree = 1.12, 5
    sources = CurrentBasis(geometry, closed=(2, 1), cap=(2, 1), log_order=0, paired_log=False)
    fine = shell_current_source(
        geometry, sources.coordinates(), r, (8, 3, 32, 16), degree=degree
    ).form
    x, _, z = np.moveaxis(fine.normal, -1, 0)
    # -Δ_S ψ = 6 ψ/r². Supply this current without using a Poisson
    # matrix. The analytic Gram follows from integrating on the sphere.
    value = np.stack((x * z, z * z - 1 / 3 - x * z), axis=-1)
    J = fine.flux_work(6 / r**2 * fine.weights[..., None] * value)
    c, k = shell_scalar_bases(2, degree, r)
    coarse = nested_shell_field(fine, [k if patch == "cap" else c for patch, _ in fine.charts], J)
    fine.factor()
    psi = fine.solve(J)
    G = J.reshape(-1, 2).T @ psi.reshape(-1, 2)
    G0 = J.reshape(-1, 2).T @ coarse.reshape(-1, 2)
    exact = np.pi / 15 * np.array([[24, -24], [-24, 56]])
    np.testing.assert_allclose(G, exact, rtol=2e-6)
    # One physical field generates all source, volume and test work.
    # Use a signed test so dropping a mutual term cannot pass this.
    _, source, volume, measured = shell_work(fine, J, J[..., :1] - J[..., 1:])
    np.testing.assert_allclose(source, exact, rtol=2e-6)
    np.testing.assert_allclose(volume, source, rtol=5e-11)
    np.testing.assert_allclose(measured, (exact[0] - exact[1])[None], rtol=2e-6)
    np.testing.assert_allclose(
        G - G0, shell_gram(fine.weights, fine.gradient(psi - coarse)), atol=1e-11
    )
    assert 0 < np.linalg.norm(G - exact) < np.linalg.norm(G0 - exact)


@pytest.fixture
def evidence_packet(form, tmp_path):
    """Save manufactured fields with the normal integrity check."""
    from extend_longitude_potentials import write_packet

    def packet(name, arrays, **metadata):
        path = tmp_path / name
        write_packet(path, arrays, metadata)
        return path.with_suffix(".npz"), metadata["sha256"]

    return packet


def test_physical_current_mixtures_commute_with_the_radial_green_field(evidence_packet):
    """Summing FACs before reconstruction retains the mutual energy."""
    from green_switch_iteration import _direction_sources, _green_work
    from scipy.special import roots_legendre

    rng = np.random.default_rng(321)
    edges, degree = np.array([1.0, 1.18, 1.5]), np.array([1, 2, 7])
    nodes, packets = [], []
    grid = dict(degree=degree, order=np.array([0, 1, 2]), drives=np.eye(2))
    for i, q in enumerate((5, 7)):
        r = edges[i] + (roots_legendre(q)[0] + 1) * np.diff(edges)[i] / 2
        nodes.append(r)
        part, _ = evidence_packet(
            f"shell-{i}",
            dict(
                **grid, radii=r, intervals=[i], direction_df=rng.normal(size=(q, len(degree), 4))
            ),
            radial_sha256="nodes",
            direction_sha256="FACs",
            source_order=q,
        )
        packets.append(part)
    grid.update(offsets=[0, 5, 12], source_radii=np.concatenate(nodes))
    X = np.array([[1, -2], [-3, 1], [0.5, 0], [0, 1.7]])
    full = _direction_sources(packets, grid, "nodes", "FACs", {})
    mixed = _direction_sources(packets[::-1], grid, "nodes", "FACs", {}, coefficients=X)
    P, V, dual = _green_work(edges, degree, full)
    p, v, small_dual = _green_work(edges, degree, mixed)
    np.testing.assert_allclose(small_dual, dual @ X, rtol=2e-12, atol=1e-15)
    for reduced, original in ((p, P), (v, V)):
        np.testing.assert_allclose(reduced, X.T @ original @ X, rtol=2e-12, atol=2e-14)


def test_free_rate_field_exposes_work_outside_the_solved_space(evidence_packet, tmp_path):
    """Test the free state on retained and omitted physical currents."""
    from shared_switch_work import screened_equations

    packet = evidence_packet
    rng = np.random.default_rng(719)
    nold, nf, nd = 4, 1, 2
    # Work is the physical dot product of five source fields.
    B, D = rng.normal(size=(2, 6, nold + nf))
    P, T = B.T @ B, D.T @ D
    old = rng.normal(size=(5, 2))
    W = rng.normal(size=(nold, 2))
    new = np.pad(W, ((0, nf), (0, 0)))
    C = np.column_stack((old, new))
    applied = rng.normal(size=(5, nd))
    X = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ applied)
    base, _ = packet(
        "parent",
        dict(current_coordinates=old, poloidal_current_action=P @ old, applied=applied),
        step_sha256="previous",
    )
    direction, wh = packet("sources", dict(equation_direction=W), step_sha256="selected")
    step, sh = packet(
        "step",
        dict(
            drives=np.eye(nd),
            span_coefficients=X[None],
            old_toroidal_action=(T @ C)[:nold],
            fine_toroidal_action=(T @ C)[nold:],
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
        ),
        step_sha256="previous",
        solution_sha256="geometry",
        sources_sha256="closed",
        response_sha256=wh,
    )
    rates, rh = packet("nodes", dict(offsets=[0, 1]))
    fac, _ = packet(
        "fac",
        dict(current_df=B[None, :, -1:], source_radii=[1.2]),
        directions_sha256="closed",
        candidate_sha256=rh,
    )
    # The requested rate is the second case in the joint field packet.
    amplitudes = np.column_stack((rng.normal(size=(2, nd)), X[-2:]))
    dual = B @ new @ amplitudes
    green, gh = packet(
        "field",
        dict(source_dual=dual[None], source_radii=[1.2], direction_coefficients=amplitudes),
        search_sha256=wh,
        step_sha256="selected",
        candidate_sha256=rh,
        free_rate_steps_sha256=["other", sh],
    )
    factor, _ = packet("coordinates", dict(replaced=[]), solution_sha256="geometry")
    tests, _ = packet(
        "current-tests",
        dict(indices=[0], replaced=[], work=B[:, :nold].T @ dual),
        field_sha256=gh,
        component="poloidal",
    )
    screened_equations(
        tmp_path / "measured", step, base, direction, rates, fac, green, factor, [tests]
    )
    with np.load(tmp_path / "measured.npz") as a:
        residual = a["current_equation_residual"][0]
        np.testing.assert_allclose(residual, applied + (P + T) @ C @ X, atol=2e-13)
        np.testing.assert_allclose(C.T @ residual, 0, atol=2e-13)
        assert np.linalg.norm(residual) > 0.1
        np.testing.assert_allclose(a["poloidal_replay"], 0, atol=2e-13)
        np.testing.assert_allclose(a["toroidal_replay"], 0, atol=2e-13)


def test_shared_current_resolve_keeps_mutual_induction_and_uses_all_shells(
    evidence_packet, tmp_path
):
    """A closed, undriven current responds only through mutual work."""
    from shared_switch_work import compare, solve

    packet = evidence_packet
    solution, key = packet("solution", {}, geometry_sha256="dipole", voltage_unit=2.5)
    # Independently specify three vector fields on two radial shells.
    # The third, closed current has no direct upper-boundary forcing.
    B = np.array([[[2, 1, -1], [0, 1, 2]], [[1, -0.5, 2], [0, 1, -1]]])
    P = np.diag([1.0, 3.0, 2.0])
    U = np.array([[1.0, 0], [0, 2.0], [0, 0]])
    old = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    new = np.array([[0.0, 0, 1.0]])
    frozen = np.array([[1.0, -1.0], [0, 0.5], [0, 0]])
    poloidal = np.array([[2.0, -1.0, 3.0]])
    prep, pkey = packet(
        "sources",
        dict(
            poloidal_work=P,
            volume_poloidal_work=P,
            upper_work=U,
            old_sources=old,
            fine_source_coefficients=new,
            old_rates_in_trial=frozen,
            basis_poloidal_V=poloidal,
            paths=["circuit"],
            drives=["north", "south"],
        ),
        solution_sha256=key,
        sources_sha256="balanced",
        step_sha256="previous",
        retained_patterns=2,
    )

    def shells(fields, meridians):
        parts = []
        for i, field in enumerate(fields):
            G = field.T @ field
            part, _ = packet(
                f"shell{i}-{meridians}",
                dict(
                    indices=[i],
                    work=G,
                    volume_work=G,
                    perimeter_work=field[:1],
                    old_current_action=old @ G,
                    fine_current_action=new @ G,
                    physical_source_replay=G,
                ),
                preparation_sha256=pkey,
                rule=[meridians, 1, 8, 4],
                radial_sha256="two",
                total_shells=2,
            )
            parts.append(part)
        return parts

    parts = shells(B, 2)
    for incomplete in ([], parts[:1], [parts[0], parts[0]]):
        with pytest.raises(ValueError, match="every radial shell exactly once"):
            solve(tmp_path / "partial", solution, prep, incomplete)
    solve(tmp_path / "complete", solution, prep, parts[::-1])
    H = P + B.reshape(-1, 3).T @ B.reshape(-1, 3)
    retained = np.vstack([np.linalg.solve(H[:2, :2], -U[:2]), [0.0, 0.0]])
    exact = np.linalg.solve(H, -U)
    rates = np.stack([frozen, retained, exact])
    assert np.linalg.norm(exact[-1]) > 0.01
    with np.load(tmp_path / "complete.npz") as result:
        np.testing.assert_allclose(result["span_coefficients"], rates)
        np.testing.assert_allclose(result["old_physical_currents"], old @ rates)
        np.testing.assert_allclose(result["fine_coefficients"], new @ rates)
        np.testing.assert_allclose(result["projected_current_equations"][-1], 0, atol=6e-16)
        np.testing.assert_allclose(result["magnetic_work"][-1], -exact.T @ U)
        np.testing.assert_allclose(result["applied_work"][-1], -exact.T @ U)
        np.testing.assert_allclose(result["native_poloidal_V"], poloidal @ rates)
        np.testing.assert_allclose(result["native_toroidal_V"], 2.5 * B[:, :1].sum(axis=0) @ rates)

    # Add a magnetic field while keeping the drive and observer fixed.
    fine_B = np.concatenate((B, [[[1.0, -2, 0.6]], [[0.5, 1.0, -1]]]), axis=1)
    solve(tmp_path / "finer", solution, prep, shells(fine_B, 4))
    q = np.array([[0.5, -3.0, 0.7]])
    observer, okey = packet(
        "circuit",
        dict(
            cases=[[3, 2, 2]],
            old_source_V=q[None, :, :2],
            fine_source_V=q[None, :, 2:],
            fixed_drive=[1, 0],
            frozen_check_drive=[0, 1],
        ),
        sources_sha256="balanced",
    )
    measured = []
    for name in ("complete", "finer"):
        step = tmp_path / f"{name}.npz"
        skey = json.loads(step.with_suffix(".json").read_text())["sha256"]
        with np.load(step) as k:
            values = q[:, :2] @ k["old_physical_currents"] + q[:, 2:] @ k["fine_coefficients"]
        path, _ = packet(
            f"{name}-circuit",
            dict(cases=[[3, 2, 2]], total_V=values),
            observer_sha256=okey,
            step_sha256=skey,
        )
        measured.append((step, path))
    compare(tmp_path / "contrast", prep, observer, *measured)
    with np.load(tmp_path / "contrast.npz") as result:
        for label in (
            "source_change_replay_V",
            "field_change_replay_V",
            "independent_row_replay_V",
            "volume_versus_source_V",
            "current_projection_energy_replay",
        ):
            np.testing.assert_allclose(result[label], 0, atol=1e-15)
        assert np.linalg.norm(result["interaction_V"]) > 0.01


def test_current_work_reciprocity_with_compensated_and_new_fac(evidence_packet, tmp_path):
    """Recover individual current rows, including a mixed FAC."""
    from current_krylov import screen
    from shared_switch_work import current_equations

    packet = evidence_packet
    C = np.array([[1.0, -0.4, 0], [0, 1.2, 0], [0, 0.7, 0], [0, 0, 1.0]])
    B = np.array([[1.0, 2, -3, 0.5], [1.0, 0.4, 1, -0.2], [-0.4, 0.8, 0.7, 1.0]])
    P = B.T @ B
    T = np.eye(4) + np.outer(B[0], B[0])
    U = np.array([[2.0, 1], [-1, 2], [0, 0], [0, 0]])
    old, _ = packet(
        "retained",
        dict(
            poloidal_current_action=P[:3] @ C[:, :2],
            current_coordinates=C[:3, :2],
            applied=U[:3],
            drives=[1, 2],
        ),
        solution_sha256="original",
        step_sha256="first",
    )
    coordinates, ckey = packet("coordinates", dict(replaced=[0], change=[[1.0], [-1.0]]))
    factor, _ = packet(
        "metric",
        dict(factor=np.linalg.cholesky(T[:2, :2]), scale=np.ones(2), replaced=[0]),
        solution_sha256="original",
        coordinates_sha256=ckey,
    )
    ref, key = packet("rates", dict(offsets=[0, 1, 3], drives=[1, 2]))
    green, gkey = packet(
        "green", dict(source_work=P[None, 2:, 2:]), directions_sha256="FACs", candidate_sha256=key
    )
    parts = [
        packet(
            f"part{i}",
            dict(work=w * P[:2, 2:], indices=[i], replaced=[0]),
            field_sha256=gkey,
            component="poloidal",
        )[0]
        for i, w in enumerate([0.25, 0.75])
    ]
    span = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ U)
    step, _ = packet(
        "switch",
        dict(
            drives=[1, 2],
            span_coefficients=span[None],
            old_toroidal_action=T[:2] @ C,
            fine_toroidal_action=T[2:] @ C,
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            upper_work=C.T @ U,
        ),
        solution_sha256="original",
        geometry_sha256="manufactured",
        retained_step_sha256="first",
        rule=[2, 1, 8, 4],
        preparation_sha256="sources",
        sources_sha256="FACs",
        trial_order=["manufactured"],
    )
    with pytest.raises(ValueError, match="every poloidal source interval"):
        current_equations(tmp_path / "incomplete", step, old, factor, ref, green, parts[:1])
    current_equations(tmp_path / "all", step, old, factor, ref, green, parts)
    exact = U + (P + T) @ C @ span
    # A projected balance need not hold on individual currents.
    np.testing.assert_allclose(C.T @ exact, 0, atol=1e-15)
    assert np.linalg.norm(exact) > 1e-2
    with np.load(tmp_path / "all.npz") as result:
        np.testing.assert_allclose(result["current_coordinates"], C)
        np.testing.assert_allclose(result["signed_current_action"], (P + T) @ C)
        np.testing.assert_allclose(result["current_equation_residual"][0], exact, atol=1e-15)
        for which in [
            "poloidal_replay",
            "toroidal_replay",
            "upper_work_replay",
            "old_load_decomposition_replay",
        ]:
            np.testing.assert_allclose(result[which], 0, atol=2e-15)
        drive, fac = np.split(result["old_residual_for_unit_loads"], [U.shape[1]], axis=1)
        np.testing.assert_allclose(drive + fac @ C[2:] @ span, exact[:2], atol=2e-15)
        np.testing.assert_allclose(
            result["old_dual_residual_gram"][0],
            exact[:2].T @ np.linalg.solve(T[:2, :2], exact[:2]),
        )
    screen(tmp_path / "response", step, tmp_path / "all.npz", factor, coordinates)
    with np.load(tmp_path / "response.npz") as response:
        W = response["equation_direction"]
        unpack = np.array([[1, 0], [-1, 1]])
        np.testing.assert_allclose(response["physical_direction"], unpack @ W)
        np.testing.assert_allclose(response["work_against_retained"][:, 0], 0, atol=2e-14)
        # There is just one missing old-current direction in this
        # example. Restore it without using the answer or any circuit.
        w = W[:, np.argmax(np.linalg.norm(W, axis=0))]
        all_currents = np.column_stack((C, np.r_[w, 0, 0]))
        solved = all_currents @ np.linalg.solve(
            all_currents.T @ (P + T) @ all_currents, -all_currents.T @ U
        )
        np.testing.assert_allclose((P + T) @ solved, -U, atol=4e-15)
    screen(tmp_path / "one-FAC", step, tmp_path / "all.npz", factor, coordinates, fac_loads=(1, 2))
    with np.load(tmp_path / "one-FAC.npz") as one, np.load(tmp_path / "response.npz") as all_loads:
        np.testing.assert_allclose(
            one["equation_direction"], all_loads["equation_direction"][:, -1:]
        )
        np.testing.assert_allclose(
            one["physical_direction"], all_loads["physical_direction"][:, -1:]
        )
    with pytest.raises(ValueError, match="unit FAC loads"):
        screen(
            tmp_path / "missing", step, tmp_path / "all.npz", factor, coordinates, fac_loads=(2, 3)
        )


def test_relaxed_fac_fields_minimize_energy_at_fixed_physical_amplitudes():
    """Compare current elimination to the constrained energy minimum."""
    from shared_switch_work import relaxed_fac_fields

    B = np.array([[1, -2, 1, 0.2], [0.1, 0, 1.3, -1], [0.8, -0.4, 0.3, 2]])
    H = np.eye(4) + B.T @ B
    F = np.array([[0, 2, 0, -1], [0, 0.5, 0, 1]])
    Z = relaxed_fac_fields(H, F)
    lift = np.linalg.solve(H, F.T)
    exact = np.linalg.solve((F @ lift).T, lift.T).T
    np.testing.assert_allclose(Z, exact, rtol=1e-14)
    np.testing.assert_allclose(F @ Z, np.eye(2), atol=1e-15)
    np.testing.assert_allclose((H @ Z)[[0, 2]], 0, atol=1e-15)
    U = np.array([1, 0.3, -2, 0.4])
    np.testing.assert_allclose(np.linalg.solve(Z.T @ H @ Z, -Z.T @ U), F @ np.linalg.solve(H, -U))


def test_fac_group_release_matches_independently_constrained_currents(evidence_packet, tmp_path):
    """Release physical amplitudes, not the mixed trial coordinates."""
    from current_krylov import fac_feedback
    from ribbon_source_observer import fac_mode_observations, observe

    put = evidence_packet
    rng = np.random.default_rng(76193)
    nold, nf, nd = 5, 3, 2
    fields = rng.normal(size=(2, 13, nold + nf))
    P, T = fields.transpose(0, 2, 1) @ fields
    C0 = rng.normal(size=(nold + nf, 5))
    C0[nold:, :2] = 0
    W = rng.normal(size=(nold, 2))
    C = np.column_stack((C0, np.pad(W, ((0, nf), (0, 0)))))
    H = C.T @ (P + T) @ C
    U = C[:nold].T @ rng.normal(size=(nold, nd))
    F = C[nold:]
    n = C0.shape[1]
    previous = np.pad(np.linalg.solve(H[:n, :n], -U[:n]), ((0, 2), (0, 0)))
    y0 = F @ previous

    def constrained(ids):
        B = F[ids]
        block = np.block([[H, B.T], [B, np.zeros((len(B), len(B)))]])
        return np.linalg.solve(block, np.vstack((-U, y0[ids])))[: len(H)]

    held, free = constrained(np.arange(nf)), np.linalg.solve(H, -U)
    X = np.stack((previous, held, free))
    coord, ch = put("coords", dict(change=np.empty((nold, 0)), replaced=np.array([], dtype=int)))
    eq, eh = put(
        "individual", dict(current_coordinates=C0), step_sha256="parent", candidate_sha256="grid"
    )
    response, rh = put(
        "new-original",
        dict(equation_direction=W),
        step_sha256="parent",
        equations_sha256=eh,
        provenance={str(coord): ch},
    )
    sources, sh = put("FACs", {}, retained_FAC_count=2)
    step, _ = put(
        "solved",
        dict(
            drives=np.eye(nd),
            span_coefficients=X,
            old_physical_currents=C[:nold] @ X,
            fine_coefficients=F @ X,
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            upper_work=U,
        ),
        step_sha256="parent",
        response_sha256=rh,
        sources_sha256=sh,
        rule=[5, 2, 8, 4],
        radial_sha256="nodes",
        geometry_sha256="traced",
        solution_sha256="loads",
        preparation_sha256="initial",
    )
    fac_feedback(tmp_path / "groups", tmp_path / "modes", step, eq, response, coord, sources)
    with np.load(tmp_path / "groups.npz") as a, np.load(tmp_path / "modes.npz") as b:
        expected = np.stack((held, constrained([2]), constrained([0, 1]), free))
        np.testing.assert_allclose(a["old_physical_currents"], C[:nold] @ expected, atol=5e-13)
        np.testing.assert_allclose(a["fine_coefficients"], F @ expected, atol=5e-13)
        np.testing.assert_allclose(a["change_outside_modes"], 0, atol=5e-13)
        np.testing.assert_allclose(a["relative_fac_work"][-1], 1, atol=1e-13)
        Y = np.vstack((b["old_physical_currents"], b["fine_coefficients"]))
        np.testing.assert_allclose(b["solved_poloidal"], Y.T @ P @ Y, atol=5e-13)
        np.testing.assert_allclose(b["solved_toroidal"], Y.T @ T @ Y, atol=5e-13)
        np.testing.assert_allclose(Y[nold:, :2], Y[nold:, 2:], atol=5e-13)
    rows = rng.normal(size=(4, 2, nold + nf))
    observer, _ = put(
        "ring-observer",
        dict(
            old_source_V=rows[:, :, :nold],
            fine_source_V=rows[:, :, nold:],
            drives=np.eye(nd),
            fixed_drive=[1, -0.5],
            physical_drive_factor=np.eye(nd),
            apex_longitude_rad=np.arange(4),
        ),
        geometry_sha256="traced",
        solution_sha256="loads",
        radial_sha256="nodes",
        shell_rule=[5, 2, 8, 4],
        sources_sha256=sh,
        footprints_sha256="test footprints",
    )
    groups = tmp_path / "groups.npz"
    observe(tmp_path / "ring", groups, observer)
    vol, sheet = rng.normal(size=(2, 4, nold + nf))
    sheet[:, nold:] = 0
    patches, _ = put(
        "enclosed",
        dict(
            volume_current=vol[:, :nold],
            sheet_current=sheet[:, :nold],
            fine_volume_current=vol[:, nold:],
            circulation=[(vol + sheet)[:, :nold]],
            fine_circulation=[vol[:, nold:]],
        ),
        sources_sha256=sh,
        geometry_sha256="traced",
        solution_sha256="loads",
        paths=[],
        rules=[],
    )
    fac_mode_observations(
        tmp_path / "mode-observations",
        tmp_path / "modes.npz",
        groups,
        observer,
        tmp_path / "ring.npz",
        patches,
    )
    with np.load(tmp_path / "mode-observations.npz") as v:
        np.testing.assert_allclose(v["free_V"], rows.sum(axis=1) @ C @ free, atol=5e-13)
        np.testing.assert_allclose(v["replay_difference_V"], 0, atol=5e-13)
        np.testing.assert_allclose(v["volume_current"], vol @ Y)
        np.testing.assert_allclose(v["sheet_current"], sheet @ Y)
        np.testing.assert_allclose(v["circulation_defect"], 0, atol=5e-13)


def test_independent_field_work_checks_minimum_not_only_energy(evidence_packet, tmp_path):
    """A missing harmonic can change both energy and stationarity."""
    from shared_switch_work import fac_mode_work

    # Parent field (1,2), relaxed field (1,0); their difference is
    # orthogonal to the relaxed field in the original energy metric.
    B = np.array([[1.0, 1.0], [2.0, 0.0]])
    H = B.T @ B
    modes, mh = evidence_packet(
        "modes",
        dict(solved_poloidal=0.6 * H, solved_toroidal=0.4 * H, relative_fac_work=[0.2]),
        preparation_sha256="currents",
        radial_sha256="radii",
        geometry_sha256="geometry",
        rule=[4, 2, 8, 4],
    )
    extra = np.outer([2.0, 1.0], [2.0, 1.0])
    P = np.stack((0.6 * H, extra))
    green, _ = evidence_packet(
        "green",
        # Deliberately perturb only the refined source-work integral;
        # it must not enter the independent volume metric.
        dict(source_work=np.stack((P[0], 1.1 * P[1])), volume_work=P),
        degree=2,
        geometry_sha256="geometry",
        mixtures_sha256=mh,
    )

    def shell(name, panels, T):
        return evidence_packet(
            name,
            dict(
                indices=[0],
                work=T,
                volume_work=T,
                perimeter_work=[],
                old_current_action=[],
                fine_current_action=[],
                physical_source_replay=[],
            ),
            preparation_sha256="currents",
            radial_sha256="radii",
            response_sha256=mh,
            rule=[panels, 2, 8, 4],
            total_shells=1,
        )[0]

    native, finer = shell("native", 4, 0.4 * H), shell("finer", 8, 0.4 * H + extra)
    fac_mode_work(tmp_path / "check", modes, green, [[native], [finer]], degrees=[1, 2])
    with np.load(tmp_path / "check.npz") as a:
        # New field gains squared norm j; removed field does too.
        j = np.array([[0.0, 1.0], [1.0, 2.0]])
        np.testing.assert_allclose(a["fixed_mode_energy_ratio"][..., 0], (1 + j) / (5 + 4 * j))
        np.testing.assert_allclose(
            a["stationarity_cosines"][..., 0], j / np.sqrt((1 + j) * (4 + j)), atol=2e-15
        )
        np.testing.assert_allclose(a["poloidal_minus_solve"][0], 0)
        np.testing.assert_allclose(a["toroidal_minus_solve"][0], 0)
        np.testing.assert_allclose(a["poloidal"][1] - a["poloidal_volume"][1], 0.1 * extra)


def test_ideal_lift_curl_with_radial_and_two_tangential_fields(form):
    """Check three degree-one vector harmonics in Cartesian space."""
    from ideal_gradient_lift import curl_coefficients
    from kompe import SHBasis
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    basis = SHBasis(1, 0)
    n = np.array([0.36, -0.48, 0.80])
    z = np.array([0.0, 0.0, 1.0])
    r = 1.26
    x = r * n

    # Y=cos(theta); its unit-sphere gradient is z - n_z n.
    def fields(x):
        radius = np.linalg.norm(x)
        normal = x / radius
        g = z - normal[2] * normal
        h = (radius - INNER) / (OUTER - INNER) / radius**3
        return h * np.column_stack((normal[2] * normal, g, np.cross(normal, g)))

    dx, dy, dz = [(fields(x + 1e-5 * u) - fields(x - 1e-5 * u)) / (2e-5) for u in np.eye(3)]
    cartesian = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
    Br, cf, df = curl_coefficients(r, basis, np.eye(3)[:1, None], np.eye(3)[None, 1:, None])
    gradients = z - n[2] * n
    spectral = (
        n[:, None] * n[2] * Br + gradients[:, None] * cf + np.cross(n, gradients)[:, None] * df
    )
    np.testing.assert_allclose(spectral, cartesian, rtol=3e-9, atol=5e-10)


def test_electric_switch_witness_recovers_exact_radial_fac_work(form):
    """One interior bubble recovers three analytic dipolar drives."""
    from ideal_switch_energy import switch_work, volume_rule
    from kompe import SHBasis
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    modes = SHBasis(1, 1, min_degree=0, legendre_method="scipy")
    n, w, _, _ = volume_rule(6, 8)
    _, _, y, _ = spherical_arrays(n, modes, include_gradient=False)
    analysis = (2 * modes.n[:, None] + 1) / (4 * np.pi) * (y.T * w)
    dipole = modes.n == 1
    # B0 = n/r² is a manufactured field in the shell only.
    # Drive the upper sphere by grad_S(n_x, n_y, n_z); hold the lower
    # electric trace at zero. The exact r E_t is linear in radius,
    # giving a toroidal magnetic rate with purely radial curl.
    rotation = np.cross(n[..., None], np.eye(3)[None], axis=1)
    u = (analysis @ rotation.reshape(len(n), 9)).reshape(-1, 3, 3)
    spectra = modes, dipole, analysis[dipole] @ n, OUTER * u
    width = OUTER - INNER
    interior = -width / 4 * u[None]
    fixed = np.vstack((np.eye(3), interior.reshape(-1, 3)))
    gram = switch_work(spectra, (7, 14), 1, 1)
    exact = 8 * np.pi / (3 * width) * np.eye(3)
    # Stationarity on every free variation, not merely the energy.
    np.testing.assert_allclose(gram[3:] @ fixed, 0, atol=2e-12)
    np.testing.assert_allclose(fixed.T @ gram @ fixed, exact, atol=2e-12)
    measured = switch_work(spectra, (10, 18), 1, 1, witness=[interior])
    np.testing.assert_allclose(measured[0], exact, atol=2e-12)
    assert np.linalg.eigvalsh(gram[:3, :3] - exact).min() > 0.1


def test_outer_electric_lift_uses_physical_igrf_jacobian_and_traces(form):
    """Check Cartesian derivatives against off-grid physical fields."""
    from ideal_gradient_lift import upper_voltage
    from ideal_switch_energy import (
        angular_fields,
        background,
        curl_ideal,
        envelopes,
        velocity_on_sphere,
        volume_rule,
    )
    from kompe import SHBasis
    from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    rng = np.random.default_rng(786)
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    drives = rng.normal(size=(len(seed.n), 2))
    n, w, _, _ = volume_rule(24, 2)
    modes, used, bc, vc = angular_fields(n, w, drives)
    field = igrf_snapshot()
    main, c = igrf_coefficients()
    direction = rng.normal(size=(13, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    r = 1.37
    x, delta = r * direction, 2e-6
    _, _, y, gradient = spherical_arrays(x, modes)
    B, J = background(r, direction, y[:, used], gradient[:, :, used], modes.n[used], bc)
    finite_J = np.stack(
        [(field(x + delta * e)[0] - field(x - delta * e)[0]) / (2 * delta) for e in np.eye(3)],
        axis=2,
    )
    np.testing.assert_allclose(B, field(x)[0], atol=2e-13)
    np.testing.assert_allclose(J, finite_J, atol=8e-10)
    np.testing.assert_allclose(J, J.swapaxes(1, 2), atol=4e-13)
    np.testing.assert_allclose(np.trace(J, axis1=1, axis2=2), 0, atol=4e-13)
    angular, derivative = velocity_on_sphere(y, gradient, vc)
    _, g = upper_voltage(x, main, c, seed, drives)
    np.testing.assert_allclose(angular, np.cross(direction[..., None], g, axis=1), atol=2e-12)

    def electric(points):
        radius = np.linalg.norm(points, axis=1)
        normal = points / radius[:, None]
        _, g = upper_voltage(points, main, c, seed, drives)
        v = (
            np.cross(normal[..., None], g, axis=1)
            * (radius - INNER)[:, None, None]
            / (OUTER - INNER)
        )
        return np.cross(v, field(points)[0][..., None], axis=1)

    h = (r - INNER) / (OUTER - INNER)
    dv = h / r * derivative + angular[:, :, None, :] * direction[:, None, :, None] / (
        OUTER - INNER
    )
    curl = curl_ideal(B, J, h * angular, dv)
    dx, dy, dz = [
        (electric(x + delta * e) - electric(x - delta * e)) / (2 * delta) for e in np.eye(3)
    ]
    finite_curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
    np.testing.assert_allclose(curl, finite_curl, atol=3e-8)
    for radius in (INNER, OUTER):
        np.testing.assert_allclose(envelopes(radius, 6)[0], 0, atol=2e-15)


def test_smooth_curl_poloidal_current_and_both_flux_signs(form):
    """Test the current and the change of vector-potential gauge."""
    from ideal_ribbon_observation import curl_perimeter, poloidal_curl_source
    from kompe import SHBasis
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    modes = SHBasis(1, 0)
    r = np.linspace(INNER, OUTER, 11)
    width = OUTER - INNER
    # T=h/r³ at degree one gives ((rT)''-2T/r)/r = -4a/(d r⁵).
    np.testing.assert_allclose(
        poloidal_curl_source(r, modes, np.ones((1, 1, 1)))[:, 0, 0], -4 * INNER / (width * r**5)
    )
    # Evaluate -E + grad(r P Y) on arbitrary Cartesian line elements.
    x = np.column_stack((0.6 * r, -0.56 * r, np.sqrt(1 - 0.6**2 - 0.56**2) * r))
    n = x / r[:, None]
    dx = np.column_stack((np.sin(r), r, np.cos(r)))
    weight = np.linspace(0.03, 0.5, len(r))
    z = np.array([0, 0, 1])
    grad = z - n[:, 2, None] * n
    h = (r - INNER) / width
    E = (h / r**3)[:, None] * (n[:, 2, None] * n - 2 * grad + 3 * np.cross(n, grad))

    def gauge(x):
        radius = np.linalg.norm(x, axis=1)
        return -2 * (radius - INNER) * x[:, 2] / (width * radius**3)

    dg = (gauge(x + 1e-5 * dx) - gauge(x - 1e-5 * dx)) / 2e-5
    flux = curl_perimeter(
        x, dx, weight, modes, np.ones((1, 1, 1)), np.array([-2, 3]).reshape(1, 2, 1, 1)
    )
    poloidal = weight @ (-3 * h / r**3 * np.sum(np.cross(n, grad) * dx, axis=1))
    np.testing.assert_allclose(flux[0, 0], poloidal, atol=1e-13)
    np.testing.assert_allclose(flux.sum(), weight @ (dg - (E * dx).sum(1)), atol=2e-9)


def test_driven_and_zero_trace_work_on_a_radial_current(form):
    """Constant r² j_r gives the end voltage for every radial lift."""
    from ideal_boundary_work import potential_coefficients, radial_profiles, source_weights
    from scipy.special import roots_legendre
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    edges = np.array([INNER, INNER + 0.18, OUTER])
    orders = [18, 13]
    r = np.concatenate(
        [
            hi - (hi - lo) * ((1 + roots_legendre(q)[0]) / 2) ** 2
            for lo, hi, q in zip(edges[:-1], edges[1:], orders, strict=True)
        ]
    )
    dr = source_weights(edges, np.r_[0, np.cumsum(orders)], r)
    rng = np.random.default_rng(301)
    charges = rng.normal(size=(4, 3))
    tangent = rng.normal(size=(2, 2, 4, 2))
    tangent[:, 1] = 0
    pol, c0, c1 = potential_coefficients(r, np.zeros_like(tangent[:, 0]), tangent)
    h, dh = radial_profiles(r, edges)
    chi = h[..., None, None] * c0 + dh[..., None, None] * c1
    np.testing.assert_array_equal(pol, 0)
    ell = np.array([1, 2, 2, 3])
    angular = 4 * np.pi / (2 * ell + 1)
    measured = np.einsum("r,l,srla,lb->sab", dr, angular, chi, charges)
    voltage = tangent[0, 0] / OUTER**2 + tangent[1, 0] / OUTER**3
    np.testing.assert_allclose(measured[0], voltage.T @ (angular[:, None] * charges), atol=3e-13)
    np.testing.assert_allclose(measured[1:], 0, atol=3e-13)
    with pytest.raises(AssertionError):
        source_weights(edges, np.r_[0, np.cumsum(orders)], r[::-1])


def test_tangential_current_work_matches_poloidal_volume_work(form):
    """Compare the -T source pairing with B_r and B_CF directly."""
    from ideal_boundary_work import potential_coefficients, radial_profiles
    from numpy.polynomial import Polynomial
    from scipy.special import roots_legendre
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    z, w = roots_legendre(32)
    width = OUTER - INNER
    r, dr = INNER + (z + 1) * width / 2, w * width / 2
    ell = 3
    N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    # T=h(r)(r^-3 - R r^-4) gives zero normal trace at both ends.
    t = np.zeros((2, 2, 1, 1))
    t[:, 1, 0, 0] = [1, -OUTER]
    df, _, _ = potential_coefficients(r, np.zeros_like(t[:, 0]), t)
    h, _ = radial_profiles(r)
    pol = h[..., None, None] * df
    S = (r - INNER) * (OUTER - r)
    dS = OUTER + INNER - 2 * r
    j = (-2 - N * S / r**2) / r
    source = omega * N * (pol[:, :, 0, 0] @ (r**2 * dr * j))
    s = Polynomial([0, 1])
    profiles = (s, 4 * s * (1 - s), 4 * s * (1 - s) * (2 * s - 1))
    for measured, h in zip(source, profiles, strict=True):
        u = (r - INNER) / width
        base = r**-2 - OUTER * r**-3
        F = h(u) * base
        dF = h.deriv()(u) * base / width + h(u) * (-2 * r**-3 + 3 * OUTER * r**-4)
        volume = omega * N * (dr @ (dS * dF + N * S * F / r**2))
        np.testing.assert_allclose(measured, volume, rtol=3e-13, atol=3e-14)


def test_sector_panel_reconstructs_both_rates_and_keeps_the_rest_of_the_gap(
    evidence_packet, monkeypatch, tmp_path
):
    """Observe a signed coordinate change and an independent FAC."""
    import switch_panel_currents as panel
    from kompe import SHBasis

    packet, gh = evidence_packet, dict(geometry_sha256="test geometry")
    _, bsha = packet("bisected-apex-switch-20261125", {}, **gh)
    base, ssh = packet(
        "base",
        dict(old_indices=[0, 1, 2], profile=[], signed_order=[]),
        baseline_sha256=bsha,
        **gh,
    )
    sources, fsh = packet(
        "facs", dict(fine_currents=[[2.0]], apex_edges=[1.2, 1.3, 1.4]), solution_sha256=ssh, **gh
    )
    rule, rsh = packet("shells", dict(radii=[1.1, 1.3, 1.45], weights=[0.2, 0.2, 0.1]), **gh)
    coords, csh = packet("coords", dict(replaced=[2], change=[[0.5], [-0.5]]), **gh)
    parent, psh = packet(
        "parent",
        dict(
            span_coefficients=[[[1.0]]],
            old_physical_currents=[[[2.0], [-1.0], [0.0]]],
            fine_coefficients=[[[3.0]]],
        ),
        solution_sha256=ssh,
        sources_sha256=fsh,
        radial_sha256=rsh,
        **gh,
    )
    step, xsh = packet(
        "step",
        dict(
            span_coefficients=[[[1.0], [0.0]], [[1.5], [2.0]]],
            current_coordinates=[[2, -1], [-1, 0], [0, 1], [3, 0]],
            drives=[[1.0]],
        ),
        parent_sha256=psh,
        **gh,
    )
    circuits, _ = packet(
        "circuits",
        dict(drives=[[1.0]], fixed_drive=[2.0]),
        step_sha256=xsh,
        provenance={"coords": csh},
    )
    h = SHBasis(1, 0, mean_free=False)
    monkeypatch.setattr(panel, "SHBasis", lambda *a, **kw: h)
    monkeypatch.setattr(
        panel, "physical_current_sources", lambda *_: (None, None, None, gh["geometry_sha256"])
    )

    def current(*args):
        rates = args[-1]

        def shell(basis, r, *, component):
            assert component == "radial"
            return np.array([[0, 0], [1, -2, 3] @ rates]) / r**2

        return shell

    monkeypatch.setattr(panel, "current_spectrum", current)
    monkeypatch.setattr(
        panel,
        "closed_apex_spectrum",
        lambda geo, basis, r, edges, F, *a, **kw: (np.vstack((np.zeros(2), F[0])) / r**2, None),
    )
    out = tmp_path / "observed"
    panel.measure(base, step, parent, coords, sources, rule, circuits, (1.2, 1.4), 3, out)
    # Parent: old physical [4,-2,0] plus FAC 12. The old-current
    # change [-2,-1,4] unpacks to [0,-3,0], plus a FAC change of 6.
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_array_equal(a["indices"], np.arange(1, 7))
        np.testing.assert_array_equal(a["net_current"], np.zeros((6, 2, 1)))
        np.testing.assert_allclose(
            a["radii"][:, None] ** 2 * a["jr"][:, 0, :, 0], np.tile([20, 32], (6, 1))
        )
    with np.load(tmp_path / "observed-radial-rule.npz") as a:
        np.testing.assert_allclose(a["weights"].sum(), 0.5)
        np.testing.assert_array_equal(a["radii"][[0, -1]], [1.1, 1.45])
    assert json.loads(out.with_suffix(".json").read_text())["shell_count"] == 8


def test_panel_work_sensitivity_matches_independent_perturbed_solves(evidence_packet, tmp_path):
    """Vary work at a fixed boundary load and observing geometry."""
    from switch_panel_currents import balance

    pack = evidence_packet
    H = np.array([[4.0, 1.0], [1.0, 3.0]])
    T = np.diag([0.5, 0.3])
    D = np.array([[0.2, -0.15], [-0.15, 0.1]])
    upper = np.array([2.0, -1.0])
    C = np.array([[1.0, 0.2], [-0.3, 1.0]])
    R = np.array([[2.0, 1.0], [-1.0, 1.5]])

    def solve(t):
        G = H + t * D
        return np.column_stack(([-upper[0] / G[0, 0], 0], np.linalg.solve(G, -upper)))

    rates = solve(0)
    Y = rates.copy()
    Y[:, 1] -= Y[:, 0]
    step, sh = pack(
        "step",
        dict(
            sizes=[1, 2],
            current_coordinates=C,
            poloidal_work=H - T,
            toroidal_work=T,
            drives=[[1.0]],
        ),
        geometry_sha256="g",
    )
    ms = dict(step_sha256=sh, geometry_sha256="g")
    mix, mh = pack(
        "mixtures", dict(actual_fields=Y, fixed_drive=[1.0]), **ms, radial_sha256="r0", rule=[4]
    )
    matched, _ = pack(
        "matched",
        dict(circuit_work=np.vstack(([0.0, 0.0], R[0]))),
        **ms,
        voltage_unit=1.0,
        footprints_sha256="f",
    )
    rings, _ = pack(
        "rings",
        dict(poloidal_V=R[[1]], native_toroidal_V=np.zeros((1, 2)), apex_longitude_rad=[2.0]),
        **ms,
    )
    data = (R @ rates).T[None, :, :, None]
    limits, _ = pack("limits", dict(observed_V=data, fixed_drive=[1.0]), **ms)
    fields, pieces = [], []
    for i, work in enumerate((T, T + D)):
        stem = f"field{i}"
        ref = dict(radial_sha256=f"r{i}", shell_count=3, **ms)
        f, fh = pack(
            stem,
            dict(
                indices=[1],
                radii=[1.4],
                weights=[0.1],
                degree=[1, 208],
                jr=np.ones((1, 2, 2, 1)),
                drives=[[1.0]],
            ),
            **ref,
            native_radial_sha256="r0",
            bounds=[1.3, 1.5],
            states=["parent", "new"],
        )
        fields.append(f)
        U = np.linalg.solve(C.T, work @ Y)
        G = Y.T @ work @ Y
        w, _ = pack(
            f"work{i}",
            dict(
                indices=[1],
                work=G,
                volume_work=G,
                old_current_action=U[:1],
                fine_current_action=U[1:],
            ),
            **ref,
            rule=[4],
            total_shells=3,
            response_sha256=mh,
        )
        pieces.append([w])
        for name, lon in (("footprints", 1.0), ("other-rings", 2.0)):
            for q in (24, 32):
                flux = np.zeros((209, 2, 2, 1))
                flux[1, 0, :, 0] = 1000  # Excluded duplicate control.
                flux[1, 1, :, 0] = [lon, lon * (1 + i)]
                pack(
                    f"{stem}-{name}-q{q}",
                    dict(
                        indices=[1],
                        drives=[[1.0]],
                        ring_offsets=[0, 2],
                        longitude_rad=[0.0, lon],
                        toroidal_by_degree_V=flux,
                    ),
                    **ref,
                    footprints_sha256=["f"],
                    quadrature=q,
                    provenance={"field": fh},
                )
    out = tmp_path / "balance"
    balance(step, mix, matched, rings, limits, fields, pieces, out)
    with np.load(out.with_suffix(".npz")) as a:
        dx = (solve(1e-5) - solve(-1e-5)) / 2e-5
        np.testing.assert_allclose(a["rate_derivative"][1], dx, atol=1e-11)
        np.testing.assert_allclose(a["native_voltage_derivative_V"][1], R @ dx, atol=2e-11)
        np.testing.assert_allclose(a["tested_minus_source_work"], 0, atol=2e-16)
        np.testing.assert_array_equal(a["geographic_panel_toroidal_V"][1, 1, -1], [[1, 2], [2, 4]])


def test_panel_energy_encloses_full_solve_for_every_circuit_direction(form):
    """Compare the voltage bound with a direct positive-energy solve."""
    from switch_panel_currents import enclose_panel_rate

    rng = np.random.default_rng(423)
    A, B = rng.normal(size=(2, 8, 8))
    P = np.eye(8) + A.T @ A
    H = P + B.T @ B
    upper, trial = rng.normal(size=(2, 8))
    K = rng.normal(size=(8, 3))
    R = rng.normal(size=(9, 8))
    x, res, mid, radius, rms, site, load = enclose_panel_rate(
        P, np.sqrt(H.diagonal()), trial, H @ trial + upper, K, H @ K, R
    )
    exact = np.linalg.solve(H, -upper)
    true_v = R @ exact
    np.testing.assert_allclose(res, H @ x + upper, atol=5e-14)
    np.testing.assert_allclose(K.T @ res, 0, atol=1e-13)
    assert np.all(abs(true_v - mid) <= radius)
    assert rms[0] <= np.linalg.norm(true_v) / np.sqrt(len(R)) <= rms[1]
    # The same corrected rate serves every circuit and mixture.
    q = rng.normal(size=(50, len(R)))
    support = np.sqrt(np.einsum("ai,ij,aj->a", q, site, q) * load)
    assert np.all(abs(q @ (true_v - mid)) <= support)


def test_whole_gap_radial_work_on_known_positive_current_fields(evidence_packet, tmp_path):
    """Refine quadrature at fixed current amplitudes and load."""
    from apex_current_split import sector_radial_work
    from experiments.igrf.toroidal_energy import gap_shell_quadrature
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from shared_switch_work import common_radial_rule

    p = evidence_packet
    a, R = INNER, OUTER
    mid, knot, fine = a + (R - a) * np.array([0.5, 0.3, 0.7])
    rr, dr = gap_shell_quadrature(2, apex_edges=[mid], min_panel_order=2)
    gh = dict(geometry_sha256="g")
    nat, nh = p("native", dict(radii=rr, weights=dr), **gh)
    grid, gr = p("grid", dict(radial_edges=[a, mid, R]), **gh)
    fam, fh = p("physical", dict(apex_edges=[a, knot, R]), candidate_sha256=gr, **gh)
    sec, eh = p(
        "sector",
        dict(apex_edges=[a, fine, R]),
        candidate_sha256=gr,
        sources_sha256=fh,
        step_sha256="parent",
        **gh,
    )

    # This density is positive and has a known whole-gap integral.
    def density(r):
        return 1 + 8 * ((r - a) / (R - a)) ** 8

    M = np.array([[2.0, 0.5], [0.5, 1.0]])
    P = np.diag([1.5, 0.8])
    T = (dr @ density(rr)) * M
    H, upper = P + T, np.array([0.8, -0.4])
    step, sh = p(
        "step",
        dict(
            sizes=[1, 2],
            current_coordinates=np.eye(2),
            poloidal_work=P,
            toroidal_work=T,
            upper_work=upper[:, None],
        ),
        sources_sha256=eh,
        parent_sha256="parent",
        **gh,
    )
    rule = tmp_path / "joined"
    common_radial_rule(rule, step, nat, grid, fam, sec, panel_order=7)
    rule = rule.with_suffix(".npz")
    rh = json.loads(rule.with_suffix(".json").read_text())["sha256"]
    with np.load(rule) as g:
        r, w = g["radii"], g["weights"]
        np.testing.assert_array_equal(g["radial_edges"], [a, knot, mid, fine, R])
        np.testing.assert_allclose(w @ density(r), (R - a) * (1 + 8 / 9), rtol=1e-7)
    x0 = np.array([-upper[0] / H[0, 0], 0.0])
    x1 = np.linalg.solve(H, -upper)
    X = np.column_stack((x0, x1 - x0))
    mix, mh = p(
        "mixtures",
        dict(actual_fields=X, fixed_drive=[1.0]),
        fields=["parent", "new minus parent"],
        step_sha256=sh,
        radial_sha256=nh,
        preparation_sha256="prep",
        rule=[3],
        **gh,
    )
    circuits, _ = p(
        "circuits", dict(circuit_work=[[0, 0], [2, 1]]), step_sha256=sh, voltage_unit=1.0
    )
    rings, _ = p("rings", dict(poloidal_V=[[-1, 1]], native_toroidal_V=[[0, 0]]), step_sha256=sh)
    parts = []
    for i, ix in enumerate(np.array_split(np.arange(len(r)), 2)):
        U = (w[ix] @ density(r[ix])) * M @ X
        G = X.T @ U
        part, _ = p(
            f"shells{i}",
            dict(
                indices=ix,
                work=G,
                volume_work=G,
                perimeter_work=np.zeros((1, 2)),
                old_current_action=U[:1],
                fine_current_action=U[1:],
                physical_source_replay=np.zeros((2, 2)),
            ),
            preparation_sha256="prep",
            response_sha256=mh,
            rule=[3],
            radial_sha256=rh,
            total_shells=len(r),
        )
        parts.append(part)
    out = tmp_path / "work"
    with pytest.raises(ValueError, match="every radial shell"):
        sector_radial_work(out, step, mix, rule, circuits, rings, parts[:1])
    sector_radial_work(out, step, mix, rule, circuits, rings, parts)
    with np.load(out.with_suffix(".npz")) as g:
        dT = (w @ density(r)) * M - T
        np.testing.assert_allclose(
            g["observed_trial_action"] - g["native_toroidal_action"], dT @ X, atol=6e-15
        )
        np.testing.assert_allclose(
            g["rate_derivative"][:, 1], np.linalg.solve(H, -dT @ x1), atol=1e-15
        )
        np.testing.assert_allclose(g["new_loaded_residual"][:, 1], dT @ x1, atol=1e-15)
        np.testing.assert_allclose(g["tested_minus_source_work"], 0, atol=1e-15)
        # The measured columns span this small example, so the
        # enclosure must collapse to the exact fully re-solved RMS.
        exact = np.linalg.solve(H + dT, -upper)
        voltage = np.array([[2, 1], [-1, 1]]) @ exact
        np.testing.assert_allclose(g["ritz_rate"][:, 1], exact)
        np.testing.assert_allclose(
            g["exact_toroidal_only_rms_bounds_V"][1], np.mean(voltage**2) ** 0.5
        )


def test_radial_current_field_and_oriented_ribbons_on_a_manufactured_solution(
    evidence_packet, tmp_path
):
    """S=r³(r-a)(R-r) satisfies both normal boundary conditions."""
    from closed_ribbon_survey import poloidal_ribbon_flux, poloidal_witness_dual
    from poloidal_current_spectrum import switch_field
    from scipy.special import roots_legendre
    from scripts.tools.observe_coupled_fields import INNER as a
    from scripts.tools.observe_coupled_fields import OUTER as R

    p = evidence_packet
    ell, m = np.array([2, 1, 2]), np.array([-1, 0, 1])
    N = ell * (ell + 1)
    amps = np.array([[2.0, 1], [-3, 0.5], [0.25, -2]])
    mid = a + 0.4 * (R - a)
    edges, off = [a, mid, R], np.array([0, 6, 14])
    rr = []
    J = []
    for lo, hi, q in zip(edges[:-1], edges[1:], np.diff(off), strict=True):
        r = hi - (hi - lo) * ((roots_legendre(q)[0] + 1) / 2) ** 2
        # Differentiate S analytically: -S'' + N S/r² = -r j_DF.
        j = (N - 20) * r[:, None] ** 2 + (12 - N) * (a + R) * r[:, None] + (N - 6) * a * R
        rr.extend(r)
        J.append(j[..., None] * amps)
    gh = dict(geometry_sha256="g", solution_sha256="s")
    grid, grid_hash = p(
        "original-grid", dict(source_radii=rr, offsets=off, radial_edges=edges), **gh
    )
    fac, fh = p("facs", dict(fine_currents=np.ones((2, 3, 1)), apex_edges=edges), **gh)
    mix, mh = p("mix", {}, step_sha256="step", fields=["one", "two"], sources_sha256=fh, **gh)
    parts = [
        p(
            f"source-{i}",
            dict(indices=np.arange(lo, hi), radii=rr[lo:hi], degree=ell, order=m, df=j),
            radial_sha256=grid_hash,
            mixtures_sha256=mh,
            sources_sha256=fh,
            source_refinement=1.5,
            **gh,
        )[0]
        for i, (lo, hi, j) in enumerate(zip(off[:-1], off[1:], J, strict=True))
    ]
    field = tmp_path / "field"
    with pytest.raises(ValueError, match="every source shell"):
        switch_field(field, grid, fac, mix, [parts[0], parts[0]])
    native_part, _ = p(
        "native-angular-source",
        dict(
            indices=np.arange(off[0], off[1]),
            radii=rr[off[0] : off[1]],
            degree=ell,
            order=m,
            df=J[0],
        ),
        radial_sha256=grid_hash,
        mixtures_sha256=mh,
        sources_sha256=fh,
        **gh,
    )
    with pytest.raises(ValueError, match="single angular source rule"):
        switch_field(field, grid, fac, mix, [native_part, *parts[1:]])
    switch_field(field, grid, fac, mix, parts[::-1])
    field = field.with_suffix(".npz")
    meta = json.loads(field.with_suffix(".json").read_text())
    assert meta["source_refinement"] == 1.5 and meta["source_quadrature"] == [15, 576]
    with np.load(field) as f:
        np.testing.assert_allclose(f["source_work"], f["volume_work"], atol=2e-11)
    # Include both boundaries, a panel join, distinct interior points,
    # repeated radii, and a ribbon whose two legs are interchanged.
    r = np.array([a, mid, (mid + R) / 2, R, mid, (a + mid) / 2])
    moments = np.random.default_rng(14).normal(size=(len(r), len(ell)))
    bank, _ = p(
        "perimeters",
        dict(
            radius=r,
            moments=moments,
            offsets=[0, 3, 6],
            pair_indices=[[0, 1], [1, 0]],
            degree=ell,
            order=m,
            apex_longitude_rad=[0, 1],
        ),
        footprints_sha256="two",
        voltage_unit=2.5,
        **gh,
    )
    Br = (r * (r - a) * (R - r))[:, None, None] * (N[:, None] * amps)
    w = np.einsum("rm,rmf->rf", moments, Br)
    voltage = 2.5 * (w[:3].sum(axis=0) - w[3:].sum(axis=0))
    out = tmp_path / "circuits"
    with pytest.raises(ValueError, match="every poloidal source interval"):
        poloidal_ribbon_flux(out, grid, mix, [bank], parts[:1])
    poloidal_ribbon_flux(out, grid, mix, [bank], parts[::-1])
    with np.load(out.with_suffix(".npz")) as f:
        np.testing.assert_allclose(f["poloidal_V"], [voltage, -voltage], atol=2e-13)
        for i, degree in enumerate(f["degree"]):
            take = ell == degree
            trace = np.einsum("rm,rmf->rf", moments[:, take], Br[:, take])
            v = 2.5 * (trace[:3].sum(0) - trace[3:].sum(0))
            np.testing.assert_allclose(f["poloidal_V_by_degree"][i], [v, -v], atol=2e-13)
        by_region = f["poloidal_V_by_source_region_and_degree"]
        np.testing.assert_allclose(by_region.sum(0), f["poloidal_V_by_degree"], atol=2e-13)
    # Linearity holds separately for each source interval, even when
    # the field is observed outside that interval.
    for i, bounds in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        part_out = tmp_path / f"source-panel-{i}"
        poloidal_ribbon_flux(part_out, grid, mix, [bank], [parts[i]], bounds=bounds)
        with np.load(part_out.with_suffix(".npz")) as one:
            np.testing.assert_allclose(by_region[i], one["poloidal_V_by_degree"], atol=2e-13)
    # The first circuit in this bank is the control; the retained one
    # reverses both legs. Test the reciprocal row against analytic Br.
    weights = np.array([[1.4, -0.7]])
    witness, _ = p(
        "weights",
        dict(circuit_weights=weights),
        step_sha256="step",
        footprints_sha256=["two"],
        voltage_unit=2.5,
        **gh,
    )
    adjoint = tmp_path / "poloidal-dual"
    poloidal_witness_dual(adjoint, field, witness, [bank])
    with np.load(adjoint.with_suffix(".npz")) as f:
        actual = np.einsum("rmw,rmf->wf", f["perimeter_dual_V"], np.concatenate(J))
        np.testing.assert_allclose(actual, -weights.T * voltage, atol=3e-13)
    local = np.zeros((2, 2))
    for i in range(2):
        piece = tmp_path / f"perimeter-panel-{i}"
        poloidal_ribbon_flux(piece, grid, mix, [bank], parts, bounds=edges[i : i + 2])
        assert not json.loads(piece.with_suffix(".json").read_text())["full_radial_support"]
        with np.load(piece.with_suffix(".npz")) as v:
            local += v["poloidal_V"]
    np.testing.assert_allclose(local, [voltage, -voltage], atol=2e-13)


def test_regional_poloidal_field_difference_retains_its_global_energy(evidence_packet, tmp_path):
    """Scaling a source in one interval scales its field everywhere."""
    from poloidal_current_spectrum import region_order_work
    from scipy.special import roots_legendre
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    p = evidence_packet
    gh = dict(geometry_sha256="g", solution_sha256="s")
    edges = np.array([INNER, INNER + 0.09, OUTER])
    grid, grid_hash = p("green", dict(source_radii=[], offsets=[0], radial_edges=edges), **gh)
    mix, mh = p(
        "mixtures",
        {},
        step_sha256="step",
        radial_sha256="native",
        fields=["parent", "new minus parent"],
        **gh,
    )
    levels = []
    for n, amplitude in ((3, 1.1), (5, 1.0)):
        t = (1 + roots_legendre(n)[0]) / 2
        rr = edges[1:, None] - np.diff(edges)[:, None] * t**2
        rule, rh = p(
            f"rule-{n}",
            dict(radii=rr.ravel(), offsets=[0, n, 2 * n], radial_edges=edges),
            step_sha256="step",
            native_sha256="native",
            provenance={"green": grid_hash},
            **gh,
        )
        J = amplitude * np.ones((n, 2, 1)) * np.array([0.7, 0.3])
        src, _ = p(
            f"source-{n}",
            dict(indices=np.arange(n), radii=rr[0], degree=[1, 2], order=[0, -1], df=J),
            mixtures_sha256=mh,
            radial_sha256=rh,
        )
        levels.append((rule, src))
    out = tmp_path / "work"
    region_order_work(out, grid, mix, edges[:2], levels)
    with np.load(out.with_suffix(".npz")) as f:
        P, V = (f[key].sum(axis=0) for key in ("source_work", "volume_work"))
        np.testing.assert_allclose(P / P[0, 0], [[1, 0.1], [0.1, 0.01]], atol=2e-15)
        np.testing.assert_allclose(P, V, rtol=3e-13)


def test_local_refinement_retains_magnetic_work_with_unmodified_sources(evidence_packet, tmp_path):
    """Changing one source also changes its work with the rest."""
    from closed_ribbon_survey import poloidal_region_balance

    p = evidence_packet
    # Two current-rate components, three spatial field components.
    outside = np.array([[1.0, 0.0], [2.0, -1.0], [3.0, 2.0]])
    coarse = np.array([[0.0, 2.0], [-1.0, 1.0], [2.0, -2.0]])
    fine = np.array([[1.0, 3.0], [2.0, -1.0], [2.0, 0.0]])
    edges, bounds = [1.0, 1.1, 2.0], [1.0, 1.1]
    source = dict(mixtures_sha256="m", step_sha256="s")
    rule, rh = p(
        "mixed-rule",
        {},
        original_rule_sha256="old",
        refined_rule_sha256="fine",
        source_radius_bounds=bounds,
    )
    fields = []
    for i, (B, order, h) in enumerate(((outside + coarse, 3, "old"), (outside + fine, 6, rh))):
        G = (B.T @ B)[None]
        fields.append(
            p(
                f"field-{i}",
                dict(
                    source_work=G, volume_work=G, offsets=[0, order, order + 4], radial_edges=edges
                ),
                radial_sha256=h,
                fields=["parent", "new minus parent"],
                **source,
            )[0]
        )
    dist = (coarse - fine).sum(axis=1)
    L = np.column_stack((fine.sum(axis=1), dist))
    G = (L.T @ L)[None]
    work = p(
        "region",
        dict(orders=[[3], [6]], source_work=G, volume_work=G, source_bounds=bounds),
        provenance={"original": "old", "reference": "fine"},
        **source,
    )[0]
    V = np.array([[0.5, 0.0, -1.0], [2.0, 1.0, -1.0], [1.0, -2.0, 1.0]])
    paths = []
    for i, (B, h) in enumerate(
        ((outside + coarse, "old"), (outside + fine, rh), (coarse, "old"), (fine, "fine"))
    ):
        paths.append(
            p(
                f"voltages-{i}",
                dict(poloidal_V=V @ B, footprint_offsets=[0, 3]),
                full_radial_support=i < 2,
                radial_sha256=h,
                footprints_sha256=["same circuits"],
                source_radius_bounds=edges[::2] if i < 2 else bounds,
                **source,
            )[0]
        )
    out = tmp_path / "balance"
    with pytest.raises(AssertionError):
        poloidal_region_balance(out, *fields, rule, work, [*paths[:2], *paths[:1:-1]])
    poloidal_region_balance(out, *fields, rule, work, paths)
    with np.load(out.with_suffix(".npz")) as f:
        np.testing.assert_allclose(
            f["cross_work_with_other_regions"], -2 * outside.sum(axis=1) @ dist
        )
        np.testing.assert_allclose(f["difference_field_work"], dist @ dist)
        np.testing.assert_allclose(f["solved_rate_voltage_change_V"][:, 1], -V[1:] @ dist)
        np.testing.assert_array_equal(f["voltage_additivity_defect_V"], 0.0)


def test_replayed_poloidal_work_preserves_signed_current_and_sheet_tests(
    evidence_packet, tmp_path
):
    """Known vector fields retain mutual work under signed tests."""
    from apex_current_split import sector_poloidal_work
    from current_krylov import physical_directions

    p = evidence_packet
    rng = np.random.default_rng(19)
    c = dict(change=np.array([[1.0], [-1.0]]), replaced=np.array([2]))
    coords, ch = p("coords", c)
    low = rng.normal(size=(3, 3, 2))
    edges = np.arange(4)
    fac, fh = p("facs", dict(fine_currents=low, apex_edges=edges))
    C = rng.normal(size=(5, 3))
    X = rng.normal(size=(3, 2))
    # The dot product of two known field components gives the work.
    old_field = rng.normal(size=(2, 3))
    band_field = rng.normal(size=(2, 3, 3))
    fine_field = np.einsum("kim,imf->kf", band_field, low)
    F = old_field @ physical_directions(C[:3], c) + fine_field @ C[3:]
    sol, sh = p("step", dict(current_coordinates=C, poloidal_work=F.T @ F))
    actual = F @ X
    mix, mh = p(
        "mix",
        dict(
            actual_fields=X,
            old_physical_currents=physical_directions(C[:3] @ X, c),
            fine_coefficients=C[3:] @ X,
        ),
        step_sha256=sh,
        sources_sha256=fh,
        provenance={"coordinates": ch},
        geometry_sha256="g",
        fields=["one", "two"],
    )
    U = actual.T @ actual
    field, gh = p(
        "field",
        dict(
            offsets=[0, 1, 2],
            current_order=1,
            apex_edges=edges,
            source_work=U[None],
            volume_work=U[None],
        ),
        step_sha256=sh,
        mixtures_sha256=mh,
        sources_sha256=fh,
        radial_sha256="r",
    )
    raw = np.column_stack((rng.normal(size=(2, 2)), actual.T @ band_field.reshape(2, -1)))
    parts = [
        p(
            f"work-{i}",
            dict(indices=[i], original_work=w * (actual.T @ old_field), periodic_work=w * raw),
            field_sha256=gh,
            subdomains=2,
        )[0]
        for i, w in enumerate([0.25, 0.75])
    ]
    out = tmp_path / "work"
    with pytest.raises(ValueError, match="every poloidal source interval"):
        sector_poloidal_work(out, sol, mix, coords, fac, field, [parts[1], parts[1]])
    sector_poloidal_work(out, sol, mix, coords, fac, field, parts[::-1])
    with np.load(out.with_suffix(".npz")) as w:
        np.testing.assert_allclose(w["observed_trial_action"], F.T @ actual)
        np.testing.assert_allclose(w["observed_trial_action"], w["native_poloidal_action"])
        np.testing.assert_allclose(w["tested_minus_source_work"], 0, atol=2e-13)
        np.testing.assert_allclose(w["raw_test_minus_source_work"], 0, atol=2e-13)
    # Unrelated voltage tests must go through the same signed physical
    # currents without entering the energy or the equations.
    obs = np.array([[0.4, 1.1], [-0.7, 2.0], [0.1, -0.2]])
    dual, dh = p("duals", {}, field_sha256=gh, witness_sha256="w")
    rawobs = np.column_stack((np.zeros((len(obs), 2)), obs @ band_field.reshape(2, -1)))
    packet, _ = p(
        "work-with-voltages",
        dict(
            indices=[0, 1],
            original_work=actual.T @ old_field,
            periodic_work=raw,
            perimeter_original_V=obs @ old_field,
            perimeter_periodic_V=rawobs,
        ),
        field_sha256=gh,
        subdomains=2,
        perimeter_dual_sha256=dh,
    )
    observed = tmp_path / "observed"
    sector_poloidal_work(observed, sol, mix, coords, fac, field, [packet], perimeter_dual=dual)
    with np.load(observed.with_suffix(".npz")) as w:
        np.testing.assert_allclose(w["observed_trial_action"], F.T @ actual)
        np.testing.assert_allclose(w["witness_poloidal_V"], obs @ F)
        physical = np.column_stack((old_field @ physical_directions(np.eye(3), c), fine_field))
        np.testing.assert_allclose(w["natural_witness_poloidal_V"], obs @ physical)
    # A new current need not belong to the original trial space.
    rates = rng.normal(size=(len(C), 2))
    new = physical @ rates
    mixed, mixed_hash = p(
        "unrestricted",
        dict(
            natural_field_rates=rates,
            old_physical_currents=physical_directions(rates[:3], c),
            fine_coefficients=rates[3:],
        ),
        step_sha256=sh,
        sources_sha256=fh,
        provenance={"coordinates": ch},
        geometry_sha256="g",
        fields=["one", "two"],
    )
    with np.load(field) as f:
        arrays = dict(f)
    arrays.update(source_work=(new.T @ new)[None], volume_work=(new.T @ new)[None])
    source, source_hash = p(
        "new-field",
        arrays,
        step_sha256=sh,
        mixtures_sha256=mixed_hash,
        sources_sha256=fh,
        radial_sha256="r",
    )
    part, _ = p(
        "new-rows",
        dict(
            indices=[0, 1],
            original_work=new.T @ old_field,
            periodic_work=np.column_stack((np.zeros((2, 2)), new.T @ band_field.reshape(2, -1))),
        ),
        field_sha256=source_hash,
        subdomains=2,
    )
    out = tmp_path / "unrestricted-work"
    sector_poloidal_work(out, sol, mixed, coords, fac, source, [part])
    with np.load(out.with_suffix(".npz")) as w:
        np.testing.assert_allclose(w["observed_natural_action"], physical.T @ new)
        np.testing.assert_allclose(w["tested_minus_source_work"], 0, atol=2e-13)
        assert "native_poloidal_action" not in w


def test_joint_radial_control_separates_work_and_observation_changes(evidence_packet, tmp_path):
    """Distinguish known P and T changes in a coupled re-solve."""
    from apex_current_split import sector_radial_balance

    p = evidence_packet
    P, T = np.diag([2.0, 1]), np.array([[1.0, -0.4], [-0.4, 2]])
    P0 = P + np.array([[0.1, 0.03], [0.03, 0]])
    P1 = P0 + np.array([[0.3, -0.1], [-0.1, 0.2]])
    T1 = T + np.array([[0, 0.2], [0.2, -0.08]])
    u = np.array([1.0, 0.4])
    step, sh = p(
        "step", dict(sizes=[1, 2], poloidal_work=P, toroidal_work=T, upper_work=u[:, None])
    )
    x0 = np.array([-u[0] / (P + T)[0, 0], 0])
    x1 = np.linalg.solve(P + T, -u)
    X = np.column_stack((x0, x1 - x0))
    mix, mh = p(
        "mix",
        dict(fixed_drive=[1.0], actual_fields=X),
        fields=["parent", "change"],
        step_sha256=sh,
        geometry_sha256="g",
    )
    common = dict(mixtures_sha256=mh, step_sha256=sh)
    w = [
        p(f"work-{i}", dict(observed_trial_action=A @ X), radial_sha256=r, **common)[0]
        for i, (A, r) in enumerate(((T1, "refined"), (P0, "native"), (P1, "refined")))
    ]
    Rp = np.array([[0.4, -1.0], [0.3, 0.8]])
    Rt = np.array([[-0.2, 0.4], [0.4, -0.5]])
    matched = (Rp[0] @ np.column_stack((x0, x1)))[:, None, None]
    circ, _ = p(
        "matched",
        dict(
            poloidal_V=np.concatenate((0 * matched, matched), axis=1),
            circuit_work=np.vstack(([0, 0], (Rp + Rt)[0])),
            fixed_drive=[1.0],
        ),
        footprints_sha256="one",
        voltage_unit=1.0,
        step_sha256=sh,
    )
    rings, _ = p(
        "ring",
        dict(poloidal_V=Rp[1:], native_toroidal_V=Rt[1:], fixed_drive=[1.0]),
        provenance={"ring": "two"},
        step_sha256=sh,
    )
    flux = []
    for name, scale in [("native", 1.0), ("refined", 1.5)]:
        rows = np.zeros((4, 2))
        rows[[1, 3]] = scale * Rp @ X
        flux.append(
            p(
                name,
                dict(
                    poloidal_V=rows,
                    footprint_offsets=[0, 2, 4],
                    source_regions=[[1, 2]],
                    poloidal_V_by_source_region=rows[None],
                ),
                footprints_sha256=["one", "two"],
                full_radial_support=True,
                radial_sha256=name,
                **common,
            )[0]
        )
    out = tmp_path / "comparison"
    sector_radial_balance(out, step, mix, *w, circ, rings, *flux)
    with np.load(out.with_suffix(".npz")) as b:
        exact = np.linalg.solve(P1 + T1, -u)
        np.testing.assert_allclose(
            b["work_changes"], np.stack((P0 - P, P1 - P0, T1 - T)) @ X, atol=1e-16
        )
        np.testing.assert_allclose(b["ritz_rate"][:, 1], exact)
        np.testing.assert_allclose(b["ritz_loaded_residual"][:, 1], 0, atol=5e-16)
        np.testing.assert_allclose(b["original_poloidal_V"], b["native_poloidal_replay_V"])
        np.testing.assert_allclose(
            b["ritz_voltage_common_P_native_T_V"][:, 1], (1.5 * Rp + Rt) @ exact
        )
    local, lh = p("mixed-rule", {}, original_rule_sha256="refined")
    mixed, _ = p("mixed-work", dict(observed_trial_action=P1 @ X), radial_sha256=lh, **common)
    with np.load(flux[1]) as f:
        measured, _ = p(
            "mixed-voltage",
            dict(f),
            footprints_sha256=["one", "two"],
            full_radial_support=True,
            radial_sha256=lh,
            **common,
        )
    th = json.loads(w[0].with_suffix(".json").read_text())["sha256"]
    traced, _ = p(
        "T-voltage",
        dict(native_toroidal_V=Rt @ X, common_toroidal_V=0.65 * Rt @ X),
        footprints_sha256=["one", "two"],
        provenance={"T": th},
        step_sha256=sh,
    )
    out = tmp_path / "both-fields"
    sector_radial_balance(
        out,
        step,
        mix,
        w[0],
        w[1],
        mixed,
        circ,
        rings,
        flux[0],
        measured,
        poloidal_rule=local,
        toroidal_trace=traced,
    )
    with np.load(out.with_suffix(".npz")) as b:
        R1 = 1.5 * Rp + 0.65 * Rt
        np.testing.assert_allclose(b["fixed_rate_V"], R1 @ np.cumsum(X, axis=1))
        np.testing.assert_allclose(b["ritz_remeasured_V"][:, 1], R1 @ exact)
        np.testing.assert_allclose(b["ritz_poloidal_V"][:, 1], 1.5 * Rp @ exact)
        np.testing.assert_allclose(b["ritz_toroidal_V"][:, 1], 0.65 * Rt @ exact)
        np.testing.assert_array_equal(b["held_out_bank_sizes"], [1, 1])


def test_finite_toroidal_correction_predicts_unfitted_ribbons(evidence_packet, tmp_path):
    """Compare the subspace solution and enclosure to a dense solve."""
    from apex_current_split import sector_toroidal_correction
    from ribbon_source_observer import witness_current_bound, witness_footprints

    p = evidence_packet
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(2, 5, 5))
    P, T = np.eye(5) + a.T @ a, np.eye(5)
    T1 = T + b.T @ b
    u = rng.normal(size=5)
    H = P + T
    X = np.zeros((5, 4))
    for j, n in enumerate((3, 5)):
        Hn = H[:n, :n]
        x = np.linalg.solve(Hn, -u[:n])
        X[:n, j] = x
        X[:n, 2 + j] = np.linalg.solve(Hn, -(T1 - T)[:n, :n] @ x)
    X[:, 1] -= X[:, 0]
    step, sh = p(
        "step",
        dict(
            sizes=[3, 5],
            current_coordinates=np.eye(5),
            poloidal_work=P,
            toroidal_work=T,
            upper_work=u[:, None],
        ),
    )
    mix, mh = p(
        "rates",
        dict(
            actual_fields=X,
            old_physical_currents=X[:3],
            fine_coefficients=X[3:],
            fixed_drive=[1.0],
        ),
        step_sha256=sh,
        preparation_sha256="prep",
        geometry_sha256="g",
        sources_sha256="facs",
        rule=[7],
        fields=["parent", "new minus parent", "parent sensitivity", "new sensitivity"],
    )
    rf = dict(step_sha256=sh, rule=[7], radial_sha256="new")
    first, _ = p(
        "first", dict(observed_trial_action=T1 @ X[:, :2], rate_derivative=X[:, 2:]), **rf
    )
    Pobs, Tobs, Tobs1 = rng.normal(size=(3, 2, 5))
    # One held-out site in the matched set, one in an independent bank.
    banks = [
        p(
            f"paths-{j}",
            dict(endpoints=np.full((2, 2, 4), float(j))),
            solution_sha256="s",
            geometry_sha256="g",
            voltage_unit=1.0,
        )
        for j in range(2)
    ]
    hashes = [h for _, h in banks]
    native, nh = p(
        "native-traces",
        dict(
            original_V=np.vstack((np.zeros(3), Tobs[0, :3])),
            fine_V=np.vstack((np.zeros(2), Tobs[0, 3:])),
        ),
        footprints_sha256=hashes[0],
    )
    matched, _ = p(
        "matched",
        dict(fixed_drive=[1.0], circuit_work=np.vstack((np.zeros(5), (Pobs + Tobs)[0]))),
        step_sha256=sh,
        footprints_sha256=hashes[0],
        provenance={"native": nh},
        voltage_unit=1.0,
    )
    ring, _ = p(
        "ring",
        dict(poloidal_V=Pobs[1:], native_toroidal_V=Tobs[1:], fixed_drive=[1.0]),
        step_sha256=sh,
        provenance={"other": hashes[1]},
    )
    parts = []
    for j, Tb in enumerate((T, b.T @ b)):
        part, _ = p(
            f"shell-{j}",
            dict(
                indices=[j],
                work=X.T @ Tb @ X,
                volume_work=X.T @ Tb @ X,
                perimeter_work=(Tobs1 @ X) / 2,
                old_current_action=(Tb @ X)[:3],
                fine_current_action=(Tb @ X)[3:],
                physical_source_replay=np.zeros((4, 4)),
            ),
            preparation_sha256="prep",
            response_sha256=mh,
            total_shells=2,
            footprints_sha256=hashes,
            perimeter_quadrature=12,
            voltage_unit=1.0,
            **rf,
        )
        parts.append(part)
    out = tmp_path / "result"
    sector_toroidal_correction(out, step, mix, first, matched, ring, native, parts)
    with np.load(out.with_suffix(".npz")) as r:
        np.testing.assert_allclose(r["measured_ritz_V"], (Pobs + Tobs1) @ r["ritz_rate"])
        np.testing.assert_allclose(r["initial_action_replay"], 0, atol=1e-14)
        floor = r["shell_toroidal_work_floor"]
        assert np.linalg.eigvalsh(T1 - floor)[0] > -2e-12
        np.testing.assert_allclose(floor @ X, T1 @ X, atol=2e-12)
        for i, (n, cols) in enumerate(((3, [0, 2]), (5, [0, 1, 2, 3]))):
            K = X[:n, cols]
            A = (P + T1)[:n, :n]
            physical = K @ np.linalg.solve(K.T @ A @ K, -K.T @ u[:n])
            np.testing.assert_allclose(r["ritz_rate"][:n, i], physical)
            exact = np.linalg.solve(A, -u[:n])
            voltage = (Pobs + Tobs)[:, :n] @ exact
            lo, hi = r["native_rms_bounds_V"][i]
            assert lo <= np.mean(voltage**2) ** 0.5 <= hi
            q, centre, shape = (
                r[key][i]
                for key in ("shell_witness", "shell_voltage_centre_V", "shell_voltage_shape_V2")
            )
            np.testing.assert_allclose(q @ q, 1)
            assert abs(q @ (voltage - centre)) <= np.sqrt(q @ shape @ q) + 2e-12
            lower, upper = r["shell_rms_bounds_V"][i]
            assert lower - 2e-12 <= np.mean(voltage**2) ** 0.5 <= upper + 2e-12
            assert lower >= lo - 2e-12 and upper <= hi + 2e-12

    enclosure = out.with_suffix(".npz")
    foot = tmp_path / "weights"
    witness_footprints(foot, enclosure, [path for path, _ in banks])
    foot = foot.with_suffix(".npz")
    with np.load(foot) as f:
        W = f["circuit_weights"]
    eh = json.loads(enclosure.with_suffix(".json").read_text())["sha256"]
    fh = json.loads(foot.with_suffix(".json").read_text())["sha256"]
    co, ch = p("coordinates", dict(replaced=[2], change=[[0.0], [0.0], [1.0]]))
    exact_T = W.T @ Tobs1
    raw = exact_T[:, :3].copy()
    raw[:, -1] += 100  # raw rows cannot substitute for a compensated test
    pieces = [
        p(
            f"adjoint-{j}",
            dict(
                indices=[j],
                original_V=raw / 2,
                compensated_V=exact_T[:, 2:3] / 2,
                fine_V=exact_T[:, 3:] / 2,
                replaced=[2],
            ),
            count=2,
            footprints_sha256=fh,
            enclosure_sha256=eh,
            coordinates_sha256=ch,
            sources_sha256="facs",
            rule=[7],
            radial_sha256="new",
            perimeter_quadrature=12,
        )[0]
        for j in range(2)
    ]
    args = (tmp_path / "new-bound", step, mix, enclosure, foot, matched, ring, native, co)
    with pytest.raises(ValueError, match="every shell"):
        witness_current_bound(*args, pieces[:1])
    changed_P = 0.4 * Pobs
    pm = dict(radial_sha256="hybrid", mixtures_sha256="base", step_sha256=sh)
    observed, _ = p("P-witness", dict(witness_poloidal_V=W.T @ changed_P), witness_sha256=fh, **pm)
    held = np.zeros((4, 2))
    held[[1, 3]] = changed_P @ X[:, :2]
    traced, _ = p(
        "P-voltage",
        dict(poloidal_V=held, footprint_offsets=[0, 2, 4]),
        footprints_sha256=hashes,
        full_radial_support=True,
        **pm,
    )
    witness_current_bound(*args, pieces, poloidal=(observed, traced))
    with np.load(args[0].with_suffix(".npz")) as f:
        np.testing.assert_allclose(f["natural_witness_toroidal_V"], exact_T)
        np.testing.assert_allclose(f["direct_reciprocal_error_V"], 0, atol=1e-14)
        np.testing.assert_allclose(f["poloidal_direct_reciprocal_error_V"], 0, atol=1e-14)
        for j, observer in enumerate((Pobs + Tobs, Pobs + Tobs1, changed_P + Tobs1)):
            np.testing.assert_allclose(f["witness_observer_V"][j], W.T @ observer)
            for i, n in enumerate((3, 5)):
                exact = np.linalg.solve((P + T1)[:n, :n], -u[:n])
                volts = observer[:, :n] @ exact
                assert f["rms_lower_bound_V"][j, i] <= np.mean(volts**2) ** 0.5 + 2e-12
                lo, hi = f["signed_witness_interval_V"][j, i].T
                assert np.all((lo - 2e-12 <= W.T @ volts) & (W.T @ volts <= hi + 2e-12))


def test_radial_field_work_converges_at_fixed_manufactured_current():
    """Dirichlet s=r^(l+1)(r-a)(b-r) gives j_DF=(s''-l(l+1)s/r²)/r."""
    from common_poloidal_field import INNER, OUTER
    from periodic_radial_reconstruction import spline_poloidal_work
    from scipy.special import roots_legendre

    a, b = INNER, OUTER
    edges = np.array([a, (a + b) / 2, b])
    orders = [6, 9]
    rr = np.concatenate(
        [
            hi - (hi - lo) * ((1 + roots_legendre(q)[0]) / 2) ** 2
            for lo, hi, q in zip(edges[:-1], edges[1:], orders, strict=True)
        ]
    )
    ell = np.array([1, 2])
    mixing = np.array([[1.0, -2.0], [0.5, 1.0]])

    def current(r):
        r = r[:, None]
        return -(4 * ell + 6) * r**ell + (a + b) * (2 * ell + 2) * r ** (ell - 1)

    # Independent analytic field, not a solved field or measured work.
    z, w = roots_legendre(12)
    r = (a + b + (b - a) * z) / 2
    s = r[:, None] ** (ell + 1) * ((r - a) * (b - r))[:, None]
    exact = -(4 * np.pi * ell * (ell + 1) / (2 * ell + 1)) * (
        (w * r * (b - a) / 2) @ (s * current(r))
    )
    grams = []
    for panels in (2, 4, 8, 16):
        work = spline_poloidal_work(
            ell, rr, edges, [0, 6, 15], current(rr)[:, :, None] * mixing, panels
        )
        grams.append(work.sum(0))
    # Refinement must gain positive magnetic work for every mixture.
    exact_gram = mixing.T @ (exact[:, None] * mixing)
    assert np.min(np.linalg.eigvalsh(np.diff([*grams, exact_gram], axis=0))) > 0
    np.testing.assert_allclose(grams[-1], exact_gram, rtol=5e-8)


def test_angular_switch_resolves_and_observes_the_same_degrees(evidence_packet, tmp_path):
    """Use distinct angular modes and nonorthogonal site sums."""
    from common_poloidal_field import INNER, OUTER
    from current_krylov import switch_radial_work
    from scipy.special import roots_legendre

    p = evidence_packet
    rng = np.random.default_rng(842)
    native, nh = p("native", {}, rule=[2, 3], geometry_sha256="g")
    prior, ph = p(
        "prior",
        dict(factor=np.eye(6), scale=np.ones(6), toroidal_work=np.eye(6) / 2),
        provenance={"native": nh},
    )
    F = rng.normal(size=(9, 5))
    F[6:, 3:] = F[6:, :2] @ rng.normal(size=(2, 2))
    u = rng.normal(size=5)
    mix, mh = p(
        "mixtures",
        dict(natural_field_rates=F, applied_work=u),
        sources_sha256="j",
        fields=list("abcde"),
        provenance={"prior": ph},
    )
    rr = OUTER - (OUTER - INNER) * ((1 + roots_legendre(6)[0]) / 2) ** 2
    degree, order = np.array([2, 1, 2]), np.array([0, 0, 1])
    J = rng.normal(size=(len(rr), len(degree), 5))
    source, _ = p(
        "source",
        dict(indices=np.arange(len(rr)), radii=rr, degree=degree, order=order, df=J),
        sources_sha256="j",
        radial_sha256="r",
        mixtures_sha256=mh,
    )
    A = rng.normal(size=(2, 5, 5))
    P = A.swapaxes(1, 2) @ A
    field, fh = p(
        "field",
        dict(
            source_radii=rr,
            radial_edges=[INNER, OUTER],
            offsets=[0, len(rr)],
            source_work=P,
            degree=degree,
            order=order,
        ),
        radial_sha256="r",
        geometry_sha256="g",
        mixtures_sha256=mh,
    )
    W = rng.normal(size=(6, 2))
    D = rng.normal(size=(len(rr), len(degree), 2))
    partial = [
        np.einsum("rmw,rmf->wf", D[:, degree <= lmax], J[:, degree <= lmax]) for lmax in (1, 2)
    ]
    Vp = W @ np.linalg.solve(W.T @ W, partial[-1])
    Vt = rng.normal(size=(6, 5))
    T = np.eye(5)
    x = np.linalg.solve(T + P.sum(0), -u)
    solved, _ = p(
        "solved",
        dict(
            toroidal_work=T,
            poloidal_work=P.sum(0),
            basis_toroidal_V=Vt,
            basis_poloidal_V=Vp,
            coefficients=x[:, None],
        ),
        footprints_sha256=["sites"],
        mixtures_sha256=mh,
        provenance={"field": fh},
    )
    weights, wh = p("weights", dict(circuit_weights=W), footprints_sha256=["sites"])
    dual, _ = p("dual", dict(perimeter_dual_V=D), radial_sha256="r", witness_sha256=wh)
    out = tmp_path / "radial-and-angular"
    switch_radial_work(
        out,
        mix,
        prior,
        native,
        field,
        solved,
        [source],
        refinements=[1, 2],
        signed_circuits=(dual, weights),
    )
    triangle = np.linalg.qr(W, mode="reduced")[1]
    with np.load(out.with_suffix(".npz")) as z:
        for i, work in enumerate([*z["spline_work_by_degree"], P]):
            for j in (0, 1):
                exact = np.linalg.solve(T + work[: j + 1].sum(0), -u)
                np.testing.assert_allclose(z["angular_coefficients"][i, j], exact)
                np.testing.assert_allclose(z["fixed_observer_angular_V"][i, j], (Vp + Vt) @ exact)
                observed = np.linalg.solve(triangle.T, (partial[j] + W.T @ Vt) @ exact)
                np.testing.assert_allclose(z["matched_angular_witness_V"][i, j], observed)


def test_frozen_footprint_balance_preserves_signed_fields(evidence_packet, tmp_path):
    """Sum signed components before measuring an RMS."""
    from footprint_field_resolution import refined_switch_balance

    p = evidence_packet
    levels = np.array([[24, 80], [48, 80], [48, 112]])
    field, fh = p("field", dict(radial_edges=[1.0, 1.2, 1.5]))
    rule, rh = p("shell-rule", dict(radial_edges=[1.0, 1.2, 1.5], offsets=[0, 1, 2]))
    A = np.zeros((2, 225, 3, 2))
    A[:, 161:, -1] = 1
    projected, ph = p(
        "projected",
        dict(levels=levels, meridional_facs=A, longitude_return=A[0, 1:]),
        footprints_sha256="f",
        field_sha256=fh,
    )
    physical = np.array([[5.0, -5.0], [2.0, -2.2]])
    T = np.array([[3.0]])
    solved, sh = p(
        "solved",
        dict(coefficients=[[1.0]], toroidal_work=T, toroidal_V=physical[:, 1, None]),
        footprints_sha256=["f"],
    )
    error = np.array([[[1, -2], [0, 1]], [[1, -0.5], [2, 1]], [[0.2, -0.1], [0.3, -0.2]]])
    smooth = physical - error
    eq, _ = p(
        "equations",
        dict(
            matched_physical_V=physical[:, None],
            projected_closed_test_V=smooth[:1, :, None],
            closed_test_levels=levels[:1],
        ),
        solved_sha256=sh,
    )
    parts = [[], []]
    for j, name in enumerate(("poloidal", "toroidal")):
        for i in range(2):
            arrays = dict(indices=[i], projected_V=smooth[None, :, :, j] * (i + 1) / 3)
            if j:
                arrays.update(
                    physical_V=physical[:, 1] * (i + 1) / 3,
                    work=T * (i + 1) / 3,
                    volume_work=T * (i + 1) / 3,
                )
            parts[j].append(
                p(
                    f"{name}-{i}",
                    arrays,
                    component=name,
                    projected_sha256=ph,
                    solved_sha256=sh,
                    panel_count=2,
                    radial_sha256=rh,
                )[0]
            )
    out = tmp_path / "comparison"
    with pytest.raises(ValueError, match="exactly once"):
        refined_switch_balance(out, projected, solved, eq, parts[0][:1], parts[1])
    refined_switch_balance(
        out, projected, solved, eq, parts[0][::-1], parts[1], radial_support=(field, rule)
    )
    with np.load(out.with_suffix(".npz")) as z:
        np.testing.assert_allclose(z["physical_minus_projected_V"], error, atol=1e-15)
        increments = np.concatenate((smooth[:1], np.diff(smooth, axis=0)))
        np.testing.assert_allclose(
            z["nested_test_work_V"], np.stack((increments / 3, 2 * increments / 3)), atol=1e-15
        )
        for key in ("old_projected_replay_V", "toroidal_trace_replay_V", "toroidal_work_replay"):
            np.testing.assert_allclose(z[key], 0, atol=1e-15)


@pytest.mark.parametrize("replay_lower_band", [False, True])
def test_angular_work_changes_the_field_in_both_solve_and_circuits(
    evidence_packet, tmp_path, replay_lower_band
):
    """Separate changes to the work, the circuit and the source."""
    from current_krylov import switch_angular_work

    save = evidence_packet
    rng = np.random.default_rng(3037)
    degree = np.repeat([1, 2, 3], [3, 5, 7])
    fields = rng.normal(size=(3, 8, 5))
    P = np.swapaxes(fields, 1, 2) @ fields
    u = rng.normal(size=5)
    T = np.diag(np.arange(1, 6))
    vp = rng.normal(size=(3, 8, 5))
    vt = rng.normal(size=(8, 5))
    ref = np.linalg.solve(T + P[:2].sum(0), -u)
    mixture, mh = save(
        "mixture", dict(applied_work=u), poloidal_rule_sha256="rule", fields=list("abcde")
    )
    meta = dict(radial_sha256="rule", mixtures_sha256=mh)
    f0, fh = save(
        "reference-field",
        dict(degree=degree[degree <= 2], source_work=P[:2], volume_work=P[:2]),
        **meta,
    )
    solved, _ = save(
        "reference-solve",
        dict(
            coefficients=ref[:, None],
            poloidal_work=P[:2].sum(0),
            toroidal_work=T,
            basis_poloidal_V=vp[:2].sum(0),
            basis_toroidal_V=vt,
        ),
        provenance={"field": fh},
        active_field_indices=[[0, 1], list(range(5))],
        footprints_sha256=["paths"],
        mixtures_sha256=mh,
    )
    # When the shared degrees change on recomputation, isolate that
    # effect from the genuinely added harmonics. Per-degree work is
    # quadratic in the field; the traced voltage is linear.
    amplitude = np.array([1.05, 0.97, 1.0]) if replay_lower_band else np.ones(3)
    measured_P = P * amplitude[:, None, None] ** 2
    measured_vp = vp * amplitude[:, None, None]
    field, _ = save(
        "fine-field", dict(degree=degree, source_work=measured_P, volume_work=measured_P), **meta
    )
    paths, _ = save(
        "traces",
        dict(
            degree=np.unique(degree),
            poloidal_V_by_degree=np.pad(measured_vp, ((0, 0), (1, 0), (0, 0))),
            footprint_offsets=[0, 9],
        ),
        footprints_sha256=["paths"],
        full_radial_support=True,
        **meta,
    )
    reference_paths = None
    if replay_lower_band:
        reference_paths, _ = save(
            "reference-traces",
            dict(
                degree=[1, 2],
                poloidal_V_by_degree=np.pad(vp[:2], ((0, 0), (1, 0), (0, 0))),
                footprint_offsets=[0, 9],
            ),
            footprints_sha256=["paths"],
            full_radial_support=True,
            **meta,
        )
    out = tmp_path / "cutoffs"
    switch_angular_work(
        out,
        mixture,
        f0,
        solved,
        field,
        paths,
        cutoffs=[1, 2, 3],
        reference_perimeters=reference_paths,
    )
    with np.load(out.with_suffix(".npz")) as z:
        for i, ell in enumerate((1, 2, 3)):
            H = T + P[:ell].sum(0)
            R = vt + vp[:ell].sum(0)
            x = np.linalg.solve(H, -u)
            np.testing.assert_allclose(z["matched_V"][i], R @ x)
            two = np.linalg.solve(H[:2, :2], -u[:2])
            np.testing.assert_allclose(z["matched_by_trial_V"][i, :, 0], R[:, :2] @ two)
            np.testing.assert_allclose(z["trial_coefficients"][i, 2:, 0], 0)
            np.testing.assert_allclose(z["fixed_rate_V"][i], R @ ref)
            np.testing.assert_allclose(z["fixed_observer_V"][i], (vt + vp[:2].sum(0)) @ x)
            # Independent expression: all changes which leave the
            # first two work equations unchanged form their nullspace.
            from scipy.linalg import null_space

            tangent = R @ null_space(H[:2])
            best = R @ x - tangent @ np.linalg.lstsq(tangent, R @ x, rcond=None)[0]
            np.testing.assert_allclose(z["two_base_equation_invariant_V"][i], best, atol=2e-14)
            if replay_lower_band:
                fresh = np.linalg.solve(T + measured_P[:ell].sum(0), -u)
                np.testing.assert_allclose(
                    z["fresh_matched_V"][i], (vt + measured_vp[:ell].sum(0)) @ fresh
                )
        np.testing.assert_allclose(z["source_minus_volume"], 0, atol=2e-14)
        np.testing.assert_allclose(
            z["reference_work_replay"], (measured_P - P)[:2].sum(0), atol=2e-14
        )
        np.testing.assert_allclose(
            z["reference_trace_replay_V"], (measured_vp - vp)[:2].sum(0), atol=2e-14
        )
        fresh_reference = np.linalg.solve(T + measured_P[:2].sum(0), -u)
        np.testing.assert_allclose(z["reference_rate_replay"], fresh_reference - ref, atol=2e-14)


def test_upper_work_is_checked_before_drives_can_cancel():
    """Equal and opposite individual errors must not pass the check."""
    from current_krylov import upper_work_by_drive

    load = np.array([[1.0, -1.0], [2.0, -2.0]])
    C = np.array([[1.0], [-1.0], [3.0]])  # Added FAC has no upper load.
    recorded = C[:2].T @ load
    np.testing.assert_array_equal(upper_work_by_drive(load, np.eye(2), C, recorded), load)
    # The combined drive is still zero if both columns are wrong.
    with pytest.raises(AssertionError):
        upper_work_by_drive(load, np.eye(2), C, recorded + [[1.0, -1.0]])


def test_joint_switch_current_search_uses_measured_mutual_work(evidence_packet, tmp_path):
    """Compare each unfitted search space to its own direct solve."""
    from current_krylov import joint_switch_directions, joint_switch_equations, solve_joint_switch
    from ribbon_source_observer import joint_switch_witnesses, repaired_current_bound

    rng = np.random.default_rng(123)
    n, no = 12, 10
    mat = rng.normal(size=(3, n, n))
    P, T, M = (a.T @ a + np.eye(n) for a in mat)
    H = P + T
    C = rng.normal(size=(n, 6))
    B = C @ rng.normal(size=(6, 2))
    U = rng.normal(size=n)
    closed = np.array([1, 3, 7])
    U[closed] = 0
    U[no:] = 0
    L = np.linalg.cholesky(M[:no, :no])
    y, r, Z, raw, sub = joint_switch_directions(
        B, H @ B, U, C, C.T @ M @ C, L, np.ones(no), closed
    )
    np.testing.assert_allclose(B.T @ r, 0, atol=2e-12)
    np.testing.assert_allclose(B.T @ H @ Z, 0, atol=2e-12)
    np.testing.assert_allclose(Z, raw + B @ sub)
    np.testing.assert_allclose(raw[:no, 1:].sum(axis=1), np.linalg.solve(M[:no, :no], -r[:no]))
    np.testing.assert_array_equal(np.delete(raw[:, 1], closed), 0)
    assert np.all(Z.T @ r < 0)
    F = np.column_stack((B, Z))
    p = evidence_packet
    step, sh = p(
        "step",
        dict(
            current_coordinates=C,
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            drives=[[1.0]],
            upper_work=(C.T @ U)[:, None],
        ),
    )
    prior, ph = p(
        "prior", dict(factor=L, scale=np.ones(no), upper_work=U[:no, None], replaced=[0])
    )
    mix, mh = p(
        "search",
        dict(
            natural_field_rates=F,
            base_coefficients=y,
            first_variation=Z.T @ r,
            applied_work=F.T @ U,
            base_residual=r,
            fixed_drive=[1.0],
            work_against_base=Z.T @ H @ B,
        ),
        preparation_sha256="prep",
        step_sha256=sh,
        base_mixtures_sha256="base",
        provenance={"prior": ph},
        poloidal_rule_sha256="p",
        toroidal_rule_sha256="t",
        rule=[10],
        fields=["parent", "increment", "retained", "closed", "remaining"],
    )
    G = F.T @ P @ F
    pol, _ = p(
        "P", dict(source_work=G[None], volume_work=G[None]), mixtures_sha256=mh, radial_sha256="p"
    )
    Rp, Rt = rng.normal(size=(2, 3, n))
    vol, _ = p(
        "P-trace",
        dict(footprint_offsets=[0, 4], poloidal_V=np.vstack((np.zeros(5), Rp @ F))),
        mixtures_sha256=mh,
        radial_sha256="p",
        full_radial_support=True,
        footprints_sha256=["circuits"],
    )
    Tg = F.T @ T @ F
    shell, _ = p(
        "T",
        dict(
            indices=[0],
            work=Tg,
            volume_work=Tg,
            perimeter_work=(Rt @ F) / 2,
            old_current_action=(T @ F)[:no],
            fine_current_action=(T @ F)[no:],
            physical_source_replay=np.zeros_like(Tg),
        ),
        response_sha256=mh,
        preparation_sha256="prep",
        rule=[10],
        radial_sha256="t",
        total_shells=1,
        perimeter_quadrature=12,
        footprints_sha256=["circuits"],
        voltage_unit=2.0,
    )
    out = tmp_path / "solved"
    solve_joint_switch(out, mix, pol, vol, [shell])
    W = np.array([[1.0, 0.2], [0, 0.6], [0, 0.8]])
    base_p, _ = p(
        "base-p",
        dict(source_work=B.T @ P @ B, natural_witness_poloidal_V=W.T @ Rp),
        mixtures_sha256="base",
        witness_sha256="paths",
        radial_sha256="p",
    )
    base_t, _ = p(
        "base-t", dict(source_work=B.T @ T @ B), mixtures_sha256="base", radial_sha256="t"
    )
    obs, _ = p(
        "adjoint",
        dict(natural_witness_toroidal_V=W.T @ Rt, original_witness_weights=W),
        witnesses_sha256="paths",
        toroidal_rule_sha256="t",
        step_sha256=sh,
    )
    predictions = tmp_path / "predictions"
    joint_switch_witnesses(predictions, mix, base_p, obs, base_t, original_work=(step, prior))
    with np.load(predictions.with_suffix(".npz")) as w:
        np.testing.assert_allclose(w["poloidal_witness_V"], W.T @ Rp @ F)
        np.testing.assert_allclose(w["toroidal_witness_V"], W.T @ Rt @ F)
        x = np.linalg.solve(M[:no, :no], -U[:no])
        np.testing.assert_allclose(w["original_current_rate"][:, 0], x)
        np.testing.assert_allclose(
            w["original_projection_V"][:, 0],
            np.linalg.qr(W, mode="reduced")[0].T @ (Rp + Rt)[:, :no] @ x,
        )
        # Test the lower bound against each independent, single release.
        for j in range(3):
            S = F[:, [0, 1, 2 + j]]
            y = np.linalg.solve(S.T @ H @ S, -S.T @ U)
            assert y[-1] > 0
            rms = np.linalg.norm((Rp + Rt) @ S @ y) / np.sqrt(len(W))
            assert w["passive_single_rms_bound_V"][j] <= rms + 1e-13
    all_p, _ = p(
        "all-p",
        dict(
            observed_natural_action=P @ F,
            source_work=G,
            volume_work=G,
            tested_minus_source_work=F.T @ (P @ F) - G,
        ),
        radial_sha256="p",
        mixtures_sha256=mh,
    )
    eqs = tmp_path / "all-equations"
    Y = np.zeros((2, no, 3))
    Y[:, closed, :] = rng.normal(size=(2, len(closed), 3))
    probes, _ = p(
        "smooth-tests",
        dict(original_currents=Y, levels=[[2, 2], [4, 4]]),
        footprints_sha256="circuits",
        voltage_unit=2.0,
    )
    joint_switch_equations(
        eqs,
        step,
        mix,
        prior,
        all_p,
        out.with_suffix(".npz"),
        predictions.with_suffix(".npz"),
        [shell],
        closed_tests=probes,
    )
    with np.load(eqs.with_suffix(".npz")) as a, np.load(out.with_suffix(".npz")) as f:
        residual = U[:, None] + H @ F @ f["coefficients"]
        np.testing.assert_allclose(a["natural_residual"], residual, atol=1e-13)
        pure = F @ a["original_only_mixtures"]
        np.testing.assert_allclose(pure, raw[:, 1:], atol=2e-13)
        np.testing.assert_allclose(pure[no:], 0, atol=2e-13)
        np.testing.assert_allclose(
            a["reference_original_only_work"], pure[:no].T @ M[:no, :no] @ pure[:no], atol=2e-14
        )
        np.testing.assert_allclose(a["corrected_original_only_work"], pure.T @ H @ pure)
        original = np.r_[np.linalg.solve(M[:no, :no], -U[:no]), np.zeros(n - no)]
        np.testing.assert_allclose(
            a["corrected_equations_on_original_solve"], pure.T @ (H @ original + U)
        )
        projected = 2 * np.swapaxes(Y, 1, 2) @ residual[:no]
        np.testing.assert_allclose(a["projected_closed_test_V"].sum(-1), projected, atol=1e-13)
        np.testing.assert_allclose(
            a["physical_minus_projected_V"].sum(-1), f["faraday_V"] - projected, atol=1e-13
        )
        for name in (
            "tested_residual_replay",
            "base_residual_replay",
            "poloidal_witness_replay_V",
            "toroidal_witness_replay_V",
            "solved_witness_replay_V",
        ):
            np.testing.assert_allclose(a[name], 0, atol=2e-12)
        retained = C.T @ residual

        def relative_norm(raw, load, metric):
            return np.sqrt(
                np.sum(raw * np.linalg.solve(metric, raw), axis=0)
                / (load @ np.linalg.solve(metric, load))
            )

        np.testing.assert_allclose(
            a["retained_relative_residual"], relative_norm(retained, C.T @ U, C.T @ H @ C)
        )
        np.testing.assert_allclose(
            a["original_relative_residual"], relative_norm(residual[:no], U[:no], M[:no, :no])
        )
    normalized_work = C.T @ H @ C
    D = np.sqrt(normalized_work.diagonal())
    Lw = np.linalg.cholesky(normalized_work / np.outer(D, D))
    normalized, nh = p(
        "sources-in-energy-units",
        dict(native_scale=D, native_factor=Lw),
        step_sha256=sh,
        base_mixtures_sha256="base",
    )
    Cw = np.linalg.solve(Lw, (C / D).T).T
    # This shell is exactly separable in the manufactured example.
    floor, _ = p(
        "exact-shell-floor",
        dict(indices=[0], toroidal_work_floor=Cw.T @ T @ Cw),
        response_sha256=nh,
        rule=[10],
        radial_sha256="t",
    )
    bound = tmp_path / "retained-bound"
    args = (bound, step, normalized, mix, eqs.with_suffix(".npz"), all_p, base_p, obs)
    with pytest.raises(ValueError, match="counted twice"):
        repaired_current_bound(*args, [floor, floor])
    repaired_current_bound(*args, [floor], shells=[shell])
    with np.load(bound.with_suffix(".npz")) as f:
        np.testing.assert_allclose(f["toroidal_work_floor"], Cw.T @ T @ Cw)
        assert f["projected_shells"].size == 0
        exact = Cw @ np.linalg.solve(Cw.T @ H @ Cw, -Cw.T @ U)
        volts = (Rp + Rt) @ exact
        Q = np.linalg.qr(W, mode="reduced")[0]
        for centre, shape, limit in zip(
            f["voltage_centre_V"], f["voltage_shape_V2"], f["bank_rms_lower_bound_V"], strict=True
        ):
            assert limit <= np.linalg.norm(volts) / np.sqrt(len(volts)) + 2e-12
            for q in rng.normal(size=(30, 2)):
                assert abs(q @ (Q.T @ volts - centre)) <= np.sqrt(q @ shape @ q) + 2e-12

    projected = tmp_path / "all-five-field-projection"
    repaired_current_bound(projected, *args[1:], [], shells=[shell])
    with np.load(projected.with_suffix(".npz")) as f:
        action = Cw.T @ T @ F
        expected = action @ np.linalg.solve(F.T @ T @ F, action.T)
        np.testing.assert_allclose(f["toroidal_work_floor"], expected, atol=2e-13)
        assert np.linalg.eigvalsh(Cw.T @ T @ Cw - expected).min() > -1e-13

    with np.load(out.with_suffix(".npz")) as f:
        np.testing.assert_allclose(f["first_variation_replay"], 0, atol=2e-12)
        np.testing.assert_allclose(f["base_rate_replay"], 0, atol=2e-12)
        for i, active in enumerate(
            ([0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4], list(range(5)))
        ):
            S = F[:, active]
            expected = S @ np.linalg.solve(S.T @ H @ S, -S.T @ U)
            np.testing.assert_allclose(f["faraday_V"][:, i], (Rp + Rt) @ expected, atol=2e-12)
            # Let every amplitude except the parent be arbitrary. The
            # closest possible voltage cannot beat the stored bound.
            h = F[:, 0] @ H @ S
            R = (Rp + Rt) @ S
            b = -R[:, 0] * (F[:, 0] @ U / h[0])
            changes = R[:, 1:] - np.outer(R[:, 0], h[1:] / h[0])
            closest = b - changes @ np.linalg.lstsq(changes, b, rcond=None)[0]
            np.testing.assert_allclose(f["parent_work_invariant_V"][:, i], closest, atol=2e-12)


def test_affine_test_equations_bound_an_inexact_trial(form):
    """Dropping a nonzero tested residual would give a wrong ball."""
    from apex_current_split import unresolved_voltage_ball

    rng = np.random.default_rng(460)
    A, T = rng.normal(size=(2, 11, 11))
    floor = A.T @ A + np.eye(11)
    H = floor + T.T @ T
    S, u, V = rng.normal(size=(11, 3)), rng.normal(size=(11, 2)), rng.normal(size=(7, 11))
    trial = S @ rng.normal(size=(3, 2))
    r = H @ trial + u
    shift, sites, load = unresolved_voltage_ball(floor, H @ S, r, V, tested_residual=S.T @ r)
    error = V @ (np.linalg.solve(H, -u) - trial) - shift
    for q, d in zip(rng.normal(size=(50, 7)), rng.normal(size=(50, 2)), strict=True):
        assert (q @ error @ d) ** 2 <= (q @ sites @ q) * (d @ load @ d) + 1e-11


def test_signed_voltage_is_exact_when_its_adjoint_is_represented():
    """The primal state need not be stationary for this identity."""
    from refined_field_residual import dual_voltage_bound

    rng = np.random.default_rng(1961)
    F = rng.normal(size=(12, 7))
    H = F.T @ F + np.eye(7)
    observer = rng.normal(size=(2, 7))
    S = np.linalg.solve(H, observer.T)
    u, x = rng.normal(size=(2, 7, 1))
    r = H @ x + u
    centre, shape, weights = dual_voltage_bound(0.5 * H, H @ S, r, S.T @ r, observer, observer @ x)
    np.testing.assert_allclose(centre, observer @ np.linalg.solve(H, -u), atol=2e-14)
    np.testing.assert_allclose(S @ weights, S, atol=2e-14)
    assert np.sqrt(np.linalg.norm(shape, 2)) < 3e-14


def test_retained_forward_solution_does_not_fit_its_adjoint_tests(evidence_packet, tmp_path):
    """Recover forward solves and enclose a separate full solution."""
    from refined_field_residual import (
        field_band_voltage,
        retained_response_fields,
        retained_switch_check,
    )

    save = evidence_packet
    rng = np.random.default_rng(9824)
    n, nr, nold, sites = 14, 11, 12, 9
    ap, at = rng.normal(size=(2, n, n))
    P, T = ap.T @ ap + np.eye(n), at.T @ at + 2 * np.eye(n)
    H = P + T
    C = np.linalg.qr(rng.normal(size=(n, nr)), mode="reduced")[0]
    scale = np.linspace(1, 3, nr)
    L = np.linalg.cholesky(np.eye(nr) + 0.2 * np.ones((nr, nr)))
    Cw = np.linalg.solve(L, (C / scale).T).T
    S = Cw @ rng.normal(size=(nr, 3))
    u = np.r_[rng.normal(size=nold), np.zeros(n - nold)]
    Rp, Rt = rng.normal(size=(2, sites, n))
    W = rng.normal(size=(sites, 2))
    Q = np.linalg.qr(W, mode="reduced")[0]
    step, sh = save("step", dict(current_coordinates=C))
    units, uh = save(
        "units",
        dict(native_scale=scale, native_factor=L, fine_coefficients=Cw[nold:]),
        step_sha256=sh,
        base_mixtures_sha256="parent",
    )
    coords, ch = save(
        "coordinates", dict(replaced=np.zeros(0, dtype=int), change=np.empty((0, 0)))
    )
    mix, mh = save(
        "base",
        dict(natural_field_rates=S, fixed_drive=[1]),
        step_sha256=sh,
        base_mixtures_sha256="parent",
        solution_sha256="solution",
        sources_sha256="sources",
        geometry_sha256="geometry",
        radial_sha256="original",
        preparation_sha256="prep",
        toroidal_rule_sha256="t",
        poloidal_rule_sha256="p",
        rule=[10],
        provenance={"coordinates": ch},
    )
    prev, vh = save(
        "previous-solve",
        dict(
            basis_poloidal_V=Rp @ S,
            basis_toroidal_V=Rt @ S,
            poloidal_work=S.T @ P @ S,
            toroidal_work=S.T @ T @ S,
        ),
        mixtures_sha256=mh,
        footprints_sha256=["footprints"],
    )
    eq, eh = save(
        "equations",
        dict(natural_action=H @ S, applied_work=u),
        mixtures_sha256=mh,
        solved_sha256=vh,
    )
    wp, ph = save(
        "poloidal-observer", dict(natural_witness_poloidal_V=W.T @ Rp), witness_sha256="observer"
    )
    wt, th = save(
        "toroidal-observer",
        dict(natural_witness_toroidal_V=W.T @ Rt, original_witness_weights=W),
        witnesses_sha256="observer",
    )
    bound, _ = save(
        "floor",
        dict(poloidal_work_floor=Cw.T @ P @ Cw, toroidal_work_floor=0.9 * Cw.T @ T @ Cw),
        step_sha256=sh,
        provenance=dict(units=uh, base=mh, equations=eh, wp=ph, wt=th),
    )
    fields = tmp_path / "fields"
    retained_response_fields(fields, step, units, mix, eq, wp, wt, bound, coords)
    with np.load(fields.with_suffix(".npz")) as k:
        X = k["natural_field_rates"]
        initial = S @ np.linalg.solve(S.T @ H @ S, -S.T @ u)
        expected = -Cw.T @ (u + H @ initial)
        np.testing.assert_allclose(X[:, 0], Cw @ (expected / np.linalg.norm(expected)), atol=1e-13)
        ray_limit = k["forward_ray_rms_lower_V"].item()
    fh = json.loads(fields.with_suffix(".json").read_text())["sha256"]
    witness, _ = save("weights", dict(circuit_weights=W), mixtures_sha256=mh)
    pol, _ = save(
        "poloidal",
        dict(observed_natural_action=P @ X, source_work=X.T @ P @ X, volume_work=X.T @ P @ X),
        radial_sha256="p",
        mixtures_sha256=fh,
    )
    paths, _ = save(
        "perimeters",
        dict(
            poloidal_V=np.vstack((np.zeros(3), Rp @ X)),
            footprint_offsets=[0, sites + 1],
            degree=[1, 2],
        ),
        radial_sha256="p",
        mixtures_sha256=fh,
        full_radial_support=True,
        footprints_sha256=["footprints"],
    )
    shell, _ = save(
        "toroidal",
        dict(
            indices=[0],
            work=X.T @ T @ X,
            volume_work=X.T @ T @ X,
            perimeter_work=Rt @ X / 2,
            old_current_action=(T @ X)[:nold],
            fine_current_action=(T @ X)[nold:],
            physical_source_replay=0,
        ),
        response_sha256=fh,
        preparation_sha256="prep",
        rule=[10],
        radial_sha256="t",
        total_shells=1,
        footprints_sha256=["footprints"],
        voltage_unit=2.0,
    )
    out = tmp_path / "checked"
    pair = tmp_path / "frozen-pair"
    retained_switch_check(
        out,
        step,
        units,
        fields.with_suffix(".npz"),
        eq,
        bound,
        prev,
        witness,
        pol,
        paths,
        [shell],
        freeze_field_pair=(pair, coords),
    )
    with np.load(out.with_suffix(".npz")) as v:
        for i, F in enumerate((S, np.column_stack((S, X[:, 0])))):
            y = F @ np.linalg.solve(F.T @ H @ F, -F.T @ u)
            np.testing.assert_allclose(v["faraday_V"][:, i], (Rp + Rt) @ y, atol=2e-14)
        assert ray_limit <= np.linalg.norm(v["faraday_V"][:, 1]) / np.sqrt(sites) + 3e-14
        # The nearest achievable voltage is perpendicular to the line.
        ray = (Rp + Rt) @ (X[:, 0] - S @ np.linalg.solve(S.T @ H @ S, S.T @ H @ X[:, 0]))
        np.testing.assert_allclose(v["forward_ray_slope_V"], ray, atol=2e-14)
        np.testing.assert_allclose(v["voltage_only_minimum_V"] @ ray, 0, atol=2e-14)
        assert (
            np.linalg.norm(v["allowed_ray_minimum_V"])
            <= np.linalg.norm(v["faraday_V"][:, 1]) + 2e-14
        )
        np.testing.assert_allclose(v["field_witness_replay_V"], 0, atol=2e-14)
        np.testing.assert_allclose(v["normalized_mutual_work_replay"], 0, atol=2e-14)
        np.testing.assert_allclose(v["relative_residual_replay"], 0, atol=2e-14)
        np.testing.assert_allclose(v["remaining_measured_work"], 0.1 * X.T @ T @ X, atol=2e-13)
        exact = (Rp + Rt) @ C @ np.linalg.solve(C.T @ H @ C, -C.T @ u)
        assert v["dual_bank_rms_lower_V"] <= np.linalg.norm(exact) / np.sqrt(sites) + 3e-14
        for q in rng.normal(size=(12, 2)):
            error = q @ (Q.T @ exact - v["dual_centre_V"])
            assert abs(error) <= np.sqrt(q @ v["dual_shape_V2"] @ q) + 3e-14
        for centre, shape, limit in zip(
            v["voltage_centre_V"], v["voltage_shape_V2"], v["bank_rms_lower_bound_V"], strict=True
        ):
            assert limit <= np.linalg.norm(exact) / np.sqrt(sites) + 3e-14
            for q in rng.normal(size=(12, 2)):
                assert abs(q @ (Q.T @ exact - centre)) <= np.sqrt(q @ shape @ q) + 3e-14
        assert v["bank_rms_lower_bound_V"][-1] > 0

    # Add an orthogonal field component, changing both its work and
    # its observed voltage. The frozen trial is not the new solution.
    pair_hash = json.loads(pair.with_suffix(".json").read_text())["sha256"]
    with np.load(pair.with_suffix(".npz")) as k:
        S2, weights = k["natural_field_rates"], k["circuit_weights"]
        np.testing.assert_allclose(S2[:, 0], y, atol=2e-14)
    F = rng.normal(size=(8, n))
    G = F.T @ F
    high = rng.normal(size=(sites, 8)) @ F
    common = dict(mixtures_sha256=pair_hash, radial_sha256="p")
    band, gh = save("added-band", dict(degree=[3, 3, 4, 4]), **common)
    action, _ = save(
        "added-work",
        dict(
            observed_natural_action=G @ S2,
            natural_witness_poloidal_V=weights.T @ high,
            source_work=S2.T @ G @ S2,
            volume_work=(F @ S2).T @ (F @ S2),
        ),
        witness_sha256=pair_hash,
        provenance=dict(field=gh),
        **common,
    )
    plots, _ = save(
        "added-circuits",
        dict(
            degree=[3, 4],
            footprint_offsets=[0, sites + 1],
            poloidal_V=np.vstack((np.zeros(2), high @ S2)),
        ),
        full_radial_support=True,
        footprints_sha256=["footprints"],
        **common,
    )
    updated = tmp_path / "checked-band"
    field_band_voltage(updated, pair.with_suffix(".npz"), step, units, band, action, plots)
    with np.load(updated.with_suffix(".npz")) as v:
        np.testing.assert_allclose(
            v["high_band_direct_V"], v["high_band_reciprocal_V"], atol=1e-14
        )
        for i, h in enumerate((H, H + G)):
            for j, obs in enumerate((Rp + Rt, Rp + Rt + high)):
                exact = obs @ C @ np.linalg.solve(C.T @ h @ C, -C.T @ u)
                assert (
                    abs((weights.T @ exact).item() - v["centre_V"][i, j])
                    <= v["uncertainty_V"][i, j] + 3e-14
                )
                assert (
                    v["all_site_rms_lower_V"][i, j]
                    <= np.linalg.norm(exact) / np.sqrt(sites) + 3e-14
                )


def test_energy_coordinates_preserve_physical_currents(evidence_packet, tmp_path):
    """A change of units must preserve each FAC and sheet amplitude."""
    from current_krylov import physical_directions, retained_switch_sources

    p = evidence_packet
    rng = np.random.default_rng(954)
    coords = dict(change=rng.normal(size=(4, 2)), replaced=[4, 5])
    co, ch = p("coords", coords)
    C, X = rng.normal(size=(8, 4)), rng.normal(size=(4, 2))
    field = rng.normal(size=(9, 4))
    H = field.T @ field + np.eye(4)
    step, sh = p(
        "step", dict(current_coordinates=C, poloidal_work=field.T @ field, toroidal_work=np.eye(4))
    )
    physical = np.vstack((physical_directions(C[:6], coords), C[6:]))
    mix, _ = p(
        "mixture",
        dict(actual_fields=X, old_physical_currents=physical[:6] @ X, fine_coefficients=C[6:] @ X),
        step_sha256=sh,
        geometry_sha256="g",
        sources_sha256="sources",
        radial_sha256="r",
        solution_sha256="s",
        preparation_sha256="prep",
        rule=[1],
        provenance={"coordinates": ch},
    )
    out = tmp_path / "normalized"
    retained_switch_sources(out, step, mix, co)
    with np.load(out.with_suffix(".npz")) as f:
        np.testing.assert_allclose(f["physical_replay"], 0, atol=1e-13)
        change = f["native_factor"].T * f["native_scale"]
        np.testing.assert_allclose(change.T @ change, H)
        actual = np.vstack((f["old_physical_currents"], f["fine_coefficients"]))
        np.testing.assert_allclose(actual @ change, physical)


def test_transverse_path_length_bounds_every_ideal_voltage(form, monkeypatch):
    """Test oriented legs against a known transverse drift."""
    import ideal_ribbon_observation as tracing

    x = np.zeros((2, 3))
    weight = np.array([0.75, 0.25])
    dx = np.array([[0.03, 0, -1], [-0.06, 0, -2]])
    B = np.array([0, 0, -2.0])
    v = np.array([0, 1, 0.0])
    monkeypatch.setattr(tracing, "lobe_paths", lambda *args: [(x, dx, weight), (x, -dx, weight)])
    work, length, rms_bound, peak = tracing.lobe_integral(
        None,
        None,
        None,
        lambda x: (np.broadcast_to(B, x.shape),),
        lambda x: np.broadcast_to(v[None, :, None, None], (len(x), 3, 1, 1)),
        np.ones(1),
    )
    np.testing.assert_allclose(work[:, 0, 0], [-0.015, 0.015])
    np.testing.assert_allclose(length, 0.0375)
    np.testing.assert_allclose(rms_bound**2, weight @ dx[:, 0] ** 2)
    np.testing.assert_array_less(abs(work[:, 0, 0]), peak[:, 0] * length)
    np.testing.assert_array_less(length, rms_bound)


def test_native_curl_balance_requires_all_and_only_once_below_apex(evidence_packet, tmp_path):
    """Require every crossed shell, without double counting."""
    from ideal_ribbon_observation import shell_balance

    geom = dict(geometry_sha256="geometry")
    grid, gh = evidence_packet(
        "radii", dict(radii=[1.21, 1.4, 1.1], weights=[0.1, 0.2, 0.3]), **geom
    )
    ends = [[[1.22, 0.0, 0.04, 0.05], [1.23, 0.2, 0.04, 0.05]]]
    case, fh = evidence_packet("footprints", dict(endpoints=ends), **geom)
    step, sh = evidence_packet("step", dict(drives=[[2]]), parent_sha256="parent", **geom)
    reference, _ = evidence_packet(
        "magnetic",
        dict(
            toroidal_radial_V=[[[1.4]], [[1.4]]],
            native_poloidal_V=[[1.0]],
            negative_electric_work_V=[[[2.4]]],
            fixed_drive=[1],
        ),
        step_sha256=sh,
        footprints_sha256=fh,
    )
    parts = [
        evidence_packet(
            f"part-{i}",
            dict(
                indices=[i],
                radii=[r],
                weights=[w],
                drives=[[2]],
                direct_per_radius_V=[[[v]]],
                joined_per_radius_V=[[[[v], [v + 1]]]],
                net_relative_charge=[[0.0]],
            ),
            parent_sha256="parent",
            footprints_sha256=fh,
            radial_sha256=gh,
            **geom,
        )[0]
        for i, r, w, v in ((2, 1.1, 0.3, 4), (0, 1.21, 0.1, 2))
    ]
    out = tmp_path / "balance"
    with pytest.raises(ValueError, match="Missing 1"):
        shell_balance(reference, case, step, grid, parts[:1], out)
    with pytest.raises(ValueError, match="repeated"):
        shell_balance(reference, case, step, grid, parts * 2, out)
    shell_balance(reference, case, step, grid, parts, out)
    with np.load(out.with_suffix(".npz")) as b:
        np.testing.assert_array_equal(b["active"], [True, False, True])
        np.testing.assert_allclose(b["direct_angular_replay_V"], 0, atol=1e-15)
        np.testing.assert_allclose(b["native_minus_known_V"][0, :, 0], [0, 0.4], atol=1e-15)


def test_switch_increment_work_is_measured_from_the_difference_field(evidence_packet, tmp_path):
    """Check small self energy and signed mutual work separately."""
    from green_switch_iteration import _green_work
    from scipy.special import roots_legendre
    from shared_fac_coverage import poloidal_field

    packet = evidence_packet
    edges = np.array([1.0, 1.5])
    r = edges[1] - np.diff(edges) * ((1 + roots_legendre(6)[0]) / 2) ** 2
    degree, order = np.array([1, 2]), np.array([0, 1])
    old, fac = np.ones((len(r), 2)), np.column_stack((r, -(r**2)))
    gram = _green_work(edges, degree, [np.stack((old, fac), axis=-1)])[0].sum(0)
    x = np.array([[1.0, -0.5], [2.0, 1.25]])
    dx = 2.0**-23 * np.array([[1.0, 2.0], [-2.0, 1.0]])
    rates = np.stack((x, x + dx))
    step, skey = packet(
        "step",
        dict(span_coefficients=rates, fine_coefficients=rates[:, 1:], poloidal_work=gram),
        sources_sha256="fac",
        geometry_sha256="geometry",
        solution_sha256="solution",
    )
    grid = dict(
        degree=degree, order=order, radial_edges=edges, source_radii=r, offsets=[0, len(r)]
    )
    geometry, gkey = packet("samples", grid, solution_sha256="solution", radial_sha256="radial")
    fine, _ = packet(
        "fine",
        dict(current_df=fac[..., None], source_radii=r),
        directions_sha256="fac",
        candidate_sha256=gkey,
        solution_sha256="solution",
    )
    parts = tmp_path / "parts"
    parts.mkdir()
    packet(
        "parts/p0",
        dict(
            intervals=[0],
            radii=r,
            degree=degree,
            order=order,
            df=old[..., None] * np.concatenate(rates[:, 0]),
        ),
        switch_sha256=skey,
        radial_sha256="radial",
    )
    poloidal_field(tmp_path / "energy", step, geometry, fine, parts, increment_energy=True)
    basis = np.column_stack((x, dx))
    expected = basis.T @ gram @ basis
    with np.load(tmp_path / "energy.npz") as result:
        for key in ("source_work", "volume_work", "solve_work"):
            np.testing.assert_allclose(result[key], expected, atol=0, rtol=2e-11)
        assert "source_dual" not in result


def test_poloidal_degree_resolve_keeps_cross_terms_and_toroidal_field(evidence_packet, tmp_path):
    """Change only the poloidal work on two nested current spaces."""
    from poloidal_degree_switch import solve

    packet = evidence_packet
    # Independent vector fields for two original currents and one FAC.
    fields = np.random.default_rng(186).normal(size=(2, 5, 3))
    C = np.array([[1.0, 0, 0], [0, 1, 0], [0, 1, 1]])
    magnetic = fields @ C
    grams = fields.swapaxes(1, 2) @ fields
    P = magnetic.reshape(-1, 3).T @ magnetic.reshape(-1, 3)
    T, upper = np.diag([1.0, 2.0, 3.0]), np.array([[1.0], [-0.7], [0.0]])
    x = np.linalg.solve(P + T, -upper)
    step, skey = packet(
        "step",
        dict(
            poloidal_work=P,
            toroidal_work=T,
            upper_work=upper,
            drives=[[1.0]],
            old_physical_currents=(C[:2] @ x)[None],
            span_coefficients=x[None],
        ),
        geometry_sha256="geo",
        sources_sha256="fac",
        solution_sha256="solution",
        rule=[4, 3, 12, 8],
        radial_sha256="shells",
    )
    field, _ = packet(
        "work",
        dict(original_currents=np.eye(2), degrees=[1, 2], source_work=grams, volume_work=grams),
        candidate_sha256="candidate",
        sources_sha256="fac",
    )
    eq, _ = packet(
        "coordinates", dict(current_coordinates=C), step_sha256=skey, candidate_sha256="candidate"
    )
    coords, _ = packet(
        "physical",
        dict(change=np.empty((0, 0)), replaced=np.array([], int)),
        geometry_sha256="geo",
    )
    solve(tmp_path / "comparison", field, step, eq, coords, [1, 2], [2, 3])
    with np.load(tmp_path / "comparison.npz") as f:
        np.testing.assert_allclose(f["complete_poloidal_replay"], 0.0, atol=4e-15)
        for i, (degree, size) in enumerate(f["cases"]):
            b = magnetic[:degree, :, :size].reshape(-1, size)
            trial = np.zeros_like(x)
            trial[:size] = np.linalg.solve(b.T @ b + T[:size, :size], -upper[:size])
            np.testing.assert_allclose(f["span_coefficients"][i], trial, atol=2e-15)
            np.testing.assert_allclose(f["source_coefficients"][i], C @ trial, atol=2e-15)
            np.testing.assert_allclose(f["old_physical_currents"][i], C[:2] @ trial, atol=2e-15)
            np.testing.assert_allclose(f["fine_coefficients"][i], C[2:] @ trial, atol=2e-15)


def test_rate_space_resolve_uses_parent_to_increment_field_work(evidence_packet, tmp_path):
    """A positive tail changes both the parent and the new rate."""
    from poloidal_degree_switch import rate_space_solve

    P = np.array([[1.0, -0.2], [-0.2, 0.5]])
    T = np.array([[1.0, 0.2], [0.2, 0.5]])
    tail = np.outer([0.8, -0.5], [0.8, -0.5])
    volume_offset = np.outer([0.1, 0.3], [0.1, 0.3])
    force = np.array([[-2.0], [-1.0]])
    field = np.array([[[3.0, 1.0], [-2.0, -3.0]], [[4.0, 1.0], [2.0, -5.0]]])
    f, _ = evidence_packet(
        "rate-fields",
        dict(
            source_work=[P, tail],
            volume_work=[P, tail + volume_offset],
            solved_poloidal=P,
            solved_toroidal=T,
            upper_work=force,
            geographic_components_V=field,
            geographic_cases=[[1, 4, 5], [2, 4, 5]],
            fixed_drive=[1.0],
        ),
        native_degree=1,
        mixtures_sha256="switch",
    )
    rate_space_solve(tmp_path / "re-solves", f, cutoffs=[1, 2])
    H = P + T + tail
    with np.load(tmp_path / "re-solves.npz") as a:
        np.testing.assert_allclose(a["native_replay"], 0, atol=1e-14)
        np.testing.assert_allclose(a["rates"][0], a["rates"][1])
        expected = np.linalg.solve(H, -force)
        np.testing.assert_allclose(a["rates"][2, 1], expected)
        np.testing.assert_allclose(a["rates"][2, 0, :, 0], [-force[0, 0] / H[0, 0], 0])
        np.testing.assert_allclose(a["fixed_drive_V"][2, 1], (field.sum(1) @ expected).ravel())
        np.testing.assert_allclose(a["equation_at_native_coupled_rate"][2], tail.sum(1)[:, None])
        np.testing.assert_allclose(a["boundary_rate_work"][2, 1], expected.T @ H @ expected)
        np.testing.assert_allclose(
            a["volume_rate_work"][2, 1] - a["boundary_rate_work"][2, 1],
            expected.T @ volume_offset @ expected,
        )


def test_higher_degree_actions_enclose_the_independent_full_current_solve(
    evidence_packet, tmp_path
):
    """Test all currents against the same added magnetic field."""
    from poloidal_degree_switch import tail_equations

    put, rng = evidence_packet, np.random.default_rng(14983)
    fields = rng.normal(size=(3, 7, 4))
    P, T, extra = (a.T @ a for a in fields)
    H = P + T
    load = np.r_[rng.normal(size=3), 0.0]
    x0 = np.r_[np.linalg.solve(H[:3, :3], -load[:3]), 0.0]
    x1 = np.linalg.solve(H, -load)
    S = np.column_stack((x0, x1 - x0))
    C = np.eye(4)
    C[:2, :2] = [[1.0, 0.3], [-0.2, 0.7]]
    # Independently pair physical, not transformed, test currents.
    action = np.linalg.solve(C.T, extra @ S)
    RP, RT = rng.normal(size=(2, 3, 4))
    rows = np.stack((RP, RT), axis=1)
    cases = [[3, 2, 2], [5, 2, 2], [7, 2, 2]]
    edges = [1.0, 1.5]
    fine, fid = put("retained", dict(apex_edges=edges, fine_currents=[[[2.0]]]))
    band, bid = put(
        "new",
        dict(
            apex_edges=edges,
            signed_order=[1, -1],
            meridional_return=[[[0.4], [-0.7]]],
            longitude_return=[[-1.0], [0.2]],
        ),
    )
    coords, _ = put(
        "coords",
        dict(replaced=np.array([], int), change=np.zeros((0, 0))),
        geometry_sha256="geometry",
    )
    ids = dict(retained_sources_sha256=fid, sources_sha256=bid)
    step, sid = put(
        "step",
        dict(poloidal_work=P, toroidal_work=T, upper_work=load[:, None], current_coordinates=C),
        geometry_sha256="geometry",
        **ids,
    )
    obs, _ = put(
        "observer",
        dict(
            cases=cases, fixed_drive=[1.0], old_source_V=rows[..., :2], fine_source_V=rows[..., 2:]
        ),
        **ids,
    )
    gram = S.T @ extra @ S
    field, gh = put(
        "physical-fields",
        dict(
            trial=S,
            source_work=gram[None],
            volume_work=gram[None],
            degree=[2],
            offsets=[0, 1, 2],
            physical_drive=[1.0],
            apex_edges=edges,
            current_order=1,
            geographic_components_V=rows @ C @ S,
            geographic_cases=cases,
        ),
        native_degree=1,
        geometry_sha256="geometry",
        mixtures_sha256=sid,
    )
    # Longitude return (cos,sin); meridional pair (mean,cos,sin).
    raw = np.stack((np.zeros(2), 0.1 * action[0], action[2] / 2, 0.3 * action[2], 0.9 * action[1]))
    raw[0] = 0.2 * raw[1] + 0.4 * raw[3] - 0.7 * raw[4] - action[3]
    parts = [
        put(
            f"shell-{i}",
            dict(indices=[i], original_work=w * action[:2].T, periodic_work=w * raw.T),
            field_sha256=gh,
            subdomains=2,
        )[0]
        for i, w in enumerate([0.37, 0.63])
    ]
    out = tmp_path / "bound"
    tail_equations(out, step, field, coords, fine, band, obs, parts)
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["higher_degree_action"], extra @ S, atol=2e-15)
        np.testing.assert_allclose(a["tested_work"], gram, atol=2e-15)
        np.testing.assert_allclose(a["observer_replay_V"], 0, atol=2e-15)
        for i, n in enumerate(a["sizes"]):
            true_H = (H + extra)[:n, :n]
            exact = np.linalg.solve(true_H, -load[:n])
            voltage = ((RP + RT) @ C)[:, :n] @ exact
            assert np.all(abs(voltage - a["centre_V"][i]) <= a["halfwidth_V"][i] + 1e-15)
            residual = true_H @ a["restricted_rates"][i, :n] + load[:n]
            assert np.linalg.norm(residual) > 1e-4
            np.testing.assert_allclose(a["equation_residual"][i, :n], residual, atol=3e-15)
            np.testing.assert_allclose(
                H[:n, :n] @ a["preconditioned_correction"][i, :n], -residual
            )
    with pytest.raises(ValueError, match="exactly once"):
        tail_equations(tmp_path / "bad", step, field, coords, fine, band, obs, parts[:1])


def test_both_fac_families_use_one_physical_apex_density(form):
    """Only nonzero longitude phases can transfer charge."""
    from apex_height_work import unit_apex_lobes
    from experiments.igrf.closed_tube_currents import INNER, OUTER
    from joint_fac_switch import lobe_coefficients

    rng = np.random.default_rng(8294)
    edges = np.linspace(INNER, OUTER, 9)
    u, v = np.linspace(INNER, OUTER, 21)[1:-1], 0.72
    lobes = unit_apex_lobes(u, edges)
    height = rng.normal(size=(lobes.shape[1] - 1, 5, 2))
    band = dict(
        signed_order=np.array([3, -3]),
        meridional_return=rng.normal(size=(len(height), 2, 3)),
        longitude_return=rng.normal(size=(2, 3)),
    )
    c = lobe_coefficients(height, band)
    mv = v * np.arange(1, 4)
    phases = np.r_[1, np.column_stack((np.cos(mv), np.sin(mv))).ravel()]
    physical = np.einsum("ui,imf,m->uf", lobes, c, phases)
    pairs = lobes[:, 1:] - lobes[:, :1]
    low = np.einsum("ui,imf,m->uf", pairs, height, phases[:5])
    high = np.einsum("ui,imf,m->uf", pairs, band["meridional_return"], phases[5:])
    high += lobes[:, :1] * (phases[5:] @ band["longitude_return"])
    np.testing.assert_allclose(physical, np.column_stack((low, high)), atol=3e-13)
    np.testing.assert_allclose(c.sum(0)[:5], 0, atol=2e-15)
    np.testing.assert_allclose(c.sum(0)[5:, -3:], band["longitude_return"], atol=2e-15)


def test_joint_fac_release_recovers_the_complete_independently_observed_field(
    evidence_packet, tmp_path
):
    """Separate releases do not replace their mutual field."""
    from joint_fac_switch import footprint_coverage, solve

    put, rng = evidence_packet, np.random.default_rng(8295)
    Bp, Bt = rng.normal(size=(8, 5)), rng.normal(size=(7, 5))
    P, T = Bp.T @ Bp, Bt.T @ Bt
    H = P + T
    U = rng.normal(size=(5, 2))
    U[3:] = 0
    sets = [[0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 3, 4]]
    X = np.zeros((4, 5, 2))
    for i, at in enumerate(sets):
        X[i, at] = np.linalg.solve(H[np.ix_(at, at)], -U[at])
    px, _ = put(
        "coords", dict(change=np.zeros((0, 0)), replaced=np.array([], int)), geometry_sha256="geo"
    )
    base, kid = put(
        "parent",
        dict(
            poloidal_work=P[:3, :3],
            toroidal_work=T[:3, :3],
            upper_work=U[:3],
            drives=np.eye(2),
            span_coefficients=X[0, None, :3],
            old_physical_currents=X[0, None, :2],
            current_coordinates=np.eye(3),
        ),
        rule=[8, 9, 32, 7],
        radial_sha256="shell",
        geometry_sha256="geo",
        solution_sha256="solution",
        candidate_sha256="grid",
        sources_sha256="retained-FAC",
    )
    ids = ["height", "longitude"]
    trials = []
    for i, name in enumerate(ids, 1):
        added = 2 + i
        path, _ = put(
            name,
            dict(
                poloidal_cross_work=P[:3, added : added + 1],
                toroidal_cross_work=T[:3, added : added + 1],
                span_coefficients=X[i, sets[i]][None],
            ),
            sources_sha256=name,
            step_sha256=kid,
            rule=[8, 9, 32, 7],
            radial_sha256="shell",
            geometry_sha256="geo",
            candidate_sha256="grid",
        )
        trials.append(path)
    RP, RT = rng.normal(size=(2, 9, 5))
    common = dict(families=ids, parent_sha256=kid, footprints_sha256="rings")
    pp, _ = put(
        "p",
        dict(source_work=P[None, 3:, 3:], volume_work=P[None, 3:, 3:], perimeter_V=RP[:, 3:]),
        **common,
    )
    tp, _ = put(
        "t",
        dict(indices=[0, 1], source_work=T[3:, 3:], volume_work=T[3:, 3:], perimeter_V=RT[:, 3:]),
        **common,
        radial_sha256="shell",
        test_order=16,
        total_shells=2,
    )
    rp, _ = put(
        "observed",
        dict(
            poloidal_V=RP[:, :3],
            native_toroidal_V=RT[:, :3],
            fixed_drive=[0.6, 0.8],
            apex_longitude_rad=np.arange(9.0),
            drives=np.eye(2),
        ),
        step_sha256=kid,
        radial_sha256="shell",
        native_rule=[8, 9, 32, 7],
        provenance={"ring_footprints": "rings"},
    )
    output = tmp_path / "coupled"
    solve(output, base, *trials, px, pp, rp, [tp])
    with np.load(output.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["span_coefficients"], X, atol=2e-15)
        np.testing.assert_allclose(a["old_physical_currents"], X[:, :2], atol=2e-15)
        np.testing.assert_allclose(a["retained_fac_coefficients"], X[:, 2:4], atol=2e-15)
        np.testing.assert_allclose(a["longitude_band_coefficients"], X[:, 4:], atol=2e-15)
        np.testing.assert_allclose(
            a["ring_poloidal_V"] + a["ring_toroidal_V"], (RP + RT) @ X, atol=2e-15
        )
        np.testing.assert_allclose(
            a["relaxed_added_work"], H[3:, 3:] - H[3:, :3] @ np.linalg.solve(H[:3, :3], H[:3, 3:])
        )
        np.testing.assert_allclose(a["projected_equations"][-1], 0, atol=2e-15)
        assert not np.allclose(X[-1], X[1] + X[2] - X[0])
    with pytest.raises(ValueError, match="every shell once"):
        solve(tmp_path / "duplicate", base, *trials, px, pp, rp, [tp, tp])

    # Independent physical test fields with two orientations at each
    # site. Their own energy is not inferred from their voltages.
    qp, qt = rng.normal(size=(len(Bp), 5)), rng.normal(size=(len(Bt), 5))
    wp, wt = qp.T @ Bp, qt.T @ Bt
    Gp, Gt = qp.T @ qp, qt.T @ qt
    unit = 2.7
    foot, gh = put(
        "matched",
        dict(endpoints=np.zeros((5, 2, 4)), centres=np.zeros((2, 4))),
        directions=["height", "longitude"],
        voltage_unit=unit,
        geometry_sha256="geo",
    )
    newp, _ = put(
        "p-tests",
        dict(
            circuit_cross_work=wp[:, 3:],
            circuit_work=Gp,
            circuit_volume_work=Gp,
            perimeter_V=unit * wp[:, 3:],
        ),
        families=ids,
        parent_sha256=kid,
        footprints_sha256=gh,
    )
    old_meta = dict(footprints_sha256=gh, sources_sha256="retained-FAC", geometry_sha256="geo")
    oldp, _ = put(
        "old-p",
        dict(original_work=wp[:, :2], original_patterns=np.eye(2), fac_work=wp[:, 2:3]),
        **old_meta,
    )
    oldt, _ = put(
        "old-t",
        dict(original_V=unit * wt[:, :2], fine_V=unit * wt[:, 2:3], drives=np.eye(2)),
        rule=[8, 9, 32, 7],
        step_sha256=kid,
        **old_meta,
    )
    newt, _ = put(
        "t-tests",
        dict(
            indices=[0, 1], perimeter_V=unit * wt[:, 3:], circuit_work=Gt, circuit_volume_work=Gt
        ),
        families=ids,
        parent_sha256=kid,
        radial_sha256="shell",
        footprints_sha256=gh,
        total_shells=2,
        test_order=7,
    )
    measured = tmp_path / "coverage"
    footprint_coverage(
        measured, output.with_suffix(".npz"), base, px, foot, newp, oldp, oldt, [newt]
    )
    with np.load(measured.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["poloidal_work_V"], unit * wp @ X, atol=3e-15)
        np.testing.assert_allclose(a["toroidal_work_V"], unit * wt @ X, atol=3e-15)
        Q = np.vstack((qp, qt))[:, 1:]  # Do not use the repeat control.
        for i, at in enumerate(sets):
            B = np.vstack((Bp, Bt))[:, at]
            remaining = Q - B @ np.linalg.lstsq(B, Q, rcond=None)[0]
            np.testing.assert_allclose(
                a["missing_test_gram"][i], remaining.T @ remaining, atol=3e-14
            )
            # Least field change that cancels every held-out circuit
            # and leaves all previously solved equations unchanged.
            target = np.vstack((np.zeros((len(at), 2)), -Q.T @ B @ X[i, at]))
            delta = np.linalg.lstsq(np.vstack((B.T, Q.T)), target, rcond=None)[0]
            np.testing.assert_allclose(a["required_energy_gram"][i], delta.T @ delta, atol=2e-14)


def test_crossed_poloidal_shell_and_current_refinement_bounds_the_direct_solve(
    evidence_packet, tmp_path
):
    """Cross three resolutions and compare with the full field solve."""
    from poloidal_degree_switch import cross_shell_work

    put, rng = evidence_packet, np.random.default_rng(79104)
    p1, p2, old, new = rng.normal(size=(4, 6, 3))
    U, R = rng.normal(size=(3, 2)), rng.normal(size=(4, 3))
    drive = np.array([1.0, -0.4])
    args = dict(apex_longitude_rad=[0.0, 1.0, 2.0, 3.0], drives=np.eye(2))
    step, sh = put("step", dict(toroidal_work=old.T @ old, upper_work=U, drives=np.eye(2)))
    poloidal, _ = put(
        "degrees",
        dict(degrees=[1, 2], poloidal_work_by_degree=[p1.T @ p1, p2.T @ p2]),
        reference_step_sha256=sh,
    )
    o, oh = put(
        "measurement",
        dict(
            poloidal_V=np.vstack((R / 3, [47, 93, -21])),
            refined_toroidal_V=np.vstack((R * 2 / 3, [3, 5, 7])),
            **args,
        ),
        rule=[8],
        step_sha256=sh,
    )
    S = np.array([[1.0, 0.0], [0.2, 1.0], [0.0, -0.4]])
    fields, _ = put(
        "fields",
        dict(
            field_coordinates=S,
            refined_toroidal_action=new.T @ (new @ S),
            toroidal_work_lower_bound=new[:2].T @ new[:2],
            fixed_drive=drive,
            **args,
        ),
        step_sha256=sh,
        rule=[8],
        observer_rule=[8],
        provenance={"observer": oh},
    )
    out = tmp_path / "crossed"
    cross_shell_work(out, step, poloidal, fields, o, cutoffs=[1, 2], sizes=[2, 3])
    with np.load(out.with_suffix(".npz")) as a:
        for i, (ell, n, measured) in enumerate(a["cases"]):
            P = np.vstack((p1, p2)) if ell == 2 else p1
            native, refined = [np.vstack((P[:, :n], B[:, :n])) for B in (old, new)]
            Y = S[:n, :measured]
            assert measured == n - 1
            expected = -np.linalg.solve(native.T @ native, U[:n])
            actual = -np.linalg.solve(refined.T @ refined, U[:n])
            x0, x1 = [
                Y @ np.linalg.solve((B @ Y).T @ (B @ Y), -Y.T @ U[:n]) for B in (native, refined)
            ]
            np.testing.assert_allclose(
                a["current_rates"][i, :, :n], [expected, x0, x1], atol=1e-12
            )
            np.testing.assert_array_equal(a["current_rates"][i, :, n:], 0)
            np.testing.assert_allclose(a["circuit_V"][i], R[:, :n] @ np.array([expected, x0, x1]))
            err = (R[:, :n] @ actual - a["full_voltage_centre_V"][i]) @ drive
            W, D = a["site_gram"][i], a["drive_gram"][i]
            for q in rng.normal(size=(8, 4)):
                assert (q @ err) ** 2 <= (q @ W @ q) * (drive @ D @ drive) + 1e-13


def test_field_cutoff_and_band_release_match_direct_physical_solve(evidence_packet, tmp_path):
    """Cross field degrees with tied and independent current bands."""
    from poloidal_degree_switch import solve

    put = evidence_packet
    # The parent carries an additional localized FAC. The other
    # columns are two longitude bands of one closed response.
    C = np.vstack((np.eye(3), [0.6, 0, 0]))
    rng = np.random.default_rng(5176)
    p, q, t = rng.normal(size=(3, 7, 4))
    grams = np.stack((p.T @ p, q.T @ q))
    upper = np.array([[-1.0], [0], [0]])
    response, wh = put(
        "bands", dict(equation_direction=C[:3, 1:], drives=[[1]], band_ends=[8, 80])
    )
    field, _ = put(
        "spectra",
        dict(original_currents=np.eye(3), degrees=[1, 2], source_work=grams, volume_work=grams),
        candidate_sha256="grid",
        sources_sha256="FAC",
    )
    step, _ = put(
        "all",
        dict(
            current_coordinates=C,
            drives=[[1]],
            upper_work=upper,
            poloidal_work=C.T @ grams.sum(0) @ C,
            toroidal_work=(t @ C).T @ (t @ C),
            span_coefficients=np.zeros((1, 3, 1)),
            old_physical_currents=np.zeros((1, 3, 1)),
        ),
        geometry_sha256="trace",
        solution_sha256="forcing",
        sources_sha256="FAC",
        rule=[1, 2, 3, 4],
        radial_sha256="radial",
        candidate_sha256="grid",
        response_sha256=wh,
    )
    coord, _ = put(
        "coords",
        dict(replaced=np.array([], int), change=np.empty((3, 0))),
        geometry_sha256="trace",
    )
    solve(tmp_path / "sweep", field, step, step, coord, [1, 2], band_response=response)
    with np.load(tmp_path / "sweep.npz") as result:
        np.testing.assert_array_equal(
            result["cases"], [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]]
        )
        for (degree, count), source in zip(
            result["cases"], result["source_coefficients"], strict=True
        ):
            if count == 2:
                trial = np.column_stack((C[:, 0], C[:, 1] + C[:, 2]))
            else:
                trial = C[:, :count]
            B = np.vstack((t, p) if degree == 1 else (t, p, q)) @ trial
            expected = trial @ np.linalg.solve(B.T @ B, -upper[:count])
            np.testing.assert_allclose(source, expected, atol=2e-15)


def test_known_response_sources_do_not_require_their_field_tests(evidence_packet):
    """Source coordinates agree before and after independent testing."""
    from shared_fac_coverage import trial_coordinates

    packet = evidence_packet
    C = np.array([[1.0, 0], [0, 2.0], [0, 1.0]])
    parent, eq_hash = packet(
        "parent", dict(current_coordinates=C), step_sha256="initial", candidate_sha256="candidate"
    )
    w, w_hash = packet(
        "W",
        dict(equation_direction=[[2.0], [-1.0]]),
        equations_sha256=eq_hash,
        step_sha256="initial",
    )
    full, _ = packet(
        "tested",
        dict(current_coordinates=np.column_stack((C, [2.0, -1.0, 0.0]))),
        step_sha256="re-solved",
        candidate_sha256="candidate",
    )
    step = dict(sha256="re-solved", step_sha256="initial", response_sha256=w_hash)
    early, a = trial_coordinates(step, parent, {}, w)
    tested, b = trial_coordinates(step, full, {})
    assert a == b
    np.testing.assert_array_equal(early, tested)
    other, other_id = packet(
        "other",
        dict(equation_direction=[[2.0], [-1.0]]),
        step_sha256="other trial",
        candidate_sha256="candidate",
    )
    crossed = dict(step, response_sha256=other_id, response_selection_step_sha256="other trial")
    np.testing.assert_array_equal(trial_coordinates(crossed, parent, {}, other)[0], tested)


def test_wider_fac_audit_measures_omitted_equations_on_both_solutions(evidence_packet, tmp_path):
    """Zero selected FAC work must not hide nonzero unselected work."""
    from apex_height_work import height_profiles
    from scripts.tools.observe_coupled_fields import INNER, OUTER
    from shared_fac_coverage import balance

    packet = evidence_packet
    edges = [INNER, 1.08, 1.20, 1.27, 1.39, OUTER]
    _, added, _, _ = height_profiles(np.asarray(edges))
    selected = np.eye(3 * len(added))[:, :2]
    fac, fkey = packet("fac", {"contrast_currents": selected.reshape(len(added), 3, 2)})
    solution, key = packet("geometry", {}, apex_edges=edges, voltage_unit=4 * np.pi)
    rng = np.random.default_rng(814)
    initial = rng.normal(size=(2, len(selected)))
    initial[:, :2] = 0
    residual = np.vstack((initial, initial / 2))
    poloidal = rng.normal(size=residual.shape)
    toroidal = residual - poloidal
    basis = np.eye(4)
    T = np.diag([1.0, 3.0, 5.0, 2.0])
    g = np.eye(2)
    field, skey = packet(
        "step",
        dict(
            span_coefficients=np.stack((basis[:, :2], basis[:, 2:])),
            toroidal_work=T,
            fine_toroidal_action=selected.T @ toroidal.T,
            drives=g,
        ),
        solution_sha256=key,
        sources_sha256=fkey,
        geometry_sha256="manufactured",
        rule=[8, 1, 8, 4],
    )
    observer, _ = packet("observer", dict(drives=g, fixed_drive=[1.0, -0.5]), step_sha256=skey)
    green, gkey = packet(
        "green", dict(source_work=T, volume_work=T, solve_work=T), step_sha256=skey
    )
    (tmp_path / "parts").mkdir()
    packet(
        "parts/p0",
        dict(work=poloidal, indices=[0]),
        count=1,
        component="poloidal",
        field_sha256=gkey,
        step_sha256=skey,
    )
    args = (tmp_path / "balance", solution, field, fac, observer, green, tmp_path / "parts")
    with pytest.raises(ValueError, match="whole gap"):
        balance(*args)
    for i, weight in enumerate((0.25, 0.75)):
        packet(
            f"parts/s{i}",
            dict(indices=[i], work=weight * toroidal, energy=weight * T),
            count=2,
            component="toroidal",
            rule=[8, 1, 8, 4],
            step_sha256=skey,
        )
    balance(*args)
    with np.load(tmp_path / "balance.npz") as result:
        np.testing.assert_allclose(result["before"], initial, atol=5e-16)
        np.testing.assert_allclose(result["after"], initial / 2, atol=5e-16)
        mean = result["mean_pair_component_V"].sum(axis=1)
        np.testing.assert_allclose(
            mean, 2 * residual[:, ::3].reshape(2, 2, -1).swapaxes(1, 2), atol=1e-15
        )
        np.testing.assert_allclose(result["norm"][1], result["norm"][0] / 2)
        assert np.all(result["norm"] > 0)
        np.testing.assert_allclose(result["squared_norm_by_order"].sum(-1), result["norm"] ** 2)
        previous, current = result["work_gram_by_cell_and_order"]
        np.testing.assert_allclose(current, previous / 4, atol=1e-15)
        G = current.sum(axis=(0, 1))
        drive = result["fixed_drive"]
        np.testing.assert_allclose(drive @ G @ drive, result["norm"][1, -1] ** 2)
        for name in ("selected_equations", "selected_toroidal_replay", "toroidal_energy_replay"):
            np.testing.assert_allclose(result[name], 0, atol=5e-16)


def test_releasing_closed_facs_recovers_field_energy_and_each_current_equation(
    evidence_packet, tmp_path
):
    """An undriven FAC pair responds through mutual work."""
    from shared_fac_coverage import source_side_switch
    from shared_switch_work import closed_fac_switch

    packet = evidence_packet
    rng = np.random.default_rng(218)
    fields = rng.normal(size=(2, 8, 4))
    p, t = [B.T @ B for B in fields]
    C = np.array([[1.3, 0.4, 0], [-0.25, 0.9, 0.7], [0, 1.2, 0]])
    force = np.vstack((np.eye(2), np.zeros((2, 2))))
    P, T = C.T @ p[:3, :3] @ C, C.T @ t[:3, :3] @ C
    X = np.linalg.solve(P + T, -C.T @ force[:3])
    baseline = C @ X
    ir = np.array([], dtype=int)
    coord, ck = packet(
        "coordinates", dict(change=np.zeros((2, 0)), replaced=ir), geometry_sha256="g"
    )
    factor, _ = packet(
        "factor",
        dict(scale=np.ones(2), factor=np.eye(2), replaced=ir),
        coordinates_sha256=ck,
        solution_sha256="physical",
        voltage_unit=2.5,
    )
    rates, rid = packet(
        "rates",
        dict(offsets=[0, 1], source_radii=[1.25], equation_candidate=C[:2, :1]),
        radial_sha256="rule",
    )
    prior, kid = packet(
        "previous",
        dict(
            paths=[0],
            drives=np.eye(2),
            upper_work=C.T @ force[:3],
            span_coefficients=X[None],
            old_physical_currents=baseline[None, :2],
            old_toroidal_action=(t[:3, :3] @ C)[:2],
            fine_toroidal_action=(t[:3, :3] @ C)[2:],
            poloidal_work=P,
            toroidal_work=T,
            basis_poloidal_V=np.zeros((1, 3)),
            basis_toroidal_V=np.zeros((1, 3)),
        ),
        geometry_sha256="g",
        solution_sha256="physical",
        sources_sha256="previous-pair",
        preparation_sha256="base",
        radial_sha256="rule",
        rule=[9, 5, 12, 4],
    )
    eq, _ = packet(
        "equations",
        dict(current_coordinates=C, poloidal_current_action=p[:3, :3] @ C, applied=force[:3]),
        step_sha256=kid,
        candidate_sha256=rid,
    )
    sources, sid = packet(
        "sources",
        dict(contrast_currents=np.eye(2).reshape(1, 2, 2), drives=np.eye(2)),
        retained_FAC_count=1,
        step_sha256=kid,
        retained_FACs_sha256="previous-pair",
    )
    gp, gid = packet(
        "green",
        dict(
            source_work=p[None, 2:, 2:],
            source_dual=fields[0, None, :, 2:],
            source_radii=[1.25],
            volume_work=p[None, 2:, 2:],
            perimeter_work=np.zeros((1, 2)),
            paths=[0],
        ),
        candidate_sha256=rid,
        directions_sha256=sid,
    )
    ps, _ = packet(
        "p0",
        dict(indices=[0], replaced=ir, work=p[:2, 2:]),
        component="poloidal",
        field_sha256=gid,
    )
    ts, _ = packet(
        "t0",
        dict(
            indices=[0],
            work=t[-1:, -1:],
            volume_work=t[-1:, -1:],
            perimeter_work=np.zeros((1, 1)),
            old_current_action=t[:2, -1:],
            fine_current_action=t[2:, -1:],
            physical_source_replay=[[0]],
        ),
        preparation_sha256="base",
        response_sha256=sid,
        rule=[9, 5, 12, 4],
        radial_sha256="rule",
        total_shells=1,
    )
    audit, _ = packet(
        "audit",
        dict(poloidal=baseline.T @ p[:3, 2:], toroidal=baseline.T @ t[:3, 2:]),
        step_sha256=kid,
    )
    step, tested = tmp_path / "solve", tmp_path / "individual"
    closed_fac_switch(
        step, tested, prior, eq, sources, gp, rates, factor, coord, audit, [ps], [ts]
    )
    exact = np.linalg.solve(p + t, -force)
    with np.load(step.with_suffix(".npz")) as solved, np.load(tested.with_suffix(".npz")) as check:
        np.testing.assert_allclose(solved["old_physical_currents"][-1], exact[:2], atol=2e-14)
        np.testing.assert_allclose(solved["fine_coefficients"][-1], exact[2:], atol=2e-14)
        np.testing.assert_allclose(
            solved["magnetic_work"][-1], exact.T @ (p + t) @ exact, atol=2e-14
        )
        np.testing.assert_allclose(
            solved["reciprocal_FAC_work"], solved["independent_FAC_work"], atol=2e-14
        )
        np.testing.assert_allclose(check["current_equation_residual"][-1], 0, atol=2e-14)
    # Independently reconstruct the cross work from the original
    # physical fields, not the integrated current-equation rows.
    response, vk = packet("response", dict(equation_direction=C[:2, 1:2]))
    direction, dk = packet("direction", dict(equation_direction=C[:2, 2:]))
    initial, search = tmp_path / "initial", tmp_path / "added"
    initial.mkdir()
    search.mkdir()
    raw = fields[0, :, :2] @ C[:2]
    packet(
        "initial/p0",
        dict(old_df=raw[None, :, :2], radii=[1.25]),
        candidate_sha256=rid,
        response_sha256=vk,
    )
    packet(
        "added/p0",
        dict(direction_df=raw[None, :, 2:], radii=[1.25]),
        direction_sha256=dk,
        radial_sha256="rule",
    )
    independent = tmp_path / "from-sources"
    source_side_switch(
        independent,
        prior,
        eq,
        sources,
        gp,
        rates,
        response,
        coord,
        initial,
        [(direction, search)],
        [ts],
    )
    with np.load(independent.with_suffix(".npz")) as result:
        np.testing.assert_allclose(result["poloidal_cross_work"], C.T @ p[:3, -1:], atol=2e-14)
        np.testing.assert_allclose(result["old_physical_currents"][-1], exact[:2], atol=2e-14)
        np.testing.assert_allclose(result["fine_coefficients"][-1], exact[2:], atol=2e-14)
        # Observers can reconstruct these currents from their physical
        # coordinates without borrowing the full equation audit.
        currents = result["current_coordinates"] @ result["span_coefficients"]
        np.testing.assert_allclose(currents[:, :2], result["old_physical_currents"], atol=2e-14)
        np.testing.assert_allclose(currents[:, 2:], result["fine_coefficients"], atol=2e-14)

    # A separately stored longitude return is still a full physical
    # source: compute its cross field with the old FAC, release both,
    # and observe a signed sum of their solved fluxes.
    band, band_id = packet(
        "separate-band",
        dict(work_on_parent_V=1.6 * np.stack((p[-1:, :3] @ baseline, t[-1:, :3] @ baseline))),
        step_sha256=kid,
        voltage_unit=1.6,
    )
    retained_green, _ = packet(
        "retained-green",
        dict(current_df=fields[0, None, :, 2:3], source_radii=[1.25]),
        directions_sha256="previous-pair",
        candidate_sha256=rid,
    )
    new_green, _ = packet(
        "band-green",
        dict(
            source_dual=fields[0, None, :, -1:],
            source_work=p[None, -1:, -1:],
            source_radii=[1.25],
            paths=[0],
            perimeter_work=[[0.31]],
        ),
        step_sha256=kid,
        candidate_sha256=rid,
        directions_sha256=band_id,
        geometry_sha256="g",
    )
    with np.load(ts) as sh:
        rows = dict(sh)
    rows.update(perimeter_work=[[-0.12]], fine_current_action=t[2:3, -1:])
    shell, _ = packet(
        "band-shell",
        rows,
        response_sha256=band_id,
        preparation_sha256="base",
        rule=[9, 5, 12, 4],
        radial_sha256="rule",
        total_shells=1,
    )
    new = tmp_path / "new-band-solve"
    source_side_switch(
        new,
        prior,
        eq,
        band,
        new_green,
        rates,
        response,
        coord,
        initial,
        [(direction, search)],
        [shell],
        retained_green=retained_green,
    )
    with np.load(new.with_suffix(".npz")) as a:
        rebuilt = np.vstack(
            (
                a["old_physical_currents"][-1],
                a["retained_fac_coefficients"][-1],
                a["longitude_band_coefficients"][-1],
            )
        )
        np.testing.assert_allclose(rebuilt, exact, atol=2e-14)
        np.testing.assert_allclose(
            a["reciprocal_parent_work_V"], a["independent_parent_work_V"], atol=2e-14
        )
        np.testing.assert_allclose(
            (a["native_poloidal_V"] + a["native_toroidal_V"])[-1],
            1.6 * (0.31 - 0.12) * exact[-1:],
            atol=2e-14,
        )

    # Freeze those physical FACs and the applied load. Change only
    # the toroidal field energy; compare to a second dense solution.
    rule = [7, 5, 12, 4]
    tscale = 0.7
    x2 = np.linalg.solve(P + tscale * T, -C.T @ force[:3])
    with np.load(prior) as k:
        trial = dict(k)
    trial.update(
        toroidal_work=tscale * T,
        span_coefficients=x2[None],
        old_physical_currents=(C @ x2)[None, :2],
    )
    control, cid = packet(
        "changed-field",
        trial,
        geometry_sha256="g",
        solution_sha256="physical",
        sources_sha256="previous-pair",
        preparation_sha256="base",
        radial_sha256="rule",
        rule=rule,
    )
    with np.load(eq) as a:
        checked, _ = packet("control-equations", dict(a), step_sha256=cid, candidate_sha256=rid)
    with np.load(ts) as shell:
        rescaled = {k: shell[k] if k == "indices" else tscale * shell[k] for k in shell}
    ts2, _ = packet(
        "control-shell",
        rescaled,
        preparation_sha256="base",
        response_sha256=sid,
        total_shells=1,
        radial_sha256="rule",
        rule=rule,
    )
    out = tmp_path / "frozen-source-control"
    source_side_switch(
        out,
        control,
        checked,
        sources,
        gp,
        rates,
        response,
        coord,
        initial,
        [(direction, search)],
        [ts2],
        selection_equations=eq,
    )
    with np.load(out.with_suffix(".npz")) as a:
        currents = np.vstack((a["old_physical_currents"][-1], a["fine_coefficients"][-1]))
        np.testing.assert_allclose(currents, np.linalg.solve(p + tscale * t, -force), atol=2e-14)

    # The same selected FAC is still a physical current if we also
    # allow an extra original-current response. Its work on that
    # response is computed, not copied from the smaller trial.
    selected, _ = packet(
        "selection-on-smaller-trial",
        dict(
            current_coordinates=C[:, :2],
            poloidal_current_action=p[:3, :3] @ C[:, :2],
            applied=force[:3],
        ),
        step_sha256=kid,
        candidate_sha256=rid,
    )
    crossed = tmp_path / "crossed"
    source_side_switch(
        crossed,
        control,
        checked,
        sources,
        gp,
        rates,
        response,
        coord,
        initial,
        [(direction, search)],
        [ts2],
        selection_equations=selected,
    )
    with np.load(crossed.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["poloidal_cross_work"], C.T @ p[:3, -1:], atol=2e-14)
        np.testing.assert_allclose(
            np.vstack((a["old_physical_currents"][-1], a["fine_coefficients"][-1])),
            np.linalg.solve(p + tscale * t, -force),
            atol=2e-14,
        )


def test_field_resolution_defect_is_the_full_change_of_current_equations(
    evidence_packet, tmp_path
):
    """Changed field work must be tested on every current."""
    from shared_switch_work import toroidal_field_defect

    packet = evidence_packet
    rng = np.random.default_rng(931)
    B, A, D = rng.normal(size=(3, 7, 4))
    P, T, refined = B.T @ B, A.T @ A, D.T @ D
    C = rng.normal(size=(4, 3))
    force = rng.normal(size=(4, 2))
    force[-1] = 0  # The closed FAC has no applied upper-boundary work.
    X = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ force)
    physical = C @ X
    rates, sid = packet(
        "solved",
        dict(
            drives=np.eye(2),
            toroidal_work=C.T @ T @ C,
            span_coefficients=X[None],
            old_toroidal_action=(T @ C)[:-1],
            fine_toroidal_action=(T @ C)[-1:],
        ),
        rule=[8, 5, 12, 4],
        radial_sha256="same shells",
        preparation_sha256="sources",
    )
    eq, _ = packet(
        "tested",
        dict(current_coordinates=C, current_equation_residual=(force + (P + T) @ physical)[None]),
        step_sha256=sid,
    )
    field = D @ physical

    def shell(name, rule):
        return packet(
            name,
            dict(
                indices=[0],
                work=physical.T @ (refined @ physical),
                volume_work=field.T @ field,
                old_current_action=(refined @ physical)[:-1],
                fine_current_action=(refined @ physical)[-1:],
                perimeter_work=np.ones((1, 2)),
                physical_source_replay=np.zeros((2, 2)),
            ),
            rule=rule,
            total_shells=1,
            radial_sha256="same shells",
            preparation_sha256="sources",
            response_sha256=sid,
        )[0]

    out = tmp_path / "mesh-effect"
    toroidal_field_defect(out, rates, eq, [shell("fine", [16, 5, 12, 4])])
    with np.load(out.with_suffix(".npz")) as z:
        new_residual = force + (P + refined) @ physical
        np.testing.assert_allclose(z["natural_equation_residual"], new_residual, atol=2e-14)
        np.testing.assert_allclose(z["trial_equation_change"], C.T @ new_residual, atol=2e-14)
        np.testing.assert_allclose(z["source_work_replay"], 0, atol=2e-14)
        np.testing.assert_allclose(z["source_work"], field.T @ field, atol=2e-14)
    with pytest.raises(ValueError, match="only the meridional"):
        toroidal_field_defect(out, rates, eq, [shell("changed-longitudes", [16, 6, 14, 4])])


def test_freeing_displaced_current_pairs_leaves_central_circuit_independent(
    evidence_packet, tmp_path
):
    """Check nested magnetic work without fitting any voltage."""
    from compact_current_complement import compare

    packet = evidence_packet
    rng = np.random.default_rng(297)
    nold, n = 8, 3
    B, A = rng.normal(size=(2, 15, 10))  # two independent physical field components
    P, T = B.T @ B, A.T @ A
    C = rng.normal(size=(10, n))
    applied = np.zeros((10, 2))
    applied[5:7] = rng.normal(size=(2, 2))
    upper = C.T @ applied
    parent_rate = np.linalg.solve(C.T @ (P + T) @ C, -upper)
    ids = np.arange(5)
    units = np.eye(10)[:, ids]
    physical = np.eye(nold)
    physical[5:7, -1] = [0.5, -0.25]  # signed storage of the last original current
    coords, _ = packet("signed", dict(change=physical[:, -1:], replaced=[nold - 1]))
    _, initial = packet(
        "bisected-apex-switch-20261125", {}, difference_work={"coordinates": str(coords)}
    )
    solution, sid = packet("physical", {}, baseline_sha256=initial, voltage_unit=8.0)
    paths = [0, 3, 7]
    lp, lt = rng.normal(size=(2, len(paths), 10))
    step, kid = packet(
        "parent",
        dict(
            paths=paths,
            drives=np.eye(2),
            upper_work=upper,
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            span_coefficients=parent_rate[None],
            old_toroidal_action=(T @ C)[:nold],
            old_physical_currents=(physical @ C[:nold] @ parent_rate)[None],
            fine_coefficients=(C[nold:] @ parent_rate)[None],
            basis_poloidal_V=8 * lp @ C,
            basis_toroidal_V=8 * lt @ C,
        ),
        solution_sha256=sid,
        radial_sha256="radii",
        rule=[4, 2, 8, 4],
        sources_sha256="fac",
        geometry_sha256="geo",
    )
    equations, _ = packet(
        "equations",
        dict(
            current_coordinates=C,
            poloidal_current_action=P @ C,
            applied=applied,
            current_equation_residual=(applied + (P + T) @ C @ parent_rate)[None],
        ),
        step_sha256=kid,
        candidate_sha256="green nodes",
        original_current_count=nold,
    )
    green, _ = packet(
        "green",
        dict(
            work=(B @ units).T @ (B @ units),
            volume_work=units.T @ P @ units,
            perimeter_work=lp @ units,
            current_indices=ids,
            paths=paths,
        ),
        solution_sha256=sid,
        grid_sha256="green nodes",
    )
    shell, _ = packet(
        "shell",
        dict(
            work=(A @ units).T @ (A @ units),
            volume_work=units.T @ T @ units,
            perimeter_work=lt @ units,
            current_indices=ids,
            paths=paths,
            shells=[0],
        ),
        solution_sha256=sid,
        rule=[4, 2, 8, 4],
        radial_sha256="radii",
        total_shells=1,
    )
    out = tmp_path / "result"
    compare(out, solution, step, equations, green, [shell])
    with np.load(out.with_suffix(".npz")) as z:
        for i, added in enumerate(([], [1, 2, 3, 4], list(ids))):
            trial = np.column_stack((C, units[:, added]))
            fields = np.vstack((B @ trial, A @ trial))
            rate = trial @ np.linalg.solve(fields.T @ fields, -trial.T @ applied)
            np.testing.assert_allclose(
                z["old_physical_currents"][i], physical @ rate[:nold], atol=1e-13
            )
            np.testing.assert_allclose(z["fine_coefficients"][i], rate[nold:], atol=1e-13)
            np.testing.assert_allclose(z["native_poloidal_V"][i], 8 * lp @ rate, atol=1e-13)
            np.testing.assert_allclose(z["native_toroidal_V"][i], 8 * lt @ rate, atol=1e-13)
            np.testing.assert_allclose(z["residual_V"][i], 8 * ((P + T) @ rate)[ids], atol=1e-12)
            np.testing.assert_allclose(
                z["missing_magnetic_work"][i],
                z["magnetic_work"][i] - z["magnetic_work"][0],
                atol=1e-13,
            )
        assert np.linalg.norm(z["residual_V"][1, 0]) > 0.01
        np.testing.assert_allclose(z["residual_V"][-1], 0, atol=1e-12)
    with pytest.raises(ValueError, match="exactly once"):
        compare(out, solution, step, equations, green, [shell, shell])


def test_joining_measured_responses_recovers_the_full_magnetic_solution(evidence_packet, tmp_path):
    """Work on both trial fields determines their joint equilibrium."""
    from shared_switch_work import join_responses

    packet = evidence_packet
    rng = np.random.default_rng(812)
    # Three original currents, one additional closed FAC, two drives.
    fields = rng.normal(size=(2, 7, 4))
    P, T = fields.transpose(0, 2, 1) @ fields
    force = np.vstack((rng.normal(size=(3, 2)), np.zeros((1, 2))))
    traces = rng.normal(size=(2, 2, 4))
    coord, cid = packet("coords", dict(change=np.zeros((3, 0)), replaced=np.array([], dtype=int)))
    factor, _ = packet(
        "factor",
        dict(scale=np.ones(3), factor=np.eye(3), replaced=np.array([], dtype=int)),
        coordinates_sha256=cid,
        solution_sha256="physical",
    )

    def trial(name, C, *, sources="physical FAC", ntests=4):
        G, K = C.T @ P @ C, C.T @ T @ C
        X = np.linalg.solve(G + K, -C.T @ force)
        step, sid = packet(
            name,
            dict(
                paths=[0, 3],
                drives=np.eye(2),
                span_coefficients=X[None],
                old_physical_currents=(C[:3] @ X)[None],
                poloidal_work=G,
                toroidal_work=K,
                upper_work=C.T @ force,
                old_toroidal_action=(T @ C)[:3],
                fine_toroidal_action=(T @ C)[3:ntests],
                basis_poloidal_V=traces[0] @ C,
                basis_toroidal_V=traces[1] @ C,
            ),
            solution_sha256="physical",
            geometry_sha256="geometry",
            sources_sha256=sources,
            radial_sha256="radii",
            preparation_sha256="initial",
            rule=[9, 5, 12, 4],
        )
        eq, _ = packet(
            name + "-eq",
            dict(
                current_coordinates=C[:ntests],
                applied=force[:ntests],
                poloidal_current_action=(P @ C)[:ntests],
            ),
            step_sha256=sid,
            candidate_sha256="candidate",
        )
        return step, eq

    left = np.array([[1, 0, 0.2], [0, 1, 0], [0, 0, 0], [0, 0, 1.1]])
    a = trial("one", left)
    b = trial("two", np.array([[1, 0.2, 0], [0, 0, 0.1], [0, 0, 1], [0, 1.1, 0]]))
    state, equations = tmp_path / "combined", tmp_path / "work"
    join_responses(state, equations, *a, *b, factor, coord, (2, 3))
    exact = np.linalg.solve(P + T, -force)
    with np.load(state.with_suffix(".npz")) as z, np.load(equations.with_suffix(".npz")) as w:
        currents = np.vstack((z["old_physical_currents"][-1], z["fine_coefficients"][-1]))
        np.testing.assert_allclose(currents, exact, atol=3e-14)
        np.testing.assert_allclose(z["magnetic_work"][-1], exact.T @ (P + T) @ exact, atol=3e-14)
        for i, field in enumerate(("poloidal", "toroidal")):
            np.testing.assert_allclose(
                z["native_" + field + "_V"][-1], traces[i] @ exact, atol=3e-14
            )
            np.testing.assert_allclose(z[field + "_mutual_replay"], 0, atol=3e-14)
        np.testing.assert_allclose(w["current_equation_residual"][-1], 0, atol=3e-14)
    with pytest.raises(ValueError, match="FACs are already free"):
        join_responses(state, equations, *a, *b, factor, coord, (1, 2))

    # The earlier trial has no FAC test row. The present FAC column
    # also carries an original current and is not unit-normalized.
    same = dict(geometry_sha256="geometry", solution_sha256="physical", candidate_sha256="c")
    density = np.array([[[1.0]], [[-1.0]]])
    earlier, eid = packet(
        "early-facs", dict(apex_edges=[1, 2], fine_currents=density[..., :0]), **same
    )
    present, pid = packet(
        "new-facs",
        dict(apex_edges=[1, 2], fine_currents=density),
        retained_FACs_sha256=eid,
        retained_FAC_count=0,
        **same,
    )
    direction = np.array([0, 0.1, 1, 0])
    a = trial("later", left, sources=pid)
    b = trial("earlier", direction[:, None], sources=eid, ntests=3)
    state, equations = tmp_path / "nested", tmp_path / "nested-work"
    with pytest.raises(ValueError, match="identical physical sources"):
        join_responses(state, equations, *a, *b, factor, coord, (0, 1))
    join_responses(
        state, equations, *a, *b, factor, coord, (0, 1), fac_families=(earlier, present)
    )
    with np.load(state.with_suffix(".npz")) as z, np.load(equations.with_suffix(".npz")) as w:
        np.testing.assert_allclose(w["poloidal_current_action"][:, -1], P @ direction, atol=3e-14)
        np.testing.assert_allclose(
            z["fine_toroidal_action"][:, -1], (T @ direction)[3:], atol=3e-14
        )
        currents = np.vstack((z["old_physical_currents"][-1], z["fine_coefficients"][-1]))
        np.testing.assert_allclose(currents, exact, atol=3e-14)
        np.testing.assert_allclose(w["current_equation_residual"][-1], 0, atol=3e-14)


def test_geographic_pair_rows_recover_forward_fields_on_the_same_circuits(
    evidence_packet, tmp_path
):
    """Signed voltages follow their paths and include all shells."""
    from apex_perimeter_check import pair_observer

    packet = evidence_packet
    rng = np.random.default_rng(319)
    currents = rng.normal(size=(2, 3, 2))
    edges = [1.1, 1.3, 1.5]
    sources, sid = packet("sources", dict(contrast_currents=currents, apex_edges=edges))
    # Two paths and two components, deliberately stored in a different
    # path order by the independent forward observer.
    field = rng.normal(size=(2, 2, 2, 6))  # shell, path, component, FAC
    forward = field.sum(0) @ currents.reshape(6, 2)
    fine_t = rng.normal(size=(2, 6))  # one new T cutoff on path 3 only
    fine_forward = np.stack((forward[0, 0], fine_t.sum(0) @ currents.reshape(6, 2)))
    obs, _ = packet(
        "forward",
        dict(
            cases=[[7, 9, 9], [3, 9, 9], [3, 9, 11]], fine_source_V=[*forward[::-1], fine_forward]
        ),
        sources_sha256=sid,
        geometry_sha256="g",
        solution_sha256="s",
    )
    parts = []
    for j, component in enumerate(("poloidal", "toroidal")):
        for i in (1, 0):
            path, _ = packet(
                f"{component}{i}",
                dict(
                    contrast_V=field[i, :, j],
                    indices=[i],
                    paths=[3, 7],
                    apex_edges=edges,
                    fine_profiles=[1, 3],
                    coarse_profiles=[0, 1],
                ),
                component=component,
                subdomains=2,
                current_order=1,
                degree=9,
                source_quadrature=[6, 16],
                radial_order=4,
                reference_sha256="r",
                solution_sha256="s",
            )
            parts.append(path)
    out = tmp_path / "voltages"
    pair_observer(out, sources, obs, parts)
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["contrast_V"], field.sum(0))
        np.testing.assert_allclose(a["selected_V"], a["forward_V"])
    with pytest.raises(ValueError, match="radial rule once"):
        pair_observer(out, sources, obs, parts[:-1] + parts[-2:-1])
    for i in range(2):
        path, _ = packet(
            f"fine-T{i}",
            dict(
                contrast_V=[fine_t[i]],
                indices=[i],
                paths=[3],
                apex_edges=edges,
                fine_profiles=[1, 3],
                coarse_profiles=[0, 1],
            ),
            component="toroidal",
            subdomains=2,
            current_order=1,
            degree=11,
            source_quadrature=[6, 16],
            radial_order=4,
            reference_sha256="r",
            solution_sha256="s",
        )
        parts.append(path)
    with pytest.raises(ValueError, match="Specify the poloidal and toroidal cutoffs"):
        pair_observer(out, sources, obs, parts)
    cases = [[3, 9, 11], [7, 9, 9], [3, 9, 9]]
    out = tmp_path / "mixed-degree-voltages"
    pair_observer(out, sources, obs, parts, cases=cases)
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_array_equal(a["cases"], cases)
        np.testing.assert_allclose(a["contrast_V"][0, 0], a["contrast_V"][2, 0])
        np.testing.assert_allclose(a["contrast_V"][0, 1], fine_t.sum(0))
        np.testing.assert_allclose(a["selected_V"], a["forward_V"])


def test_geographic_observer_keeps_longitude_returns_and_free_amplitudes(
    evidence_packet, tmp_path
):
    """Integrate Fourier fields with free currents on two trials."""
    from apex_perimeter_check import band_observer, observe_shared_rates

    pack = evidence_packet
    geo = dict(solution_sha256="solution", geometry_sha256="geometry")
    edges = [1, 1.25, 1.5]
    drives = np.eye(2)
    v = 2 * np.pi * np.arange(32) / 32
    phases = np.stack((np.ones_like(v), np.cos(v), np.sin(v), np.cos(2 * v), np.sin(2 * v)))
    # Sample both meridional profiles and the longitudinal return.
    field = np.random.default_rng(719).normal(
        size=(2, 2, 3, len(v))
    )  # path, P/T, profile, longitude
    work = field @ phases.T / len(v)
    rows = np.concatenate((work[:, :, 0, 1:], work[:, :, 1:].reshape(2, 2, -1)), axis=-1)
    low = np.array([[2, 1, -1], [-1, 0, 3]])[..., None]
    retained, rid = pack("retained", dict(fine_currents=low, apex_edges=edges), **geo)
    modes = np.array([-2, 2])  # deliberately not in packed phase order
    mer = np.array([[[1.0, 2.0], [-1.0, 4.0]], [[2.0, 3.0], [3.0, -2.0]]])
    lon = np.array([[-4.0, 3.0], [0.0, 2.0]])
    band, bid = pack(
        "band",
        dict(
            signed_order=modes,
            meridional_return=mer,
            longitude_return=lon,
            drives=drives,
            apex_edges=edges,
        ),
        **geo,
    )
    low_density = low[..., 0] @ phases[:3]
    high_phase = np.stack((np.sin(2 * v), np.cos(2 * v)))
    high_density = np.einsum("imf,mv->ifv", np.concatenate((lon[None], mer)), high_phase)
    low_V = np.einsum("pciv,iv->pc", field[:, :, 1:], low_density)[..., None] / len(v)
    high_V = np.einsum("pciv,ifv->pcf", field, high_density) / len(v)
    cases = [[7, 4, 4], [3, 4, 4]]
    old_V = np.ones((2, 2, 1))
    obs, _ = pack(
        "old-obs",
        dict(
            cases=cases,
            old_source_V=old_V,
            fine_source_V=low_V,
            drives=drives,
            fixed_drive=[1, 0],
            frozen_check_drive=[0, 1],
        ),
        sources_sha256=rid,
        components=["poloidal", "toroidal"],
        columns=["path", "P", "T"],
        support_order=8,
        **geo,
    )
    parts = []
    for k, name in enumerate(("poloidal", "toroidal")):
        parts.append(
            pack(
                name,
                dict(
                    periodic_work_V=rows[::-1, k],
                    paths=[3, 7],
                    indices=[0],
                    apex_edges=edges,
                    fine_profiles=[1],
                    coarse_profiles=[0],
                ),
                component=name,
                degree=4,
                current_order=2,
                subdomains=1,
                source_quadrature=[4, 32],
                radial_order=8,
                reference_sha256="reference",
                **geo,
            )[0]
        )
    out = tmp_path / "observer"
    band_observer(out, retained, band, obs, parts)
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["retained_replay_error_V"], 0, atol=1e-14)
        np.testing.assert_allclose(a["fine_source_V"][..., 1:], high_V)
    old = np.array([[[2.0, 4.0]], [[3.0, -1.0]]])
    retained_amp = np.array([[[3.0, -2.0]], [[1.0, 2.0]]])
    amp = np.array([np.zeros((2, 2)), [[3.0, 1.0], [-1.0, 2.0]]])
    step, _ = pack(
        "step",
        dict(
            drives=drives,
            old_physical_currents=old,
            retained_fac_coefficients=retained_amp,
            longitude_band_coefficients=amp,
        ),
        sources_sha256=bid,
        retained_sources_sha256=rid,
        trial_order=["before", "after"],
        **geo,
    )
    pack(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119",
        dict(physical_drive_gram=drives),
        **geo,
    )
    out_V = tmp_path / "voltages"
    observe_shared_rates(out_V, step, out.with_suffix(".npz"))
    with np.load(out_V.with_suffix(".npz")) as a:
        for t in range(2):
            expected_old = old_V @ old[t] + low_V @ retained_amp[t]
            np.testing.assert_allclose(a["band_components_V"][t], high_V @ amp[t])
            np.testing.assert_allclose(a["retained_components_V"][t], expected_old)
            np.testing.assert_allclose(a["components_V"][t], expected_old + high_V @ amp[t])


def test_fixed_geographic_adjoint_transforms_the_flux_and_keeps_the_remainder(
    evidence_packet, tmp_path
):
    """A footprint need not equal its adjoint-weighted residual."""
    from green_footprint_adjoint import geographic_current_residual

    packet = evidence_packet
    H = np.array([[2.0, 0.25], [0.25, 1.0]])
    scale = np.array([0.5, 2.0])
    change, xkey = packet("coordinates", dict(change=[[1.0], [-1.0]], replaced=[1]))
    factor, _ = packet(
        "factor",
        dict(scale=scale, factor=np.linalg.cholesky(H / np.outer(scale, scale)), replaced=[1]),
        coordinates_sha256=xkey,
        solution_sha256="base",
        voltage_unit=10.0,
    )
    cases = [[0, 12, 16]]
    observer, okey = packet(
        "rows",
        dict(
            cases=cases,
            fixed_drive=[1.0],
            old_source_V=[[[5.0, 4.0], [-1.0, 3.0]]],
            fine_source_V=[[[1.0, 2.0], [1.0, -3.0]]],
        ),
        solution_sha256="base",
    )
    F = np.array([[0.2], [-0.17]])
    # One original current can respond to either physical FAC.
    T = np.array([[3.0, 0.3, -0.6], [0.3, 2.0, 0.0], [-0.6, 0.0, 1.0]])
    step, skey = packet(
        "step",
        dict(
            fine_coefficients=np.stack((F / 2, F)),
            poloidal_work=np.zeros_like(T),
            toroidal_work=T,
            upper_work=[[6.0], [0.0], [0.0]],
        ),
        solution_sha256="base",
        geometry_sha256="dipole",
    )
    load = np.array([[1.0, -2.0, 3.0], [2.0, 4.0, -0.5]])
    residual = np.stack([load[:, :1] + load[:, 1:] @ (f * F) for f in (0.5, 1.0)])
    equations, _ = packet(
        "equations",
        dict(
            current_equation_residual=np.pad(residual, ((0, 0), (0, 2), (0, 0))),
            old_residual_for_unit_loads=load,
            current_coordinates=np.eye(4)[:, [0, 2, 3]],
        ),
        original_current_count=2,
        step_sha256=skey,
    )
    # Native flux is (4,7); a replaced unit current is (1,-1).
    z = np.linalg.solve(H, [4.0, -3.0])
    old_work = np.stack([z @ r for r in residual]).reshape(2, 1, 1)
    rem = np.array([1.8, -0.3]).reshape(2, 1, 1)
    measured, _ = packet(
        "geographic",
        dict(cases=cases, fixed_drive=[1.0], total_V=old_work + rem),
        observer_sha256=okey,
        step_sha256=skey,
    )
    geographic_current_residual(
        tmp_path / "split", observer, measured, step, equations, factor, change
    )
    with np.load(tmp_path / "split.npz") as r:
        np.testing.assert_allclose(r["old_current_V"], old_work)
        np.testing.assert_allclose(r["remainder_V"], rem)
        np.testing.assert_allclose(r["fac_load_V"][0, :, 0], (z @ load[:, 1:]) * F[:, 0])
        np.testing.assert_allclose(r["conditioned_replay_V"], 0, atol=2e-15)
        np.testing.assert_allclose(r["trial_upper_drive_V"], -8.0)
        np.testing.assert_allclose(r["trial_unit_fac_V"], [[2 - 0.4, -1 + 0.8]])


@pytest.mark.parametrize("field_scale", [1.0, 1.7], ids=["selection-field", "changed-field"])
def test_screened_switch_recovers_full_induction_from_measured_cross_work(
    evidence_packet, tmp_path, field_scale
):
    """Fix the physical currents while changing their toroidal field."""
    from green_footprint_adjoint import predict_screening
    from scripts.tools.observe_coupled_fields import read_arrays
    from shared_switch_work import compare_responses, screened_equations, screened_switch

    packet = evidence_packet
    C = np.eye(3)[:, [0, 2]]  # two retained patterns, one of them a closed FAC
    W = np.array([[0.0], [1.0], [0.0]])
    P = np.diag([1.0, 2, 3]) + np.outer([1.0, -2, 0.4], [1.0, -2, 0.4])
    T = np.eye(3) + field_scale * np.outer([-0.3, 0.5, 1.0], [-0.3, 0.5, 1.0])
    U = np.array([[0.1], [0.7], [0.0]])
    x0 = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ U)
    # The previous full reconstruction has its own rounding history.
    parent = np.nextafter(C[:2] @ x0, np.inf)
    exact = np.linalg.solve(P + T, -U)
    Lp, Lt = np.array([[1.0, 3.0, -2.0]]), np.array([[0.2, -0.4, 2.0]])
    coordinates, _ = packet(
        "coordinates",
        dict(change=np.zeros((2, 0)), replaced=np.array([], dtype=int)),
        geometry_sha256="sphere",
    )
    _, baseline = packet(
        "bisected-apex-switch-20261125", {}, difference_work={"coordinates": str(coordinates)}
    )
    sol, skey = packet(
        "root", {}, voltage_unit=2.0, geometry_sha256="sphere", baseline_sha256=baseline
    )
    initial = C if field_scale == 1.0 else C[:, :1]
    prep, akey = packet(
        "initial",
        dict(old_sources=initial[:2], fine_source_coefficients=initial[2:]),
        retained_patterns=initial.shape[1] - 1,
    )
    rule = [4, 1, 8, 4]
    step, kkey = packet(
        "step",
        dict(
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            old_toroidal_action=T[:2] @ C,
            fine_toroidal_action=T[2:] @ C,
            upper_work=C.T @ U,
            drives=["gradient"],
            paths=[0],
            basis_poloidal_V=2 * Lp @ C,
            basis_toroidal_V=2 * Lt @ C,
            span_coefficients=x0[None],
            old_physical_currents=parent[None],
        ),
        rule=rule,
        radial_sha256="shell",
        solution_sha256=skey,
        sources_sha256="full",
        preparation_sha256=akey,
    )
    eq, ekey = packet(
        "individual",
        dict(
            poloidal_current_action=P @ C,
            signed_current_action=(P + T) @ C,
            current_coordinates=C,
            applied=U,
        ),
        step_sha256=kkey,
        candidate_sha256="natural currents",
    )
    selection_step = kkey if field_scale == 1.0 else "selection-on-another-toroidal-field"
    w, wkey = packet(
        "response",
        dict(physical_direction=W[:2], equation_direction=W[:2]),
        step_sha256=selection_step,
        preparation_sha256=akey,
        sources_sha256="full",
        geometry_sha256="sphere",
        candidate_sha256="natural currents",
        by_drive=field_scale != 1.0,
        equations_sha256=ekey if field_scale == 1.0 else "selection-equations",
    )
    radial, rkey = packet("radial", dict(offsets=[0, 1]))
    green, gkey = packet(
        "poloidal",
        dict(
            work=W.T @ P @ W,
            volume_work=W.T @ P @ W,
            perimeter_work=Lp @ W,
            paths=[0],
            source_radii=[1.2],
            source_dual=(P[2:] @ W)[None],
        ),
        step_sha256=selection_step,
        search_sha256=wkey,
        candidate_sha256=rkey,
    )
    field, _ = packet(
        "toroidal",
        dict(
            work=W.T @ T @ W,
            volume_work=W.T @ T @ W,
            indices=[0],
            perimeter_work=Lt @ W,
            old_current_action=T[:2] @ W,
            fine_current_action=T[2:] @ W,
            physical_source_replay=np.zeros((1, 1)),
        ),
        total_shells=1,
        rule=rule,
        radial_sha256="shell",
        preparation_sha256=akey,
        response_sha256=wkey,
    )
    screened_switch(tmp_path / "resolved", sol, prep, step, eq, w, green, [field])
    with np.load(tmp_path / "resolved.npz") as z:
        np.testing.assert_array_equal(z["old_physical_currents"][0], parent)
        np.testing.assert_allclose(z["old_physical_currents"][-1], exact[:2])
        np.testing.assert_allclose(z["fine_coefficients"][-1], exact[2:])
        np.testing.assert_array_equal(z["fine_coefficients"][-2], z["fine_coefficients"][0])
        held = np.vstack((z["old_physical_currents"][-2], z["fine_coefficients"][-2]))
        np.testing.assert_allclose(((P + T) @ held + U)[:2], 0, atol=1e-15)
        assert abs(((P + T) @ held + U)[2, 0]) > 1e-3
        np.testing.assert_allclose(z["native_poloidal_V"][-1], 2 * Lp @ exact)
        np.testing.assert_allclose(z["native_toroidal_V"][-1], 2 * Lt @ exact)
        np.testing.assert_allclose(z["magnetic_work"][-1], -exact.T @ U)
        np.testing.assert_allclose(z["response_toroidal_cross_replay"], 0, atol=2e-16)
        np.testing.assert_allclose(z["response_total_cross_replay"], 0, atol=2e-16)
    y, _ = packet(
        "fac",
        dict(current_df=np.ones((1, 1, 1)), source_radii=[1.2]),
        directions_sha256="full",
        candidate_sha256=rkey,
    )
    metric, _ = packet(
        "metric", dict(scale=[1.0, 1.0], factor=np.eye(2), replaced=[]), solution_sha256=skey
    )
    tested, _ = packet(
        "tested",
        dict(work=P[:2] @ W, indices=[0], replaced=[]),
        component="poloidal",
        field_sha256=gkey,
    )
    screened_equations(
        tmp_path / "verified", tmp_path / "resolved.npz", eq, w, radial, y, green, metric, [tested]
    )
    with np.load(tmp_path / "verified.npz") as z:
        roundoff = (
            3
            * np.finfo(float).eps
            * (np.linalg.norm(P + T) * np.linalg.norm(exact) + np.linalg.norm(U))
        )
        assert np.linalg.norm(z["current_equation_residual"][-1]) < roundoff
        np.testing.assert_allclose(z["poloidal_current_action"], P @ np.column_stack((C, W)))

    # The forecast changes only the self work of W, not its coupling
    # to the FAC. Check it against both direct physical systems.
    H = P + T
    altered = H + 0.3 * W @ W.T
    scale = np.array([0.5, 2.0])
    coords, xkey = packet(
        "prediction-coordinates", dict(replaced=np.empty(0, int), change=np.empty((2, 0)))
    )
    model_metric, mid = packet(
        "prediction-metric",
        dict(factor=np.linalg.cholesky(altered[:2, :2] / np.outer(scale, scale)), scale=scale),
        coordinates_sha256=xkey,
    )
    direction, _ = packet(
        "prediction-W",
        dict(equation_direction=W[:2], physical_direction=W[:2]),
        step_sha256=kkey,
        equations_sha256=ekey,
        factor_sha256=mid,
    )
    obs, oid = packet(
        "observer",
        dict(
            old_source_V=np.stack((Lp[:, :2], Lt[:, :2]), axis=1),
            fine_source_V=np.stack((Lp[:, 2:], Lt[:, 2:]), axis=1),
            cases=[[0, 12, 12]],
            fixed_drive=[1.0],
        ),
        sources_sha256="full",
        geometry_sha256="sphere",
    )
    v, _ = packet(
        "observed",
        dict(total_V=((Lp + Lt) @ C @ x0)[None], cases=[[0, 12, 12]], fixed_drive=[1.0]),
        step_sha256=kkey,
        observer_sha256=oid,
    )
    states = tmp_path / "resolved.npz"
    z, zm = read_arrays(states, {})
    currents = np.concatenate((z["old_physical_currents"], z["fine_coefficients"]), axis=1)
    measured, _ = packet(
        "physical-voltages",
        dict(total_V=(Lp + Lt) @ currents, cases=[[0, 12, 12]], fixed_drive=[1.0]),
        step_sha256=zm["sha256"],
        observer_sha256=oid,
    )
    compare_responses(tmp_path / "load-balance", coordinates, obs, w, [(states, eq, measured)])
    with np.load(tmp_path / "load-balance.npz") as replay:
        np.testing.assert_allclose(replay["total_V"][0, 1], (Lp + Lt) @ held, atol=2e-15)
        np.testing.assert_allclose(replay["voltage_replay_V"], 0, atol=2e-15)
    predict_screening(tmp_path / "prediction", step, eq, direction, model_metric, obs, v, coords)
    fixed = C @ x0
    fixed[:2] = np.linalg.solve(altered[:2, :2], -U[:2] - altered[:2, 2:] @ fixed[2:])
    with np.load(tmp_path / "prediction.npz") as forecast:
        np.testing.assert_allclose(forecast["predicted_V"][0], (Lp + Lt) @ fixed)
        np.testing.assert_allclose(
            forecast["predicted_V"][1], (Lp + Lt) @ np.linalg.solve(altered, -U)
        )


@pytest.mark.parametrize("degree", [3, 7])
def test_closed_fac_energy_brackets_independent_dipole_harmonics(form, geometry, degree):
    """Bracket the true energy, including a signed mutual term."""
    from closed_shell_energy_bounds import ampere_lift, closed_load, evaluate
    from current_basis import CurrentBasis
    from experiments.igrf.closed_tube_currents import _apex_cubics, _longitude_density
    from scipy.special import roots_legendre, sph_harm_y
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from shell_current import shell_current_source

    r, edges = 1.12, np.linspace(INNER, OUTER, 7)
    profiles, modes = np.array([0, 1]), np.array([2, 2])
    currents = CurrentBasis(geometry, closed=(2, 1), cap=(2, 1), log_order=0, paired_log=False)
    src = currents.coordinates()
    trial = shell_current_source(geometry, src, r, (4, 4, 24, 14), degree=degree).form
    trial.factor()
    psi = trial.solve(closed_load(trial, r, edges, profiles, modes, 20))
    chi = trial.solve(trial.gradient_work(ampere_lift(trial, r, edges, profiles, modes)))
    obs = shell_current_source(geometry, src, r, (4, 4, 36, 52), degree=degree).form
    lower, upper, difference = evaluate(obs, r, edges, profiles, modes, psi, chi, 24)

    # In an aligned dipole u=r/(1-x^2), x=cos(theta). Integrate the
    # actual sources against unit-normalized real geographic harmonics.
    # All omitted multipoles have inverse eigenvalue <= 1/((L+1)(L+2)).
    knots = np.sqrt(1 - r / np.r_[r, edges[edges > r]])
    z, w = roots_legendre(70)
    x = (knots[:-1, None] + np.diff(knots)[:, None] * (1 + z) / 2).ravel()
    wx = (np.diff(knots)[:, None] * w / 2).ravel()
    u = r / (1 - x**2)
    f = _longitude_density(u)
    density = np.column_stack((f, _apex_cubics(tuple(edges))[0](u)[:, 0] - f))
    density *= (2 * r * x / (1 - x**2) ** 2)[:, None]
    ell = np.arange(2, 101)
    Y = np.sqrt(2) * sph_harm_y(ell[:, None], 2, np.arccos(x), 0).real
    F = np.pi * (1 - (-1.0) ** ell[:, None]) * (Y @ (wx[:, None] * density))
    exact_low = F.T @ (F / (ell * (ell + 1))[:, None])
    charge = 2 * np.pi * density.T @ (wx[:, None] * density)
    exact_high = exact_low + (charge - F.T @ F) / ((ell[-1] + 1) * (ell[-1] + 2))
    assert abs(exact_low[0, 1]) > 1e-2
    # Two independent enclosures of the same energy must overlap for
    # every mixture, but need not be nested. The lower-degree spline
    # has a wide enough bracket to enclose the entire SH interval.
    assert np.linalg.norm(exact_high - exact_low, 2) < 1e-7
    assert np.linalg.eigvalsh(exact_high - lower).min() > 0
    assert np.linalg.eigvalsh(upper - exact_low).min() > 0
    if degree == 3:
        assert np.linalg.eigvalsh(exact_low - lower).min() > 0
        assert np.linalg.eigvalsh(upper - exact_high).min() > 0
    np.testing.assert_allclose(upper - lower, difference, atol=5e-10)


def test_finite_footprint_spectrum_uses_physical_area_and_both_legs(form, geometry):
    """Cross the longitude seam and overlap two unequal dipole spots."""
    from kompe import SHBasis
    from ribbon_field_projection import energy_bracket, footprint_moments
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_spectral_energy import source_pairings
    from scripts.tools.closed_circuit_work import footprint_legs
    from scripts.tools.closed_ribbon_bundle import _density

    r = 1.20
    ends = np.array([[1.28, 2 * np.pi - 0.03, 0.12, 0.20], [1.35, 0.08, 0.10, 0.16]])
    h = SHBasis(12, 12, legendre_method="scipy")
    moments, mass = footprint_moments(geometry, r, ends, h, 28)
    direct = np.zeros_like(moments)
    for sign, end in zip((1, -1), ends, strict=True):
        for x, dl in footprint_legs(geometry, r, end, 32):
            radial = np.einsum("pc,pc->p", x / r, dl)
            direct += sign * source_pairings(x, h, radial[:, None])[:, 0]
    np.testing.assert_allclose(moments, direct, atol=3e-10)

    # Aligned dipole: u=r/(1-x²), x=|cos(theta)|, dOmega=dx dv.
    # Integrate in the independent physical coordinate, not the chart.
    apex, v, du, dv = ends.T
    v = np.array([-0.03, 0.08])
    xe = np.unique(np.sqrt(1 - r / np.maximum(r, np.r_[apex - du, apex + du])))
    ve = np.unique(np.r_[v - dv, v + dv])
    z, w = roots_legendre(36)
    x = (xe[:-1, None] + np.diff(xe)[:, None] * ((1 + z) / 2)).ravel()
    lon = (ve[:-1, None] + np.diff(ve)[:, None] * ((1 + z) / 2)).ravel()
    u = r / (1 - x**2)
    g = _density((u[:, None] - apex) / du) / du
    phase = _density((lon[:, None] - v) / dv) / dv
    rho = (g[:, 0, None] * phase[:, 0] - g[:, 1, None] * phase[:, 1]) * (
        2 * r * x / (1 - x**2) ** 2
    )[:, None]
    wx = (np.diff(xe)[:, None] * w / 2).ravel()
    wv = (np.diff(ve)[:, None] * w / 2).ravel()
    np.testing.assert_allclose(mass, 2 * wx @ rho**2 @ wv, rtol=1e-7)
    lower, upper = energy_bracket(np.asarray(h.n), moments, mass, [4, 8, 12])
    assert np.all(np.diff(lower) > 0) and np.all(np.diff(upper) < 0)
    assert np.all(np.asarray(upper) > lower[-1])
    missing, zero = footprint_moments(geometry, 1.49, ends, h, 8)
    assert zero == 0 and not missing.any()


def test_projected_circuit_work_recovers_the_signed_harmonic_bands(form, geometry):
    """The gauge cancels; degrees 1 and 3 contribute separately."""
    from kompe import SHBasis
    from ribbon_field_projection import footprint_moments, projected_pairing
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_spectral_energy import source_pairings
    from scripts.tools.closed_circuit_work import footprint_legs

    r = 1.2
    ends = np.array([[1.28, -0.03, 0.12, 0.20], [1.35, 0.08, 0.10, 0.16]])
    h = SHBasis(5, 5, legendre_method="scipy")
    charge, _ = footprint_moments(geometry, r, ends, h, 28)

    def harmonics(n):
        x, y, z = n.T
        return np.column_stack((0.7 * z, (5 * z**3 - 3 * z) / 2 + 2 * x * y * z))

    # Direct circulation test on field-line endpoints, independent
    # of the global area quadrature or the real SH normalization.
    signed = np.zeros(2)
    for sign, end in zip((1, -1), ends, strict=True):
        for x, dl in footprint_legs(geometry, r, end, 36):
            n = x / r
            signed += sign * (np.sum(n * dl, axis=1) @ harmonics(n))
    assert min(abs(signed)) > 1e-3
    z, w = roots_legendre(9)
    phi = 2 * np.pi * np.arange(21) / 21
    xy = np.sqrt(1 - z**2)[:, None] * np.exp(1j * phi)
    n = np.column_stack((xy.real.ravel(), xy.imag.ravel(), np.repeat(z, len(phi))))
    area = np.repeat(w, len(phi)) * 2 * np.pi / len(phi)
    psi = 19.0 + harmonics(n).sum(axis=1)
    moments = source_pairings(n, h, (area * psi)[:, None])
    measured = projected_pairing(np.asarray(h.n), charge[:, None], moments, [1, 2, 3, 5])
    np.testing.assert_allclose(
        measured[:, 0, 0], [signed[0], signed[0], signed.sum(), signed.sum()], atol=3e-10
    )


@pytest.mark.parametrize("hall", [0.0, 0.7, -0.7])
@pytest.mark.parametrize("shuffle_rings", [False, True])
def test_cached_load_matches_streaming_and_manufactured_current(
    form, geometry, hall, shuffle_rings, tmp_path
):
    """Recover an analytic current with either Hall sign."""
    from lower_surface_closure import scalar_current, surface_closure

    scalar, rows, R, E = prepare(form, geometry, hall)
    if shuffle_rings:
        order = np.random.default_rng(618).permutation(len(scalar.q))
        scalar = form.SurfaceForm(
            *(
                getattr(scalar, name)[order]
                for name in ("patch", "q", "dual", "normal", "weights")
            ),
            charts=scalar.charts,
            intervals=3,
            m=2,
            degree=4,
        )
        R, E = R[order], E[order]
    scalar.factor(R, rotated=True)
    rhs = -scalar.gradient_work(E[..., None], rotated=True)
    actual = scalar.solve(rhs)
    expected = surface_closure(iter(rows), 3, 2, 16, degree=4)[0]
    np.testing.assert_allclose(actual[..., 0], expected, rtol=3e-11, atol=3e-12)
    for _, table, current in manufactured_samples(None, geometry, hall, order=13):
        np.testing.assert_allclose(
            scalar_current(actual[..., 0], table, 3, 2, degree=4), current, rtol=3e-11, atol=3e-11
        )
    total = E[..., None] + np.einsum("qvcd,qvdf->qvcf", R, scalar.gradient(actual, rotated=True))
    remaining = scalar.gradient_work(total, rotated=True).reshape(-1)
    remaining[scalar.fixed] = 0
    assert np.linalg.norm(remaining / scalar.scale) < 2e-12 * np.linalg.norm(rhs)
    np.testing.assert_array_equal(scalar.solve(np.zeros_like(rhs)), 0)
    from experiments.igrf.prepared_arrays import disk_array

    factor = scalar.factorization.copy()
    scalar.factorization = disk_array(scalar.factorization, tmp_path / "load.npy")
    assert scalar.factorization.flags.f_contiguous
    np.testing.assert_array_equal(scalar.solve(rhs), actual)
    np.testing.assert_array_equal(scalar.factorization, factor)


def current_samples(geometry, degree, m):
    """Exact dipole sources with equal and opposite endpoint flux."""
    from closed_hodge_check import CHARTS
    from closed_local_sources import flux_samples, labels_fourier
    from numpy.polynomial.legendre import legvander
    from scripts.tools.check_igrf_currents import INNER, OUTER

    rows = list(flux_samples(geometry, 4, 16, 8, m, degrees=list(range(degree + 1))))
    patch = np.array([CHARTS.index(row[0]) for row in rows])
    q, dual, n, W, flux = (np.array([row[i] for row in rows]) for i in range(1, 6))
    angle = np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
    polynomial = legvander(2 * np.sin(angle) ** 2 - 1, degree)
    modes = labels_fourier(2 * np.pi * np.arange(16) / 16, m)
    return (patch, q, dual, n, W), polynomial, modes, flux[..., 0]


def test_current_preconditioner_is_exact_for_uniform_isotropic_dipole(form, geometry):
    """Recover the full current inverse in its analytic limit."""
    from closed_current_solve import current_flux, current_work
    from closed_hodge_check import CHARTS
    from current_preconditioning import current_preconditioner

    arrays, P, V, measure = current_samples(geometry, 5, 2)
    scalar = form.SurfaceForm(*arrays, charts=CHARTS, intervals=4, m=3, degree=3)
    scalar.factor()
    inverse, _ = current_preconditioner(scalar, P, measure, 2, 2.3)
    alpha = np.random.default_rng(81).normal(size=(6, 5))
    flux = current_flux(alpha, P, V, measure)
    potential = scalar.solve(scalar.flux_work(flux))
    work = 2.3 * current_work(scalar.values(potential), P, V, measure)
    np.testing.assert_allclose(inverse @ work.ravel(), alpha.ravel(), rtol=2e-10, atol=2e-11)
    # The physical current source and its test pairing are adjoints.
    field = np.random.default_rng(82).normal(size=(*measure.shape, 2))
    np.testing.assert_allclose(
        np.einsum("pm,pmf->f", alpha, current_work(field, P, V, measure)),
        np.einsum("qvf,qvg->g", flux, field),
        rtol=3e-14,
        atol=3e-14,
    )


def test_joint_current_solve_preserves_old_and_new_equations(form, geometry):
    """Recover a manufactured current with every Hall coupling."""
    from closed_current_solve import current_flux, current_work
    from closed_hodge_check import CHARTS
    from current_preconditioning import current_preconditioner
    from scipy.sparse.linalg import LinearOperator, gmres

    arrays, P, V, measure = current_samples(geometry, 3, 1)
    source = form.SurfaceForm(*arrays, charts=CHARTS, intervals=4, m=3, degree=3)
    scalar = form.SurfaceForm(*arrays, charts=CHARTS, intervals=4, m=3, degree=3)
    normal = arrays[3]
    R = (1.4 + 0.2 * normal[..., 2, None, None]) * np.eye(3)
    R += (
        0.6
        * (1 + 0.1 * normal[..., 0, None, None])
        * np.cross(normal[..., None], np.eye(3)[None, None], axis=2)
    )
    source.factor()
    scalar.factor(R, rotated=True)

    def response(alpha):
        psi = source.solve(source.flux_work(current_flux(alpha, P, V, measure)))
        K = source.gradient(psi)
        chi = scalar.solve(-scalar.gradient_work(R @ K, rotated=True))
        return K + scalar.gradient(chi, rotated=True)

    def work(E):
        potential = source.solve(source.gradient_work(E))
        return current_work(source.values(potential), P, V, measure).ravel()

    target = np.random.default_rng(93).normal(size=(4, 3))
    physical_current = response(target)
    forcing = work(R @ physical_current)
    operator = LinearOperator(
        (12, 12), matvec=lambda alpha: work(R @ response(alpha)), dtype=float
    )
    inverse, _ = current_preconditioner(source, P, measure, 1, 1.4)
    alpha, info = gmres(operator, forcing, M=inverse, rtol=1e-12, atol=0)
    assert info == 0
    np.testing.assert_allclose(alpha, target.ravel(), rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(response(alpha), physical_current, rtol=2e-9, atol=2e-10)
    # Verify the adjoint action against the actual test-current work,
    # including both off-diagonal Hall directions.
    modes = np.eye(12).reshape(4, 3, 12)
    psi = source.solve(source.flux_work(current_flux(modes, P, V, measure)))
    direct = np.einsum("qvci,qvcf,qv->i", source.gradient(psi), R @ physical_current, arrays[-1])
    np.testing.assert_allclose(forcing, direct, rtol=3e-12, atol=3e-13)


def test_footprint_projection_against_sampled_current_and_voltage(form):
    """Use signed physical samples, not the coefficient-space metric."""
    from footprint_current_work import selected_projection

    u, du = np.polynomial.legendre.leggauss(12)
    v = 2 * np.pi * np.arange(19) / 19
    # Both radial redistributions carry zero net charge.
    D = np.column_stack((u, u + 3 * u**2 - 1))
    phase = np.column_stack((np.ones_like(v), np.cos(v), np.sin(v)))
    phase_norm = np.pi * np.array([2, 1, 1])
    rng = np.random.default_rng(411)
    patterns = rng.normal(size=(2, 3, 4))
    target = rng.normal(size=(2, 3))
    selected, captured = selected_projection(target, patterns, D.T @ (du[:, None] * D), phase_norm)

    weights = du[:, None] * (2 * np.pi / len(v))
    densities = np.einsum("qi,ima,vm->qva", D, patterns, phase)
    footprint = D @ target @ phase.T
    X = (np.sqrt(weights)[..., None] * densities).reshape(-1, patterns.shape[-1])
    amplitudes = np.linalg.lstsq(X, (np.sqrt(weights) * footprint).ravel(), rcond=None)[0]
    physical = densities @ amplitudes
    np.testing.assert_allclose(D @ selected @ phase.T, physical, atol=2e-14)
    np.testing.assert_allclose(captured, np.sum(weights * physical**2), rtol=3e-14)
    np.testing.assert_allclose(du @ physical, 0, atol=2e-14)

    field = rng.normal(size=physical.shape)
    work = D.T @ (weights * field) @ phase
    np.testing.assert_allclose(
        np.sum(work * selected), np.sum(weights * physical * field), atol=1e-14
    )


def test_projected_circuit_work_matches_physical_integration_on_each_source_grid(form):
    """Test both chart directions, the mean and the knot changes."""
    from apex_height_work import height_profiles
    from experiments.igrf.closed_tube_currents import apex_cell_edges
    from footprint_current_work import panel_rule, projected_circuit_work, smooth_apex_profiles
    from scripts.tools.closed_ribbon_bundle import _density

    coarse = apex_cell_edges(6)
    native = height_profiles(coarse)[0]
    fine, _, _, contrast = height_profiles(native)
    lo, hi = native[[0, -1]]
    au, bu = lo + 0.38 * (hi - lo), lo + 0.61 * (hi - lo)
    hu, hv = 0.09 * (hi - lo), 0.32
    pairs = np.array(
        [[[au, 1.1, hu, hv], [bu, 1.1, hu, hv]], [[au, 1.1, hu, hv], [au, 1.9, hu, hv]]]
    )
    u, du = panel_rule(np.unique(np.r_[fine, au - hu, au + hu, bu - hu, bu + hu]), 18)
    v, dv = panel_rule(np.sort([0, 1.1 - hv, 1.1 + hv, 1.9 - hv, 1.9 + hv, 2 * np.pi]), 18)
    phases = np.column_stack(
        [
            np.ones(len(v)),
            np.cos(v),
            np.sin(v),
            np.cos(2 * v),
            np.sin(2 * v),
            np.cos(3 * v),
            np.sin(3 * v),
        ]
    )
    x = (u - lo) / (hi - lo)
    field = x[:, None] * np.cos(v) + (1 + x**2)[:, None] * np.sin(3 * v) + (x**3)[:, None]
    density_tests = np.column_stack((smooth_apex_profiles(u, native), contrast(u)))
    work = density_tests.T @ (du[:, None] * field * dv) @ phases
    grids = (coarse, native, fine)
    by_order = projected_circuit_work(pairs, native, grids, work[None, :, :, None], 18)
    for i, (left, right) in enumerate(pairs):
        lon_pair = left[0] == right[0]
        qr = _density((u - left[0]) / hu) / hu
        qv = _density((v - left[1]) / hv) / hv
        if lon_pair:
            qv -= _density((v - right[1]) / hv) / hv
        else:
            qr -= _density((u - right[0]) / hu) / hu
        for j, grid in enumerate(grids):
            B = smooth_apex_profiles(u, grid)
            fixed = float(lon_pair) * B[:, 0]
            fit = np.linalg.lstsq(
                np.sqrt(du)[:, None] * B[:, 1:], np.sqrt(du) * (qr - fixed), rcond=None
            )[0]
            radial = fixed + B[:, 1:] @ fit
            for k in (0, 1, 3):
                F = phases[:, : 2 * k + 1]
                fourier = np.linalg.lstsq(np.sqrt(dv)[:, None] * F, np.sqrt(dv) * qv, rcond=None)[
                    0
                ]
                expected = (radial * du) @ field @ (dv * (F @ fourier))
                np.testing.assert_allclose(by_order[i, j, : k + 1].sum(), expected, atol=4e-12)


def test_projected_fac_field_work_matches_direct_green_difference(
    evidence_packet, tmp_path, monkeypatch
):
    """Recover all signed cross terms from independent sources."""
    import green_apex_fields
    import longitude_current_shell_work
    import ribbon_current_work
    from footprint_field_resolution import poloidal
    from green_switch_iteration import _green_work
    from kompe import SHBasis

    put = evidence_packet
    basis = SHBasis(2, 2, legendre_method="scipy")
    edges = np.array([1.0, 1.3])
    t = np.polynomial.legendre.leggauss(5)[0]
    radii = edges[1] - np.diff(edges)[0] * ((1 + t) / 2) ** 2
    grid, grid_id = put(
        "grid",
        dict(
            source_radii=radii, radial_edges=edges, offsets=[0, 5], degree=basis.n, order=basis.m
        ),
        geometry_sha256="geometry",
    )
    amplitudes = np.array([[1.1, 0.13, 0.96, -0.02], [0.22, 0.74, 0.03, 1.04]])
    flags = np.zeros((2, 2, 4))
    flags[:, 0, 0] = [0, 1]
    sources, _ = put(
        "projected",
        dict(
            endpoints=flags,
            apex_edges=edges,
            levels=[[4, 1], [8, 2]],
            meridional_facs=amplitudes[:, None, :],
            longitude_return=np.zeros((1, 4)),
        ),
        geometry_sha256="geometry",
        footprints_sha256="pairs",
    )
    modes = np.random.default_rng(65789).normal(size=(len(basis.n), 2))

    def src(r):
        return modes * (1 + r * basis.n[:, None])

    raw = np.stack([src(r) for r in radii])
    ref = np.array([0, 0, 1])  # first row repeats the first test
    work, volume, dual = _green_work(edges, basis.n, [raw[:, :, ref]])
    true, _ = put(
        "reference",
        dict(source_work=work.sum(0), volume_work=volume.sum(0), source_dual=dual),
        geometry_sha256="geometry",
        footprints_sha256="pairs",
        grid_sha256=grid_id,
        quadrature=6,
    )
    monkeypatch.setattr(
        longitude_current_shell_work,
        "physical_current_sources",
        lambda *_: (None, None, None, "geometry"),
    )
    monkeypatch.setattr(
        green_apex_fields,
        "closed_apex_spectrum",
        lambda geo, h, r, edges, fac, *args, **kwargs: (None, src(r) @ fac[:, 0, :]),
    )
    monkeypatch.setattr(
        ribbon_current_work,
        "ribbon_current_df",
        lambda geo, h, ends, radii, q: np.stack(
            [src(r)[:, ends[:, 0, 0].astype(int)] for r in radii]
        ),
    )
    poloidal(tmp_path / "measured", sources, grid, true, source_rule=(4, 9))
    difference = np.tile(np.eye(2), (1, 2)) - amplitudes
    G = work.sum(0)[1:, 1:]
    with np.load(tmp_path / "measured.npz") as a:
        expected = difference.T @ G @ difference
        np.testing.assert_allclose(a["error_work"], expected, atol=1e-13)
        np.testing.assert_allclose(a["direct_error_work"], expected[2:, 2:], atol=1e-13)
        np.testing.assert_allclose(a["direct_error_volume_work"], expected[2:, 2:], atol=1e-13)


def test_full_fac_field_error_includes_mutual_work_and_rejects_duplicate_shells(
    evidence_packet, tmp_path
):
    """Measure the field of the difference, including mutual work."""
    from footprint_field_resolution import magnetic_coverage

    put = evidence_packet
    step, kh = put(
        "step", {}, solution_sha256="rates", radial_sha256="physical", rule=[4, 3, 8, 5]
    )
    source, sh = put(
        "sources",
        dict(levels=[[4, 2], [8, 3]], endpoints=np.zeros((2, 2, 4))),
        footprints_sha256="circuits",
        solution_sha256="rates",
        directions=["u", "v"],
    )
    pr = dict(provenance={"switch": kh})
    rng = np.random.default_rng(8761)
    fields = rng.normal(size=(8, 2))
    smooth = rng.normal(size=(8, 4))
    delta = np.tile(fields, (1, 2)) - smooth
    gp = fields[:4].T @ fields[:4]
    ep = delta[:4].T @ delta[:4]
    pol, _ = put(
        "P",
        dict(
            physical_work=gp,
            error_work=ep,
            direct_controls=[2, 3],
            direct_error_work=ep[2:, 2:],
            direct_error_volume_work=ep[2:, 2:],
        ),
        projection_sha256=sh,
    )
    ref, _ = put(
        "reference",
        dict(
            poloidal_test_gram=np.pad(gp, ((1, 0), (1, 0))),
            toroidal_test_gram=np.pad(fields[4:].T @ fields[4:], ((1, 0), (1, 0))),
            missing_test_gram=np.zeros((4, 2, 2)),
        ),
        footprints_sha256="circuits",
        **pr,
    )
    shells = []
    for j in range(2):
        i = slice(4 + j * 2, 6 + j * 2)
        e = delta[i].T @ delta[i]
        shells.append(
            put(
                f"shell{j}",
                dict(
                    indices=[j],
                    error_work=e,
                    error_volume_work=e,
                    physical_error_cross=fields[i].T @ delta[i],
                ),
                projection_sha256=sh,
                radial_sha256="physical",
                total_shells=2,
                rule=[4, 3, 8, 5],
                **pr,
            )[0]
        )
    args = (tmp_path / "compared", source, pol, ref, step)
    magnetic_coverage(*args, list(reversed(shells)))
    with np.load(tmp_path / "compared.npz") as m:
        np.testing.assert_allclose(m["physical_gram"], fields.T @ fields)
        np.testing.assert_allclose(
            m["poloidal_error_work"] + m["toroidal_error_work"], delta.T @ delta
        )
    with pytest.raises(ValueError, match="every physical shell"):
        magnetic_coverage(*args, [shells[0]] * 2)


def test_closed_fac_work_norm_includes_only_admissible_sources(form):
    """Recover two manufactured fields and their mutual work."""
    from footprint_current_work import current_family_spectrum

    u, du = np.polynomial.legendre.leggauss(10)
    v = 2 * np.pi * np.arange(19) / 19
    radial = np.column_stack((1 + 0.4 * u, u, u**2 - 1 / 3 + 0.4 * u, u**3))
    phases = np.column_stack((np.ones_like(v), np.cos(v), np.sin(v), np.cos(2 * v), np.sin(2 * v)))
    weights = du[:, None] * 2 * np.pi / len(v)
    coef = np.random.default_rng(7827).normal(size=(4, 5, 2))
    coef[0, 0] = 0  # no net injected current, even in the mean mode
    physical = np.einsum("qi,imf,vm->qvf", radial, coef, phases)
    work = np.einsum("qi,vm,qvf,qv->imf", radial, phases, physical, weights)
    work[0, 0] = 1e6  # its value must not affect the answer
    gram, riesz = current_family_spectrum(radial, du, work, 2)
    np.testing.assert_allclose(riesz, coef, atol=2e-14)

    weighted = (np.sqrt(weights)[..., None] * physical).reshape(-1, 2)
    samples = np.einsum("qi,vm->qvim", radial[:, :2], phases).reshape(len(u), len(v), -1)
    old = (np.sqrt(weights)[..., None] * samples[..., 1:]).reshape(len(weighted), -1)
    projection = old @ np.linalg.lstsq(old, weighted, rcond=None)[0]
    np.testing.assert_allclose(gram[0].sum(0), projection.T @ projection, rtol=8e-14)
    np.testing.assert_allclose(gram.sum(axis=(0, 1)), weighted.T @ weighted, rtol=8e-14)


def test_direct_current_work_does_not_mix_field_resolutions(evidence_packet, tmp_path):
    """Integrate all radial intervals on one physical field."""
    from footprint_current_work import integrated_field_tests

    common = dict(
        component="toroidal",
        count=2,
        step_sha256="same-rates",
        geometry_sha256="lines",
        radial_sha256="radii",
        test_quadrature=[10],
    )
    test = np.arange(8.0).reshape(2, 4) - 3
    fine = np.array([[2.0, 1.0], [-3.0, 4.0]])
    magnetic = np.array([[1.0, -0.5], [-0.5, 2.0]])
    for i, dr in enumerate((0.35, 0.65)):
        evidence_packet(
            f"s{i}",
            dict(indices=[i], coarse_work=dr * test, work=dr * fine, energy=dr * magnetic),
            rule=[96, 8, 40, 10],
            **common,
        )
    coarse, contrasts, mesh, energy = integrated_field_tests(
        tmp_path, "toroidal", "same-rates", "lines", {}
    )
    np.testing.assert_allclose(coarse, test)
    np.testing.assert_allclose(contrasts, fine)
    np.testing.assert_allclose(energy, magnetic)
    assert mesh == ("radii", [96, 8, 40, 10])
    evidence_packet(
        "s2",
        dict(indices=[1], coarse_work=test, work=fine, energy=magnetic),
        rule=[128, 8, 40, 10],
        **common,
    )
    with pytest.raises(ValueError, match="mix field meshes"):
        integrated_field_tests(tmp_path, "toroidal", "same-rates", "lines", {})


def test_physical_footprint_budget_separates_shape_from_field(evidence_packet, tmp_path):
    """Resolving a footprint can change both magnetic components."""
    from footprint_current_work import physical_footprint_budget

    packet = evidence_packet
    common = dict(geometry_sha256="traced", step_sha256="free")
    rule = [12, 3, 16, 8]
    u = np.array([1.0, -0.5])
    projected = np.array([[6.0, 2], [-9.0, -2]])
    native = np.array([[7.1, 2], [-8.05, -2]])
    geographic = native + [[-0.3, 0], [-0.15, 0]]
    f, _ = packet(
        "footprint",
        dict(
            cases=[[3, 20, 32]],
            fixed_drive=u,
            coarse_by_order_V=np.zeros((1, 2, 2)),
            projected_V=projected[None, None, None],
            native_V=native[None, None],
            geographic_V=geographic[None, None],
        ),
        solved_toroidal_rule=rule,
        **common,
    )
    p, _ = packet(
        "poloidal",
        dict(
            node_indices=[0, 1],
            fixed_drive=u,
            cutoffs=[2],
            longitude_bands_V=np.array([1.0, 3.0])[None, :, None, None],
            exact_source_V=[[2.0, 4.0]],
            projected_V=5.0,
            perimeter_V=6.1,
        ),
        nodes=2,
        path=3,
        **common,
    )
    parts = []
    for i, weight in enumerate((0.25, 0.75)):
        parts.append(
            packet(
                f"shell{i}",
                dict(
                    indices=[i],
                    footprint_band_V=weight * np.array([[0, 0], [1, 2], [-5, 2], [1, 4]]),
                ),
                radial_sha256="shells",
                count=2,
                test_quadrature=[8],
                rule=rule,
                footprint_path=3,
                **common,
            )[0]
        )
    physical_footprint_budget(tmp_path / "budget", f, p, parts)
    expected = np.array([[5, -8], [4, -6], [6, -7], [6.1, -7.05], [5.8, -7.2]])
    with np.load(tmp_path / "budget.npz") as result:
        np.testing.assert_allclose(result["stages_V"], expected, atol=2e-15)
        np.testing.assert_allclose(result["change_V"], np.diff(expected, axis=0), atol=2e-15)
    with pytest.raises(ValueError, match="every radial shell"):
        physical_footprint_budget(tmp_path / "incomplete", f, p, parts[:1])


def test_finite_footprint_integrates_all_nodes_on_the_same_pair_of_rates(
    evidence_packet, tmp_path
):
    """Changing block order must not change either signed integral."""
    from footprint_current_work import integrated_poloidal_bands

    step, sh = evidence_packet("step", {}, geometry_sha256="IGRF", step_sha256="parent")
    exact = np.arange(12.0).reshape(2, 3, 2) - 5
    band = np.stack((exact / 2, exact), axis=2)[:, :, None]
    parts = []
    for i, nodes in enumerate(([2, 0], [1])):
        p, _ = evidence_packet(
            f"part{i}",
            dict(
                node_indices=nodes,
                exact_source_V=exact[:, nodes],
                longitude_bands_V=band[:, nodes],
                cutoffs=[1, 2],
                support_orders=[4, 8],
                longitude_samples=[10],
                fixed_drive=[-1, 1],
                perimeter_V=exact[-1].sum(axis=0),
            ),
            field_sha256="reconstructed field",
            geometry_sha256="IGRF",
            step_sha256=sh,
            path=3,
            states=["previous", "new"],
            nodes=3,
        )
        parts.append(p)
    integrated_poloidal_bands(tmp_path / "joined", step, parts[::-1])
    with np.load(tmp_path / "joined.npz") as a:
        np.testing.assert_array_equal(a["exact_source_V"], exact.sum(axis=1))
        np.testing.assert_array_equal(a["longitude_bands_V"], band.sum(axis=1))
    with pytest.raises(ValueError, match="every Green source node"):
        integrated_poloidal_bands(tmp_path / "incomplete", step, [parts[1], parts[1]])


def test_physical_footprint_records_signed_changes_on_both_rates(evidence_packet, tmp_path):
    """Projection, magnetic source and observer are separate tests."""
    from footprint_current_work import paired_footprint_work

    put = evidence_packet
    u = [1.0]
    sol, sh = put("solution", dict(signed_order=[0, -2, 2]))
    apertures, h = put(
        "widths",
        dict(source_path=[3], width_ratio=[1.0]),
        geometry_sha256="IGRF",
        solution_sha256=sh,
        provenance={"tests.npz": "projected currents"},
    )
    direct, T = np.array([4.0, 3.0]), np.array([[0, 0], [-2, -3], [1, -1], [3, 4]])
    native_p, geographic, current_work = direct + [0.01, -0.02], [], []
    for i, state in enumerate(("old", "new")):
        geo = np.array([direct[i] + 0.125, T[:, i].sum() - 0.25])
        geographic.append(geo)
        current_work.append(
            put(
                state,
                dict(
                    fixed_drive=u,
                    paths=[3],
                    applied_V=np.zeros((2, 1, 1)),
                    projected_poloidal_V=np.array([2, 3])[:, None, None] + i,
                    projected_toroidal_V=np.array([-1, -2])[:, None, None] - 2 * i,
                    native_components_V=np.array([native_p[i], T[:, i].sum()])[None, :, None],
                    geographic_cases=[[3, 12, 16]],
                    geographic_components_V=geo[None, :, None],
                ),
                step_sha256=state,
                tests_sha256="projected currents",
            )[0]
        )
    common = dict(geometry_sha256="IGRF", step_sha256="new")
    pb, _ = put(
        "bands",
        dict(
            fixed_drive=u,
            cutoffs=[2],
            perimeter_V=native_p,
            longitude_bands_V=(direct + 2)[None, None, None],
            exact_source_V=direct[None],
        ),
        path=3,
        states=["previous", "new"],
        parent_sha256="old",
        **common,
    )
    source = np.stack((2 * direct, -direct), axis=0)[None, None, None, :, :, None]
    b, _ = put(
        "circuit",
        dict(
            fixed_drive=u,
            poloidal_V=direct[None, :, None],
            toroidal_V=T.sum(0)[None, :, None],
            toroidal_by_order_V=T[:, None, :, None],
        ),
        footprints_sha256=h,
        **common,
    )
    f, _ = put("sources", dict(source_interval_V=source), footprints_sha256=h, **common)
    paired_footprint_work(tmp_path / "budget", *current_work, pb, apertures, b, f, sol)
    with np.load(tmp_path / "budget.npz") as a:
        np.testing.assert_array_equal(a["stages_V"][:2], [[[2, -1], [3, -3]], [[3, -2], [4, -4]]])
        np.testing.assert_array_equal(
            a["stages_V"][2], np.column_stack((direct + 2, T[:3].sum(0)))
        )
        np.testing.assert_array_equal(a["stages_V"][3], np.column_stack((direct, T.sum(0))))
        np.testing.assert_array_equal(a["stages_V"][-1], geographic)
        np.testing.assert_allclose(
            a["stage_changes_V"].sum(0), a["stages_V"][-1] - a["stages_V"][0]
        )
        np.testing.assert_array_equal(
            a["rate_changes_V"], a["stages_V"][:, 1] - a["stages_V"][:, 0]
        )


def test_closed_field_equations_recover_an_unsolved_longitude_mode(evidence_packet, tmp_path):
    """Recover a known work density without an observed circuit."""
    from apex_height_work import height_profiles
    from closed_fac_coverage import panel_rule
    from footprint_current_work import (
        closed_field_equations,
        crossed_footprint_work,
        smooth_apex_profiles,
    )
    from green_apex_refinement import longitude_band_sources
    from scipy.special import roots_legendre
    from scripts.tools.closed_ribbon_bundle import _density
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    edges = np.linspace(INNER, OUTER, 9)
    fine, _, _, added = height_profiles(edges)
    u, du = panel_rule(fine, 12)
    smooth = smooth_apex_profiles(u, edges)
    radial = np.column_stack((smooth, added(u)))
    # The nonzero meridional integral requires a longitude return.
    density = 0.6 * smooth[:, 0] + smooth[:, 2]
    mode, phases = 3, 9
    work = np.zeros((radial.shape[1], phases, 2))
    work[:, 2 * mode, :] = np.pi * (radial.T @ (du * density))[:, None] * [1, -2]
    put = evidence_packet
    sol, sh = put(
        "solution",
        {"current_orders": [1, 2]},
        apex_edges=edges.tolist(),
        geometry_sha256="closed",
        voltage_unit=1,
    )
    H = np.array([[1.5]])
    X = np.array([1, -3.0]).reshape(2, 1, 1)
    step, h = put(
        "step",
        dict(drives=[[1.0]], toroidal_work=H, span_coefficients=X),
        geometry_sha256="closed",
        solution_sha256=sh,
        radial_sha256="shells",
        rule=[8, 4, 16, 4],
    )
    xt = np.column_stack(X)
    parts = tmp_path / "parts"
    parts.mkdir()
    for component, factor in (("poloidal", 2.5), ("toroidal", -1.5)):
        w = factor * work
        c = smooth.shape[1]
        arrays = dict(
            indices=[0], coarse_work=w[:c].reshape(-1, 2)[1:].T, work=w[c:].reshape(-1, 2).T
        )
        if component == "toroidal":
            arrays["energy"] = xt.T @ H @ xt
        put(
            "parts/p0" if component == "poloidal" else "parts/s0",
            arrays,
            geometry_sha256="closed",
            step_sha256=h,
            count=1,
            test_quadrature=[8],
            component=component,
            field_sha256="Green",
            radial_sha256="shells",
            rule=[8, 4, 16, 4],
        )
    closed_field_equations(tmp_path / "spectrum", sol, step, parts)
    with np.load(tmp_path / "spectrum.npz") as a:
        np.testing.assert_allclose(a["toroidal_work_V"] + a["poloidal_work_V"], work)
        norm = np.pi * du @ density**2
        gram = a["gram_by_order"].sum(0)
        np.testing.assert_allclose(gram[mode], norm * np.outer([1, -2], [1, -2]))
        np.testing.assert_array_equal(np.delete(gram, mode, axis=0), 0)
        np.testing.assert_allclose(
            radial @ a["work_density"][:, 2 * mode], density[:, None] * [1, -2]
        )
        np.testing.assert_array_equal(a["measured_toroidal_work"], a["solved_toroidal_work"])
    longitude_band_sources(tmp_path / "new-currents", sol, tmp_path / "spectrum.npz")
    with np.load(tmp_path / "new-currents.npz") as b:
        np.testing.assert_array_equal(b["signed_order"], [3, -3, 4, -4])
        # On the new rate the Riesz work is -2 times the prescribed
        # density; the candidate follows its negative, without the loop.
        B = smooth_apex_profiles(u, b["apex_edges"])
        trial = (
            B[:, :1] @ b["longitude_return"][:, 0][None]
            + B[:, 1:] @ b["meridional_return"][:, :, 0]
        )
        np.testing.assert_allclose(trial[:, 1], 2 * density, atol=1e-11)
        np.testing.assert_allclose(trial[:, [0, 2, 3]], 0, atol=1e-11)
        np.testing.assert_allclose(du @ trial[:, 1], 1.2)
        np.testing.assert_allclose(
            b["work_on_parent_V"][:, 0, 0], -4 * norm * np.array([2.5, -1.5])
        )
    # Independently integrate the physical footprint. Its projection
    # preserves the total longitude transfer, not every moment of w.
    apex, left, right, hu, hv = 1.26, 0.23, 1.14, 0.035, 0.14
    ends = [[apex, left, hu, hv], [apex, right, hu, hv]]
    geo, gh = put(
        "apertures",
        dict(endpoints=[ends], source_path=[3], width_ratio=[1.0]),
        geometry_sha256="closed",
        solution_sha256=sh,
    )
    uu, ww = panel_rule(np.unique(np.r_[edges, apex - hu, apex + hu]), 12)
    B = smooth_apex_profiles(uu, edges)
    radial_moment = ww @ (_density((uu - apex) / hu) / hu * (0.6 * B[:, 0] + B[:, 2]))
    z, w = roots_legendre(12)
    angular = (w * _density(z)) @ (
        np.sin(mode * (left + hv * z)) - np.sin(mode * (right + hv * z))
    )
    physical = radial_moment * angular * np.outer([1, -2], [2.5, -1.5])
    observed, _ = put(
        "observed",
        dict(
            fixed_drive=[1.0],
            poloidal_V=physical[None, :, 0, None],
            toroidal_V=physical[None, :, 1, None],
        ),
        footprints_sha256=gh,
        step_sha256=h,
    )
    crossed_footprint_work(tmp_path / "levels", tmp_path / "spectrum.npz", geo, observed)
    with np.load(tmp_path / "levels.npz") as a:
        for mesh, levels in zip((edges, fine), a["by_order_V"][0], strict=True):
            uu, ww = panel_rule(np.unique(np.r_[mesh, apex - hu, apex + hu]), 12)
            B = np.sqrt(ww[:, None]) * smooth_apex_profiles(uu, mesh)
            # Only the component of w orthogonal to the zero-integral
            # meridional tests can see the difference between the
            # constrained projection and the true compact lobe.
            Q = np.linalg.qr(B[:, 1:], mode="reduced")[0]
            w_perp = B[:, 0] - Q @ (Q.T @ B[:, 0])
            compact = np.sqrt(ww) * _density((uu - apex) / hu) / hu
            bias = 0.6 * w_perp @ (B[:, 0] - compact)
            expected = (radial_moment + bias) * angular * np.outer([1, -2], [2.5, -1.5])
            np.testing.assert_allclose(levels[mode], expected, atol=2e-13)
            np.testing.assert_array_equal(np.delete(levels, mode, axis=0), 0)
        np.testing.assert_array_equal(a["native_V"][0], physical)


def test_longitude_band_green_field_has_reciprocal_work_and_volume_energy(
    geometry, evidence_packet, tmp_path, monkeypatch
):
    """The new periodic currents see the same flux as their field."""
    from green_apex_fields import longitude_band_field
    from kompe import SHBasis
    from periodic_current_observation import periodic_flux_work
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_currents import INNER, OUTER

    monkeypatch.setattr(
        "green_apex_fields.physical_current_sources", lambda *args: (geometry, None, None, "chart")
    )
    rng = np.random.default_rng(1922)
    m, q, nv = 3, 8, 32
    sh = SHBasis(5, 5, legendre_method="scipy")
    edges = np.linspace(INNER, OUTER, 9)
    radial = np.linspace(INNER, OUTER, 3)
    z = roots_legendre(4)[0]
    r = (radial[:-1, None] + np.diff(radial)[:, None] * (1 + z) / 2).ravel()
    src = rng.normal(size=(len(edges) - 4, 2, 1))
    transfer = rng.normal(size=(2, 1))
    dual = rng.normal(size=(len(r), len(sh.n), 2))
    # Use direct two-leg integration, not J.T @ the magnetic dual.
    expected = 0
    for radius, field in zip(r, dual, strict=True):
        row = periodic_flux_work(
            geometry, sh, radius, None, field[:, -1:], m, q, nv, 2, apex_edges=edges
        )
        longitude = row[:, : 2 * m].reshape(2 * m)
        meridian = row[:, 2 * m :].reshape(len(src), 2 * m + 1)
        expected += longitude[-2:] @ transfer[:, 0] + np.sum(meridian[:, -2:] * src[..., 0])
    unit = 0.73
    put = evidence_packet
    case = dict(geometry_sha256="chart", solution_sha256="steady")
    rates, h = put(
        "rates", dict(radial_edges=radial, source_radii=r, offsets=[0, 4, 8], drives=[[1]]), **case
    )
    parent, _ = put(
        "parent",
        dict(source_radii=r, offsets=[0, 4, 8], degree=sh.n, order=sh.m, source_dual=dual),
        **case,
        candidate_sha256=h,
        step_sha256="switch",
    )
    source, _ = put(
        "currents",
        dict(
            apex_edges=edges,
            drives=[[1]],
            signed_order=[m, -m],
            meridional_return=src,
            longitude_return=transfer,
            work_on_parent_V=[[[unit * expected]], [[0.0]]],
        ),
        **case,
        step_sha256="switch",
        voltage_unit=unit,
    )
    longitude_band_field(tmp_path / "field", source, rates, parent, source_rule=(q, nv), workers=1)
    with np.load(tmp_path / "field.npz") as b:
        np.testing.assert_allclose(b["parent_source_work_V"], b["parent_test_work_V"], atol=3e-12)
        P = b["source_work"].sum(0)
        assert P[0, 0] > 0
        np.testing.assert_allclose(P, b["volume_work"].sum(0), rtol=2e-12)
        np.testing.assert_allclose(
            P, np.einsum("ria,rib->ab", b["current_df"], b["source_dual"]), rtol=2e-12
        )
    longitude_band_field(
        tmp_path / "higher", source, rates, parent, source_rule=(q, nv), workers=1, energy_degree=9
    )
    with np.load(tmp_path / "field.npz") as b, np.load(tmp_path / "higher.npz") as h:
        # Changing harmonic degree must not change the included modes.
        np.testing.assert_allclose(h["source_work"][:5], b["source_work"], atol=1e-15)
        np.testing.assert_allclose(h["source_work"], h["volume_work"], atol=1e-15)
        assert h["source_work"][5:].sum() > 0
        assert "source_dual" not in h  # no mixed-resolution magnetic operator


def test_driven_load_steps_fit_independent_physical_fields(form):
    """Fit physical fields with FAC amplitudes free at each step."""
    from current_krylov import driven_load_steps

    rng = np.random.default_rng(620)
    old, facs, drives = 8, 4, 2
    B = rng.normal(size=(35, old + drives + facs))
    target = rng.normal(size=(len(B), drives))
    F = np.zeros((facs, B.shape[1]))
    F[:, old - facs : old] = np.eye(facs)
    initial = np.zeros((B.shape[1], drives))
    initial[:old] = np.linalg.lstsq(B[:, :old], target, rcond=None)[0]
    states = driven_load_steps(B.T @ B, -B.T @ target, F, initial)
    applied = B[:, old : old + drives] + B[:, -facs:] @ (F @ initial)
    basis = np.column_stack((B[:, :old], applied))
    first = np.linalg.lstsq(basis, target, rcond=None)[0]
    np.testing.assert_allclose(B @ states[1], basis @ first, atol=4e-14)
    delta_fac = F[:, :old] @ (first[:old] - initial[:old])
    basis = np.column_stack((basis, B[:, -facs:] @ delta_fac))
    second = np.linalg.lstsq(basis, target, rcond=None)[0]
    np.testing.assert_allclose(B @ states[2], basis @ second, atol=4e-14)
    np.testing.assert_allclose(states[-1], np.linalg.lstsq(B, target, rcond=None)[0], atol=4e-14)


def test_circuit_dual_norm_is_the_maximum_on_physical_fields(form):
    """Maximize flux on the actual fields, not their coordinates."""
    from compact_current_complement import magnetic_observer_norm

    rng = np.random.default_rng(2751)
    B = rng.normal(size=(19, 6))
    circuits = rng.normal(size=(4, 2, len(B)))
    # A unit magnetic field can see exactly the projection of a
    # circuit's covector onto the represented field samples.
    Q, _ = np.linalg.qr(B)
    expected = np.linalg.norm(circuits @ Q, axis=-1)
    for basis in (B, B @ rng.normal(size=(6, 6)) * np.logspace(-5, 5, 6)):
        measured = magnetic_observer_norm(basis.T @ basis, circuits @ basis)
        np.testing.assert_allclose(measured, expected, rtol=1e-12)


def test_ribbon_work_bounds_only_the_visible_part_of_the_error(form):
    """Independent test fields see a projection, not the full error."""
    from ribbon_current_work import projected_error_gram

    rng = np.random.default_rng(492)
    field, _ = np.linalg.qr(rng.normal(size=(11, 11)))
    error = rng.normal(size=(11, 3))
    for n in (4, 8, 11):
        test = field[:, :n] @ rng.normal(size=(n, n)) * np.logspace(-5, 5, n)
        actual = projected_error_gram(test.T @ test, test.T @ error)
        seen, unseen = field[:, :n].T @ error, field[:, n:].T @ error
        np.testing.assert_allclose(actual, seen.T @ seen, atol=2e-11)
        np.testing.assert_allclose(error.T @ error - actual, unseen.T @ unseen, atol=2e-11)


def test_ribbon_energy_uses_the_same_rates_and_every_shell(evidence_packet, tmp_path):
    """Bound the error with source work, not the flux observation."""
    from ribbon_current_work import balance

    geo, unit, rule = dict(geometry_sha256="lines"), 12.0, [7, 3, 12, 8]
    ring, rh = evidence_packet("ring", {}, voltage_unit=unit, **geo)
    step, sh = evidence_packet(
        "step",
        dict(magnetic_work=10 * np.ones((3, 1, 1))),
        rule=rule,
        radial_sha256="all shells",
        **geo,
    )
    common = dict(footprints_sha256=rh, **geo)
    P, T = np.array([[2.0, -0.5], [-0.5, 1.0]]), np.array([[1.0, 0.2], [0.2, 3.0]])
    p = np.array([[[1.0], [-0.3]], [[-0.2], [0.8]]])
    t = np.array([[[-0.4], [0.2]], [[0.25], [-1.0]]])
    survey, _ = evidence_packet(
        "circuits",
        dict(poloidal_V=unit * p + 0.02, toroidal_V=unit * t, fixed_drive=[1.0]),
        step_sha256=sh,
        shell_rule=rule,
        toroidal_test_order=8,
        radial_sha256="all shells",
        **common,
    )
    source, _ = evidence_packet(
        "P", dict(source_work=P, volume_work=P, rate_work=p), step_sha256=sh, **common
    )
    shells = [
        evidence_packet(
            f"T{i}",
            dict(shells=[i], source_work=T / 2, volume_work=T / 2),
            radial_sha256="all shells",
            count=2,
            rule=rule,
            **common,
        )[0]
        for i in (0, 1)
    ]
    dest = tmp_path / "bound.npz"
    with pytest.raises(ValueError, match="shell"):
        balance(dest, ring, step, survey, source, shells[:1])
    balance(dest, ring, step, survey, source, shells[::-1])
    with np.load(dest) as a:
        expected = [v.T @ np.linalg.solve(P + T, v) / 10 for v in (p + t).transpose(1, 0, 2)]
        np.testing.assert_allclose(a["fixed_missing_energy_fraction"], np.ravel(expected))
        np.testing.assert_allclose(a["poloidal_work_minus_flux_V"], -0.02)


def test_ribbon_fac_source_uses_both_legs_and_the_physical_radius(form, geometry):
    """Compare DF coefficients to direct dipole current integrals."""
    pytest.importorskip("ducc0")
    from kompe import SHBasis
    from ribbon_current_work import ribbon_current_df
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, perimeter_harmonics

    tube = ClosedRibbonBundle(1.31, 0.01, 0.19, 0.06, 0.047)
    pair = [
        [tube.apex, tube.longitude + sign * tube.span / 2, tube.du, tube.dv] for sign in (-1, 1)
    ]
    sh = SHBasis(5, 5, legendre_method="scipy")
    radii = [1.11, 1.33, 1.4]
    actual = ribbon_current_df(geometry, sh, [pair, pair[::-1]], radii, 24)
    norm = 4 * np.pi * sh.n * (sh.n + 1) / (2 * sh.n + 1)
    for k, r in enumerate(radii):
        expected = np.zeros_like(norm)
        for x, dl, _ in tube.shell_crossings(geometry, r, 32):
            expected += perimeter_harmonics(x, dl, None, sh)[0][2] / (r**2 * norm)
        np.testing.assert_allclose(actual[k, :, 0], expected, atol=3e-12)
        np.testing.assert_allclose(actual[k, :, 1], -expected, atol=3e-12)


def test_ribbon_voltage_distinguishes_source_currents_from_test_shapes(evidence_packet, tmp_path):
    """Recover signed source contributions for two independent rates."""
    from closed_ribbon_survey import source_contributions

    rng = np.random.default_rng(428)
    common = dict(geometry_sha256="traced", solution_sha256="gap")
    unit, rule = 3.25, [8, 5, 16, 5]
    ring, rh = evidence_packet("ring", {}, voltage_unit=unit, **common)
    currents = rng.normal(size=(3, 5, 4))
    edges = dict(apex_edges=[1.0, 1.5, 2.0])
    old, oh = evidence_packet("old", dict(fine_currents=currents[..., :3], **edges), **common)
    new, nh = evidence_packet("new", dict(fine_currents=currents, **edges), **common)
    X = rng.normal(size=(3, 3, 2))
    step, kh = evidence_packet(
        "step", dict(fine_coefficients=X), sources_sha256=oh, rule=rule, **common
    )
    pp, tt = rng.normal(size=(2, 6, 4))
    # Independent magnetic fields of the other FACs/sheets and the
    # three represented trial FACs, with one unexcited measured column.
    original = rng.normal(size=(6, 2, 2, 2))
    fac = np.stack(
        [np.stack([A[:, :3] @ x for x in X[[0, -1]]], axis=1) for A in (pp, tt)], axis=1
    )
    total = original + fac
    ring_meta = dict(footprints_sha256=rh, **common)
    measure = dict(sources_sha256=nh, **ring_meta)
    s, _ = evidence_packet(
        "survey",
        dict(poloidal_V=total[:, 0], toroidal_V=total[:, 1], fixed_drive=[1.0, 0.0]),
        step_sha256=kh,
        shell_rule=rule,
        radial_sha256="radial",
        **ring_meta,
    )
    p, _ = evidence_packet("p", dict(poloidal_V=pp), **measure)
    parts = [
        evidence_packet(
            f"t{i}",
            dict(shells=[i], fac_work=tt * w / unit),
            count=2,
            rule=rule,
            radial_sha256="radial",
            **measure,
        )[0]
        for i, w in enumerate((0.2, 0.8))
    ]
    args = (tmp_path / "split", ring, step, old, new, s, p)
    with pytest.raises(ValueError, match="every physical shell"):
        source_contributions(*args, [parts[0], parts[0]])
    source_contributions(*args, parts)
    with np.load(tmp_path / "split.npz") as result:
        np.testing.assert_allclose(result["original_V"], original, atol=2e-14)
        np.testing.assert_allclose(result["fac_V"], fac, atol=2e-14)


def test_ribbon_field_can_be_observed_without_native_voltage_rows(evidence_packet, tmp_path):
    """The geographic comparison must not alter the ring voltage."""
    from closed_ribbon_survey import balance

    packet = evidence_packet
    geo, rule, drives = dict(geometry_sha256="lines"), [5, 3, 9, 4], np.eye(2)
    trial, rh = packet(
        "ring", dict(endpoints=np.zeros((3, 2, 4)), apex_longitude_rad=[0, 1, 2]), **geo
    )
    step, sh = packet("rates", dict(drives=drives), rule=rule, radial_sha256="shells", **geo)
    packet(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119",
        dict(physical_drive_gram=drives),
        **geo,
    )
    meta = dict(footprints_sha256=rh, step_sha256=sh, **geo)
    P, T = np.arange(12.0).reshape(3, 2, 2), np.ones((3, 2, 2))
    p, _ = packet("p", dict(poloidal_V=P), **meta)
    t, _ = packet(
        "t",
        dict(indices=[0], toroidal_V=T, toroidal_by_order_V=np.stack((-T, 2 * T))),
        count=1,
        rule=rule,
        radial_sha256="shells",
        test_quadrature=[4],
        **meta,
    )
    ref = np.arange(16.0).reshape(2, 2, 2, 2)
    c, _ = packet(
        "geographic",
        dict(
            cases=[[1, 32, 48], [0, 32, 48]], components_V=ref, drives=drives, fixed_drive=[0, 1]
        ),
        step_sha256=sh,
    )
    out = tmp_path / "observed"
    balance(out, trial, step, c, p, [t], geographic_control=[32, 48])
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_array_equal(a["toroidal_by_order_V"], np.stack((-T, 2 * T)))
        np.testing.assert_array_equal(a["fixed_drive_V"], (P + T)[..., 1])
        np.testing.assert_array_equal(
            a["geographic_control_difference_V"], np.stack((P[0], T[0])) - ref[:, 1].swapaxes(0, 1)
        )
        assert "native_control_replay_V" not in a


def test_ribbon_flux_keeps_signed_geographic_degrees(form, monkeypatch):
    """Opposite fluxes from different degrees must cancel in the sum."""
    from types import SimpleNamespace

    import green_switch_iteration as green

    sh = SimpleNamespace(n=np.array([2, 1, 3, 1]))
    currents = [np.arange(16.0).reshape(2, 4, 2) - 4, np.arange(8.0).reshape(1, 4, 2) - 5]
    radii = [1.2, 1.3, 1.7]
    rng = np.random.default_rng(212)
    weights = [rng.normal(size=(len(x), 4, 4)) for x in currents]
    monkeypatch.setattr(green, "poloidal_perimeters", lambda *_: ([], []))
    monkeypatch.setattr(
        green,
        "panel_poloidal_weights",
        lambda *args, intervals: ((radii[:2], radii[2:])[intervals[0]], weights[intervals[0]]),
    )
    args = (None, sh, np.zeros((2, 2, 4)), [1, 1.5, 2], radii, currents)
    pieces = sum(
        green.flux_by_degree(sh.n, W[:, :, ::2] - W[:, :, 1::2], J)
        for W, J in zip(weights, currents, strict=True)
    )
    expected = np.zeros_like(pieces)
    for source, W in zip(currents, weights, strict=True):
        for m, ell in enumerate(sh.n):
            expected[ell] += (W[:, m, ::2] - W[:, m, 1::2]).T @ source[:, m]
    np.testing.assert_allclose(pieces, expected, atol=1e-14)
    np.testing.assert_allclose(pieces.sum(axis=0), green.green_perimeter_work(*args), atol=1e-14)


def test_ribbon_source_reprojection_preserves_each_rate_and_family(
    evidence_packet, tmp_path, monkeypatch
):
    """Reprojection must preserve signed rates from both families."""
    import closed_ribbon_survey as survey
    import green_apex_fields
    import green_switch_iteration
    import poloidal_current_spectrum
    from kompe import SHBasis

    put, geo = evidence_packet, dict(geometry_sha256="g")
    _, bh = put("bisected-apex-switch-20261125", {}, **geo)
    sol, sh = put(
        "solution", dict(old_indices=[0], profile=[0], signed_order=[1]), baseline_sha256=bh, **geo
    )
    common = dict(solution_sha256=sh, **geo)
    y, yh = put(
        "sources", dict(fine_currents=np.array([[[1.0, -2.0]]]), apex_edges=[1.0, 2.0]), **common
    )
    old = np.array([[[1.0, 3.0]], [[-2.0, 4.0]]])
    fac = np.array([[[1.0, 0.0], [2.0, -1.0]], [[-2.0, 3.0], [0.0, 1.0]]])
    k, _ = put(
        "rates",
        dict(old_physical_currents=old, fine_coefficients=fac),
        sources_sha256=yh,
        **common,
    )
    unit = 2.5
    ring, _ = put("circuits", dict(endpoints=np.zeros((2, 2, 4))), voltage_unit=unit, **common)
    radii = np.array([1.1, 1.3, 1.6])
    grid, gh = put(
        "grid",
        dict(radial_edges=[1, 1.4, 2], source_radii=radii, offsets=[0, 2, 3], degree=[1]),
        **common,
    )
    field, _ = put(
        "field", {}, directions_sha256=yh, candidate_sha256=gh, source_quadrature=[4, 12], **common
    )
    monkeypatch.setattr(survey, "physical_current_sources", lambda *_: (None, None, None, "g"))

    def original(*args, source_refinement):
        assert source_refinement == 1.5
        return lambda h, r: r * h.n[:, None] * args[-1][0]

    def released(_, h, r, edges, A, *q):
        assert q == (6, 18)
        return None, r**2 * (h.m[:, None] + 1) * A[0, 0]

    monkeypatch.setattr(poloidal_current_spectrum, "current_spectrum", original)
    monkeypatch.setattr(green_apex_fields, "closed_apex_spectrum", released)

    def weights(_, h, ends, edges, rr, off, intervals):
        for i in intervals:
            yield i, np.broadcast_to([1.0, -3.0], (off[i + 1] - off[i], len(h.n), 2))

    monkeypatch.setattr(green_switch_iteration, "green_perimeter_weights", weights)
    out = tmp_path / "measured"
    survey.physical_poloidal_flux(
        out, ring, sol, k, grid, y, field, degree=3, interval=(0, 2), source_refinement=1.5
    )
    h = SHBasis(3, 3, legendre_method="scipy")
    with np.load(out.with_suffix(".npz")) as v:
        bands = v["poloidal_by_degree_V"]
        for i, rr in enumerate((radii[:2], radii[2:])):
            for degree in (1, 2, 3):
                modes = h.n == degree
                for site, weight in enumerate((1.0, -3.0)):
                    scale = unit * weight
                    expected_old = scale * rr.sum() * degree * sum(modes) * old[:, 0]
                    expected_fac = (
                        scale * (rr @ rr) * (h.m[modes] + 1).sum() * (fac[:, 0] - 2 * fac[:, 1])
                    )
                    np.testing.assert_allclose(bands[i, degree, site, 0], expected_old)
                    np.testing.assert_allclose(bands[i, degree, site, 1], expected_fac)


def test_poloidal_refinement_distinguishes_shared_modes_from_added_flux(evidence_packet, tmp_path):
    """Opposite shell errors cancel in total, not in the local audit."""
    from closed_ribbon_survey import poloidal_refinement

    put = evidence_packet
    tags = dict(geometry_sha256="g", step_sha256="rates", footprints_sha256="ring")
    rng = np.random.default_rng(219)
    old = rng.normal(size=(2, 3, 2, 2, 2, 3))
    high = rng.normal(size=(2, 2, *old.shape[2:]))
    delta = np.zeros_like(old)
    delta[:, 1, 0, 1, 0, 0] = [0.3, -0.3]
    bands = np.concatenate((old + delta, high), axis=1)
    native, _ = put("native", dict(source_interval_V=old), **tags)
    P = old.sum(axis=(0, 1, 3))
    T = rng.normal(size=P.shape)
    d = np.array([1.0, -0.5, 0.3])
    survey, _ = put("earlier", dict(poloidal_V=P, toroidal_V=T, fixed_drive=d), **tags)
    grid, grid_sha = put(
        "native-grid", dict(degree=[0, 1, 2], offsets=[0, 5, 8]), geometry_sha256="g"
    )
    parts = [
        put(
            f"volume-{i}",
            dict(intervals=[i], poloidal_by_degree_V=bands[i : i + 1]),
            count=2,
            grid_sha256=grid_sha,
            sources_sha256="FACs",
            source_quadrature=[6, 64],
            **tags,
        )[0]
        for i in (1, 0)
    ]
    out = tmp_path / "budget"
    poloidal_refinement(out, survey, native, parts)
    with np.load(out.with_suffix(".npz")) as res:
        np.testing.assert_allclose(res["shared_change_by_interval_V"], delta.sum(1), atol=1e-14)
        np.testing.assert_allclose(
            res["max_shared_mode_change_by_interval_and_source_V"],
            [[0, 0.3], [0, 0.3]],
            atol=1e-14,
        )
        np.testing.assert_allclose(res["new_band_V"], high.sum(axis=(0, 1)))
        np.testing.assert_allclose(res["fixed_drive_V"], (T + bands.sum(axis=(0, 1, 3))) @ d)
        np.testing.assert_allclose(res["native_source_replay_V"], 0)
    with pytest.raises(ValueError, match="every radial interval"):
        poloidal_refinement(out, survey, native, [parts[0], parts[0]])

    # The intervening held-FAC experiment is not one of the two
    # physical source fields projected at higher degree.
    def with_middle(values):
        return np.stack((values[:, 0], np.full_like(values[:, 0], 75), values[:, 1]), axis=1)

    measured, _ = put(
        "source-rows",
        dict(poloidal_V=with_middle(P), toroidal_V=with_middle(T), fixed_drive=d),
        **tags,
    )
    out = tmp_path / "fixed-rates"
    poloidal_refinement(out, measured, grid, parts, native_grid=True)
    with np.load(out.with_suffix(".npz")) as res:
        np.testing.assert_allclose(res["shared_field_difference_V"], 0, atol=1e-13)
        np.testing.assert_allclose(res["fixed_drive_V"], (T + bands.sum(axis=(0, 1, 3))) @ d)
        assert "shared_change_by_interval_V" not in res

    # Matched height/longitude pairs were measured without the
    # represented control. An earlier toroidal cutoff is not T.
    pair, _ = put(
        "pair",
        dict(poloidal_V=P[None], toroidal_V=np.stack((3 * T[None], T[None])), fixed_drive=d),
        directions=["apex radius", "apex longitude"],
        **tags,
    )
    native, _ = put(
        "with-control",
        dict(source_interval_V=np.concatenate((4 * old[:, :, :1], old), axis=2)),
        **tags,
    )
    parts = [
        put(
            f"pair-{i}",
            dict(
                intervals=[i],
                poloidal_by_degree_V=np.concatenate(
                    (8 * bands[i : i + 1, :, :1], bands[i : i + 1]), axis=2
                ),
            ),
            count=2,
            grid_sha256=grid_sha,
            sources_sha256="FACs",
            source_quadrature=[6, 64],
            **tags,
        )[0]
        for i in (1, 0)
    ]
    out = tmp_path / "paired-budget"
    poloidal_refinement(out, pair, native, parts)
    with np.load(out.with_suffix(".npz")) as res:
        np.testing.assert_allclose(res["shared_change_by_interval_V"], delta.sum(1), atol=1e-14)
        np.testing.assert_allclose(res["new_band_V"], high.sum(axis=(0, 1)))
        np.testing.assert_allclose(res["fixed_drive_V"], (T + bands.sum(axis=(0, 1, 3))) @ d)


def test_reciprocal_ribbon_rows_apply_to_changed_rates_and_only_measured_sources(
    evidence_packet, tmp_path
):
    """Use every shell, both field components and the actual FACs."""
    from ribbon_source_observer import assemble, observe

    put = evidence_packet
    rng = np.random.default_rng(61)
    # Circuit, poloidal/toroidal component, physical source.
    original, fac = [rng.normal(size=(2, 2, n)) for n in (3, 2)]
    angles = [0.2, 1.7]
    common = dict(geometry_sha256="g", solution_sha256="units")
    ring, fh = put("ring", dict(apex_longitude_rad=angles), **common)
    sources, wh = put("two-FACs", {}, candidate_sha256="green", **common)
    put(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119",
        dict(physical_drive_gram=np.eye(2)),
        geometry_sha256="g",
    )
    rule = [12, 3, 8, 4]
    tags = dict(**common, rule=rule, radial_sha256="radial", trial_order=["previous", "free"])
    d = np.array([1.5, -0.2])
    old = rng.normal(size=(2, 3, 2))
    y = rng.normal(size=(2, 1, 2))

    def pointwise(rows, rates):
        return np.einsum("rcn,snd->rcsd", rows, rates)

    old_V = pointwise(original, old)
    field = old_V + pointwise(fac[:, :, :1], y)
    step, kh = put(
        "old-step",
        dict(old_physical_currents=old, fine_coefficients=y, drives=np.eye(2)),
        sources_sha256="one-FAC",
        **tags,
    )
    survey, _ = put(
        "direct",
        dict(poloidal_V=field[:, 0], toroidal_V=field[:, 1], fixed_drive=d),
        step_sha256=kh,
        footprints_sha256=fh,
        shell_rule=rule,
    )
    facs, _ = put(
        "measured-FAC-fields",
        dict(fac_basis_V=fac.swapaxes(0, 1), original_V=old_V),
        step_sha256=kh,
        footprints_sha256=fh,
        sources_sha256="one-FAC",
        measured_sources_sha256=wh,
    )
    parts = []
    for i, v in enumerate((0.36, 0.64)):
        for comp, row, more in [
            ("poloidal", v * original[None, :, 0], dict(grid_sha256="green")),
            ("toroidal", v * original[:, 1], dict(rule=rule, radial_sha256="radial")),
        ]:
            parts.append(
                put(
                    f"{comp}-{i}",
                    dict(indices=[i], original_V=row),
                    component=comp,
                    footprints_sha256=fh,
                    count=2,
                    **common,
                    **more,
                )[0]
            )
    bank = tmp_path / "observer"
    assemble(bank, ring, step, survey, facs, sources, parts[::-1])
    with np.load(bank.with_suffix(".npz")) as a:
        for key in ("reference_original_difference_V", "reference_total_difference_V"):
            np.testing.assert_allclose(a[key], 0, atol=2e-14)
    new = rng.normal(size=(3, 3, 2))
    released = rng.normal(size=(3, 2, 2))
    for name, xx, yy, used, sha in [
        ("previous", old, y, fac[:, :, :1], "one-FAC"),
        ("expanded", new, released, fac, wh),
    ]:
        states = ["previous", "free"] if len(xx) == 2 else ["previous", "neighbours", "free"]
        changed, _ = put(
            name,
            dict(drives=np.eye(2), old_physical_currents=xx, fine_coefficients=yy),
            sources_sha256=sha,
            **(tags | {"trial_order": states}),
        )
        out = tmp_path / f"seen-{name}"
        observe(out, changed, bank.with_suffix(".npz"))
        total = (pointwise(original, xx) + pointwise(used, yy)).sum(1)
        assert json.loads(out.with_suffix(".json").read_text())["states"] == states
        with np.load(out.with_suffix(".npz")) as a:
            np.testing.assert_allclose(a["fixed_drive_V"], total @ d)
            np.testing.assert_allclose(
                a["normalized_drive_span_max_V"], np.linalg.norm(total, axis=-1)
            )
    with pytest.raises(ValueError, match="every source interval and shell"):
        assemble(tmp_path / "incomplete", ring, step, survey, facs, sources, parts[:-1])


def test_refined_perimeters_keep_the_physical_sources_and_ring_supports(evidence_packet, tmp_path):
    """Pair manufactured shell fields directly with signed currents."""
    from refined_field_residual import source_increment
    from ribbon_source_observer import refined_perimeters

    rng = np.random.default_rng(2027)
    put = evidence_packet
    native_rule = [12, 8, 20, 4]
    tags = dict(geometry_sha256="g", solution_sha256="s", radial_sha256="r", sources_sha256="fac")
    ends = rng.normal(size=(3, 2, 4))
    native_feet, fh = put("physical-ring", dict(endpoints=ends))
    merged, mh = put(
        "held-out", dict(endpoints=ends[1:], apex_longitude_rad=[1, 2]), geometry_sha256="g"
    )
    C = rng.normal(size=(4, 2))
    A = np.eye(3)
    A[:, 1] = [0.5, -0.25, 0.7]
    coords, _ = put("coords", dict(replaced=[1], change=A[:, 1:2]), geometry_sha256="g")
    physical = np.vstack((A @ C[:3], C[3:]))
    X = rng.normal(size=(2, 2, 2))
    original = rng.normal(size=(3, 2, 4))
    ring, _ = put(
        "observer",
        dict(
            apex_longitude_rad=[0, 1, 2],
            old_source_V=original[:, :, :3],
            fine_source_V=original[:, :, 3:],
            drives=np.eye(2),
            fixed_drive=[0.2, 1.0],
        ),
        footprints_sha256=fh,
        provenance={str(native_feet): fh},
        shell_rule=native_rule,
        **tags,
    )
    control = rng.normal(size=(2, 1, 4))
    step, sh = put(
        "step",
        dict(
            current_coordinates=C,
            paths=[7],
            span_coefficients=X,
            drives=np.eye(2),
            old_physical_currents=physical[:3] @ X,
            fine_coefficients=physical[3:] @ X,
            basis_poloidal_V=control[0] @ physical,
            basis_toroidal_V=control[1] @ physical,
        ),
        rule=native_rule,
        step_sha256="previous",
        preparation_sha256="basis",
        **tags,
    )
    change = tmp_path / "source-change"
    source_increment(change, step, coords)
    with np.load(change.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["coordinates"], X[-1] - X[0])
        np.testing.assert_allclose(
            np.vstack((a["old_physical_currents"], a["fine_coefficients"])),
            physical @ X[-1] - physical @ X[0],
        )
    # Two genuinely different shell fields, including the control.
    F = rng.normal(size=(2, 3, 4))
    (tmp_path / "shells").mkdir()
    for i, value in enumerate(F):
        put(
            f"shells/s{i}",
            dict(original_V=value[:, :3], fine_V=value[:, 3:], indices=[i]),
            count=2,
            rule=[20, *native_rule[1:]],
            footprints_sha256=mh,
            control_paths=[7],
            control_traces_sha256="traces",
            **tags,
        )
    out = tmp_path / "reobserved"
    refined_perimeters(out, merged, step, coords, tmp_path / "shells", [ring])
    P = np.vstack((original[1:, 0], control[0]))
    with np.load(out.with_suffix(".npz")) as a:
        np.testing.assert_allclose(a["refined_toroidal_V"], F.sum(0) @ physical)
        np.testing.assert_allclose(
            a["refined_observation_at_native_rate_V"], (P + F.sum(0)) @ (physical @ X)
        )
        np.testing.assert_allclose(a["toroidal_trial_minus_physical_V"], 0, atol=1e-13)
        for k, toroidal in enumerate((original[1:, 1], F.sum(0)[:2])):
            expected = (original[1:, 0] + toroidal) @ (physical @ X)
            np.testing.assert_allclose(a["physical_ring_V"][k], expected.swapaxes(0, 1))

    # The rings have physical rows for the new field. The parent's
    # separately stored control rows do not.
    C1 = np.column_stack((C, rng.normal(size=4)))
    X1 = rng.normal(size=(3, 3, 2))
    X1[0] = np.vstack((X[-1], np.zeros(2)))
    released, h = put(
        "released",
        dict(current_coordinates=C1, span_coefficients=X1, drives=np.eye(2)),
        parent_sha256=sh,
    )
    out = tmp_path / "reobserved-release"
    refined_perimeters(out, merged, step, coords, tmp_path / "shells", [ring], released=released)
    sources = np.vstack((A @ C1[:3], C1[3:])) @ X1
    assert json.loads(out.with_suffix(".json").read_text())["step_sha256"] == h
    with np.load(out.with_suffix(".npz")) as a:
        assert not len(a["paths"])
        np.testing.assert_allclose(a["toroidal_trial_minus_physical_V"], 0, atol=1e-13)
        for k, toroidal in enumerate((original[1:, 1], F.sum(0)[:2])):
            expected = (original[1:, 0] + toroidal) @ sources
            np.testing.assert_allclose(a["physical_ring_V"][k], expected.swapaxes(0, 1))

    # The same observing field can test sources before they are
    # released. No unsolved coefficient is a physical rate.
    W = rng.normal(size=(3, 2))
    direction, wh = put("pending", dict(equation_direction=W, drives=np.eye(2)), step_sha256=sh)
    out = tmp_path / "pending-columns"
    refined_perimeters(
        out, merged, step, coords, tmp_path / "shells", [ring], directions=direction
    )
    with np.load(out.with_suffix(".npz")) as a:
        assert a["physical_ring_V"].shape == (2, 2, 1, 2)
        np.testing.assert_allclose(
            a["refined_toroidal_V"][:, C.shape[1] :], F.sum(0)[:2, :3] @ A @ W
        )
        np.testing.assert_allclose(a["native_rate_V"][0], a["physical_ring_V"][0, :, 0])
    assert json.loads(out.with_suffix(".json").read_text())["directions_sha256"] == wh


def test_curved_test_dual_measures_every_source_once(evidence_packet, tmp_path):
    """Measure mutual work directly on physical radial nodes."""
    from ribbon_current_work import extend_source_rows, source_rows

    put = evidence_packet
    rng = np.random.default_rng(6913)
    r = np.array([1.1, 1.3, 1.6])
    D = rng.normal(size=(3, 4, 2))
    # The third original spectrum is stored in a separate source bank.
    old = rng.normal(size=(3, 4, 3))
    fine = rng.normal(size=(3, 4, 2))
    currents = rng.normal(size=(5, 3))
    grid, gh = put(
        "grid",
        dict(source_radii=r, equation_candidate=currents[:, :1], degree=[2, 1, 2, 1]),
        geometry_sha256="traced",
        solution_sha256="forcing",
        radial_sha256="nodes",
    )
    dual, _ = put(
        "test-field",
        dict(source_dual=D),
        geometry_sha256="traced",
        footprints_sha256="ring",
        grid_sha256=gh,
    )
    fac, _ = put(
        "added",
        dict(source_radii=r, current_df=fine),
        candidate_sha256=gh,
        geometry_sha256="traced",
        directions_sha256="FACs",
    )
    first, fh = put("first", dict(equation_direction=currents[:, 1:2]))
    third, th = put(
        "third",
        dict(equation_direction=currents[:, 2:]),
        candidate_sha256=gh,
        geometry_sha256="traced",
        solution_sha256="forcing",
        sources_sha256="FACs",
    )
    for name, key, A, tag in [
        ("initial", "old_df", old[:, :, :2], dict(candidate_sha256=gh, response_sha256=fh)),
        ("new", "direction_df", old[:, :, 2:], dict(direction_sha256=th, radial_sha256="nodes")),
    ]:
        (tmp_path / name).mkdir()
        for i, ids in enumerate((slice(0, 1), slice(1, 3))):
            put(f"{name}/p{i}", {"radii": r[ids], key: A[ids]}, **tag)
    source_rows(
        tmp_path / "work",
        dual,
        grid,
        fac,
        first,
        tmp_path / "initial",
        [(third, tmp_path / "new")],
    )
    with np.load(tmp_path / "work.npz") as a:
        np.testing.assert_array_equal(a["original_patterns"], currents)
        np.testing.assert_allclose(a["original_work"], np.einsum("qmt,qmj->tj", D, old))
        np.testing.assert_allclose(a["fac_work"], np.einsum("qmt,qmj->tj", D, fine))

    source_rows(
        tmp_path / "bands",
        dual,
        grid,
        fac,
        first,
        tmp_path / "initial",
        [(third, tmp_path / "new")],
        by_degree=True,
    )
    with np.load(tmp_path / "bands.npz") as a:
        for name, field in (("original", old), ("fac", fine)):
            spectrum = a[name + "_by_degree"]
            np.testing.assert_array_equal(spectrum[0], 0)
            for degree, cols in ((1, [1, 3]), (2, [0, 2])):
                expected = np.einsum("qmt,qmj->tj", D[:, cols], field[:, cols])
                np.testing.assert_allclose(spectrum[degree], expected)
            np.testing.assert_allclose(a[name + "_work"], np.einsum("qmt,qmj->tj", D, field))

    # Adding a source later must give the identical physical work,
    # including the columns for the previously tested curved FACs.
    source_rows(tmp_path / "first-work", dual, grid, fac, first, tmp_path / "initial", [])
    previous = tmp_path / "first-work.npz"
    extend_source_rows(tmp_path / "extended", previous, dual, grid, third, tmp_path / "new")
    with np.load(tmp_path / "work.npz") as full, np.load(tmp_path / "extended.npz") as ext:
        for key in full.files:
            np.testing.assert_array_equal(ext[key], full[key])
    source_rows(
        tmp_path / "earlier-bands",
        dual,
        grid,
        fac,
        first,
        tmp_path / "initial",
        [],
        by_degree=True,
    )
    extend_source_rows(
        tmp_path / "later-bands",
        tmp_path / "earlier-bands.npz",
        dual,
        grid,
        third,
        tmp_path / "new",
    )
    with np.load(tmp_path / "later-bands.npz") as a:
        J = np.concatenate((old, fine), axis=-1)
        for degree, cols in ((1, [1, 3]), (2, [0, 2])):
            expected = np.einsum("qmt,qmj->tj", D[:, cols], J[:, cols])
            np.testing.assert_allclose(
                np.column_stack((a["original_by_degree"][degree], a["fac_by_degree"][degree])),
                expected,
            )
    other, _ = put(
        "different-field",
        dict(source_dual=2 * D),
        geometry_sha256="traced",
        footprints_sha256="ring",
        grid_sha256=gh,
    )
    with pytest.raises(AssertionError, match="ribbon test field changed"):
        extend_source_rows(tmp_path / "mixed", previous, other, grid, third, tmp_path / "new")


def test_ribbon_work_bound_matches_joint_field_minimum(evidence_packet, tmp_path):
    """Bound a physical field using both families of work equations."""
    from ribbon_current_work import trial_balance

    put = evidence_packet
    rng = np.random.default_rng(4769)
    ap, at = rng.normal(size=(2, 8, 3))  # Original currents and one fine FAC.
    qp, qt = rng.normal(size=(2, 8, 3))  # One control and two held-out loops.
    C = np.array([[1.0, 0.2], [0.0, 0.0], [0.0, 1.0]])
    P, T = ap.T @ ap, at.T @ at
    gp, gt = qp.T @ qp, qt.T @ qt
    bp, bt = qp.T @ ap, qt.T @ at
    H = C.T @ (P + T) @ C
    X, U = rng.normal(size=(2, 2, 2))
    energy = X.T @ H @ X
    common = dict(solution_sha256="loads", geometry_sha256="traced")
    step, sh = put(
        "held-state",
        dict(
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            upper_work=U,
            span_coefficients=[X],
            magnetic_work=[energy],
            drives=np.eye(2),
        ),
        **common,
        radial_sha256="shells",
        rule=[4, 3, 8, 4],
        sources_sha256="FACs",
    )
    eq, _ = put("tests", dict(current_coordinates=C), step_sha256=sh, candidate_sha256="grid")
    coord, _ = put(
        "physical",
        dict(change=np.empty((2, 0)), replaced=np.array([], dtype=int)),
        geometry_sha256="traced",
    )
    geo, fh = put("footprints", {}, voltage_unit=7.0)
    p = bp.copy()
    p[1, 0] += 0.4  # Deliberately make the perimeter differ from the source test.
    flux = 7 * np.stack((p, bt), axis=1)
    obs, _ = put(
        "observer",
        dict(
            drives=np.eye(2),
            fixed_drive=[0.5, 1.0],
            old_source_V=flux[:, :, :2],
            fine_source_V=flux[:, :, 2:],
        ),
        **common,
        sources_sha256="FACs",
        radial_sha256="shells",
        shell_rule=[4, 3, 8, 4],
        reference_step_sha256="reference",
        footprints_sha256=fh,
    )
    rows, _ = put(
        "curved-FACs",
        dict(original_patterns=C[:2], original_work=bp[:, :2] @ C[:2], fac_work=bp[:, 2:]),
        **common,
        footprints_sha256=fh,
        grid_sha256="grid",
        sources_sha256="FACs",
    )

    def test_gram(name, scale):
        return put(
            name,
            dict(
                poloidal_volume_gram=scale * gp,
                toroidal_volume_gram=scale * gt,
                poloidal_gram=scale * gp,
                toroidal_gram=scale * gt,
            ),
            step_sha256="reference",
            geometry_sha256="traced",
            footprints_sha256=fh,
        )[0]

    gram = test_gram("physical-gram", 1.0)
    trial_balance(tmp_path / "bound", step, eq, coord, obs, geo, gram, rows)
    # The shortest missing field satisfying both families of work
    # equations is the Euclidean minimum-norm solution in volume space.
    currents = np.vstack((ap, at)) @ C
    probes = np.vstack((qp, qt))[:, 1:]
    r = probes.T @ currents @ X
    missing = np.linalg.lstsq(
        np.column_stack((currents, probes)).T, -np.vstack((H @ X + U, r)), rcond=None
    )[0]
    with np.load(tmp_path / "bound.npz") as a:
        np.testing.assert_allclose(a["conditional_error_gram"], missing.T @ missing)
        np.testing.assert_allclose(a["source_voltage_V"], 7 * r)
        np.testing.assert_allclose(a["loop_voltage_V"], 7 * ((p + bt)[1:] @ C @ X))
        assert np.all((a["unresolved_fractions"] > 0) & (a["unresolved_fractions"] < 1))
    trial_balance(
        tmp_path / "incompatible", step, eq, coord, obs, geo, test_gram("too-small", 0.001), rows
    )
    with np.load(tmp_path / "incompatible.npz") as a:
        assert a["unresolved_fractions"].min() < 0 and "conditional_error_gram" not in a


def test_circuit_response_to_individual_work_errors(evidence_packet, tmp_path):
    """Use different trial and test fields, without symmetrizing."""
    from ribbon_current_work import retained_balance

    put = evidence_packet
    rng = np.random.default_rng(31279)
    # Three physical currents, two trial patterns and two drives.
    C = rng.normal(size=(3, 2))
    p, t = rng.normal(size=(2, 5, 3))
    dp, dt = 0.1 * rng.normal(size=(2, 5, 3))
    force, df = rng.normal(size=(2, 3, 2))
    B = np.vstack((p, t)) @ C
    tests = np.vstack((p + dp, t + dt)) @ C
    U, U1 = C.T @ force, C.T @ (force + df)
    X = np.linalg.lstsq(B, np.linalg.lstsq(B.T, -U, rcond=None)[0], rcond=None)[0]
    X1 = np.linalg.solve(tests.T @ B, -U1)
    common = dict(geometry_sha256="traced", solution_sha256="forcing", sources_sha256="F")
    drives = np.eye(2)
    step, sh = put(
        "solve",
        dict(
            drives=drives,
            span_coefficients=[X],
            upper_work=U,
            current_coordinates=C,
            poloidal_work=(p @ C).T @ (p @ C),
            toroidal_work=(t @ C).T @ (t @ C),
        ),
        **common,
        candidate_sha256="green-grid",
        rule="shells",
        radial_sha256="radii",
    )
    coord, _ = put(
        "coordinates",
        dict(change=np.empty((2, 0)), replaced=np.array([], int)),
        geometry_sha256="traced",
    )
    rows = rng.normal(size=(4, 2, 3))
    R = rows[1:].sum(1) @ C
    observer, _ = put(
        "rings",
        dict(
            drives=drives,
            fixed_drive=[1, 0],
            old_source_V=rows[:, :, :2],
            fine_source_V=rows[:, :, 2:],
        ),
        **common,
        shell_rule="shells",
        radial_sha256="radii",
    )
    P, T = (dp @ C).T @ (p @ C), (dt @ C).T @ (t @ C)
    for at_rate in (False, True):
        # Square replay arrays in *both* cases: shape alone cannot
        # distinguish a measured operator from work on two actual rates.
        a, _ = put(
            f"audit-{at_rate}",
            dict(
                drives=drives,
                applied=force + df,
                poloidal_replay=P @ X if at_rate else P,
                toroidal_replay=T @ X if at_rate else T,
                **(
                    {"poloidal_rate_work": (p + dp).T @ (p @ C @ X)}
                    if at_rate
                    else {"current_coordinates": C}
                ),
            ),
            step_sha256=sh,
            candidate_sha256="green-grid",
        )
        out = tmp_path / f"observed-{at_rate}"
        retained_balance(out, step, a, coord, observer)
        with np.load(out.with_suffix(".npz")) as f:
            np.testing.assert_allclose(f["native_V"], R @ X)
            for name, defect in (("poloidal", P @ X), ("toroidal", T @ X), ("load", U1 - U)):
                np.testing.assert_allclose(
                    f[name + "_change_V"], R @ np.linalg.solve(B.T @ B, -defect)
                )
            if at_rate:
                assert "measured_equations_change_V" not in f
            else:
                np.testing.assert_allclose(f["measured_equations_change_V"], R @ (X1 - X))
    cases = [[0, 24, 48], [3, 24, 48], [7, 24, 48], [3, 24, 64]]
    geo, _ = put(
        "geo-probes",
        dict(
            cases=cases,
            drives=drives,
            fixed_drive=[1, 0],
            old_source_V=rows[:, :, :2],
            fine_source_V=rows[:, :, 2:],
        ),
        **common,
    )
    retained_balance(tmp_path / "geo-response", step, a, coord, geo)
    with np.load(tmp_path / "geo-response.npz") as f:
        np.testing.assert_array_equal(f["cases"], cases)
        np.testing.assert_allclose(f["geographic_V"], rows.sum(1) @ C @ X)
        # Keep the first named probe; it is not a repeated ring control.
        dX = np.linalg.solve(B.T @ B, -(P @ X + T @ X + U1 - U))
        effect = sum(
            f[name + "_change_V"] for name in ("poloidal", "toroidal", "load", "solved_equation")
        )
        np.testing.assert_allclose(effect, rows.sum(1) @ C @ dX, atol=2e-13)


def test_reciprocal_current_extension_reproduces_full_volume_solution(evidence_packet, tmp_path):
    """One retained field is stored only as its current spectra."""
    from ribbon_source_observer import check_response_limit, observe, response_limit
    from shared_switch_work import screened_switch

    put = evidence_packet
    rng = np.random.default_rng(68519)
    # Four physical currents. The first two parent fields are known;
    # the third is an original-current extension, the fourth is new.
    E = np.eye(4)
    C, W = E[:, [0, 3, 1]], E[:, 2:3]
    F, Q = rng.normal(size=(4, 4)), rng.normal(size=(6, 4))
    P, T = F.T @ F, Q.T @ Q
    U = np.zeros((4, 2))
    U[0] = [1.2, -0.6]
    X = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ U)
    R, S = rng.normal(size=(2, 2, 4))
    geo = dict(geometry_sha256="traced")
    coords, ch = put("coords", dict(replaced=np.array([], int), change=np.empty((3, 0))), **geo)
    _, bh = put("bisected-apex-switch-20261125", {}, difference_work={"coordinates": str(coords)})
    sol, sh = put("root", {}, voltage_unit=1.0, baseline_sha256=bh, **geo)
    prep, ph = put("prepare", {})
    radii = np.array([1.1, 1.4])
    grid, gh = put("grid", dict(source_radii=radii), radial_sha256="nodes")
    base, eh = put(
        "base",
        dict(current_coordinates=C[:, :2], poloidal_current_action=P @ C[:, :2]),
        step_sha256="old",
        candidate_sha256=gh,
    )
    ext, dh = put(
        "existing", dict(equation_direction=C[:3, 2:]), step_sha256="old", equations_sha256=eh
    )
    folder = tmp_path / "spectra"
    folder.mkdir()
    for i, nodes in enumerate((slice(0, 2), slice(2, 4))):
        put(
            f"spectra/p{i}",
            dict(radii=radii[i : i + 1], direction_df=(F @ C[:, 2:])[nodes][None]),
            direction_sha256=dh,
            radial_sha256="nodes",
        )
    common = dict(solution_sha256=sh, sources_sha256="FACs", preparation_sha256=ph, **geo)
    rule = [4, 1, 8, 4]
    step, kh = put(
        "parent",
        dict(
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            old_toroidal_action=T[:3] @ C,
            fine_toroidal_action=T[3:] @ C,
            upper_work=C.T @ U,
            span_coefficients=[X],
            old_physical_currents=[C[:3] @ X],
            fine_coefficients=[C[3:] @ X],
            drives=np.eye(2),
            paths=[0, 1],
            basis_poloidal_V=R @ C,
            basis_toroidal_V=S @ C,
        ),
        step_sha256="old",
        response_sha256=dh,
        rule=rule,
        radial_sha256="shells",
        **common,
    )
    work, _ = put(
        "parent-rate-only",
        dict(applied=U, poloidal_rate_work=P @ C @ X),
        step_sha256=kh,
        candidate_sha256=gh,
    )
    w, wh = put(
        "new",
        dict(equation_direction=W[:3]),
        step_sha256=kh,
        candidate_sha256=gh,
        provenance={str(coords): ch},
        **common,
    )
    green, _ = put(
        "green",
        dict(
            work=W.T @ P @ W,
            volume_work=W.T @ P @ W,
            perimeter_work=R @ W,
            paths=[0, 1],
            source_radii=radii,
            source_dual=(F @ W).reshape(2, 2, 1),
        ),
        step_sha256=kh,
        search_sha256=wh,
        candidate_sha256=gh,
    )
    shell, _ = put(
        "shell",
        dict(
            work=W.T @ T @ W,
            volume_work=W.T @ T @ W,
            indices=[0],
            old_current_action=T[:3] @ W,
            fine_current_action=T[3:] @ W,
            perimeter_work=S @ W,
            physical_source_replay=np.zeros((1, 1)),
        ),
        total_shells=1,
        rule=rule,
        radial_sha256="shells",
        preparation_sha256=ph,
        response_sha256=wh,
    )
    screened_switch(
        tmp_path / "free",
        sol,
        prep,
        step,
        work,
        w,
        green,
        [shell],
        parent_sources=(base, grid, ext, folder),
    )
    # Solve in physical currents without any reduced cross blocks.
    B = np.vstack((F, Q))
    expected = np.linalg.solve(B.T @ B, -U)
    with np.load(tmp_path / "free.npz") as a:
        np.testing.assert_allclose(a["current_coordinates"] @ a["span_coefficients"][-1], expected)
        np.testing.assert_allclose(a["native_poloidal_V"][-1], R @ expected)
        np.testing.assert_allclose(a["native_toroidal_V"][-1], S @ expected)
        np.testing.assert_allclose(a["response_poloidal_cross_replay_on_rate"], 0, atol=1e-13)

    # A second extension must pair with both earlier spectral banks.
    from shared_fac_coverage import retained_poloidal_work

    second = tmp_path / "second"
    second.mkdir()
    put(
        "second/p0",
        dict(radii=radii, direction_df=(F @ W).reshape(2, 2, 1)),
        direction_sha256=wh,
        radial_sha256="nodes",
    )
    test = rng.normal(size=(3, 2))
    dual = dict(source_radii=radii, source_dual=(F[:, :3] @ test).reshape(2, 2, 2))
    banks = (base, grid, ext, folder, w, second)
    with np.load(tmp_path / "free.npz") as a:
        kept, work_rows = retained_poloidal_work(a, {}, test, dual, gh, banks, {})
        np.testing.assert_allclose(work_rows, test.T @ P[:3] @ kept)
        with pytest.raises(ValueError, match="every remaining parent"):
            retained_poloidal_work(a, {}, test, dual, gh, banks[:-2], {})
        with pytest.raises(AssertionError):
            retained_poloidal_work(a, {}, test, dual, gh, (base, grid, w, second, ext, folder), {})

    # Each separate ring fits a different projection. A physical
    # current has the same amplitude on both rings.
    rings, fields, heldout = [], [], []
    for i in range(2):
        rows = rng.normal(size=(4, 2, 4))
        ring, _ = put(
            f"ring{i}",
            dict(
                apex_longitude_rad=np.arange(4) + 0.2 * i,
                fixed_drive=[1, 0],
                drives=np.eye(2),
                physical_drive_factor=np.eye(2),
                old_source_V=rows[:, :, :3],
                fine_source_V=rows[:, :, 3:],
            ),
            shell_rule=rule,
            radial_sha256="shells",
            footprints_sha256=f"footprint-{i}",
            **common,
        )
        rings.append(ring)
        heldout.append(rows[1:].sum(1))
        path = tmp_path / f"observed{i}"
        observe(path, tmp_path / "free.npz", ring)
        fields.append(path.with_suffix(".npz"))
    response_limit(
        tmp_path / "joint",
        step,
        work,
        coords,
        rings[0],
        [w],
        source_work=(green, base, grid, ext, folder),
        other_rings=rings[1:],
    )
    check_response_limit(
        tmp_path / "checked", tmp_path / "joint.npz", tmp_path / "free.npz", fields
    )
    with np.load(tmp_path / "checked.npz") as a:
        np.testing.assert_allclose(a["observed_V"], np.vstack(heldout) @ expected)
        np.testing.assert_allclose(a["observed_minus_predicted_V"], 0, atol=2e-14)
        np.testing.assert_allclose(a["orthogonal_change_V"], 0, atol=2e-14)
        np.testing.assert_array_equal(a["ring_offsets"], [0, 3, 6])


def test_total_field_tests_an_unrepresented_current_on_two_free_rates(evidence_packet, tmp_path):
    """An independent current need not balance in a reduced solve."""
    from shared_switch_work import total_rate_equations

    put = evidence_packet
    rng = np.random.default_rng(72912)
    F, B = rng.normal(size=(4, 4)), rng.normal(size=(6, 4))
    P, T = F.T @ F, B.T @ B
    U = rng.normal(size=(4, 2))
    U[3] = 0  # the released closed FAC has no direct upper drive
    C = np.eye(4)[:, [0, 3, 1]]
    parent = C[:, :2]
    X0 = np.linalg.solve(parent.T @ (P + T) @ parent, -parent.T @ U)
    X1 = np.linalg.solve(C.T @ (P + T) @ C, -C.T @ U)
    rates = np.column_stack((parent @ X0, C @ X1))
    step, sh = put(
        "step",
        dict(
            drives=np.eye(2),
            current_coordinates=C,
            span_coefficients=[X1],
            poloidal_work=C.T @ P @ C,
            toroidal_work=C.T @ T @ C,
            old_toroidal_action=T[:3] @ C,
            fine_toroidal_action=T[3:] @ C,
        ),
        step_sha256="parent",
        solution_sha256="solution",
        sources_sha256="FAC",
    )
    previous, _ = put(
        "parent-work",
        dict(applied=U, drives=np.eye(2), poloidal_rate_work=P @ rates[:, :2]),
        step_sha256="parent",
        candidate_sha256="grid",
    )
    factor, _ = put("factor", dict(replaced=np.array([], int)), solution_sha256="solution")
    nodes = [1.1, 1.4]
    source = dict(directions_sha256="FAC", candidate_sha256="grid")
    fac, _ = put("fac", dict(source_radii=nodes, current_df=F[:, 3:].reshape(2, 2, 1)), **source)
    total = F @ rates
    field, gh = put(
        "field",
        dict(source_radii=nodes, source_dual=total.reshape(2, 2, 4), offsets=[0, 1, 2]),
        states=["previous", "new"],
        step_sha256=sh,
        **source,
    )
    parts = []
    for i, row in enumerate((slice(0, 2), slice(2, 4))):
        p, _ = put(
            f"work-{i}",
            dict(work=F[row, :3].T @ total[row], indices=[i], replaced=np.array([], int)),
            field_sha256=gh,
            component="poloidal",
        )
        parts.append(p)
    total_rate_equations(tmp_path / "tested", step, previous, field, fac, factor, parts)
    with np.load(tmp_path / "tested.npz") as a:
        np.testing.assert_allclose(a["previous_poloidal_difference"], 0, atol=1e-14)
        np.testing.assert_allclose(a["poloidal_rate_work"], P @ rates[:, 2:])
        np.testing.assert_allclose(a["toroidal_rate_work"], T @ rates[:, 2:])
        residual = U + (P + T) @ rates[:, 2:]
        np.testing.assert_allclose(a["current_equation_residual"][0], residual, atol=1e-14)
        np.testing.assert_allclose(C.T @ residual, 0, atol=1e-14)
        assert np.linalg.norm(residual[2]) > 0.1


def test_unreachable_ribbon_voltage_survives_every_new_self_work(form):
    """Change the new self work and forcing; keep the old equations."""
    from ribbon_source_observer import unreachable_voltage

    rng = np.random.default_rng(20261127)
    H = rng.normal(size=(9, 4))
    H = H.T @ H
    B, F = rng.normal(size=(4, 2)), rng.normal(size=(4, 3))
    L, J = rng.normal(size=(8, 4)), rng.normal(size=(8, 2))
    parent = L @ np.linalg.solve(H, -F)
    D, missing, singular = unreachable_voltage(H, B, L, J, parent)
    assert singular[-1] > 0 and np.linalg.norm(missing) > 0
    np.testing.assert_allclose(D.T @ missing, 0, atol=1e-13)
    # Solve independently, without the eliminated equations or a
    # voltage fit. The signed part outside D is the same every time.
    for scale in (0.2, 1.0, 9.0):
        S = B.T @ np.linalg.solve(H, B) + scale * np.eye(2)
        X = np.linalg.solve(np.block([[H, B], [B.T, S]]), -np.vstack((F, rng.normal(size=(2, 3)))))
        actual = np.column_stack((L, J)) @ X
        np.testing.assert_allclose(actual, parent + D @ X[4:], atol=2e-13)
        np.testing.assert_allclose(missing.T @ actual, missing.T @ missing, atol=2e-13)


def test_restricted_currents_solve_the_physical_subblock(form):
    """Do not let other currents relax inside the preconditioner."""
    from current_krylov import restricted_current_directions

    rng = np.random.default_rng(8421)
    B = rng.normal(size=(18, 11))
    H = B.T @ B
    s = np.sqrt(H.diagonal())
    L = np.linalg.cholesky(H / np.outer(s, s))
    ri = np.array([8, 2, 7, 0])
    r = rng.normal(size=(len(s), 3))
    W = restricted_current_directions(L, s, r[ri], ri)
    np.testing.assert_allclose((H @ W + r)[ri], 0, atol=3e-15)
    np.testing.assert_array_equal(np.delete(W, ri, axis=0), 0)
    assert not np.allclose(W[ri], -np.linalg.solve(H, r)[ri])


def test_cell_response_releases_smooth_currents_and_recovers_full_solution(form):
    """Use independently solved physical fields, not voltage fits."""
    from current_krylov import family_current_directions

    rng = np.random.default_rng(653)
    field = rng.normal(size=(21, 14))
    load = rng.normal(size=(21, 3))
    periodic = np.array([5, 13, 1, 3, 8])
    cells = np.array([6, 2, 4, 7])
    field[:, cells] += field[:, periodic[:4]] * 12
    s = np.linalg.norm(field, axis=0)
    L = np.linalg.cholesky((field / s).T @ (field / s))
    W = family_current_directions(L, s, -field.T @ load, periodic, cells)
    pieces = np.hsplit(field @ W, 3)
    for i, subset in enumerate((periodic, np.r_[periodic, cells], np.arange(len(s)))):
        A = field[:, subset]
        direct = A @ np.linalg.lstsq(A, load, rcond=None)[0]
        np.testing.assert_allclose(sum(pieces[: i + 1]), direct, atol=2e-12)
        for previous in pieces[:i]:
            np.testing.assert_allclose(previous.T @ pieces[i], 0, atol=2e-12)


def test_cell_work_and_heldout_flux_match_direct_physical_projection(form):
    """Project sampled currents directly in two dimensions."""
    from apex_height_work import phase_indices
    from closed_cell_work_location import work_by_region
    from closed_fac_coverage import panel_rule
    from experiments.igrf.closed_tube_currents import (
        apex_cell_edges,
        apex_patch_longitudes,
        apex_patch_profiles,
    )
    from footprint_current_work import (
        cell_footprint_overlap,
        cell_work_complement,
        smooth_apex_profiles,
    )
    from localized_cap_currents import cell_fourier_moments
    from scripts.tools.closed_ribbon_bundle import _density

    coarse, fine = apex_cell_edges(4), apex_cell_edges(8)
    count, order = 6, 3
    edges = np.linspace(0, 2 * np.pi, count + 1)
    # The held-out circuit straddles longitude zero.
    hu, hv = 0.07, 0.12
    a, left, right = fine[4], -0.03, 0.23
    u, du = panel_rule(np.unique(np.r_[fine, a - hu, a + hu]), 12)
    centres = np.array([left, right])
    v, dv = panel_rule(
        np.unique(np.r_[edges, (centres - hv) % (2 * np.pi), (centres + hv) % (2 * np.pi)]), 16
    )
    radial = smooth_apex_profiles(u, fine)
    lobes, angular = apex_patch_profiles(u, coarse)[0], apex_patch_longitudes(v, count)
    phase = np.ones((len(v), 1 + 2 * order))
    mv = v[:, None] * np.arange(1, order + 1)
    phase[:, 1::2], phase[:, 2::2] = np.cos(mv), np.sin(mv)
    moments = cell_fourier_moments(edges[:-1], edges[1], order, 0)[
        :, phase_indices(order, order)[0], 0
    ]
    measure = np.sqrt(np.outer(du, dv)).ravel()
    smooth = np.kron(radial, phase)[:, 1:] * measure[:, None]  # omit net injected charge
    size = (len(coarse) - 1) * count
    pairs = np.diff(np.eye(size), axis=0)
    compact = (np.kron(lobes, angular) @ pairs.T) * measure[:, None]
    rng = np.random.default_rng(192)
    field = smooth @ rng.normal(size=(smooth.shape[1], 2)) + compact @ rng.normal(
        size=(size - 1, 2)
    )
    coefficients = np.linalg.lstsq(smooth, field, rcond=None)[0]
    riesz = np.vstack((np.zeros((1, 2)), coefficients)).reshape(radial.shape[1], len(phase.T), 2)
    extra = field - smooth @ coefficients
    result, projection = cell_work_complement(
        radial,
        du,
        lobes,
        angular.T @ (dv[:, None] * angular),
        moments,
        pairs,
        riesz,
        compact.T @ field,
    )
    np.testing.assert_allclose(result["complement_work"], compact.T @ extra, atol=3e-13)
    np.testing.assert_allclose(result["complement_work_gram"], extra.T @ extra, atol=3e-12)

    grams = work_by_region(fine, coarse, coarse, riesz, result["lobe_coefficients"])
    fields = np.column_stack((smooth @ coefficients, extra)).reshape(len(u), len(v), 4)
    Q = np.linalg.qr(np.sqrt(dv[:, None]) * phase)[0]
    for i, (lo, hi) in enumerate(zip(coarse[:-1], coarse[1:], strict=True)):
        local = fields[(u > lo) & (u < hi)]
        expected = np.einsum("uvd,uve->de", local, local)
        np.testing.assert_allclose(grams[i].sum(0), expected, atol=4e-12)
        tail = local - Q @ (Q.T @ local)
        np.testing.assert_allclose(grams[i, -1], np.einsum("uvd,uve->de", tail, tail), atol=4e-12)

    ends = np.array([[a, left, hu, hv], [a, right, hu, hv]])
    cell_overlap = cell_footprint_overlap(ends, fine, coarse, count, projection, moments)
    sampled = _density(((v[:, None] - centres + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
    target = np.outer(_density((u - a) / hu) / hu, sampled[:, 0] - sampled[:, 1]).ravel() * measure
    np.testing.assert_allclose(
        np.einsum("ij,ijd->d", cell_overlap, result["lobe_coefficients"]),
        target @ extra,
        atol=4e-12,
    )


def test_family_resolves_keep_the_applied_boundary_work(form):
    """Check each free or tied field directly in observation space."""
    from apex_current_split import family_refinement_rates

    rng = np.random.default_rng(837)
    old, ndrive = 5, 2
    fields = rng.normal(size=(27, old + 3 * ndrive))
    load = rng.normal(size=(27, ndrive))  # nonzero upper work
    names, counts, result = family_refinement_rates(fields.T @ fields, -fields.T @ load)
    blocks = np.hsplit(fields[:, old:], 3)
    groups = dict(zip(("smooth", "cell increment", "other increment"), blocks, strict=True))
    for name, count, x in zip(names, counts, result, strict=True):
        new = (
            []
            if name == "parent"
            else (
                [sum(blocks)]
                if name == "tied original response"
                else [groups[n] for n in name.split(" + ")]
            )
        )
        trial = np.column_stack([fields[:, :old], *new])
        assert trial.shape[1] == count
        np.testing.assert_allclose(
            fields @ x, trial @ np.linalg.lstsq(trial, load, rcond=None)[0], atol=8e-15
        )


def test_probe_limits_match_the_full_constrained_current_equations(evidence_packet, tmp_path):
    """Compare with a constrained solve in the full current space."""
    from apex_current_split import family_refinement_rates, probe_limits

    rng = np.random.default_rng(531)
    old, size = 4, 10
    F = rng.normal(size=(22, size))
    H, U = F.T @ F, rng.normal(size=(size, 2))
    names, _, X = family_refinement_rates(H, U)
    d = np.array([0.4, -0.9])
    R, G = rng.normal(size=(13, size)), rng.normal(size=(3, size))
    step, sha = evidence_packet("step", dict(poloidal_work=0.4 * H, toroidal_work=0.6 * H))
    comp, _ = evidence_packet(
        "family",
        dict(
            groups=names,
            span_coefficients=X,
            fixed_drive=d,
            field_V=np.einsum("aj,sjk->ask", R, X)[:, None],
            geographic_V=np.einsum("aj,sjk->ask", G, X)[:, None],
            geographic_cases=np.arange(len(G)),
        ),
        step_sha256=sha,
    )
    probe_limits(tmp_path / "limits", step, comp)
    a = np.load(tmp_path / "limits.npz")
    parent, free = X[[0, -1]] @ d

    def constrained(metric, linear_term, K, rhs):
        saddle = np.block([[metric, K.T], [K, np.zeros((len(K), len(K)))]])
        return np.linalg.solve(saddle, np.r_[linear_term, rhs])[:size]

    for i, g in enumerate(G):
        K = np.vstack((H[:old], g))
        for j, target in enumerate((g @ parent, 0.0)):
            rhs = np.r_[-U[:old] @ d, target]
            x = constrained(R.T @ R, np.zeros(size), K, rhs)
            assert np.linalg.norm(R @ x) / np.sqrt(len(R)) == pytest.approx(
                a["minimum_ring_rms_V"][i, j], rel=1e-12
            )
            x = constrained(H, H @ free, K, rhs)
            relative = np.linalg.norm(F @ (x - free)) / np.linalg.norm(F @ (free - parent))
            assert relative == pytest.approx(a["minimum_relative_work_norm"][i, j], rel=1e-12)
    np.testing.assert_allclose(a["probe_replay_error_V"], 0, atol=1e-14)
    np.testing.assert_allclose(a["ring_replay_error_V"], 0, atol=1e-14)


@pytest.mark.parametrize("source", ["current increment", "work residual"])
def test_finer_magnetic_work_reuses_fields_across_nested_current_spaces(
    evidence_packet, tmp_path, source
):
    """Check two observers against a known finer-work solution."""
    from refined_field_residual import shell_observations

    put = evidence_packet
    rng = np.random.default_rng(305)
    sol, sh = put("load", {}, voltage_unit=1.0)
    rule, fine = [8, 4, 12, 2], [12, 4, 12, 2]
    geom = dict(geometry_sha256="g", radial_sha256="r", sources_sha256="fac", solution_sha256=sh)
    tags = dict(**geom, preparation_sha256="p", rule=rule)
    # The last current shares a magnetic field with both older ones.
    F, G = rng.normal(size=(2, 5, 3))
    P, T, T1 = np.diag([2.0, 1.0, 3.0]), F.T @ F, G.T @ G
    U = np.array([[2.0], [-1.0], [4.0]])
    H = P + T
    xp = -np.linalg.solve(H[:2, :2], U[:2])
    start = np.vstack((xp, [[0.0]]))
    xn, xf = (-np.linalg.solve(P + v, U) for v in (T, T1))
    identity, drive = np.eye(3), np.ones((1, 1))
    first = -U[:1] / H[0, 0]
    root, rh = put(
        "one-current",
        dict(current_coordinates=identity[:, :1], drives=drive, span_coefficients=first[None]),
        **tags,
    )
    parent, ph = put(
        "two-currents",
        dict(
            current_coordinates=identity[:, :2],
            drives=drive,
            span_coefficients=[np.pad(first, ((0, 1), (0, 0))), xp],
        ),
        step_sha256=rh,
        **tags,
    )
    Vp, Vt, Vt1 = rng.normal(size=(3, 1, 3))
    child, ch = put(
        "three-currents",
        dict(
            current_coordinates=identity,
            drives=drive,
            span_coefficients=[start, xn],
            poloidal_work=P,
            toroidal_work=T,
            upper_work=U,
            basis_poloidal_V=Vp,
            basis_toroidal_V=Vt,
            paths=[1],
            native_poloidal_V=(Vp @ xn)[None],
            native_toroidal_V=(Vt @ xn)[None],
        ),
        step_sha256=ph,
        **tags,
    )
    rows = rng.normal(size=(3, 2, 3))
    R = rows[1:].sum(axis=1)
    case = np.array([[3, 20, 24], [7, 20, 20]])
    Gp = rng.normal(size=(len(case), 2, 3))
    probe, _ = put(
        "remote",
        dict(
            cases=case,
            drives=drive,
            fixed_drive=[1.0],
            old_source_V=Gp[:, :, :2],
            fine_source_V=Gp[:, :, 2:],
        ),
        **geom,
    )
    angles = np.array([0.1, 0.3])
    ring, _ = put(
        "ring",
        dict(
            old_source_V=rows[:, :, :2],
            fine_source_V=rows[:, :, 2:],
            fixed_drive=[1.0],
            apex_longitude_rad=np.r_[0.0, angles],
        ),
        shell_rule=rule,
        **geom,
    )
    coords, co = put("coordinates", dict(replaced=np.array([], int), change=np.empty((2, 0))))
    fields = []
    provenance = {"coordinates": co}
    if source == "current increment":
        new, definition = xn - start, dict(parent_sha256=ph)
    else:
        new = identity[:, 2:]
        definition = dict(
            rule=fine, comparison_sha256="fine-work", provenance={"work": "fine-work"}
        )
    definitions = [
        dict(parent_sha256="earlier"),
        dict(step_sha256=ph, rule=fine, comparison_sha256="mid", provenance={"work": "mid"}),
        dict(**definition, step_sha256=ch),
    ]
    for i, Y in enumerate((identity[:, :1], identity[:, 1:2], new)):
        S = Y[: i + 1]
        m, mh = put(f"field-{i}", dict(coordinates=S), **definitions[i])
        path = tmp_path / f"shells-{i}"
        path.mkdir()
        J, B = T1 @ Y, G @ Y
        put(
            f"shells-{i}/s0",
            dict(
                indices=[0],
                work=Y.T @ J,
                volume_work=B.T @ B,
                old_current_action=J[:2],
                fine_current_action=J[2:],
                perimeter_work=Vt1 @ Y,
                physical_source_replay=np.zeros_like(J),
            ),
            preparation_sha256="p",
            response_sha256=mh,
            rule=fine,
            radial_sha256="r",
            total_shells=1,
        )
        fields.append((m, path))
        if not i:
            provenance["fields"] = mh
    ref, _ = put(
        "old-observation",
        dict(native_V=(R[:, :1] @ first)[None], fixed_drive=[1.0], apex_longitude_rad=angles),
        step_sha256=rh,
        provenance=provenance,
        refined_rule=fine,
        shell_count=1,
    )
    observed, _ = put(
        "new-observation",
        dict(observed_V=R @ xn, fixed_drive=[1.0], apex_longitude_rad=angles),
        step_sha256=ch,
    )
    mid, _ = put(
        "intermediate",
        dict(observed_V=R[:, :2] @ xp, fixed_drive=[1.0], apex_longitude_rad=angles),
        step_sha256=ph,
    )
    lineage = [(parent, mid), (child, observed)]
    out = tmp_path / "refined"
    shell_observations(
        out, sol, root, ref, coords, [ring], fields, extensions=lineage, geographic_observer=probe
    )
    with np.load(out.with_suffix(".npz")) as a:
        S = a["field_coordinates"]
        np.testing.assert_allclose(S @ a["field_amplitudes"], [xn, xf], atol=1e-12)
        np.testing.assert_allclose(a["refined_toroidal_action"], G.T @ (G @ S))
        Q = np.linalg.qr(G[:, :1], mode="reduced")[0]
        np.testing.assert_allclose(a["toroidal_work_lower_bound"], (Q.T @ G).T @ (Q.T @ G))
        np.testing.assert_allclose(a["refined_V"], R @ xf, atol=1e-12)
        np.testing.assert_allclose(a["native_ring_replay_V"], 0, atol=1e-12)
        np.testing.assert_allclose(a["geographic_V"][1, 1], (Vp + Vt1) @ xf, atol=1e-12)
        np.testing.assert_allclose(a["block_normalized_gram_error"], 0, atol=1e-12)
        np.testing.assert_allclose(a["probe_centre_V"], Gp.sum(1) @ xf, atol=1e-12)
    out = tmp_path / "partial"
    shell_observations(
        out,
        sol,
        root,
        ref,
        coords,
        [ring],
        fields[:2],
        extensions=lineage,
        geographic_observer=probe,
    )
    with np.load(out.with_suffix(".npz")) as a:
        all_rows = np.vstack((R, Gp.sum(1)))
        centre = np.vstack((a["full_voltage_centre_V"], a["probe_centre_V"]))
        cross = a["ring_probe_gram"]
        W = np.block([[a["site_gram"], cross], [cross.T, a["probe_site_gram"]]])
        q = rng.normal(size=(12, len(centre)))
        actual = (q @ (all_rows @ xf - centre)).ravel()
        assert np.all(actual**2 <= np.diag(q @ W @ q.T) * a["drive_gram"].item() + 1e-14)


def test_next_refined_field_needs_work_but_no_circuit_data(evidence_packet, tmp_path):
    """Recover both physical currents from a work-only residual."""
    from refined_field_residual import prepare

    put = evidence_packet
    P, T = np.eye(2), np.diag([3.0, 1.0])
    G = np.array([[2.0, 0.5], [0.5, 1.0]])
    U = np.array([[1.0], [2.0]])
    native, fine = P + T, P + G.T @ G
    S = -np.linalg.solve(native, U)
    coords, co = put("coordinates", dict(replaced=np.array([], int), change=np.empty((1, 0))))
    step, sh = put(
        "step",
        dict(
            drives=[[1.0]],
            current_coordinates=np.eye(2),
            poloidal_work=P,
            toroidal_work=T,
            upper_work=U,
            old_physical_currents=np.zeros((1, 1, 1)),
        ),
        geometry_sha256="g",
        solution_sha256="s",
        preparation_sha256="p",
        sources_sha256="j",
        radial_sha256="r",
    )
    measured, _ = put(
        "work",
        dict(field_coordinates=S, refined_toroidal_action=G.T @ (G @ S)),
        step_sha256=sh,
        rule=[12, 4, 12, 2],
        provenance={"coordinates": co},
    )
    out = tmp_path / "response"
    prepare(out, step, None, measured, coords)
    with np.load(out.with_suffix(".npz")) as a:
        Z = a["coordinates"]
        np.testing.assert_array_equal(
            np.vstack((a["old_physical_currents"], a["fine_coefficients"])), Z
        )
        np.testing.assert_allclose(S.T @ fine @ Z, 0, atol=1e-14)
        np.testing.assert_allclose(Z.T @ native @ Z, 1)
        Y = np.column_stack((S, Z))
        np.testing.assert_allclose(
            Y @ np.linalg.solve(Y.T @ fine @ Y, -Y.T @ U), np.linalg.solve(fine, -U)
        )


def test_refined_field_residual_recovers_manufactured_directions(form):
    """Add two real magnetic fields; do not use the observing loops."""
    from refined_field_residual import correction_fields

    rng = np.random.default_rng(371)
    fields = rng.normal(size=(25, 14))
    extra = rng.normal(size=(2, 14))
    driven = rng.normal(size=(25, 2))
    H = fields.T @ fields
    U = -fields.T @ driven
    initial = np.linalg.lstsq(fields, driven, rcond=None)[0]
    refined = np.vstack((fields, extra))
    B = refined.T @ (refined @ initial)
    Z = correction_fields(H, U, initial, B)
    np.testing.assert_allclose(B.T @ Z, 0, atol=5e-14)
    np.testing.assert_allclose(Z.T @ H @ Z, np.eye(2), atol=3e-14)
    S = np.column_stack((initial, Z))
    load = np.vstack((driven, np.zeros((2, 2))))
    x = S @ np.linalg.lstsq(refined @ S, load, rcond=None)[0]
    direct = np.linalg.lstsq(refined, load, rcond=None)[0]
    assert np.linalg.norm(initial - direct) > 0.01
    np.testing.assert_allclose(x, direct, atol=3e-14)


def test_closed_current_selection_only_needs_the_physical_rate_work(evidence_packet, tmp_path):
    """Do not require a full field matrix to select three sources."""
    from apex_current_split import periodic_current_indices
    from apex_height_work import height_profiles
    from current_krylov import screen
    from experiments.igrf.closed_tube_currents import apex_cell_edges

    put = evidence_packet
    edges, ids = apex_cell_edges(4), np.arange(10)
    old_count = len(ids) + len(height_profiles(edges)[1])
    n = old_count + 2
    closed = periodic_current_indices(edges, 0, ids, old_count, n)
    _, bh = put("bisected-apex-switch-20261125", {}, coarse_edges=edges.tolist(), order=0)
    solution, sh = put("periodic", dict(old_indices=ids), old_count=old_count, baseline_sha256=bh)
    step, kh = put(
        "free",
        dict(drives=np.eye(3)),
        solution_sha256=sh,
        geometry_sha256="traced",
        sources_sha256="FACs",
        preparation_sha256="loads",
        rule="field",
    )
    empty = np.array([], int)
    coord, ch = put("coordinates", dict(replaced=empty, change=np.empty((n, 0))))
    scale = np.linspace(1.0, 2.0, n)
    factor, _ = put(
        "prior",
        dict(scale=scale, factor=np.eye(n), replaced=empty),
        coordinates_sha256=ch,
        solution_sha256=sh,
    )
    residual = np.random.default_rng(74).normal(size=(n + 1, 3))
    eq, _ = put(
        "work",
        dict(current_equation_residual=residual[None], applied=0 * residual),
        step_sha256=kh,
        candidate_sha256="grid",
    )
    screen(tmp_path / "next", step, eq, factor, coord, by_drive=True, periodic_solution=solution)
    expected = np.zeros_like(residual[:n])
    expected[closed] = -residual[closed] / scale[closed, None] ** 2
    with np.load(tmp_path / "next.npz") as a:
        np.testing.assert_allclose(a["equation_direction"], expected)
        np.testing.assert_allclose(a["unit_load_work"], expected.T @ residual[:n])


def test_unblind_uses_the_forecast_rates_and_separates_field_components(evidence_packet, tmp_path):
    """Compare the signed components and reject even one changed FAC."""
    from ribbon_current_work import check_forecast

    put = evidence_packet
    volts = np.array([[-0.25, 1.5], [0.75, -2.0]])
    P = np.array([[48.0, -20.0], [-95.0, 7.5]])
    T = volts - P
    rates = dict(
        drives=np.eye(2),
        old_physical_currents=np.arange(12).reshape(2, 3, 2),
        fine_coefficients=np.arange(8).reshape(2, 2, 2),
    )
    parent, pk = put("parent", rates)
    child_rates = dict(drives=rates["drives"])
    for key in ("old_physical_currents", "fine_coefficients"):
        child_rates[key] = np.stack([rates[key][-1], 3 * rates[key][-1]])
    child, ck = put("child", child_rates, step_sha256=pk)
    forecast, _ = put(
        "forecast",
        dict(
            projected_V=volts[None] + 0.1,
            projected_poloidal_V=P[None] + 0.3,
            projected_toroidal_V=T[None] - 0.2,
            applied_V=np.zeros_like(volts)[None],
        ),
        step_sha256=pk,
        footprints_sha256="reserved",
        spaces=["smooth currents"],
    )
    # First circuit is the control, and the child's last state
    # deliberately does not agree with the parent used in the forecast.
    ring_fields = dict(fixed_drive=[1.0, -0.1])
    for key, comp in (("poloidal_V", P), ("toroidal_V", T)):
        ring_fields[key] = np.concatenate(
            (np.full((1, 2, 2), 80.0), np.stack((comp, 5 * comp), axis=1))
        )
    ring, _ = put("ring", ring_fields, step_sha256=ck, footprints_sha256="reserved")
    check_forecast(tmp_path / "unblind", forecast, parent, child, ring)
    with np.load(tmp_path / "unblind.npz") as a:
        np.testing.assert_allclose(a["physical_V"], volts)
        np.testing.assert_allclose(a["physical_minus_projected_V"], -0.1)
        np.testing.assert_allclose(a["poloidal_minus_projected_V"], -0.3)
        np.testing.assert_allclose(a["toroidal_minus_projected_V"], 0.2)
    child_rates["fine_coefficients"][0, 0, 0] += 1
    other, ok = put("other", child_rates, step_sha256=pk)
    ring, _ = put("other-ring", ring_fields, step_sha256=ok, footprints_sha256="reserved")
    with pytest.raises(AssertionError):
        check_forecast(tmp_path / "wrong", forecast, parent, other, ring)


def test_current_change_energy_retains_tiny_fields_and_source_cross_terms(
    evidence_packet, tmp_path
):
    """Compare changes before squaring, independently of any circuit."""
    from closed_ribbon_survey import current_increment_energy

    put = evidence_packet
    radii, weights = np.array([1.2, 1.4]), np.array([0.1, 0.2])
    grid, gh = put("shells", dict(radii=radii, weights=weights))
    step, sk = put(
        "step",
        dict(
            span_coefficients=[[[2.0]], [[77.0]], [[2.25]]], toroidal_work=[[3.0]], drives=[[1.0]]
        ),
        radial_sha256=gh,
    )
    ell = np.array([1, 2, 1])
    delta = np.array([1.0, -2.0, 0.5])
    delta_q = np.array([-0.5, 1.0, 0.25])
    old = np.array([1e9, -2e9, 4e9])
    shift = np.array([1.5, -0.25, 2.0])
    base, refined = [], []
    for i, (r, dr) in enumerate(zip(radii, weights, strict=True)):
        for q, first, inc, paths in (
            (1, old, delta, base),
            (2, old + shift, delta + delta_q, refined),
        ):
            jr = np.column_stack((first, first + inc))[None, :, :, None]
            path, _ = put(
                f"field-{i}-{q}",
                dict(
                    indices=[i],
                    radii=[r],
                    weights=[dr],
                    degree=ell,
                    order=[0, 0, 1],
                    jr=jr,
                    net_current=[[[2 * q], [2 * q + q * q]]],
                    drives=[[1.0]],
                ),
                step_sha256=sk,
                radial_sha256=gh,
                source_refinement=q,
                released_fac_quadrature=[q, 2 * q],
            )
            paths.append(path)
    current_increment_energy(tmp_path / "full", step, grid, base, refined=refined)
    vectors = np.column_stack((old, delta, shift, delta_q))
    with np.load(tmp_path / "full.npz") as a:
        np.testing.assert_array_equal(a["radii"], radii)
        np.testing.assert_array_equal(a["net_current_by_shell"], [[2, 1, 2, 3]] * 2)
        for r, matrix in zip(radii, a["resolved_charge_scale_gram"], strict=True):
            weights_l = r**4 * (4 * np.pi) ** 2 / (2 * ell + 1)
            np.testing.assert_allclose(matrix, vectors.T @ (weights_l[:, None] * vectors))
        np.testing.assert_allclose(a["energy_by_shell"].sum(0), a["energy_by_degree"].sum(0))
        for degree in (1, 2):
            v = vectors[ell == degree]
            geom = 4 * np.pi * (weights @ radii**4) / ((2 * degree + 1) * degree * (degree + 1))
            np.testing.assert_allclose(a["energy_by_degree"][degree], geom * v.T @ v, atol=2e-14)
        np.testing.assert_allclose(a["native_energy"], 3 * np.outer([2.0, 0.25], [2.0, 0.25]))
    with pytest.raises(ValueError, match="each physical shell"):
        current_increment_energy(tmp_path / "incomplete", step, grid, base[:1])


def test_common_mode_shell_substitution_matches_a_physical_field_resolve(
    evidence_packet, tmp_path
):
    """Change two shell fields, keeping the drive and circuits fixed."""
    from project_shell_streamfunction import substitute_shell_work

    put = evidence_packet
    rng = np.random.default_rng(337)
    P = rng.normal(size=(9, 7))
    kept, tail, difference = rng.normal(size=(3, 2, 4, 7))
    original = np.vstack((P, *kept, *tail))
    # Only the first block supplies the prescribed electric work.
    forcing = np.zeros((len(original), 2))
    forcing[: len(P)] = rng.normal(size=(len(P), 2))
    parent = np.zeros((7, 2))
    parent[:3] = np.linalg.lstsq(original[:, :3], -forcing, rcond=None)[0]
    free = np.linalg.lstsq(original, -forcing, rcond=None)[0]
    X = np.column_stack((parent, free - parent))
    step, sha = put(
        "rates",
        dict(
            upper_work=original.T @ forcing,
            poloidal_work=P.T @ P,
            toroidal_work=original[len(P) :].T @ original[len(P) :],
            span_coefficients=[parent, parent, free],
        ),
    )
    loops = rng.normal(size=(5, 7))
    volts = np.stack((loops @ parent, loops @ parent, loops @ free), axis=1)
    obs, _ = put(
        "loops",
        dict(poloidal_V=volts, toroidal_V=0 * volts, fixed_drive=[0.2, -1.1]),
        step_sha256=sha,
    )
    fields = []
    for i in (0, 1):
        modes = np.column_stack((kept[i] @ X, difference[i] @ X))
        local = np.vstack((kept[i], tail[i])) @ X
        field, _ = put(
            f"shell{i}",
            dict(
                common_field_difference_work=[0 * (modes.T @ modes), modes.T @ modes],
                native_work=local.T @ local,
            ),
            step_sha256=sha,
            index=i,
        )
        fields.append(field)
    substitute_shell_work(tmp_path / "out", step, obs, fields)
    a = np.load(tmp_path / "out.npz")
    # Independent rectangular least squares with individual field
    # samples. No Gram differences or precomputed circuit voltages.
    expected = [loops[1:] @ free]
    for ids in ([0], [1], [0, 1]):
        for geographic in (False, True):
            K, T = kept.copy(), tail.copy()
            T[ids] = 0
            if geographic:
                K[ids] += difference[ids]
            B = np.vstack((P, *K, *T)) @ X
            rates = np.linalg.lstsq(B, -forcing, rcond=None)[0]
            expected.append(loops[1:] @ X @ rates)
    np.testing.assert_allclose(a["circuit_V"], expected, atol=2e-14)
    np.testing.assert_allclose(a["native_replay_V"], 0, atol=2e-14)


def test_source_work_moves_free_currents_even_with_a_fixed_circuit_observer(
    evidence_packet, tmp_path
):
    """Independently solve the least squares problem on the fields."""
    from closed_ribbon_survey import rate_span_source_work

    rng = np.random.default_rng(610)
    P, native = rng.normal(size=(8, 5)), rng.normal(size=(4, 5))
    coarse = rng.normal(size=(4, 5))
    refined = coarse + 0.3 * rng.normal(size=coarse.shape)
    forcing = rng.normal(size=(8, 2))
    target = np.vstack((forcing, np.zeros((4, 2))))
    field = np.vstack((P, native))
    x1 = np.linalg.lstsq(field, target, rcond=None)[0]
    x0 = np.zeros_like(x1)
    x0[:2] = np.linalg.lstsq(field[:, :2], target, rcond=None)[0]
    X = np.column_stack((x0, x1 - x0))
    common = dict(drives=np.eye(2))
    step, sk = evidence_packet(
        "step",
        dict(
            **common, span_coefficients=[x0, x1], poloidal_work=P.T @ P, upper_work=-P.T @ forcing
        ),
        radial_sha256="shells",
    )
    meta = dict(step_sha256=sk, radial_sha256="shells")
    J = np.column_stack((coarse @ X, (refined - coarse) @ X))
    energy, _ = evidence_packet(
        "work",
        dict(
            **common,
            energy_by_degree=[np.zeros((8, 8)), J[:2].T @ J[:2], J[2:].T @ J[2:]],
            radii=[1.1, 1.4],
            energy_by_shell=[J[::2].T @ J[::2], J[1::2].T @ J[1::2]],
            native_energy=(native @ X).T @ (native @ X),
        ),
        source_rules=[[1, [10, 16]], [1.5, [15, 24]]],
        **meta,
    )
    R = rng.normal(size=(7, 5))
    measured = np.stack((R @ x0, R @ x1), axis=1)
    obs, _ = evidence_packet(
        "observed",
        dict(
            **common,
            degree=[0, 1, 2],
            total_V=[0 * measured, -measured, measured],
            ring_offsets=[0, 7],
            fixed_drive=[1, 0],
        ),
        source_refinement=1.5,
        released_fac_quadrature=[15, 24],
        **meta,
    )
    bad, _ = evidence_packet(
        "different-rule",
        dict(
            common,
            degree=[0, 1, 2],
            total_V=[0 * measured, -measured, measured],
            ring_offsets=[0, 7],
            fixed_drive=[1, 0],
        ),
        source_refinement=1.5,
        released_fac_quadrature=[30, 48],
        **meta,
    )
    with pytest.raises(ValueError, match="fixed refined circuit"):
        rate_span_source_work(tmp_path / "wrong-source", step, energy, bad, degrees=[1, 2])
    rate_span_source_work(tmp_path / "rates", step, energy, obs, degrees=[1, 2])
    with np.load(tmp_path / "rates.npz") as a:
        np.testing.assert_allclose(a["native_replay_V"], 0, atol=2e-14)
        for i, rows in enumerate((2, 4)):
            fields = [np.vstack((P, T[:rows])) @ X for T in (coarse, refined)]
            old, new = [np.linalg.lstsq(B, target[: len(B)], rcond=None)[0] for B in fields]
            np.testing.assert_allclose(a["circuit_V"][i], R @ X @ np.stack((old, new)))
            H0, H1 = [B.T @ B for B in fields]
            block = np.add.outer([0, 0, 1, 1], [0, 0, 1, 1])
            native_field = field @ X
            for name, first, gram in (
                ("source", old, H0),
                (
                    "native",
                    np.linalg.lstsq(native_field, target, rcond=None)[0],
                    native_field.T @ native_field,
                ),
            ):
                terms = a[f"{name}_block_change_V"][i]
                for j in range(3):
                    rhs = np.where(block == j, gram - H1, 0) @ first
                    np.testing.assert_allclose(terms[j], R @ X @ np.linalg.solve(H1, rhs))
                np.testing.assert_allclose(terms.sum(axis=0), R @ X @ (new - first))
            if rows == len(coarse):
                for j in range(2):
                    f0, f1 = [T[j::2] @ X for T in (coarse, refined)]
                    expected = R @ X @ np.linalg.solve(H1, (f0.T @ f0 - f1.T @ f1) @ old)
                    np.testing.assert_allclose(a["source_shell_change_V"][j], expected)


def test_geographic_probe_uses_the_physical_shell_not_its_packet_index(
    evidence_packet, tmp_path, monkeypatch
):
    """Recover the requested shell from a reordered packet."""
    import closed_ribbon_survey as survey
    import ribbon_field_projection
    from kompe import SHBasis

    sh = SHBasis(1, 1, legendre_method="scipy")
    monkeypatch.setattr(survey, "physical_current_sources", lambda *_: (None, None, None, "g"))
    monkeypatch.setattr(
        ribbon_field_projection,
        "footprint_moments",
        lambda _, r, ends, basis, q: (r * np.ones(len(basis.n)), 3.0),
    )
    put = evidence_packet
    tags = dict(geometry_sha256="g", solution_sha256="s")
    feet, _ = put(
        "footprints",
        dict(endpoints=[[[2, 0, 0, 0], [2, 1, 0, 0]]], apex_longitude_rad=[0.0]),
        voltage_unit=1.0,
        **tags,
    )
    field, _ = put(
        "field",
        dict(
            indices=[7, 3],
            degree=sh.n,
            order=sh.m,
            radii=[1.0, 1.2],
            weights=[0.03, 0.01],
            drives=[[1.0]],
            jr=np.arange(12.0).reshape(2, 3, 2, 1),
        ),
        radial_sha256="rad",
        step_sha256="step",
        shell_count=8,
        released_fac_quadrature=[12, 36],
        **tags,
    )
    for shell in (None, 3, 7):
        survey.geographic_toroidal(
            tmp_path / f"obs-{shell}", field, [feet], quadrature=5, shell=shell
        )
    with (
        np.load(tmp_path / "obs-None.npz") as full,
        np.load(tmp_path / "obs-3.npz") as a,
        np.load(tmp_path / "obs-7.npz") as b,
    ):
        np.testing.assert_array_equal(a["indices"], [3])
        for key in ("toroidal_by_degree_V", "energy_by_degree", "footprint_density_norm"):
            np.testing.assert_allclose(a[key] + b[key], full[key])
        # The field is sampled at the second stored radius.
        expected = 0.01 * 1.2**3 * np.arange(6.0, 12.0).reshape(3, 2).sum(axis=0) / 2
        np.testing.assert_allclose(a["toroidal_by_degree_V"][1, 0, :, 0], expected)
    with pytest.raises(ValueError, match="requested physical shell"):
        survey.geographic_toroidal(tmp_path / "absent", field, [feet], quadrature=5, shell=0)


def test_geographic_shell_balance_matches_free_states_and_covers_whole_gap(
    evidence_packet, tmp_path
):
    """Do not mix a held trial, a different ring, or partial energy."""
    from closed_ribbon_survey import geographic_balance

    put = evidence_packet
    X = np.array([[[1.0], [-0.4]], [[12.0], [14.0]], [[0.3], [1.4]]])
    H = np.array([[2.0, -0.35], [-0.35, 1.0]])
    step, sk = put(
        "step",
        dict(span_coefficients=X, toroidal_work=H, drives=[[1.0]]),
        radial_sha256="radial",
        geometry_sha256="g",
    )
    P = np.array([[[1.0], [99.0], [3.0]], [[2.0], [88.0], [4.0]]])
    native, _ = put(
        "native",
        dict(poloidal_V=P, toroidal_V=-P, fixed_drive=[1.0]),
        step_sha256=sk,
        footprints_sha256="primary",
    )
    staggered, _ = put(
        "staggered", dict(poloidal_V=-P[:, [0, 2]]), step_sha256=sk, footprints_sha256="offset"
    )
    ref, _ = put(
        "ref",
        dict(cases=[[0, 208, 208]], drives=[[1.0]], components_V=np.zeros((3, 1, 2, 1))),
        step_sha256=sk,
    )
    rng = np.random.default_rng(624)
    flux = rng.normal(size=(4, 4, 2, 1))
    energy = np.stack([H * (1 + i) for i in range(4)])
    common = dict(drives=[[1.0]], ring_offsets=[0, 2, 4], longitude_rad=[0.0, 1.0, 0.0, 1.5])

    def part(i):
        # No circuit reaches shell two; its field still stores energy.
        return put(
            "shell" + str(i),
            dict(
                **common,
                indices=[i],
                toroidal_by_degree_V=flux * (1 - i),
                energy_by_degree=energy * (i + 1),
                footprint_power_by_degree=np.ones((4, 4)) * (1 - i),
                footprint_density_norm=np.full(4, 8.0) * (1 - i),
            ),
            step_sha256=sk,
            radial_sha256="radial",
            footprints_sha256=["primary", "offset"],
            shell_count=2,
            quadrature=20,
            released_fac_quadrature=[10, 384],
            voltage_unit=1.0,
        )[0]

    lo, hi = part(0), part(1)
    out = tmp_path / "joined"
    geographic_balance(out, step, native, staggered, ref, [hi, lo])
    with np.load(out.with_suffix(".npz")) as a:
        pp = np.concatenate((P[:, [0, 2]], -P[:, [0, 2]]))
        np.testing.assert_allclose(a["total_V"], pp + flux.cumsum(0))
        np.testing.assert_allclose(a["geographic_toroidal_energy"], 3 * energy.cumsum(0))
        rates = X[[0, -1], :, 0].T
        np.testing.assert_allclose(a["native_toroidal_energy"], rates.T @ H @ rates)
        np.testing.assert_allclose(a["test_energy_tail_upper"][-1], 4 / 20)
    for incomplete in ([lo], [lo, lo]):
        with pytest.raises(ValueError, match="exactly once"):
            geographic_balance(tmp_path / "incomplete", step, native, staggered, ref, incomplete)


def test_two_ribbon_directions_match_the_analytic_dipole_surface_distance(form, geometry):
    """Match physical lengths along two distinct chart directions."""
    from ribbon_directions import INNER, OUTER, equal_length_pairs

    centre = np.array([1.31, 2 * np.pi - 0.04, 0.032, 0.023])
    target, radius = 500.0, 6371.0
    height, longitude = equal_length_pairs(geometry, centre, target, radius)
    # r = u cos²(latitude). Longitude separation traces a small circle;
    # its endpoint great-circle distance is not the small-circle arc.
    lat = np.arccos(np.sqrt(INNER / height[:, 0]))
    dl = np.diff(longitude[:, 1])[0]
    angles = [lat[1] - lat[0], 2 * np.arcsin(np.sqrt(INNER / centre[0]) * np.sin(dl / 2))]
    np.testing.assert_allclose(radius * INNER * np.array(angles), target, rtol=3e-6)
    np.testing.assert_array_equal(height[:, 1:], np.tile(centre[1:], (2, 1)))
    np.testing.assert_array_equal(longitude[:, [0, 2, 3]], np.tile(centre[[0, 2, 3]], (2, 1)))
    np.testing.assert_allclose((height + height[::-1]) / 2, np.stack((centre, centre)))
    assert height[0, 0] - centre[2] > INNER and height[1, 0] + centre[2] < OUTER
    with pytest.raises(ValueError, match="complete closed footprint"):
        equal_length_pairs(geometry, centre, 4000.0, radius)


def test_oriented_ribbon_balance_keeps_both_signs_and_excludes_repeated_control(
    evidence_packet, tmp_path
):
    """Check signed shell sums on both rates in physical units."""
    from ribbon_directions import compare, radial_band

    put = evidence_packet
    geom, gh = put(
        "directions",
        dict(
            centres=[[1.3, 0.5, 0.03, 0.01]],
            endpoints=np.zeros((3, 2, 4)),
            separation_km=np.zeros((1, 2, 2)),
            chart_angle_deg=[87],
        ),
        geometry_sha256="g",
        solution_sha256="s",
        ring_sha256="original",
        voltage_unit=4,
        directions=["apex radius", "apex longitude"],
    )
    radial, rh = put("shell-grid", dict(radii=[1.4, 1.2]))
    step, kh = put(
        "state", dict(drives=np.eye(2)), geometry_sha256="g", solution_sha256="s", radial_sha256=rh
    )
    meta = dict(
        geometry_sha256="g",
        step_sha256=kh,
        source_refinement=1.5,
        released_fac_quadrature=[9, 16],
        voltage_unit=4,
    )
    P = np.arange(12.0).reshape(3, 2, 2) - 1
    T = np.arange(36.0).reshape(3, 3, 2, 2) - 13
    T[0] = 0
    ref, _ = put(
        "control",
        dict(
            drives=np.eye(2),
            fixed_drive=[0.5, -0.3],
            degree=np.arange(3),
            poloidal_V=P[:1],
            toroidal_V=T.cumsum(0)[:, :1],
        ),
        footprints_sha256=["original"],
        **meta,
    )
    per, _ = put("perimeter", dict(poloidal_V=P), footprints_sha256=gh, step_sha256=kh)
    work, _ = put("source", dict(rate_work=(P + 0.125) / 4), footprints_sha256=gh, step_sha256=kh)
    parts = []
    for i in (1, 0):
        a, _ = put(
            f"part-{i}",
            dict(
                drives=np.eye(2),
                ring_offsets=[0, 3],
                longitude_rad=[1, 0.5, 0.5],
                indices=[i],
                toroidal_by_degree_V=T * (i - 0.25) * 2,
                energy_by_degree=np.zeros((3, 4, 4)),
                footprint_power_by_degree=np.zeros((3, 3)),
                footprint_density_norm=np.ones(3),
            ),
            footprints_sha256=[gh],
            radial_sha256=rh,
            shell_count=2,
            quadrature=24,
            **meta,
        )
        parts.append(a)
    compare(tmp_path / "result", geom, step, ref, per, work, parts)
    with np.load(tmp_path / "result.npz") as a:
        np.testing.assert_allclose(a["total_V"][:, 0], (T.cumsum(0) + P)[:, 1:])
        np.testing.assert_allclose(a["source_minus_perimeter_poloidal_V"], 0.125)
        np.testing.assert_array_equal(a["control_toroidal_replay_V"], 0)
        np.testing.assert_array_equal(a["control_poloidal_replay_V"], 0)
    with pytest.raises(ValueError, match="every radial shell"):
        compare(tmp_path / "missing", geom, step, ref, per, work, parts[:1])
    comparison = tmp_path / "result.npz"
    radial_band(tmp_path / "band", comparison, radial, parts, cutoffs=(1, 2))
    with np.load(tmp_path / "band.npz") as a:
        np.testing.assert_array_equal(a["block_at_shell"], [1, 0])
        np.testing.assert_allclose(a["block_V"][:, 0], np.stack([1.5 * T[2, 1:], -0.5 * T[2, 1:]]))
    with pytest.raises(ValueError, match="every shell"):
        radial_band(tmp_path / "duplicate", comparison, radial, parts[:1] * 2, cutoffs=(1, 2))


def test_sheet_vector_potential_matches_two_signed_dipole_latitude_circles(form, geometry):
    """Each dipole separator leg has dI/dv = ±amplitude/R_M²."""
    from kompe import SHBasis
    from ribbon_directions import OUTER
    from ribbon_sheet_spectrum import sheet_potential
    from scipy.special import eval_legendre

    radius = 1.09
    h = SHBasis(7, 7, legendre_method="scipy")
    amp = np.array([[[1.0, -0.3]], [[0.2, 0.9]]])
    potential = sheet_potential(geometry, radius, h, amp, 64)
    zonal = np.asarray(h.m) == 0
    ell = np.asarray(h.n)[zonal]
    mu = np.sqrt(1 - radius / OUTER)
    # The latitude line measures have no cos/sin longitude modes.
    expected = eval_legendre(ell, mu)[:, None] * amp[0, 0]
    expected -= eval_legendre(ell, -mu)[:, None] * amp[1, 0]
    expected *= ((2 * ell + 1) / (2 * OUTER**2 * ell * (ell + 1)))[:, None]
    np.testing.assert_allclose(potential[zonal], expected, atol=2e-8)
    np.testing.assert_allclose(potential[~zonal], 0.0, atol=2e-8)


def test_poloidal_sweep_separates_source_change_and_observation_cutoff(evidence_packet, tmp_path):
    """Replay actual saved rates, not the two nearest re-solves."""
    from ribbon_directions import faraday_sweep, poloidal_sweep

    put = evidence_packet
    rng = np.random.default_rng(426)
    original = np.array([[1.0, 0.0], [0.2, -2.0]])
    old = np.column_stack((original[:, 1], np.zeros(2), original[:, 0]))
    C = np.vstack((old, [0.0, 0.5, 0.3]))
    X = rng.normal(size=(3, 3, 2))
    ref = X[[0, -1]]
    actual = np.stack((ref[:, 2], ref[:, 0], 0.5 * ref[:, 1] + 0.3 * ref[:, 2]), axis=1)
    K = rng.normal(size=(5, 3, 3))
    K[0] = 0
    unit = 4.5
    V = unit * np.einsum("lsk,ckd->lscd", K, actual)
    # An independent observer has a small signed difference at l=2.
    V[2, 1:] += np.array([-0.12, 0.04])[:, None, None]
    step, kh = put("step", dict(drives=np.eye(2), current_coordinates=C, span_coefficients=X))
    field, fh = put(
        "field", dict(original_currents=original), candidate_sha256="grid", sources_sha256="FAC"
    )
    rates = rng.normal(size=(4, 3, 2))
    cases = np.array([[2, 2], [2, 3], [4, 2], [4, 3]])
    cross, _ = put(
        "cross",
        dict(
            cases=cases,
            drives=np.eye(2),
            source_coefficients=rates,
            old_physical_currents=original @ rates[:, :2],
            fine_coefficients=rates[:, 2:],
        ),
        reference_step_sha256=kh,
        field_sha256=fh,
        sources_sha256="FAC",
        rule=[6, 4, 8, 3],
    )
    geo, gh = put(
        "geo", dict(centres=np.ones((1, 4))), voltage_unit=unit, directions=["height", "longitude"]
    )
    rows, _ = put(
        "rows",
        dict(original_patterns=original, original_by_degree=K[..., :2], fac_by_degree=K[..., 2:]),
        footprints_sha256=gh,
        grid_sha256="grid",
        sources_sha256="FAC",
    )
    per, _ = put("perimeter", dict(poloidal_by_degree_V=V), step_sha256=kh, footprints_sha256=gh)
    cmp, _ = put(
        "compare",
        dict(drives=np.eye(2), fixed_drive=[0.3, -0.1], poloidal_V=V.sum(0)[None, 1:]),
        footprints_sha256=gh,
        step_sha256=kh,
    )
    poloidal_sweep(tmp_path / "out", cross, field, rows, step, geo, per, cmp)
    with np.load(tmp_path / "out.npz") as a:
        expected = unit * np.einsum("lsk,ckd->lscd", K[:, 1:], rates)
        np.testing.assert_allclose(a["poloidal_V"][:, 0], expected.cumsum(0))
        np.testing.assert_allclose(a["reference_minus_perimeter_V"][:2], 0, atol=1e-14)
        offset = np.array([0.12, -0.04])[:, None, None] * np.ones((2, 2, 2))
        np.testing.assert_allclose(
            a["reference_minus_perimeter_V"][2:, 0], np.stack([offset] * 3), atol=1e-14
        )
    # Cross two independent toroidal observations with the solved
    # currents, never with the rate from a neighbouring case.
    native, expected_T, expected_ref = [], [], []
    for panels in (6, 9):
        old, fac = rng.normal(size=(3, 2)), rng.normal(size=(3, 1))
        observer = np.column_stack((old @ original, fac))
        ref_T = np.einsum("sk,ckd->scd", observer[1:], actual)[None, ...]
        t, _ = put(
            f"T{panels}",
            dict(original_V=old, fine_V=fac, toroidal_V=ref_T, drives=np.eye(2)),
            step_sha256=kh,
            footprints_sha256=gh,
            sources_sha256="FAC",
            rule=[panels, 4, 8, 3],
        )
        native.append(t)
        expected_T.append(np.einsum("sk,ckd->scd", observer[1:], rates)[None, ...])
        expected_ref.append(ref_T + V.sum(0)[None, 1:])
    faraday_sweep(tmp_path / "faraday", cross, tmp_path / "out.npz", native)
    with np.load(tmp_path / "faraday.npz") as a:
        np.testing.assert_allclose(a["toroidal_V"], expected_T)
        fixed = expected.sum(0)[None, ...]
        np.testing.assert_allclose(a["fixed_poloidal_cutoff_V"], expected_T + fixed)
        matched = np.stack(
            [expected[: ell + 1, :, c].sum(0) for c, (ell, _) in enumerate(cases)], 1
        )
        np.testing.assert_allclose(a["matched_poloidal_cutoff_V"], expected_T + matched)
        np.testing.assert_allclose(a["reference_V"], expected_ref)


def test_native_direction_rows_reapply_all_signed_currents_on_both_free_rates(
    evidence_packet, tmp_path
):
    """Compare shell work with independently summed physical sources."""
    from ribbon_directions import native_toroidal

    rng = np.random.default_rng(1036)
    J = rng.normal(size=(3, 4, 2))
    F = rng.normal(size=(3, 2, 2))
    R = rng.normal(size=(3, 3, 4))
    S = rng.normal(size=(3, 3, 2))
    g, gh = evidence_packet(
        "geo",
        dict(centres=np.ones((1, 4)), endpoints=np.zeros((3, 2, 4))),
        directions=["apex radius", "apex longitude"],
        geometry_sha256="g",
        solution_sha256="sol",
    )
    k, _ = evidence_packet(
        "step",
        dict(old_physical_currents=J, fine_coefficients=F, drives=np.eye(2)),
        solution_sha256="sol",
        geometry_sha256="g",
        radial_sha256="r",
        sources_sha256="f",
    )
    parts = []
    for i in (2, 0, 1):
        p, _ = evidence_packet(
            f"shell{i}",
            dict(original_V=R[i], fine_V=S[i], indices=[i]),
            count=3,
            rule=[16, 5, 12, 4],
            footprints_sha256=gh,
            radial_sha256="r",
            sources_sha256="f",
            solution_sha256="sol",
        )
        parts.append(p)
    native_toroidal(tmp_path / "result", g, k, parts)
    with np.load(tmp_path / "result.npz") as a:
        direct = np.stack(
            [
                sum(r @ J[state] + s @ F[state] for r, s in zip(R, S, strict=True))
                for state in (0, -1)
            ],
            axis=1,
        )
        np.testing.assert_allclose(a["control_toroidal_V"], direct[0])
        np.testing.assert_allclose(a["toroidal_V"][0], direct[1:])
        np.testing.assert_allclose(a["original_V"], R.sum(axis=0))
    with pytest.raises(ValueError, match="every native shell"):
        native_toroidal(tmp_path / "incomplete", g, k, parts[:2])


def test_current_family_flux_keeps_every_requested_probe_and_anchors_the_rate(form):
    """Check all components against a direct physical-current sum."""
    from apex_current_split import refinement_voltages

    rng = np.random.default_rng(304)
    C = rng.normal(size=(5, 4))
    X = rng.normal(size=(6, 4, 2))
    delta = C @ (X - X[0])
    old = rng.normal(size=(3, 2)) + delta[:, :3]
    fine = rng.normal(size=(2, 2)) + delta[:, 3:]
    k = dict(
        span_coefficients=X[[0, -1]],
        old_physical_currents=old[[0, -1]],
        fine_coefficients=fine[[0, -1]],
    )
    coordinates = dict(replaced=np.array([], int), change=np.empty((0, 0)))
    A, B = rng.normal(size=(4, 2, 3)), rng.normal(size=(4, 2, 2))
    measured, replay = refinement_voltages(k, C, coordinates, X, A, B)
    direct = np.stack([A @ j + B @ f for j, f in zip(old, fine, strict=True)], axis=2)
    np.testing.assert_allclose(measured, direct, atol=1e-14)
    np.testing.assert_allclose(replay, 0, atol=1e-14)


def test_tied_bands_recover_unsplit_physical_field_and_release_in_order(form):
    """Compare against direct least squares on the summed fields."""
    from apex_current_split import band_refinement_rates

    rng = np.random.default_rng(869)
    parent = rng.normal(size=(17, 4))
    bands = rng.normal(size=(4, 17, 2))
    field = np.column_stack((parent, *bands))
    load = rng.normal(size=(17, 2))
    rates = band_refinement_rates(field.T @ field, -field.T @ load, len(bands))
    # Solve independently by least squares on the physical fields,
    # summing the fields that must share the same amplitudes.
    for count, x in enumerate(rates):
        groups = [] if not count else [*bands[: count - 1], bands[count - 1 :].sum(0)]
        A = np.column_stack((parent, *groups))
        expected = A @ np.linalg.lstsq(A, load, rcond=None)[0]
        np.testing.assert_allclose(field @ x, expected, atol=2e-14)


def test_condensed_bands_detect_field_response_outside_parent_solutions(form):
    """A new mesh can excite directions outside the condensed span."""
    from apex_current_split import band_field_response, band_refinement_rates

    rng = np.random.default_rng(1607)
    fields = rng.normal(size=(25, 12))
    H = fields.T @ fields
    U = np.vstack((rng.normal(size=(8, 2)), np.zeros((4, 2))))
    parent = -np.linalg.solve(H[:8, :8], np.column_stack((U[:8], H[:8, 8:])))
    S = np.vstack((parent, np.pad(np.eye(4), ((0, 0), (2, 0)))))
    extra = rng.normal(size=(3, 12))
    change = extra.T @ extra
    base, refined, derivative, residual = band_field_response(H, U, 2, S, (H + change) @ S)
    np.testing.assert_allclose(base, band_refinement_rates(H, U, 2), atol=1e-14)
    eps = 1e-5
    plus = band_refinement_rates(H + eps * change, U, 2)
    minus = band_refinement_rates(H - eps * change, U, 2)
    np.testing.assert_allclose(derivative, (plus - minus) / (2 * eps), atol=2e-10)
    defect = (H + change) @ refined[-1] + U
    np.testing.assert_allclose(S.T @ defect, 0, atol=1e-14)
    assert np.linalg.norm(defect) > 0.01
    np.testing.assert_allclose(residual[-1], -np.linalg.solve(H, defect), atol=1e-14)


def test_disjoint_shell_fields_bound_magnetic_work_without_changing_the_currents(form):
    """Compare with direct volume fields and their projections."""
    from refined_field_residual import measured_work_floor

    rng = np.random.default_rng(825)
    shells = rng.normal(size=(4, 5, 9))
    currents = rng.normal(size=(9, 3))
    fields = shells @ currents
    work = shells.swapaxes(1, 2) @ fields
    gram = fields.swapaxes(1, 2) @ fields
    whole = measured_work_floor(work.sum(0), gram.sum(0))
    blocks = sum(measured_work_floor(J, G) for J, G in zip(work, gram, strict=True))
    exact = sum(F.T @ F for F in shells)
    # Test the same physical currents in each block. Expanding the
    # volume test space increases the floor, never the actual work.
    projected = [np.linalg.qr(W)[0].T @ F for W, F in zip(fields, shells, strict=True)]
    np.testing.assert_allclose(blocks, sum(p.T @ p for p in projected), atol=3e-14)
    assert np.linalg.eigvalsh(blocks - whole)[0] > -1e-13
    assert np.linalg.eigvalsh(exact - blocks)[0] > -1e-13
    np.testing.assert_allclose(blocks @ currents, exact @ currents, atol=1e-13)


def test_voltage_enclosure_for_distinct_fields_with_identical_measured_work(form):
    """Vary unseen magnetic energy; attain both limiting voltages."""
    from apex_current_split import unresolved_voltage_ball

    rng = np.random.default_rng(988)
    L = rng.normal(size=(9, 9)) + 4 * np.eye(9)
    P = L.T @ L
    S = rng.normal(size=(9, 5))
    U = rng.normal(size=(9, 3))
    R = rng.normal(size=(16, 9))
    B = P @ S
    y = -np.linalg.solve(S.T @ B, S.T @ U)
    r = B @ y + U
    centre, site, drive = unresolved_voltage_ball(P, B, r, R)
    d = rng.normal(size=3)
    # This observer saturates the bound for T=0. Additional energy
    # orthogonal to S can suppress the entire missing correction.
    q = np.linalg.lstsq(R.T, r @ d, rcond=None)[0]
    radius = np.sqrt((q @ site @ q) * (d @ drive @ d))
    assert radius > 0
    for amplitude in (0, 1, 1e5):
        H = P + amplitude * r @ r.T
        z = -np.linalg.solve(H, U) - S @ y
        distance = q @ (R @ z - centre) @ d
        assert abs(distance) <= radius * (1 + 1e-10)
        if not amplitude:
            np.testing.assert_allclose(distance, -radius)
        elif amplitude == 1e5:
            np.testing.assert_allclose(distance, radius, rtol=1e-3)


def test_a_drive_combination_can_exclude_zero_when_each_drive_allows_it(form):
    """Use a translated circle whose distance is known exactly."""
    from refined_field_residual import separating_drive

    centre = np.array([[0.8, 0.8], [-0.1, 0.1]])
    identity = np.eye(2)
    physical = np.array([[2.0, 0], [0.25, 0.5]])
    ratios, d, q = separating_drive(centre, identity, identity, physical)
    assert np.all(np.linalg.norm(centre, axis=0) < 1)
    np.testing.assert_allclose(ratios, [0.02, 1.28])
    np.testing.assert_allclose(np.linalg.norm(physical.T @ d), 1)
    np.testing.assert_allclose(np.linalg.norm(q), 1)
    # Distance from the origin to a Euclidean ball is analytic here.
    lower = q @ centre @ d - np.linalg.norm(d)
    np.testing.assert_allclose(lower, np.linalg.norm(centre @ d) - np.linalg.norm(d))
    assert lower > 0


def test_periodic_work_is_dual_to_the_current_in_each_longitude_band(form):
    """Knot insertion must preserve the work on every Fourier pair."""
    from apex_current_split import periodic_work_rows
    from apex_height_work import height_profiles
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from poloidal_current_spectrum import periodic_source_amplitudes
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    coarse = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    rng = np.random.default_rng(681)
    low, last = 3, 7
    n = 1 + len(knot)
    parent = rng.normal(size=((1 + knot.shape[1]) * (2 * low + 1) - 1, 4))
    height = rng.normal(size=(len(added) * (2 * low + 1), 4))
    high = rng.normal(size=(n * 2 * (last - low), 4))
    a = periodic_source_amplitudes(knot, added, nearby, parent, height, high, low, last)
    work = rng.normal(size=(*a.shape[:2], 3))
    rows, m = periodic_work_rows(work, coarse, low)
    currents = np.vstack((parent, height, high))
    for order in range(last + 1):
        phases = slice(max(0, 2 * order - 1), 2 * order + 1)
        expected = np.einsum("nmj,nmk->jk", work[:, phases], a[:, phases])
        np.testing.assert_allclose(rows[m == order].T @ currents[m == order], expected, atol=2e-14)


def test_nested_periodic_sources_minimize_magnetic_work_without_fitting_a_flux(
    evidence_packet, tmp_path
):
    """Use direct field-space least squares as the independent check."""
    from apex_current_split import periodic_refinement, periodic_refinement_rates

    rng = np.random.default_rng(915)
    B = rng.normal(size=(19, 12))
    forcing = rng.normal(size=(len(B), 3))
    # The boundary applies no direct work to the nine new closed FACs.
    Q = np.linalg.qr(B[:, 3:])[0]
    forcing -= Q @ (Q.T @ forcing)
    H, U = B.T @ B, -(B.T @ forcing)
    profile = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    order = np.array([1, -1, 2, -2, 0, 1, -1, 2, -2])
    limits, rates = periodic_refinement_rates(H, U, profile, order)
    np.testing.assert_array_equal(limits, [0, 1, 2])
    field_error = []
    for meridional, family in enumerate(rates):
        for limit, x in zip(limits, family, strict=True):
            use = np.r_[
                np.ones(3, dtype=bool), (abs(order) <= limit) & ((profile == 0) | bool(meridional))
            ]
            expected = np.linalg.lstsq(B[:, use], forcing, rcond=None)[0]
            np.testing.assert_allclose(x[use], expected, atol=4e-15)
            np.testing.assert_array_equal(x[~use], 0)
        field_error.append(np.linalg.norm(B @ family - forcing, axis=(-2, -1)))
    assert np.all(np.diff(field_error, axis=1) < 0)
    assert np.all(field_error[1] < field_error[0])

    # Independent flux rows, including separate old and fine currents.
    put = evidence_packet
    coord, ck = put(
        "coords", dict(change=np.empty((10, 0)), replaced=np.array([], int)), geometry_sha256="g"
    )
    C = np.eye(12)[:, [0, 10, 11]]
    eq, ek = put("eq", dict(current_coordinates=C), step_sha256="parent", candidate_sha256="base")
    measure = np.diag(np.arange(1, 10))
    direction, wk = put(
        "currents",
        dict(
            equation_direction=np.eye(10)[:, 1:],
            profiles=profile,
            signed_order=order,
            density_gram=measure,
        ),
        geometry_sha256="g",
        step_sha256="parent",
        equations_sha256=ek,
        voltage_unit=3,
        provenance={"coords": ck},
    )
    xx = np.stack([rates[0, 0], rates[-1, -1]])
    old = np.r_[0, 3:12]
    step, _ = put(
        "step",
        dict(
            drives=np.eye(3),
            poloidal_work=0.7 * H,
            toroidal_work=0.3 * H,
            upper_work=U,
            span_coefficients=xx,
            old_physical_currents=xx[:, old],
            fine_coefficients=xx[:, 1:3],
        ),
        geometry_sha256="g",
        solution_sha256="s",
        radial_sha256="r",
        rule=[3],
        sources_sha256="currents",
        step_sha256="parent",
        response_sha256=wk,
    )
    rows = rng.normal(size=(5, 2, 12))
    observer, _ = put(
        "observer",
        dict(
            drives=np.eye(3),
            fixed_drive=[1, 0, 0],
            apex_longitude_rad=np.arange(5),
            old_source_V=rows[:, :, old],
            fine_source_V=rows[:, :, 1:3],
        ),
        geometry_sha256="g",
        solution_sha256="s",
        radial_sha256="r",
        shell_rule=[3],
        sources_sha256="currents",
    )
    output = tmp_path / "refinement"
    periodic_refinement(output, step, eq, direction, coord, observer)
    with np.load(output.with_suffix(".npz")) as result:
        np.testing.assert_allclose(
            result["field_V"], np.einsum("pkn,flnd->pkfld", rows[1:], rates), atol=2e-14
        )
        r = (H @ rates + U)[..., 3:, :]
        gram = 9 * r.swapaxes(-1, -2) @ np.linalg.solve(measure, r)
        np.testing.assert_allclose(result["density_work_gram"], gram, atol=3e-13)


def test_projected_ribbon_retains_each_longitude_return(evidence_packet, tmp_path):
    """Recover the projected FAC density from its work coordinates."""
    from apex_current_split import complete_periodic
    from apex_height_work import height_profiles
    from closed_fac_coverage import longitude_pair_projection, panel_rule
    from experiments.igrf.closed_tube_currents import (
        apex_prolongation,
        spline_meridional_transport,
    )
    from poloidal_current_spectrum import periodic_source_amplitudes
    from ribbon_current_work import project_footprints, projected_balance
    from ribbon_directions import apertures
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    put = evidence_packet
    parent = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    coarse, added, nearby, _ = height_profiles(parent)
    fine = height_profiles(coarse)[0]
    K, L = apex_prolongation(parent, coarse), apex_prolongation(coarse, fine)
    # Two of the high phases live in a new bank; the first 32 returns
    # come from original currents, not the later periodic block.
    low, high, start = 17, 18, 200
    nc, nf = 2 * low + 1, 2 * high + 1
    end = start + (1 + K.shape[1]) * nc - 1
    idx = np.r_[:173, start + 32 : end]
    stop = len(idx) + len(added) * nc
    n = stop + (1 + len(K)) * (nf - nc)
    _, b = put("bisected-apex-switch-20261125", {}, coarse_edges=parent.tolist(), order=low)
    sol, s = put(
        "solution",
        dict(old_indices=idx, signed_order=np.arange(high + 1)),
        baseline_sha256=b,
        compact_field_enrichment={"reference_sha256": "geographic reference"},
        apex_edges=coarse.tolist(),
        old_count=stop,
        geometry_sha256="IGRF",
        voltage_unit=2.4,
    )
    coords, _ = put(
        "coords", dict(replaced=np.array([], int), change=np.empty((n, 0))), geometry_sha256="IGRF"
    )
    endpoints = np.array(
        [
            [[1.22, 0.82, 0.05, 0.14], [1.22, 1.13, 0.05, 0.14]],
            [[1.28, 6.23, 0.06, 0.15], [1.28, 0.21, 0.06, 0.15]],
        ]
    )
    ring, h = put(
        "ring",
        dict(endpoints=endpoints, apex_longitude_rad=[0.97, 0.08]),
        solution_sha256=s,
        voltage_unit=2.4,
    )
    rng = np.random.default_rng(5291)
    F = rng.normal(size=(len(L), nf, 3))
    src, f = put(
        "currents",
        dict(fine_currents=F, apex_edges=fine),
        solution_sha256=s,
        geometry_sha256="IGRF",
    )
    tests = tmp_path / "projected"
    project_footprints(tests, ring, sol, coords, src)
    tests = tests.with_suffix(".npz")
    u, du = panel_rule(fine, 11)
    U = spline_meridional_transport(u, 0, fine, 0)[1]

    def synthesize(rates):
        original = np.zeros((end, rates.shape[-1]))
        original[idx] = rates[: len(idx)]
        periodic = original[start:].copy()
        periodic[:32] += original[np.r_[103:119, 157:173]]
        return periodic_source_amplitudes(
            K, added, nearby, periodic, rates[len(idx) : stop], rates[stop:n], low, high
        )

    with np.load(tests) as t:
        Y, Z = t["periodic_tests"], t["extended_tests"]
        broad, extended = synthesize(Y), synthesize(Z[:n])
    # The geographic cases need not follow storage order in the
    # poloidal trace bank. Require the same lobes, not just the IDs.
    traced, _ = put(
        "named-traces",
        dict(paths=[7, 0], endpoints=endpoints),
        solution_sha256=b,
        geometry_sha256="IGRF",
    )
    geographic_meta = dict(solution_sha256="geographic reference", geometry_sha256="IGRF")
    refs, _ = put("ref", dict(paths=[0, 7]), endpoints=endpoints[::-1].tolist(), **geographic_meta)
    named = tmp_path / "named-tests"
    project_footprints(named, traced, sol, coords, src, geographic_traces=refs)
    with np.load(named.with_suffix(".npz")) as tests_by_id:
        np.testing.assert_array_equal(tests_by_id["endpoints"], endpoints[::-1])
        np.testing.assert_allclose(tests_by_id["extended_tests"], Z[:, ::-1], atol=1e-13)
    # The width experiment changes the compact support, not the
    # location, lobe spacing, or the original held-out footprints.
    apertures(tmp_path / "widths", sol, named.with_suffix(".npz"), path=7, ratios=[0.2, 0.5])
    with np.load(tmp_path / "widths.npz") as a:
        np.testing.assert_array_equal(a["source_path"], [0, 7, 7, 7])
        np.testing.assert_array_equal(a["endpoints"][:2], endpoints[::-1])
        for narrowed, ratio in zip(a["endpoints"][2:], [0.2, 0.5], strict=True):
            np.testing.assert_array_equal(narrowed[:, :2], endpoints[0, :, :2])
            np.testing.assert_allclose(narrowed[:, 2:], ratio * endpoints[0, :, 2:])
    with pytest.raises(ValueError, match="fraction"):
        apertures(tmp_path / "invalid", sol, named.with_suffix(".npz"), path=7, ratios=[1.1])
    wrong, _ = put(
        "wrong-ref", dict(paths=[0, 7]), endpoints=endpoints.tolist(), **geographic_meta
    )
    with pytest.raises(AssertionError):
        project_footprints(
            tmp_path / "different-loops", traced, sol, coords, src, geographic_traces=wrong
        )
    for j, ends in enumerate(endpoints):
        c, phase, _, _ = longitude_pair_projection(ends, coarse, high, 24)
        d, _, _, _ = longitude_pair_projection(ends, fine, high, 24)
        np.testing.assert_allclose(broad[:, :, j], np.outer(np.r_[1.0, c], phase), atol=3e-12)
        np.testing.assert_allclose(extended[0, :, j], phase, atol=3e-12)
        density = L @ extended[1:, :, j] + F @ Z[n:, j]
        # The error is orthogonal to every added fine current, and
        # retains zero meridional integral separately at every phase.
        error = U @ (np.outer(d, phase) - density)
        np.testing.assert_allclose(du @ error, 0, atol=2e-12)
        weighted_error = du[:, None] * error * np.r_[2.0, np.ones(nf - 1)]
        np.testing.assert_allclose(np.einsum("um,imk,ui->k", weighted_error, F, U), 0, atol=3e-11)
    # A signed physical-work remainder, not the difference of norms.
    r = rng.normal(size=(len(Z), 2))
    p_action = rng.normal(size=r.shape)
    t_action = r - p_action
    step, k = put(
        "step",
        dict(
            span_coefficients=np.eye(2)[None],
            old_toroidal_action=t_action[:n],
            fine_toroidal_action=t_action[n:],
            paths=[7, 0],
            drives=np.eye(2),
            native_poloidal_V=(2.4 * Y.T @ p_action[:n])[None],
            native_toroidal_V=(2.4 * Y.T @ t_action[:n])[None],
        ),
        sources_sha256=f,
        solution_sha256=s,
        geometry_sha256="IGRF",
        preparation_sha256="preparation",
    )
    e, _ = put(
        "eq",
        dict(
            current_equation_residual=r[None],
            poloidal_current_action=p_action,
            applied=np.zeros_like(r),
            drives=np.eye(2),
        ),
        step_sha256=k,
        original_current_count=n,
        candidate_sha256="native",
    )
    physical = np.array([[-0.2, 0.8]])
    physical_p = np.array([[2.7, -4.1]])
    leg_error = np.array([[0.04, -0.07]])
    field, _ = put(
        "field",
        dict(
            fixed_drive=[1.0, -0.3],
            source_voltage_V=physical,
            loop_voltage_V=physical - leg_error,
            poloidal_work=np.vstack(([0.0, 0.0], physical_p / 2.4)),
            poloidal_work_minus_perimeter_V=np.vstack(([0.0, 0.0], leg_error)),
        ),
        step_sha256=k,
        footprints_sha256=h,
    )
    out = tmp_path / "measured"
    projected_balance(out, tests, step, e, field)
    with np.load(out.with_suffix(".npz")) as a:
        expected = 2.4 * np.stack([Y[:, 1:].T @ r[:n], Z[:, 1:].T @ r])
        np.testing.assert_allclose(a["projected_V"], expected)
        for name, action in (("poloidal", p_action), ("toroidal", t_action)):
            np.testing.assert_allclose(
                a["projected_" + name + "_V"],
                2.4 * np.stack([Y[:, 1:].T @ action[:n], Z[:, 1:].T @ action]),
            )
        np.testing.assert_allclose(a["physical_poloidal_V"], physical_p)
        np.testing.assert_allclose(a["physical_toroidal_V"], physical - physical_p)
        np.testing.assert_allclose(a["unrepresented_V"], physical - expected)
        np.testing.assert_array_equal(a["applied_V"], 0.0)
    projected_balance(tmp_path / "blind", tests, step, e)
    with np.load(tmp_path / "blind.npz") as a:
        np.testing.assert_allclose(a["projected_V"], expected)
        assert "physical_V" not in a
    rate_work, _ = put(
        "work-on-rates",
        dict(
            poloidal_rate_work=p_action,
            toroidal_rate_work=t_action,
            current_equation_residual=r[None],
            applied=np.zeros_like(r),
        ),
        step_sha256=k,
        original_current_count=n,
    )
    projected_balance(tmp_path / "from-rates", tests, step, rate_work)
    geo_components = rng.normal(size=(1, 3, 2, 2))
    cases = np.array([[7, 96, 96], [0, 96, 96], [7, 96, 128]])
    geo, _ = put(
        "measured-geo",
        dict(cases=cases, drives=np.eye(2), fixed_drive=[1, 0], components_V=geo_components),
        step_sha256=k,
        geometry_sha256="IGRF",
    )
    projected_balance(tmp_path / "named-work", named.with_suffix(".npz"), step, rate_work, geo)
    with np.load(tmp_path / "named-work.npz") as a:
        np.testing.assert_array_equal(a["paths"], [0, 7])
        np.testing.assert_array_equal(a["geographic_cases"], cases)
        np.testing.assert_array_equal(a["geographic_components_V"], geo_components[-1])
        np.testing.assert_allclose(a["projected_V"][1], 2.4 * Z[:, ::-1].T @ r)
        np.testing.assert_allclose(
            a["native_components_V"].sum(axis=1), 2.4 * Y[:, ::-1].T @ r[:n]
        )
    with np.load(tmp_path / "blind.npz") as full, np.load(tmp_path / "from-rates.npz") as summed:
        for name in full.files:
            np.testing.assert_allclose(summed[name], full[name])
    # A complete coarse solve uses every pair of profile and phase,
    # except the forbidden net current, in these same coordinates.
    complete_periodic(tmp_path / "coarse", sol, step, e, coords, cell_stride=2, order=2)
    with np.load(tmp_path / "coarse.npz") as a:
        W, m, prof = a["equation_direction"], a["signed_order"], a["profiles"]
        assert set(zip(prof, m, strict=True)) == {
            (i, j) for i in range(1 + K.shape[1]) for j in range(-2, 3) if (i, j) != (0, 0)
        }
        density = synthesize(W)
        angular = 2 * abs(m) - (m > 0)
        direct = np.zeros_like(density)
        for i, (p, ph) in enumerate(zip(prof, angular, strict=True)):
            if p:
                direct[1:, ph, i] = K[:, p - 1]
            else:
                direct[0, ph, i] = 1.0
        np.testing.assert_allclose(density, direct, atol=3e-13)
        assert np.linalg.eigvalsh(a["density_gram"])[0] > 0

    # Complete the next height level without re-adding any current
    # already present or selecting a shape by its residual.
    parent_trial, ph = put(
        "with-coarse",
        dict(current_coordinates=W),
        sources_sha256=f,
        solution_sha256=s,
        geometry_sha256="IGRF",
        preparation_sha256="prep",
    )
    rhs, _ = put(
        "new-equations",
        dict(current_equation_residual=r[None], applied=np.zeros_like(r), drives=np.eye(2)),
        step_sha256=ph,
        original_current_count=n,
        candidate_sha256="native",
    )
    complete_periodic(
        tmp_path / "new-cubics",
        sol,
        parent_trial,
        rhs,
        coords,
        cell_stride=1,
        order=1,
        refine_from=tmp_path / "coarse.npz",
    )
    with np.load(tmp_path / "new-cubics.npz") as a:
        old = W[:, abs(m) <= 1]
        delta = a["equation_direction"]
        assert delta.shape[1] == 3 * (len(coarse) - len(parent))
        np.testing.assert_allclose(synthesize(delta)[1:, :3], a["fine_currents"], atol=3e-13)
        union = np.column_stack((old, delta))
        assert np.linalg.matrix_rank(union) == (len(coarse) - 3) * 3 - 1


def test_projected_apex_tail_against_compact_polynomial(form):
    """Integrate a compact lobe and its broad return analytically."""
    from experiments.igrf.closed_tube_currents import spline_meridional_transport
    from footprint_current_work import footprint_apex_work
    from scipy.special import betainc
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    H = OUTER - INNER
    mid, h = 0.57, 0.12  # apex and half-width in coordinates [0,1]
    ends = np.array([[INNER + mid * H, v, h * H, 0.15] for v in (1.0, 1.3)])
    edges = np.linspace(INNER, OUTER, 9)
    n = spline_meridional_transport(ends[0, :1], 0, edges, 0)[1].shape[1]
    # Select w(u) cos(v) in the work density, with unit angular work.
    riesz = np.zeros((1 + n, 3, 1))
    riesz[0, 1, 0] = 1.0
    full, tail, lobe = footprint_apex_work(
        ends, edges, np.zeros(n), np.array([0, 1 / np.pi, 0]), riesz
    )[:, 0]
    expected = 10 / (7 * H)  # integral of w squared
    np.testing.assert_allclose(
        [full, tail], [expected, expected * (1 - betainc(5, 5, mid + h) + betainc(5, 5, mid - h))]
    )
    # The compact kernel has second and fourth moments 1/9 and 1/33.
    np.testing.assert_allclose(
        lobe,
        30 / H * (mid**2 * (1 - mid) ** 2 + h**2 * (1 - 6 * mid + 6 * mid**2) / 9 + h**4 / 33),
    )


def test_balanced_fac_removes_only_the_coarse_current(form):
    """Check charge, orthogonality and source-coordinate recovery."""
    from apex_current_split import meridional_current_rates, split_balanced_density
    from apex_height_work import height_profiles
    from closed_fac_coverage import panel_rule
    from experiments.igrf.closed_tube_currents import (
        apex_prolongation,
        spline_meridional_transport,
    )
    from poloidal_current_spectrum import periodic_source_amplitudes
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    parent = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    coarse, added, nearby, _ = height_profiles(parent)
    fine, _, _, _ = height_profiles(coarse)
    K = apex_prolongation(parent, coarse)
    u, du = panel_rule(fine, 13)  # independent of the five-point projection
    B, F = [spline_meridional_transport(u, 0, e, 0)[1] for e in (coarse, fine)]
    raw = np.random.default_rng(614).normal(size=(F.shape[1], 5, 2))
    coeff, companion = split_balanced_density(coarse, fine, raw)
    n = raw.shape[-1]
    broad = F @ companion.reshape(F.shape[1], -1)
    np.testing.assert_allclose(broad, B @ coeff.reshape(B.shape[1], -1), atol=2e-13)
    fine_value = F @ (raw - companion).reshape(F.shape[1], -1)
    np.testing.assert_allclose(du @ fine_value, 0, atol=2e-13)
    np.testing.assert_allclose(B.T @ (du[:, None] * fine_value), 0, atol=2e-12)
    assert np.linalg.norm(fine_value) > 0.1 * np.linalg.norm(broad)

    # Inherited currents include unrelated fields, a zero longitude
    # return, then parent meridional splines; other slots stay empty.
    phases = 3
    indices = np.r_[1, 3 : 6 + K.shape[1] * phases]
    old_count = len(indices) + 3 + len(added) * phases
    arr = meridional_current_rates(parent, 1, indices, old_count, coeff)
    inherited = np.zeros((indices[-1] + 1, n))
    inherited[indices] = arr[: len(indices)]
    np.testing.assert_array_equal(inherited[:6], 0)
    np.testing.assert_array_equal(arr[len(indices) : len(indices) + 3], 0)
    back = periodic_source_amplitudes(
        K, added, nearby, inherited[4:], arr[len(indices) + 3 : old_count], arr[old_count:], 1, 2
    )
    np.testing.assert_array_equal(back[0], 0)
    np.testing.assert_allclose(back[1:], coeff, atol=5e-13)


def test_freeing_the_broad_companion_preserves_all_field_and_drive_terms(
    evidence_packet, tmp_path
):
    """Compare tied and free currents with independent vector fields."""
    from apex_current_split import attribution, joint_check, solve

    put = evidence_packet
    unit = 3.5
    sol, sh = put("switch-units", {}, geometry_sha256="trace", voltage_unit=unit)
    c, _ = put(
        "coordinates",
        dict(replaced=np.array([], dtype=int), change=np.zeros((3, 0))),
        geometry_sha256="trace",
    )
    put("bisected-apex-switch-20261125", {}, difference_work={"coordinates": str(c)})
    rng = np.random.default_rng(640)
    P, T = [field.T @ field for field in rng.normal(size=(2, 7, 5))]
    perimeter = rng.normal(size=(2, 2, 5))
    force = rng.normal(size=(5, 2))
    force[3:] = 0  # The two closed FACs do not touch the upper boundary.
    drives = np.eye(2)
    paths = [3, 7]
    parent = rng.normal(size=(5, 2))
    parent[-1] = 0  # Three original currents and one retained FAC.
    w = np.array([[0.5], [-0.75], [1.25]])
    new = np.column_stack((np.eye(5)[:, -1], np.pad(w[:, 0], (0, 2))))
    H = P + T
    previous = np.linalg.solve(parent.T @ H @ parent, -parent.T @ force)
    old = parent @ previous
    step, kh = put(
        "parent",
        dict(
            drives=drives,
            paths=paths,
            upper_work=parent.T @ force,
            poloidal_work=parent.T @ P @ parent,
            toroidal_work=parent.T @ T @ parent,
            old_toroidal_action=(T @ parent)[:3],
            span_coefficients=previous[None],
            old_physical_currents=old[None, :3],
            basis_poloidal_V=unit * perimeter[0] @ parent,
            basis_toroidal_V=unit * perimeter[1] @ parent,
        ),
        rule=[5, 8],
        radial_sha256="shells",
        preparation_sha256="base",
        solution_sha256=sh,
    )
    eq, _ = put(
        "individual",
        dict(
            current_coordinates=parent[:4],
            poloidal_current_action=(P @ parent)[:4],
            applied=force[:4],
        ),
        step_sha256=kh,
        candidate_sha256="green nodes",
    )
    raw = np.column_stack((parent, new[:, 0]))
    raw_x = np.linalg.solve(raw.T @ H @ raw, -raw.T @ force)
    rs, raw_key = put(
        "raw-free",
        dict(
            poloidal_cross_work=parent.T @ P @ new[:, :1],
            toroidal_cross_work=parent.T @ T @ new[:, :1],
            span_coefficients=raw_x[None],
            fine_coefficients=np.stack((old[3:], (raw @ raw_x)[3:])),
            old_physical_currents=np.stack((old[:3], (raw @ raw_x)[:3])),
            drives=drives,
            poloidal_work=raw.T @ P @ raw,
            toroidal_work=raw.T @ T @ raw,
            upper_work=raw.T @ force,
            old_toroidal_action=(T @ raw)[:3],
        ),
        step_sha256=kh,
        sources_sha256="raw source",
    )
    sources, wh = put(
        "physical-pair",
        dict(equation_direction=w, physical_direction=w, drives=drives),
        geometry_sha256="trace",
        candidate_sha256="green nodes",
        step_sha256=kh,
        solution_sha256=sh,
        pairs_sha256="raw source",
    )
    green, _ = put(
        "poloidal",
        dict(
            source_work=(new.T @ P @ new)[None],
            volume_work=(new.T @ P @ new)[None],
            perimeter_work=perimeter[0] @ new,
            paths=paths,
        ),
        directions_sha256=wh,
        candidate_sha256="green nodes",
        solution_sha256=sh,
    )
    shells = [
        put(
            f"shell-{i}",
            dict(
                indices=[i],
                work=weight * new.T @ T @ new,
                volume_work=weight * new.T @ T @ new,
                perimeter_work=weight * perimeter[1] @ new,
            ),
            sources_sha256=wh,
            radial_sha256="shells",
            total_shells=2,
            rule=[5, 8],
        )[0]
        for i, weight in enumerate((0.3, 0.7))
    ]
    out = [tmp_path / "balanced", tmp_path / "joint"]
    solve(*out, sol, step, eq, rs, sources, green, shells)
    raw_test, _ = put(
        "raw-individual-fields",
        dict(
            current_equation_residual=(force + H @ raw @ raw_x)[None],
            poloidal_current_action=P @ raw,
            applied=force,
        ),
        step_sha256=raw_key,
    )
    check_joint = tmp_path / "independent-joint-check"
    joint_check(check_joint, rs, raw_test, sources, *(d.with_suffix(".npz") for d in out))
    with np.load(check_joint.with_suffix(".npz")) as a:
        for key in (
            "joint_rate_difference",
            "toroidal_mutual_difference",
            "poloidal_mutual_difference",
            "independent_equation_replay",
        ):
            np.testing.assert_allclose(a[key], 0, atol=5e-14)
        np.testing.assert_allclose(a["released_companion_work"], a["full_rate_change_work"])
        r = a["separate_residual"]
        np.testing.assert_allclose([r[0, 0], r[1, 2], r[2, 1], r[2, 2]], 0, atol=2e-14)
    d = np.array([1.3, -0.6])
    observer, _ = put(
        "independent-circuits",
        dict(
            old_source_V=unit * perimeter[:, :, :3].swapaxes(0, 1),
            fine_source_V=unit * perimeter[:, :, 3:].swapaxes(0, 1),
            drives=drives,
            fixed_drive=d,
            cases=[[3, 2, 5], [7, 2, 5]],
        ),
        sources_sha256="raw source",
    )
    check = tmp_path / "where-the-voltage-came-from"
    attribution(
        check, rs, observer, sources, green, split_states=[p.with_suffix(".npz") for p in out]
    )
    with np.load(check.with_suffix(".npz")) as data:
        vectors = [v[:, None] * raw_x[-1] for v in (new[:, 0], new[:, 1], new[:, 0] - new[:, 1])]
        for i, vi in enumerate(vectors):
            np.testing.assert_allclose(data["fixed_drive_V"][i], unit * perimeter.sum(0) @ vi @ d)
            for j, vj in enumerate(vectors):
                np.testing.assert_allclose(data["poloidal_work"][i, j], vi.T @ P @ vj)
        delta = data["change_by_source_V"].sum(axis=1)
        for change, basis in zip(
            delta,
            (
                raw,
                np.column_stack((parent, new[:, 0] - new[:, 1])),
                np.column_stack((parent, new)),
            ),
            strict=True,
        ):
            actual = basis @ np.linalg.solve(basis.T @ H @ basis, -basis.T @ force)
            expected = unit * (perimeter @ (actual - old)).swapaxes(0, 1)
            np.testing.assert_allclose(change, expected, atol=5e-14)
        np.testing.assert_array_equal(data["change_by_source_V"][1, 2], 0)
    for dst, basis in zip(
        out,
        (np.column_stack((parent, new[:, 0] - new[:, 1])), np.column_stack((parent, new))),
        strict=True,
    ):
        expected = basis @ np.linalg.solve(basis.T @ H @ basis, -basis.T @ force)
        with np.load(dst.with_suffix(".npz")) as a:
            rate = np.vstack((a["old_physical_currents"][-1], a["fine_coefficients"][-1]))
            np.testing.assert_allclose(rate, expected, atol=1e-14)
            np.testing.assert_allclose(a["current_coordinates"] @ a["span_coefficients"][0], old)
            np.testing.assert_allclose(a["magnetic_work"][-1], expected.T @ H @ expected)
            np.testing.assert_allclose(a["native_poloidal_V"][-1], unit * perimeter[0] @ expected)
            np.testing.assert_allclose(a["native_toroidal_V"][-1], unit * perimeter[1] @ expected)
            np.testing.assert_allclose(a["companion_upper_work"], new[:, 1:].T @ force)
            np.testing.assert_allclose(a["raw_amplitude_replay"], 0, atol=2e-15)
            np.testing.assert_allclose(a["projected_equations"][-1], 0, atol=2e-14)


def test_free_raw_current_can_hide_opposite_broad_and_fine_work(evidence_packet, tmp_path):
    """A stationary Galerkin rate can omit two opposite test works."""
    from apex_current_split import work_balance

    put = evidence_packet
    H = np.array([[2, 0.2, 0.8], [0.2, 1.5, -0.3], [0.8, -0.3, 1]])
    force = np.array([[1.0], [-0.2], [0]])
    basis = np.eye(3)[:, [0, 2]]
    G = basis.T @ H @ basis
    X = np.stack((np.array([[-0.5], [0.0]]), np.linalg.solve(G, -basis.T @ force)))
    y = basis @ X
    residual = force + H @ y
    step, sh = put(
        "tied",
        dict(
            fine_coefficients=y[:, 2:],
            span_coefficients=X,
            poloidal_work=0.4 * G,
            toroidal_work=0.6 * G,
        ),
        step_sha256="parent",
        sources_sha256="shapes",
    )
    eq, _ = put("all-current-tests", dict(current_equation_residual=residual), step_sha256=sh)
    companion, _ = put(
        "companion",
        dict(equation_direction=[[0.0], [1.0]]),
        step_sha256="parent",
        pairs_sha256="shapes",
    )
    circuit, _ = put("drive", dict(fixed_drive=[1.0]), step_sha256=sh)
    result = tmp_path / "unpaired-works"
    work_balance(result, step, eq, companion, circuit)
    with np.load(result.with_suffix(".npz")) as a:
        raw, broad, fine = a["signed_work_fraction"][-1]
        delta = y[1] - y[0]
        np.testing.assert_allclose(a["magnetic_change"], delta.T @ H @ delta)
        np.testing.assert_allclose(raw, 0, atol=1e-14)
        assert abs(broad) > 0.1
        np.testing.assert_allclose(broad, -fine)
        np.testing.assert_allclose(a["signed_work_fraction"][0, 0], -1)
        np.testing.assert_allclose(
            a["span_signed_work_fraction_range"][:, :, 0], a["signed_work_fraction"], atol=1e-14
        )


def test_fine_work_selects_the_residual_outside_coarse_currents(evidence_packet, tmp_path):
    """The lifted zero-net FACs recover a known quotient field."""
    from apex_height_work import height_profiles, lift_apex_pairs
    from closed_fac_coverage import panel_rule
    from experiments.igrf.closed_tube_currents import (
        longitude_transport,
        spline_meridional_transport,
    )
    from footprint_current_work import current_family_spectrum
    from green_apex_refinement import residual_sources
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    coarse = np.array([INNER, 1.08, 1.20, 1.27, 1.39, OUTER])
    fine, added, _, pairs = height_profiles(coarse)
    rng = np.random.default_rng(521)
    nd, phases, unit = 2, 5, 13.0
    old = rng.normal(size=(len(added), phases, 1))
    geo = dict(geometry_sha256="field lines")
    common = dict(apex_edges=fine, drives=np.eye(nd))
    sol, sh = evidence_packet("units", {}, voltage_unit=unit)
    parent, ph = evidence_packet(
        "parent",
        dict(**common, contrast_currents=old, fine_currents=lift_apex_pairs(coarse, old)),
        solution_sha256=sh,
        candidate_sha256="Green nodes",
        **geo,
    )
    work, wh = evidence_packet(
        "work",
        dict(**common, after=np.zeros((nd, len(added) * phases))),
        step_sha256="same rates",
        provenance={str(parent): ph},
        **geo,
    )
    u, du = panel_rule(fine, 8)
    B = spline_meridional_transport(u, 0, coarse, 0)[1]
    w = longitude_transport(u, 0, 1)[1][:, :1]
    test_density = np.column_stack((w, B, pairs(u)))
    h = rng.normal(size=(test_density.shape[1], phases, 2 * nd))
    h[0, 0] = 0  # The longitude mean must not inject net current.
    spec, _ = evidence_packet(
        "spectrum",
        dict(**common, riesz=h),
        provenance={str(work): wh},
        step_sha256="same rates",
        **geo,
    )
    dest = tmp_path / "selection.npz"
    residual_sources(dest, parent, work, fine_work=(spec, sol))
    with np.load(dest) as a:
        np.testing.assert_array_equal(a["contrast_currents"][..., :1], old)
        np.testing.assert_allclose(a["net_meridional_current"], 0, atol=3e-14)
        fac = a["fine_currents"][..., 1:]
    physical = spline_meridional_transport(u, 0, fine, 0)[1]
    error = np.einsum("qr,rmi->qmi", test_density, h[..., nd:]) + unit * np.einsum(
        "qr,rmi->qmi", physical, fac
    )
    # Coarse work can remain; no part orthogonal to it can remain.
    for m in range(phases):
        basis = B if m == 0 else np.column_stack((w, B))
        Q = np.linalg.qr(np.sqrt(du[:, None]) * basis, mode="reduced")[0]
        remainder = np.sqrt(du[:, None]) * error[:, m]
        np.testing.assert_allclose(remainder - Q @ (Q.T @ remainder), 0, atol=2e-12)

    # Releasing height alone must not silently release higher
    # longitude orders from a wider independent measurement.
    step, parent_id = evidence_packet("switch", {}, sources_sha256=ph, solution_sha256=sh, **geo)
    high = np.concatenate((h, rng.normal(size=(len(h), 2, 2 * nd))), axis=1)
    angle = np.r_[2 * np.pi, np.full(high.shape[1] - 1, np.pi)]
    W = np.einsum("ui,u,uj,jmf,m->imf", test_density, du, test_density, high, angle)
    G, y = current_family_spectrum(test_density, du, W, len(B.T) + 1)
    whole, _ = evidence_packet(
        "closed-work",
        dict(
            apex_edges=coarse,
            drives=np.eye(nd),
            gram_by_order=G,
            work_density=y,
            poloidal_work_V=0.75 * W,
            toroidal_work_V=0.25 * W,
        ),
        step_sha256=parent_id,
        solution_sha256=sh,
        **geo,
    )
    residual_sources(tmp_path / "height", parent, whole, closed_parent=(step, sol))
    with np.load(tmp_path / "height.npz") as a:
        np.testing.assert_allclose(a["fine_currents"][..., 1:], fac, atol=2e-12)
        np.testing.assert_allclose(
            a["represented_fine_work_gram"][-1], G[1, :3, -nd:, -nd:].sum(0)
        )
        # Source work is from the fields, not inferred from that norm.
        part = W[-len(added) :, :phases, -nd:]
        expected = np.einsum("imf,imd->fd", a["contrast_currents"][..., 1:], part)
        np.testing.assert_allclose(a["work_on_parent_V"].sum(0), expected)


def test_compact_pair_work_reuses_weighted_field_on_physical_nodes(evidence_packet):
    """Use the original source nodes once, with signed mutual work."""
    from compact_current_complement import projected_pair_work

    rng = np.random.default_rng(248)
    r = np.array([1.03, 1.19, 1.27])
    J = rng.normal(size=(3, 8, 2))
    W = rng.normal(size=(3, 8, 4)) * np.array([0.02, 0.3, 0.05])[:, None, None]
    ids = [5, 7]
    field, _ = evidence_packet(
        "field",
        dict(source_dual=W, source_radii=r),
        geometry_sha256="lines",
        candidate_sha256="nodes",
    )
    parts = [
        evidence_packet(
            name,
            dict(current_df=J[nodes], nodes=nodes, radii=r[nodes], current_indices=ids),
            grid_sha256="nodes",
            geometry_sha256="lines",
        )[0]
        for name, nodes in (("outer", [2]), ("inner", [0, 1]))
    ]
    work, _ = projected_pair_work(field, parts, ids, {})
    np.testing.assert_allclose(work, J.reshape(-1, 2).T @ W.reshape(-1, 4), atol=1e-14)
    with pytest.raises(AssertionError):
        projected_pair_work(field, [parts[0], parts[0]], ids, {})


def test_fac_load_survey_predicts_energy_in_field_coordinates(form):
    """Check residual coverage and magnetic relief on sampled fields."""
    from current_krylov import fac_response_coverage
    from scipy.linalg import eigvalsh

    rng = np.random.default_rng(249)
    old, facs, added, drives = 7, 4, 2, 2
    B = rng.normal(size=(31, old + facs + added))
    old_fields, current, new = np.split(B, [old, old + facs], axis=1)
    old_ref = current - old_fields @ np.linalg.lstsq(old_fields, current, rcond=None)[0]
    free = np.column_stack((old_fields, new))
    new_ref = current - free @ np.linalg.lstsq(free, current, rcond=None)[0]
    y = rng.normal(size=(facs, drives))
    defects = rng.normal(size=(18, drives + facs))
    fac = np.pad(np.eye(facs), ((0, 0), (old, 0)))
    H = B.T @ B
    got = fac_response_coverage(H[:-added, :-added], H, fac, y, defects.T @ defects)
    dB = old_ref - new_ref
    S = old_ref.T @ old_ref
    np.testing.assert_allclose(
        got["physical_relief_eigenvalues"], eigvalsh(dB.T @ dB, S), atol=2e-14
    )
    np.testing.assert_allclose(got["physical_work_replay"], 0, atol=3e-14)
    driven = defects[:, :drives] + defects[:, drives:] @ y
    remaining = (
        defects[:, drives:] - driven @ np.linalg.lstsq(driven, defects[:, drives:], rcond=None)[0]
    )
    np.testing.assert_allclose(
        got["outside_driven_eigenvalues"], eigvalsh(remaining.T @ remaining, S)
    )


def test_longitude_survey_replays_a_manufactured_smooth_field(evidence_packet, tmp_path):
    """Integrate the physical lobes independently on a known field."""
    from apex_height_work import height_profiles
    from closed_fac_coverage import panel_rule
    from closed_ribbon_survey import smooth_projection
    from experiments.igrf.closed_tube_currents import (
        longitude_transport,
        spline_meridional_transport,
    )
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, _density
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    coarse = np.linspace(INNER, OUTER, 8)
    fine, _, _, contrasts = height_profiles(coarse)
    u, _ = panel_rule(fine, 12)
    radial = np.column_stack(
        (
            longitude_transport(u, 0, 1)[1][:, 0],
            spline_meridional_transport(u, 0, coarse, 0)[1],
            contrasts(u),
        )
    )
    riesz = np.zeros((radial.shape[1], 5, 4))
    # Two zero-integral coarse splines have unchanged work under the
    # constrained radial projection. Their phases and signs differ.
    riesz[2, 1] = [1.3, -0.4, 0.8, 2.0]
    riesz[3, 4] = [-0.8, 1.1, 0.3, -1.2]
    bundles = [ClosedRibbonBundle(1.24, v, 0.15, 0.04, 0.035) for v in (0.0, 1.1, 6.27)]
    ends = [
        [[b.apex, b.longitude + sign * b.span / 2, b.du, b.dv] for sign in (-1, 1)]
        for b in bundles
    ]
    common = dict(geometry_sha256="same geometry")
    sol, sh = evidence_packet("solution", {}, apex_edges=coarse.tolist(), **common)
    ring, _ = evidence_packet(
        "ring",
        dict(endpoints=ends, apex_longitude_rad=[b.longitude for b in bundles]),
        solution_sha256=sh,
        **common,
    )
    spec, _ = evidence_packet(
        "tests",
        dict(riesz=riesz, apex_edges=fine, fixed_drive=[1, 0], physical_drive_factor=np.eye(2)),
        step_sha256="free rates",
        **common,
    )
    smooth_projection(tmp_path / "projected", ring, sol, spec)
    direct = []
    for b in bundles:
        u, du = panel_rule(np.unique(np.r_[fine, b.apex - b.du, b.apex + b.du]), 24)
        U = spline_meridional_transport(u, 0, coarse, 0)[1]
        radial_moments = (du * _density((u - b.apex) / b.du) / b.du) @ U[:, 1:3]
        _, (v, dv, _) = b.longitude_rule(32)
        modes = radial_moments * [dv @ np.cos(v), dv @ np.sin(2 * v)]
        direct.append((modes[0] * riesz[2, 1] + modes[1] * riesz[3, 4]).reshape(2, 2))
    with np.load(tmp_path / "projected.npz") as measured:
        np.testing.assert_allclose(measured["projected_V"], direct, atol=5e-13)
        # Both manufactured profiles belong to the coarse family.
        np.testing.assert_allclose(measured["projected_by_space_V"][:, 0], direct, atol=5e-13)
        np.testing.assert_allclose(measured["projected_by_space_V"][:, 1], 0, atol=5e-13)


def test_nested_fac_observer_reuses_only_measured_circuits(evidence_packet, tmp_path):
    """Compare two successive FAC extensions with direct integrals."""
    from apex_perimeter_check import extend_pair_observer
    from green_apex_refinement import added_fac_columns

    rng = np.random.default_rng(2151)
    density = rng.normal(size=(8, 5))
    density -= density.mean(axis=0)
    pairs = rng.normal(size=(5, 3, 12))
    physical = np.einsum("qi,imj->qmj", density, pairs)
    circuit = rng.normal(size=(2, 2, 8, 3))
    direct = np.einsum("pcqm,qmj->pcj", circuit, physical)
    reciprocal = np.einsum("pcqm,qi->pcim", circuit, density).reshape(2, 2, -1)
    meta = dict(geometry_sha256="traced", solution_sha256="boundary", candidate_sha256="rates")
    obs_meta = dict(
        components=["poloidal", "toroidal"], columns=["path", "p", "t"], support_order=14
    )
    sources = {}
    for n in (6, 9, 12):
        data = dict(
            apex_edges=[1, 1.5, 2],
            contrast_currents=pairs[..., :n],
            fine_currents=physical[..., :n],
        )
        parent = (
            dict(retained_FACs_sha256=sources[n - 3][1], retained_FAC_count=n - 3) if n > 6 else {}
        )
        sources[n] = evidence_packet(f"sources-{n}", data, **meta, **parent)
    obs, key = evidence_packet(
        "observer-six",
        dict(
            cases=[[7, 8, 8], [5, 8, 8], [5, 8, 16]],
            old_source_V=np.arange(12).reshape(3, 2, 2),
            fine_source_V=np.concatenate((direct[..., :6], direct[-1:, ..., :6] + 10)),
            drives=[[1.0]],
            fixed_drive=[1.0],
            frozen_check_drive=[-1.0],
        ),
        sources_sha256=sources[6][1],
        **meta,
        **obs_meta,
    )
    first_observer = obs
    for n in (6, 9):
        rows, _ = evidence_packet(
            f"physical-rows-{n}",
            dict(paths=[7, 5], contrast_V=reciprocal),
            observer_sha256=key,
            sources_sha256=sources[n][1],
            degree=8,
            **meta,
            **obs_meta,
        )
        out = tmp_path / f"observer-{n + 3}"
        extend_pair_observer(out, sources[n][0], sources[n + 3][0], obs, rows)
        obs = out.with_suffix(".npz")
        key = json.loads(out.with_suffix(".json").read_text())["sha256"]
        with np.load(obs) as a:
            np.testing.assert_array_equal(a["cases"], [[7, 8, 8], [5, 8, 8]])
            np.testing.assert_array_equal(a["old_source_V"], np.arange(8).reshape(2, 2, 2))
            np.testing.assert_allclose(a["fine_source_V"], direct[..., : n + 3], atol=3e-14)
        if n == 6:
            first_rows = rows
    combined = tmp_path / "direct-six-to-twelve.npz"
    extend_pair_observer(combined, sources[6][0], sources[12][0], first_observer, first_rows)
    with np.load(obs) as successive, np.load(combined) as once:
        for key in successive:
            np.testing.assert_allclose(once[key], successive[key], atol=3e-14)
    with np.load(sources[9][0]) as old, np.load(sources[12][0]) as new:
        om, nm = (
            json.loads(path.with_suffix(".json").read_text())
            for path in (sources[9][0], sources[12][0])
        )
        with pytest.raises(ValueError, match="retain every previous current"):
            added_fac_columns(old, om, new, dict(nm, retained_FAC_count=6))
        with pytest.raises(AssertionError):
            added_fac_columns(old, om, dict(new, fine_currents=-new["fine_currents"]), nm)


def test_fine_fac_test_coverage_does_not_double_count_a_retained_source(evidence_packet, tmp_path):
    """Distinguish a duplicate current from an independent phase."""
    from apex_height_work import height_profiles
    from experiments.igrf.closed_tube_currents import (
        apex_cell_edges,
        longitude_transport,
        spline_meridional_transport,
    )
    from footprint_current_work import current_family_spectrum, panel_rule, selected_current_work

    coarse = apex_cell_edges(8)
    fine, added, _, contrasts = height_profiles(coarse)
    u, du = panel_rule(fine, 8)
    B = spline_meridional_transport(u, 0, coarse, 0)[1]
    radial = np.column_stack((longitude_transport(u, 0, 1)[1][:, 0], B, contrasts(u)))
    rng = np.random.default_rng(4379)
    A = np.zeros((len(added), 3, 3))
    A[:, 0, 0] = rng.normal(size=len(added))
    A[:, :, 1] = -2 * A[:, :, 0]  # same density, not a second physical test
    A[:, 1, 2] = rng.normal(size=len(added))
    fields = rng.normal(size=(radial.shape[1], 3, 2))
    fields[0, 0] = 0  # no uniform charge injection
    fields[-len(added) :] = A[..., [0, 2]]
    work = np.einsum("ui,u,uj,jmk,m->imk", radial, du, radial, fields, [2 * np.pi, np.pi, np.pi])
    gram, riesz = current_family_spectrum(radial, du, work, 1 + B.shape[1])
    common = dict(drives=np.eye(2), apex_edges=fine)
    s, _ = evidence_packet(
        "independent",
        dict(**common, gram_by_order=gram, riesz=riesz, fixed_drive=[1, 1]),
        step_sha256="actual",
        geometry_sha256="same-lines",
    )
    y, _ = evidence_packet(
        "directions",
        dict(**common, contrast_currents=A),
        step_sha256="actual",
        geometry_sha256="same-lines",
        retained_FAC_count=2,
    )
    selected_current_work(tmp_path / "resolved", s, y)
    with np.load(tmp_path / "resolved.npz") as a:
        old, new = a["represented_fine_gram"]
        full = a["full_fine_gram"]
        assert full[0, 0] > 0 and full[1, 1] > 0
        np.testing.assert_allclose(old, np.diag([full[0, 0], 0]), atol=1e-12)
        np.testing.assert_allclose(new, full, atol=1e-12)


def test_source_quadrature_compares_the_difference_field_not_large_energies(
    evidence_packet, tmp_path
):
    """Resolve a small signed change and keep its mutual work."""
    from green_apex_fields import compare_source_rules
    from green_switch_iteration import _green_work

    rng = np.random.default_rng(20261127)
    edges, degrees = np.array([1.0, 1.3, 2.0]), np.array([1, 2])
    nodes = np.polynomial.legendre.leggauss(3)[0]
    radii = (edges[1:, None] - np.diff(edges)[:, None] * ((1 + nodes) / 2) ** 2).ravel()
    rates, rk = evidence_packet(
        "common-green-rule",
        dict(source_radii=radii, offsets=[0, 3, 6], degree=degrees, radial_edges=edges),
    )
    J = rng.integers(-9, 10, size=(6, 2, 3)).astype(float)
    shift = np.ldexp(rng.integers(-3, 4, size=(3, 3)).astype(float), -27)
    new = J + J @ shift
    paths = []
    for n, currents in enumerate((J, new)):
        energy, volume, dual = _green_work(edges, degrees, np.split(currents, 2))
        path, _ = evidence_packet(
            f"rule-{n}",
            dict(
                source_radii=radii,
                current_df=currents,
                source_dual=dual,
                source_work=energy,
                volume_work=volume,
            ),
            component="poloidal",
            source_quadrature=[6 + 2 * n, 40],
            candidate_sha256=rk,
            directions_sha256="same-currents",
            geometry_sha256="same-lines",
            solution_sha256="same-BC",
        )
        paths.append(path)
    compare_source_rules(tmp_path / "difference", rates, *paths)
    with np.load(tmp_path / "difference.npz") as work:
        initial = work["first_volume_work"]
        for key in ("difference_work", "difference_volume_work"):
            np.testing.assert_allclose(work[key], shift.T @ initial @ shift, rtol=3e-13)
        np.testing.assert_allclose(work["difference_on_first"], shift.T @ initial, rtol=3e-13)
        assert (
            np.linalg.norm(work["work_identity_defect"]) / np.linalg.norm(work["first_work"])
            < 1e-14
        )


def test_reusing_fac_spectra_preserves_signed_green_cross_work(
    evidence_packet, tmp_path, monkeypatch
):
    """Resample only the new FAC; check all signed mutual energies."""
    import green_apex_fields as green
    from kompe import SHBasis

    packet = evidence_packet
    meta = dict(geometry_sha256="traced")
    s, sk = packet(
        "state", dict(old_indices=[1], paths=[0, 3, 7]), baseline_sha256="starting", **meta
    )
    packet(
        "bisected-apex-poloidal-traces-20261126",
        dict(paths=[0, 3, 7], endpoints=np.zeros((3, 2, 4))),
        solution_sha256="starting",
        **meta,
    )
    sh = SHBasis(2, 2, legendre_method="scipy")
    edges = np.array([1.0, 1.3, 1.7])
    xi = np.polynomial.legendre.leggauss(3)[0]
    radii = (edges[1:, None] - np.diff(edges)[:, None] * ((1 + xi) / 2) ** 2).ravel()
    rates, rk = packet(
        "rates",
        dict(
            drives=[1],
            source_radii=radii,
            radial_edges=edges,
            offsets=[0, 3, 6],
            degree=sh.n,
            order=sh.m,
        ),
        solution_sha256=sk,
        radial_sha256="green-nodes",
        **meta,
    )
    amplitudes = np.array([1.0, -2.0, 0.75])[None, None, :]

    def sources(n):
        return dict(fine_currents=amplitudes[..., :n], apex_edges=edges, drives=[1])

    meta.update(solution_sha256=sk, candidate_sha256=rk)
    old, ok = packet("two", sources(2), **meta)
    new, _ = packet("three", sources(3), retained_FACs_sha256=ok, retained_FAC_count=2, **meta)
    sampled = []

    def spectrum(geo, sh, r, edges, currents, order, nv):
        sampled.append(currents.shape[-1])
        return None, (1 + r * sh.n[:, None]) * currents[0, 0]

    monkeypatch.setattr(green, "physical_current_sources", lambda *_: (None, None, None, "traced"))
    monkeypatch.setattr(green, "closed_apex_spectrum", spectrum)
    monkeypatch.setattr(
        green, "green_perimeter_work", lambda *args: np.concatenate(args[-1]).sum((0, 1))
    )
    prev = tmp_path / "old-field"
    green.fields(prev, s, rates, old, None, 1)
    with pytest.raises(ValueError, match="same source quadrature"):
        green.fields(
            tmp_path / "mixed",
            s,
            rates,
            new,
            None,
            1,
            retained_poloidal=(old, prev.with_suffix(".npz")),
            source_rule=(14, 512),
        )
    sampled.clear()
    green.fields(
        tmp_path / "expanded",
        s,
        rates,
        new,
        None,
        1,
        retained_poloidal=(old, prev.with_suffix(".npz")),
    )
    assert sampled == [1] * len(radii)
    with (
        np.load(tmp_path / "expanded.npz") as field,
        np.load(prev.with_suffix(".npz")) as original,
    ):
        np.testing.assert_array_equal(field["current_df"][..., :2], original["current_df"])
        direct = (1 + radii[:, None, None] * sh.n[None, :, None]) * amplitudes
        np.testing.assert_allclose(field["current_df"], direct)
        expected = original["volume_work"][:, 0, 0, None, None] * np.outer(amplitudes, amplitudes)
        assert np.all(expected[:, 1, 2] < 0)
        for key in ("source_work", "volume_work"):
            np.testing.assert_allclose(field[key], expected, rtol=5e-13)

    # A radial checkpoint holds physical sources, never a local share
    # of the nonlocal magnetic energy. Joining them recovers the
    # whole source, with both positive and negative FACs.
    chunks = []
    for first in (0, 1):
        out = tmp_path / f"sources-{first}"
        green.fields(out, s, rates, new, None, 1, source_intervals=(first, first + 1))
        with np.load(out.with_suffix(".npz")) as part:
            np.testing.assert_array_equal(part["radii"], radii[3 * first : 3 * first + 3])
            chunks.append(part["direction_df"])
            assert "source_work" not in part
    np.testing.assert_allclose(np.concatenate(chunks), direct)

    # Raising the field degree is not source refinement. Every old
    # signed mutual term must reappear; only the added degrees are new.
    green.fields(tmp_path / "energy", s, rates, new, None, 1, energy_degree=4)
    with np.load(tmp_path / "energy.npz") as high:
        np.testing.assert_allclose(high["source_work"][:2], expected, rtol=5e-13)
        np.testing.assert_allclose(high["volume_work"], high["source_work"], rtol=5e-13)
        assert np.all(high["source_work"][2:, 1, 2] < 0)
        assert "current_df" not in high


def test_blocked_green_work_includes_all_radii_and_retained_fields(evidence_packet, tmp_path):
    """Blocking retains work between currents at different radii."""
    from green_apex_fields import green_work_in_place, sector_green_work
    from green_switch_iteration import _green_work

    put = evidence_packet
    edges, offsets = np.array([1.0, 1.3, 1.8]), np.array([0, 3, 8])
    degree = np.array([2, 1, 3, 2, 1, 2])
    r = np.concatenate(
        [
            hi - (hi - lo) * ((1 + np.polynomial.legendre.leggauss(q)[0]) / 2) ** 2
            for lo, hi, q in zip(edges[:-1], edges[1:], np.diff(offsets), strict=True)
        ]
    )
    J = np.random.default_rng(1737).normal(size=(len(r), len(degree), 5))
    # Physically distant sources still have signed mutual work.
    J[:3, :, 1] = 0
    J[3:, :, 2] = 0
    P, V, D = _green_work(edges, degree, np.split(J, offsets[1:-1]))
    assert abs(P[:, 1, 2].sum()) > 1e-5
    buf = J.copy()
    split, field = green_work_in_place(edges, degree, offsets, buf, modes_per_block=1)
    np.testing.assert_allclose(split, P, atol=1e-14)
    np.testing.assert_allclose(field, V, atol=1e-14)
    np.testing.assert_allclose(buf, D, atol=1e-14)

    grid, gh = put(
        "grid",
        dict(source_radii=r, degree=degree, radial_edges=edges, offsets=offsets),
        radial_sha256="nodes",
    )
    C, W = np.eye(5)[:, :2], np.eye(5)[:, 2:]
    step, kh = put("step", dict(current_coordinates=C), geometry_sha256="lines")
    base, _ = put(
        "base",
        dict(current_coordinates=C[:, :1], poloidal_current_action=P.sum(0)[:, :1]),
        candidate_sha256=gh,
    )
    old, oh = put("retained", dict(equation_direction=C[:, 1:]))
    new, nh = put("new", dict(equation_direction=W), step_sha256=kh, candidate_sha256=gh)
    for name, sha, data in (("old", oh, J[..., 1:2]), ("new", nh, J[..., 2:])):
        (tmp_path / name).mkdir()
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            put(
                f"{name}/p{i}",
                dict(radii=r[lo:hi], direction_df=data[lo:hi]),
                direction_sha256=sha,
                radial_sha256="nodes",
                candidate_sha256=gh,
                source_quadrature=[8, 32],
            )
    sector_green_work(
        tmp_path / "compact",
        step,
        new,
        tmp_path / "new",
        [base, grid, old, tmp_path / "old"],
        source_rule=(8, 32),
    )
    with np.load(tmp_path / "compact.npz") as work:
        np.testing.assert_allclose(work["source_work"], P[:, 2:, 2:])
        np.testing.assert_allclose(work["volume_work"], V[:, 2:, 2:])
        np.testing.assert_allclose(work["parent_work"], P.sum(0)[2:, :2])


def test_sector_source_refinement_keeps_observers_and_parent_rates_fixed(
    evidence_packet, tmp_path, monkeypatch
):
    """Only the sampled sources change, not either physical test."""
    import green_apex_fields as green
    from kompe import SHBasis

    put = evidence_packet
    sh = SHBasis(2, 2, legendre_method="scipy")
    rng = np.random.default_rng(817)
    r, nd, n = np.array([1.12, 1.41]), 2, 3
    J = rng.normal(size=(len(r), len(sh.n), n))
    delta = rng.normal(size=J.shape) * 0.01
    old = rng.normal(size=(*J.shape[:2], 2 * nd))
    D = rng.normal(size=(*J.shape[:2], 4))

    def contract(A, B):
        return A.reshape(-1, A.shape[-1]).T @ B.reshape(-1, B.shape[-1])

    parent = contract(J, old[..., nd:])
    W = np.eye(n)
    drives = np.eye(nd)
    step, kh = put("parent", dict(span_coefficients=[np.eye(nd)], drives=drives))
    source, shash = put(
        "directions",
        dict(equation_direction=W, fine_currents=W[None], drives=drives, apex_edges=[1.0, 2.0]),
        step_sha256=kh,
        voltage_unit=1.0,
    )
    eq, _ = put(
        "eq",
        dict(poloidal_rate_work=parent, toroidal_rate_work=-parent, drives=drives),
        step_sha256=kh,
    )
    p, _ = put(
        "green",
        dict(source_radii=r, parent_work=parent),
        parent_sha256=kh,
        directions_sha256=shash,
        candidate_sha256="grid",
        radial_sha256="nodes",
        geometry_sha256="traced",
        source_quadrature=[4, 16],
    )
    f, _ = put(
        "physical",
        dict(source_dual=old, degree=sh.n, order=sh.m, source_radii=r),
        step_sha256=kh,
        candidate_sha256="grid",
        geometry_sha256="traced",
        states=["previous", "new"],
    )
    obs, _ = put(
        "test",
        dict(source_dual=D),
        grid_sha256="grid",
        geometry_sha256="traced",
        footprints_sha256="loops",
    )
    samples = tmp_path / "stored"
    samples.mkdir()
    for i in range(len(r)):
        put(
            f"stored/p{i}",
            dict(radii=r[i : i + 1], direction_df=J[i : i + 1]),
            direction_sha256=shash,
            radial_sha256="nodes",
            candidate_sha256="grid",
            source_quadrature=[4, 16],
        )
    monkeypatch.setattr(green, "physical_current_sources", lambda *_: (None, None, None, "traced"))

    def spectrum(geo, basis, radius, edges, A, order, nv):
        assert (order, nv) == (8, 32)
        i = np.flatnonzero(r == radius).item()
        return None, J[i] + delta[i]

    monkeypatch.setattr(green, "closed_apex_spectrum", spectrum)
    green.sector_source_check(
        tmp_path / "measured", step, eq, source, p, samples, f, obs, source_rule=(8, 32)
    )
    with np.load(tmp_path / "measured.npz") as a:
        for key in ("assembled_parent_work", "parent_equation_work", "physical_parent_work"):
            np.testing.assert_allclose(a[key], parent)
        np.testing.assert_allclose(a["parent_work_change"], contract(delta, old[..., nd:]))
        np.testing.assert_allclose(a["circuit_work"], contract(D, J))
        np.testing.assert_allclose(a["circuit_work_change"], contract(D, delta))


def test_fine_fac_field_refinement_changes_signed_self_and_mutual_work(evidence_packet, tmp_path):
    """Refine P and T separately, retaining the raw/broad cross term."""
    from apex_current_split import field_energy

    put = evidence_packet
    sources, wh = put(
        "sources",
        dict(physical_direction=[[1.0]]),
        pairs_sha256="raw",
        candidate_sha256="radii",
        step_sha256="parent",
    )
    field = np.array([[2.0, -1.0], [0.5, 1.0]])
    G = field.T @ field
    u = np.array([1.0, -1.0])
    work = u @ G @ u
    b, bh = put(
        "balanced",
        dict(
            fine_coefficients=[[[0.0]], [[2.0]]],
            poloidal_work=[[work]],
            toroidal_work=[[2 * work]],
        ),
        sources_sha256="raw",
        step_sha256="parent",
        rule=[8, 4, 12, 6],
        radial_sha256="shells",
    )
    d, _ = put("circuits", dict(fixed_drive=[1.5]), step_sha256=bh)
    meta = dict(directions_sha256=wh, candidate_sha256="radii", source_quadrature=[4, 12])
    P, _ = put("green", dict(source_work=G[None], volume_work=G[None]), **meta)
    per_degree = np.array([1.0, 0.25, 0.10])[:, None, None] * G
    hi, _ = put(
        "green-fine", dict(source_work=per_degree, volume_work=per_degree), native_degree=1, **meta
    )
    dirs = []
    for panels, scale in [(8, 1.0), (12, 1.2)]:
        folder = tmp_path / f"k{panels}"
        folder.mkdir()
        dirs.append(folder)
        for i in range(2):
            put(
                f"k{panels}/s{i}",
                dict(indices=[i], work=scale * G, volume_work=scale * G),
                total_shells=2,
                rule=[panels, 4, 12, 6],
                sources_sha256=wh,
                radial_sha256="shells",
            )
    field_energy(tmp_path / "integrated", sources, b, d, P, hi, *dirs)
    with np.load(tmp_path / "integrated.npz") as v:
        expected = (np.array([1.0, 1.25, 1.35])[:, None] + [2.0, 2.4]) / 3
        np.testing.assert_allclose(v["fixed_total_work_ratio"], expected)
        np.testing.assert_allclose(v["span_total_work_ratio"][..., 0], expected)
        np.testing.assert_allclose(v["solved_fine_block_replay"], 0)
        np.testing.assert_allclose(v["poloidal_volume_difference"], 0)
        np.testing.assert_allclose(v["toroidal_volume_difference"], 0)
        np.testing.assert_allclose(v["pair_poloidal_work"][-1], 1.35 * G)
        np.testing.assert_allclose(v["pair_toroidal_work"][-1], 2.4 * G)


def test_fac_block_sensitivity_matches_full_solve_with_unmodified_parent(
    evidence_packet, tmp_path
):
    """Compare parent elimination with a direct solve."""
    from apex_current_split import fac_block_sensitivity

    put = evidence_packet
    P = np.array([[2.0, 0.2, -0.1], [0.2, 1.0, 0.1], [-0.1, 0.1, 1.5]])
    T = np.array([[1.0, -0.3, 0.4], [-0.3, 1.0, -0.2], [0.4, -0.2, 1.0]])
    dp, dt = np.diag([0.2, 0.1]), np.array([[0.1, -0.02], [-0.02, 0.05]])
    U = np.array([[1.0, -0.7], [0.0, 0.0], [0.0, 0.0]])
    C = np.eye(3)[[0, 2, 1]]  # original parent and broad, then raw FAC
    X0 = np.vstack((-U[0] / (P[0, 0] + T[0, 0]), U[1:]))
    X = -np.linalg.solve(P + T, U)
    geo = dict(geometry_sha256="trace")
    coords, ch = put("coords", dict(replaced=np.array([], int), change=np.zeros((2, 0))), **geo)
    joint, jh = put(
        "joint",
        dict(
            current_coordinates=C,
            poloidal_work=P,
            toroidal_work=T,
            upper_work=U,
            span_coefficients=[X0, X],
        ),
        sources_sha256="FAC",
        provenance={"coordinates": ch, "companion": "measured"},
        **geo,
    )
    refined, _ = put(
        "refined",
        dict(
            pair_poloidal_work=[P[1:, 1:], P[1:, 1:] + dp],
            pair_toroidal_work=[T[1:, 1:], T[1:, 1:] + dt],
        ),
        sources_sha256="measured",
    )
    rows = np.random.default_rng(47).normal(size=(2, 2, 3))
    L = rows.sum(1) @ C
    info = dict(cases=[[1, 8, 8], [2, 8, 12]], fixed_drive=[0.7, -0.4])
    observer, oh = put(
        "rows",
        dict(old_source_V=rows[:, :, :2], fine_source_V=rows[:, :, 2:], **info),
        sources_sha256="FAC",
        **geo,
    )
    circuits, _ = put(
        "circuits", dict(total_V=[L @ X0, L @ X], **info), step_sha256=jh, observer_sha256=oh
    )
    fac_block_sensitivity(tmp_path / "effect", joint, refined, observer, coords, circuits)
    with np.load(tmp_path / "effect.npz") as a:
        np.testing.assert_allclose(a["joint_native_replay_V"], 0, atol=2e-15)
        for i, Z in enumerate(
            (np.eye(3)[:, :2], np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), np.eye(3))
        ):
            for j, corr in enumerate((np.zeros_like(dp), dp, dt, dp + dt)):
                H = P + T
                H[1:, 1:] += corr
                expected = -L @ Z @ np.linalg.solve(Z.T @ H @ Z, Z.T @ U)
                np.testing.assert_allclose(a["voltage_V"][i, j], expected, atol=2e-15)


def test_primal_dual_circuit_interval_contains_independently_solved_voltage(form):
    """Check both bounds against the actual full magnetic inverse."""
    from poloidal_degree_switch import dual_voltage_gap, sampled_tail_factor

    rng = np.random.default_rng(993)
    H = rng.normal(size=(14, 14))
    H = H.T @ H + 2 * np.eye(len(H))
    J = rng.normal(size=(9, len(H)))
    T = rng.normal(size=(len(H), 3))
    F = rng.normal(size=(len(H), 2))  # a drive and an unrelated circuit
    W = J.T @ J
    A = W @ T
    G = T.T @ A
    lift = sampled_tail_factor(G, A)
    L = H + lift.T @ lift
    true = F.T @ np.linalg.solve(H + W, F)
    upper = F.T @ np.linalg.solve(L, F)
    base = T @ np.linalg.solve(T.T @ L @ T, T.T @ F)
    Z = np.linalg.solve(L, F) - base
    d = Z.T @ L @ Z
    scales = np.sqrt(d.diagonal())
    norms = np.outer(scales, scales)
    independent_fields = J @ (Z - T @ np.linalg.solve(G, A.T @ Z)) / scales
    e = independent_fields.T @ independent_fields
    gap = norms * dual_voltage_gap(d / norms, e)
    trial = np.column_stack((T, Z))
    ritz = F.T @ trial @ np.linalg.solve(trial.T @ (H + W) @ trial, trial.T @ F)
    np.testing.assert_allclose(upper - ritz, gap, atol=3e-14)
    assert np.linalg.eigvalsh(true - ritz).min() > 0
    assert np.linalg.eigvalsh(upper - true).min() > 0
    halfwidth = np.sqrt(np.prod(gap.diagonal())) / 2
    assert abs(true[0, 1] - (upper[0, 1] - gap[0, 1] / 2)) < halfwidth
    # The actual forward correction uses only the first load.
    forward = base[:, 0] + Z[:, 0] / (1 + e[0, 0])
    primal = np.column_stack((T, Z[:, 0]))
    np.testing.assert_allclose(
        forward, primal @ np.linalg.solve(primal.T @ (H + W) @ primal, primal.T @ F[:, 0])
    )


def test_passive_sector_ball_bounds_unmeasured_toroidal_cross_work(form):
    """Check exact work bounds against differently coupled fields."""
    from footprint_field_resolution import passive_sector_ball

    rng = np.random.default_rng(17290)
    old, new, drives, tests = 5, 4, 3, 7
    J = rng.normal(size=(16, old + new))
    Q = rng.normal(size=(14, old))
    B = rng.normal(size=(old, new))
    F = rng.normal(size=(old, drives))
    rows = rng.normal(size=(tests, old + new))
    P, T = J.T @ J, Q.T @ Q
    H = P[:old, :old] + T
    X = np.linalg.solve(H, F)
    keep = np.array([2, 0, 3, 1])
    spaces = [keep[:i] for i in range(1, new + 1)]
    centre, site, drive = passive_sector_ball(
        H, T, P[old:, old:], P[old:, :old], B.T @ T, X, rows, spaces
    )
    # Arbitrary independent toroidal fields add positive energy.
    # At zero such field the lower magnetic form is attained exactly.
    for scale in (0.0, 0.2, 1.0, 12.0):
        extra = scale * rng.normal(size=(9, new))
        toroidal = np.block([[Q, Q @ B], [np.zeros((len(extra), old)), extra]])
        full = P + toroidal.T @ toroidal
        for k, jj in enumerate(spaces):
            idx = np.r_[np.arange(old), old + jj]
            actual = rows[:, idx] @ np.linalg.solve(
                full[np.ix_(idx, idx)], np.pad(F, ((0, len(jj)), (0, 0)))
            )
            if scale == 0:
                np.testing.assert_allclose(actual, 2 * centre[k] - rows[:, :old] @ X, atol=3e-14)
            for q, u in zip(
                rng.normal(size=(10, tests)), rng.normal(size=(10, drives)), strict=True
            ):
                radius2 = (q @ site[k] @ q) * (u @ drive[k] @ u)
                assert (q @ (actual - centre[k]) @ u) ** 2 <= radius2 + 1e-13
            # The same inequality must hold for the complete vector of
            # circuits; checking each coordinate is weaker.
            u = F[0]
            mu = centre[k] @ u
            witness = mu / np.linalg.norm(mu)
            width = np.sqrt((witness @ site[k] @ witness) * (u @ drive[k] @ u))
            assert np.linalg.norm(actual @ u) >= np.linalg.norm(mu) - width - 1e-14


@pytest.mark.parametrize("compact", [False, True])
def test_complete_fac_sector_resolves_physical_fields_before_observation(
    evidence_packet, tmp_path, monkeypatch, compact
):
    """Exercise nested rates, all mutual work and separate circuits."""
    import shared_fac_coverage
    from apex_current_split import observe_sector, sector_switch
    from footprint_field_resolution import sector_energy_bounds, sector_limits, sector_work_audit

    put = evidence_packet
    rng = np.random.default_rng(3014)
    J = rng.normal(size=(7, 4))
    K = rng.normal(size=(9, 4))
    P, T = J.T @ J, K.T @ K
    C = np.eye(4)[:, :2]
    Y = np.eye(4)[:, 2:]
    B = np.vstack((np.array([[0.3, 1.0], [-0.7, 0.1]]), np.zeros((2, 2))))
    drives = np.eye(2)
    base = -np.linalg.solve((P + T)[:2, :2], B[:2])
    step, kh = put(
        "parent",
        dict(
            drives=drives,
            upper_work=B[:2],
            span_coefficients=[base],
            current_coordinates=C,
            poloidal_work=P[:2, :2],
            toroidal_work=T[:2, :2],
            old_toroidal_action=T @ C,
        ),
        geometry_sha256="lines",
        sources_sha256="unchanged-FACs",
        radial_sha256="nodes",
        rule=[8, 3, 10, 4],
    )
    eq, _ = put(
        "equations",
        dict(drives=drives, poloidal_rate_work=P @ C @ base, toroidal_rate_work=T @ C @ base),
        step_sha256=kh,
    )
    src, wh = put(
        "sources",
        dict(equation_direction=Y, signed_order=[0, 1], upper_work=Y.T @ B, drives=drives),
        step_sha256=kh,
        candidate_sha256="green",
    )
    samples = None
    if compact:
        samples = tmp_path / "physical-spectra"
        samples.mkdir()
        put(
            "physical-spectra/p0",
            dict(radii=[1.2], direction_df=(J @ Y)[None]),
            direction_sha256=wh,
            candidate_sha256="green",
            radial_sha256="nodes",
            source_quadrature=[8, 32],
        )
    green, ph = put(
        "poloidal",
        dict(
            source_radii=[1.2],
            source_work=[Y.T @ P @ Y],
            volume_work=[Y.T @ P @ Y],
            **(
                dict(parent_work=Y.T @ P @ C)
                if compact
                else dict(source_dual=[], current_df=(J @ Y)[None])
            ),
        ),
        directions_sha256=wh,
        candidate_sha256="green",
        parent_sha256=kh,
        radial_sha256="nodes",
        source_quadrature=[8, 32],
    )
    shell, _ = put(
        "shell",
        dict(indices=[0], work=Y.T @ T @ Y, volume_work=Y.T @ T @ Y),
        sources_sha256=wh,
        radial_sha256="nodes",
        rule=[8, 3, 10, 4],
        total_shells=1,
    )
    monkeypatch.setattr(shared_fac_coverage, "retained_poloidal_work", lambda *_: (C, Y.T @ P @ C))
    sector_switch(
        tmp_path / "free", step, eq, src, green, [shell], parent_sources=None if compact else []
    )
    frames = []
    for n in (2, 3, 4):
        frames.append(np.pad(-np.linalg.solve((P + T)[:n, :n], B[:n]), ((0, 4 - n), (0, 0))))
    with np.load(tmp_path / "free.npz") as x:
        np.testing.assert_allclose(x["span_coefficients"], frames, atol=1e-14)
        np.testing.assert_allclose(x["component_work_on_parent"], x["independent_work_on_parent"])
        np.testing.assert_allclose(x["all_sector_equations"][-1], 0, atol=3e-15)
        np.testing.assert_allclose(x["magnetic_work"], x["applied_work"], atol=2e-14)
    foot, fh = put("foot", dict(endpoints=np.zeros((3, 2, 4))), voltage_unit=2.0)
    D = rng.normal(size=(7, 3))
    R = rng.normal(size=(3, 4))
    # One extra observer-only FAC must not leak into the native space.
    rawGeo = rng.normal(size=(2, 2, 4))
    geo, _ = put(
        "geographic",
        dict(
            cases=[[1, 2, 3], [2, 3, 4]],
            fixed_drive=[1.0, -0.5],
            old_source_V=rawGeo,
            fine_source_V=np.full((2, 2, 1), 1.0e5),
        ),
        retained_sources_sha256="unchanged-FACs",
        geometry_sha256="lines",
    )
    pp, _ = put(
        "oldP",
        dict(original_patterns=C, original_work=D.T @ J @ C, fac_work=np.empty((3, 0))),
        footprints_sha256=fh,
        sources_sha256="unchanged-FACs",
        grid_sha256="green",
    )
    tt, _ = put(
        "oldT",
        dict(original_V=R, fine_V=np.empty((3, 0)), drives=drives),
        footprints_sha256=fh,
        sources_sha256="unchanged-FACs",
        step_sha256=kh,
        rule=[8, 3, 10, 4],
    )
    dual, _ = put("dual", dict(source_dual=D[None]), footprints_sha256=fh, grid_sha256="green")
    coords, _ = put(
        "identity",
        dict(change=np.empty((4, 0)), replaced=np.array([], dtype=int)),
        geometry_sha256="lines",
    )
    observe_sector(
        tmp_path / "observed",
        tmp_path / "free.npz",
        step,
        coords,
        green,
        geo,
        foot,
        pp,
        tt,
        dual,
        spectra=samples,
    )
    with np.load(tmp_path / "observed.npz") as a:
        np.testing.assert_allclose(a["poloidal_V"], 2 * D.T @ J @ frames, atol=2e-14)
        np.testing.assert_allclose(a["toroidal_V"], R @ frames, atol=2e-14)
        np.testing.assert_allclose(
            a["geographic_V"], np.stack([rawGeo @ x for x in frames]), atol=2e-14
        )

    # The attainable-space test must not feed its fitted amplitudes
    # back into the physical solve. Compare with a direct least-squares
    # calculation on two separately manufactured observing fields.
    native_rule, fine_rule = [8, 3, 10, 4], [12, 3, 10, 4]
    H = P + T
    W = (D.T @ J + R / 2)[1:]
    G = W @ np.linalg.solve(H, W.T) + np.eye(len(W))
    coverage, _ = put(
        "field-gram",
        dict(physical_gram=G),
        field_rule=native_rule,
        step_sha256=kh,
        footprints_sha256=fh,
        radial_sha256="nodes",
    )
    delta = rng.normal(size=R.shape)
    tobs = []
    for i, rule in enumerate((native_rule, fine_rule)):
        path, _ = put(
            f"matched-{i}",
            dict(original_V=R + i * delta, fine_V=np.empty((3, 0)), drives=drives),
            sources_sha256="unchanged-FACs",
            footprints_sha256=fh,
            step_sha256=kh,
            rule=rule,
        )
        tobs.append(path)
    Pr, Tr, dTr = rng.normal(size=(3, 3, 4))
    ring, _ = put(
        "two-rings",
        dict(
            poloidal_V=Pr,
            native_toroidal_V=Tr,
            refined_toroidal_V=Tr + dTr,
            drives=drives,
            fixed_drive=[1.0, -0.5],
            physical_ring_V=[((Pr + Tr + i * dTr) @ frames).swapaxes(0, 1) for i in range(2)],
        ),
        step_sha256=json.loads((tmp_path / "free.json").read_text())["sha256"],
        radial_sha256="nodes",
        native_rule=native_rule,
        rule=fine_rule,
    )
    sector_limits(
        tmp_path / "limits",
        tmp_path / "free.npz",
        tmp_path / "observed.npz",
        ring,
        coverage,
        coords,
        *tobs,
    )
    with np.load(tmp_path / "limits.npz") as a:
        np.testing.assert_allclose(a["change_minus_response_V"], 0, atol=3e-14)
        np.testing.assert_allclose(a["single_order_replay_V"], 0, atol=3e-14)
        np.testing.assert_allclose(a["missing_test_gram"][-1], np.eye(len(W)), atol=2e-14)
        for i in range(2):
            obs = np.vstack((2 * W + i * delta[1:], Pr + Tr + i * dTr))
            actual = obs @ frames
            np.testing.assert_allclose(a["observed_V"][i], actual, atol=3e-14)
            for k, stop in enumerate((3, 4)):
                released_rows = obs[:, 2:stop] - obs[:, :2] @ np.linalg.solve(
                    H[:2, :2], H[:2, 2:stop]
                )
                best = np.linalg.lstsq(released_rows, actual[0], rcond=None)[0]
                np.testing.assert_allclose(
                    a["unreachable_V"][i, k], actual[0] - released_rows @ best, atol=3e-14
                )
                before = stop - 1
                direction = obs[:, before] - obs[:, :before] @ np.linalg.solve(
                    H[:before, :before], H[:before, before]
                )
                projection = np.outer(direction, direction @ actual[k]) / (direction @ direction)
                np.testing.assert_allclose(
                    a["single_order_unreachable_V"][i, k], actual[k] - projection, atol=3e-14
                )

    if compact:
        rows, _ = put(
            "pre-solve-ring-rows",
            dict(
                poloidal_V=Pr,
                native_toroidal_V=Tr,
                refined_toroidal_V=Tr + dTr,
                drives=drives,
                fixed_drive=[1.0, -0.5],
                physical_ring_V=[
                    ((Pr + Tr + i * dTr) @ frames[:1]).swapaxes(0, 1) for i in range(2)
                ],
            ),
            directions_sha256=wh,
            step_sha256=kh,
            native_rule=native_rule,
            rule=fine_rule,
        )
        sector_energy_bounds(tmp_path / "bounds", step, src, green, rows, coords, geo)
        pw = Y.T @ P @ C @ base
        sample_check, _ = put(
            "sample-check",
            dict(
                physical_parent_work=pw,
                parent_toroidal_work=Y.T @ T @ C @ base,
                assembled_parent_work=pw,
                parent_equation_work=pw,
                parent_work_change=0.01 * pw,
                circuit_work=D.T @ J @ Y,
                circuit_work_change=0.03 * D.T @ J @ Y,
                drives=drives,
            ),
            parent_sha256=kh,
            green_sha256=ph,
            directions_sha256=wh,
            footprints_sha256=fh,
            rules=[[8, 32], [12, 48]],
            voltage_unit=2.0,
        )
        sector_work_audit(
            tmp_path / "checked",
            tmp_path / "free.npz",
            tmp_path / "bounds.npz",
            tmp_path / "limits.npz",
            tmp_path / "observed.npz",
            sample_check,
        )
        with np.load(tmp_path / "checked.npz") as a:
            assert np.min(a["schur_fraction_range"]) > 0
            np.testing.assert_allclose(a["source_minus_volume_fraction_range"], 0, atol=1e-14)
            assert np.all(a["ring_rms_V"] >= a["ring_rms_floor_V"] - 1e-14)
            assert np.max(a["single_circuit_excess_V"]) < 1e-14
            np.testing.assert_allclose(
                a["refined_source_circuit_change_V"],
                0.06 * (D.T @ J @ Y) @ np.stack(frames)[:, 2:],
            )


def test_coupled_poloidal_refinement_measures_parent_to_fine_work(
    evidence_packet, tmp_path, monkeypatch
):
    """Check source superposition against an independent modal Gram."""
    import apex_current_split
    import green_apex_fields
    import longitude_current_shell_work
    import poloidal_current_spectrum
    from green_switch_iteration import _green_work
    from kompe import SHBasis

    put = evidence_packet
    meta = dict(geometry_sha256="trace")
    _, parent = put("bisected-apex-switch-20261125", {}, **meta)
    solution, sh = put(
        "geometry",
        dict(old_indices=[0, 1], profile=[0], signed_order=[0]),
        baseline_sha256=parent,
        **meta,
    )
    edges = np.array([1.0, 1.4])
    xi = np.polynomial.legendre.leggauss(3)[0]
    r = edges[-1] - np.diff(edges)[0] * ((1 + xi) / 2) ** 2
    grid, grid_id = put(
        "radii",
        dict(source_radii=r, offsets=[0, 3], radial_edges=edges, degree=[1]),
        solution_sha256=sh,
        **meta,
    )
    raw, broad = np.eye(2)[:, None, :].transpose(2, 0, 1)
    pairs, pair_id = put(
        "pairs",
        dict(fine_currents=raw[..., None], apex_edges=edges),
        candidate_sha256=grid_id,
        **meta,
    )
    both, _ = put(
        "separated",
        dict(
            fine_currents=np.stack((raw, broad), axis=-1),
            apex_edges=edges,
            physical_direction=[[0.0], [1.0]],
        ),
        pairs_sha256=pair_id,
        candidate_sha256=grid_id,
        step_sha256="87",
        **meta,
    )
    # Columns of M are the physical parent, raw FAC and broad companion.
    # The old-current array carries parent and broad; the FAC array raw.
    basis = SHBasis(2, 2, legendre_method="scipy")
    M = np.random.default_rng(8715).normal(size=(len(basis.n), 3))
    spectrum = np.stack([(1 + radius * basis.n[:, None]) * M for radius in r])
    energy = _green_work(edges, basis.n, [spectrum], keep_dual=False)[0]
    base = np.array([1.0, 0.0, 0.0])
    balanced = np.array([1.3, 0.4, -0.4])
    joint = np.array([0.6, 0.9, -0.2])

    def state(x, span):
        physical = np.stack((base, x))[..., None]
        return dict(
            old_physical_currents=physical[:, [0, 2]],
            fine_coefficients=physical[:, [1]],
            span_coefficients=physical[:, :span],
        )

    common = dict(
        step_sha256="87",
        sources_sha256=pair_id,
        solution_sha256=sh,
        preparation_sha256="parent",
        radial_sha256="radii",
        rule=[8, 2, 8, 4],
        **meta,
    )
    b, bh = put("balanced", state(balanced, 2), **common)
    j, _ = put(
        "joint",
        dict(
            **state(joint, 3),
            poloidal_work=energy[0],
            toroidal_work=np.eye(3),
            upper_work=np.zeros((3, 1)),
        ),
        **common,
    )
    d, _ = put("drive", dict(fixed_drive=[1.0]), step_sha256=bh)
    monkeypatch.setattr(
        longitude_current_shell_work,
        "physical_current_sources",
        lambda *_: (None, None, None, "trace"),
    )

    def modes(sh, radius):
        at = basis.n >= min(sh.n)
        np.testing.assert_array_equal(basis.m[at], sh.m)
        return (1 + radius * sh.n[:, None]) * M[at]

    def old_sources(*args):
        rates = args[-1]
        return lambda sh, radius: modes(sh, radius)[:, [0, 2]] @ rates

    def fac_source(geometry, sh, radius, edges, currents, *rule, longitude_return=None):
        amplitudes = currents.sum(axis=1)
        if longitude_return is not None:
            amplitudes[0] += longitude_return.sum(0)
        return None, modes(sh, radius)[:, 1:] @ amplitudes

    monkeypatch.setattr(poloidal_current_spectrum, "current_spectrum", old_sources)
    monkeypatch.setattr(green_apex_fields, "closed_apex_spectrum", fac_source)
    apex_current_split.coupled_poloidal_work(
        tmp_path / "measured", solution, grid, pairs, both, b, j, d, degree=2
    )
    Y = np.column_stack((base, balanced - base, joint - base, [0, 1, -1]))
    apex_current_split.shell_mixtures(tmp_path / "physical", both, b, j, d)
    native_green, _ = put(
        "native-Green",
        {},
        directions_sha256=pair_id,
        candidate_sha256=grid_id,
        source_quadrature=[10, 384],
        **meta,
    )
    monkeypatch.setattr(
        poloidal_current_spectrum,
        "physical_current_sources",
        lambda *_: (None, None, None, "trace"),
    )
    poloidal_current_spectrum.mixture_work(
        tmp_path / "summed",
        solution,
        grid,
        pairs,
        native_green,
        tmp_path / "physical.npz",
        degree=2,
    )
    with np.load(tmp_path / "summed.npz") as summed:
        np.testing.assert_allclose(summed["source_work"], Y.T @ energy @ Y, atol=2e-14)
        np.testing.assert_allclose(summed["volume_work"], summed["source_work"], atol=2e-14)
    # A band returns current in both directions. Sum it with the
    # actual old fields before taking energy, including the increment.
    band, band_id = put(
        "band",
        dict(
            apex_edges=edges,
            signed_order=[1, -1],
            meridional_return=[[[2.0], [-1.0]], [[0.0], [3.0]]],
            longitude_return=[[0.75], [0.25]],
        ),
        **meta,
    )
    bg, _ = put(
        "band-field",
        {},
        directions_sha256=band_id,
        candidate_sha256=grid_id,
        source_quadrature=[10, 512],
        **meta,
    )
    x = np.stack((base, joint))[..., None]
    amp = np.array([0.0, 0.2])[:, None, None]
    step, step_id = put(
        "band-switch",
        dict(
            old_physical_currents=x[:, [0, 2]],
            retained_fac_coefficients=x[:, [1]],
            longitude_band_coefficients=amp,
            span_coefficients=x,
            poloidal_work=energy[0],
            toroidal_work=np.eye(3),
            upper_work=np.ones((3, 1)),
            drives=[[1.0]],
        ),
        solution_sha256=sh,
        sources_sha256=band_id,
        retained_sources_sha256=pair_id,
        **meta,
    )
    corners = np.array([[[[2.0], [1.0]]], [[[4.0], [-2.0]]]])
    obs, _ = put(
        "band-geographic",
        dict(cases=[[7, 2, 2]], components_V=corners, fixed_drive=[1.0]),
        step_sha256=step_id,
    )
    poloidal_current_spectrum.mixture_work(
        tmp_path / "complete",
        solution,
        grid,
        pairs,
        native_green,
        step,
        degree=2,
        switch_band=(band, bg, obs),
    )
    Z = np.column_stack((base, joint - base + 0.2 * np.array([0.0, 2.0, 3.0])))
    with np.load(tmp_path / "complete.npz") as a:
        np.testing.assert_allclose(a["source_work"], Z.T @ energy @ Z, atol=2e-14)
        np.testing.assert_allclose(a["volume_work"], a["source_work"], atol=2e-14)
        np.testing.assert_allclose(a["geographic_components_V"], [[[2.0, 2.0], [1.0, -3.0]]])
    poloidal_current_spectrum.mixture_work(
        tmp_path / "tail",
        solution,
        grid,
        pairs,
        native_green,
        step,
        degree=2,
        switch_band=(band, bg, obs),
        fixed_tail=True,
    )
    # Each retained test gets its own action. Only the Green field of
    # the parent and increment is needed, not a field per test.
    monkeypatch.setattr(
        poloidal_current_spectrum,
        "matched_poloidal_sources",
        lambda *_: lambda sh, r, W: W.T @ modes(sh, r)[:, [0, 2]],
    )
    import periodic_current_observation

    def periodic_work(geo, sh, r, _, W, *rule, **kw):
        work = W.T @ modes(sh, r)[:, 1:]
        return np.column_stack((work[:, [0, 0]], np.repeat(work, 3, axis=1)))

    monkeypatch.setattr(periodic_current_observation, "periodic_flux_work", periodic_work)
    poloidal_current_spectrum.tail_actions(
        tmp_path / "tail-action", solution, tmp_path / "tail.npz", interval=(0, 1)
    )
    with np.load(tmp_path / "tail.npz") as a, np.load(tmp_path / "tail-action.npz") as b:
        np.testing.assert_array_equal(np.unique(a["degree"]), [2])
        np.testing.assert_allclose(a["source_work"][0], Z.T @ energy[1] @ Z, atol=2e-14)
        np.testing.assert_allclose(a["volume_work"], a["source_work"], atol=2e-14)
        work = Z.T @ energy[1]
        np.testing.assert_allclose(b["original_work"], work[:, [0, 2]], atol=2e-14)
        np.testing.assert_allclose(
            b["periodic_work"], work[:, [1, 1, 1, 1, 1, 2, 2, 2]], atol=2e-14
        )
    with np.load(tmp_path / "physical.npz") as physical:
        old = physical["old_physical_currents"]
        fac = physical["fine_coefficients"]
        np.testing.assert_allclose(np.vstack((old[0], fac, old[1])), Y)
        np.testing.assert_allclose(physical["actual_fields"], Y)
        np.testing.assert_allclose(physical["solved_toroidal"], Y.T @ Y)
    with np.load(tmp_path / "measured.npz") as measured:
        np.testing.assert_allclose(measured["source_work"], Y.T @ energy @ Y, rtol=1e-12)
        np.testing.assert_allclose(measured["volume_work"], measured["source_work"], rtol=1e-12)
        np.testing.assert_allclose(measured["solved_poloidal"], Y.T @ energy[0] @ Y)
        np.testing.assert_allclose(
            measured["parent_fine_force"], Y[:, -1:].T @ (energy[0] + np.eye(3)) @ base
        )
        assert abs(measured["source_work"][1, -1, 0]) > 1e-5

    # Independently test the same three rates in physical coordinates
    # as we change the poloidal degree and the toroidal mesh.
    mix_id = json.loads((tmp_path / "physical.json").read_text())["sha256"]
    tests = np.eye(3)[[0, 2]]
    test_P = tests @ energy[0] @ Y
    original, _ = put(
        "two-original-tests",
        dict(
            original_indices=[0, 2], poloidal_test_work=test_P, fixed_drive=[1.0], endpoints=[0, 2]
        ),
        field_mixtures_sha256=mix_id,
        voltage_unit=2.5,
        quadrature=6,
        **meta,
    )
    meshes = [tmp_path / label for label in ("native", "refined")]
    toroidal = [np.eye(3), np.array([[1.4, 0.0, -0.1], [0.0, 1.1, 0.25], [-0.1, 0.25, 1.2]])]
    for count, H, directory in zip((8, 16), toroidal, meshes, strict=True):
        directory.mkdir()
        T = Y.T @ H @ Y
        put(
            str(directory / "s000-001"),
            dict(
                indices=[0],
                work=T,
                volume_work=T,
                perimeter_work=np.zeros((1, 4)),
                old_current_action=H @ Y,
                fine_current_action=H[1:2] @ Y,
                physical_source_replay=np.zeros_like(T),
            ),
            rule=[count, 2, 8, 4],
            radial_sha256="radii",
            total_shells=1,
            preparation_sha256="parent",
            response_sha256=mix_id,
        )
    apex_current_split.coupled_field_balance(
        tmp_path / "field-balance",
        tmp_path / "physical.npz",
        tmp_path / "measured.npz",
        original,
        *meshes,
    )
    X = np.stack((base, balanced, joint)).T
    F = np.array([0, 1, -1])
    with np.load(tmp_path / "field-balance.npz") as audit:
        for ell, HP in enumerate(energy.cumsum(0)):
            for k, HT in enumerate(toroidal):
                residual = F @ (HP + HT) @ X
                np.testing.assert_allclose(audit["fine_test_work"][ell, k, 0], residual)
                np.testing.assert_allclose(
                    audit["fine_work_on_released_rates"][ell, k, :, :],
                    np.outer([balanced[1], joint[1]], residual),
                )
                np.testing.assert_allclose(
                    audit["original_total_V"][k], 2.5 * tests @ (energy[0] + HT) @ X
                )
        np.testing.assert_allclose(audit["native_toroidal_replay"], 0.0)
