"""Independent source and energy identities for shell quadrature."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from experiments.igrf import boundary_geometry, energy_checks, spectral_energy
from kompe import SHBasis
from kompe.math import backend_context
from scipy.integrate import quad_vec
from scipy.special import eval_legendre, roots_jacobi, roots_legendre
from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel
from scripts.tools.check_igrf_boundary_work import surface_curl_coefficients
from scripts.tools.check_igrf_current_reconstruction import (
    magnetic_field_coefficients,
    poloidal_field_coefficients,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import lower_interface_traces
from scripts.tools.check_igrf_source_solve import (
    chart_quadrature,
    lower_potential_array,
    potential_field_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_spectral_energy import (
    boundary_flux_moments,
    grazing_current_log_coefficients,
    magnetic_energy,
    potential_source_moments,
    prepare_energy_currents,
    shell_current_moments,
    source_pairings,
    source_synthesis,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("radius", [INNER, 0.5 * (INNER + OUTER), OUTER])
def test_lower_sheet_vector_potential_continues_both_field_components(radius):
    """Check curl A, the sheet jump and the fixed upper scalar."""
    ell = np.array([1, 3, 9, 16, 48, 192])
    N = ell * (ell + 1)

    def tangential_potential(r):
        decay = (INNER / r) ** (ell + 1)
        image = ell / (ell + 1) * (INNER / OUTER) ** (ell + 1) * (r / OUTER) ** ell
        return (decay + image) / (2 * ell + 1)

    one = np.ones((len(ell), 1))
    Br, Bcf, _ = spectral_energy.potential_modes(ell, radius, one, 0 * one)[:, :, 0]
    np.testing.assert_allclose(-N * tangential_potential(radius) / radius, Br, rtol=2e-14)
    r = radius + 1e-24j
    from_curl = -(r * tangential_potential(r)).imag / (1e-24 * radius)
    np.testing.assert_allclose(from_curl, Bcf, rtol=5e-13, atol=2e-15)
    if radius == INNER:
        np.testing.assert_allclose(Bcf - Br / ell, 1 / INNER, rtol=2e-14)
    if radius == OUTER:
        np.testing.assert_allclose(Bcf, 0, atol=2e-15)


@pytest.mark.parametrize("degree,radial_count", [(4, 3), (20, 8)])
def test_poloidal_refinement_components_keep_potential_cross_energy(
    monkeypatch, degree, radial_count
):
    """Compare mixed forms with direct volume energy."""
    from scripts.tools.check_igrf_current_reconstruction import poloidal_field_coefficients

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    compare = runpy.run_path(str(directory / "poloidal_refinement_comparison.py"))
    ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
    rng = np.random.default_rng(5612)
    coefficients = rng.normal(size=(radial_count, len(ell), 3))
    arguments = dict(source="independent-segments", current_field="free", quadrature_order=96)
    gram, boundary = spectral_energy.poloidal_current_energy(
        ell, coefficients, source="independent-segments", radial_order=80, green_order=96
    )
    actual = compare["current_forms"](ell, gram, boundary)
    chi, upper = spectral_energy.potential_traces_from_normal(ell, boundary[:, 0])
    lifts = dict(
        free=(np.zeros_like(chi), np.zeros_like(upper)),
        zero_normal=(-chi, -upper),
        zero_total_scalar=(np.zeros_like(chi), -OUTER * boundary[1, 1]),
    )
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    expected = {}
    for name, (lower, outer) in lifts.items():
        ball = boundary[0, 0] + spectral_energy.potential_modes(ell, INNER, lower, outer)[0]
        expected[name] = ball.T @ ((INNER**3 * norm / ell)[:, None] * ball)
    z, w = roots_legendre(104)
    t = np.sqrt(OUTER - INNER) * (1 + z) / 2
    radii = OUTER - t**2
    fields = poloidal_field_coefficients(ell, coefficients, radii, **arguments)
    for radius, weight, current in zip(radii, np.sqrt(OUTER - INNER) * t * w, fields, strict=True):
        metric = weight * radius**2 * norm * np.stack((np.ones_like(N), N))
        for name, (lower, outer) in lifts.items():
            total = current + spectral_energy.potential_modes(ell, radius, lower, outer)[:2]
            expected[name] += np.einsum("chi,chj,ch->ij", total, total, metric)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-12, atol=2e-14)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("degree,order,minimum", [(9, 7, 1), (24, 24, 4), (96, 64, 1)])
def test_fast_source_pairings_use_the_same_nodes_and_schmidt_convention(
    vector, degree, order, minimum
):
    """Direct sums fix phases, axes, radii and CF/DF signs."""
    pytest.importorskip("ducc0")
    rng = np.random.default_rng(916)
    basis = SHBasis(degree, order, min_degree=minimum, legendre_method="scipy")
    points = rng.normal(size=(517, 3))
    points[:2] = [[0, 0, 1], [0, 0, -1]]
    points *= rng.uniform(0.8, 3, len(points))[:, None] / np.linalg.norm(points, axis=1)[:, None]
    shape = (len(points), 3, 2) if vector else (len(points), 2)
    values = rng.normal(size=shape)
    direct = source_pairings(points, basis, values, vector=vector)
    fast = source_pairings(points, basis, values, vector=vector, method="ducc")
    assert np.linalg.norm(fast - direct) / np.linalg.norm(direct) < 4e-13
    np.testing.assert_allclose(fast, direct, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("degree,order,minimum", [(7, 4, 1), (24, 24, 4), (96, 64, 1)])
def test_fast_source_synthesis_is_the_unweighted_adjoint(vector, degree, order, minimum):
    """A nonuniform weighted source must not acquire weights twice."""
    pytest.importorskip("ducc0")
    rng = np.random.default_rng(351)
    basis = SHBasis(degree, order, min_degree=minimum, legendre_method="scipy")
    points = rng.normal(size=(269, 3))
    points[:2] = [[0, 0, 2.1], [0, 0, -0.9]]
    shape = ((2,) if vector else ()) + (basis.coefficient_count, 3)
    coefficients = rng.normal(size=shape)
    direct = source_synthesis(points, basis, coefficients, vector=vector)
    fast = source_synthesis(points, basis, coefficients, vector=vector, method="ducc")
    assert np.linalg.norm(fast - direct) / np.linalg.norm(direct) < 4e-13
    weights = rng.uniform(0.03, 4, len(points))
    sources = rng.normal(size=direct.shape)
    sources *= weights.reshape((len(points),) + (1,) * (sources.ndim - 1))
    paired = source_pairings(points, basis, sources, vector=vector, method="ducc")
    left = coefficients.reshape(-1, 3).T @ paired.reshape(-1, 3)
    right = fast.reshape(-1, 3).T @ sources.reshape(-1, 3)
    np.testing.assert_allclose(left, right, rtol=3e-12, atol=1e-9)


@pytest.mark.parametrize("radial_order", [1, 2, 7, 32])
def test_radial_source_operator_keeps_chebyshev_normalization_and_transpose(radial_order):
    """Compare both directions with explicit cosine sums, not an FFT."""
    from experiments.igrf.current_harmonics import radial_current_operator
    from kompe.math import as_linear_map

    rng = np.random.default_rng(745)
    matrices = rng.normal(size=(radial_order, 3, 7, 11))
    shells = [as_linear_map(row, input_shape=(11,), output_shape=(3, 7)) for row in matrices]
    operator = radial_current_operator(shells)
    angle = np.pi * (np.arange(radial_order) + 0.5) / radial_order
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(angle)) / 2
    cosine = (2 / radial_order) * np.cos(np.arange(radial_order)[:, None] * angle)
    cosine[0] /= 2
    factors = np.column_stack((np.ones(radial_order), t, t))
    explicit = np.einsum("ki,ic,ichs->kchs", cosine, factors, matrices)
    values = rng.normal(size=(11, 3))
    actual = operator(values)
    np.testing.assert_allclose(actual, explicit @ values, rtol=2e-13, atol=3e-14)
    work = rng.normal(size=actual.shape)
    np.testing.assert_allclose(
        operator.adjoint()(work),
        explicit.reshape(-1, 11).T @ work.reshape(-1, 3),
        rtol=3e-13,
        atol=3e-13,
    )


def test_radial_energy_blocks_include_total_upper_trace_and_cross_terms():
    """Compare the action with independent volume integration."""
    rng = np.random.default_rng(563)
    basis = SHBasis(7, 4, min_degree=2, legendre_method="scipy")
    ell, radial_order, fields = np.asarray(basis.n), 5, 3
    coordinates = rng.normal(size=(2 + 2 * radial_order, len(ell), fields))
    blocks = spectral_energy.radial_energy_blocks(
        np.unique(ell), radial_order, green_order=64, energy_order=64
    )
    operator = spectral_energy.harmonic_energy_operator(ell, blocks)
    work = operator(coordinates)
    gram = coordinates.reshape(-1, fields).T @ work.reshape(-1, fields)
    sources = np.zeros((radial_order, 3, len(ell), fields))
    sources[:, 0] = coordinates[2 : 2 + radial_order]
    sources[:, 2] = coordinates[2 + radial_order :]
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=sources
    )
    boundary = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=96)
    chi, upper = coordinates[:2]
    upper = upper - OUTER * boundary[1, 1]
    ball = boundary[0, 0] + spectral_energy.potential_modes(ell, INNER, chi, upper)[0]
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    outer = boundary[1, 0] + spectral_energy.potential_modes(ell, OUTER, chi, upper)[0]
    # Green's identity: a lower jump variation pairs with -a^2 Br,
    # while an upper total-trace variation pairs with +R^2 Br.
    # The evolved upper FREE scalar has the opposite sign to U, so
    # both free-potential rows test -integral eta * Br dS. These
    # identities include the particular-current/potential cross work.
    np.testing.assert_allclose(work[0], -(INNER**2 * norm)[:, None] * ball, rtol=5e-12, atol=2e-12)
    np.testing.assert_allclose(work[1], (OUTER**2 * norm)[:, None] * outer, rtol=5e-12, atol=2e-12)
    expected = ball.T @ ((INNER**3 * norm / ell)[:, None] * ball)
    z, w = roots_legendre(96)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    field = magnetic_field_coefficients(currents, radii, quadrature_order=96)
    for radius, weight, current in zip(radii, weights, field, strict=True):
        total = current + spectral_energy.potential_modes(ell, radius, chi, upper)
        metric = weight * radius**2 * norm * np.stack((np.ones_like(N), N, N))
        expected += np.einsum("cki,ckj,ck->ij", total, total, metric)
    np.testing.assert_allclose(gram, expected, rtol=3e-13, atol=3e-11)
    np.testing.assert_allclose(
        operator.rmatmat(coordinates.reshape(-1, fields)).reshape(work.shape),
        work,
        rtol=4e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(operator(coordinates[..., 0]), work[..., 0], atol=2e-13)
    np.testing.assert_allclose(
        operator(coordinates.reshape(*coordinates.shape[:2], 1, fields)), work[:, :, None]
    )
    assert np.linalg.eigvalsh(gram).min() > 0
    # This physically allowed cross contribution must not be hidden by
    # using a current-free upper trace or dropping mixed energy blocks.
    assert np.linalg.norm(blocks[:, :2, 2:]) > 1e-3


@pytest.mark.parametrize("power", [0, 3])
def test_radial_continuity_audit_uses_the_physical_radius_derivative(monkeypatch, power):
    """An analytic solenoidal current fixes the chain rule and signs."""
    import importlib

    from scipy.fft import dct

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    radial_moments = importlib.import_module("current_radial_check").radial_moments
    nr, ell = 16, np.array([1, 7])
    z = np.cos(np.pi * (np.arange(nr) + 0.5) / nr)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    r = OUTER - t**2
    amplitudes = np.array([[0.3, -0.9], [1.2, 0.7]])
    N = ell * (ell + 1)
    jr = r[:, None, None] ** power * amplitudes
    cf = (power + 2) * jr / N[None, :, None]
    df = r[:, None, None] * amplitudes
    samples = np.stack((jr, t[:, None, None] * cf, t[:, None, None] * df), axis=1)
    coefficients = dct(samples, type=2, axis=0) / nr
    coefficients[0] /= 2
    for radius in INNER + (OUTER - INNER) * np.array([0.17, 0.51, 0.89, 0.997]):
        values, from_flux = radial_moments(coefficients, ell, radius)
        expected = np.sqrt(OUTER - radius) * (power + 2) * radius**power * amplitudes / N[:, None]
        np.testing.assert_allclose(values[1], expected, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(from_flux, expected, rtol=2e-12, atol=2e-13)


def test_poloidal_current_energy_matches_analytic_radial_green_field():
    """Use a physical current j_DF=r, not the assembled energy matrix.

    Radial Green integrals have elementary power/log primitives.
    Independent quadrature of their fields tests the lower-ball term,
    both gap branches, units and all mixed current-coordinate pairings.
    """
    from numpy.polynomial import chebyshev as cheb
    from scipy.integrate import quad_vec

    basis = SHBasis(5, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    amplitudes = np.random.default_rng(193).normal(size=(len(ell), 4))
    t = np.sqrt(OUTER - INNER) / 2 * np.array([1.0, 1.0])
    radius = cheb.chebsub([OUTER], cheb.chebmul(t, t))
    factor = cheb.chebmul(t, radius)
    coefficients = np.zeros((len(factor), 3, len(ell), 4))
    coefficients[:, 2] = factor[:, None, None] * amplitudes

    def analytic(r):
        power = 3 - ell
        integral = np.full(len(ell), np.log(OUTER / r))
        take = power != 0
        integral[take] = (OUTER ** power[take] - r ** power[take]) / power[take]
        regular = -(r ** (ell - 1)) * integral / (2 * ell + 1)
        irregular = -(r ** (ell + 4) - INNER ** (ell + 4)) / (
            r ** (ell + 2) * (ell + 4) * (2 * ell + 1)
        )
        return (
            np.stack((N * (regular + irregular), (ell + 1) * regular - ell * irregular))[..., None]
            * amplitudes
        )

    def energy_density(r):
        b = analytic(r)
        return np.einsum("cki,ckj,ck->ij", b, b, r**2 * norm * np.array([np.ones_like(N), N]))

    expected, uncertainty = quad_vec(energy_density, INNER, OUTER, epsabs=2e-12, epsrel=2e-12)
    lower = analytic(INNER)[0]
    expected += lower.T @ ((INNER**3 * norm / ell)[:, None] * lower)
    actual, traces = spectral_energy.poloidal_current_energy(
        ell, coefficients[:, 2], source="independent-segments", radial_order=48, green_order=48
    )
    assert uncertainty < 2e-11
    np.testing.assert_allclose(traces, np.stack([analytic(r) for r in (INNER, OUTER)]), rtol=5e-13)
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=2e-14)


def test_radial_aliasing_can_overestimate_poloidal_energy():
    """An exact node fit need not represent the actual radial current.

    The factored source T_47 aliases to -T_17 at 32 Chebyshev roots.
    Both are valid toroidal-current Green problems, but are DIFFERENT
    physical sources. Resolving the source removes the artificial
    low-frequency magnetic energy; refining Green quadrature cannot.
    """
    from scipy.fft import dct

    basis = SHBasis(3, 0, min_degree=3, legendre_method="scipy")
    energy = []
    for count in (32, 64, 96):
        theta = np.pi * (np.arange(count) + 0.5) / count
        coefficients = dct(np.cos(47 * theta), type=2) / count
        coefficients[0] /= 2
        expected = np.zeros(count)
        expected[17 if count == 32 else 47] = -1 if count == 32 else 1
        np.testing.assert_allclose(coefficients, expected, atol=6e-15)
        gram, _ = spectral_energy.poloidal_current_energy(
            basis.n,
            coefficients[:, None, None],
            source="independent-segments",
            radial_order=128,
            green_order=128,
        )
        energy.append(gram[0, 0])
    assert energy[0] > 7 * energy[1]
    np.testing.assert_allclose(energy[1], energy[2], rtol=2e-12)


@pytest.mark.parametrize("source", ["smooth", "sheet", "independent-segments"])
@pytest.mark.parametrize("current_field", ["free", "zero-normal"])
def test_degree_shared_green_preserves_unsorted_repeated_harmonics(source, current_field):
    """Reuse radial kernels without mixing harmonic or field columns."""
    from scripts.tools.check_igrf_current_reconstruction import (
        poloidal_field_coefficients,
        poloidal_green_array,
    )

    degrees = np.array([5, 1, 3, 1, 5, 2])
    rng = np.random.default_rng(461)
    coefficients = rng.normal(size=(7, len(degrees), 3))
    radii = np.linspace(INNER, OUTER, 5)
    green = poloidal_green_array(
        degrees,
        len(coefficients),
        radii,
        source=source,
        current_field=current_field,
        quadrature_order=32,
    )
    expected = np.einsum("rcnt,tnf->rcnf", green, coefficients)
    actual = poloidal_field_coefficients(
        degrees,
        coefficients,
        radii,
        source=source,
        current_field=current_field,
        quadrature_order=32,
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_direct_current_boundary_kernels_match_volume_green_field_and_upper_image():
    """A turning current need not have zero Br at either boundary."""
    ell = np.array([1, 2, 9, 13, 24, 2])
    coefficients = np.random.default_rng(480).normal(size=(8, len(ell), 2))
    z, weights = roots_legendre(80)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    # j_DF = g(t)/t, r=R-t²: the outward integral has measure 2 g dt.
    radius = OUTER - t**2
    basis = np.polynomial.chebyshev.chebvander(z, len(coefficients) - 1)
    g = np.einsum("qp,phk->qhk", basis, coefficients)
    direct = np.einsum(
        "sqh,q,qhk->shk",
        spectral_energy.poloidal_current_boundary_kernels(ell, radius),
        weights,
        g,
    ) * np.sqrt(OUTER - INNER)
    free = poloidal_field_coefficients(
        ell, coefficients, [INNER, OUTER], source="independent-segments", current_field="free"
    )
    cancel_upper_tangent = -OUTER * free[1, 1]
    expected = np.stack(
        [
            free[i, 0]
            + spectral_energy.potential_modes(
                ell, r, np.zeros_like(cancel_upper_tangent), cancel_upper_tangent
            )[0]
            for i, r in enumerate((INNER, OUTER))
        ]
    )
    np.testing.assert_allclose(direct, expected, rtol=2e-12, atol=3e-13)


def test_harmonic_energy_action_retains_jax_arrays_and_jit():
    """Portable application must not transfer states back to NumPy."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rng = np.random.default_rng(631)
    ell = np.array([1, 2, 4, 2, 4, 4])
    # Non-symmetric blocks independently test the adjoint contract;
    # physical energy blocks are symmetric, without a repair step.
    blocks = rng.normal(size=(3, 5, 5))
    operator = spectral_energy.harmonic_energy_operator(ell, blocks)
    values = rng.normal(size=(5, len(ell), 2))
    expected = operator(values)
    expected_adjoint = operator.adjoint()(values)
    with backend_context("jax"):
        supplied = jnp.asarray(values)
        result = jax.jit(operator)(supplied)
        adjoint = jax.jit(operator.adjoint())(supplied)
        assert isinstance(result, jax.Array)
        tolerance = 100 * np.finfo(result.dtype).eps
        np.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(adjoint, expected_adjoint, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("complete_toroidal", [False, True])
def test_composed_energy_keeps_independent_potentials_and_mixed_current_work(complete_toroidal):
    """Physical volume integration checks the full-state composition.

    Two potential directions are invisible to the low-degree observer.
    Their full self energies must survive, including all pairings with
    current-tied potentials. No finite-observer null space is inverted.
    """
    from kompe.math import as_linear_map

    rng = np.random.default_rng(163)
    observed, radial_order, count = 4, 3, 9
    basis = SHBasis(24, 0, legendre_method="scipy")
    ell = np.asarray(basis.n)
    coordinates = rng.normal(size=(2 + 2 * radial_order, observed, count))
    coordinates[..., -2:] = 0
    chi, total_upper = np.zeros((2, len(ell), count))
    chi[:observed], total_upper[:observed] = coordinates[:2]
    # Keep two complete self terms above the observed band. Reflection
    # outside that band remains a separate, calculable truncation error.
    chi[-1, :], total_upper[-2, :] = rng.normal(size=(2, count))
    chi[-1, -1], total_upper[-2, -2] = 0, 0
    norm = 4 * np.pi / (2 * ell + 1)
    lower_self = chi.T @ ((INNER * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * chi)
    upper_self = total_upper.T @ ((OUTER * norm * ell)[:, None] * total_upper)
    blocks = spectral_energy.radial_energy_blocks(
        ell[:observed], radial_order, green_order=64, energy_order=64
    )
    original = blocks.copy()
    Q = as_linear_map(coordinates, input_shape=(count,), output_shape=coordinates.shape[:2])
    sources = np.zeros((radial_order, 3, len(ell), count))
    sources[:, 0, :observed] = coordinates[2 : 2 + radial_order]
    sources[:, 2, :observed] = coordinates[2 + radial_order :]
    full_toroidal = None
    if complete_toroidal:
        # Independent high-degree current fields are invisible to Q.
        # Ampere gives b_df=-r*jr/[l(l+1)] without a Green solve.
        from numpy.polynomial.chebyshev import chebvander

        sources[:, 0, 7:12] = rng.normal(size=(radial_order, 5, count))
        z, w = roots_legendre(32)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        radius, weight = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
        jr = np.einsum("qp,pkf->qkf", chebvander(z, radial_order - 1), sources[:, 0])
        metric = weight[:, None] * radius[:, None] ** 4 * (norm / (ell * (ell + 1)))[None]
        full_toroidal = as_linear_map(np.einsum("qkf,qkg,qk->fg", jr, jr, metric))
    operator = spectral_energy.magnetic_energy_operator(
        ell[:observed],
        blocks,
        Q,
        as_linear_map(lower_self),
        as_linear_map(upper_self),
        full_toroidal=full_toroidal,
    )
    np.testing.assert_array_equal(blocks, original)
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=sources
    )
    current_boundary = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=96)
    upper_potential = total_upper - OUTER * current_boundary[1, 1]
    import experiments.igrf.energy_checks as volume

    expected = volume.magnetic_volume_gram(
        currents, chi, upper_potential, order=96, green_order=96
    )
    # Here only chi has degree 24 and only U has degree 23, so their
    # unobserved mutual term vanishes. The exact remaining reflection
    # is a*N_l*l^2/(2l+1)*(a/R)^(2l+1)*chi_l^2, not a fitted tail.
    degree = ell[-1]
    reflection = (
        INNER
        * norm[-1]
        * degree**2
        / (2 * degree + 1)
        * (INNER / OUTER) ** (2 * degree + 1)
        * np.outer(chi[-1], chi[-1])
    )
    retained_expected = expected - reflection
    actual = operator(np.eye(count))
    np.testing.assert_allclose(actual, retained_expected, rtol=3e-12, atol=3e-11)
    np.testing.assert_allclose(operator.adjoint()(np.eye(count)), retained_expected.T, atol=3e-11)
    assert np.linalg.eigvalsh(actual).min() > 0
    assert np.linalg.norm(Q(np.eye(count)[:, -2:])) == 0
    assert np.linalg.eigvalsh(actual[-2:, -2:]).min() > 0
    # Independent fields containing currents check the rate pairing,
    # not just one state's scalar energy or the sum of diagonal entries.
    fields, rates = rng.normal(size=(2, count, 3))
    np.testing.assert_allclose(
        fields.T @ operator(rates), fields.T @ retained_expected @ rates, rtol=3e-12
    )
    assert np.linalg.norm(blocks[:, :2, 2:]) > 1e-3


@pytest.mark.parametrize("implementation", ["numpy", "jax"])
def test_magnetic_state_coordinates_keep_both_free_potentials_and_the_upper_sign(implementation):
    """Independent blocks check signs, shapes and all adjoints."""
    from kompe.math import as_linear_map

    rng = np.random.default_rng(478)
    nr, nh, nc, nl, nu = 3, 5, 7, 4, 6
    C = rng.normal(size=(nr, 3, nh, nc))
    L, U = rng.normal(size=(2, nh, nc))
    Fl, Fu = rng.normal(size=(nh, nl)), rng.normal(size=(nh, nu))
    count = nc + nl + nu
    expected = np.zeros((2 + 2 * nr, nh, count))
    expected[0, :, :nc], expected[0, :, nc : nc + nl] = L, Fl
    expected[1, :, :nc], expected[1, :, nc + nl :] = U, -Fu
    expected[2 : 2 + nr, :, :nc], expected[2 + nr :, :, :nc] = C[:, 0], C[:, 2]
    Q = spectral_energy.magnetic_coordinate_operator(
        as_linear_map(C, input_shape=(nc,), output_shape=C.shape[:-1]),
        *(as_linear_map(A) for A in (L, Fl, U, Fu)),
    )
    values = rng.normal(size=(count, 2, 3)) + 1j * rng.normal(size=(count, 2, 3))
    work = rng.normal(size=(*Q.output_shape, 2, 3)) + 1j * rng.normal(size=(*Q.output_shape, 2, 3))
    matrix = expected.reshape(-1, count)
    with backend_context(implementation):
        if implementation == "jax":
            jax = pytest.importorskip("jax")
            values, work = jax.numpy.asarray(values), jax.numpy.asarray(work)
            result, back = jax.jit(Q)(values), jax.jit(Q.adjoint())(work)
            assert isinstance(result, jax.Array)
        else:
            result, back = Q(values), Q.adjoint()(work)
        tolerance = 200 * np.finfo(result.dtype).eps
        np.testing.assert_allclose(
            result,
            (matrix @ np.asarray(values).reshape(count, -1)).reshape(result.shape),
            rtol=tolerance,
            atol=tolerance,
        )
        np.testing.assert_allclose(
            back,
            (matrix.T @ np.asarray(work).reshape(len(matrix), -1)).reshape(back.shape),
            rtol=tolerance,
            atol=tolerance,
        )
    assert Q.materialized_matrix is None
    # A pure free potential changes the magnetic state even with no
    # current perturbation. Steady equilibration would wrongly erase it.
    pure_lower = np.r_[np.zeros(nc), np.ones(nl), np.zeros(nu)]
    result = Q(pure_lower)
    np.testing.assert_allclose(result[0], Fl @ np.ones(nl))
    np.testing.assert_array_equal(result[1:], 0)


@pytest.mark.parametrize("implementation", ["numpy", "jax"])
@pytest.mark.parametrize("complete_toroidal", [False, True])
def test_composed_energy_preserves_raw_adjoints_and_portable_batches(
    implementation, complete_toroidal
):
    """A non-symmetric integration must not be repaired silently."""
    from kompe.math import as_linear_map

    rng = np.random.default_rng(901)
    ell, count, size = np.array([1, 2, 1, 3]), 11, 6
    blocks = rng.normal(size=(3, size, size))
    Q = rng.normal(size=(size, len(ell), count))
    lower, upper = rng.normal(size=(2, count, count))
    toroidal = rng.normal(size=(count, count)) if complete_toroidal else np.zeros((count, count))
    coordinates = as_linear_map(Q, input_shape=(count,), output_shape=Q.shape[:2])
    operator = spectral_energy.magnetic_energy_operator(
        ell,
        blocks,
        coordinates,
        as_linear_map(lower),
        as_linear_map(upper),
        full_toroidal=as_linear_map(toroidal) if complete_toroidal else None,
    )
    norm = 4 * np.pi / (2 * ell + 1)
    expected = lower + upper + toroidal
    for k, degree in enumerate(ell):
        expected += Q[:, k].T @ blocks[degree - 1] @ Q[:, k]
        expected -= (
            INNER * norm[k] * degree * (degree + 1) / (2 * degree + 1) * np.outer(Q[0, k], Q[0, k])
        )
        expected -= OUTER * norm[k] * degree * np.outer(Q[1, k], Q[1, k])
        if complete_toroidal:
            jr = slice(2, 2 + (size - 2) // 2)
            expected -= Q[jr, k].T @ blocks[degree - 1, jr, jr] @ Q[jr, k]
    supplied = rng.normal(size=(count, 2, 3)) + 1j * rng.normal(size=(count, 2, 3))
    with backend_context(implementation):
        if implementation == "jax":
            jax = pytest.importorskip("jax")
            supplied = jax.numpy.asarray(supplied)
            forward, adjoint = jax.jit(operator)(supplied), jax.jit(operator.adjoint())(supplied)
            assert isinstance(forward, jax.Array)
        else:
            forward, adjoint = operator(supplied), operator.adjoint()(supplied)
        tolerance = 200 * np.finfo(forward.dtype).eps
        np.testing.assert_allclose(
            forward,
            (expected @ np.asarray(supplied).reshape(count, -1)).reshape(supplied.shape),
            rtol=tolerance,
            atol=1e3 * tolerance,
        )
        np.testing.assert_allclose(
            adjoint,
            (expected.T @ np.asarray(supplied).reshape(count, -1)).reshape(supplied.shape),
            rtol=tolerance,
            atol=1e3 * tolerance,
        )
    assert np.linalg.norm(expected - expected.T) > 1
    assert operator.materialized_matrix is None


def test_coulomb_surface_work_recovers_complete_potential_energy():
    """Physical 1/chord quadrature fixes a full-trace energy identity.

    Center an independent source sphere rule at each observation point.
    Gauss--Jacobi integrates its actual (1-mu)^(-1/2) singularity;
    no diagonal value, softening or harmonic Green sum is substituted.
    Check two unrelated fields, mixed energies and the constant gauge.
    """
    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    rng = np.random.default_rng(943)
    coefficients = rng.normal(size=(len(ell), 3))
    coefficients[:, 2] = 0

    def traces(points):
        _, normal, Y, G = spherical_arrays(points, basis)
        value = Y @ coefficients
        value[:, 2] = 1
        rotation = np.cross(normal[..., None], G @ coefficients, axis=1)
        return value, rotation

    mu, weights = roots_legendre(8)
    v = 2 * np.pi * np.arange(16) / 16
    z, phi = np.broadcast_arrays(mu[:, None], v)
    normal = np.column_stack(
        (
            (np.sqrt(1 - z**2) * np.cos(phi)).ravel(),
            (np.sqrt(1 - z**2) * np.sin(phi)).ravel(),
            z.ravel(),
        )
    )
    area = np.broadcast_to(weights[:, None] * 2 * np.pi / len(v), z.shape).ravel()
    q, w = roots_jacobi(8, -0.5, 0)
    mu, phi = np.broadcast_arrays(q[:, None], v)
    rule = np.broadcast_to(w[:, None] / (2 * np.sqrt(2) * len(v)), mu.shape).ravel()
    single_layer, rotated_layer = [], []
    for n in normal:
        e1 = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        source = mu[..., None] * n + np.sqrt(1 - mu**2)[..., None] * (
            np.cos(phi)[..., None] * e1 + np.sin(phi)[..., None] * e2
        )
        value, rotation = traces(source.reshape(-1, 3))
        single_layer.append(rule @ value)
        rotated_layer.append(np.einsum("p,pcf->cf", rule, rotation))
    single_layer, rotated_layer = np.asarray(single_layer), np.asarray(rotated_layer)
    value, rotation = traces(normal)
    lower, upper = spectral_energy.potential_single_layer_gram(
        area, value, rotation, single_layer, rotated_layer
    )
    expected_lower = coefficients.T @ (
        (INNER * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * coefficients
    )
    expected_upper = coefficients.T @ ((OUTER * norm * ell)[:, None] * coefficients)
    np.testing.assert_allclose(lower, expected_lower, rtol=5e-14, atol=5e-13)
    np.testing.assert_allclose(upper, expected_upper, rtol=5e-14, atol=5e-13)


@pytest.mark.parametrize("implementation", ["numpy", "jax"])
def test_single_layer_energy_keeps_complex_pairings_and_quadrature_errors(implementation):
    """Keep portable array work without repairing quadrature errors."""
    rng = np.random.default_rng(618)
    weights = rng.uniform(0.1, 3, 47)
    values = rng.normal(size=(47, 4)) + 1j * rng.normal(size=(47, 4))
    curls = rng.normal(size=(47, 3, 4)) + 1j * rng.normal(size=(47, 3, 4))
    scalar_layer = rng.normal(size=values.shape) + 1j * rng.normal(size=values.shape)
    curl_layer = rng.normal(size=curls.shape) + 1j * rng.normal(size=curls.shape)
    curl_work = sum(curls[:, c].conj().T @ (weights[:, None] * curl_layer[:, c]) for c in range(3))
    difference = values.conj().T @ (weights[:, None] * (values - scalar_layer))
    expected = np.array((INNER * curl_work, OUTER * (2 * curl_work - difference / 2)))
    arguments = weights, values, curls, scalar_layer, curl_layer
    with backend_context(implementation):
        if implementation == "jax":
            jax = pytest.importorskip("jax")
            import jax.numpy as jnp

            actual = jax.jit(spectral_energy.potential_single_layer_gram)(
                *map(jnp.asarray, arguments)
            )
            assert isinstance(actual, jax.Array)
        else:
            actual = spectral_energy.potential_single_layer_gram(*arguments)
        tolerance = 100 * np.finfo(np.asarray(actual).real.dtype).eps
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
        assert np.linalg.norm(np.asarray(actual)[0] - np.asarray(actual)[0].conj().T) > 1


@pytest.mark.parametrize("implementation", ["numpy", "jax"])
@pytest.mark.parametrize("upper", [False, True])
def test_single_layer_operator_retains_target_weights_and_raw_adjoint(implementation, upper):
    """Keep the raw form and apply the target area exactly once."""
    from kompe.math import as_linear_map

    rng = np.random.default_rng(227)
    count = 31
    weights = rng.uniform(0.1, 3, count)
    matrix = rng.normal(size=(count, count)) + 1j * rng.normal(size=(count, count))
    values = rng.normal(size=(count, 4, 3)) + 1j * rng.normal(size=(count, 4, 3))
    work = rng.normal(size=(count, 4, 2)) + 1j * rng.normal(size=(count, 4, 2))
    scalar_layer = matrix @ values[:, 0]
    curl_layer = (matrix @ values[:, 1:].reshape(count, -1)).reshape(count, 3, 3)
    expected = spectral_energy.potential_single_layer_gram(
        weights, values[:, 0], values[:, 1:], scalar_layer, curl_layer
    )[int(upper)]
    with backend_context(implementation):
        layer = as_linear_map(matrix)
        operator = spectral_energy.potential_single_layer_operator(layer, weights, upper=upper)
        if implementation == "jax":
            jax = pytest.importorskip("jax")
            import jax.numpy as jnp

            result = jax.jit(operator)(jnp.asarray(values))
            transpose = jax.jit(operator.adjoint())(jnp.asarray(work))
            assert isinstance(result, jax.Array)
        else:
            result, transpose = operator(values), operator.adjoint()(work)
        tolerance = 500 * np.finfo(np.asarray(result).real.dtype).eps
        np.testing.assert_allclose(
            values.reshape(-1, 3).conj().T @ np.asarray(result).reshape(-1, 3),
            expected,
            rtol=tolerance,
            atol=20 * tolerance,
        )
        np.testing.assert_allclose(
            values.reshape(-1, 3).conj().T @ np.asarray(transpose).reshape(-1, 2),
            np.asarray(result).reshape(-1, 3).conj().T @ work.reshape(-1, 2),
            rtol=tolerance,
            atol=20 * tolerance,
        )
        np.testing.assert_allclose(
            operator(values[..., 0]), np.asarray(result)[..., 0], rtol=tolerance, atol=tolerance
        )
        assert np.linalg.norm(expected - expected.conj().T) > 1
        assert not operator._dense_cache


def test_potential_difference_energy_matches_independent_solid_harmonics():
    """Use actual chords, not a harmonic Green kernel or self value."""
    basis = SHBasis(5, 5, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    rng = np.random.default_rng(942)
    coefficients = rng.normal(size=(len(ell), 3))
    coefficients[:, 2] = 0

    def value(points):
        values = spherical_arrays(points, basis)[2] @ coefficients
        values[:, 2] = 3
        return values

    mu, weight = roots_legendre(8)
    phi = 2 * np.pi * np.arange(16) / 16
    z, azimuth = np.broadcast_arrays(mu[:, None], phi)
    targets = np.column_stack(
        (
            (np.sqrt(1 - z**2) * np.cos(azimuth)).ravel(),
            (np.sqrt(1 - z**2) * np.sin(azimuth)).ravel(),
            z.ravel(),
        )
    )
    area = np.broadcast_to(weight[:, None] * 2 * np.pi / len(phi), z.shape).ravel()
    q, w = roots_legendre(12)
    d, beta = np.broadcast_arrays((q + 1)[:, None], phi)
    pair_measure = np.broadcast_to(w[:, None] * 2 * np.pi / len(phi), d.shape).ravel()
    result = np.zeros((2, 3, 3))
    for n, target_area, f in zip(targets, area, value(targets), strict=True):
        e1 = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        source = (1 - d**2 / 2)[..., None] * n + (d * np.sqrt(1 - d**2 / 4))[..., None] * (
            np.cos(beta)[..., None] * e1 + np.sin(beta)[..., None] * e2
        )
        result += spectral_energy.potential_surface_gram(
            d.ravel(), target_area * pair_measure, f - value(source.reshape(-1, 3))
        )
    symbols = np.array((INNER * ell * (ell + 1) / (2 * ell + 1), OUTER * ell))
    expected = np.einsum("li,lj,kl,l->kij", coefficients, coefficients, symbols, norm)
    np.testing.assert_allclose(result, expected, rtol=4e-14, atol=4e-13)
    np.testing.assert_array_equal(result[:, 2], 0)


@pytest.mark.parametrize("implementation", ["numpy", "jax"])
def test_potential_difference_energy_is_positive_and_backend_portable(implementation):
    """The raw quadrature is a Gram, with no eigenvalue repair."""
    rng = np.random.default_rng(36)
    chord, measure = rng.uniform(0.01, 2, (2, 83))
    difference = rng.normal(size=(83, 4)) + 1j * rng.normal(size=(83, 4))
    difference[:, 3] = 0
    divided = difference / chord[:, None]
    weights = np.array(
        (INNER * (1 + chord**2 / 4) / (8 * np.pi), np.full(83, OUTER / (4 * np.pi)))
    )
    expected = np.array(
        [divided.conj().T @ ((measure * row)[:, None] * divided) for row in weights]
    )
    with backend_context(implementation):
        if implementation == "jax":
            jax = pytest.importorskip("jax")
            import jax.numpy as jnp

            result = jax.jit(spectral_energy.potential_surface_gram)(
                jnp.asarray(chord), jnp.asarray(measure), jnp.asarray(difference)
            )
            assert isinstance(result, jax.Array)
        else:
            result = spectral_energy.potential_surface_gram(chord, measure, difference)
        tolerance = 100 * np.finfo(np.asarray(result).real.dtype).eps
        np.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance)
        assert np.min(np.linalg.eigvalsh(np.asarray(result)[:, :3, :3])) > 0
        np.testing.assert_array_equal(np.asarray(result)[:, 3], 0)


def test_normal_potential_coordinates_preserve_both_free_traces():
    """Both magnetic normals are coordinates, not extra constraints."""
    rng = np.random.default_rng(872)
    basis = SHBasis(6, 4, legendre_method="scipy")
    ell = np.asarray(basis.n)
    normal = rng.normal(size=(2, len(ell), 3))
    chi, U = spectral_energy.potential_traces_from_normal(ell, normal)
    for side, radius in enumerate((INNER, OUTER)):
        np.testing.assert_allclose(
            spectral_energy.potential_modes(ell, radius, chi, U)[0],
            normal[side],
            rtol=3e-14,
            atol=3e-14,
        )
    points = rng.normal(size=(17, 3))
    points *= (
        rng.uniform(INNER, OUTER, len(points))[:, None] / np.linalg.norm(points, axis=1)[:, None]
    )
    radius, n, Y, G = spherical_arrays(points, basis)
    modes = np.stack([spectral_energy.potential_modes(ell, r, chi, U) for r in radius])
    field = n[..., None] * np.einsum("pk,pkf->pf", Y, modes[:, 0])[:, None]
    field += np.einsum("pck,pkf->pcf", G, modes[:, 1])
    np.testing.assert_allclose(
        field,
        potential_field_array(points, basis) @ normal.reshape(2 * len(ell), 3),
        rtol=2e-13,
        atol=3e-14,
    )


def test_sampled_poloidal_energy_preserves_potentials_and_solenoidal_current_mutuals():
    """Cubic current flux plus solid harmonics on sparse shells."""
    rng = np.random.default_rng(481)
    ell = np.array([1, 3, 3, 13, 24])
    N = ell * (ell + 1)
    norm = 4 * np.pi / (2 * ell + 1)
    chi, upper, c0, c1 = rng.normal(size=(4, len(ell), 5))
    c0[:, 0] = c1[:, 0] = 0  # A pure potential and a pure current among the mixed fields.
    chi[:, 1] = upper[:, 1] = 0

    def fields(r):
        flux = (r - INNER) * (r - OUTER) * (c0 + r * c1)
        slope = (2 * r - INNER - OUTER) * (c0 + r * c1) + (r - INNER) * (r - OUTER) * c1
        potential = spectral_energy.potential_modes(ell, r, chi, upper)[:2]
        return potential + np.stack((N[:, None] * flux / r**2, slope / r))

    # Directly integrate the total field with independent quadrature.
    z, w = roots_legendre(96)
    br = fields(INNER)[0]
    expected = br.T @ ((INNER**3 * norm / ell)[:, None] * br)
    for r, dr in zip(INNER + (z + 1) * (OUTER - INNER) / 2, w * (OUTER - INNER) / 2, strict=True):
        br, bcf = fields(r)
        expected += dr * r**2 * (br.T @ (norm[:, None] * br) + bcf.T @ ((N * norm)[:, None] * bcf))

    r = np.array([INNER, INNER + 0.2 * (OUTER - INNER), INNER + 0.7 * (OUTER - INNER), OUTER])
    samples = np.stack([fields(ri) for ri in r])
    flux, fit_chi, fit_upper = spectral_energy.poloidal_flux_spline(ell, r, samples)
    np.testing.assert_allclose(fit_chi, chi, atol=1e-13)
    np.testing.assert_allclose(fit_upper, upper, atol=1e-13)
    # F'' determines the poloidal curl. Test between the input shells.
    for ri in (r[:-1] + r[1:]) / 2:
        np.testing.assert_allclose(
            flux(ri), (ri - INNER) * (ri - OUTER) * (c0 + ri * c1), atol=2e-14
        )
        curvature = 2 * (c0 + ri * c1) + 2 * (2 * ri - INNER - OUTER) * c1
        np.testing.assert_allclose(flux(ri, nu=2), curvature, atol=2e-11)
    actual = spectral_energy.sampled_poloidal_energy(ell, r, samples, quadrature_order=10)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=2e-11)
    np.testing.assert_allclose(actual[0, 1], 0, atol=1e-12)
    with pytest.raises(ValueError, match="increase"):
        spectral_energy.sampled_poloidal_energy(ell, r[::-1], samples[::-1])


def test_zero_normal_current_coordinates_preserve_field_loads_and_mixed_energy():
    """Cross energy disappears only after the exact coordinate change.

    Three unrelated fields also test bilinear energy/rate pairings;
    comparing only one self-energy would miss off-diagonal mistakes.
    """
    rng = np.random.default_rng(451)
    basis = SHBasis(5, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    currents = dict(
        basis=basis,
        source="smooth",
        current_field="free",
        coefficients=rng.normal(size=(4, 3, len(ell), 3)),
    )
    boundary = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=64)
    image_chi, image_U = spectral_energy.potential_traces_from_normal(ell, boundary[:, 0])
    chi, U = rng.normal(size=(2, len(ell), 3))
    zero = dict(currents, current_field="zero-normal")
    zero_boundary = magnetic_field_coefficients(zero, [INNER, OUTER], quadrature_order=64)
    np.testing.assert_allclose(zero_boundary[:, 0], 0, atol=2e-15)
    old_loads = spectral_energy.boundary_trace_coefficients(ell, chi, U, boundary)
    new_loads = spectral_energy.boundary_trace_coefficients(
        ell, chi + image_chi, U + image_U, zero_boundary
    )
    np.testing.assert_allclose(old_loads, new_loads, rtol=2e-13, atol=5e-15)

    z, w = roots_legendre(64)
    radii = (OUTER + INNER + (OUTER - INNER) * z) / 2
    weights = (OUTER - INNER) * w / 2
    free_field = magnetic_field_coefficients(currents, radii, quadrature_order=64)
    zero_field = magnetic_field_coefficients(zero, radii, quadrature_order=64)
    potential = np.stack([spectral_energy.potential_modes(ell, r, chi, U) for r in radii])
    normal_potential = np.stack(
        [spectral_energy.potential_modes(ell, r, chi + image_chi, U + image_U) for r in radii]
    )
    np.testing.assert_allclose(
        free_field + potential, zero_field + normal_potential, rtol=2e-13, atol=8e-15
    )
    metric = (
        weights[:, None, None]
        * radii[:, None, None] ** 2
        * norm
        * np.stack((np.ones_like(N), N, N))[None]
    )
    cross = np.einsum("rcki,rckj,rck->ij", zero_field, normal_potential, metric)
    direct = np.einsum("rcki,rckj,rck->ij", free_field + potential, free_field + potential, metric)
    orthogonal = np.einsum("rcki,rckj,rck->ij", zero_field, zero_field, metric)
    orthogonal += np.einsum("rcki,rckj,rck->ij", normal_potential, normal_potential, metric)
    np.testing.assert_allclose(cross, 0, atol=2e-12)
    np.testing.assert_allclose(orthogonal, direct, rtol=2e-14, atol=2e-12)
    # Both expressions have the same regular lower ball, entirely in
    # the normal-potential field; the zero-normal current ball is zero.
    ball_old = boundary[0, 0] + spectral_energy.potential_modes(ell, INNER, chi, U)[0]
    ball_new = spectral_energy.potential_modes(ell, INNER, chi + image_chi, U + image_U)[0]
    np.testing.assert_allclose(ball_new, ball_old, atol=8e-15)


@pytest.mark.parametrize("reverse_chart", [False, True])
def test_boundary_current_probe_curl_matches_spherical_identity(monkeypatch, reverse_chart):
    """Check signs, radius and trailing axes without using the model."""
    from experiments.igrf.boundary_checks import surface_curl_at_probe

    radius, step = 2.3, 1e-3
    offsets = np.vstack(
        (np.zeros(2), [k * step * axis for axis in np.eye(2) for k in (-2, -1, 1, 2)])
    )
    if reverse_chart:
        offsets = offsets[:, ::-1]
    theta, phi = (np.array([0.8, 1.2]) + offsets).T
    n = np.column_stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)))
    etheta = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
    )
    ephi = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    jacobian = radius * np.stack((etheta, np.sin(theta)[:, None] * ephi), axis=1)
    if reverse_chart:
        jacobian = jacobian[:, ::-1]
    gradient = -np.sin(theta)[:, None] * etheta / radius
    factors = np.array([[1.0, -2.0, 0.3], [0.8, 0.0, -0.5]])
    values = gradient[..., None, None] * factors
    np.testing.assert_allclose(
        surface_curl_at_probe(radius * n, jacobian, values, step), 0, atol=2e-12
    )
    rotated = np.cross(n, gradient)[..., None, None] * factors
    np.testing.assert_allclose(
        surface_curl_at_probe(radius * n, jacobian, rotated, step),
        -2 * np.cos(theta[0]) / radius**2 * factors,
        atol=2e-12,
    )


@pytest.mark.parametrize("split", [False, True])
def test_surface_loop_obeys_stokes_without_electric_differentiation(monkeypatch, split):
    """Check circulation and area against analytic fields."""
    from experiments.igrf.boundary_checks import surface_loop_quadrature

    angle, longitude, radius = 0.8, 1.2, 2.3
    da, dv = 0.17, 0.23
    labels, weights, interior, area_weights = surface_loop_quadrature(
        angle, longitude, (da, dv), 8, angle_breakpoints=[0.7, 0.83, 0.91] if split else []
    )

    def sphere(labels):
        theta, phi = labels[:, :2].T
        n = np.column_stack(
            (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
        )
        ja = radius * np.column_stack(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
        )
        jv = (
            radius
            * np.sin(theta)[:, None]
            * np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        )
        return radius * n, np.stack((ja, jv), axis=1)

    points, jac = sphere(labels)
    dx = np.einsum("pa,pac->pc", weights, jac)
    E = np.cross([0, 0, 0.5], points)  # curl(E)=z-hat.
    circulation = np.einsum("pc,pc->", E, dx)
    expected = radius**2 * dv * (np.sin(angle + da) ** 2 - np.sin(angle - da) ** 2)
    np.testing.assert_allclose(circulation, expected, atol=2e-15)
    surface, J = sphere(interior)
    flux = area_weights @ np.cross(J[:, 0], J[:, 1])[:, 2]
    np.testing.assert_allclose(flux, expected, atol=2e-15)
    area = area_weights @ np.einsum("pc,pc->p", surface / radius, np.cross(J[:, 0], J[:, 1]))
    np.testing.assert_allclose(
        area, radius**2 * 2 * dv * (np.cos(angle - da) - np.cos(angle + da)), atol=2e-15
    )
    gradient = np.column_stack((2 * points[:, 0], -3 * points[:, 1], points[:, 2] ** 2))
    np.testing.assert_allclose(np.einsum("pc,pc->", gradient, dx), 0, atol=2e-14)


def test_surface_loop_rejects_crossing_an_interface(monkeypatch):
    """Do not silently cross into a different endpoint map."""
    from experiments.igrf.boundary_checks import surface_loop_quadrature

    with pytest.raises(ValueError, match="inside one chart"):
        surface_loop_quadrature(0.01, 1.0, (0.02, 0.1), 8)


@pytest.mark.parametrize("hermite", [False, True])
def test_steady_log_control_preserves_every_unrestricted_current(monkeypatch, hermite):
    """Check the physical subspace, including Hall-like nonsymmetry."""
    from experiments.igrf.boundary_checks import steady_logarithmic_control

    # Degree four, one interval, m=0: four bubbles, two equator,
    # four log and four footprint coefficients. Hermite omits a gauge.
    regional = 14 - int(hermite)
    lower = 3 + regional  # Plus the three l=1 harmonics.
    trial = dict(
        lower_interface_longitude_degree=0,
        lower_interface_intervals=1,
        lower_interface_order=4,
        lower_interface_hermite_traces=hermite,
        lower_interface_shared_footprints=True,
        lower_potential_degree=1,
        upper_interface_start=lower,
        lower_interface_coordinates=np.eye(regional),
        upper_potential_coordinates=np.eye(2),
    )
    rng = np.random.default_rng(25)
    size = lower + 2 + 3
    A = rng.normal(size=(size, size))
    D = A.T @ A + 3 * np.eye(size) + 0.2 * (A - A.T)
    f = rng.normal(size=size)
    state, report = steady_logarithmic_control(D, f, trial)
    removed = np.arange(3 + 6 - int(hermite), 3 + 10 - int(hermite))
    keep = np.setdiff1d(np.arange(size), removed)
    expected = np.zeros(size)
    expected[keep] = np.linalg.solve(D[np.ix_(keep, keep)], -f[keep])
    np.testing.assert_allclose(state, expected, atol=4e-16)
    backward_scale = np.linalg.norm(D[-3:]) * np.linalg.norm(state) + np.linalg.norm(f[-3:])
    assert np.linalg.norm((D @ state + f)[-3:]) < 8 * np.finfo(float).eps * backward_scale
    assert report["constraints"] == 4
    assert report["restricted_work_residual"] < 1e-14
    assert report["unrestricted_work_residual"] > 0.01


def test_finite_surface_green_kernel_matches_independent_sh_sum():
    """Check cutoff-kernel sign and scale by the addition theorem."""
    rng = np.random.default_rng(841)
    points, sources = rng.normal(size=(7, 3)), rng.normal(size=(11, 3))
    radius = 1.3
    points *= radius / np.linalg.norm(points, axis=1)[:, None]
    sources *= radius / np.linalg.norm(sources, axis=1)[:, None]
    basis = SHBasis(8, 8, legendre_method="scipy")
    ell = np.asarray(basis.n)
    G = spherical_arrays(points, basis)[3]
    Y = spherical_arrays(sources, basis, include_gradient=False)[2]
    metric = (2 * ell + 1) / (4 * np.pi * radius * ell * (ell + 1))
    expected = np.einsum("pck,qk,k->pqc", G, Y, metric)
    np.testing.assert_allclose(
        curl_free_sheet_kernel(points, sources, radius=radius, degree=8),
        expected,
        rtol=3e-13,
        atol=3e-14,
    )


@pytest.mark.parametrize("paired", [False, True])
def test_conforming_source_work_change_keeps_hall_cross_terms(monkeypatch, paired):
    """Delta assembly equals a fresh nonsymmetric physical work form."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    import conforming_sources as prepare

    rng = np.random.default_rng(731)
    n = rng.normal(size=(7, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    table = dict(
        points=INNER * n,
        labels=np.ones((7, 3)),
        region=np.zeros(7, int),
        leg=np.zeros(7, int),
        weights=rng.uniform(0.2, 1, 7),
    )
    free, particular, old_gradient, change = [rng.normal(size=(7, 3, k)) for k in (2, 4, 2, 2)]
    for array in (free, particular, old_gradient, change):
        array -= n[..., None] * np.einsum("pc,pck->pk", n, array)[:, None]
    source = dict(
        table, sheet_current=particular[..., :2], footprint_potential=np.zeros((7, 7, 2))
    )
    source["footprint_potential"][:, 4:7] = old_gradient
    closed = dict(table, closed_current=particular[..., 2:3])
    cap = {"inner_" + k: v for k, v in table.items()}
    cap["inner_cap_current"] = particular[..., 3:]
    old = np.zeros((7, 3, 7))
    old[..., :2] = free
    old[..., 3:] = particular
    old[..., 3:5] += np.cross(n, old_gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
    new = old.copy()
    new[..., 3:5] += np.cross(n, change.transpose(2, 0, 1)).transpose(1, 2, 0)
    cf_change = rng.normal(size=particular.shape)
    cf_change -= n[..., None] * np.einsum("pc,pck->pk", n, cf_change)[:, None]
    if paired:
        new[..., 3:] += cf_change
    R = np.array([[2.0, -0.8, 0.2], [0.8, 1.5, -0.1], [-0.2, 0.1, 1.0]])
    drive = rng.normal(size=(7, 3))
    weights = table["weights"]

    def work(K):
        return np.einsum("pci,pcj,p->ij", K, R @ K, weights), np.einsum(
            "pci,pc,p->i", K, drive, weights
        )

    upper_D, upper_f = rng.normal(size=(7, 7)), rng.normal(size=7)
    D, f = work(old)
    h = dict(
        D=D + upper_D,
        f=f + upper_f,
        coordinates=np.eye(2),
        lifting=np.eye(2),
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(1),
        trial_lower_interface_intervals=np.array(1),
        trial_projection=np.empty((0, 0)),
    )
    monkeypatch.setattr(prepare, "chart_quadrature", lambda *a, **kw: table)
    monkeypatch.setattr(prepare, "interpolate_lower_sources", lambda x, *a: x)
    monkeypatch.setattr(prepare, "lower_potential_endpoints", lambda *a: None)
    monkeypatch.setattr(prepare, "lower_surface_jacobian", lambda *a: np.zeros((7, 2, 3)))
    monkeypatch.setattr(
        prepare, "interpolate_lower_potential_gradient", lambda *a, **kw: old_gradient + change
    )
    if paired:
        h["lower_current_values"] = np.empty(0)
        monkeypatch.setattr(
            prepare,
            "lower_scalar_source",
            lambda h, source, kind="lifting": (
                particular + cf_change if kind == "current" else old_gradient + change,
                table,
                {},
            ),
        )
        monkeypatch.setattr(
            prepare, "interpolate_lower_potential_gradient", lambda values, *a, **kw: values
        )
    monkeypatch.setattr(prepare, "potential_boundary_modes", lambda *a, **kw: free)
    monkeypatch.setattr(prepare, "igrf_snapshot", lambda: None)
    monkeypatch.setattr(
        prepare, "boundary_electric", lambda field, points, K, **kw: (K, R @ K, drive)
    )
    actual_D, actual_f = prepare.lower_work_change(
        h, dict(lower_order=1, lower_longitudes=7), {}, source, closed, cap
    )
    expected_D, expected_f = work(new)
    np.testing.assert_allclose(actual_D, expected_D + upper_D, atol=2e-14)
    np.testing.assert_allclose(actual_f, expected_f + upper_f, atol=2e-14)


@pytest.mark.parametrize("cap_coordinate", [None, "mu", "angle"])
def test_saved_scalar_source_contracts_values_slopes_and_common_traces(
    monkeypatch, tmp_path, cap_coordinate
):
    """State contraction must preserve the exact interpolation rule."""
    from experiments.igrf.scalar_sources import lower_scalar_source

    rng = np.random.default_rng(128)
    h = {
        f"lower_source_{k}": rng.normal(size=(7, 3)) for k in ("points", "labels", "region", "leg")
    }
    if cap_coordinate is not None:
        h["lower_source_cap_coordinate"] = np.array(cap_coordinate)
    amplitude = rng.normal(size=(4, 2))
    for kind in ("current", "lifting"):
        h[f"lower_{kind}_values"] = rng.normal(size=(7, 4))
        h[f"lower_{kind}_slopes"] = rng.normal(size=(7, 4))
        h[f"lower_{kind}_endpoints"] = rng.normal(size=(2, 2, 2, 6, 4))
        h[f"lower_{kind}_footprint_derivatives"] = rng.normal(size=(2, 2, 6, 4))
        path = tmp_path / f"{kind}.npz"
        np.savez(path, **h)
        with np.load(path) as data:
            # Diagnostic/energy readers load source data without the
            # large H/D arrays. Representation metadata must follow it.
            restored = {
                k: data[k] for k in data.files if k.startswith(("lower_source_", f"lower_{kind}_"))
            }
        values, grid, parameters = lower_scalar_source(
            restored, {}, kind=kind, amplitudes=amplitude
        )
        np.testing.assert_array_equal(values, h[f"lower_{kind}_values"] @ amplitude)
        np.testing.assert_array_equal(
            parameters["mu_derivatives"], h[f"lower_{kind}_slopes"] @ amplitude
        )
        np.testing.assert_array_equal(
            parameters["footprint_derivatives"],
            h[f"lower_{kind}_footprint_derivatives"] @ amplitude,
        )
        np.testing.assert_array_equal(
            parameters["endpoint_values"], h[f"lower_{kind}_endpoints"] @ amplitude
        )
        np.testing.assert_array_equal(grid["labels"], h["lower_source_labels"])
        assert parameters.get("cap_coordinate", "mu") == (cap_coordinate or "mu")


def test_scalar_footprint_flux_uses_degenerate_chart_curvature(geometry, monkeypatch):
    """Cartesian scalars have known traces on both degenerate charts."""
    from experiments.igrf.scalar_sources import lower_footprint_derivatives
    from scripts.tools.check_igrf_boundary_work import lower_potential_endpoints

    # Source interpolation uses Gauss nodes in mu. The endpoint-graded
    # rule is only an integration rule, not this interpolation grid.
    source = chart_quadrature(geometry, "inner", order=20, longitudes=16, coordinate="dipole_mu")
    n = source["points"] / INNER
    v = np.array([0.3, 0, 1.0])
    scalar = (n @ v)[:, None]
    gradient = ((v - n * (n @ v)[:, None]) / INNER)[..., None]
    endpoints = lower_potential_endpoints(scalar, source)
    actual = lower_footprint_derivatives(
        geometry, source, gradient, endpoints, np.zeros((2, 1, 1))
    )
    phi = np.unique(source["labels"][:, 1])
    k = INNER / OUTER
    c = np.sqrt(1 - k)
    expected = np.empty_like(actual)
    for leg, sign in enumerate((1, -1)):
        expected[0, leg, :, 0] = sign * c - 0.3 * c * c / np.sqrt(k) * np.cos(phi)
        expected[1, leg, :, 0] = sign * k / c - 0.3 * np.sqrt(k) * np.cos(phi)
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_lifting_factorization_retains_all_current_columns(monkeypatch):
    """The physical profile factorization is an exact map, not a fit."""
    from experiments.igrf.scalar_sources import lower_lifting_columns

    rng = np.random.default_rng(612)
    profile = np.array([2 / 3, -1 / 2, -1 / 6, 0])
    cap = rng.normal(size=(2, 25, 8))
    lifting = np.vstack(
        ((profile[None, :, None, None] * cap[:, None]).reshape(200, 8), rng.normal(size=(50, 8)))
    )
    source = dict(footprint_potential=rng.normal(size=(13, 7, 250)))
    fields, coordinates = lower_lifting_columns(dict(lifting=lifting), source)
    np.testing.assert_allclose(
        fields @ coordinates, source["footprint_potential"][:, 3:7] @ lifting, atol=4e-14
    )


def test_conforming_lifting_moments_match_global_spherical_projection(geometry, monkeypatch):
    """A smooth quadrupole has the same moments on either grid."""
    from experiments.igrf.scalar_sources import lifting_moments

    source = chart_quadrature(geometry, "inner", order=8, longitudes=16, coordinate="dipole_mu")
    n = source["points"] / INNER
    values = n[:, 2] ** 2 + n[:, 0] ** 2 - n[:, 1] ** 2
    basis = SHBasis(4, 4, legendre_method="scipy")
    # Independent global GL rule, with no field-line chart or source
    # interpolation. Include a constant gauge in a second column.
    z, w = roots_legendre(12)
    phi = np.arange(24) * 2 * np.pi / 24
    z, phi = np.broadcast_arrays(z[:, None], phi)
    sine = np.sqrt(1 - z**2)
    points = INNER * np.column_stack(
        ((sine * np.cos(phi)).ravel(), (sine * np.sin(phi)).ravel(), z.ravel())
    )
    weights = np.repeat(w, 24) * (2 * np.pi * INNER**2 / 24)
    Y = spherical_arrays(points, basis, include_gradient=False)[2]
    n = points / INNER
    exact = n[:, 2] ** 2 + n[:, 0] ** 2 - n[:, 1] ** 2
    norm = INNER**2 * 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    expected = (Y.T @ (weights * exact)) / norm
    actual = lifting_moments(
        np.column_stack((values, values + 7)),
        source,
        geometry,
        basis,
        order=16,
        longitudes=32,
        intervals=2,
    )
    np.testing.assert_allclose(actual, np.column_stack((expected, expected)), atol=2e-8)


def test_complete_sheet_toroidal_ribbon_obeys_ampere_ring_law(geometry, monkeypatch):
    """A latitude ring has an exact toroidal field on each side."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from ribbon_components import sheet_toroidal_ribbon

    radius, longitude = (INNER + OUTER) / 2, 0.3
    sheet = tube_sheet_geometry(geometry["cap"])
    labels = np.array([[0.0, 0.0, np.sqrt((OUTER - radius) / (OUTER - INNER))]])
    source = tube_jacobian(geometry["cap"], labels)[0][0, 0]
    theta0 = np.arccos(source[2] / radius)
    theta = theta0 + np.array([-0.12, 0.17])
    points = radius * np.column_stack(
        (np.sin(theta) * np.cos(longitude), np.sin(theta) * np.sin(longitude), np.cos(theta))
    )
    areas = np.zeros((2, 1, 2, 3))
    areas[np.arange(2), 0, np.arange(2)] = [-np.sin(longitude), np.cos(longitude), 0]
    amplitudes = np.array([[[1.0]], [[0.0]]])
    result, error = sheet_toroidal_ribbon(
        sheet, points[:, None], areas, amplitudes, [16, 32], longitude
    )
    F = np.real(np.sum(sheet["flux"]))
    # The Green inverse subtracts the spherical mean of this single
    # unbalanced test ring. Physical combinations cancel that mean.
    expected = F / (radius * np.sin(theta)) * ((theta > theta0) - (1 - np.cos(theta)) / 2)
    np.testing.assert_allclose(result[0, :, 0], expected, rtol=2e-7, atol=2e-10)
    assert error < 2e-9 * np.max(abs(expected))


def test_complete_volume_toroidal_field_recovers_dipole_current(geometry, monkeypatch):
    """For j=B_dipole, B_tor=sin(theta)/r² in azimuthal direction."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from ribbon_components import volume_toroidal_ribbon

    labels = np.array([[0.8, 0.4, 0.65]])
    points = tube_jacobian(geometry["closed"], labels)[0]
    radius = np.linalg.norm(points[0, 0])
    areas = np.zeros((1, 2, 2, 3))
    areas[0, np.arange(2), np.arange(2)] = [-np.sin(0.4), np.cos(0.4), 0]
    # Cap (P0+P1)/(2*t)=1. Both regions carry identical alpha=1.
    amplitudes = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0])[:, None]
    result = volume_toroidal_ribbon(
        geometry,
        "closed",
        labels,
        points,
        areas,
        amplitudes,
        [1, 8],
        radial_degree=1,
        longitude_degree=0,
        order=24,
    )
    expected = np.sqrt(1 - (points[0, :, 2] / radius) ** 2) / radius**2
    np.testing.assert_allclose(
        result[:, :, 0], np.broadcast_to(expected, (3, 2)), rtol=2e-6, atol=2e-8
    )


def test_current_test_boundary_work_retains_hall_and_drive(monkeypatch):
    """Bilinear work is not the polarization of dissipated power."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    import trace_checks as check

    weights = np.array([0.3, 0.7])
    monkeypatch.setattr(
        check, "boundary_rule", lambda *a, **k: dict(points=np.ones((2, 3)), weights=weights)
    )
    monkeypatch.setattr(
        check,
        "boundary_load",
        lambda basis, coefficients, points: np.broadcast_to(
            coefficients, (len(points), *coefficients.shape)
        ),
    )
    monkeypatch.setattr(check, "igrf_snapshot", lambda: None)
    resistance = np.array([[2.0, -3.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    forcing = np.array([0.15, 0.2, 0.0])

    def law(field, points, load, **kwargs):
        return load, resistance @ load, np.broadcast_to(forcing, points.shape)

    monkeypatch.setattr(check, "boundary_electric", law)
    load = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    h = dict(
        times=np.array([0.0, 1.0]),
        state=np.array([[1.0, 2.0], [2.0, -1.0]]),
        rate=np.ones((2, 2)),
        H=np.eye(2),
        D=2 * load.T @ resistance @ load,
        f=2 * load.T @ forcing,
        coordinates=np.empty((0, 0)),
        energy_degree=1,
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.eye(1),
        boundary_trace_coefficients=np.stack((load, load)),
    )
    tests = np.array([[1.0, -0.5], [0.0, 2.0]])
    options = dict(closed_degree=3, closed_longitude_degree=12)
    result = check.boundary_work_checks(h, options, {}, [4], 8, test_amplitudes=tests)[0]
    expected = (load @ tests).T @ (
        resistance @ load @ h["state"].T + forcing[:, None] * check.drive_amplitude(h["times"])
    )
    np.testing.assert_allclose(result["inner_test_work"], expected)
    np.testing.assert_allclose(result["upper_test_work"], expected)
    original = check.boundary_work_checks(h, options, {}, [4], 8)[0]
    for name in ("inner_loss", "upper_loss", "inner_drive_work", "upper_drive_work"):
        np.testing.assert_array_equal(result[name], original[name])
    work_only = check.boundary_work_checks(
        {key: value for key, value in h.items() if key not in ("H", "rate")},
        options,
        {},
        [4],
        8,
        check_energy=False,
    )[0]
    for name in ("inner_loss", "upper_loss", "inner_drive_work", "upper_drive_work"):
        np.testing.assert_array_equal(work_only[name], original[name])
    assert "relative_balance_with_assembled_energy" not in work_only
    # Keep signed moment information as well as norms: changing the
    # spatial pattern must remain distinguishable from cancellation.
    curl = np.array([[0.2, -0.5], [-0.1, 0.3], [0.4, -0.6]])
    rate = np.array([[0.0, 0.7], [0.0, -0.2], [0.0, 0.3]])
    monkeypatch.setattr(check, "surface_curl_coefficients", lambda *args: curl)
    measured = check.boundary_work_checks(
        h, options, {}, [4], 8, normal_rates=dict(inner=rate, upper=rate)
    )[0]
    for domain in ("inner", "upper"):
        np.testing.assert_array_equal(measured[domain + "_weak_fields"]["normal_rate"], rate)
        np.testing.assert_array_equal(measured[domain + "_weak_fields"]["electric_curl"], curl)
        expected = np.linalg.norm((rate + curl)[:, 1]) / np.linalg.norm(rate[:, 1])
        assert measured[domain + "_weak_faraday"][0][
            "relative_defect_to_full_dynamic_rate"
        ] == pytest.approx(expected)


def test_independent_volume_gram_retains_off_diagonal_current_pairings(monkeypatch):
    """A polynomial toroidal field has an elementary volume integral."""
    import experiments.igrf.energy_checks as check

    basis = SHBasis(2, 2, legendre_method="scipy")
    ell = np.asarray(basis.n)
    amplitudes = np.random.default_rng(341).normal(size=(len(ell), 5))
    current = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=np.stack(
            (np.stack((amplitudes, np.zeros_like(amplitudes), np.zeros_like(amplitudes))),)
        ),
    )
    # jr is constant; Bdf=-r*jr/[l(l+1)], Br=Bcf=0.
    actual = check.magnetic_volume_gram(
        current, np.zeros_like(amplitudes), np.zeros_like(amplitudes), order=12, green_order=12
    )
    weight = 4 * np.pi / (2 * ell + 1) / (ell * (ell + 1)) * (OUTER**5 - INNER**5) / 5
    expected = amplitudes.T @ (weight[:, None] * amplitudes)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    # Different test/state coefficients must commute with integration.
    transform = np.random.default_rng(93).normal(size=(5, 3))
    reduced = dict(current, coefficients=current["coefficients"] @ transform)
    paired = check.magnetic_volume_gram(
        reduced, np.zeros((len(ell), 3)), np.zeros((len(ell), 3)), order=12, green_order=12
    )
    np.testing.assert_allclose(paired, transform.T @ expected @ transform, rtol=2e-14)
    # A full-source form REPLACES the finite toroidal contribution.
    # Potential and potential/current cross terms stay untouched.
    jump = amplitudes * 0.2
    upper = amplitudes * -0.1
    original = check.magnetic_volume_gram(current, jump, upper, order=12, green_order=12)
    complete = check.magnetic_volume_gram(
        current, jump, upper, order=12, green_order=12, toroidal_gram=1.37 * expected
    )
    np.testing.assert_allclose(complete, original + 0.37 * expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("degree,order", [(8, 5), (50, 50)])
def test_residual_localization_retains_all_geographic_orders(monkeypatch, degree, order):
    """A single harmonic has one order band and exact Parseval norm."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from lower_equation import residual_distribution

    basis = SHBasis(degree, degree, legendre_method="scipy")
    select = np.flatnonzero((np.asarray(basis.n) == degree) & (np.asarray(basis.m) == order))[0]
    coefficients = np.zeros((basis.coefficient_count, 3))
    coefficients[select] = [0.2, -0.5, 0.7]
    original = coefficients.copy()
    phi = np.arange(256) * 2 * np.pi / 256
    equator = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    result = residual_distribution(basis, coefficients, {"equator": equator}, 2)
    np.testing.assert_array_equal(coefficients, original)
    np.testing.assert_allclose(result["parseval_relative_error"], 0, atol=3e-13)
    bands = result["geographic_order_bands"]
    assert sum(row["post_initial_squared_defect_fraction"] for row in bands) == pytest.approx(1)
    selected = next(
        row for row in bands if row["geographic_orders"][0] <= order <= row["geographic_orders"][1]
    )
    assert selected["post_initial_squared_defect_fraction"] == pytest.approx(1)


@pytest.mark.parametrize("conforming", [False, True])
def test_contracted_lower_green_gram_retains_off_diagonal_pairings(
    geometry, monkeypatch, conforming, tmp_path
):
    """Native dipoles have an exact complete free-space energy form."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    import surface_energy_check as check

    h = dict(
        energy_degree=1,
        coordinates=np.empty((0, 0)),
        lifting=np.empty((0, 0)),
        lower_jump=-1.5 * INNER * np.eye(3),
        lower_remainder_moments=np.empty((3, 0)),
        trial_lower_potential_degree=1,
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_projection=np.empty((3, 0)),
        trial_lower_interface_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=1,
    )
    if conforming:
        h["lower_lifting_interpolation"] = "conforming-scalar"
    source = chart_quadrature(geometry, "inner", order=4, longitudes=8, coordinate="dipole_mu")
    source["footprint_potential"] = np.empty((len(source["points"]), 7, 0))
    amplitudes = np.random.default_rng(434).normal(size=(3, 5))
    exact = 2 * np.pi * INNER**3 * amplitudes.T @ amplitudes
    gram, pairing, flux = check.lower_green_gram(
        h,
        geometry,
        source,
        amplitudes,
        order=4,
        longitudes=8,
        near_order=8,
        split_harmonics=True,
        checkpoint_dir=tmp_path,
        provenance={"manufactured": "native-dipole"},
    )
    # Native harmonics are exact; the singular remainder is zero.
    # Raw Green quadrature has its own convergence tests below.
    np.testing.assert_allclose(gram, exact, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(pairing, 0, atol=3e-14)
    np.testing.assert_allclose(flux, 0, atol=3e-14)
    resumed = check.lower_green_gram(
        h,
        geometry,
        source,
        amplitudes,
        order=4,
        longitudes=8,
        near_order=8,
        split_harmonics=True,
        checkpoint_dir=tmp_path,
        provenance={"manufactured": "native-dipole"},
    )
    for original, restored in zip((gram, pairing, flux), resumed, strict=True):
        np.testing.assert_array_equal(restored, original)
    with pytest.raises(ValueError, match="Checkpoint inputs/code differ"):
        check.lower_green_gram(
            h,
            geometry,
            source,
            2 * amplitudes,
            order=4,
            longitudes=8,
            near_order=8,
            split_harmonics=True,
            checkpoint_dir=tmp_path,
            provenance={"manufactured": "native-dipole"},
        )


@pytest.mark.parametrize("conforming", [False, True])
def test_complete_lower_ribbon_replacement_preserves_a_native_field(
    monkeypatch, geometry, conforming
):
    """Replacing an already exact continuation must change no ribbon."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    import trace_projection_check as control

    h = dict(
        energy_degree=1,
        times=np.array([0.0, 1.0]),
        rate=np.array([[0.0, 0.0, 0.0], [1.0, 0.2, -0.3]]),
        coordinates=np.empty((0, 0)),
        lifting=np.empty((0, 0)),
        lower_jump=-1.5 * INNER * np.eye(3),
    )
    if conforming:
        h["lower_lifting_interpolation"] = "conforming-scalar"
    source = chart_quadrature(geometry, "inner", order=4, longitudes=8, coordinate="dipole_mu")
    source["footprint_potential"] = np.empty((len(source["points"]), 7, 0))
    trial = dict(
        lower_potential_degree=1,
        upper_interface_start=3,
        upper_potential_coordinates=np.empty((0, 0)),
        projection=np.empty((3, 0)),
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=1,
    )
    row = dict(region="cap", angle=0.4, longitude=0.7, leg=0, degree=1)
    checks = dict(
        ribbons=[
            dict(
                row,
                ribbon_order=12,
                ribbon_flux_rate=np.zeros((2, 2)).tolist(),
                endpoint_covector_difference=np.zeros((2, 2)).tolist(),
            )
        ],
        boundaries=[dict(row, lower=True, electric=[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])],
    )
    coarse, result = control.lower_ribbon_control(h, trial, geometry, checks, [12, 24], source)
    np.testing.assert_allclose(
        result["complete_lower_potential_flux_rate"],
        result["harmonic_lower_potential_flux_rate"],
        atol=3e-6,
        rtol=1e-5,
    )
    assert result["manufactured_harmonic_max_error"] < 3e-6
    assert (
        result["manufactured_harmonic_max_error"]
        < 0.25 * coarse["manufactured_harmonic_max_error"]
    )


def test_surface_energy_harmonic_split_retains_every_cross_term(monkeypatch):
    """Allow arbitrary overlap with the subtraction polynomial."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    assemble = runpy.run_path(str(directory / "surface_energy.py"))["harmonic_split_gram"]
    degrees = np.array([1, 2, 2, 3, 4, 5])
    norm = INNER**2 * 4 * np.pi / (2 * degrees + 1)
    metric = norm * degrees * (degrees + 1) / (INNER * (2 * degrees + 1))
    rng = np.random.default_rng(31)
    polynomial = rng.normal(size=(len(degrees), 7))
    remainder = rng.normal(size=(len(degrees), 3))
    active = np.array([1, 4, 6])
    actual = assemble(
        polynomial,
        degrees,
        norm[:, None] * remainder,
        remainder.T @ (metric[:, None] * remainder),
        active,
    )
    complete = polynomial.copy()
    complete[:, active] += remainder
    np.testing.assert_allclose(actual, complete.T @ (metric[:, None] * complete), atol=2e-14)


def test_smooth_moment_refinement_preserves_the_singular_remainder(monkeypatch):
    """Replace cross quadrature, not a residual-dependent matrix row."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    assemble = runpy.run_path(str(directory / "surface_energy.py"))["harmonic_split_gram"]
    replace = runpy.run_path(str(directory / "surface_moments.py"))["replace_harmonic_moments"]
    ell = np.array([1, 2, 3])
    rng = np.random.default_rng(18)
    polynomial = rng.normal(size=(3, 7))
    polynomial[:, :3] += 3 * np.eye(3)
    active = np.array([3, 5, 6])
    old_moments, new_moments = rng.normal(size=(2, 3, 3))
    remainder = rng.normal(size=(5, 3))
    remainder = remainder.T @ remainder
    old = assemble(polynomial, ell, old_moments, remainder, active)
    expected = assemble(polynomial, ell, new_moments, remainder, active)
    actual, recovered = replace(old, polynomial, ell, active, new_moments)
    np.testing.assert_allclose(recovered, old_moments, atol=2e-14)
    np.testing.assert_allclose(actual, expected, atol=2e-14)


def test_smooth_remainder_moments_remove_native_fields_and_scalar_gauge(monkeypatch, geometry):
    """An exact native lifting leaves no harmonic cross remainder."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "surface_energy.py"))["lower_remainder_moments"]
    basis = SHBasis(1, 1, legendre_method="scipy")
    h = dict(
        energy_degree=1,
        trial_lower_potential_degree=1,
        trial_lower_interface_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=2,
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_projection=np.empty((3, 0)),
        coordinates=np.ones((1, 1)),
        lifting=np.ones((1, 1)),
        lower_jump=np.column_stack((-1.5 * INNER * np.eye(3), np.array([1, 0, 0]))),
    )

    def exact_native_source(values, source, target):
        Y = spherical_arrays(target["points"], basis, include_gradient=False)[2]
        return Y[:, :1] + 7.0

    monkeypatch.setitem(integrate.__globals__, "interpolate_lower_sources", exact_native_source)
    actual = integrate(
        h, geometry, dict(footprint_potential=np.zeros((1, 7, 1))), order=4, longitudes=8
    )
    np.testing.assert_allclose(actual, 0, atol=2e-14)


@pytest.mark.parametrize("conforming", [False, True])
def test_direct_lower_normal_includes_current_tied_potential(monkeypatch, geometry, conforming):
    """A manufactured lifting is magnetic potential, not omitted FAC."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    check = runpy.run_path(str(directory / "trace_projection_check.py"))["lower_normal_control"]
    basis = SHBasis(1, 1, legendre_method="scipy")
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=2,
        upper_interface_start=3,
        upper_potential_coordinates=np.empty((0, 0)),
        projection=np.empty((3, 0)),
    )
    rate = np.zeros((2, 4))
    rate[:, -1] = [1, 2]
    jump = np.zeros((3, 4))
    jump[0, -1] = 1
    h = dict(
        energy_degree=1,
        rate=rate,
        times=np.array([0, 1]),
        coordinates=np.ones((1, 1)),
        lifting=np.ones((1, 1)),
        lower_jump=jump,
    )
    source = np.zeros((1, 7, 1))
    source[:, 3] = 1

    def exact_lifting(values, source, labels, regions, legs):
        points = np.empty((len(labels), 3))
        for region in np.unique(regions):
            selected = regions == region
            x = tube_jacobian(geometry["cap" if region else "closed"], labels[selected])[0]
            points[selected] = x[np.arange(len(x)), legs[selected]]
        _, _, Y, G = spherical_arrays(points, basis, include_gradient=values.shape[1] == 4)
        field = Y[:, :1]
        if G is not None:
            field = np.column_stack((field, G[:, :, 0] / INNER))
        return field[..., None] * values[0, 0]

    if conforming:
        h["lower_lifting_interpolation"] = "conforming-scalar"
        table = chart_quadrature(geometry, "inner", order=24, longitudes=8, coordinate="dipole_mu")
        _, _, Y, G = spherical_arrays(table["points"], basis)
        source = np.zeros((len(Y), 7, 1))
        source[:, 3, 0] = Y[:, 0]
        source[:, 4:7, 0] = G[:, :, 0] / INNER
        table["footprint_potential"] = source
    else:
        monkeypatch.setitem(check.__globals__, "evaluate_lower_source_interpolant", exact_lifting)
        table = {"footprint_potential": source}
    point = tube_jacobian(geometry["closed"], np.array([[0.8, 1.3, 1.0]]))[0][:, 0]
    exact = -2 / (3 * INNER) * spherical_arrays(point, basis)[2][0, 0] * rate[:, -1]
    row = dict(
        lower=True,
        degree=1,
        region="closed",
        leg=0,
        angle=0.8,
        longitude=1.3,
        normal_rate=exact,
        electric_curl=-exact,
    )
    result = check(h, trial, geometry, [row], [16], table)[0]
    np.testing.assert_allclose(result["complete_lower_potential_rate"], exact, rtol=2e-5)
    assert result["relative_dynamic_rate_norm"] < 2e-5


@pytest.mark.parametrize(("region", "angle"), [("closed", 1.55), ("cap", 0.05)])
def test_direct_lower_normal_resolves_neighbouring_footprint_panel(
    monkeypatch, geometry, region, angle
):
    """Resolve off-chart near sources without a coincident endpoint."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from trace_projection_check import lower_normal_control

    basis = SHBasis(3, 3, legendre_method="scipy")
    ell, size = np.asarray(basis.n), basis.coefficient_count
    h = dict(
        energy_degree=3,
        times=np.arange(size + 1),
        rate=np.vstack((np.zeros(size), np.eye(size))),
        coordinates=np.empty((0, 0)),
        lifting=np.empty((0, 0)),
        lower_jump=np.diag(-INNER * (2 * ell + 1) / (ell * (ell + 1))),
    )
    trial = dict(
        lower_potential_degree=3,
        upper_interface_start=size,
        upper_potential_coordinates=np.empty((0, 0)),
        projection=np.empty((size, 0)),
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    source = chart_quadrature(geometry, "inner", order=4, longitudes=8, coordinate="dipole_mu")
    source["footprint_potential"] = np.empty((len(source["points"]), 7, 0))
    longitude = 0.7
    points = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))[0][:, 0]
    exact = np.r_[0, spherical_arrays(points, basis, include_gradient=False)[2][0]]
    row = dict(
        lower=True,
        degree=3,
        region=region,
        angle=angle,
        longitude=longitude,
        leg=0,
        normal_rate=exact,
        electric_curl=-exact,
    )
    result = lower_normal_control(h, trial, geometry, [row], [8], source)[0]
    assert result["relative_dynamic_rate_norm"] < 2e-7


def test_near_patch_normal_action_converges_to_spherical_harmonic_trace(monkeypatch, geometry):
    """Resolve the source singularity without changing the field."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    action = runpy.run_path(str(directory / "surface_energy.py"))["surface_green_action"]
    basis = SHBasis(2, 2, legendre_method="scipy")
    ell = np.asarray(basis.n)
    errors = []
    for order, nv in ((3, 16), (6, 32), (12, 64)):
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=nv,
            coordinate="endpoint_mu",
            radial_intervals=2,
        )
        _, _, values, G = spherical_arrays(rule["points"], basis)

        def evaluate(table):
            return spherical_arrays(table["points"], basis, include_gradient=False)[2]

        normal = action(geometry, rule, values, G / INNER, evaluate, intervals=2, order=order)
        expected = -values * (ell * (ell + 1) / (INNER * (2 * ell + 1)))
        error = np.sqrt(
            np.sum(rule["weights"][:, None] * (normal - expected) ** 2)
            / np.sum(rule["weights"][:, None] * expected**2)
        )
        errors.append(error)
    # Refine BOTH quadratures. With a well-resolved distant rule,
    # freezing the near order merely measures its remaining error.
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 5e-4


def test_longitude_partition_is_smooth_periodic_and_complementary(monkeypatch):
    """Partition quadrature without hard cuts or lost weight."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import longitude_partition

    v = np.linspace(-np.pi, np.pi, 513)
    weight = longitude_partition(v, 0.8)
    np.testing.assert_array_equal(weight + (1 - weight), np.ones_like(v))
    np.testing.assert_allclose(longitude_partition(v + 2 * np.pi, 0.8), weight, atol=3e-15)
    np.testing.assert_array_equal(weight[abs(v) <= 0.4], 1)
    np.testing.assert_array_equal(weight[abs(v) >= 0.8], 0)
    np.testing.assert_array_equal(longitude_partition(v, np.pi), 1)


def test_current_single_layer_converges_to_exact_dipole_energy(monkeypatch, geometry):
    """Recover volume magnetic energy, including cross terms."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import surface_green_action

    vectors = np.array([[1.0, 0.2, -0.3], [-0.4, 1.1, 0.7]])

    def evaluate(table):
        n = table["points"] / INNER
        return np.cross(n[:, None], vectors).transpose(0, 2, 1).reshape(len(n), -1)

    exact = 8 * np.pi * INNER**3 / 9 * (vectors @ vectors.T)
    errors = []
    for order, nv in ((3, 16), (6, 32)):
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=nv,
            coordinate="endpoint_mu",
            radial_intervals=1,
        )
        current = evaluate(rule)
        potential = surface_green_action(
            geometry, rule, current, None, evaluate, intervals=1, order=order, kind="single-layer"
        )
        gram = np.einsum(
            "pci,pcj,p->ij",
            current.reshape(-1, 3, 2),
            potential.reshape(-1, 3, 2),
            rule["weights"],
        )
        errors.append(np.linalg.norm(gram - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0]
    assert errors[1] < 2e-4


def test_single_layer_resolves_rounded_footprint_sources(monkeypatch, geometry):
    """A constant density has potential a, also beside the separator."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import surface_green_action

    rule = chart_quadrature(
        geometry, "inner", order=8, longitudes=32, coordinate="endpoint_mu", radial_intervals=2
    )
    index = np.flatnonzero((rule["region"] == 1) & (rule["leg"] == 1))[0]
    rule["labels"][index, 0] = 2.0471356412219982e-7
    rule["points"][index] = tube_jacobian(geometry["cap"], rule["labels"][index : index + 1])[0][
        0, 1
    ]
    values = np.ones((len(rule["points"]), 1))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        action = surface_green_action(
            geometry,
            rule,
            values,
            None,
            lambda table: np.ones((len(table["points"]), 1)),
            intervals=2,
            order=16,
            kind="single-layer",
            observation_indices=[index],
        )
    np.testing.assert_allclose(action, INNER, atol=0, rtol=3e-6)


def test_normal_control_uses_gradients_of_the_same_scalar(monkeypatch, geometry):
    """Check manufactured harmonic and logarithmic chart derivatives."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from normal_action_control import control_fields

    labels = np.array([[0.31, 0.8, 1.0], [1.25, 2.1, 1.0]])
    step = 2e-5
    for region, name in enumerate(("closed", "cap")):
        for leg in (0, 1):

            def table(q, name=name, leg=leg, region=region):
                points = tube_jacobian(geometry[name], q)[0][:, leg]
                return dict(
                    points=points,
                    labels=q,
                    region=np.full(len(q), region),
                    leg=np.full(len(q), leg),
                )

            values, gradient = control_fields(geometry, table(labels))
            value_only, skipped_gradient = control_fields(
                geometry, table(labels), include_gradient=False
            )
            np.testing.assert_array_equal(value_only, values)
            assert skipped_gradient is None
            jac = tube_jacobian(geometry[name], labels)[1][:, :2, leg]
            for axis in (0, 1):
                difference = 0
                for shift, weight in zip((-2, -1, 1, 2), (1, -8, 8, -1), strict=True):
                    q = labels.copy()
                    q[:, axis] += shift * step
                    difference += weight * control_fields(geometry, table(q))[0] / (12 * step)
                expected = np.einsum("pc,pck->pk", jac[:, axis], gradient)
                np.testing.assert_allclose(difference, expected, atol=5e-10, rtol=5e-9)


def test_selected_green_observations_retain_the_complete_source_rule(
    monkeypatch, geometry, tmp_path
):
    """Probe selection changes neither the sources nor output order."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import surface_green_action

    basis = SHBasis(2, 2, legendre_method="scipy")
    rule = chart_quadrature(
        geometry, "inner", order=2, longitudes=8, coordinate="endpoint_mu", radial_intervals=2
    )
    _, _, values, gradient = spherical_arrays(rule["points"], basis)

    def evaluate(table):
        return spherical_arrays(table["points"], basis, include_gradient=False)[2]

    complete = surface_green_action(
        geometry, rule, values, gradient / INNER, evaluate, intervals=2, order=4
    )
    indices = np.array([len(values) - 1, 3, 19, 0])
    selected = surface_green_action(
        geometry,
        rule,
        values,
        gradient / INNER,
        evaluate,
        intervals=2,
        order=4,
        observation_indices=indices,
        checkpoint_dir=tmp_path,
    )
    np.testing.assert_allclose(selected, complete[indices], rtol=2e-14, atol=2e-14)

    def unexpected_evaluation(table):
        raise AssertionError("A restored longitude must not evaluate its sources again.")

    resumed = surface_green_action(
        geometry,
        rule,
        values,
        gradient / INNER,
        unexpected_evaluation,
        intervals=2,
        order=4,
        observation_indices=indices,
        checkpoint_dir=tmp_path,
    )
    np.testing.assert_array_equal(resumed, selected)


def test_normal_action_resolves_physically_near_nonadjacent_panels(monkeypatch, geometry):
    """Thin footprint panels must not hide nearby sources."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import surface_green_action

    rule = chart_quadrature(
        geometry, "inner", order=12, longitudes=128, coordinate="endpoint_mu", radial_intervals=12
    )
    basis = SHBasis(2, 2, legendre_method="scipy")
    ell = np.asarray(basis.n)
    _, _, values, gradient = spherical_arrays(rule["points"], basis)
    indices = []
    for region, angle in ((0, 1.55), (1, 0.05)):
        for leg in (0, 1):
            candidates = np.flatnonzero((rule["region"] == region) & (rule["leg"] == leg))
            distance = (rule["labels"][candidates, 0] - angle) ** 2
            distance += (rule["labels"][candidates, 1] - 26 * 2 * np.pi / 128) ** 2
            indices.append(candidates[np.argmin(distance)])

    def evaluate(table):
        return spherical_arrays(table["points"], basis, include_gradient=False)[2]

    normal = surface_green_action(
        geometry,
        rule,
        values,
        gradient / INNER,
        evaluate,
        intervals=12,
        order=12,
        observation_indices=indices,
    )
    expected = -values[indices] * (ell * (ell + 1) / (INNER * (2 * ell + 1)))
    relative_error = np.linalg.norm(normal - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert np.max(relative_error) < 2e-5


def test_neighbour_chart_quadrature_resolves_a_near_footprint_wire(monkeypatch, geometry):
    """Use a circular wire to detect missed cross-chart kernels."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from surface_energy import surface_green_action

    rule = chart_quadrature(
        geometry, "inner", order=6, longitudes=32, coordinate="endpoint_mu", radial_intervals=2
    )
    index = np.flatnonzero((rule["region"] == 1) & (rule["leg"] == 0))[0]
    rule["labels"][index] = [0.01, 0, 1]
    rule["points"][index] = tube_jacobian(geometry["cap"], rule["labels"][index : index + 1])[0][
        0, 0
    ]

    def scalar(table):
        return ((table["region"] == 1) & (table["leg"] == 0)).astype(float)[:, None]

    value = scalar(rule)
    normal = surface_green_action(
        geometry,
        rule,
        value,
        np.zeros((len(value), 3, 1)),
        scalar,
        intervals=2,
        order=12,
        observation_indices=[index],
    )[0, 0]
    # Dipole leg 0 is the northern cap. Its unit scalar step carries
    # a clockwise line current at the separating latitude.
    foot = tube_jacobian(geometry["cap"], np.array([[0, 0, 1]]))[0][0, 0]
    rho, z = np.hypot(foot[0], foot[1]), foot[2]
    point = rule["points"][index]

    def wire(phi):
        source = np.array([rho * np.cos(phi), rho * np.sin(phi), z])
        tangent = rho * np.array([-np.sin(phi), np.cos(phi), 0])
        offset = point - source
        return -np.cross(tangent, offset) / (4 * np.pi * np.linalg.norm(offset) ** 3)

    magnetic, _ = quad_vec(wire, -np.pi, np.pi, points=[0], epsabs=1e-9, epsrel=1e-10)
    expected = magnetic @ (point / INNER)
    np.testing.assert_allclose(normal, expected, rtol=0.003)


def test_volume_energy_budget_uses_independent_work_on_the_same_history(monkeypatch):
    """An assembly identity must not conceal boundary-work error."""
    combine = energy_checks.independent_energy_balances
    volume = [dict(degree=12, order=16, energy_rate=[0.0, 3.0, 0.0])]
    boundary = dict(
        history_sha256="one-trajectory",
        times=[0, 1, 2],
        boundary_work=[
            dict(
                order=24,
                longitudes=32,
                inner_loss=[2.0, 3.0, 0.0],
                upper_loss=[1.0, 1.0, 0.0],
                inner_drive_work=[0.0, 0.0, 0.0],
                upper_drive_work=[-3.0, -6.0, 0.0],
            )
        ],
    )
    rows = combine("one-trajectory", [0, 1, 2], volume, boundary)
    assert rows[0]["energy_balance_defect"] == [0.0, 1.0, 0.0]
    assert rows[0]["relative_balance_defect"] == [0.0, 1 / 13, None]
    with pytest.raises(ValueError, match="different trajectories"):
        combine("another-trajectory", [0, 1, 2], volume, boundary)
    with pytest.raises(ValueError, match="different sample times"):
        combine("one-trajectory", [0, 2, 1], volume, boundary)
    with pytest.raises(ValueError, match="sample-time axis"):
        combine("one-trajectory", [0, 1, 2], [dict(volume[0], energy_rate=[0.0])], boundary)
    with pytest.raises(ValueError, match="no integrated work"):
        combine("one-trajectory", [0, 1, 2], volume, dict(boundary, boundary_work=[]))
    boundary["boundary_work"][0]["inner_loss"] = [2.0]
    with pytest.raises(ValueError, match="sample-time axis"):
        combine("one-trajectory", [0, 1, 2], volume, boundary)
    boundary["boundary_work"][0]["inner_loss"] = [2.0, 3.0, float("nan")]
    with pytest.raises(ValueError, match="must be finite"):
        combine("one-trajectory", [0, 1, 2], volume, boundary)


def test_complete_energy_combines_same_trajectory_integrals_without_double_counting(monkeypatch):
    """Non-diagonal forms and independent rates expose cross terms."""
    combine = energy_checks.complete_lower_energy_results
    h = dict(
        times=[0, 1, 5],
        state=np.array([[1.0, 0.3], [0.5, 1.0], [0.4, -0.2]]),
        rate=np.array([[0.1, 0.2], [-0.3, 0.1], [0.2, 0.4]]),
        energy_degree=1,
        lower_jump=np.array([[0.2, 0.1], [0.3, -0.2], [-0.1, 0.15]]),
        H=np.array([[6.0, 0.7], [0.7, 4.0]]),
        lower_free_space_gram=np.array([[2.0, 0.1], [0.1, 1.0]]),
    )
    finite = np.array([[5.0, 0.8], [0.8, 3.0]])
    lower = np.array([[2.2, 0.25], [0.25, 1.1]])
    harmonic = h["lower_jump"].T @ h["lower_jump"] * (INNER * 8 * np.pi / 9)

    def integrals(matrix):
        return dict(
            energy=np.einsum("ti,ij,tj->t", h["state"], matrix, h["state"]) / 2,
            energy_rate=np.einsum("ti,ij,tj->t", h["state"], matrix, h["rate"]),
        )

    volume_report = dict(
        history_sha256="one-trajectory",
        times=h["times"],
        results=[dict(degree=1, order=8, **integrals(finite))],
    )
    lower_report = dict(
        history_sha256="one-trajectory",
        times=h["times"],
        original_lower_energy_representation="surface-green",
        options=dict(near_order=12, order=4),
        **integrals(h["H"] - h["lower_free_space_gram"] + lower),
    )
    result = combine(h, "one-trajectory", volume_report, lower_report)[0]
    for quantity, expected in integrals(finite + lower - harmonic).items():
        np.testing.assert_allclose(result[quantity], expected, rtol=2e-15)
    for report in (volume_report, lower_report):
        report["history_sha256"] = "different-trajectory"
        with pytest.raises(ValueError, match="different trajectories"):
            combine(h, "one-trajectory", volume_report, lower_report)
        report["history_sha256"] = "one-trajectory"
        report["times"] = [0, 2, 5]
        with pytest.raises(ValueError, match="different sample times"):
            combine(h, "one-trajectory", volume_report, lower_report)
        report["times"] = h["times"]
    volume_report["results"][0]["degree"] = 2
    with pytest.raises(ValueError, match="Volume cutoff"):
        combine(h, "one-trajectory", volume_report, lower_report)
    lower_report["original_lower_energy_representation"] = "harmonic"
    with pytest.raises(ValueError, match="surface-Green"):
        combine(h, "one-trajectory", volume_report, lower_report)


def test_covariant_ring_curl_has_the_physical_sign_and_area(monkeypatch):
    """A potential gradient adds no curl to a known azimuthal flow."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    curl_on_ring = runpy.run_path(str(directory / "source_boundary_rings.py"))[
        "surface_curl_on_ring"
    ]
    radius, angle = 1.7, 1.1
    longitude = (np.arange(32) + 0.37) * 2 * np.pi / 32
    area = np.full(32, radius**2 * np.sin(angle))
    errors = []
    for step in (0.05, 0.025):
        theta = angle + step * np.array([0, -2, -1, 1, 2])
        # E = grad(sin(theta)*cos(3*phi)) + sin(theta)*e_phi.
        ea = np.cos(theta)[None] * np.cos(3 * longitude)[:, None]
        ev = (
            -3 * np.sin(theta)[None] * np.sin(3 * longitude)[:, None]
            + radius * np.sin(theta)[None] ** 2
        )
        density, curl = curl_on_ring(np.stack((ea, ev), axis=-1), area, step)
        np.testing.assert_allclose(density, area * curl, rtol=2e-15)
        errors.append(np.linalg.norm(curl - 2 * np.cos(angle) / radius) / np.sqrt(len(curl)))
    assert errors[1] < errors[0] / 15
    assert errors[1] < 2e-7


def test_observation_rule_resolves_quadratic_harmonic_products(geometry):
    """Energy quadrature must resolve products of the fields."""
    basis = SHBasis(32, 32, min_degree=32, legendre_method="scipy")
    column = basis.cosine_index_pairs.index((32, 32))
    exact = INNER**2 * 4 * np.pi / 65
    norms = []
    for longitudes in (64, 128):
        table = chart_quadrature(
            geometry,
            "inner",
            order=24,
            longitudes=longitudes,
            coordinate="endpoint_mu",
            radial_intervals=4,
        )
        value = spherical_arrays(table["points"], basis, include_gradient=False)[2][:, column]
        norms.append(table["weights"] @ value**2)
    # The old 64-longitude rule samples cos(32*phi)^2 at its maxima.
    # All those points are correct; their energy quadrature aliases.
    np.testing.assert_allclose(norms[0], 2 * exact, rtol=2e-9)
    np.testing.assert_allclose(norms[1], exact, rtol=2e-9)


def test_energy_action_pairing_removes_only_scalar_gauges(monkeypatch):
    """Unequal weights and nonzero magnetic flux do not hide a gauge."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    pairing = runpy.run_path(str(directory / "energy_action_check.py"))["scalar_normal_pairing"]
    weights = np.array([1, 2, 3, 2.0])
    normal = np.array([1, -3, 0.5, 2.0])
    values = np.array([[0, 4], [1, 2], [-2, -2], [3, 0.0]])
    expected = -(weights * normal) @ (values - weights @ values / weights.sum())
    np.testing.assert_allclose(pairing(values, normal, weights), expected, atol=2e-15)
    np.testing.assert_allclose(
        pairing(values + np.array([2**40, -(2**39)]), normal, weights), expected, atol=2e-15
    )
    assert weights @ normal != 0  # The diagnostic never repairs this flux.


def test_harmonic_subtraction_preserves_mixed_energy_action(monkeypatch):
    """Integrate smooth modes by reciprocity, without filtering."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    pairing = runpy.run_path(str(directory / "energy_action_check.py"))["scalar_normal_pairing"]
    rule = runpy.run_path(str(directory / "trace_loads.py"))["boundary_rule"](
        {}, lower=True, order=16, longitudes=32
    )
    basis = SHBasis(6, 6, legendre_method="scipy")
    ell = np.asarray(basis.n)
    Y = spherical_arrays(rule["points"], basis, include_gradient=False)[2]
    multiplier = -ell * (ell + 1) / (INNER * (2 * ell + 1))
    metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    rng = np.random.default_rng(731)
    w = rng.normal(size=len(ell))
    s = rng.normal(size=(len(ell), 4))
    # p is deliberately NOT the orthogonal projection of s.
    p = rng.normal(size=(len(ell), 4))
    p[ell > 3] = 0
    normal = Y @ (multiplier * w)
    actual = pairing(Y @ (s - p), normal, rule["weights"])
    for k in range(4):
        actual[k] += pairing((Y @ w)[:, None], Y @ (multiplier * p[:, k]), rule["weights"])[0]
    np.testing.assert_allclose(actual, (metric * w) @ s, atol=8e-14, rtol=2e-14)


@pytest.mark.parametrize(("region", "angle", "leg"), [("closed", 1.3, 0), ("cap", 0.15, 1)])
def test_source_conforming_potential_energy_uses_all_physical_patches(
    geometry, monkeypatch, region, angle, leg
):
    """Check both legs and chart measures with an exact dipole."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    basis = SHBasis(1, 1, legendre_method="scipy")
    x = tube_jacobian(geometry[region], np.array([[angle, 2.4, 1.0]]))[0][:, leg]
    factor = -3 * INNER / 2
    value = factor * spherical_arrays(x, basis)[2][0]
    exact = (np.outer(value, value) / 15 + factor**2 * np.eye(3) / 5) / INNER
    errors = []
    for order in (8, 16):
        actual = next(
            integrate(
                geometry,
                trial,
                np.empty((3, 0)),
                np.eye(3),
                [(region, angle, 2.4, leg)],
                order=order,
                energy_density=True,
            )
        )[2]
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0] / 50
    assert errors[1] < 2e-7


@pytest.mark.parametrize("normal_form", ["scalar", "gradient"])
def test_source_energy_includes_scalar_lifting_cross_terms_and_gauges(
    geometry, monkeypatch, normal_form
):
    """Independent dipole fields add before either Green integral."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    basis = SHBasis(1, 1, legendre_method="scipy")
    free, lifting = np.random.default_rng(389).normal(size=(2, 3, 2))
    total = free + lifting
    gauge = np.array([7.0, -3.0])
    factor = -3 * INNER / 2
    derivative_requests = []

    def scalar_lifting(table, *, include_gradient):
        derivative_requests.append(include_gradient)
        _, _, Y, G = spherical_arrays(table["points"], basis, include_gradient=include_gradient)
        return factor * (Y @ lifting) + gauge, (
            factor / INNER * (G @ lifting) if include_gradient else None
        )

    probes = [("closed", 1.3, 2.4, 0), ("cap", 0.15, 2.4, 1)]
    expected = list(
        integrate(
            geometry,
            trial,
            np.empty((3, 0)),
            total,
            probes,
            order=16,
            energy_density=True,
            normal_form=normal_form,
        )
    )
    actual = list(
        integrate(
            geometry,
            trial,
            np.empty((3, 0)),
            free,
            probes,
            order=16,
            energy_density=True,
            normal_form=normal_form,
            scalar_lifting=scalar_lifting,
        )
    )
    for (value, normal, density), (expected_value, expected_normal, expected_density) in zip(
        actual, expected, strict=True
    ):
        np.testing.assert_allclose(value, expected_value + gauge, atol=3e-14)
        np.testing.assert_allclose(normal, expected_normal, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(density, expected_density, atol=2e-12, rtol=2e-12)
        exact_density = (
            np.outer(expected_value, expected_value) / 15 + factor**2 * total.T @ total / 5
        ) / INNER
        np.testing.assert_allclose(density, exact_density, atol=2e-6, rtol=2e-6)
    assert True in derivative_requests
    if normal_form == "scalar":
        assert False in derivative_requests


@pytest.mark.parametrize("radius", [0.7, 1.0, 4.3])
def test_harmonic_energy_tail_bound_retains_cross_terms(monkeypatch, radius):
    """Harmonic mixtures obey both Parseval tail inequalities."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from potential_energy_quadrature import harmonic_energy_tail_bound

    ell = np.arange(1, 18)
    coefficients = np.random.default_rng(728).normal(size=(len(ell), 3))
    scalar = coefficients.T @ ((radius**2 * 4 * np.pi / (2 * ell + 1))[:, None] * coefficients)
    gradient = coefficients.T @ (
        (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None] * coefficients
    )
    magnetic = coefficients.T @ (
        (radius * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2)[:, None] * coefficients
    )
    # Both tails subtract finite sums; scale roundoff by the full Gram.
    roundoff = 32 * np.finfo(float).eps * np.linalg.norm(magnetic)
    for count in (2, 8, 16):
        partial, upper, scalar_tail, gradient_tail = harmonic_energy_tail_bound(
            coefficients[:count], ell[:count], scalar, gradient, radius=radius
        )
        tail = magnetic - partial
        assert np.all(np.diag(tail) <= upper + roundoff)
        assert np.all(abs(tail) <= np.sqrt(upper[:, None] * upper) + roundoff)
        assert np.linalg.eigvalsh(scalar_tail)[0] > -1e-12
        assert np.linalg.eigvalsh(gradient_tail)[0] > -1e-12
        if count == 16:
            # The first omitted degree saturates the gradient bound.
            np.testing.assert_allclose(np.diag(tail), upper, rtol=2e-13, atol=roundoff)


@pytest.mark.parametrize("inconsistent", ["scalar", "gradient"])
def test_harmonic_energy_tail_bound_rejects_inconsistent_moments(monkeypatch, inconsistent):
    """Reject negative Parseval tails without clipping."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from potential_energy_quadrature import harmonic_energy_tail_bound

    scalar = np.array([[4 * np.pi / 3]])
    gradient = 2 * scalar
    if inconsistent == "scalar":
        scalar *= 0.9
    else:
        gradient *= 0.9
    with pytest.raises(ValueError, match="Negative Parseval remainder"):
        harmonic_energy_tail_bound(np.ones((1, 1)), np.array([1]), scalar, gradient, radius=1)


def test_source_energy_splits_saved_scalar_interpolation_joins(geometry, monkeypatch):
    """Neither chart's source panel may straddle a scalar join."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    endpoint_rule = integrate.__globals__["endpoint_rule"]
    panels = []

    def record_panels(*args, **kwargs):
        panels.append((kwargs["normal_coordinate"], kwargs["angle_bounds"]))
        return endpoint_rule(*args, **kwargs)

    monkeypatch.setitem(integrate.__globals__, "endpoint_rule", record_panels)
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=2,
    )
    joins = np.array([0.17, 0.63])
    next(
        integrate(
            geometry,
            trial,
            np.empty((3, 0)),
            np.eye(3)[:, :2],
            [("closed", 0.8, 1.3, 0)],
            order=4,
            energy_density=True,
            radial_breakpoints=[0, *joins, joins[0], 1],
        )
    )
    chart_joins = dict(
        sin=np.arcsin(joins * np.sqrt(INNER / (OUTER - (OUTER - INNER) * joins**2))),
        cos=np.arcsin(joins),
    )
    for coordinate, knots in chart_joins.items():
        bounds = np.array([bounds for kind, bounds in panels if kind == coordinate])
        for knot in knots:
            assert np.min(abs(bounds - knot)) < 2e-15
            assert not np.any((bounds[:, 0] < knot - 2e-15) & (bounds[:, 1] > knot + 2e-15))


@pytest.mark.parametrize("joins", [[-0.1], [1.1], [np.nan], [np.inf], [[0.5]]])
def test_source_energy_rejects_invalid_scalar_interpolation_joins(geometry, monkeypatch, joins):
    """Malformed source intervals fail before numerical integration."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=1,
    )
    with pytest.raises(ValueError, match="Radial breakpoints"):
        next(
            integrate(
                geometry,
                trial,
                np.empty((3, 0)),
                np.eye(3)[:, :2],
                [("closed", 0.8, 1.3, 0)],
                order=4,
                radial_breakpoints=joins,
            )
        )


def test_source_and_observation_energy_recover_the_full_dipole_gram(
    geometry, monkeypatch, record_property
):
    """Integrate the whole sphere, including cross terms."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=1,
    )
    amplitudes = np.random.default_rng(341).normal(size=(3, 4))
    targets = chart_quadrature(
        geometry, "inner", order=12, longitudes=4, coordinate="endpoint_mu", radial_intervals=1
    )
    ordering = np.argsort(targets["labels"][:, 1], kind="stable")
    targets = {k: v[ordering] for k, v in targets.items()}
    probes = [
        ("cap" if r else "closed", q[0], q[1], leg)
        for q, r, leg in zip(targets["labels"], targets["region"], targets["leg"], strict=True)
    ]
    # chi=-3*a/2*Y_1m; H_infinity=a*(2/3)*integral(chi_i*chi_j)dOmega.
    exact = 2 * np.pi * INNER**3 * amplitudes.T @ amplitudes
    errors = []
    for order in (8, 16):
        actual, normal_pairing = np.zeros((4, 4)), np.zeros((4, 4))
        for (value, normal, density), weight in zip(
            integrate(
                geometry,
                trial,
                np.empty((3, 0)),
                amplitudes,
                probes,
                order=order,
                energy_density=True,
            ),
            targets["weights"],
            strict=True,
        ):
            actual += weight * density
            normal_pairing -= weight * np.outer(value, normal)
        errors.append(np.linalg.norm(actual - exact) / np.linalg.norm(exact))
        record_property(f"source_order_{order}_relative_gram_error", errors[-1])
        normal_error = np.linalg.norm(normal_pairing - exact) / np.linalg.norm(exact)
        record_property(f"source_order_{order}_normal_pairing_error", normal_error)
        if order == 16:
            assert normal_error < 2e-6
        np.testing.assert_allclose(actual, actual.T, atol=2e-14)
    assert errors[1] < errors[0] / 4
    assert errors[1] < 2e-6

    # Use the actual Green integral above in a full finite-gap energy,
    # not only a lower-sheet-only identity. Every field has lower/upper
    # potential AND current contributions, with nonzero cross terms.
    chi = -3 * INNER / 2 * amplitudes
    rng = np.random.default_rng(59)
    U = rng.normal(size=(3, 4))
    current_amplitudes = rng.normal(size=(2, 4))
    source_amplitudes = rng.normal(size=(3, 2))

    def current(radius):
        # l=1: Br=r², Bcf=2r² gives div B=0, with nonzero curl.
        radial = radius**2 * source_amplitudes
        return np.stack((radial, 2 * radial, (radius - INNER) * source_amplitudes))

    normals = np.stack([current(r)[0] for r in (INNER, OUTER)])
    expected, self_energy = np.zeros((4, 4)), np.zeros((2, 2))
    nodes, weights = roots_legendre(32)
    for r, w in zip(
        (INNER + OUTER) / 2 + (OUTER - INNER) * nodes / 2,
        (OUTER - INNER) * weights / 2,
        strict=True,
    ):
        j = current(r)
        b = spectral_energy.potential_modes(np.ones(3), r, chi, U)
        b += j @ current_amplitudes
        metric = w * r**2 * (4 * np.pi / 3) * np.array([1, 2, 2])[:, None]
        expected += np.einsum("cki,ckj,ck->ij", b, b, metric)
        self_energy += np.einsum("cki,ckj,ck->ij", j, j, metric)
    normal = spectral_energy.potential_modes(np.ones(3), INNER, chi, U)[0]
    normal += normals[0] @ current_amplitudes
    # The regular l=1 field is constant in the lower ball.
    expected += 4 * np.pi / 3 * INNER**3 * normal.T @ normal
    self_energy += 4 * np.pi / 3 * INNER**3 * normals[0].T @ normals[0]
    import experiments.igrf.energy_checks as volume

    monkeypatch.setattr(
        volume,
        "magnetic_field_coefficients",
        lambda reconstruction, radii, **kwargs: np.stack(
            [current(r) @ current_amplitudes for r in radii]
        ),
    )
    direct = volume.magnetic_volume_gram(
        dict(basis=SHBasis(1, 1)), chi, U, order=32, green_order=32
    )
    np.testing.assert_allclose(direct, expected, rtol=2e-13, atol=2e-13)
    completed = spectral_energy.magnetic_energy(
        np.ones(3),
        chi,
        U,
        normals,
        self_energy,
        lower_free_space_gram=actual,
        current_amplitudes=current_amplitudes,
    )
    error = np.linalg.norm(completed - expected) / np.linalg.norm(expected)
    record_property("complete_surface_volume_energy_relative_error", error)
    assert error < 2e-6


@pytest.mark.parametrize("normal_form", ["scalar", "gradient"])
def test_potential_normal_field_converges_on_both_sides_of_footprint(
    geometry, monkeypatch, normal_form
):
    """Resolve the neighbouring chart without adding field modes."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=8,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    basis = SHBasis(8, 8, legendre_method="scipy")
    amplitudes = np.random.default_rng(38).normal(size=(basis.coefficient_count, 2))
    probes = [("cap", 0.01, 2.4, 0), ("cap", 0.03, 2.4, 1), ("closed", np.pi / 2 - 0.03, 2.4, 0)]
    exact = []
    for region, angle, longitude, leg in probes:
        points = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))[0][:, leg]
        # chi=-a*(2l+1)/(l*(l+1))*Y_lm gives Br=Y_lm exactly.
        exact.append(spherical_arrays(points, basis, include_gradient=False)[2][0] @ amplitudes)
    errors = []
    for order in (6, 10):
        actual = [
            normal
            for _, normal, _ in integrate(
                geometry,
                trial,
                np.empty((basis.coefficient_count, 0)),
                amplitudes,
                probes,
                order=order,
                normal_form=normal_form,
            )
        ]
        errors.append(np.linalg.norm(np.array(actual) - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0] / 10
    assert errors[1] < 2e-6


def test_gradient_normal_identity_does_not_subtract_large_scalar_gauges(geometry, monkeypatch):
    """The gradient identity avoids subtracting scalar gauges."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=1,
    )
    probe = [("cap", 0.001, 2.4, 0)]
    args = geometry, trial, np.empty((3, 0)), np.eye(3), probe
    expected = next(integrate(*args, order=8, normal_form="gradient"))
    evaluate = integrate.__globals__["lower_potential_traces"]

    def with_gauge(*args, **kwargs):
        value, gradient = evaluate(*args, **kwargs)
        return value + 1e12, gradient

    monkeypatch.setitem(integrate.__globals__, "lower_potential_traces", with_gauge)
    actual = next(integrate(*args, order=8, normal_form="gradient"))
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] is expected[2] is None


def test_source_longitude_quadrature_resolves_high_harmonics(geometry, monkeypatch):
    """A near-kernel rule must also resolve far, oscillatory sources."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    integrate = runpy.run_path(str(directory / "potential_energy_quadrature.py"))[
        "source_potential_integrals"
    ]
    basis = SHBasis(32, 32, legendre_method="scipy")
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    amplitudes = np.zeros((len(ell), 2))
    amplitudes[np.flatnonzero((ell[ordering] == 32) & (m[ordering] == 32)), np.arange(2)] = 1
    trial = dict(
        lower_potential_degree=32,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    probes = [("closed", 0.8, 1.3, 0), ("cap", 0.15, 2.4, 1)]
    exact = []
    for region, angle, longitude, leg in probes:
        points = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))[0][:, leg]
        exact.append(
            spherical_arrays(points, basis, include_gradient=False)[2][0, ordering] @ amplitudes
        )
    errors = []
    for longitude_order in (16, 24):
        actual = [
            normal
            for _, normal, _ in integrate(
                geometry,
                trial,
                np.empty((len(ell), 0)),
                amplitudes,
                probes,
                order=16,
                longitude_order=longitude_order,
            )
        ]
        errors.append(np.linalg.norm(np.array(actual) - exact) / np.linalg.norm(exact))
    assert errors[1] < errors[0] / 10
    assert errors[1] < 2e-6


def test_regional_gradients_reuse_the_quadrature_surface_geometry(geometry, monkeypatch):
    """Area and gradients use the identical chart Jacobian."""
    evaluate = boundary_geometry.regional_traces
    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    expected = evaluate(table, geometry, 4, radial_intervals=1)
    table["surface_jacobian"] = np.empty((len(table["points"]), 2, 3))
    for region in ("closed", "cap"):
        selected = table["region"] == (region == "cap")
        _, jac = tube_jacobian(geometry[region], table["labels"][selected])
        table["surface_jacobian"][selected] = jac[np.arange(len(jac)), :2, table["leg"][selected]]

    def repeated_geometry(*args, **kwargs):
        pytest.fail("The quadrature already supplied the physical Jacobian.")

    monkeypatch.setitem(evaluate.__globals__, "tube_jacobian", repeated_geometry)
    actual = evaluate(table, geometry, 4, radial_intervals=1)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_energy_panel_reuse_preserves_mixed_and_reordered_probes(geometry, monkeypatch):
    """Exact source panels are reused, never a nearby probe's result."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    functions = runpy.run_path(str(directory / "potential_energy_quadrature.py"))
    integrate = functions["source_potential_integrals"]
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.empty((0, 0)),
        lower_interface_intervals=4,
    )
    amplitudes = np.random.default_rng(341).normal(size=(3, 2))
    probes = [
        ("closed", 1.1, 2.4, 0),
        ("closed", 1.1, 2.4, 1),
        ("closed", 1.3, 2.4, 1),
        ("cap", 0.15, 2.4, 0),
        ("closed", 1.1, 1.7, 0),
        ("closed", 1.1, 2.4, 0),
    ]
    calls = []
    evaluate = integrate.__globals__["lower_potential_traces"]
    preparations = []
    prepare = integrate.__globals__["lower_potential_coefficients"]

    def counted_prepare(*args):
        preparations.append(1)
        return prepare(*args)

    def counted(*args, **kwargs):
        calls.append(1)
        return evaluate(*args, **kwargs)

    monkeypatch.setitem(integrate.__globals__, "lower_potential_traces", counted)
    monkeypatch.setitem(integrate.__globals__, "lower_potential_coefficients", counted_prepare)
    values = integrate(geometry, trial, np.empty((3, 0)), amplitudes, probes, order=4)
    actual = [next(values)]
    first_calls = len(calls)
    actual.append(next(values))
    # Changing only the observation leg must evaluate just that probe;
    # every source panel is identical, including the interior panel.
    assert len(calls) == first_calls + 1
    actual.extend(values)
    assert len(preparations) == 1
    shared_calls = len(calls)
    calls.clear()
    expected = [
        next(integrate(geometry, trial, np.empty((3, 0)), amplitudes, [probe], order=4))
        for probe in probes
    ]
    for cached, fresh in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(cached[0], fresh[0])
        np.testing.assert_array_equal(cached[1], fresh[1])
        assert cached[2] is fresh[2] is None
    assert shared_calls < len(calls)


def test_energy_report_fixes_scalar_gauge_without_hiding_flux(monkeypatch, tmp_path):
    """Report flux error independently of the scalar gauge."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "potential_energy_quadrature.py"))["main"]
    geometry = tmp_path / "geometry.npz"
    np.savez(
        geometry,
        **{
            region + "_" + name: np.empty(0)
            for region in ("closed", "cap")
            for name in ("coefficients", "derivatives", "orders")
        },
    )
    steady = tmp_path / "steady.json"
    steady.write_text(json.dumps(dict(options=dict(geometry=str(geometry)))))
    history = tmp_path / "history.npz"
    np.savez(
        history,
        energy_degree=1,
        lower_jump=np.empty((3, 3)),
        trial_upper_interface_start=3,
        trial_lower_potential_degree=1,
        trial_projection=np.empty((3, 0)),
        trial_lower_interface_intervals=1,
    )
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                options=dict(steady=str(steady)),
                provenance={
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (steady, geometry)
                },
            )
        )
    )
    monkeypatch.setitem(
        main.__globals__, "weakest_lower_direction", lambda *args: (np.ones(3), 1.0)
    )
    targets = dict(
        points=np.zeros((2, 3)),
        labels=np.array([[0.1, 0.2, 1], [0.3, 0.2, 1]]),
        region=np.array([0, 1]),
        leg=np.array([0, 1]),
        weights=np.array([1.0, 2.0]),
    )
    monkeypatch.setitem(main.__globals__, "chart_quadrature", lambda *args, **kwargs: targets)
    for gauge in (0.0, 7.0, 1e12):

        def integrate(geometry, trial, projection, amplitudes, probes, gauge=gauge, **kwargs):
            for i, _ in enumerate(probes):
                j = i % 2
                yield np.array([gauge + [2, 4][j]]), np.array([[1, -2][j]]), np.array([[5 + j]])

        monkeypatch.setitem(main.__globals__, "source_potential_integrals", integrate)
        output = tmp_path / f"energy-{gauge}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "potential_energy_quadrature.py",
                "--history",
                str(history),
                "--source-orders",
                "4",
                "--observation-grid",
                "1",
                "1",
                "--output",
                str(output),
            ],
        )
        main()
        report = json.loads(output.read_text())
        row = report["observation_integrals"][0]
        assert row["complete"] and row["completed_observations"] == 2
        assert row["normal_pairing_gram"] == pytest.approx(4)
        assert row["free_space_gram"] == 17
        assert row["normal_field_flux"] == -3
        assert row["normal_pairing_gauge_correction"] == pytest.approx(-10 - 3 * gauge)
        samples = Path(row["samples"])
        assert hashlib.sha256(samples.read_bytes()).hexdigest() == row["samples_sha256"]
        with np.load(samples) as saved:
            np.testing.assert_array_equal(saved["normal"], [1, -2])
            assert saved["weights"] @ saved["density"] == row["free_space_gram"]
        assert not report["full_model_accepted"]


def test_closed_source_moments_give_physical_inverse_laplacian(geometry):
    """Independent dipole surface integral, not the endpoint chart rule.

    j_r=2*cos(theta)*P4(2u-a-R)/(a^3) on the closed belt, zero outside.
    Its scalar inverse Laplacian has the source flux / (N*unit norm).
    This checks sign, radius and the added-current column ordering.
    """
    basis = SHBasis(8, 8, legendre_method="scipy")
    moments = boundary_flux_moments(
        geometry, basis, INNER, radial_degree=4, longitude_degree=12, order=32, longitudes=64
    )
    # Exercise the current shared source integral, not a historical
    # trial-enrichment script. The closed P4 columns follow P0--P3.
    ell = np.asarray(basis.n)
    actual = moments[:, 100:125] / (ell * (ell + 1) * 4 * np.pi / (2 * ell + 1))[:, None]
    z, w = roots_legendre(80)
    limit = np.sqrt(1 - INNER / OUTER)
    mu, phi = np.broadcast_arrays(limit * z[:, None], np.arange(64) * 2 * np.pi / 64)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    u = INNER / (1 - mu.ravel() ** 2)
    polynomial = eval_legendre(4, (2 * u - INNER - OUTER) / (OUTER - INNER))
    angular = np.column_stack(
        [np.ones(mu.size)] + [f(m * phi.ravel()) for m in range(1, 13) for f in (np.cos, np.sin)]
    )
    flux = (2 * mu.ravel() / INNER * polynomial)[:, None] * angular
    Y = spherical_arrays(INNER * n, basis)[2]
    expected = Y.T @ ((np.repeat(w * limit, 64) * 2 * np.pi / 64)[:, None] * flux)
    expected /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-7)


@pytest.mark.parametrize("with_logarithm", [False, True])
def test_contracted_current_bands_keep_harmonic_order_and_check_coverage(
    tmp_path, monkeypatch, with_logarithm
):
    """Keep cosine/sine ordering and reject absent current bands."""
    contract = spectral_energy.contracted_current_sources
    full = SHBasis(5, 5)
    rng = np.random.default_rng(531)
    coefficients = rng.normal(size=(4, 3, full.coefficient_count, 2))
    amplitudes = rng.normal(size=(7, 3))
    report = dict(
        options=dict(sources=str(tmp_path / "base.npz")),
        energy_bands=[str(tmp_path / "band.json")],
        provenance={},
    )
    log_data = {"closed_log_coordinates": np.array([[0.0, 1.0]])} if with_logarithm else {}
    for lo, hi, path in [(1, 2, tmp_path / "base.npz"), (3, 5, tmp_path / "band.sources.npz")]:
        selected = (np.asarray(full.n) >= lo) & (np.asarray(full.n) <= hi)
        np.savez(
            path,
            coefficients=coefficients[:, :, selected],
            coordinates=np.eye(2),
            degree=hi,
            min_degree=lo,
            **log_data,
        )
        report["provenance"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    actual = contract(report, amplitudes, 5)
    np.testing.assert_allclose(actual["coefficients"], coefficients @ amplitudes[-2:])
    partial = contract(report, amplitudes, 4)
    np.testing.assert_allclose(
        partial["coefficients"], (coefficients @ amplitudes[-2:])[:, :, np.asarray(full.n) <= 4]
    )
    from scripts.tools.check_igrf_current_reconstruction import continuity_radial_coefficients

    refined = contract(
        dict(report, radial_current_interpolation="continuity-hermite"), amplitudes, 5
    )
    expected = continuity_radial_coefficients(coefficients, np.asarray(full.n)) @ amplitudes[-2:]
    np.testing.assert_allclose(refined["coefficients"], expected, atol=2e-13, rtol=2e-13)
    with pytest.raises(ValueError, match="Unknown radial"):
        contract(dict(report, radial_current_interpolation="unknown"), amplitudes, 5)
    with pytest.raises(ValueError, match="missing harmonics"):
        contract(dict(report, energy_bands=[]), amplitudes, 5)
    with pytest.raises(ValueError, match="overlap"):
        contract(dict(report, energy_bands=report["energy_bands"] * 2), amplitudes, 5)
    if with_logarithm:
        path = tmp_path / "band.sources.npz"
        with np.load(path) as saved:
            data = {k: saved[k] for k in saved if k != "closed_log_coordinates"}
        np.savez(path, **data)
        report["provenance"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="different logarithmic FAC coordinates"):
            contract(report, amplitudes, 5)
    report["provenance"][str(tmp_path / "band.sources.npz")] = "changed"
    with pytest.raises(ValueError, match="differs from the saved trajectory"):
        contract(report, amplitudes, 5)


def test_complete_energy_bands_add_with_potential_current_cross_terms(monkeypatch):
    """No cross terms are lost when disjoint harmonic energies add."""
    energy = spectral_energy.magnetic_energy
    ell = np.asarray(SHBasis(5, 5).n)
    rng = np.random.default_rng(532)
    chi, U = rng.normal(size=(2, len(ell), 7))
    normals = rng.normal(size=(2, len(ell), 3))
    J = rng.normal(size=(len(ell), 3, 3))
    J = J.transpose(0, 2, 1) @ J
    complete = energy(ell, chi, U, normals, J.sum(axis=0))
    summed = np.zeros_like(complete)
    for selected in (ell <= 2, ell >= 3):
        summed += energy(
            ell[selected],
            chi[selected],
            U[selected],
            normals[:, selected],
            J[selected].sum(axis=0),
        )
    np.testing.assert_allclose(summed, complete, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("lower", [True, False])
def test_potential_energy_rows_are_boundary_normal_faraday_tests(monkeypatch, lower):
    """Green's theorem isolates each boundary, with current terms."""
    from experiments.igrf.spectral_energy import magnetic_energy

    ell = np.asarray(SHBasis(3, 3).n)
    norm = 4 * np.pi / (2 * ell + 1)
    rng = np.random.default_rng(881)
    chi, U = rng.normal(size=(2, len(ell), 8))
    normals = rng.normal(size=(2, len(ell), 3))
    # The first three test fields are pure potentials with zero scalar
    # trace on the other boundary; final three columns carry currents.
    if lower:
        U[:, :3] = 0
    else:
        chi[:, :3] = 0
    H = magnetic_energy(ell, chi, U, normals, np.eye(3))
    radius = INNER if lower else OUTER
    # Differentiate the regular and decaying solid harmonics directly.
    inner_value = ell[:, None] / (2 * ell[:, None] + 1) * chi
    outer_regular = U - (INNER / OUTER) ** (ell[:, None] + 1) * inner_value
    br = (
        ell[:, None] * (radius / OUTER) ** ell[:, None] * outer_regular
        - (ell[:, None] + 1) * (INNER / radius) ** (ell[:, None] + 1) * inner_value
    ) / radius
    br[:, -3:] += normals[int(not lower)]
    scalar = chi[:, :3] if lower else U[:, :3]
    expected = (-1 if lower else 1) * scalar.T @ ((radius**2 * norm)[:, None] * br)
    np.testing.assert_allclose(H[:3], expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("interpolation", [None, "continuity-hermite"])
@pytest.mark.parametrize("radial_orders", [(4, 6), (6, 4)])
def test_current_bands_keep_their_own_radial_nodes(
    tmp_path, monkeypatch, interpolation, radial_orders
):
    """Refine one band; padding adds no derivative data."""
    from scripts.tools.check_igrf_current_reconstruction import continuity_radial_coefficients

    contract = spectral_energy.contracted_current_sources
    full = SHBasis(5, 5)
    ell = np.asarray(full.n)
    rng = np.random.default_rng(219)
    amplitudes = rng.normal(size=(7, 3))
    report = dict(
        options=dict(sources=str(tmp_path / "base.npz")),
        energy_bands=[str(tmp_path / "band.json")],
        radial_current_interpolation=interpolation,
        provenance={},
    )
    count = max(radial_orders) * (2 if interpolation else 1)
    expected = np.zeros((count, 3, len(ell), 3))
    paths = [tmp_path / "base.npz", tmp_path / "band.sources.npz"]
    for (lo, hi), order, path in zip(((1, 2), (3, 5)), radial_orders, paths, strict=True):
        selected = (ell >= lo) & (ell <= hi)
        values = rng.normal(size=(order, 3, selected.sum(), 2))
        np.savez(path, coefficients=values, coordinates=np.eye(2), degree=hi, min_degree=lo)
        report["provenance"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if interpolation:
            values = continuity_radial_coefficients(values, ell[selected])
        expected[: len(values), :, selected] = values @ amplitudes[-2:]
    actual = contract(report, amplitudes, 5)
    np.testing.assert_allclose(actual["coefficients"], expected, atol=3e-13, rtol=2e-13)


@pytest.mark.parametrize("changed", [None, "D", "lower_lifting_values", "lower_current_values"])
@pytest.mark.parametrize("interpolation", [None, "continuity-hermite"])
def test_energy_band_reuse_checks_the_physical_trial(
    tmp_path, monkeypatch, changed, interpolation
):
    """Reuse bands only when the physical trial and loads agree."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    run = runpy.run_path(str(directory / "refine_energy.py"))["main"]
    steady = tmp_path / "steady.json"
    steady.write_text(json.dumps(dict(options=dict(geometry="same-geometry"))))
    base = tmp_path / "base.npz"
    old = dict(
        H=np.eye(4),
        D=np.eye(4),
        f=np.arange(4.0) / 10,
        times=np.array([0.0, 1.0]),
        lower_jump=np.zeros((3, 4)),
        upper_trace=np.zeros((3, 4)),
        current_normal=np.zeros((2, 3, 2)),
        current_energy=np.eye(2),
        energy_degree=1,
        coordinates=np.eye(2),
        lifting=np.ones((1, 2)),
        cap_coordinates=np.ones((1, 1)),
        lower_lifting_values=np.ones((1, 2)),
        lower_current_values=np.ones((1, 2)),
    )
    np.savez(base, **old)
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    base.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest,
                options=dict(steady=str(steady)),
                provenance={"same-geometry": "geometry-hash"},
                radial_current_interpolation=interpolation,
                energy_bands=["previous-band.json"],
            )
        )
    )
    reference = tmp_path / "reference.npz"
    previous = dict(old, H=old["H"] * 3)
    if changed is not None:
        previous[changed] = old[changed] * 2
    np.savez(reference, **previous)
    band = tmp_path / "band.json"
    np.savez(
        band.with_suffix(".npz"),
        H=np.eye(4),
        current_energy=np.eye(2),
        lower_jump=np.zeros((5, 4)),
        upper_trace=np.zeros((5, 4)),
        current_normal=np.zeros((2, 5, 2)),
    )
    source_coefficients = np.random.default_rng(143).normal(size=(2, 3, 5, 2)) * 0.01
    np.savez(band.with_suffix(".sources.npz"), coefficients=source_coefficients)
    band.write_text(
        json.dumps(
            dict(
                options=dict(history=str(reference), degrees=[2, 2]),
                history_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                provenance={"same-geometry": "geometry-hash"},
                sha256=hashlib.sha256(band.with_suffix(".npz").read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(
                    band.with_suffix(".sources.npz").read_bytes()
                ).hexdigest(),
            )
        )
    )
    output = tmp_path / "refined.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["refine_energy", "--history", str(base), "--bands", str(band), "--output", str(output)],
    )
    if changed is not None:
        with pytest.raises(AssertionError, match=f"Different trial: {changed}"):
            run()
        assert not output.exists()
    else:
        run()
        expected = 2 * np.eye(4)
        if interpolation is not None:
            correction = runpy.run_path(str(directory / "refine_radial_energy.py"))[
                "continuity_energy_correction"
            ](source_coefficients, np.full(5, 2))
            assert np.linalg.norm(correction) > 1e-6
            expected[-2:, -2:] += correction
        with np.load(output.with_suffix(".npz")) as data:
            np.testing.assert_array_equal(data["H"], expected)
            np.testing.assert_array_equal(data["D"], old["D"])
            np.testing.assert_array_equal(data["current_energy"], expected[-2:, -2:])
        result = json.loads(output.read_text())
        assert not result["full_model_accepted"]
        assert result["energy_bands"] == ["previous-band.json", str(band)]
        assert result["previous_history"] == str(base)
        assert result["radial_current_interpolation"] == interpolation


def test_energy_current_cosine_transform_preserves_all_radial_coefficients(monkeypatch):
    """Recover Chebyshev polynomials, including the highest mode."""
    from numpy.polynomial.chebyshev import chebval
    from scripts.tools import check_igrf_spectral_energy as energy

    basis = SHBasis(2, 2)
    expected = np.random.default_rng(632).normal(size=(8, 3, basis.coefficient_count, 2))

    def moments(geometry, supplied_basis, radius, **kwargs):
        assert supplied_basis is basis
        factor = np.sqrt(OUTER - radius)
        z = 2 * factor / np.sqrt(OUTER - INNER) - 1
        return chebval(z, expected) / np.array([1, factor, factor])[:, None, None]

    monkeypatch.setattr(energy, "shell_current_moments", moments)
    result = energy.prepare_energy_currents(
        {},
        basis,
        np.eye(2),
        radial_order=8,
        radial_degree=1,
        longitude_degree=1,
        order=4,
        longitudes=8,
    )
    np.testing.assert_allclose(result["coefficients"], expected, rtol=2e-12, atol=2e-12)


def test_current_continuity_supplies_independent_hermite_derivatives():
    """Recover degree-15 jr from eight current and CF source samples."""
    from numpy.polynomial import chebyshev as cheb
    from scipy.fft import dct
    from scripts.tools.check_igrf_current_reconstruction import continuity_radial_coefficients

    count = 8
    ell = np.array([2, 6])
    expected = np.random.default_rng(841).normal(size=(2 * count, len(ell), 3))
    z = np.cos(np.pi * (np.arange(count) + 0.5) / count)
    span = np.sqrt(OUTER - INNER)
    t = span * (z + 1) / 2
    r = OUTER - t**2
    jr = np.einsum("pk,kij->pij", cheb.chebvander(z, 2 * count - 1), expected)
    derivative = np.einsum(
        "pk,kij->pij", cheb.chebvander(z, 2 * count - 2), cheb.chebder(expected, axis=0)
    )
    cf = -r[:, None, None] * derivative / span + 2 * t[:, None, None] * jr
    cf /= (ell * (ell + 1))[None, :, None]
    values = np.stack((jr, cf, jr / 7), axis=1)
    original = dct(values, type=2, axis=0) / count
    original[0] /= 2
    actual = continuity_radial_coefficients(original, ell)
    np.testing.assert_allclose(actual[:, 0], expected, atol=3e-13, rtol=3e-13)
    np.testing.assert_array_equal(actual[:count, 1:], original[:, 1:])
    np.testing.assert_array_equal(actual[count:, 1:], 0)


def test_continuity_energy_matches_full_field_difference(monkeypatch):
    """A toroidal refinement retains every cross term and the ball."""
    from scripts.tools.check_igrf_current_reconstruction import (
        continuity_radial_coefficients,
        magnetic_field_coefficients,
    )

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    correction = runpy.run_path(str(directory / "refine_radial_energy.py"))[
        "continuity_energy_correction"
    ]
    potential = spectral_energy.potential_modes
    basis = SHBasis(4, 4)
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(847)
    coefficients = rng.normal(size=(6, 3, len(ell), 3))
    refined = continuity_radial_coefficients(coefficients, ell)
    chi, U = rng.normal(size=(2, len(ell), 3))
    norm = 4 * np.pi / (2 * ell + 1)
    energies = []
    for values in (coefficients, refined):
        current = dict(
            basis=basis, source="independent-segments", current_field="free", coefficients=values
        )
        lower = magnetic_field_coefficients(current, [INNER], quadrature_order=48)[0]
        lower += potential(ell, INNER, chi, U)
        H = lower[0].T @ ((INNER**3 * norm / ell)[:, None] * lower[0])
        z, w = roots_legendre(48)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
            field = magnetic_field_coefficients(current, [radius], quadrature_order=48)[0]
            field += potential(ell, radius, chi, U)
            metric = (
                weight
                * radius**2
                * norm
                * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
            )
            H += np.einsum("cki,ckj,ck->ij", field, field, metric)
        energies.append(H)
    np.testing.assert_allclose(
        correction(coefficients, ell), energies[1] - energies[0], atol=3e-12, rtol=3e-12
    )


def test_current_energy_band_preserves_complete_basis_moments(geometry):
    """Integration bands change neither FACs nor separating sheets."""
    full, band = SHBasis(6, 6), SHBasis(6, 6, min_degree=4)
    options = dict(radial_degree=1, longitude_degree=2, order=10, longitudes=16)
    Q = np.random.default_rng(72).normal(size=(40, 3))
    expected = shell_current_moments(geometry, full, 1.25, coordinates=Q, **options)
    actual = shell_current_moments(geometry, band, 1.25, coordinates=Q, **options)
    np.testing.assert_allclose(
        actual, expected[:, np.asarray(full.n) >= 4], atol=3e-14, rtol=3e-13
    )


def test_near_grazing_source_intervals_do_not_round_to_zero(geometry):
    """Keep interior source nodes finite without shifting the sphere."""
    basis = SHBasis(2, 2)
    radius = OUTER - 1e-10
    with np.errstate(divide="raise", invalid="raise"):
        moments = shell_current_moments(
            geometry, basis, radius, radial_degree=1, longitude_degree=1, order=96, longitudes=16
        )
    alpha = np.zeros(24)
    alpha[0] = 1
    alpha[[6, 9, 12, 15]] = 0.5
    expected = np.zeros((3, basis.coefficient_count))
    expected[:, basis.cosine_index_pairs.index((1, 0))] = [2 / radius**3, -1 / radius**3, 0]
    np.testing.assert_allclose(moments @ alpha, expected, atol=6e-7, rtol=6e-7)


def test_grazing_log_coefficient_matches_independent_current_limit(geometry):
    """The cap endpoint logarithm has its derived sign and magnitude."""
    basis = SHBasis(4, 4)
    Q = np.zeros((5, 1))
    Q[1] = 1
    options = dict(radial_degree=0, longitude_degree=0, longitudes=32)
    coefficient = grazing_current_log_coefficients(geometry, basis, Q, **options)
    values = [
        shell_current_moments(geometry, basis, OUTER - t * t, coordinates=Q, order=96, **options)[
            1:
        ]
        for t in (1e-4, 1e-5)
    ]
    slope = (values[1] - values[0]) / np.log(0.1)
    assert np.linalg.norm(slope - coefficient[1:]) / np.linalg.norm(coefficient[1:]) < 2e-5


def test_grazing_quadrature_resolves_high_degree_away_from_the_curve(geometry):
    """Endpoint concentration must not alias ordinary angular modes."""
    basis = SHBasis(80, 2)
    Q = np.zeros((5, 1))
    Q[1] = 1
    options = dict(radial_degree=0, longitude_degree=0, longitudes=16, coordinates=Q)
    coarse = shell_current_moments(geometry, basis, OUTER - 1.8e-7, order=64, **options)
    fine = shell_current_moments(geometry, basis, OUTER - 1.8e-7, order=128, **options)
    ell = np.asarray(basis.n)
    metric = (
        4 * np.pi / (2 * ell + 1) * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
    )
    error = np.sqrt(
        np.sum(metric[..., None] * (coarse - fine) ** 2) / np.sum(metric[..., None] * fine**2)
    )
    assert error < 2e-7


@pytest.mark.parametrize("cutoff", [2, 12, 64])
def test_lower_potential_tail_bounds_enclose_independent_volume_energy(monkeypatch, cutoff):
    """Unresolved harmonics cannot hide behind a small retained energy.

    Integrate regular/irregular solid harmonics radially, including the
    lower ball. The bounds use only surface scalar and gradient norms.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    bounds = runpy.run_path(str(directory / "trace_potential_tail.py"))["potential_tail_bounds"]
    ell = np.array([cutoff + 1, cutoff + 3, cutoff + 20])
    chi = np.array([1.0, -0.3, 0.7])
    a, R = 1.1, 1.6
    norm = 4 * np.pi / (2 * ell + 1)
    scalar_norm = a**2 * np.sum(norm * chi**2)
    gradient_norm = np.sum(norm * ell * (ell + 1) * chi**2)
    lower, upper = bounds(scalar_norm, gradient_norm, cutoff, a, R)
    z, w = roots_legendre(256)
    energy = 0.0
    # A*r^l + B*r^(-l-1), with upper trace zero and jump chi.
    B = ell / (2 * ell + 1) * a ** (ell + 1) * chi
    A = -B / R ** (2 * ell + 1)
    for r, weight in zip((a + R) / 2 + (R - a) * z / 2, (R - a) * w / 2, strict=True):
        br = ell * A * r ** (ell - 1) - (ell + 1) * B / r ** (ell + 2)
        bt = A * r ** (ell - 1) + B / r ** (ell + 2)
        energy += weight * r**2 * np.sum(norm * (br**2 + ell * (ell + 1) * bt**2))
    br_a = ell * A * a ** (ell - 1) - (ell + 1) * B / a ** (ell + 2)
    for r, weight in zip(a * (z + 1) / 2, a * w / 2, strict=True):
        br = br_a * (r / a) ** (ell - 1)
        energy += weight * r**2 * np.sum(norm * br**2 * (1 + (ell + 1) / ell))
    assert 0 < lower <= energy <= upper
    gradient_bound = a / (2 * cutoff + 3) * (1 + (a / R) ** (2 * cutoff + 3)) * gradient_norm
    assert upper < gradient_bound
    # A tiny resolved harmonic cannot certify the omitted part.
    retained_energy = 1e-6
    assert lower / retained_energy > 1e5


@pytest.mark.parametrize("norms", [(-1.0, 2.0), (1.0, -2.0), (-1.0, -2.0)])
def test_potential_tail_bound_rejects_negative_norm_estimates(monkeypatch, norms):
    """A positive product does not make negative norms valid."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    bounds = runpy.run_path(str(directory / "trace_potential_tail.py"))["potential_tail_bounds"]
    with pytest.raises(ValueError, match="Negative tail norm"):
        bounds(*norms, 4, 1.1, 1.6)


@pytest.mark.parametrize("current_layout", ["last", "interleaved", "mixed"])
@pytest.mark.parametrize("surface_energy", [False, True])
@pytest.mark.parametrize("complete_upper", [False, True])
def test_boundary_trace_energy_matches_volume_with_all_cross_terms(
    current_layout, surface_energy, complete_upper
):
    """Manufactured solenoidal fields, not another boundary assembly.

    The particular field has nonzero curl. Its poloidal Br=f(r) fixes
    Bcf=(2*f+r*f')/[l(l+1)] by div B=0; a toroidal part contributes
    additional volume energy but no potential cross term. The lower
    field is continued regularly. Independent quadrature includes both
    regions and compares the entire matrix, not just its diagonal.
    """
    potential_modes = spectral_energy.potential_modes
    assemble = spectral_energy.magnetic_energy
    ell = np.array([1, 2, 4, 7])
    rng = np.random.default_rng(859)
    chi, U = rng.normal(size=(2, len(ell), 6))
    amplitudes = rng.normal(size=(len(ell), 2))
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    C = np.zeros((2, 6))
    if current_layout == "last":
        C[:, -2:] = np.eye(2)
    elif current_layout == "interleaved":
        C[:, [1, 3]] = np.eye(2)
    else:
        C = rng.normal(size=(2, 6))

    def current(r):
        f = r ** (ell - 1) + 0.3 * (r - INNER) ** 2
        df = (ell - 1) * r ** (ell - 2) + 0.6 * (r - INNER)
        return (
            np.array([f, (2 * f + r * df) / N, 0.2 * (r - INNER) * np.ones_like(ell)])[..., None]
            * amplitudes
        )

    normals = np.stack([current(r)[0] for r in (INNER, OUTER)])
    J = np.zeros((2, 2))
    expected = np.zeros((6, 6))
    z, w = roots_legendre(64)
    for r, weight in zip((INNER + OUTER) / 2 + (OUTER - INNER) * z / 2, w, strict=True):
        b = potential_modes(ell, r, chi, U)
        j = current(r)
        b += j @ C
        metric = weight * (OUTER - INNER) / 2 * r**2 * norm * np.array([np.ones(4), N, N])
        expected += np.einsum("cki,ckj,ck->ij", b, b, metric)
        J += np.einsum("cki,ckj,ck->ij", j, j, metric)
    total_normal = potential_modes(ell, INNER, chi, U)[0]
    total_normal += normals[0] @ C
    # Integrate the lower ball independently instead of reusing its
    # closed-form boundary energy expression in the expected matrix.
    for r, weight in zip(INNER * (z + 1) / 2, w * INNER / 2, strict=True):
        profile = (r / INNER) ** (ell - 1)
        metric = weight * r**2 * norm * profile**2 * (1 + N / ell**2)
        expected += total_normal.T @ (metric[:, None] * total_normal)
        J += normals[0].T @ (metric[:, None] * normals[0])
    free_space = chi.T @ ((INNER * norm * N / (2 * ell + 1))[:, None] * chi)
    actual = assemble(
        ell,
        chi,
        U,
        normals,
        J,
        lower_free_space_gram=free_space if surface_energy else None,
        upper_ball_gram=U.T @ ((OUTER * norm * ell)[:, None] * U) if complete_upper else None,
        current_amplitudes=C if current_layout != "last" else None,
    )
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=3e-14)
    np.testing.assert_allclose(actual, actual.T, atol=2e-13)
    # The prescribed tangential trace and lower jump are exact.
    lower = potential_modes(ell, INNER, chi, U)
    upper = potential_modes(ell, OUTER, chi, U)
    np.testing.assert_allclose(OUTER * upper[1], U, atol=1e-15)
    np.testing.assert_allclose(INNER * (lower[1] - lower[0] / ell[:, None]), chi, atol=1e-15)
    # Loads must be actual traces of that same volume field. Compare
    # with the Cartesian jump, not another coefficient formula.
    loads = spectral_energy.boundary_trace_coefficients(
        ell, chi, U, np.stack([current(r) @ C for r in (INNER, OUTER)])
    )
    direction = np.array([0.3, -0.4, np.sqrt(0.75)])
    gradient = rng.normal(size=(3, len(ell)))
    gradient -= direction[:, None] * (direction @ gradient)[None]
    rotated = np.cross(direction, gradient.T).T
    lower += current(INNER) @ C
    upper += current(OUTER) @ C
    jump = gradient @ (lower[1] - lower[0] / ell[:, None]) + rotated @ lower[2]
    np.testing.assert_allclose(
        gradient @ loads[0, 0] + rotated @ loads[0, 1], np.cross(direction, jump.T).T, atol=3e-15
    )
    np.testing.assert_allclose(
        gradient @ loads[1, 0] + rotated @ loads[1, 1],
        gradient @ upper[1] + rotated @ upper[2],
        atol=3e-15,
    )


@pytest.mark.parametrize("complete_upper", [False, True])
def test_surface_energy_completion_retains_unresolved_harmonics(complete_upper):
    """A full Green Gram must not be truncated to the pairing cutoff.

    The omitted high harmonic has no current trace. Its finite-domain
    reflection/upper coupling are exponentially small but known; they
    bound the remaining error when the pairings stop at degree 4.
    """
    assemble = spectral_energy.magnetic_energy
    ell = np.array([1, 4, 80])
    rng = np.random.default_rng(481)
    chi = rng.normal(size=(3, 5))
    U = rng.normal(size=(3, 5))
    if not complete_upper:
        U[-1] = 0
    normals = rng.normal(size=(2, 3, 2))
    normals[:, -1] = 0
    J = np.eye(2)
    C = rng.normal(size=(2, 5))
    norm = 4 * np.pi / (2 * ell + 1)
    free = chi.T @ ((INNER * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * chi)
    full = assemble(ell, chi, U, normals, J, current_amplitudes=C)
    completed = assemble(
        ell[:2],
        chi[:2],
        U[:2],
        normals[:, :2],
        J,
        lower_free_space_gram=free,
        upper_ball_gram=U.T @ ((OUTER * norm * ell)[:, None] * U) if complete_upper else None,
        current_amplitudes=C,
    )
    np.testing.assert_allclose(completed, full, atol=3e-12, rtol=2e-13)
    truncated = assemble(ell[:2], chi[:2], U[:2], normals[:, :2], J, current_amplitudes=C)
    assert np.linalg.norm(full - truncated) / np.linalg.norm(full) > 0.01
    # Invalid block-only inputs must fail, not silently broadcast over
    # potential/current pairings or assume that currents come last.
    with pytest.raises(ValueError, match="every supplied field"):
        assemble(ell, chi, U, normals, J, lower_free_space_gram=np.eye(3))
    with pytest.raises(ValueError, match="every supplied field"):
        assemble(ell, chi, U, normals, J, upper_ball_gram=np.eye(3))
    with pytest.raises(ValueError, match="map every supplied field"):
        assemble(ell, chi, U, normals, J, current_amplitudes=np.eye(2))


@pytest.mark.parametrize("complete_lower", [False, True])
def test_trajectory_energy_checks_the_rate_norm_separately(monkeypatch, tmp_path, complete_lower):
    """A small b tail need not mean a small db/dt tail."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    chi, U = np.zeros((len(ell), 2)), np.zeros((len(ell), 2))
    chi[basis.cosine_index_pairs.index((1, 0)), 0] = 1
    U[basis.cosine_index_pairs.index((3, 0)), 1] = 1
    H = spectral_energy.magnetic_energy(ell, chi, U, np.zeros((2, len(ell), 1)), np.zeros((1, 1)))
    # Tiny high-degree field amplitude, but a large high-degree rate.
    # These are prescribed fields for an integration identity, not a
    # physical solution inferred from the dummy boundary-work matrix.
    states = np.array([[1, 1e-3], [2, 2e-3], [1, 3e-3]])
    rates = np.array([[0, 0], [0.1, 2], [-0.2, 3]])
    source = tmp_path / "source.npz"
    np.savez(source, degree=3, coordinates=np.eye(1), coefficients=np.zeros((2, 3, len(ell), 1)))
    history = tmp_path / "history.npz"
    np.savez(
        history,
        H=H,
        D=np.eye(2),
        f=np.ones(2),
        state=states,
        rate=rates,
        times=[0, 1, 2],
        energy_degree=3,
        lower_jump=chi,
        upper_trace=U,
        lower_free_space_gram=chi.T
        @ ((INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2)[:, None] * chi),
    )
    lower_check = tmp_path / "lower.json"
    exact_energy = np.einsum("ti,ij,tj->t", states, H, states) / 2
    exact_rate = np.einsum("ti,ij,tj->t", states, H, rates)
    if complete_lower:
        lower_check.write_text(
            json.dumps(
                dict(
                    history_sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                    times=[0, 1, 2],
                    original_lower_energy_representation="surface-green",
                    options=dict(near_order=4, order=4),
                    energy=exact_energy.tolist(),
                    energy_rate=exact_rate.tolist(),
                )
            )
        )
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                energy_resolution=dict(numerically_resolved=True),
                options=dict(sources=str(source)),
                provenance={str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
            )
        )
    )
    output = tmp_path / "checks.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(directory / "trace_energy_check.py"),
            "--history",
            str(history),
            "--degrees",
            *(["3"] if complete_lower else ["1", "3"]),
            "--orders",
            "24",
            *(["--lower-energy-checks", str(lower_check)] if complete_lower else []),
            "--output",
            str(output),
        ],
    )
    runpy.run_path(str(directory / "trace_energy_check.py"), run_name="__main__")
    report = json.loads(output.read_text())
    expected = np.einsum("ti,ij,tj->t", rates, H, rates)
    np.testing.assert_allclose(report["assembled_magnetic_rate_squared_norm"], expected)
    if complete_lower:
        assert report["options"]["lower_energy_checks"] == [str(lower_check)]
        combined = report["complete_lower_energy_results"][0]
        np.testing.assert_allclose(combined["energy"], exact_energy, rtol=3e-14)
        np.testing.assert_allclose(combined["energy_rate"], exact_rate, rtol=3e-14)
        return
    low, full = report["results"]
    np.testing.assert_allclose(full["magnetic_rate_squared_norm"], expected, rtol=3e-14)
    np.testing.assert_allclose(low["magnetic_rate_squared_norm"], rates[:, 0] ** 2 * H[0, 0])
    assert max(abs(np.array(low["relative_energy_change_from_assembly"]))) < 1e-3
    assert max(np.array(low["magnetic_rate_squared_norm"])[1:] / expected[1:]) < 1e-2


def test_reconstructed_boundary_load_preserves_cf_df_and_physical_measure(monkeypatch):
    """One synthesis preserves vector axes, area and continuity."""
    directory = (
        Path(__file__).resolve().parents[1]
        / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    functions = runpy.run_path(str(directory / "trace_loads.py"))
    basis = SHBasis(3, 3, legendre_method="scipy")
    rule = functions["boundary_rule"]({}, lower=True, order=12, longitudes=24)
    np.testing.assert_allclose(rule["weights"].sum(), 4 * np.pi * INNER**2, rtol=2e-15)
    coefficients = np.random.default_rng(715).normal(size=(2, basis.coefficient_count, 4))
    value = functions["boundary_load"](basis, coefficients, rule["points"])
    _, normal, _, G = spherical_arrays(rule["points"], basis)
    expected = np.stack(
        [
            G @ coefficients[0, :, k] + np.cross(normal, G @ coefficients[1, :, k])
            for k in range(4)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(value, expected, atol=2e-15)
    # Global surface-current continuity, independent of local curl.
    divergence = surface_curl_coefficients(
        rule["points"],
        rule["weights"],
        np.cross(normal, value.transpose(2, 0, 1)).transpose(1, 2, 0),
        basis,
    )
    ell = np.asarray(basis.n)
    np.testing.assert_allclose(
        divergence, -(ell * (ell + 1) / INNER)[:, None] * coefficients[0], atol=3e-13
    )


def test_shared_current_basis_preserves_all_refined_profiles():
    """One raw family, with distinct physical amplitudes and no fit."""
    from scripts.tools.check_igrf_loaded import source_profile

    embed = spectral_energy.refined_current_coordinates
    rng = np.random.default_rng(784)
    Q, T = rng.normal(size=(350, 7)), rng.normal(size=(42, 4))
    S, degree, m = embed(Q, 3, 20, T, 3)
    assert (degree, m) == (5, 20)
    x = rng.normal(size=S.shape[1])
    raw, old = S @ x, Q @ x[:7]
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    for region, first in (("closed", 0), ("cap", 1), ("cap", 2)):
        u = (
            np.linspace(INNER + 0.03, OUTER - 0.02, 5)
            if not first
            else np.linspace(OUTER + 0.1, 4, 5)
        )
        longitude = np.linspace(0.2, 4.7, 5)
        profile = source_profile(region, u, longitude, degree, m, cap_profile="grazing")
        actual = profile @ raw[first * size : (first + 1) * size]
        expected = (
            source_profile(region, u, longitude, 3, 12, cap_profile="grazing")
            @ old[first * 100 : (first + 1) * 100]
        )
        if not first:
            columns = np.ones((4, 41), bool)
            columns[:4, :25] = False
            expected += (
                source_profile(region, u, longitude, 3, 20, cap_profile="grazing")[
                    :, columns.ravel()
                ]
                @ x[7:71]
            )
        else:
            expected += (
                source_profile(region, u, longitude, 5, 3, cap_profile="grazing")
                @ T
                @ x[71 + 4 * (first - 1) : 71 + 4 * first]
            )
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-14)
    for leg in (0, 1):
        np.testing.assert_allclose(
            raw[3 * size + leg * width : 3 * size + leg * width + 25],
            old[300 + leg * 25 : 325 + leg * 25],
            atol=2e-15,
            rtol=2e-15,
        )


def test_shell_current_contraction_preserves_volume_and_sheet_moments(geometry):
    """Integrating states directly is the same unfiltered linear map."""
    basis = SHBasis(6, 6, legendre_method="scipy")
    coordinates = np.random.default_rng(729).normal(size=(33, 5))
    options = dict(radial_degree=2, longitude_degree=1, order=12, longitudes=24)
    raw = shell_current_moments(geometry, basis, 1.27, **options)
    actual = shell_current_moments(geometry, basis, 1.27, coordinates=coordinates, **options)
    np.testing.assert_allclose(actual, raw @ coordinates, rtol=3e-13, atol=2e-14)


def test_current_energy_preparation_reuses_only_identical_source_columns(
    geometry, monkeypatch, tmp_path
):
    """Retain old FAC moments and add every new mode."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    functions = runpy.run_path(str(directory / "trace_energy.py"))
    main, embed = functions["main"], functions["refined_current_coordinates"]
    gpath = tmp_path / "geometry.npz"
    saved_geometry = {}
    for region, chart in geometry.items():
        saved_geometry.update(
            {region + "_" + key: chart[key] for key in ("coefficients", "derivatives", "orders")}
        )
        saved_geometry[region + "_inner"] = chart["boundaries"][INNER]["coefficients"]
        if region == "cap":
            saved_geometry[region + "_upper"] = chart["boundaries"][OUTER]["coefficients"]
    np.savez(gpath, **saved_geometry)
    geometry_hash = hashlib.sha256(gpath.read_bytes()).hexdigest()
    rng = np.random.default_rng(429)
    Q, cap = rng.normal(size=(350, 2)), rng.normal(size=(42, 2))
    reports = []
    for p in (3, 5):
        path = tmp_path / f"steady{p}.json"
        np.savez(path.with_suffix(".npz"), coordinates=Q, cap_coordinates=cap)
        report = dict(
            sha256=hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest(),
            options=dict(
                geometry=str(gpath),
                closed_degree=p,
                closed_longitude_degree=20,
                cap_degree=5,
                cap_longitude_degree=3,
            ),
            provenance={str(gpath): geometry_hash},
        )
        path.write_text(json.dumps(report))
        reports.append(path)
    old, _, _ = embed(Q, 3, 20, cap, 3)
    new, _, _ = embed(Q, 5, 20, cap, 3)
    raw_moments = rng.normal(size=(2, 3, 15, len(old)))
    old_values = raw_moments @ old
    previous = tmp_path / "previous.npz"
    np.savez(
        previous,
        coefficients=old_values,
        coordinates=old,
        degree=3,
        lower_moments=np.zeros((15, 250)),
        upper_moments=np.zeros((15, 25)),
    )
    previous.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                options=dict(
                    steady=str(reports[0]),
                    degree=3,
                    radial_order=2,
                    source_order=4,
                    source_longitudes=8,
                ),
                provenance={
                    str(gpath): geometry_hash,
                    str(reports[0]): hashlib.sha256(reports[0].read_bytes()).hexdigest(),
                },
            )
        )
    )
    calls = []

    def integrate(geometry, basis, coordinates, **options):
        calls.append(coordinates.copy())
        assert (options["radial_degree"], options["longitude_degree"]) == (5, 20)
        return dict(coefficients=raw_moments @ coordinates)

    monkeypatch.setitem(main.__globals__, "prepare_energy_currents", integrate)
    destination = tmp_path / "extended.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(directory / "trace_energy.py"),
            "--prepare",
            "--steady",
            str(reports[1]),
            "--sources",
            str(destination),
            "--reuse-sources",
            str(previous),
            "--degree",
            "3",
            "--radial-order",
            "2",
            "--source-order",
            "4",
            "--source-longitudes",
            "8",
        ],
    )
    main()
    assert len(calls) == 1
    assert calls[0].shape[1] == 82
    with np.load(destination) as saved:
        np.testing.assert_array_equal(saved["coordinates"], new)
        np.testing.assert_allclose(saved["coefficients"], raw_moments @ new, atol=1e-12)
        # Old source moments survive bit for bit, including cap and
        # sheet columns moved by insertion of the new closed modes.
        positions = [np.flatnonzero(np.all(new == column[:, None], axis=0))[0] for column in old.T]
        np.testing.assert_array_equal(saved["coefficients"][..., positions], old_values)


@pytest.mark.parametrize("radius", [INNER, OUTER])
def test_boundary_source_moments_recover_the_exact_dipole_flux(geometry, radius):
    """Check j_r=2*cos(theta)/r^3 at both ends of alpha=1 tubes."""
    basis = SHBasis(6, 6, legendre_method="scipy")
    actual = boundary_flux_moments(
        geometry, basis, radius, radial_degree=1, longitude_degree=1, order=32, longitudes=48
    )
    alpha = np.zeros(24)
    alpha[0] = 1
    alpha[[6, 9, 12, 15]] = 0.5
    expected = np.zeros(basis.coefficient_count)
    expected[basis.cosine_index_pairs.index((1, 0))] = 8 * np.pi / (3 * radius)
    np.testing.assert_allclose(actual @ alpha, expected, atol=8e-7, rtol=3e-7)


def test_lower_current_continuity_includes_volume_fac_and_sheet_endpoints(geometry):
    """Weak div(K) includes rings; n cross grad(chi) adds no FAC.

    Constant-alpha dipole FAC has K_theta=-sin(theta)/a^2. Two equal
    half sheets add -sigma/(a R^2 sin(theta)) between their footprints.
    Integrate each smooth region, not a smoothed version of the jumps.
    """
    basis = SHBasis(6, 6, legendre_method="scipy")
    flux = boundary_flux_moments(
        geometry, basis, INNER, radial_degree=1, longitude_degree=1, order=32, longitudes=48
    )
    amplitudes = np.zeros(24)
    amplitudes[0] = 1
    amplitudes[[6, 9, 12, 15]] = 0.5
    amplitudes[[18, 21]] = 0.3
    z, w = roots_legendre(24)
    footprint = np.sqrt(1 - INNER / OUTER)
    phi = np.arange(32) * 2 * np.pi / 32
    divergence = np.zeros(basis.coefficient_count)
    for lo, hi in ((-1, -footprint), (-footprint, footprint), (footprint, 1)):
        mu = (lo + hi) / 2 + (hi - lo) * z / 2
        cosine, longitude = np.broadcast_arrays(mu[:, None], phi)
        sine = np.sqrt(1 - cosine**2)
        n = np.stack((sine * np.cos(longitude), sine * np.sin(longitude), cosine), axis=-1)
        e_theta = np.stack(
            (cosine * np.cos(longitude), cosine * np.sin(longitude), -sine), axis=-1
        )
        Ktheta = -sine / INNER**2
        if lo == -footprint:
            Ktheta -= 0.3 / (INNER * OUTER**2 * sine)
        K = (Ktheta[..., None] * e_theta).reshape(-1, 3)
        n = n.reshape(-1, 3)
        gradient = spherical_arrays(INNER * n, basis)[3][
            ..., basis.cosine_index_pairs.index((3, 2))
        ]
        K += np.cross(n, gradient / INNER)
        weights = np.repeat(w, len(phi)) * (hi - lo) / 2 * INNER**2 * 2 * np.pi / len(phi)
        # curl_S(n cross K) = div_S K; this independent surface
        # identity checks the sign and the physical-area normalization.
        divergence += surface_curl_coefficients(INNER * n, weights, np.cross(n, K), basis)
    norm = INNER**2 * 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    np.testing.assert_allclose(divergence + (flux @ amplitudes) / norm, 0, atol=8e-7)


def test_refined_lower_work_keeps_every_pairing_of_the_same_physical_field(geometry, monkeypatch):
    """An analytic duplicate source has exactly the native dipole work.

    This tests cross terms too, not just positivity or diagonal energy.
    The unused upper trace has no lower sheet current.
    """
    directory = (
        Path(__file__).resolve().parents[1]
        / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    assemble = runpy.run_path(str(directory / "lower_work_control.py"))["lower_work"]
    monkeypatch.setitem(assemble.__globals__, "igrf_snapshot", lambda: dipole)
    source = chart_quadrature(geometry, "inner", order=6, longitudes=32, coordinate="dipole_mu")
    source["footprint_potential"] = np.zeros((len(source["points"]), 7, 1))
    source["footprint_potential"][:, 4, 0] = 1  # grad(x), up to its unused normal component.
    source["sheet_current"] = np.zeros((len(source["points"]), 3, 1))
    labels = np.array([[0.4, 0.3, 1]])
    _, J = tube_jacobian(geometry["closed"], labels)
    raw, _ = lower_interface_traces(
        labels,
        np.array([0]),
        np.array([0]),
        J[:, :, 0],
        radial_degree=5,
        longitude_degree=12,
        radial_intervals=1,
    )
    S = np.zeros((raw.shape[-1], 2))
    S[[0, 1], [0, 1]] = 1
    basis = SHBasis(2, 2, legendre_method="scipy")
    count = basis.coefficient_count
    projection = np.zeros((count, raw.shape[-1]))
    h = dict(
        H=np.zeros((count + 5, count + 5)),
        coordinates=np.eye(1),
        lower_potential_degree=2,
        lower_interface_order=5,
        lower_interface_logarithmic=False,
        lower_interface_shared_footprints=False,
        lower_interface_intervals=1,
        lower_interface_coordinates=S,
        lower_interface_projection=projection @ S,
        upper_interface_start=count + 2,
        upper_interface_coefficients=np.zeros((1, 1)),
    )
    rows, D = assemble(h, source, geometry, projection, order=8, longitudes=32)
    np.testing.assert_array_equal(rows, np.r_[np.arange(count + 2), count + 3, count + 4])
    native = basis.cosine_index_pairs.index((1, 1))
    np.testing.assert_allclose(D[:, -2], -2 / 3 * D[:, native], atol=3e-17)
    np.testing.assert_allclose(D[-2], -2 / 3 * D[native], atol=3e-17)
    np.testing.assert_array_equal(D[-1], 0)
    np.testing.assert_array_equal(D[:, -1], 0)


@pytest.mark.parametrize("radius", [1.12, 1.37, 1.49998])
def test_current_shells_preserve_constant_alpha_and_sheet_flux(geometry, radius):
    """For alpha=1, j=B0; a sheet has an analytic normal moment."""
    with backend_context("numpy"):
        basis = SHBasis(6, 6, legendre_method="scipy")
        moments = shell_current_moments(
            geometry, basis, radius, radial_degree=1, longitude_degree=1, order=28, longitudes=32
        )
        alpha = np.zeros(24)
        alpha[0] = 1
        alpha[[6, 9, 12, 15]] = 0.5  # (P0+P1)/(2*t) = 1 on both caps.
        actual = moments @ alpha
        expected = np.zeros_like(actual)
        index = basis.cosine_index_pairs.index((1, 0))
        expected[:, index] = [2 / radius**3, -1 / radius**3, 0]
        np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=5e-7)
        # Independent Cartesian synthesis: neither projection accuracy
        # nor matching Ampere coefficients alone establish j=alpha B0.
        points = np.array([[0.3, 0.7, 0.4], [-0.8, 0.2, -0.1]])
        points *= radius / np.linalg.norm(points, axis=1)[:, None]
        _, normal, Y, gradient = spherical_arrays(points, basis)
        represented = (
            normal * (Y @ actual[0])[:, None]
            + gradient @ actual[1]
            + np.cross(normal, gradient @ actual[2])
        )
        np.testing.assert_allclose(represented, dipole(points)[0], atol=2e-6, rtol=2e-6)
        mu = np.sqrt(1 - radius / OUTER)
        sheet = moments[0, :, 18] + moments[0, :, 21]
        expected = np.zeros_like(sheet)
        for i, (n, m) in enumerate(basis.cosine_index_pairs):
            if m == 0:
                expected[i] = (
                    (2 * n + 1)
                    * (eval_legendre(n, mu) - eval_legendre(n, -mu))
                    / (2 * radius**2 * OUTER**2)
                )
        np.testing.assert_allclose(sheet, expected, atol=5e-8, rtol=5e-7)


def test_current_harmonic_truncation_does_not_preserve_ideality():
    """A smooth exact FAC is a counterexample, without any sheets.

    For a dipole, alpha=sin(theta)^2/r is constant along each line.
    j=alpha B0 has only degrees 1 and 3, with the coefficients below.
    Keeping degree 1 is a valid moment projection but changes its
    direction. Therefore E.B0=0 does not imply E.j_projected=0.
    An energy form cannot discard that volume work on this basis.
    """
    with backend_context("numpy"):
        basis = SHBasis(3, 3, legendre_method="scipy")
        points = np.array([[0.3, 0.7, 0.4], [-0.8, 0.2, -0.1]])
        radius = 1.3
        points *= radius / np.linalg.norm(points, axis=1)[:, None]
        _, normal, Y, gradient = spherical_arrays(points, basis)
        moments = np.zeros((2, basis.coefficient_count))
        l1 = basis.cosine_index_pairs.index((1, 0))
        l3 = basis.cosine_index_pairs.index((3, 0))
        moments[:, [l1, l3]] = np.array([[4 / 5, -4 / 5], [-4 / 5, 2 / 15]]) / radius**4
        full = normal * (Y @ moments[0])[:, None] + gradient @ moments[1]
        B = dipole(points)[0]
        exact = (1 - normal[:, 2] ** 2)[:, None] / radius * B
        np.testing.assert_allclose(full, exact, atol=5e-16)
        moments[:, l3] = 0
        truncated = normal * (Y @ moments[0])[:, None] + gradient @ moments[1]
        azimuth = np.cross([0, 0, 1], normal)
        electric = np.cross(azimuth, B)
        np.testing.assert_allclose(np.sum(electric * full, axis=1), 0, atol=1e-16)
        work = 4 / 5 * normal[:, 2] * (1 - normal[:, 2] ** 2) / radius**7
        np.testing.assert_allclose(np.sum(electric * truncated, axis=1), work, atol=1e-16)
        assert np.all(abs(work) > 0.01)


def test_spectral_potential_sources_match_the_continuous_green_kernel(geometry):
    """Verify the kernel's harmonic normalization and radial sign."""
    with backend_context("numpy"):
        basis = SHBasis(32, 32, legendre_method="scipy")
        F, upper = potential_source_moments(
            dipole, geometry, basis, radial_degree=1, longitude_degree=1, order=40, longitudes=80
        )
        # The axisymmetric dipole grazing curve has no oblique lifting.
        np.testing.assert_allclose(upper, 0, atol=3e-15)
        points = np.array([[0.2, 0.4, 0.7], [-0.8, 0.3, 0.2]])
        points *= 1.47 / np.linalg.norm(points, axis=-1)[:, None]
        table = dict(
            points=points,
            labels=np.array([[0.3, 0.7, 0.2], [0.7, 1.3, 0.2]]),
            region=np.array([1, 0]),
        )
        reference, _ = lower_potential_array(
            dipole,
            geometry,
            table,
            order=24,
            radial_degree=1,
            longitude_degree=1,
            transmission_lifting=True,
            grazing_lifting=True,
        )
        r, normal, Y, gradient = spherical_arrays(points, basis)
        n = np.asarray(basis.n)
        psi = (INNER / r[:, None]) ** (n + 1) / (4 * np.pi * (n + 1))
        B = (-normal[..., None] * Y[:, None] * (n + 1) + gradient) * (psi / r[:, None])[:, None]
        np.testing.assert_allclose(B @ F, reference[:, :3], atol=8e-7, rtol=8e-5)


def test_shell_green_energy_matches_closed_dipole_integral(geometry):
    """B=sin(theta)/r^2 e_phi gives H=8*pi/3*(1/a-1/R)."""
    with backend_context("numpy"):
        basis = SHBasis(3, 3, legendre_method="scipy")
        alpha = np.zeros((24, 1))
        alpha[0] = 1
        alpha[[6, 9, 12, 15]] = 0.5
        currents = prepare_energy_currents(
            geometry,
            basis,
            alpha,
            radial_order=16,
            radial_degree=1,
            longitude_degree=1,
            order=24,
            longitudes=12,
        )
        H, ball = magnetic_energy(
            currents,
            0,
            np.empty((basis.coefficient_count, 0)),
            np.zeros((basis.coefficient_count, 3)),
            order=24,
        )
        np.testing.assert_allclose(H[0, 0], 8 * np.pi / 3 * (1 / INNER - 1 / OUTER), rtol=2e-6)
        np.testing.assert_allclose(ball, 0, atol=1e-12)


@pytest.mark.parametrize("degree,order,longitudes", [(24, 64, 64), (64, 80, 160)])
def test_high_degree_shell_quadrature_does_not_alias_a_smooth_current(
    geometry, degree, order, longitudes
):
    """Near grazing, resolve harmonic moments as well as the logarithm.

    A constant alpha has no high-degree current. Its zero moments are
    an independent check of a quadrature intended for singular modes.
    """
    with backend_context("numpy"):
        basis = SHBasis(degree, degree, legendre_method="scipy")
        radius = 1.4998
        moments = shell_current_moments(
            geometry,
            basis,
            radius,
            radial_degree=1,
            longitude_degree=0,
            order=order,
            longitudes=longitudes,
        )
        alpha = np.zeros(8)
        alpha[0] = 1
        alpha[[2, 3, 4, 5]] = 0.5
        expected = np.zeros((3, basis.coefficient_count))
        expected[:, basis.cosine_index_pairs.index((1, 0))] = [2 / radius**3, -1 / radius**3, 0]
        np.testing.assert_allclose(moments @ alpha, expected, rtol=2e-6, atol=2e-7)


def test_regional_energy_control_undoes_native_overlap_without_changing_fields(monkeypatch):
    """The restricted diagnostic restores the raw scalar subspace."""
    import runpy
    from pathlib import Path

    directory = Path("docs/validation/igrf_interface_potential_audit_2026-10-14")
    monkeypatch.syspath_prepend(str(directory))
    weakest = runpy.run_path(str(directory / "trace_potential_tail.py"))[
        "weakest_regional_direction"
    ]
    basis = SHBasis(4, 4, legendre_method="scipy")
    ell = np.asarray(basis.n)
    native = ell <= 2
    size = int(native.sum())
    rng = np.random.default_rng(182)
    raw = rng.normal(size=(len(ell), 3))
    coordinates = np.array([[2.0, 0.3, 0.0], [0.0, 0.5, 0.2], [0.0, 0.0, 1.3]])
    factor = -INNER * (2 * ell[native] + 1) / (ell[native] * (ell[native] + 1))
    C = np.zeros((len(ell), size + 3))
    C[np.flatnonzero(native), np.arange(size)] = factor
    C[~native, size:] = raw[~native] @ coordinates
    h = dict(
        lower_jump=C,
        trial_lower_potential_degree=2,
        trial_upper_interface_start=size + 3,
        trial_lower_interface_coordinates=coordinates,
        trial_projection=raw[native],
    )
    amplitude, value = weakest(h, ell)
    raw_amplitude = coordinates @ amplitude[size:]
    np.testing.assert_allclose(C @ amplitude, raw @ raw_amplitude, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(amplitude[:size] * factor, raw[native] @ raw_amplitude)
    assert value > 0


def test_regular_upper_enrichment_has_exact_energy_and_no_lower_current():
    """Green's identity gives integral |grad psi|^2 = R*l*norm."""
    basis = SHBasis(4, 4, legendre_method="scipy")
    current = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=np.zeros((1, 3, basis.coefficient_count, 0)),
        current_coordinates=np.zeros((0, 0)),
    )
    H, _ = magnetic_energy(
        current,
        1,
        np.empty((basis.coefficient_count, 0)),
        np.empty((basis.coefficient_count, 0)),
        order=12,
        upper_degree=4,
    )
    n = np.asarray(basis.n)
    extra = n[n > 1]
    np.testing.assert_allclose(
        H[6:, 6:], np.diag(OUTER * extra * 4 * np.pi / (2 * extra + 1)), rtol=2e-14, atol=2e-14
    )
