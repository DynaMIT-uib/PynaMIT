"""Independent forms, gauges and energy of the sphere solve."""

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry
from tests.test_igrf_surface_form import form as form
from tests.test_igrf_surface_form import prepare

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("complex_values", [False, True])
def test_shifted_sphere_keeps_constant_and_matches_physical_quadrature(
    form, geometry, complex_values
):
    """No point Dirichlet condition and no radius-scaled Laplacian."""
    from scripts.tools.check_igrf_currents import INNER
    from surface_resolvent import sphere_operators

    scalar, _, _, _ = prepare(form, geometry, 0)
    K, M, _, free, _ = sphere_operators(scalar, INNER)
    rng = np.random.default_rng(84)
    values = rng.normal(size=(*scalar.shape, 3))
    if complex_values:
        values = values + 1j * rng.normal(size=values.shape)
    values[[0, -1], 1:] = 0
    flat = values.reshape(-1, 3)[free]
    expected_K = scalar.gradient_work(scalar.gradient(values)).reshape(-1, 3)[free]
    expected_M = scalar.flux_work(scalar.values(values) * scalar.weights[..., None] / INNER**2)
    np.testing.assert_allclose(K @ flat, expected_K, rtol=4e-13, atol=4e-13)
    np.testing.assert_allclose(M @ flat, expected_M.reshape(-1, 3)[free], rtol=4e-13, atol=4e-13)
    constant = np.zeros(scalar.shape)
    constant[:, 0] = 1
    constant = constant.ravel()[free]
    np.testing.assert_allclose(K @ constant, 0, atol=3e-13)
    np.testing.assert_allclose(
        constant @ M @ constant, scalar.weights.sum() / INNER**2, rtol=2e-14
    )
    np.testing.assert_allclose(
        flat.conj().T @ (K @ flat), (K @ flat).conj().T @ flat, rtol=3e-13, atol=3e-13
    )


@pytest.mark.parametrize("beta", [1e-12, 1e-4, 1.0, 4.0])
def test_shifted_preconditioner_solves_the_full_metric(form, geometry, beta):
    """The preconditioner does not replace the physical metric."""
    from scipy.sparse.linalg import cg
    from scripts.tools.check_igrf_currents import INNER
    from surface_resolvent import sphere_operators

    scalar, _, _, _ = prepare(form, geometry, 0)
    K, M, inverse, _, _ = sphere_operators(scalar, INNER)
    exact = np.random.default_rng(205).normal(size=K.shape[0])
    A = M + beta * K
    rhs = A @ exact
    solved, info = cg(A, rhs, M=inverse(beta), rtol=1e-12, atol=0, maxiter=120)
    assert info == 0
    np.testing.assert_allclose(solved, exact, rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize("upper", [False, True])
def test_resolvent_energy_matches_independent_dense_spectrum(form, geometry, upper):
    """Remove the constant by its mean, not eigenvalue clipping."""
    from scipy.linalg import eigh
    from scripts.tools.check_igrf_currents import INNER
    from surface_resolvent import energy_work, sphere_operators

    scalar, _, _, _ = prepare(form, geometry, 0)
    K, M, inverse, free, _ = sphere_operators(scalar, INNER)
    constant = np.zeros(scalar.shape)
    constant[:, 0] = 1
    constant = constant.ravel()[free]
    mass = M @ np.eye(len(free))
    mean = mass @ constant
    Q = np.eye(len(free))[:, 1:] - constant[:, None] * (mean[1:] / (mean @ constant))
    values = Q @ np.random.default_rng(494).normal(size=(Q.shape[1], 2))
    stiffness = scalar.gradient_work(scalar.gradient(np.eye(np.prod(scalar.shape))[:, free]))
    stiffness = stiffness.reshape(np.prod(scalar.shape), -1)[free]
    eigenvalues, vectors = eigh(Q.T @ stiffness @ Q, Q.T @ mass @ Q)
    assert eigenvalues.min() > 0
    modes = vectors.T @ Q.T @ mass @ values
    root = np.sqrt(1 + 4 * eigenvalues)
    symbol = 2 * INNER * eigenvalues / (root + 1) if upper else INNER * eigenvalues / root
    reference = modes.T @ (symbol[:, None] * modes)
    work, solves = energy_work(K, M, inverse, values, INNER, upper=upper, order=256, rtol=2e-12)
    np.testing.assert_allclose(values.T @ work, reference, rtol=2e-9, atol=2e-9)
    expected_work = mass @ Q @ vectors @ (symbol[:, None] * modes)
    reverse, _ = energy_work(
        K, M, inverse, values, INNER, upper=upper, order=256, rtol=2e-12, transpose=True
    )
    np.testing.assert_allclose(work, expected_work, rtol=3e-9, atol=2e-9)
    np.testing.assert_allclose(reverse, expected_work, rtol=3e-9, atol=2e-9)
    assert max(row["residual"] for row in solves) < 2e-10


@pytest.mark.parametrize("upper", [False, True])
def test_fractional_energy_matches_physical_solid_harmonics(form, geometry, upper):
    """A geographic l=1/l=2 field has known energy on either sphere."""
    from fractional_igrf_check import sphere_form
    from scipy.sparse.linalg import cg
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from surface_resolvent import energy_work, sphere_operators

    radius = OUTER if upper else INNER
    scalar = sphere_form(
        geometry, upper=upper, intervals=8, m=3, degree=7, order=16, longitudes=24
    )
    K, M, inverse, free, _ = sphere_operators(scalar, radius)
    n = scalar.normal
    fields = np.stack((n[..., 2], n[..., 0] * n[..., 1]), axis=-1)
    rhs = scalar.flux_work(fields * (scalar.weights / radius**2)[..., None]).reshape(-1, 2)[free]
    values = []
    for load in rhs.T:
        solved, info = cg(M, load, M=inverse(0), rtol=1e-12, atol=0)
        assert info == 0
        values.append(solved)
    values = np.column_stack(values)
    work, _ = energy_work(K, M, inverse, values, radius, upper=upper, rtol=2e-12)
    symbol = radius * (np.array([1, 2]) if upper else np.array([2 / 3, 6 / 5]))
    expected = np.diag(symbol * 4 * np.pi / [3, 15])
    np.testing.assert_allclose(values.T @ work, expected, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(scalar.weights.sum(), 4 * np.pi * radius**2, rtol=1e-8)


@pytest.mark.parametrize("charts", [2, 4])
@pytest.mark.parametrize("warped", [False, True])
def test_auxiliary_refinement_keeps_physical_values_and_gradients(form, charts, warped):
    """The energy observer refines its space, not the supplied field."""
    from experiments.igrf.surface_scalar import splines
    from scipy.interpolate import BSpline
    from surface_resolvent import prolong

    coarse, fine = splines(4, 7), splines(12, 7)
    nc, nf = len(coarse.c), len(fine.c)
    rng = np.random.default_rng(421)
    values = rng.normal(size=(charts * (nc - 1) + 1, 5, 2))
    coarse_bases, fine_bases = (
        tuple(
            BSpline(basis.t ** (1 + patch / 2 if warped else 1), basis.c, basis.k)
            for patch in range(charts)
        )
        for basis in (coarse, fine)
    )
    refined = prolong(values, coarse_bases, fine_bases)
    q = rng.uniform(0, 1, 79)
    for patch in range(charts):
        old = values[patch * (nc - 1) + np.arange(nc)]
        new = refined[patch * (nf - 1) + np.arange(nf)]
        if patch < charts // 2:
            old, new = old[::-1], new[::-1]
        for d in (0, 1):
            expected = np.einsum("qi,imf->qmf", coarse_bases[patch](q, nu=d), old)
            actual = np.einsum("qi,imf->qmf", fine_bases[patch](q, nu=d), new)
            np.testing.assert_allclose(actual, expected, rtol=4e-12, atol=4e-12)


def test_auxiliary_refinement_requires_actual_nested_knots(form):
    """Matching counts do not establish nested scalar spaces."""
    from experiments.igrf.surface_scalar import splines
    from scipy.interpolate import BSpline
    from surface_resolvent import prolong

    coarse = splines(4, 3)
    fine = splines(12, 3)
    different = BSpline(fine.t**2, fine.c, fine.k)
    values = np.random.default_rng(645).normal(size=(2 * (len(coarse.c) - 1) + 1, 2))
    with pytest.raises(ValueError, match="contain"):
        prolong(values, (coarse, coarse), (different, different))
    # One genuine knot insertion need not multiply an interval count.
    inserted = coarse.insert_knot(0.37)
    fine = BSpline(inserted.t, np.eye(len(inserted.c)), inserted.k)
    result = prolong(values, (coarse, coarse), (fine, fine))
    np.testing.assert_allclose(
        result[: len(fine.c)], inserted.c[::-1, ::-1] @ values[: len(coarse.c)]
    )


@pytest.mark.parametrize("upper", [False, True])
def test_nested_scalar_energy_decreases_without_changing_the_trace(form, geometry, upper):
    """Check the variational bound on mixed physical fields."""
    from fractional_igrf_check import sphere_form
    from scipy.linalg import eigvalsh
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from surface_resolvent import energy_work, scalar_refinement_operator, sphere_operators

    radius = OUTER if upper else INNER
    coarse = sphere_form(
        geometry, upper=upper, intervals=4, m=3, degree=3, order=24, longitudes=32
    )
    physical_free = np.setdiff1d(np.arange(np.prod(coarse.shape)), coarse.fixed)
    values = np.random.default_rng(511).normal(size=(len(physical_free), 4))
    grams, gradients = [], []
    for intervals in (4, 8):
        auxiliary = sphere_form(
            geometry, upper=upper, intervals=intervals, m=3, degree=3, order=24, longitudes=32
        )
        K, M, inverse, free, _ = sphere_operators(auxiliary, radius)
        E, indices = scalar_refinement_operator(coarse, auxiliary, free)
        np.testing.assert_array_equal(indices, physical_free)
        trace = E(values)
        work, _ = energy_work(K, M, inverse, trace, radius, upper=upper, rtol=2e-12)
        grams.append(trace.T @ work)
        gradients.append(trace.T @ (K @ trace))
    np.testing.assert_allclose(gradients[0], gradients[1], rtol=2e-11, atol=2e-11)
    scale = np.linalg.norm(grams[0])
    assert eigvalsh(grams[0] - grams[1]).min() >= -1e-10 * scale
    assert eigvalsh(grams[1]).min() > 0
    assert eigvalsh(radius * gradients[1] - grams[1]).min() >= -1e-10 * scale


def test_zero_scalar_energy_requires_no_shifted_solves(form, geometry):
    """The zero right-hand side has exact zero energy and work."""
    from scripts.tools.check_igrf_currents import INNER
    from surface_resolvent import energy_work, sphere_operators

    scalar, _, _, _ = prepare(form, geometry, 0)
    K, M, inverse, free, _ = sphere_operators(scalar, INNER)
    work, solves = energy_work(K, M, inverse, np.zeros((len(free), 2)), INNER, upper=False)
    np.testing.assert_array_equal(work, 0)
    assert solves == []


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("kind", ["integer", "real", "complex"])
@pytest.mark.parametrize("warped", [False, True])
def test_scalar_embedding_keeps_fields_and_returns_physical_work(
    form, geometry, upper, kind, warped
):
    """Refinement and its adjoint do not fit or filter fields."""
    from fractional_igrf_check import sphere_form
    from scipy.interpolate import BSpline
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from surface_resolvent import scalar_refinement_operator, sphere_operators

    coarse = sphere_form(geometry, upper=upper, intervals=4, m=2, degree=3, order=8, longitudes=16)
    fine = sphere_form(geometry, upper=upper, intervals=8, m=4, degree=3, order=8, longitudes=16)
    if warped:
        coarse, fine = (
            form.SurfaceForm(
                scalar.patch,
                scalar.q,
                scalar.dual,
                scalar.normal,
                scalar.weights,
                charts=scalar.charts,
                intervals=scalar.local_count - scalar.degree,
                m=(scalar.width - 1) // 2,
                degree=scalar.degree,
                bases=tuple(
                    BSpline(basis.t ** (1 + patch / 2), basis.c, basis.k)
                    for patch, basis in enumerate(scalar.bases)
                ),
            )
            for scalar in (coarse, fine)
        )
    _, _, _, target, _ = sphere_operators(fine, OUTER if upper else INNER)
    E, free = scalar_refinement_operator(coarse, fine, target)
    rng = np.random.default_rng(562)
    values = (
        rng.integers(-3, 4, size=(len(free), 2, 3))
        if kind == "integer"
        else rng.normal(size=(len(free), 2, 3))
    )
    if kind == "complex":
        values = values + 1j * rng.normal(size=values.shape)
    actual = E(values)
    full = np.zeros((np.prod(fine.shape), 6), dtype=actual.dtype)
    full[target] = actual.reshape(len(target), 6)
    supplied = np.zeros((np.prod(coarse.shape), 6), dtype=values.dtype)
    supplied[free] = values.reshape(len(free), 6)
    observer = form.SurfaceForm(
        fine.patch,
        fine.q,
        fine.dual,
        fine.normal,
        fine.weights,
        charts=coarse.charts,
        intervals=4,
        m=2,
        degree=3,
        bases=coarse.bases,
    )
    for evaluate in ("values", "gradient"):
        expected = getattr(observer, evaluate)(supplied.reshape(*coarse.shape, -1))
        observed = getattr(fine, evaluate)(full.reshape(*fine.shape, -1))
        np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=2e-12)
    work = rng.normal(size=actual.shape) + 1j * rng.normal(size=actual.shape)
    np.testing.assert_allclose(
        np.vdot(actual, work), np.vdot(values, E.adjoint()(work)), rtol=2e-14
    )
    assert E.materialized_matrix is None


def test_fractional_self_forms_compose_with_complete_magnetic_energy(form, geometry):
    """Physical volume energy checks tied/free potentials and currents.

    Both free boundary scalars are independent, with the physical
    upper minus sign. No equilibrium scalar solve enters this test.
    """
    from experiments.igrf.energy_checks import magnetic_volume_gram
    from experiments.igrf.spectral_energy import (
        magnetic_coordinate_operator,
        magnetic_energy_operator,
        radial_energy_blocks,
    )
    from fractional_igrf_check import sphere_form
    from kompe import SHBasis
    from kompe.math import as_linear_map, take_linear_map
    from scipy.sparse.linalg import cg
    from scipy.special import eval_legendre
    from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from surface_resolvent import (
        potential_self_operator,
        scalar_refinement_operator,
        sphere_operators,
    )

    rng = np.random.default_rng(902)
    basis = SHBasis(3, 0, legendre_method="scipy")
    ell, count, nc, nr = np.asarray(basis.n), 6, 2, 2
    L, U, Fl, Fu = rng.normal(size=(4, len(ell), 2))
    C = rng.normal(size=(nr, 3, len(ell), nc))
    Q = magnetic_coordinate_operator(
        as_linear_map(C, input_shape=(nc,), output_shape=C.shape[:-1]),
        *(as_linear_map(A) for A in (L, Fl, U, Fu)),
    )
    take = [take_linear_map((count,), np.arange(start, start + 2)) for start in (0, 2, 4)]
    self_forms = []
    for upper, radius, tied, independent, selection in (
        (False, INNER, L, Fl, take[1]),
        (True, OUTER, U, Fu, take[2]),
    ):
        coarse = sphere_form(
            geometry, upper=upper, intervals=8, m=1, degree=7, order=16, longitudes=12
        )
        fine = sphere_form(
            geometry, upper=upper, intervals=16, m=2, degree=7, order=12, longitudes=12
        )
        _, M, inverse, source, _ = sphere_operators(coarse, radius)
        physical = eval_legendre(ell, coarse.normal[..., 2, None])
        rhs = coarse.flux_work(physical * (coarse.weights / radius**2)[..., None]).reshape(
            -1, len(ell)
        )[source]
        coefficients = []
        for load in rhs.T:
            value, info = cg(M, load, M=inverse(0), rtol=1e-12, atol=0)
            assert info == 0
            coefficients.append(value)
        full = np.zeros((np.prod(coarse.shape), len(ell)))
        full[source] = np.column_stack(coefficients)
        full = full.reshape(*coarse.shape, len(ell))
        # Fix only the magnetic gauge of this represented harmonic.
        full[:, 0] -= full[0, 0].copy()
        S, target = potential_self_operator(fine, radius, upper=upper, rtol=2e-12)
        E, free = scalar_refinement_operator(coarse, fine, target)
        Y = full.reshape(-1, len(ell))[free]
        tied_map = as_linear_map(Y @ tied) @ take[0]
        free_map = as_linear_map(Y @ independent) @ selection
        total = E @ (tied_map - free_map if upper else tied_map + free_map)
        self_forms.append(total.adjoint() @ S @ total)
    blocks = radial_energy_blocks(ell, nr, green_order=64, energy_order=64)
    H = magnetic_energy_operator(ell, blocks, Q, *self_forms)
    sources = np.zeros((nr, 3, len(ell), count))
    sources[..., :nc] = C
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=sources
    )
    coordinates = Q(np.eye(count))
    boundary = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=96)
    expected = magnetic_volume_gram(
        currents, coordinates[0], coordinates[1] - OUTER * boundary[1, 1], order=96, green_order=96
    )
    fields, rates = rng.normal(size=(2, count, 2))
    actual = H(rates)
    np.testing.assert_allclose(actual, expected @ rates, rtol=3e-7, atol=3e-7)
    np.testing.assert_allclose(
        fields.T @ actual, (H.adjoint()(fields)).T @ rates, rtol=3e-10, atol=2e-10
    )
    assert np.linalg.norm(expected[:nc, nc:]) > 1e-3
    assert np.linalg.eigvalsh(expected[nc:, nc:]).min() > 0
    assert H.materialized_matrix is None
