"""Independent checks of the whole-sphere flux response."""

import numpy as np
import pytest
from experiments.igrf.spectral_energy import (
    magnetic_gram_with_boundary_potentials,
    potential_modes,
    scalar_harmonic_operator,
)
from kompe import SHBasis
from scripts.tools.boundary_flux_response import (
    INNER,
    OUTER,
    boundary_magnetic_work,
    joined_harmonic_lift,
    normal_response_potentials,
    split_normal_mass,
)
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.observe_coupled_energy import sphere_form

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_free_two_sphere_potential_mass_equals_volume_plus_lower_ball():
    """Compare all blocks, including both signs of the upper scalar."""
    from scipy.special import roots_legendre

    rng = np.random.default_rng(1903)
    ell = np.array([1, 2, 2, 6])
    n = len(ell)
    chi, upper = rng.normal(size=(2, n, 3))
    zero = np.zeros((n, n))
    chi = np.column_stack((chi, np.eye(n), zero))
    upper = np.column_stack((upper, zero, -np.eye(n)))
    normal = np.stack([potential_modes(ell, r, chi, upper)[0] for r in (INNER, OUTER)])
    norm = 4 * np.pi / (2 * ell + 1)
    br = normal[0]
    expected = br.T @ ((INNER**3 * norm / ell)[:, None] * br)
    weights = norm * np.stack((np.ones(n), ell * (ell + 1), ell * (ell + 1)))
    z, w = roots_legendre(36)
    tor = rng.normal(size=(n, 3))
    for rad, dr in zip(
        (OUTER + INNER + (OUTER - INNER) * z) / 2, (OUTER - INNER) * w / 2, strict=True
    ):
        field = potential_modes(ell, rad, chi, upper)
        field[2, :, :3] = rad * tor
        expected += dr * rad**2 * np.einsum("ch,chi,chj->ij", weights, field, field)
    mass = magnetic_gram_with_boundary_potentials(expected[:3, :3], ell, normal[..., :3])
    np.testing.assert_allclose(mass, expected, rtol=4e-13, atol=4e-13)


def test_independent_boundary_normals_keep_the_volume_current_energy():
    """Recover an exact magnetic rate using physical volume work."""
    from experiments.igrf.spectral_energy import potential_traces_from_normal
    from scipy.special import roots_legendre

    rng = np.random.default_rng(9142)
    ell = np.array([1, 2, 4])
    count = 4
    trace = rng.normal(size=(2, len(ell), count))
    toroidal = rng.normal(size=(2, len(ell), count))
    amplitude = rng.normal(size=count)
    normal_rate = rng.normal(size=(2, len(ell), 1))
    # Last column is an independent field with prescribed normals
    # and exactly the toroidal current rate specified by amplitude.
    all_normal = np.concatenate((trace, normal_rate), axis=-1)
    chi, upper = potential_traces_from_normal(ell, all_normal)
    norm = 4 * np.pi / (2 * ell + 1)
    weight = np.stack((norm, norm * ell * (ell + 1), norm * ell * (ell + 1)))
    q = all_normal[0]
    gram = q.T @ ((INNER**3 * norm / ell)[:, None] * q)  # regular lower ball
    zero_normal_mass = np.zeros((count, count))
    z, w = roots_legendre(32)
    for r, dr in zip(
        (OUTER + INNER + (OUTER - INNER) * z) / 2, (OUTER - INNER) * w / 2, strict=True
    ):
        B = potential_modes(ell, r, chi, upper)
        T = toroidal[0] + (r - INNER) * toroidal[1]
        B[2] = np.column_stack((T, T @ amplitude))
        gram += dr * r**2 * np.einsum("ch,chi,chj->ij", weight, B, B)
        zero_normal_mass += dr * r**2 * T.T @ (weight[2, :, None] * T)

    remaining, coupling = split_normal_mass(ell, gram[:-1, :-1], trace)
    np.testing.assert_allclose(remaining, zero_normal_mass, atol=4e-13)
    recovered = np.linalg.solve(remaining, gram[:-1, -1] - coupling @ normal_rate.ravel())
    np.testing.assert_allclose(recovered, amplitude, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("upper", [False, True])
def test_joined_potential_fit_preserves_gauge_and_physical_dual(geometry, upper):
    """Check gauge-invariant field values and the work adjoint."""
    basis = SHBasis(3, 3, legendre_method="scipy")
    r = OUTER if upper else INNER
    form = sphere_form(geometry, upper=upper, intervals=12, m=5, degree=5, order=9, longitudes=36)
    J = joined_harmonic_lift(form, basis, r, rtol=5e-13, method="direct")
    rng = np.random.default_rng(6350)
    c = rng.normal(size=(basis.coefficient_count, 2))
    h, load = J @ c, rng.normal(size=(J.shape[0], 3))
    np.testing.assert_allclose(h.T @ load, c.T @ (J.T @ load), rtol=3e-10, atol=2e-10)
    free = np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed)
    native = np.zeros((*form.shape, 2))
    native.reshape(-1, 2)[free] = h
    np.testing.assert_array_equal(native[0], 0)
    # Compare represented physical fields modulo their one constant.
    actual = form.values(native)
    exact = source_synthesis((r * form.normal).reshape(-1, 3), basis, c, method="direct")
    delta = exact.reshape(actual.shape) - actual
    omega = form.weights / r**2
    mean = np.einsum("ij,ijk->k", omega, delta) / omega.sum()
    rms = np.sqrt(np.einsum("ij,ijk->k", omega, (delta - mean) ** 2) / omega.sum())
    np.testing.assert_array_less(rms, 3e-5)


def test_harmonic_response_cancels_both_signed_equations():
    """Cancel two independently chosen normal loads."""
    ell = np.array([1, 2, 6, 25])
    norm = 4 * np.pi / (2 * ell[:, None] + 1)
    # A general regular and irregular solid field; no assumed relation
    # between the two boundary loads.
    rng = np.random.default_rng(481)
    residual = rng.normal(size=(2, len(ell), 3))
    lower, upper_free = normal_response_potentials(ell, *residual)
    for j, r in enumerate((INNER, OUTER)):
        br = potential_modes(ell, r, lower, -upper_free)[0]
        np.testing.assert_allclose(residual[j] - r**2 * norm * br, 0, atol=2e-15)


@pytest.mark.parametrize("upper", [False, True])
def test_streamed_flux_matches_area_adjoint_on_every_scalar(geometry, upper):
    """Check the sign, radius, longitude phases, joins and two poles."""
    basis = SHBasis(5, 5, legendre_method="scipy")
    r, side = (OUTER, "upper") if upper else (INNER, "lower")
    cfg = {side + "_scalar": [5, 3, 4], side + "_source": [5, 3, 24, 9, 4]}
    form = sphere_form(geometry, upper=upper, intervals=5, m=3, degree=4, order=9, longitudes=24)
    op, _ = scalar_harmonic_operator(form, basis, radius=r, method="direct")
    rng = np.random.default_rng(2903)
    modes = rng.normal(size=(basis.coefficient_count, 2))
    normal_work = boundary_magnetic_work(
        geometry, cfg, basis, modes, upper=upper, order=9, longitudes=24
    )
    expected = op.rmatmat(-(r**2) * (4 * np.pi / (2 * np.asarray(basis.n)[:, None] + 1)) * modes)
    np.testing.assert_allclose(normal_work, expected, atol=4e-11, rtol=3e-10)
