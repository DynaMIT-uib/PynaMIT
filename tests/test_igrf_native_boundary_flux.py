"""Independent solid-harmonic checks of native potential flux."""

import numpy as np
import pytest
from scipy.sparse.linalg import cg
from scripts.tools import observe_native_boundary_flux as native
from scripts.tools.observe_coupled_faraday import map_upper_area
from scripts.tools.prepare_ribbon_self_flux import boundary_self_flux_weights

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("upper", [False, True])
def test_surface_normal_parts_keep_total_trace_and_self_sign(upper):
    """Use curl of A = r² n × grad Y plus a regular solid harmonic."""
    from scripts.tools.observe_coupled_surface_bands import normal_field_parts

    ell = np.array([1, 2, 7])
    n = ell[:, None]
    amplitude = np.array([[0.4, 2.0], [-2.0, 0.3], [1.0, -0.5]])
    zero = np.zeros_like(amplitude)
    current = np.zeros((2, 3, *amplitude.shape))
    for i, r in enumerate((native.INNER, native.OUTER)):
        current[i, 0] = -n * (n + 1) * r * amplitude
        current[i, 1] = -3 * r * amplitude
    # Prescribe its upper trace: no image should remain.
    U = native.OUTER * current[1, 1]
    parts = normal_field_parts(ell, zero, U, current, upper=upper)
    np.testing.assert_allclose(parts[:, :3].sum(axis=1), current[int(upper), 0])
    r = native.OUTER if upper else native.INNER
    np.testing.assert_allclose(parts[:, 3], n * U / r if upper else zero)

    # Adding grad[(r/R)^n C Y] must have no effect at fixed total U:
    # the particular field's upper trace is removed, not counted twice.
    for i, radius in enumerate((native.INNER, native.OUTER)):
        cf = (radius / native.OUTER) ** n * amplitude / radius
        current[i, 0] += n * cf
        current[i, 1] += cf
    shifted = normal_field_parts(ell, zero, U, current, upper=upper)
    np.testing.assert_allclose(shifted, parts, rtol=1e-13, atol=1e-13)
    lower = normal_field_parts(ell, amplitude, zero, np.zeros_like(current), upper=upper)
    expected = zero if upper else -n * (n + 1) * amplitude / ((2 * n + 1) * r)
    np.testing.assert_allclose(lower[:, 3], expected)


@pytest.mark.parametrize("upper", [False, True])
def test_native_self_flux_matches_solid_harmonics_on_both_hemispheres(geometry, upper):
    """Use analytic normal fields, not energy or evolution rows."""
    from patch_grid import patch_area

    radius = native.OUTER if upper else native.INNER
    form = native.sphere_form(
        geometry, upper=upper, intervals=24, m=3, degree=7, order=16, longitudes=24
    )
    _, M, inverse, free, _ = native.sphere_operators(form, radius)
    n = form.normal
    fields = np.stack((n[..., 2], n[..., 0] * n[..., 1], np.ones(n.shape[:2])), axis=-1)
    load = form.flux_work(fields * (form.weights / radius**2)[..., None]).reshape(-1, 3)[free]
    trace = np.zeros((*form.shape, 3))
    for i in range(3):
        value, info = cg(M, load[:, i], M=inverse(0), rtol=1e-13, atol=0)
        assert info == 0
        trace.reshape(-1, 3)[free, i] = value
    scalar, detail = native.potential_flux_scalar(form, trace, upper=upper, order=256, rtol=2e-12)
    # Y10 = cos(theta); F is Y10/2 above and Y10/3 below.
    dipole_basis = native.SHBasis(1, 0, legendre_method="scipy")
    dipole_scalar = np.array([[1 / (2 if upper else 3)]])
    knots = native.observation_knots(
        dict(
            lower_source=[24, 3, 24, 16, 7],
            lower_scalar=[24, 3, 7],
            upper_source=[24, 3, 24, 16, 7],
            upper_scalar=[24, 3, 7],
        )
    )
    paths, measured = [], []
    for leg in (0, 1):
        for bounds in ((1.25, 1.43), (1.43, 1.58), (1.58, 1.9)):
            if upper and bounds[0] < native.OUTER:
                continue
            table, dl, incidence, _ = native.patch_grid(
                geometry, leg, bounds, (0.3, 1.1), knots, order=24
            )
            area_table, area = patch_area(geometry, leg, bounds, (0.3, 1.1), knots, order=32)
            if upper:
                table, dl = native.map_upper(geometry, table, dl)
                area_table, area = map_upper_area(geometry, area_table, area)
            vector = native.boundary_vector_potential(form, scalar, table, upper=upper)
            actual = np.einsum("pc,pcf->f", dl * incidence[:, :1], vector)
            paths.append([(upper, table, dl * incidence[:, :1])])
            measured.append(actual)
            normal = area_table["points"] / radius
            angular = np.column_stack((normal[:, 2], normal[:, 0] * normal[:, 1]))
            symbol = np.array([1, 2]) / radius if upper else -np.array([2 / 3, 6 / 5]) / radius
            expected = (np.einsum("pc,pc->p", area, normal) @ angular) * symbol
            np.testing.assert_allclose(actual[:2], expected, rtol=3e-8, atol=3e-9)
            path = [(table, dl * incidence[:, :1])]
            local, harmonic = native.self_flux_on_arcs(
                form, scalar[..., :1], dipole_basis, dipole_scalar, path, upper=upper
            )
            np.testing.assert_allclose(local[0], expected[0], rtol=3e-8, atol=3e-9)
            np.testing.assert_allclose(harmonic[0], expected[0], rtol=2e-12, atol=2e-12)
            assert abs(actual[2]) < 2e-10
            assert np.max(abs(expected)) > 1e-3
    assert np.max(detail["poisson_residual_norm"]) < 2e-10
    # A ribbon can touch a sphere twice, with opposite orientations,
    # or not at all. Test both, with three independent scalar fields.
    paths += [paths[0] + [(upper, table, -dl) for _, table, dl in paths[-1]], []]
    measured += [measured[0] - measured[-1], np.zeros(3)]
    weights = boundary_self_flux_weights(form, paths, upper=upper, order=256, rtol=2e-12)
    np.testing.assert_allclose(
        np.einsum("nmr,nmf->rf", weights, trace), measured, rtol=2e-8, atol=3e-10
    )
    assert max(row["residual"] for row in detail["fractional_solves"]) < 2e-10
    for value in native.self_flux_on_arcs(
        form, scalar[..., :1], dipole_basis, dipole_scalar, [], upper=upper
    ):
        np.testing.assert_array_equal(value, [0.0])


@pytest.mark.parametrize("upper", [False, True])
def test_flux_scalar_matches_generalized_laplacian_function(geometry, upper):
    """The final Poisson gauge must not affect any physical gradient."""
    from scipy.linalg import eigh

    radius = native.OUTER if upper else native.INNER
    form = native.sphere_form(
        geometry, upper=upper, intervals=2, m=2, degree=3, order=14, longitudes=24
    )
    K, M, _, free, _ = native.sphere_operators(form, radius)
    mass = M @ np.eye(len(free))
    constant = np.zeros(form.shape)
    constant[:, 0] = 1
    constant = constant.ravel()[free]
    mean = mass @ constant
    Q = np.eye(len(free))[:, 1:] - constant[:, None] * (mean[1:] / (mean @ constant))
    eigenvalues, vectors = eigh(Q.T @ (K @ Q), Q.T @ mass @ Q)
    assert eigenvalues.min() > 0
    coeff = Q @ np.random.default_rng(632).normal(size=(Q.shape[1], 2))
    trace = np.zeros((*form.shape, 2))
    trace.reshape(-1, 2)[free] = coeff
    actual, _ = native.potential_flux_scalar(form, trace, upper=upper, order=256, rtol=2e-12)
    root = np.sqrt(1 + 4 * eigenvalues)
    symbol = 2 / (root + 1) if upper else 1 / root
    expected = Q @ vectors @ (symbol[:, None] * (vectors.T @ Q.T @ mass @ coeff))
    error = actual.reshape(-1, 2)[free] - expected
    # Compare after removing the one constant gauge, not a collection
    # of small eigenvalues or a fitted spatial correction.
    error -= constant[:, None] * ((mean @ error) / (mean @ constant))
    np.testing.assert_allclose(error, 0, atol=3e-9)
