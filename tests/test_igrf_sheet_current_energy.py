"""Complete self cells and independent harmonic sheet-current energy."""

from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def sheet_energy(monkeypatch):
    """Load the independent experimental sheet-energy observer."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import sheet_current_energy

    return sheet_current_energy


def test_batched_poloidal_kernel_matches_each_scalar_pair(sheet_energy):
    """Broadcasting batches and both legs changes no signs or axes."""
    rng = np.random.default_rng(42)
    x, y, dx, dy = rng.normal(size=(4, 9, 2, 3))
    x *= 1.12 / np.linalg.norm(x, axis=-1)[..., None]
    y *= 1.35 / np.linalg.norm(y, axis=-1)[..., None]
    rule = sheet_energy.unit_rule(24)
    actual = sheet_energy.poloidal_kernel(
        x[:, :, None], dx[:, :, None], y[:, None], dy[:, None], rule
    )
    expected = np.empty_like(actual)
    for p in range(len(x)):
        for i in range(2):
            for j in range(2):
                expected[p, i, j] = sheet_energy.poloidal_kernel(
                    x[p, i], dx[p, i], y[p, j], dy[p, j], rule
                )
    np.testing.assert_allclose(actual, expected, atol=2e-16, rtol=2e-14)
    reciprocal = sheet_energy.poloidal_kernel(
        y[:, None], dy[:, None], x[:, :, None], dx[:, :, None], rule
    )
    np.testing.assert_allclose(actual, reciprocal, atol=2e-16, rtol=2e-14)
    free_only = sheet_energy.poloidal_kernel(
        x[:, :, None], dx[:, :, None], y[:, None], dy[:, None], None
    )
    np.testing.assert_array_equal(free_only, actual[..., :1])


def test_upper_image_solid_moment_identity_matches_point_kernel(sheet_energy):
    """Check the normalization, orientation and l/(l+1) image factor."""
    pytest.importorskip("ducc0")
    from circuit_poloidal_tail import schmidt_moments
    from kompe import SHBasis
    from steady_check import OUTER

    rng = np.random.default_rng(662)
    x = rng.normal(size=(2, 3))
    radii = np.array([1.13, 1.37])
    x *= (radii / np.linalg.norm(x, axis=1))[:, None]
    tangent = rng.normal(size=(2, 3))
    basis = SHBasis(64, 64)
    ell = np.asarray(basis.n)
    moments = []
    for p, dl, r in zip(x, tangent, radii, strict=True):
        measure = np.cross(dl, p / r)[None, :, None]
        moments.append(schmidt_moments(basis, p[None], measure, 1)[:, 0] * (r / OUTER) ** ell)
    actual = np.sum(moments[0] * moments[1] / (4 * np.pi * OUTER * (ell + 1) ** 2))
    expected = sheet_energy.poloidal_kernel(
        x[0], tangent[0], x[1], tangent[1], sheet_energy.unit_rule(64)
    )[1]
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-14)


@pytest.mark.parametrize("fixed_angle", [False, True])
def test_batched_curve_matches_full_jacobian(sheet_energy, geometry, fixed_angle):
    """Restriction and Fourier batches preserve the same geometry."""
    from scripts.tools.check_igrf_tube_field import tube_curve, tube_jacobian

    labels = np.tile([[0.3, 0.4, 0.2], [0.7, 1.1, 0.6], [1.2, 2.2, 0.9]], (1370, 1))
    labels[:, 1] += np.arange(len(labels)) * 0.01
    if fixed_angle:
        labels[:, 0] = 0
    else:
        labels[:, 0] = 0.1 + 1.3 * (np.arange(len(labels)) % 23) / 22
    points, tangents = tube_curve(geometry["cap"], labels)
    expected, jacobian = tube_jacobian(geometry["cap"], labels)
    np.testing.assert_allclose(points, expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(tangents, jacobian[:, 2], rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("longitudes", [8, 96])
@pytest.mark.parametrize("region", ["closed", "sheet"])
def test_periodic_current_elements_match_individual_labels(
    sheet_energy, geometry, longitudes, region
):
    """FFT sampling preserves offsets, legs, fields and derivatives."""
    from poloidal_source_integral import current_elements, periodic_current_elements

    # fftfreq stores integer orders as floats. Recover indices by
    # rounding, not truncation at a slightly underrepresented integer.
    geometry = {key: dict(g, orders=np.nextafter(g["orders"], 0)) for key, g in geometry.items()}
    rng = np.random.default_rng(219)
    degree, m, fields = 2, 7, 3
    width = 2 * m + 1
    regular = rng.normal(size=(3 * (degree + 1) * width + 2 * width, fields))
    source = np.column_stack((rng.uniform(-np.pi, np.pi, 11), np.linspace(0, 1, 11)))
    angle = np.zeros(len(source))
    if region == "closed":
        angle = np.resize([0.2, 0.7, 1.4], len(source))
        source = np.column_stack((angle, source))
    actual = periodic_current_elements(geometry, region, source, regular, degree, m, longitudes)
    a, v, f = np.broadcast_arrays(
        angle[None],
        2 * np.pi * np.arange(longitudes)[:, None] / longitudes + source[None, :, -2],
        source[None, :, -1],
    )
    labels = np.column_stack((a.ravel(), v.ravel(), f.ravel()))
    expected = current_elements(
        geometry, region, labels, regular, np.zeros((1, fields)), degree, m
    )
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference.reshape(value.shape), rtol=3e-13, atol=3e-13)


def test_sheet_observer_volume_cells_cover_the_complete_closed_domain(sheet_energy):
    """The endpoint chart loses only a zero-measure angular interval."""
    from closed_sheet_energy import closed_cells_at_sheet
    from scripts.tools.check_igrf_tube_field import tube_radius

    errors = []
    for order in (8, 16):
        cells = list(closed_cells_at_sheet(0.4, order))
        radius = tube_radius("cap", 0, 0.4)[0]
        for points, _weights in cells:
            radii = tube_radius("closed", points[:, 0], points[:, 2])[0]
            assert np.all(radii < radius) or np.all(radii > radius)
        points = np.concatenate([x for x, _ in cells])
        weights = np.concatenate([w for _, w in cells])
        assert np.all(np.isfinite(points)) and np.all(weights > 0)
        assert np.all((points[:, 0] > 0) & (points[:, 0] < np.pi / 2))
        assert np.all((points[:, 2] > 0) & (points[:, 2] < 1))
        errors.append(abs(weights.sum() - np.pi**2))
    # The native-coordinate Jacobian is smooth but not polynomial.
    # Its unweighted angular measure converges under Gauss refinement.
    assert errors[-1] < errors[0] / 1000
    assert errors[-1] < 1e-8


@pytest.mark.parametrize("fraction", [0.001, 0.4, 0.999])
def test_reciprocal_volume_rule_keeps_native_current_moments(sheet_energy, fraction):
    """The radius split preserves constant and degree-7 FAC profiles."""
    from closed_sheet_energy import closed_cells_at_sheet
    from numpy.polynomial.legendre import Legendre

    moments = np.zeros(2)
    for nodes, weights in closed_cells_at_sheet(fraction, 20):
        angle = nodes[:, 0]
        u = np.sin(angle) ** 2
        profiles = np.column_stack((np.ones_like(u), Legendre.basis(7)(2 * u - 1)))
        moments += weights @ (np.sin(2 * angle)[:, None] * profiles)
    # du=sin(2a) da, and integral_0^1 P7(2u-1) du=0. Integrate
    # the full longitude circle and unit along-line interval too.
    np.testing.assert_allclose(moments, [2 * np.pi, 0], atol=2e-12, rtol=0)


@pytest.mark.parametrize("dimension", [2, 3])
def test_quadratic_corner_rule_keeps_full_cell_measure(sheet_energy, dimension):
    """The extra corner map changes neither volume nor first moments."""
    from poloidal_source_integral import source_cell_rule

    cells = list(source_cell_rule([[0, 1]] * dimension, [0.3] * dimension, 12, corner_power=2))
    nodes = np.concatenate([x for x, _ in cells])
    weights = np.concatenate([w for _, w in cells])
    np.testing.assert_allclose(weights.sum(), 1, rtol=3e-14)
    np.testing.assert_allclose(weights @ nodes, np.full(dimension, 0.5), rtol=3e-14)


def test_quadratic_corner_rule_resolves_near_sheet_kernel(sheet_energy):
    """Compare to the analytic Coulomb integral over a unit square."""
    from poloidal_source_integral import source_cell_rule

    h = 1e-4
    exact = 2 * np.arcsinh(1 / np.sqrt(1 + h * h)) - h * np.arctan(1 / (h * np.sqrt(2 + h * h)))
    errors = []
    for power in (1, 2):
        value = sum(
            w @ (1 / np.sqrt(h * h + np.sum(x * x, axis=1)))
            for x, w in source_cell_rule([[0, 1], [0, 1]], [0, 0], 48, corner_power=power)
        )
        errors.append(abs(value - exact))
    assert errors[1] < errors[0] / 20
    assert errors[1] < 2e-6


@pytest.mark.parametrize("fraction", [0.001, 0.2, 0.999])
def test_graded_sheet_rule_keeps_complete_domain_and_radial_split(sheet_energy, fraction):
    """Preserve measure and moments across the equal-radius cut."""
    from poloidal_source_integral import sheet_source_rule

    cells = list(sheet_source_rule(fraction, 12))
    for points, _ in cells:
        assert np.all(points[:, 1] < fraction) or np.all(points[:, 1] > fraction)
    nodes = np.concatenate([x for x, _ in cells])
    weights = np.concatenate([w for _, w in cells])
    np.testing.assert_allclose(weights.sum(), 2 * np.pi, rtol=3e-14)
    np.testing.assert_allclose(weights @ nodes, [0, np.pi], atol=2e-13)


def test_graded_sheet_rule_resolves_thin_strip_coulomb_integral(sheet_energy):
    """An analytic sheet checks the troublesome cell aspect ratio."""
    from poloidal_source_integral import sheet_source_rule

    cut = 0.001
    exact = 2 * (np.pi * np.arcsinh(cut / np.pi) + cut * np.arcsinh(np.pi / cut))
    value = sum(
        w @ (1 / np.sqrt(x[:, 0] ** 2 + (x[:, 1] - cut) ** 2))
        for x, w in sheet_source_rule(cut, 16)
        if np.all(x[:, 1] < cut)
    )
    np.testing.assert_allclose(value, exact, rtol=1e-10, atol=1e-13)


def test_closed_sheet_pairing_is_reciprocal_and_matches_harmonics(sheet_energy, geometry):
    """Two source integrations and a radial Green calculation agree."""
    pytest.importorskip("ducc0")
    from circuit_poloidal_tail import shell_df
    from closed_sheet_energy import closed_sheet_pairing, upper_image_moments
    from kompe import SHBasis
    from steady_check import INNER, OUTER

    degree, m = 1, 1
    regular = np.zeros((24, 2))
    regular[:6, 0] = [0, 1, 0, 0, 0.3, 0]
    regular[-6:, 1] = [0, 1, 0, 0, -0.5, 0]
    direct = closed_sheet_pairing(
        geometry, regular[:, :1], regular[:, 1:], degree, m, (10, 24, 12, 20)
    )
    reverse = closed_sheet_pairing(
        geometry, regular[:, :1], regular[:, 1:], degree, m, (10, 24, 12, 20), reverse=True
    )
    basis = SHBasis(64, 64)
    ell = np.asarray(basis.n)
    x, w = sheet_energy.unit_rule(40)
    shells = np.asarray(
        [
            shell_df(
                geometry,
                basis,
                OUTER - (OUTER - INNER) * t**2,
                regular,
                np.zeros((1, 2)),
                degree,
                m,
                48,
                192,
                1,
            )
            for t in x
        ]
    )
    reference = 0.0
    for n in range(1, 65):
        values = shells[:, ell == n]
        factor = sheet_energy.radial_energy_factor(n, x, w) @ values.reshape(len(x), -1)
        factor = factor.reshape(len(x) + 1, -1, 2)
        reference += np.sum(factor[..., 0] * factor[..., 1])
    np.testing.assert_allclose(direct.sum(), reference, rtol=0.004, atol=1e-7)
    np.testing.assert_allclose(reverse.sum(), reference, rtol=0.004, atol=1e-7)
    np.testing.assert_allclose(direct, reverse, rtol=0.004, atol=1e-7)
    volume_moments = upper_image_moments(
        geometry, "closed", regular[:, :1], degree, m, basis, (24, 128)
    )
    sheet_moments = upper_image_moments(
        geometry, "sheet", regular[:, 1:], degree, m, basis, (24, 128)
    )
    image = volume_moments.T @ (sheet_moments / (4 * np.pi * OUTER * (ell + 1) ** 2)[:, None])
    np.testing.assert_allclose(image, direct[1], rtol=0.004, atol=1e-7)


def test_closed_sheet_observer_integrates_polynomial_current_exactly(sheet_energy, monkeypatch):
    """Integrate the native degree-7 profile in its own coordinate."""
    import closed_sheet_energy as energy

    def elements(geometry, region, labels, regular, log, degree, m):
        x = np.ones((len(labels), 2, 3))
        q = np.ones((len(labels), 2, 1))
        if region == "closed":
            a = labels[:, 0]
            profile = np.polynomial.legendre.legval(
                2 * np.sin(a) ** 2 - 1, [1, 0, 0, 0, 0, 0, 0, 0.3]
            )
            q *= (profile * np.sin(2 * a))[:, None, None]
        return x, x, q

    def kernel(x, dx, y, dy, image):
        return np.ones(np.broadcast_shapes(x.shape[:-1], y.shape[:-1]) + (2,))

    monkeypatch.setattr(energy, "current_elements", elements)
    monkeypatch.setattr(
        energy,
        "periodic_current_elements",
        lambda geometry, region, source, regular, degree, m, longitudes: (
            np.ones((longitudes, len(source), 2, 3)),
            np.ones((longitudes, len(source), 2, 3)),
            np.ones((longitudes, len(source), 2, 1)),
        ),
    )
    monkeypatch.setattr(energy, "poloidal_kernel", kernel)
    result = energy.closed_sheet_pairing({}, np.ones((1, 1)), np.ones((1, 1)), 7, 0, (12, 4, 4, 4))
    np.testing.assert_allclose(result, 16 * np.pi**2, rtol=3e-14)


def test_closed_apex_rule_resolves_collapsing_loop_endpoint(sheet_energy):
    """Resolve sqrt(u) loop length as well as polynomial current."""
    from closed_sheet_energy import closed_angle_rule
    from numpy.polynomial import Polynomial
    from numpy.polynomial.legendre import Legendre

    profile = Legendre.basis(7).convert(kind=Polynomial)(Polynomial([-1, 2]))
    # Integral_0^1 sqrt(u)*P7(2*u-1) du, independently in powers of u.
    exact = np.sum(profile.coef / (np.arange(len(profile.coef)) + 1.5))
    errors = []
    for order in (12, 20):
        a, w = closed_angle_rule(order)
        u = np.sin(a) ** 2
        value = w @ (np.sin(2 * a) * np.sqrt(u) * Legendre.basis(7)(2 * u - 1))
        errors.append(abs(value - exact))
    assert errors[-1] < errors[0] / 1000
    assert errors[-1] < 2e-12


def test_sheet_pairing_keeps_self_and_both_cross_leg_terms(sheet_energy, geometry):
    """An axisymmetric dipole sheet has no poloidal current field."""
    regular = np.zeros((5, 2))
    regular[-2:, 0] = 1
    regular[-2:, 1] = [0.3, -0.2]
    coarse = sheet_energy.sheet_pairing(geometry, regular, 0, 0, (6, 16, 8, 16))
    fine = sheet_energy.sheet_pairing(geometry, regular, 0, 0, (12, 32, 32, 24))
    assert np.linalg.norm(fine) < np.linalg.norm(coarse) / 10
    np.testing.assert_allclose(fine, 0, atol=3e-5)


def test_nonuniform_sheet_source_and_harmonic_energies_agree(sheet_energy, geometry):
    """Keep positive self-energy and oriented cross terms."""
    pytest.importorskip("ducc0")
    regular = np.zeros((15, 3))
    regular[-6:, 0] = [0, 1, 0, 0, 1, 0]
    regular[:, 1] = 2 * regular[:, 0]
    regular[-6:, 2] = [0, 1, 0, 0, -0.5, 0]
    coarse = sheet_energy.sheet_pairing(geometry, regular, 0, 1, (8, 24, 10, 20)).sum(axis=0)
    fine = sheet_energy.sheet_pairing(geometry, regular, 0, 1, (16, 48, 20, 32)).sum(axis=0)
    harmonics = sheet_energy.spectral_sheet_pairing(geometry, regular, 0, 1, (128, 64, 384))
    reference = harmonics.sum(axis=0)
    assert fine[0] > 0
    np.testing.assert_allclose(fine[1], 2 * fine[0], rtol=2e-14)
    assert np.linalg.norm(fine - reference) < np.linalg.norm(coarse - reference) / 3
    np.testing.assert_allclose(fine, reference, rtol=0.005, atol=1e-7)


def test_source_family_split_preserves_all_rates_and_test_cross_terms(sheet_energy):
    """Partition currents while retaining magnetic cross terms."""
    from retained_current_energy import current_family_fields

    rng = np.random.default_rng(529)
    degree, m, rates = 2, 3, 4
    size = (degree + 1) * (2 * m + 1)
    raw = rng.normal(size=(3 * size + 2 * (2 * m + 1), 2 + rates))
    log = rng.normal(size=(5, 2 + rates))
    separated, separated_log = current_family_fields(raw, log, degree, m)
    np.testing.assert_array_equal(separated[:, :2], raw[:, :2])
    np.testing.assert_array_equal(separated_log[:, :2], log[:, :2])
    np.testing.assert_array_equal(
        separated[:, 2:].reshape(len(raw), 3, rates).sum(axis=1), raw[:, 2:]
    )
    np.testing.assert_array_equal(
        separated_log[:, 2:].reshape(len(log), 3, rates).sum(axis=1), log[:, 2:]
    )
    operator = rng.normal(size=(11, len(raw)))
    fields = operator @ separated
    terms = fields[:, :2].T @ fields[:, 2:]
    expected = (operator @ raw[:, :2]).T @ (operator @ raw[:, 2:])
    np.testing.assert_allclose(terms.reshape(2, 3, rates).sum(axis=1), expected, atol=4e-12)
