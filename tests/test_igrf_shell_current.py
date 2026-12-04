"""Independent Ampere and energy checks of the joined shell form."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.sparse import csc_array
from scipy.special import xlogy
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def shell(monkeypatch):
    """Import the experimental source form, not a public API."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from shell_current import shell_toroidal_form

    return shell_toroidal_form


def test_joined_shell_poisson_matches_dipole_volume_sheet_and_logarithm(shell, geometry):
    """An independent axisymmetric field fixes all mixed energies."""
    from current_basis import CapPolynomials
    from surface_form import poisson_inverse

    radius = 1.25
    cap = CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 3))
    regular[0, 0] = 1
    regular[[4, 7], 0] = np.sqrt(cap.recurrences[0][2])
    regular[-2:, 1] = 1
    logs = np.array([[0.0, 0.0, 1.0]])
    coordinates = dict(
        degree=2, m=0, regular=csc_array(regular), logarithmic=csc_array(logs), cap_basis=cap
    )
    c = np.sqrt(1 - radius / OUTER)

    def analytic(mu):
        psi = (1 - mu**2) / radius
        delta = psi - 1 / OUTER
        closed = abs(mu) < c
        logarithm = (
            (xlogy(delta, OUTER**2 * delta / (OUTER - INNER)) - psi * np.log1p(OUTER * delta))
            if closed
            else 0.0
        )
        F = np.array([psi, 1 / OUTER**2 if closed else 0.0, logarithm])
        return 2 * np.pi * np.outer(F, F) / (1 - mu**2)

    exact, uncertainty = quad_vec(analytic, -1, 1, points=[-c, c], epsabs=2e-12, epsrel=2e-12)
    assert uncertainty < 2e-11
    errors = []
    for intervals in (2, 4, 8, 16, 32):
        energy, source = shell(geometry, coordinates, radius, (intervals, 0, 8, 12))
        observed = energy(np.eye(3))
        errors.append(np.linalg.norm(observed - exact) / np.linalg.norm(exact))
        np.testing.assert_allclose(observed, observed.T, atol=3e-13)
        np.testing.assert_allclose(source.form.weights.sum(), 4 * np.pi * radius**2, rtol=2e-10)
        rhs, charge = source.source_rhs(np.eye(3))
        np.testing.assert_allclose(charge, 0, atol=3e-13)
        inverse, _ = poisson_inverse(source.form, rtol=1e-12)
        potential = inverse(rhs)
        gradient = source.form.gradient(potential[..., :3])
        physical = np.einsum("qvcf,qvcg,qv->fg", gradient, gradient, source.form.weights)
        np.testing.assert_allclose(observed, physical, rtol=1e-11, atol=2e-13)
    assert errors[-1] < 2e-9
    assert errors[-1] < errors[0] / 15
    # Smooth alpha=1 gives the known b_phi=sin(theta)/r^2 directly.
    magnetic = -np.cross(source.form.normal[..., None], gradient[..., :1], axis=2)[..., 0]
    exact_field = np.cross(np.array([0.0, 0.0, 1.0]), source.form.normal) / radius**2
    np.testing.assert_allclose(magnetic, exact_field, rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize("cap_coordinate", ["angle", "sine"])
def test_joined_shell_source_retains_all_currents_and_work_adjoint(
    shell, geometry, monkeypatch, cap_coordinate
):
    """Physical line/log sources remain in mixed and complex batches."""
    from current_basis import CurrentBasis
    from surface_form import SurfaceForm

    solve, columns = SurfaceForm.solve, []

    def counted(self, rhs):
        columns.append(rhs.shape[-1])
        return solve(self, rhs)

    monkeypatch.setattr(SurfaceForm, "solve", counted)

    current = CurrentBasis(
        geometry,
        closed=(3, 2),
        cap=(3, 2),
        log_order=2,
        paired_log=True,
        cap_coordinate=cap_coordinate,
    )
    energy, source = shell(
        geometry, current.coordinates(), 1.3, (8, 4, 24, 12), poisson_rtol=1e-13
    )
    # Independent direct reference at modest resolution, not a
    # required cache or the fine-shell accuracy standard.
    assert not hasattr(source.form, "factorization")
    source.form.factor()
    rng = np.random.default_rng(471)
    amplitudes = rng.normal(size=(current.count, 3))
    rhs, charge = source.source_rhs(amplitudes)
    np.testing.assert_allclose(charge, 0, atol=2e-12)
    potential = source.form.solve(rhs)
    expected = np.einsum("abf,abg->fg", rhs[..., :3], potential[..., :3])
    np.testing.assert_allclose(amplitudes.T @ energy(amplitudes), expected, rtol=2e-12, atol=3e-11)
    test = rng.normal(size=potential.shape)
    np.testing.assert_allclose(
        amplitudes.T @ source.source_adjoint(test),
        np.einsum("abf,abg->fg", rhs[..., :3], test[..., :3]),
        rtol=2e-13,
        atol=3e-12,
    )
    complex_amplitudes = amplitudes + 1j * rng.normal(size=amplitudes.shape)
    np.testing.assert_allclose(
        energy(complex_amplitudes),
        energy(complex_amplitudes.real) + 1j * energy(complex_amplitudes.imag),
        rtol=1e-12,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        energy(amplitudes[:, 0]), energy(amplitudes)[:, 0], rtol=2e-13, atol=2e-12
    )
    assert energy.shape == (current.count, current.count)
    columns.clear()
    energy(amplitudes)
    energy(amplitudes[:, 0])
    assert columns == []


def test_iterative_shell_retains_only_needed_numerical_arrays(shell, geometry):
    """Geometry is preparation data, not part of the repeated action."""
    import gc
    import weakref

    from current_basis import CurrentBasis

    current = CurrentBasis(
        geometry, closed=(3, 2), cap=(3, 2), log_order=2, paired_log=True, cap_coordinate="angle"
    )
    energy, source = shell(
        geometry, current.coordinates(), 1.3, (8, 4, 24, 12), poisson_rtol=1e-13
    )
    references = [
        weakref.ref(x) for x in (source, source.form, source.form.dual, source.form.normal)
    ]
    values = np.random.default_rng(987).normal(size=(current.count, 3))
    before = energy(values)
    del source
    gc.collect()
    assert all(reference() is None for reference in references)
    np.testing.assert_array_equal(energy(values), before)
    np.testing.assert_allclose(energy.adjoint()(values), before, rtol=1e-12)


def test_fine_cap_knots_preserve_physical_work_accuracy(shell, geometry, record_property):
    """Check accuracy with quadrature work, not an assembled inverse."""
    from current_basis import CapPolynomials
    from surface_form import poisson_inverse

    cap = CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 1))
    regular[0] = 1
    regular[[4, 7]] = np.sqrt(cap.recurrences[0][2])
    coordinates = dict(
        degree=2, m=0, regular=csc_array(regular), logarithmic=csc_array((1, 1)), cap_basis=cap
    )
    _, source = shell(geometry, coordinates, 1.25, (64, 0, 8, 12))
    rhs = source.source_rhs(np.ones((1, 1)))[0][..., :1]
    inverse, _ = poisson_inverse(source.form, rtol=1e-13)
    source.form.factor()
    errors = {}
    for name, potential in (("assembled", source.form.solve(rhs)), ("quadrature", inverse(rhs))):
        gradient = source.form.gradient(potential)
        physical = np.einsum("qvcf,qvcf,qv->", gradient, gradient, source.form.weights)
        work = np.sum(rhs * potential)
        errors[name] = abs(work / physical - 1)
        record_property(name + "_field_work_error", float(errors[name]))
    # Fine knots can make the assembled factor lose several digits.
    # Do not loosen this criterion to match that factor's roundoff.
    assert errors["quadrature"] < 3e-12


def test_prepared_gap_form_matches_independent_volume_and_sheet_energy(shell, geometry):
    """Closed radial integrals check mixed whole-gap current energy."""
    from current_basis import CapPolynomials
    from shell_current import toroidal_gap_form

    cap = CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 2))
    regular[0, 0] = 1
    regular[[4, 7], 0] = np.sqrt(cap.recurrences[0][2])
    regular[-2:, 1] = 1
    coordinates = dict(
        degree=2, m=0, regular=csc_array(regular), logarithmic=csc_array((1, 2)), cap_basis=cap
    )
    # b_phi=sin(theta)/r^2 for alpha=1; the independent separating
    # sheet gives b_phi=1/(R^2*r*sin(theta)) on the closed belt,
    # |cos(theta)|<sqrt(1-r/R).
    c = np.sqrt(1 - INNER / OUTER)
    exact = np.array(
        [
            [8 * np.pi / 3 * (1 / INNER - 1 / OUTER), 8 * np.pi / OUTER**2 * (np.arctanh(c) - c)],
            [
                8 * np.pi / OUTER**2 * (np.arctanh(c) - c),
                4 * np.pi / OUTER**3 * (c - (INNER / OUTER) * np.arctanh(c)),
            ],
        ]
    )
    errors = []
    for intervals in (4, 8, 16):
        H = toroidal_gap_form(
            geometry, coordinates, (intervals, 0, 8, 12), radial_order=16, poisson_rtol=1e-12
        )
        observed = H(np.eye(2))
        errors.append(np.linalg.norm(observed - exact) / np.linalg.norm(exact))
        np.testing.assert_allclose(observed, observed.T, rtol=2e-11, atol=2e-12)
        np.testing.assert_allclose(H.adjoint()(np.eye(2)), observed.T, rtol=2e-11, atol=2e-12)
    assert errors[-1] < 2e-8
    assert errors[-1] < errors[0] / 5


@pytest.mark.parametrize("radius", [INNER + 1e-8, 1.25, OUTER - 1e-10])
def test_cap_coordinate_preserves_colatitude_and_derivative(shell, radius):
    """A nonsingular trial coordinate does not change the field line."""
    from shell_current import cap_angle, cap_coordinate

    q = np.r_[0, np.geomspace(1e-12, 1e-2, 13), 0.3, 0.7, 0.99, 1]
    angle = cap_angle(q, radius)
    observed, derivative = cap_coordinate(angle, radius)
    np.testing.assert_allclose(observed, q, rtol=2e-12, atol=4e-16)
    beta = np.arcsin(np.sqrt(radius / OUTER))
    # Independently reconstructed dipole points have exactly the
    # intended colatitude; no interpolation or geographic fit occurs.
    np.testing.assert_allclose(
        np.sqrt(radius / OUTER) * np.cos(angle), np.sin(beta * (1 - q)), rtol=3e-13, atol=3e-15
    )
    assert derivative[0] == 0
    assert np.all(derivative[1:] > 0)
    a = np.array([0.2, 0.6, 1.2])
    step = 2e-4
    samples = np.array(
        [
            (1 - np.arcsin(np.sqrt(radius / OUTER) * np.cos(a + k * step)) / beta)
            for k in (-2, -1, 1, 2)
        ]
    )
    slope = np.array([1, -8, 8, -1]) @ samples / (12 * step)
    np.testing.assert_allclose(cap_coordinate(a, radius)[1], slope, rtol=2e-10)


def test_orthogonalized_logarithmic_current_matches_analytic_primitive(shell, geometry):
    """The log coordinate includes its removed low Legendre moments."""
    from closed_polynomial_radial_check import shell_energy
    from current_basis import CurrentBasis

    current = CurrentBasis(
        geometry, closed=(64, 0), cap=(2, 0), log_order=0, paired_log=True, cap_coordinate="angle"
    )
    amplitudes = np.zeros(current.count)
    amplitudes[np.flatnonzero(current.keep == current.slices["logarithm"].start)] = 1
    reference = shell_energy(1.25, 64, order=384, log_remainder=True)
    errors = []
    for intervals in (128, 256):
        energy, _ = shell(geometry, current.coordinates(), 1.25, (intervals, 0, 8, 12))
        errors.append(abs(amplitudes @ energy(amplitudes) / reference - 1))
    assert errors[-1] < 1e-6
    assert errors[-1] < errors[0] / 2


def test_shell_form_rejects_boundary_spheres(shell, geometry):
    """Endpoint sources have different contracts; do not guess one."""
    for radius in (INNER, OUTER):
        with pytest.raises(ValueError, match="interior"):
            shell(geometry, {}, radius, (4, 2, 16, 8))


def test_cap_and_sheet_energy_converges_to_independent_fourier_green(shell, geometry):
    """Resolve cap profiles without fitting the reference field."""
    from cap_current_energy_check import cap_fourier_energy
    from current_basis import CapPolynomials
    from scipy.linalg import eigvalsh

    degree, m, radius = 16, 8, 1.3
    cap = CapPolynomials(degree, m, coordinate="angle")
    selected = [0, degree // 2, degree]
    coarse, exact = (cap_fourier_energy(radius, cap, selected, m, q) for q in (80, 120))
    scale = np.sqrt(np.diag(exact))
    metric = exact / scale[:, None] / scale[None, :]
    uncertainty = eigvalsh((exact - coarse) / scale[:, None] / scale[None, :], metric)
    assert np.max(abs(uncertainty)) < 1e-9
    # The separating source is a delta in conformal colatitude.
    np.testing.assert_allclose(exact[-1, -1], np.pi / (2 * m * OUTER**4), rtol=2e-15)
    width, fields = 2 * m + 1, len(selected) + 1
    size, phase = (degree + 1) * width, 2 * m - 1
    regular = np.zeros((3 * size + 2 * width, fields))
    for field, index in enumerate(selected):
        regular[size + index * width + phase, field] = 1
    regular[3 * size + phase, -1] = 1
    coordinates = dict(
        degree=degree,
        m=m,
        regular=csc_array(regular),
        logarithmic=csc_array((1, fields)),
        cap_basis=cap,
    )
    errors = []
    for intervals in (32, 64):
        H, source = shell(geometry, coordinates, radius, (intervals, m, 2 * m + 8, 16))
        observed = H(np.eye(fields))
        defect = (observed - exact) / scale[:, None] / scale[None, :]
        errors.append(np.max(abs(eigvalsh(defect, metric))))
        np.testing.assert_allclose(source.net_source, 0, atol=3e-14)
        np.testing.assert_allclose(observed, observed.T, rtol=3e-11, atol=3e-14)
    assert errors[-1] < 1e-7
    assert errors[-1] < errors[0] / 50


def test_closed_log_source_product_rule(shell):
    """Integrate the logarithm without shifting its endpoint."""
    from circuit_sheet_work import angle_source_rule

    edges = np.array([0.0, 0.4, 1.2, np.pi / 2])
    angle, weight, log_weight = angle_source_rule(edges, 20, logarithmic=True)
    np.testing.assert_allclose(weight.sum(), np.pi / 2, rtol=2e-15)
    np.testing.assert_allclose(log_weight.sum(), -np.pi * np.log(2), rtol=2e-14)
    assert np.all(angle < np.pi / 2)
    # Moving from the lower sphere to an interior shell adds exactly
    # log((R-r)/(R-a)), not a numerically evaluated singular factor.
    radius = 1.37
    constant = np.log((OUTER - radius) / (OUTER - INNER))
    observed = (log_weight + constant * weight) @ (1 + np.sin(angle) ** 2)
    exact, error = quad_vec(
        lambda t: (2 * np.log(np.cos(t)) + constant) * (1 + np.sin(t) ** 2),
        0,
        np.pi / 2,
        epsabs=2e-12,
        epsrel=2e-12,
    )
    assert error < 2e-11
    np.testing.assert_allclose(observed, exact, rtol=2e-13)
