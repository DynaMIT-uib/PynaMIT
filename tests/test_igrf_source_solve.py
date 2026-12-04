"""Physical contracts of the continuous-source loaded experiment."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from experiments.igrf import boundary_geometry
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_sheet_field import footprint_potential_array, sheet_curve
from scripts.tools.check_igrf_source_solve import (
    assemble_source_system,
    boundary_electric,
    chart_quadrature,
    current_coordinates,
    current_field_array,
    differential_checks,
    footprint_transmission_factor,
    inner_trace_projection,
    interface_current_checks,
    potential_energy_blocks,
    potential_field_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    prepare_tube_geometry,
    tube_curve,
    tube_jacobian,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from tests.test_igrf_current_projection import dipole
from tests.test_igrf_volume_field import dipole_composite_fields, dipole_grazing_fields

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("include_gradient", [False, True])
def test_spherical_values_and_gradients_share_one_legendre_evaluation(
    monkeypatch, include_gradient
):
    """Derivative preparation already includes the scalar polynomial."""
    basis = SHBasis(8, 8, legendre_method="scipy")
    evaluate, calls = basis._get_legendre_scipy, []

    def counted(theta, compute_derivative=False):
        calls.append(compute_derivative)
        return evaluate(theta, compute_derivative=compute_derivative)

    monkeypatch.setattr(basis, "_get_legendre_scipy", counted)
    points = np.array([[1.0, 0.2, 0.3], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    _, _, value, gradient = spherical_arrays(points, basis, include_gradient=include_gradient)
    assert calls == [include_gradient]
    assert np.all(np.isfinite(value))
    assert (gradient is not None) == include_gradient
    if include_gradient:
        assert np.all(np.isfinite(gradient))
        np.testing.assert_allclose(np.einsum("pc,pci->pi", points, gradient), 0, atol=3e-14)


@pytest.mark.parametrize("hermite", [False, True])
def test_lower_refinement_retains_low_modes_and_adds_only_new_longitudes(
    geometry, monkeypatch, hermite
):
    """Preserve old scalars and gradients in the enlarged trial."""
    from scripts.tools.check_igrf_interface_potential import regional_refinement_traces

    refine = boundary_geometry.refined_lower_potential_traces
    trial = dict(
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=2,
        lower_interface_logarithmic=True,
        lower_interface_shared_footprints=True,
        lower_interface_hermite_traces=hermite,
    )
    v = np.arange(32) * 2 * np.pi / 32
    knots = [0.875, 0.9375]
    for region in ("closed", "cap"):
        labels = np.column_stack((np.full(32, 1.1), v, np.ones(32)))
        x, J = tube_jacobian(geometry[region], labels)
        table = dict(
            points=x[:, 0],
            labels=labels,
            region=np.full(32, region == "cap"),
            leg=np.zeros(32, int),
        )
        unchanged = refine(trial, table, J[:, :, 0], closed_knots=knots, longitude_degree=2)
        old = regional_refinement_traces(
            labels,
            table["region"],
            table["leg"],
            J[:, :, 0],
            knots=knots,
            radial_degree=5,
            radial_intervals=4,
            longitude_degree=2,
        )
        for a, b in zip(unchanged, old, strict=True):
            np.testing.assert_array_equal(a, b)
        values, gradients = refine(
            trial, table, J[:, :, 0], closed_knots=knots, longitude_degree=4
        )
        old_columns = np.arange(2 * len(knots) * 9).reshape(-1, 9)[:, :5].ravel()
        np.testing.assert_array_equal(values[:, old_columns], old[0])
        np.testing.assert_array_equal(gradients[..., old_columns], old[1])
        # New raw regional columns contain only m=3,4. Both Hermite
        # and mixed-coordinate gauge layouts use the same Fourier rule.
        extra = values[:, 2 * len(knots) * 9 :]
        spectrum = np.fft.rfft(extra, axis=0)
        np.testing.assert_allclose(spectrum[:3], 0, atol=2e-14)
        np.testing.assert_allclose(spectrum[5:], 0, atol=2e-14)
        for axis in (0, 1):
            shifted = []
            for sign in (-1, 1):
                q = labels + sign * 1e-6 * np.eye(3)[axis]
                points, jac = tube_jacobian(geometry[region], q)
                samples = dict(table, points=points[:, 0], labels=q)
                shifted.append(
                    refine(trial, samples, jac[:, :, 0], closed_knots=knots, longitude_degree=4)[0]
                )
            derivative = (shifted[1] - shifted[0]) / 2e-6
            np.testing.assert_allclose(
                np.einsum("pc,pcf->pf", J[:, axis, 0], gradients), derivative, atol=2e-8
            )
        with pytest.raises(ValueError, match="cannot remove"):
            refine(trial, table, J[:, :, 0], closed_knots=knots, longitude_degree=1)


def test_boundary_residual_localization_preserves_parseval_and_zero_residuals():
    """Check localization using a known dipole and zero residual."""
    driver = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_potential_audit_2026-10-14/lower_equation.py"
    )
    distribution = runpy.run_path(str(driver))["residual_distribution"]
    basis = SHBasis(3, 3, legendre_method="scipy")
    dipole = ((np.asarray(basis.n) == 1) & (np.asarray(basis.m) == 0)).astype(float)
    defect = dipole[:, None] * [1, 2]
    phi = np.arange(2048) * 2 * np.pi / 2048
    curves = dict(equator=np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi))))
    result = distribution(basis, defect, curves, 0)
    np.testing.assert_allclose(result["parseval_relative_error"], 0, atol=1e-13)
    assert result["geographic_order_bands"][0]["post_initial_squared_defect_fraction"] == 1
    z, w = roots_legendre(result["quadrature_order"])
    for band in result["curve_bands"]:
        selected = abs(z) < np.sin(np.deg2rad(band["angular_half_width_degrees"]))
        area = w[selected].sum() / 2
        power = (w[selected] * z[selected] ** 2).sum() / (w * z**2).sum()
        np.testing.assert_allclose(band["surface_area_fraction"], area, atol=1e-14)
        np.testing.assert_allclose(band["steady_squared_defect_fraction"], power, atol=1e-14)
    zero = distribution(basis, np.zeros_like(defect), curves, 0)
    np.testing.assert_array_equal(zero["parseval_relative_error"], 0)
    assert all(band["steady_squared_defect_fraction"] is None for band in zero["curve_bands"])


def test_upper_cf_load_has_the_exact_constant_alpha_dipole_field(geometry):
    """The exact j=B0 toroidal field requires no potential fit."""
    labels = np.array([[0.17, 0.3, 0], [0.6, 1.1, 0], [1.1, 3.1, 0]])
    x, _ = tube_jacobian(geometry["cap"], labels)
    table = dict(points=np.concatenate((x[:, 0], x[:, 1])), labels=np.tile(labels, (2, 1)))
    K = upper_curl_free_current_array(
        geometry, table, order=24, radial_degree=1, longitude_degree=1
    )
    alpha = np.zeros(24)
    alpha[0] = 1
    alpha[[6, 9, 12, 15]] = 0.5
    n = table["points"] / OUTER
    expected = (np.array([0, 0, 1]) - n[:, 2, None] * n) / OUTER**2
    np.testing.assert_allclose(K @ alpha, expected, atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(K[..., -6:-3], -K[..., -3:], atol=0, rtol=0)
    np.testing.assert_array_equal(K[..., :6], 0)
    table.update(curl_free_current=K, upper_potential=np.zeros((len(n), 4, 3)))
    B = upper_boundary_source_field(table) @ alpha
    np.testing.assert_allclose(B, np.cross([0, 0, 1], n) / OUTER**2, atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(-np.cross(n, B), -K @ alpha, atol=1e-15)


@pytest.mark.parametrize("batch", [False, True])
def test_upper_potential_work_moments_use_outward_load_sign(geometry, monkeypatch, batch):
    """The upper test load is -n cross grad(U), not lower-sheet K."""
    table = chart_quadrature(geometry, "upper", order=3, longitudes=6)
    _, jac = boundary_geometry.tube_jacobian(geometry["cap"], table["labels"])
    _, raw = boundary_geometry.enriched_potential_traces(
        table["points"],
        table["labels"],
        table["leg"],
        jac[np.arange(len(jac)), :, table["leg"]],
        SHBasis(16, 16),
        interface_order=3,
        longitude_degree=12,
    )
    rng = np.random.default_rng(537)
    h = dict(
        upper_interface_radial_degree=3,
        upper_potential_coordinates=rng.normal(size=(raw.shape[-1], 5)),
    )
    electric = rng.normal(size=(*table["points"].shape, 3) if batch else table["points"].shape)
    magnetic = boundary_geometry.potential_boundary_modes(h, geometry, table, None, lower=False)
    load = -np.cross(table["points"] / OUTER, magnetic.transpose(2, 0, 1)).transpose(1, 2, 0)
    expected = np.einsum("pci,pc...,p->i...", load, electric, table["weights"])
    actual = boundary_geometry.potential_work_moments(
        h, geometry, table, None, electric, lower=False
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("degree", [2, 14])
@pytest.mark.parametrize("batch", [False, True])
def test_native_lower_potential_uses_one_identical_scalar_gradient_and_work_space(
    geometry, monkeypatch, degree, batch
):
    """An empty regional space leaves exact solid-harmonic traces."""
    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    h = dict(lower_potential_degree=degree, lower_interface_coordinates=np.empty((0, 0)))
    projection = np.empty((len(ell), 0))
    _, n, Y, G = spherical_arrays(table["points"], basis)
    factor = -(2 * ell + 1) / (ell * (ell + 1))
    expected_scalar = (INNER * Y * factor)[..., ordering]
    expected_gradient = (G * factor)[..., ordering]
    scalar, gradient = boundary_geometry.lower_potential_traces(h, geometry, table, projection)
    np.testing.assert_allclose(scalar, expected_scalar, atol=0, rtol=0)
    np.testing.assert_allclose(gradient, expected_gradient, atol=0, rtol=0)
    rng = np.random.default_rng(164)
    amplitudes = rng.normal(size=(len(ell), 3))
    coefficients = boundary_geometry.lower_potential_coefficients(h, projection, amplitudes)
    scalar, gradient = boundary_geometry.lower_potential_traces(
        h, geometry, table, projection, coefficients=coefficients
    )
    contracted_scalar = scalar
    np.testing.assert_allclose(scalar, expected_scalar @ amplitudes, atol=2e-13)
    np.testing.assert_allclose(gradient, expected_gradient @ amplitudes, atol=2e-13)
    scalar, gradient_only = boundary_geometry.lower_potential_traces(
        h, geometry, table, projection, coefficients=coefficients, include_scalar=False
    )
    assert scalar is None
    np.testing.assert_allclose(gradient_only, gradient, atol=0, rtol=0)
    scalar_only, omitted = boundary_geometry.lower_potential_traces(
        h, geometry, table, projection, coefficients=coefficients, include_gradient=False
    )
    assert omitted is None
    np.testing.assert_array_equal(scalar_only, contracted_scalar)
    current = np.cross(n, expected_gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
    actual = boundary_geometry.potential_boundary_modes(h, geometry, table, projection, lower=True)
    np.testing.assert_allclose(actual, current, atol=2e-13)
    electric = rng.normal(size=(*n.shape, 3) if batch else n.shape)
    work = boundary_geometry.potential_work_moments(
        h, geometry, table, projection, electric, lower=True
    )
    np.testing.assert_allclose(
        work, np.einsum("pci,pc...,p->i...", current, electric, table["weights"]), atol=2e-13
    )


@pytest.mark.parametrize("batch", [False, True])
def test_harmonic_free_potential_has_identical_boundary_and_continuation(
    geometry, monkeypatch, batch
):
    """One array defines the scalar, gradient, load and its dual."""
    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    basis = SHBasis(4, 4, legendre_method="scipy")
    rng = np.random.default_rng(918)
    coefficients = rng.normal(size=(len(basis.n), 7))
    h = dict(lower_potential_harmonic_degree=4, lower_potential_harmonics=coefficients)
    _, n, Y, G = spherical_arrays(table["points"], basis)
    scalar, gradient = boundary_geometry.lower_potential_traces(h, geometry, table, None)
    np.testing.assert_allclose(scalar, Y @ coefficients)
    np.testing.assert_allclose(gradient, G @ coefficients / INNER)
    amplitudes = rng.normal(size=(7, 3))
    scalar_coefficients = boundary_geometry.lower_potential_coefficients(h, None, amplitudes)
    contracted, derivative = boundary_geometry.lower_potential_traces(
        h, geometry, table, None, coefficients=scalar_coefficients
    )
    np.testing.assert_allclose(contracted, scalar @ amplitudes, atol=2e-13)
    np.testing.assert_allclose(derivative, gradient @ amplitudes, atol=2e-13)
    omitted, derivative_only = boundary_geometry.lower_potential_traces(
        h, geometry, table, None, coefficients=scalar_coefficients, include_scalar=False
    )
    assert omitted is None
    np.testing.assert_array_equal(derivative_only, derivative)
    scalar_only, omitted = boundary_geometry.lower_potential_traces(
        h, geometry, table, None, coefficients=scalar_coefficients, include_gradient=False
    )
    assert omitted is None
    np.testing.assert_array_equal(scalar_only, contracted)
    current = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
    loads = boundary_geometry.potential_boundary_modes(h, geometry, table, None, lower=True)
    np.testing.assert_allclose(loads, current)
    electric = rng.normal(size=(*n.shape, 3) if batch else n.shape)
    work = boundary_geometry.potential_work_moments(h, geometry, table, None, electric, lower=True)
    np.testing.assert_allclose(
        work, np.einsum("pci,pc...,p->i...", current, electric, table["weights"]), atol=2e-13
    )


def test_closed_refinement_uses_retained_degree_not_padded_storage(monkeypatch):
    """Refine closed support without changing cap or sheet columns."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    refine = runpy.run_path(str(directory / "closed_current_refinement.py"))
    width, storage = 5, 8
    raw = np.zeros((3 * (storage + 1) * width + 2 * width, 25))
    raw[: 3 * width, : 3 * width] = np.eye(3 * width)
    h = dict(
        current_amplitudes=raw,
        current_degree=storage,
        current_longitude_degree=2,
        cap_coordinates=np.zeros((1, 5)),
    )
    added, insertion, previous = refine["added_closed_modes"](h, 4)
    assert previous == 2
    assert insertion == 15
    assert added.shape == (len(raw), 10)
    np.testing.assert_array_equal(added[15:25], np.eye(10))
    assert not np.any(added[:15]) and not np.any(added[25:])


def test_closed_restriction_preserves_caps_sheets_logs_and_potentials(monkeypatch):
    """Select closed columns, regardless of ordering or padded rows."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    restrict = runpy.run_path(str(directory / "closed_current_refinement.py"))[
        "closed_degree_indices"
    ]
    raw = np.zeros((60, 12))
    raw[:9, :9] = np.eye(9)
    raw[18, 9], raw[36, 10], raw[54, 11] = 2, 3, 4
    order = np.random.default_rng(344).permutation(12)
    raw = raw[:, order]
    h = dict(
        current_amplitudes=raw,
        current_degree=5,
        current_longitude_degree=1,
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.eye(3),
        steady=np.ones(19),  # Five potentials, twelve currents, two logs.
    )
    keep = restrict(h, 1)
    expected = np.r_[np.arange(5), 5 + np.flatnonzero((order < 6) | (order >= 9)), [17, 18]]
    np.testing.assert_array_equal(keep, expected)
    np.testing.assert_array_equal(restrict(h, 2), np.arange(19))
    with pytest.raises(ValueError, match="retained degree 2"):
        restrict(h, 3)
    raw[0, np.flatnonzero(order == 8)[0]] = 0.5
    with pytest.raises(ValueError, match="mixed"):
        restrict(h, 1)


def test_closed_refinement_keeps_both_hall_work_directions(geometry, monkeypatch):
    """Batched dual moments retain the nonsymmetric work form."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    refine = runpy.run_path(str(directory / "closed_current_refinement.py"))
    from experiments.igrf.boundary_geometry import potential_boundary_modes

    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    n = table["points"] / INNER
    trial = dict(
        lower_potential_degree=2,
        lower_interface_coordinates=np.empty((0, 0)),
        projection=np.empty((8, 0)),
        upper_interface_start=8,
        upper_potential_coordinates=np.empty((2, 2)),
    )
    h = {"trial_" + k: v for k, v in trial.items()}
    h["steady"] = np.zeros(13)
    rng = np.random.default_rng(573)
    old = np.cross(n[..., None], rng.normal(size=(*n.shape, 3)), axis=1)
    new = np.cross(n[..., None], rng.normal(size=(*n.shape, 4)), axis=1)
    a, b, c, f = refine["lower_cross_work"](h, geometry, table, old, new, dipole)
    free = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
    modes = np.concatenate((free, np.zeros((*n.shape, 2)), old, new), axis=-1)
    _, electric, drive = boundary_electric(dipole, table["points"], modes, sheet_current=modes)
    expected = np.einsum("pci,pcj,p->ij", modes, electric, table["weights"])
    np.testing.assert_allclose(a, expected[:13, 13:], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(b, expected[13:, :13], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(c, expected[13:, 13:], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(f, np.einsum("pci,pc,p->i", new, drive, table["weights"]))
    assert np.linalg.norm(a - b.T) > 0.01 * np.linalg.norm(a)


def test_nested_current_states_preserve_every_physical_family(monkeypatch):
    """Embedding adds zeros, not a projection of any field or state."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    functions = runpy.run_path(str(directory / "current_refinement_check.py"))
    fine = dict(
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.eye(2),
        current_amplitudes=np.eye(8),
        cap_coordinates=np.eye(1),
        coordinates=np.eye(2),
        lifting=np.ones((2, 2)),
        closed_log_amplitudes=np.ones((5, 2)),
        steady=np.arange(15.0),
    )
    columns = [0, 1, 2, 3, 6, 7]
    coarse = dict(
        fine, current_amplitudes=fine["current_amplitudes"][:, columns], steady=np.arange(13.0) / 3
    )
    result = functions["nested_current_states"]([coarse, fine])
    np.testing.assert_array_equal(result[:, 1], fine["steady"])
    np.testing.assert_array_equal(result[:5, 0], coarse["steady"][:5])
    np.testing.assert_array_equal(result[-2:, 0], coarse["steady"][-2:])
    np.testing.assert_array_equal(
        fine["current_amplitudes"] @ result[5:13, 0],
        coarse["current_amplitudes"] @ coarse["steady"][5:11],
    )
    np.testing.assert_array_equal(result[9:11, 0], 0)


def test_nested_potential_extension_preserves_original_fields(monkeypatch):
    """A complement basis keeps the old fields as an exact prefix."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    embed = runpy.run_path(str(directory / "current_refinement_check.py"))["nested_current_states"]
    coarse = dict(
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.eye(1),
        trial_lower_interface_longitude_degree=0,
        trial_lower_interface_coordinates=np.eye(2),
        trial_projection=np.array([[0.3, -0.5]]),
        current_amplitudes=np.eye(2),
        cap_coordinates=np.empty((1, 0)),
        closed_log_amplitudes=np.ones((5, 1)),
        steady=np.arange(7.0),
    )
    fine = dict(
        coarse,
        trial_upper_interface_start=5,
        trial_lower_closed_log_remainder=True,
        trial_lower_interface_coordinates=np.block(
            [[np.eye(2), np.ones((2, 2))], [np.zeros((2, 2)), np.eye(2)]]
        ),
        trial_projection=np.array([[0.3, -0.5, 1.2, -0.2]]),
        steady=np.arange(9.0),
    )
    embedded = embed([coarse, fine])
    np.testing.assert_array_equal(embedded[:, 0], [0, 1, 2, 0, 0, 3, 4, 5, 6])
    np.testing.assert_array_equal(embedded[:, 1], fine["steady"])
    fine["trial_lower_interface_coordinates"][0, 0] = 2
    with pytest.raises(AssertionError):
        embed([coarse, fine])


def test_harmonic_free_potential_cartesian_manufactured_gradient(geometry, monkeypatch):
    """Check derivatives against Cartesian polynomials, not SH code."""
    basis = SHBasis(2, 2, legendre_method="scipy")
    samples = chart_quadrature(geometry, "inner", order=4, longitudes=12)
    _, n, Y, _ = spherical_arrays(samples["points"], basis)
    values = np.column_stack((n[:, 2], n[:, 0] * n[:, 1]))
    coefficients = np.linalg.lstsq(Y, values, rcond=None)[0]
    h = dict(lower_potential_harmonic_degree=2, lower_potential_harmonics=coefficients)
    table = chart_quadrature(geometry, "inner", order=3, longitudes=7)
    n = table["points"] / INNER
    scalar, gradient = boundary_geometry.lower_potential_traces(h, geometry, table, None)
    expected = np.column_stack((n[:, 2], n[:, 0] * n[:, 1]))
    derivatives = (
        np.stack(
            (
                np.array([0, 0, 1]) - n[:, 2, None] * n,
                n[:, 1, None] * np.array([1, 0, 0])
                + n[:, 0, None] * np.array([0, 1, 0])
                - 2 * (n[:, 0] * n[:, 1])[:, None] * n,
            ),
            axis=-1,
        )
        / INNER
    )
    np.testing.assert_allclose(scalar, expected, atol=3e-14)
    np.testing.assert_allclose(gradient, derivatives, atol=3e-14)


@pytest.mark.parametrize("batched", [False, True])
def test_contracted_lower_fields_cancel_harmonics_before_synthesis(geometry, monkeypatch, batched):
    """A small physical field survives large cancelling coordinates."""
    evaluate = boundary_geometry.lower_potential_traces
    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    basis = SHBasis(1, 1, legendre_method="scipy")
    _, _, Y, G = spherical_arrays(table["points"], basis)
    scalar, gradient = 1e-6 * Y[:, :1], 1e-6 * G[..., :1] / INNER

    def regional(*args, include_gradient=True, **kwargs):
        return scalar, gradient if include_gradient else None

    monkeypatch.setitem(evaluate.__globals__, "regional_traces", regional)
    trial = dict(
        lower_potential_degree=1,
        lower_interface_coordinates=np.ones((1, 1)),
        lower_interface_order=4,
        lower_interface_logarithmic=False,
        lower_interface_shared_footprints=False,
        lower_interface_intervals=1,
    )
    amplitudes = np.r_[np.full((3, 1), 2.0**50), np.ones((1, 1))]
    projection = (-1.5 * INNER) * amplitudes[:3]
    if not batched:
        amplitudes = amplitudes[:, 0]
    coefficients = boundary_geometry.lower_potential_coefficients(trial, projection, amplitudes)
    value, derivative = evaluate(trial, geometry, table, projection, coefficients=coefficients)
    np.testing.assert_array_equal(value, scalar if batched else scalar[:, 0])
    np.testing.assert_array_equal(derivative, gradient if batched else gradient[..., 0])


@pytest.mark.parametrize("longitude_degree", [3, 12, 16])
@pytest.mark.parametrize("closed_remainder", [False, True])
@pytest.mark.parametrize("harmonic_degree", [0, 2])
def test_steady_boundary_coordinates_keep_all_physical_cross_terms(
    geometry, monkeypatch, longitude_degree, closed_remainder, harmonic_degree
):
    """Eliminate tied lifting coordinates, not their fields or work."""
    regional_traces, boundary_modes = (
        boundary_geometry.regional_traces,
        boundary_geometry.boundary_modes,
    )
    from scripts.tools.check_igrf_regular_cap import cap_residue_lifting

    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    rng = np.random.default_rng(314)
    count = len(table["points"])
    table["footprint_potential"] = rng.normal(size=(count, 7, 250))
    table["sheet_current"] = rng.normal(size=(count, 3, 350))
    Q = rng.normal(size=(350, 3))
    lifting = Q[-250:].copy()
    lifting[:200] = cap_residue_lifting(lifting[:200].reshape(2, 4, 25, 3)).reshape(200, 3)
    _, Gregional = regional_traces(
        table,
        geometry,
        4,
        radial_intervals=1,
        longitude_degree=longitude_degree,
        closed_log_remainder=closed_remainder,
    )
    basis = SHBasis(harmonic_degree, harmonic_degree, legendre_method="scipy")
    projection = rng.normal(size=(basis.coefficient_count, Gregional.shape[-1]))
    S = np.diag(np.linspace(0.5, 2, Gregional.shape[-1]))
    # No H or volume-energy data is supplied: the steady load has none.
    h = dict(
        lower_potential_degree=harmonic_degree,
        lower_interface_order=4,
        lower_interface_logarithmic=False,
        lower_interface_shared_footprints=False,
        lower_interface_intervals=1,
        lower_interface_longitude_degree=longitude_degree,
        lower_interface_coordinates=S,
        lower_closed_log_remainder=closed_remainder,
    )
    reduced = boundary_modes(h, geometry, table, projection, Q, lifting, lower=True)
    electric = rng.normal(size=(count, 3))
    moments = boundary_geometry.potential_work_moments(
        h, geometry, table, projection, electric, lower=True
    )
    expected = np.einsum("pci,pc,p->i", reduced[..., : len(moments)], electric, table["weights"])
    np.testing.assert_allclose(moments, expected, rtol=2e-12, atol=2e-12)
    electric_batch = rng.normal(size=(count, 3, 4))
    moments = boundary_geometry.potential_work_moments(
        h, geometry, table, projection, electric_batch, lower=True
    )
    expected = np.einsum(
        "pci,pcj,p->ij", reduced[..., : len(moments)], electric_batch, table["weights"]
    )
    np.testing.assert_allclose(moments, expected, rtol=2e-12, atol=2e-12)
    coefficients = rng.normal(size=(reduced.shape[-1] - Q.shape[-1], 5))
    contracted = boundary_geometry.potential_boundary_modes(
        h, geometry, table, projection, lower=True, amplitudes=coefficients
    )
    scalar, gradient = boundary_geometry.lower_potential_traces(h, geometry, table, projection)
    scalar_coefficients = boundary_geometry.lower_potential_coefficients(
        h, projection, coefficients
    )
    scalar_c, gradient_c = boundary_geometry.lower_potential_traces(
        h, geometry, table, projection, coefficients=scalar_coefficients
    )
    np.testing.assert_allclose(scalar_c, scalar @ coefficients, atol=2e-12, rtol=2e-13)
    np.testing.assert_allclose(gradient_c, gradient @ coefficients, atol=2e-12, rtol=2e-13)
    scalar_only, omitted = boundary_geometry.lower_potential_traces(
        h, geometry, table, projection, coefficients=scalar_coefficients, include_gradient=False
    )
    assert omitted is None
    np.testing.assert_array_equal(scalar_only, scalar_c)
    np.testing.assert_allclose(
        contracted, reduced[..., : len(coefficients)] @ coefficients, atol=2e-12, rtol=2e-13
    )
    _, n, _, G = spherical_arrays(table["points"], basis)
    transform = boundary_geometry.lower_potential_coordinate_matrix(dict(h, projection=projection))
    np.testing.assert_allclose(
        np.concatenate((G / INNER, Gregional), axis=-1) @ transform,
        gradient,
        rtol=2e-13,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        contracted, np.cross(n, gradient_c.transpose(2, 0, 1)).transpose(1, 2, 0), atol=2e-12
    )
    ell = np.asarray(basis.n)
    smooth = -G * ((2 * ell + 1) / (ell * (ell + 1)))
    free = np.cross(n, np.concatenate((smooth, Gregional), axis=-1).transpose(2, 0, 1)).transpose(
        1, 2, 0
    )
    lift = np.cross(n, table["footprint_potential"][:, 4:7].transpose(2, 0, 1)).transpose(1, 2, 0)
    expanded = np.concatenate((free, lift, table["sheet_current"]), axis=-1)
    nfree = free.shape[-1]
    embedding = np.zeros((expanded.shape[-1], reduced.shape[-1]))
    embedding[:nfree, :nfree] = np.eye(nfree)
    embedding[len(ell) : nfree, len(ell) : nfree] = S
    # smooth uses Br coordinates, not scalar-jump coordinates.
    embedding[: len(ell), len(ell) : nfree] = (ell * (ell + 1) / (INNER * (2 * ell + 1)))[
        :, None
    ] * (projection @ S)
    embedding[nfree : nfree + 250, -3:] = lifting
    embedding[-350:, -3:] = Q
    np.testing.assert_allclose(reduced, expanded @ embedding, atol=5e-13, rtol=2e-13)
    _, Ee, _ = boundary_electric(dipole, table["points"], expanded, sheet_current=expanded)
    _, Er, _ = boundary_electric(dipole, table["points"], reduced, sheet_current=reduced)
    work = np.einsum("pci,pcj,p->ij", expanded, Ee, table["weights"], optimize=True)
    actual = np.einsum("pci,pcj,p->ij", reduced, Er, table["weights"], optimize=True)
    np.testing.assert_allclose(actual, embedding.T @ work @ embedding, atol=5e-12, rtol=2e-12)
    # Paired potentials reuse cap-current scalar shapes, not their
    # amplitudes. Orthogonalization preserves both complete spaces.
    table["cap_current"] = rng.normal(size=(count, 3, 2))
    P = rng.normal(size=(nfree, 2))
    C = np.array([[2.0, 0.3], [0, 0.7]])
    h.update(paired_lower_projection=P, paired_lower_coordinates=C)
    paired = boundary_modes(h, geometry, table, projection, Q, lifting, lower=True)
    expected = np.cross(n, table["cap_current"].transpose(2, 0, 1)).transpose(1, 2, 0)
    expected = (expected - reduced[..., :nfree] @ P) @ C
    np.testing.assert_allclose(paired[..., -2:], expected, atol=2e-12)
    np.testing.assert_array_equal(paired[..., : reduced.shape[-1]], reduced)


@pytest.mark.parametrize(
    "degree,longitude_degree,columns,modes",
    [
        (5, 12, [0, 28], [(4, 0, "cos"), (5, 2, "cos")]),
        (3, 16, [0, 31], [(0, 13, "cos"), (3, 16, "sin")]),
        (5, 20, [89, 145], [(4, 13, "cos"), (5, 20, "sin")]),
    ],
)
def test_additional_closed_fac_modes_obey_independent_current_continuity(
    geometry, monkeypatch, degree, longitude_degree, columns, modes
):
    """Check current continuity for extra radial and angular modes."""
    from scipy.special import eval_legendre

    extra = boundary_geometry.closed_current_modes
    step = 2e-4
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    labels = np.array([0.8, 1.3, 1]) + offsets
    points, jac = tube_jacobian(geometry["closed"], labels)
    for leg in (0, 1):
        table = dict(points=points[:, leg], labels=labels, region=np.zeros(9, int))
        K = extra(geometry, table, degree, source_order=32, longitude_degree=longitude_degree)[
            ..., columns
        ]
        n = table["points"] / INNER
        rotated = np.cross(n, K.transpose(2, 0, 1)).transpose(1, 2, 0)
        derivative = np.einsum("s,asck->ack", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3, 2)) / (
            12 * step
        )
        ja, jv = jac[0, :2, leg]
        divergence = (jv @ derivative[0] - ja @ derivative[1]) / (n[0] @ np.cross(ja, jv))
        coordinate = 2 * np.sin(labels[0, 0]) ** 2 - 1
        alpha = np.array(
            [
                eval_legendre(p, coordinate) * getattr(np, trig)(m * labels[0, 1])
                for p, m, trig in modes
            ]
        )
        expected = -alpha * (dipole(table["points"][:1])[0][0] @ n[0])
        np.testing.assert_allclose(divergence, expected, atol=2e-6, rtol=2e-5)

        # The same Green scalar also gives a divergence-free load by
        # rotating K. This is an independently differentiated identity,
        # not a second FAC amplitude or an extra endpoint condition.
        derivative = np.einsum("s,asck->ack", [1, -8, 8, -1], -K[1:].reshape(2, 4, 3, -1)) / (
            12 * step
        )
        paired_divergence = (jv @ derivative[0] - ja @ derivative[1]) / (n[0] @ np.cross(ja, jv))
        np.testing.assert_allclose(paired_divergence, 0, atol=2e-6)


@pytest.mark.parametrize("old_degree,degree", [(2, 3), (12, 16)])
def test_native_potential_enrichment_keeps_existing_fields(
    geometry, monkeypatch, old_degree, degree
):
    """Native insertion preserves the regional subtraction and FACs."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    extend = runpy.run_path(str(directory / "steady_native.py"))["extend_lower_harmonics"]
    modes, regional = boundary_geometry.boundary_modes, boundary_geometry.regional_traces
    table = chart_quadrature(geometry, "inner", order=3, longitudes=4)
    _, G = regional(table, geometry, 4, radial_intervals=1, longitude_degree=1)
    rng = np.random.default_rng(231)
    size = len(table["points"])
    table["sheet_current"] = rng.normal(size=(size, 3, 350))
    table["footprint_potential"] = rng.normal(size=(size, 7, 250))
    Q, lift = rng.normal(size=(350, 2)), rng.normal(size=(250, 2))
    native_count = SHBasis(old_degree, old_degree).coefficient_count
    trial = dict(
        lower_potential_degree=old_degree,
        lower_interface_order=4,
        lower_interface_logarithmic=False,
        lower_interface_shared_footprints=False,
        lower_interface_intervals=1,
        lower_interface_longitude_degree=1,
        lower_interface_coordinates=np.eye(G.shape[-1]),
        projection=rng.normal(size=(native_count, G.shape[-1])),
        upper_interface_start=native_count + G.shape[-1],
    )
    before = modes(trial, geometry, table, trial["projection"], Q, lift, lower=True)
    enlarged, retained, extra = extend(trial, before.shape[-1], degree)
    after = modes(enlarged, geometry, table, enlarged["projection"], Q, lift, lower=True)
    np.testing.assert_allclose(after[..., retained], before, rtol=2e-13, atol=2e-12)
    assert len(extra) == SHBasis(degree, degree).coefficient_count - native_count
    np.testing.assert_array_equal(np.sort(np.r_[retained, extra]), np.arange(after.shape[-1]))


def test_bounded_cap_enrichment_preserves_residue_and_full_balanced_space(geometry, monkeypatch):
    """Mean removal preserves the full balanced current space."""
    T, balance = boundary_geometry.cap_current_coordinates(geometry, 5, 2)
    np.testing.assert_allclose(balance @ T, 0, atol=2e-15)
    residue = np.einsum("p,pmk->mk", (-1.0) ** np.arange(6), T.reshape(6, 5, -1))
    np.testing.assert_allclose(residue, 0, atol=2e-15)
    old = np.zeros((60, 40))
    old[:20, :20] = old[30:50, 20:] = np.eye(20)
    b = np.r_[balance, -balance]
    Q = np.linalg.qr((b @ old)[:, None], mode="complete")[0][:, 1:]
    extra = np.zeros((60, 20))
    extra[:30, :10] = extra[30:, 10:] = T
    enlarged = np.column_stack((old @ Q, extra))
    np.testing.assert_allclose(b @ enlarged, 0, atol=2e-14)
    assert np.linalg.matrix_rank(enlarged) == 59


@pytest.mark.parametrize("lower", [True, False])
def test_bounded_cap_enrichment_has_correct_current_at_both_endpoints(
    geometry, monkeypatch, lower
):
    """Independent div K=-alpha Br on both legs; no radial conductor."""
    from scripts.tools.check_igrf_loaded import source_profile

    T, _ = boundary_geometry.cap_current_coordinates(geometry, 5, 2)
    step = 2e-4
    offsets = np.vstack(
        (np.zeros(3), [k * step * a for a in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    labels = np.array([0.6, 1.3, float(lower)]) + offsets
    points, jac = tube_jacobian(geometry["cap"], labels)
    radius = INNER if lower else OUTER
    profile = (
        source_profile(
            "cap",
            np.array([OUTER / np.cos(0.6) ** 2]),
            np.array([1.3]),
            5,
            2,
            cap_profile="grazing",
        )
        @ T
    )
    for leg in (0, 1):
        table = dict(points=points[:, leg], labels=labels, region=np.ones(9, int))
        modes = boundary_geometry.cap_current_modes(
            geometry, table, T, source_order=32, longitude_degree=2, lower=lower
        )
        n = table["points"] / radius
        K = modes if lower else np.cross(n, modes.transpose(2, 0, 1)).transpose(1, 2, 0)
        rotated = np.cross(n, K.transpose(2, 0, 1)).transpose(1, 2, 0)
        derivative = np.einsum("s,asck->ack", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3, 20)) / (
            12 * step
        )
        ja, jv = jac[0, :2, leg]
        divergence = (jv @ derivative[0] - ja @ derivative[1]) / (n[0] @ np.cross(ja, jv))
        expected = np.zeros(20)
        expected[leg * 10 : (leg + 1) * 10] = -profile[0] * (
            dipole(table["points"][:1])[0][0] @ n[0]
        )
        np.testing.assert_allclose(divergence, expected, atol=2e-6, rtol=2e-5)
        derivative = np.einsum("s,asck->ack", [1, -8, 8, -1], -K[1:].reshape(2, 4, 3, -1)) / (
            12 * step
        )
        paired_divergence = (jv @ derivative[0] - ja @ derivative[1]) / (n[0] @ np.cross(ja, jv))
        np.testing.assert_allclose(paired_divergence, 0, atol=2e-6)


def test_transmission_factor_enforces_the_actual_tensor_jump():
    """Faraday permits no delta curl(E) at a finite-energy footprint."""
    from scripts.tools.check_igrf_mapping import igrf_snapshot

    n = np.array([[0.4, 0.2, 0.8], [-0.3, 0.5, -0.7], [0.6, -0.5, 0.4]])
    n /= np.linalg.norm(n, axis=-1)[:, None]
    t = np.cross([0, 0, 1], n)
    t /= np.linalg.norm(t, axis=-1)[:, None]
    m = np.cross(t, n)
    for field in (dipole, igrf_snapshot()):
        ratio = footprint_transmission_factor(field, INNER * n, t)
        b = field(INNER * n)[0]
        b /= np.linalg.norm(b, axis=-1)[:, None]
        SP, SH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
        etaP, etaH = SP / (SP**2 + SH**2), SH / (SP**2 + SH**2)
        for sigma in (np.array([0.2, -0.7, 0.9]), np.array([-0.4, 0.3, 0.1])):
            jump = sigma[:, None] * (m + ratio[:, None] * t)
            electric_jump = etaP[:, None] * (jump - b * np.sum(b * jump, axis=-1)[:, None]) + etaH[
                :, None
            ] * np.cross(jump, b)
            np.testing.assert_allclose(np.sum(t * electric_jump, axis=-1), 0, atol=4e-17)
        assert np.linalg.norm(ratio) > 0.1


def test_transmission_weighted_potential_remains_curl_free(geometry):
    """A physical source weight changes the shape, not Ampere's law."""
    sheet = tube_sheet_geometry(geometry["cap"])
    x, h = np.array([1.21, 0.17, 0.29]), 2e-5
    points = np.vstack((x, x + h * np.eye(3), x - h * np.eye(3)))
    values, _ = footprint_potential_array(
        sheet,
        points,
        longitude_degree=1,
        source_weight=lambda x, xv: footprint_transmission_factor(dipole, x, xv),
    )
    gradient = (values[1:4, 3] - values[4:7, 3]) / (2 * h)
    np.testing.assert_allclose(gradient, values[0, :3], atol=2e-9, rtol=3e-7)
    derivative = (values[1:4, :3] - values[4:7, :3]) / (2 * h)
    np.testing.assert_allclose(derivative, derivative.transpose(1, 0, 2), atol=2e-8)


def test_reconstructed_footprint_electric_jump_vanishes_without_a_width(geometry):
    """Check actual Green limits, not only the algebraic ratio."""
    offsets = np.array([0.04, 0.02, 0.01])
    points = []
    for region, angles in (("closed", np.pi / 2 - offsets), ("cap", offsets)):
        labels = np.column_stack((angles, np.full(3, 1.1), np.ones(3)))
        points.append(tube_curve(geometry[region], labels)[0][:, 0])
    x = np.concatenate(points)
    sheet = tube_sheet_geometry(geometry["cap"])
    raw, _ = footprint_potential_array(
        sheet, x, longitude_degree=0, inner_trace=True, source_weight=lambda x, xv: np.ones(len(x))
    )
    lifted, _ = footprint_potential_array(
        sheet,
        x,
        longitude_degree=0,
        inner_trace=True,
        source_weight=lambda x, xv: footprint_transmission_factor(dipole, x, xv),
    )
    n = x / INNER
    K = raw[:, 4:7, :1] + np.cross(n, lifted[:, 4:7, :1].transpose(2, 0, 1)).transpose(1, 2, 0)
    _, E, _ = boundary_electric(dipole, x, np.zeros_like(K), sheet_current=K)
    _, Eraw, _ = boundary_electric(dipole, x, np.zeros_like(K), sheet_current=raw[:, 4:7, :1])
    tangent = np.array([-np.sin(1.1), np.cos(1.1), 0])
    residual = abs((E[:3, :, 0] - E[3:, :, 0]) @ tangent)
    original = abs((Eraw[:3, :, 0] - Eraw[3:, :, 0]) @ tangent)
    assert residual[-1] < residual[0] / 8
    assert residual[-1] < original[-1] * 0.005


@pytest.fixture(scope="module")
def geometry():
    """Trace a reusable dipole chart independently of source modes."""
    return {
        region: prepare_tube_geometry(dipole, region, degree=20, along_degree=16, longitudes=4)
        for region in ("closed", "cap")
    }


def test_geometric_jacobian_matches_differentiated_positions(geometry):
    """Check every coordinate derivative, including normalization."""
    q = np.array([[0.13, 0.41, 0.22], [0.67, 2.1, 0.83], [1.31, 4.9, 0.49]])
    # Repeated polynomial coordinates and unsorted longitudes must
    # retain the same positions and derivatives after contraction reuse.
    q = np.concatenate([q + [0, shift, 0] for shift in (0.0, 0.7, -0.3, 1.1)])[::-1]
    for g in geometry.values():
        x, dx = tube_jacobian(g, q)
        np.testing.assert_allclose(x, tube_curve(g, q)[0], atol=1e-15)
        for k in range(3):
            delta = np.eye(3)[k] * 2e-5
            numerical = (tube_curve(g, q + delta)[0] - tube_curve(g, q - delta)[0]) / 4e-5
            np.testing.assert_allclose(dx[:, k], numerical, atol=1e-9, rtol=2e-8)


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_shell_restriction_preserves_every_geometric_derivative(geometry, fraction):
    """Compare shell restriction with the full volume contraction."""
    labels = np.array([[0.3, 0.7, fraction], [0.8, 1.2, fraction], [1.2, 2.4, fraction]])
    volume = np.vstack((labels, [0.7, 1.1, 0.2]))
    for g in geometry.values():
        point, jac = tube_jacobian(g, labels)
        reference, derivative = tube_jacobian(g, volume)
        np.testing.assert_allclose(point, reference[: len(labels)], atol=2e-14, rtol=2e-14)
        np.testing.assert_allclose(jac, derivative[: len(labels)], atol=2e-14, rtol=2e-14)


def test_geometric_rules_integrate_both_spheres_and_full_gap(geometry):
    """The two regions cover the physical domain without overlap."""
    for domain, exact in (
        ("inner", 4 * np.pi * INNER**2),
        ("upper", 4 * np.pi * OUTER**2),
        ("volume", 4 * np.pi / 3 * (OUTER**3 - INNER**3)),
    ):
        rule = chart_quadrature(geometry, domain, order=20, longitudes=8)
        np.testing.assert_allclose(rule["weights"].sum(), exact, rtol=1e-8)
        np.testing.assert_allclose(rule["weights"] @ rule["points"], 0, atol=1e-13)


def test_endpoint_mu_rule_integrates_logarithmic_gradient_work(geometry):
    """Independent exact moment of psi=mu^2 log(mu) on one hemisphere.

    Integral |grad_S psi|^2 dS = 2pi integral_0^1
    (mu^2-mu^4)(2log(mu)+1)^2 dmu. The endpoint change of variable
    resolves this without smoothing the field or excluding a cap.
    """
    exact = 2 * np.pi * ((8 / 27 - 4 / 9 + 1 / 3) - (8 / 125 - 4 / 25 + 1 / 5))
    errors = []
    for order in (12, 24, 36):
        rule = chart_quadrature(
            geometry, "upper", order=order, longitudes=8, coordinate="endpoint_mu"
        )
        mu = np.sin(rule["labels"][:, 0])
        gradient_squared = (1 - mu**2) * mu**2 * (2 * np.log(mu) + 1) ** 2 / OUTER**2
        value = rule["weights"][rule["leg"] == 0] @ gradient_squared[rule["leg"] == 0]
        errors.append(abs(value - exact))
        np.testing.assert_allclose(rule["weights"].sum(), 4 * np.pi * OUTER**2, rtol=1e-8)
    assert errors[-1] < errors[0] / 100
    assert errors[-1] < 2e-9


def test_endpoint_rule_keeps_small_closed_line_measures_finite(geometry):
    """The Jacobian cancels analytically as the two footpoints meet."""
    table = chart_quadrature(geometry, "inner", order=128, longitudes=4, coordinate="endpoint_mu")
    assert np.isfinite(table["weights"]).all()
    assert np.all(table["weights"] > 0)
    np.testing.assert_allclose(table["weights"].sum(), 4 * np.pi * INNER**2, rtol=1e-8)


@pytest.mark.parametrize("coordinate", ["angle", "dipole_mu", "endpoint_mu"])
@pytest.mark.parametrize("breakpoints", [(), (0.875, 0.9375)])
def test_knot_split_rule_integrates_physical_surface_measure(geometry, coordinate, breakpoints):
    """Every local piece gets its own positive physical quadrature."""
    for domain, radius in (("inner", INNER), ("upper", OUTER)):
        rule = chart_quadrature(
            geometry,
            domain,
            order=16,
            longitudes=8,
            coordinate=coordinate,
            radial_intervals=4,
            radial_breakpoints=breakpoints,
        )
        assert np.all(rule["weights"] > 0)
        np.testing.assert_allclose(rule["weights"].sum(), 4 * np.pi * radius**2, rtol=2e-8)
        for region in np.unique(rule["region"]):
            chosen = (rule["region"] == region) & (rule["leg"] == 0)
            angle = rule["labels"][chosen, 0][::8]
            coordinate_values = 2 * angle / np.pi
            if coordinate != "angle":
                coordinate_values = np.sin(angle)
                if not region:
                    coordinate_values *= np.sqrt(
                        OUTER / (INNER + (OUTER - INNER) * coordinate_values**2)
                    )
            edges = np.union1d(np.linspace(0, 1, 5), breakpoints)
            bins = np.searchsorted(edges, coordinate_values) - 1
            np.testing.assert_array_equal(np.bincount(bins), np.full(len(edges) - 1, 16))


def test_boundary_mu_rule_resolves_harmonic_work_and_keeps_paired_labels(geometry):
    """A coordinate change improves integration, not the physical model.

    Dipole upper mu is exactly spherical cos(theta). An order-13 rule
    therefore integrates degree-12 scalar and gradient self-products.
    This independent harmonic identity detects undersampling of work.
    """
    with backend_context("numpy"):
        basis = SHBasis(12, 12, legendre_method="scipy")
        lower, upper = (
            chart_quadrature(geometry, domain, order=13, longitudes=32, coordinate="dipole_mu")
            for domain in ("inner", "upper")
        )
        np.testing.assert_allclose(upper["weights"].sum(), 4 * np.pi * OUTER**2, rtol=1e-8)
        np.testing.assert_allclose(lower["weights"].sum(), 4 * np.pi * INNER**2, rtol=2e-7)
        cap = lower["region"] == 1
        np.testing.assert_array_equal(lower["labels"][cap, :2], upper["labels"][:, :2])
        _, _, Y, gradient = spherical_arrays(upper["points"], basis)
        n = np.asarray(basis.n)
        norm = 4 * np.pi * OUTER**2 / (2 * n + 1)
        np.testing.assert_allclose(
            np.einsum("pk,pk,p->k", Y, Y, upper["weights"]), norm, rtol=2e-7
        )
        np.testing.assert_allclose(
            np.einsum("pck,pck,p->k", gradient, gradient, upper["weights"]),
            n * (n + 1) * norm,
            rtol=2e-7,
        )


def test_upper_potential_projection_resolves_the_continuation_degree(geometry):
    """Low-degree input must not alias into higher continuation modes.

    The endpoint coordinate change resolves logarithmic traces but
    turns even polynomial harmonics into nonpolynomial integrands.
    Quadrature must resolve the projection's test functions as well
    as the input. Use an independent Legendre polynomial gradient.
    """
    basis = SHBasis(64, 0, legendre_method="scipy")
    ell = np.asarray(basis.n)
    exact = (ell == 16).astype(float)
    errors = []
    for order in (32, 64):
        rule = chart_quadrature(
            geometry, "upper", order=order, longitudes=8, coordinate="endpoint_mu"
        )
        normal = rule["points"] / OUTER
        mu = normal[:, 2]
        gradient = (
            np.polynomial.legendre.Legendre.basis(16).deriv()(mu)[:, None]
            * (np.array([0.0, 0.0, 1.0]) - mu[:, None] * normal)
            / OUTER
        )
        test = spherical_arrays(rule["points"], basis)[3] / OUTER
        projected = np.einsum("pck,pc,p->k", test, gradient, rule["weights"])
        projected /= 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        errors.append(np.max(abs(projected - exact)))
    assert errors[0] > 0.1  # Reproduce the former underintegrated projection.
    assert errors[1] < 1e-9


def test_sheet_is_extracted_from_the_identical_tube_geometry(geometry):
    """Do not separately approximate a shared physical separator."""
    v, fraction = 0.43, np.array([0.01, 0.4, 0.99])
    for region, g in geometry.items():
        sheet = tube_sheet_geometry(g)
        phase = np.exp(1j * v * sheet["orders"])
        c = np.einsum("tlvc,v->tlc", sheet["coefficients"], phase).real
        ct = np.einsum("tlvc,v->tlc", sheet["derivatives"], phase).real
        x, xt = sheet_curve(c, ct, fraction * np.sqrt(OUTER - INNER))
        labels = np.column_stack(
            (np.full(3, 0 if region == "cap" else np.pi / 2), np.full(3, v), fraction)
        )
        reference, derivative = tube_curve(g, labels)
        np.testing.assert_allclose(x, reference, atol=2e-15)
        np.testing.assert_allclose(xt * np.sqrt(OUTER - INNER), derivative, atol=2e-15)


def test_net_current_is_one_explicit_constraint_including_sheets(geometry):
    """Exclude only the inadmissible monopole current."""
    coordinates, balance = current_coordinates(geometry, radial_degree=1, longitude_degree=1)
    assert coordinates.shape == (24, 23)
    np.testing.assert_allclose(balance @ coordinates, 0, atol=2e-15)
    np.testing.assert_allclose(coordinates.T @ coordinates, np.eye(23), atol=8e-16)
    assert np.linalg.norm(balance[-6:]) > 0
    np.testing.assert_array_equal(balance[:6], 0)


def test_cartesian_harmonic_gradients_remain_tangent_near_the_poles():
    """acos(z/r) loses transverse position when z/r rounds to one."""
    basis = SHBasis(2, 2, legendre_method="scipy")
    points = np.array([[1e-9, 2e-9, 1.0], [2e-9, -1e-9, -1.0]])
    _, n, _, gradient = spherical_arrays(points, basis)
    np.testing.assert_allclose(np.einsum("pc,pck->pk", n, gradient), 0, atol=8e-16)


def test_free_potential_traces_and_lower_continuation_have_correct_signs(geometry):
    """Both free traces and the physical lower field match normal B."""
    with backend_context("numpy"):
        basis = SHBasis(2, 2, legendre_method="scipy")
        size = basis.coefficient_count
        for side, domain in enumerate(("inner", "upper")):
            rule = chart_quadrature(geometry, domain, order=20, longitudes=16)
            x = rule["points"]
            _, n, Y, _ = spherical_arrays(x, basis)
            B = potential_field_array(x, basis)
            normal = np.einsum("pc,pck->pk", n, B)
            expected = np.zeros_like(normal)
            expected[:, side * size : (side + 1) * size] = Y
            np.testing.assert_allclose(normal, expected, atol=1e-14)
            if domain == "inner":
                coefficients, lower, residual = inner_trace_projection(
                    x, rule["weights"], B, basis
                )
                np.testing.assert_allclose(coefficients[:, :size], np.eye(size), atol=5e-9)
                np.testing.assert_allclose(residual, 0, atol=1e-8)
                np.testing.assert_allclose(np.einsum("pc,pck->pk", n, lower), normal, atol=1e-8)


def test_cartesian_boundary_loads_agree_with_physical_tensor_operators():
    """Check units, ideality, Hall orientation and upper passivity."""
    with backend_context("numpy"):
        x = np.array([[0.2, 0.3, 1.0], [0.3, 0.4, -1.0], [1.0, 0.2, 0.1]])
        x *= OUTER / np.linalg.norm(x, axis=-1)[:, None]
        n = x / OUTER
        magnetic = np.arange(18).reshape(3, 3, 2) / 17
        B0 = dipole(x)[0]
        b = B0 / np.linalg.norm(B0, axis=-1)[:, None]
        g, E, drive = boundary_electric(dipole, x, magnetic)
        Z = alfven_impedance_operator((MAGNETIC_SCALE_T * B0).T, 2e-18, n.T, boris_speed=1e6)
        tangential = np.asarray(Z(g.transpose(1, 0, 2))).transpose(1, 0, 2) / (
            MU0 * REFERENCE_RADIUS_M
        )
        expected = E - n[..., None] * np.einsum("pc,pck->pk", n, E)[:, None]
        np.testing.assert_allclose(tangential, expected, atol=3e-17)
        np.testing.assert_allclose(np.einsum("pc,pck->pk", b, E), 0, atol=3e-17)
        np.testing.assert_allclose(np.einsum("pc,pc->p", b, drive), 0, atol=1e-20)
        assert np.all(np.einsum("pck,pck->pk", g, E) >= 0)
        x *= INNER / OUTER
        K, EI, _ = boundary_electric(dipole, x, magnetic, lower=np.zeros_like(magnetic))
        SigmaP, SigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
        R = np.asarray(
            perpendicular_resistance_tensor(
                SigmaP / (SigmaP**2 + SigmaH**2), SigmaH / (SigmaP**2 + SigmaH**2), b.T
            )
        )
        expected = np.einsum("abp,pbk->pak", R, K) / (MU0 * REFERENCE_RADIUS_M)
        np.testing.assert_allclose(EI, expected, atol=2e-17)


@pytest.mark.parametrize("cosine", [0.0, 1e-16, -1e-16, 1e-12, -1e-12, 1e-8, 1.0, -1.0])
def test_upper_load_retains_small_positive_grazing_impedance(cosine):
    """Do not subtract nearly equal numbers to obtain the small load."""
    points = np.array([[0.0, 0.0, OUTER]])
    direction = np.array([np.sqrt(1 - cosine**2), 0.0, cosine])
    magnetic = np.array([[[0.0], [1.0], [0.0]]])

    def field(x):
        return np.broadcast_to(10 * direction, x.shape), None

    with backend_context("numpy"):
        g, E, _ = boundary_electric(field, points, magnetic)
        Z = alfven_impedance_operator(
            (MAGNETIC_SCALE_T * field(points)[0]).T,
            2e-18,
            np.array([[0.0], [0.0], [1.0]]),
            boris_speed=1e6,
        )
        expected = np.asarray(Z(g.transpose(1, 0, 2))).transpose(1, 0, 2) / (
            MU0 * REFERENCE_RADIUS_M
        )
        np.testing.assert_allclose(E[:, :2], expected[:, :2], rtol=2e-15, atol=0)
        np.testing.assert_allclose(np.einsum("c,pck->pk", direction, E), 0, atol=3e-17)
        assert np.all(np.einsum("pck,pck->pk", g, E) >= 0)


@pytest.mark.parametrize("cosine", [0.0, 1e-16, -1e-16, 1e-12, -1e-12, 1e-8, 0.3])
def test_lower_load_retains_small_positive_grazing_resistance(cosine):
    """Pedersen work is etaP*c**2, including tiny normal fields."""
    points = np.array([[0.0, 0.0, INNER]])
    sine = np.sqrt(1 - cosine**2)
    direction = np.array([sine, 0.0, cosine])
    current = np.array([[[1.0], [0.0], [0.0]]])

    def field(x):
        return np.broadcast_to(direction, x.shape), None

    _, electric, _ = boundary_electric(field, points, current, sheet_current=current)
    sp, sh = 6.0, 3.0
    etaP, etaH = sp / (sp**2 + sh**2), sh / (sp**2 + sh**2)
    expected = np.array([etaP * cosine**2, -etaH * cosine, -etaP * sine * cosine]) / (
        MU0 * REFERENCE_RADIUS_M
    )
    np.testing.assert_allclose(electric[0, :, 0], expected, rtol=3e-15, atol=0)
    assert electric[0, 0, 0] >= 0


def test_full_source_assembly_keeps_cross_energy_and_passive_work(geometry):
    """Combine exact currents, sheet and free potential traces."""
    with backend_context("numpy"):
        tables = {}
        for domain in ("inner", "upper", "volume"):
            table = chart_quadrature(geometry, domain, order=12, longitudes=12)
            table["magnetic"] = dipole_composite_fields(table["points"])[..., :3]
            tables[domain] = table
        assembly = assemble_source_system(
            dipole, tables, np.eye(3), normal_degree=1, trace_degree=2
        )
        H, D = assembly["H"], assembly["D"]
        assert H.shape == (9, 9)
        np.testing.assert_allclose(H, H.T, atol=2e-15)
        assert np.linalg.eigvalsh(H).min() > 0
        assert np.linalg.eigvalsh((D + D.T) / 2).min() >= -1e-14
        assert abs(H[-3, -2]) > 0.1
        state = np.arange(9) / 8
        rate = assembly["A"] @ state + assembly["forcing"]
        np.testing.assert_allclose(
            state @ H @ rate, -state @ D @ state - state @ assembly["f"], atol=3e-15
        )


def test_known_potential_traces_are_not_numerically_reprojected(geometry):
    """Coarse integration must not change an already known normal B."""
    tables = {}
    for domain in ("inner", "upper", "volume"):
        table = chart_quadrature(geometry, domain, order=3, longitudes=8)
        table["magnetic"] = np.empty((len(table["points"]), 3, 0))
        tables[domain] = table
    with backend_context("numpy"):
        assembly = assemble_source_system(
            dipole, tables, np.empty((0, 0)), normal_degree=2, trace_degree=4
        )
    np.testing.assert_allclose(assembly["inner_normal_residual"], 0, atol=2e-14)


def test_potential_rows_are_weak_normal_faraday_at_both_spheres(geometry):
    """Work balance tests retained surface moments, not pointwise curl.

    On a sphere integral(Y*curl(E))=-integral((n cross grad(Y))*E).
    The two free potential traces must weight these two independent
    surface equations by their Green scalar potentials, including the
    lower ball. Arbitrary state/rate are used, not a solved residual.
    """
    with backend_context("numpy"):
        basis = SHBasis(1, 1, legendre_method="scipy")
        tables = {}
        for domain in ("inner", "upper", "volume"):
            table = chart_quadrature(geometry, domain, order=18, longitudes=16)
            table["magnetic"] = dipole_composite_fields(table["points"])[..., :3]
            tables[domain] = table
        assembly = assemble_source_system(
            dipole, tables, np.eye(3), normal_degree=1, trace_degree=2
        )
        state, rate = np.linspace(-0.3, 0.7, 9), np.linspace(0.2, -0.1, 9)
        moments = []
        for domain in ("inner", "upper"):
            table = tables[domain]
            r, normal, Y, gradient = spherical_arrays(table["points"], basis)
            B = np.concatenate(
                (potential_field_array(table["points"], basis), table["magnetic"]), axis=-1
            )
            lower = np.zeros_like(B) if domain == "inner" else None
            if domain == "inner":
                lower[..., :3] = normal[..., None] * Y[:, None] + gradient
            _, E, drive = boundary_electric(dipole, table["points"], B, lower=lower)
            electric = E @ state + drive
            test_current = np.cross(
                normal, (gradient / r[:, None, None]).transpose(2, 0, 1)
            ).transpose(1, 2, 0)
            normal_rate = np.einsum("pc,pc->p", normal, B @ rate)
            moments.append(
                Y.T @ (table["weights"] * normal_rate)
                - np.einsum("pck,pc,p->k", test_current, electric, table["weights"])
            )
        # Degree-one scalar potentials per free inner/upper normal B.
        A, B = 1.0, (INNER / OUTER) ** 3
        denominator = 2 * (1 - A * B)
        inner = -INNER * np.array([-2 * A * B - 1, 3 * A]) / denominator
        inner[0] += INNER
        upper = OUTER * np.array([-3 * B, 2 + A * B]) / denominator
        expected = (inner[:, None] * moments[0] + upper[:, None] * moments[1]).ravel()
        actual = (assembly["H"] @ rate + assembly["D"] @ state + assembly["f"])[:6]
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-9)


def test_potential_energy_green_identity_includes_lower_ball(geometry):
    """Independent volume integration of solenoidal polynomial fields.

    The fields contain both gradient and rotational parts, so the
    potential--current pairing is nonzero. Changing the volume rule
    cannot change the analytic potential energy or its boundary form.
    """
    tables = {}
    for domain in ("inner", "upper", "volume"):
        table = chart_quadrature(geometry, domain, order=18, longitudes=16)
        x = table["points"]
        table["magnetic"] = np.stack(
            (
                np.broadcast_to([1.0, 0.3, -0.4], x.shape) + np.cross([0.2, 0.1, 0.3], x),
                x @ np.array([[1.0, 0.2, 0.0], [0.2, -0.7, 0.0], [0.0, 0.0, -0.3]]),
            ),
            axis=-1,
        )
        tables[domain] = table
    with backend_context("numpy"):
        basis = SHBasis(2, 2, legendre_method="scipy")
        size = 2 * basis.coefficient_count
        expected_self, expected_cross = potential_energy_blocks(tables, np.eye(2), basis)
        B = np.concatenate(
            (
                potential_field_array(tables["volume"]["points"], basis),
                tables["volume"]["magnetic"],
            ),
            axis=-1,
        )
        gap = np.einsum("pci,pcj,p->ij", B, B, tables["volume"]["weights"])
        inner = tables["inner"]
        all_inner = np.concatenate(
            (potential_field_array(inner["points"], basis), inner["magnetic"]), axis=-1
        )
        q, _, _ = inner_trace_projection(inner["points"], inner["weights"], all_inner, basis)
        n = np.asarray(basis.n)
        energy = gap + q.T @ ((INNER**3 * 4 * np.pi / (n * (2 * n + 1)))[:, None] * q)
    np.testing.assert_allclose(expected_self, expected_self.T, atol=3e-15)
    np.testing.assert_allclose(expected_self, energy[:size, :size], atol=2e-8)
    np.testing.assert_allclose(expected_cross, energy[:size, size:], atol=2e-8)
    assert np.linalg.norm(expected_cross) > 1


def test_footprint_energy_keeps_the_infinite_potential_tail(geometry):
    """A projected lower trace must not truncate the enriched energy.

    Use two axisymmetric dipole footprint rings. Their surface loads
    follow directly by integrating div_S(K_cf)=-j_r from a pole,
    independently of the magnetic Green reconstruction.
    """
    tables = {}
    sheet = tube_sheet_geometry(geometry["cap"])
    for domain in ("inner", "upper", "volume"):
        table = chart_quadrature(
            geometry, domain, order=12 if domain != "volume" else 4, longitudes=8
        )
        table["magnetic"] = np.zeros((len(table["points"]), 3, 2))
        table["footprint_potential"], _ = footprint_potential_array(
            sheet, table["points"], longitude_degree=0, inner_trace=domain == "inner"
        )
        tables[domain] = table
    normal = tables["inner"]["points"] / INNER
    mu = normal[:, 2]
    centers = np.array([1, -1]) * np.sqrt(1 - INNER / OUTER)
    derivative = ((mu[:, None] + 1) / 2 - (mu[:, None] > centers)) / (1 - mu**2)[:, None]
    derivative *= np.array([1, -1]) / OUTER**2
    Kcf = (np.array([0, 0, 1]) - mu[:, None] * normal)[..., None] * derivative[:, None] / INNER
    with backend_context("numpy"):
        assemblies = [
            assemble_source_system(
                dipole,
                tables,
                np.zeros((2, 0)),
                normal_degree=1,
                trace_degree=n,
                lower_current=Kcf,
                footprint_potentials=True,
            )
            for n in (1, 4)
        ]
    first, second = assemblies
    assert first["potential_count"] == 8
    np.testing.assert_allclose(first["H"], second["H"], atol=2e-15)
    np.testing.assert_allclose(first["D"], second["D"], atol=2e-15)
    np.testing.assert_allclose(first["H"], first["H"].T, atol=2e-15)
    assert np.linalg.eigvalsh(first["H"]).min() > 0
    # A ring's normal l=1 coefficient is -F*P_1(center)/(2*a).
    # Compare the continuous-scalar Green direction with this exact
    # harmonic moment, not with another sampled logarithmic trace.
    harmonic_trace = np.zeros((6, 2))
    harmonic_trace[0] = -np.sqrt(1 - INNER / OUTER) / (2 * INNER * OUTER**2)
    harmonic_trace[3] = harmonic_trace[0] * (INNER / OUTER) ** 3
    expected_cross = first["H"][:6, :6] @ harmonic_trace
    np.testing.assert_allclose(first["H"][:6, 6:], expected_cross, atol=2e-8)


def test_field_checkpoint_reuses_values_and_rejects_changed_geometry(
    geometry, monkeypatch, tmp_path
):
    """Restart expensive integrals without returning stale physics."""
    from scripts.tools import check_igrf_source_solve as experiment

    labels = np.array([[0.4, 0.7, 0.5]])
    samples = dict(
        points=tube_curve(geometry["closed"], labels)[0][:, 0], labels=labels, region=np.array([0])
    )
    monkeypatch.setattr(
        experiment,
        "tube_current_field",
        lambda g, *a, **kw: np.ones((3, 1 if g["region"] == "closed" else 2)),
    )
    monkeypatch.setattr(
        experiment, "continuous_sheet_field", lambda g, x, **kw: (np.ones((len(x), 3, 2)), {})
    )
    options = dict(
        order=8, radial_degree=0, longitude_degree=0, checkpoint=tmp_path / "fields.npz"
    )
    first = current_field_array(geometry, samples, **options)

    def unexpected(*args, **kwargs):
        raise AssertionError("A saved field should not be reconstructed again.")

    monkeypatch.setattr(experiment, "tube_current_field", unexpected)
    monkeypatch.setattr(experiment, "continuous_sheet_field", unexpected)
    np.testing.assert_array_equal(current_field_array(geometry, samples, **options), first)
    with pytest.raises(ValueError, match="different calculation"):
        current_field_array(geometry, dict(samples, points=samples["points"] * 1.001), **options)


def test_off_grid_faraday_diagnostic_recovers_independent_vector_potential(geometry, monkeypatch):
    """A= C cross x/2 + m cross x/r^3 checks signs and derivatives."""
    from scripts.tools import check_igrf_source_solve as experiment

    monkeypatch.setattr(
        experiment,
        "current_field_array",
        lambda g, samples, **kw: np.zeros((len(samples["points"]), 3, 24)),
    )

    def electric(field, points, magnetic, *, lower=None, sheet_current=None):
        r = np.linalg.norm(points, axis=-1)
        axes = np.eye(3)[[2, 0, 1]]  # Schmidt (cos10,cos11,sin11).
        k = (INNER / OUTER) ** 3
        C = np.r_[np.full(3, -k), np.ones(3)] / (1 - k)
        m = np.r_[np.ones(3), -np.ones(3)] * INNER**3 / (2 * (1 - k))
        cross = np.cross(np.tile(axes, (2, 1))[None], points[:, None]).transpose(0, 2, 1)
        E = -cross * (C / 2 + m / r[:, None] ** 3)[:, None]
        return np.zeros_like(magnetic), E, np.zeros_like(points)

    monkeypatch.setattr(experiment, "boundary_electric", electric)
    state = np.array([[0.2, 0.1, -0.3, 0.4, 0.7, -0.2]]) * np.exp([[0], [0.5]])
    saved = dict(
        state=state,
        rate=state,
        times=np.array([0.0, 0.5]),
        coordinates=np.empty((24, 0)),
        normal_coefficients=np.zeros((3, 6)),
    )
    with backend_context("numpy"):
        report, _ = differential_checks(
            dipole,
            geometry,
            saved,
            normal_degree=1,
            trace_degree=1,
            radial_degree=1,
            longitude_degree=1,
            order=8,
            step=0.002,
        )
    for item in report:
        if item["domain"] != "volume":
            np.testing.assert_allclose(item["faraday_defect"], 0, atol=5e-9)
        else:
            np.testing.assert_allclose(item["rate"]["curl_defect"], 0, atol=2e-8)


def test_interface_diagnostic_counts_volume_and_sheet_current(geometry, monkeypatch):
    """Use an analytic field independently of Biot--Savart."""
    from scripts.tools import check_igrf_curve_quadrature as curve
    from scripts.tools import check_igrf_source_solve as experiment

    def analytic_fields(g, samples, **options):
        x = samples["points"]
        r = np.linalg.norm(x, axis=-1)
        rho2 = np.sum(x[:, :2] ** 2, axis=-1)
        psi = rho2 / r**3
        grad_phi = np.cross([0, 0, 1], x) / rho2[:, None]
        B = np.zeros((len(x), 3, 24))
        B[..., 0] = grad_phi * ((psi - 1 / OUTER) * (psi > 1 / OUTER))[:, None]
        cap = dipole_grazing_fields(x)
        B[..., 6] = B[..., 12] = cap[..., 0] / 2
        B[..., 9] = B[..., 15] = cap[..., 1] / 2
        B[..., 18] = B[..., 21] = grad_phi * (psi > 1 / OUTER)[:, None] / (2 * OUTER**2)
        return B

    monkeypatch.setattr(
        curve,
        "curve_current_array",
        lambda g, samples, **kw: analytic_fields(g, samples, **kw)[..., :18],
    )
    monkeypatch.setattr(
        experiment,
        "continuous_sheet_field",
        lambda g, points, **kw: (analytic_fields(g, dict(points=points))[..., 18:], {}),
    )
    state = np.zeros(30)
    state[6] = 1
    state[6 + np.array([6, 9, 12, 15])] = 0.5
    state[6 + np.array([18, 21])] = 0.7
    saved = dict(state=state[None], rate=state[None] / 3, coordinates=np.eye(24))
    with backend_context("numpy"):
        report = interface_current_checks(
            dipole, geometry, saved, radial_degree=1, longitude_degree=1, order=8
        )
    for item in report:
        for name in ("state", "rate"):
            np.testing.assert_allclose(
                item[name]["circulation"], item[name]["enclosed_current"], atol=2e-10, rtol=2e-8
            )


def test_direct_lower_current_recovers_exact_fac_continuity_load(geometry):
    """Avoid magnetic normal-trace projection in the lower current."""
    labels = np.array([[0.41, 0.33, 1.0], [1.02, 1.17, 1.0]])
    points = np.concatenate(
        [tube_curve(geometry[region], labels)[0][:, 0] for region in ("closed", "cap")]
    )
    samples = dict(points=points, labels=np.tile(labels, (2, 1)), region=np.array([0, 0, 1, 1]))
    amplitudes = np.zeros(24)
    amplitudes[0] = 1
    amplitudes[[6, 9, 12, 15]] = 0.5
    amplitudes[[18, 21]] = 0.7
    expected_B = (
        dipole_composite_fields(points)[..., 0] + 0.7 * dipole_composite_fields(points)[..., 2]
    )
    expected = np.cross(points / INNER, expected_B)
    K = (
        lower_sheet_current_array(geometry, samples, order=32, radial_degree=1, longitude_degree=1)
        @ amplitudes
    )
    np.testing.assert_allclose(K, expected, atol=2e-8, rtol=2e-7)


def test_surface_current_kernel_matches_independent_l1_inverse_laplacian():
    """For j_r=k.n, K=a*(k-n*(n.k))/2, with the stated sign."""
    mu, w = roots_legendre(24)
    v = np.arange(48) * 2 * np.pi / 48
    n = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(v),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(v),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(w, 48) * 2 * np.pi / 48 * INNER**2
    kernel = curl_free_sheet_kernel([[0, 0, INNER]], INNER * n)[0]
    current = np.einsum("pc,pk,p->ck", kernel, n, weights)
    np.testing.assert_allclose(current, np.diag([INNER / 2, INNER / 2, 0]), atol=2e-15)
