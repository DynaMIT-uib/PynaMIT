"""Continuous FAC volumes, including the grazing singularity."""

import json

import numpy as np
import pytest
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    endpoint_coordinates,
    endpoint_curve,
    endpoint_sheet_current,
    endpoint_sources,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    footprint_transmission_factor,
    lower_potential_array,
)
from scripts.tools.check_igrf_tube_field import (
    adaptive_tube_current_field,
    cap_potential_array,
    curve_current_field,
    lower_current_potential,
    lower_sheet_current_array,
    lower_surface_offset,
    prepare_tube_geometry,
    tube_current_field,
    tube_curve,
    tube_curve_grid,
    tube_jacobian,
    tube_radius,
    tube_sheet_geometry,
    tube_volume_rule,
)

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_volume_field import dipole_grazing_fields

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def geometries():
    """Prepare reusable geometry independently of source profiles."""
    return {
        region: prepare_tube_geometry(dipole, region, degree=20, along_degree=16, longitudes=4)
        for region in ("closed", "cap")
    }


def test_separator_geometry_obeys_the_radius_chart_chain_rule(geometries):
    """The lower footprint is quadratic in angle, not a folded curve.

    At the separator u_a=0. Hence X_a=X_r*r_a and X_f=X_r*r_f.
    Their ratio on the cap is sqrt(R/(R-a))*(1-f), including its
    continuous upper-apex limit. On the closed side X_a=0. This
    geometric identity must survive interpolation, including f=1.
    """
    fraction = np.array([0, 0.13, 0.47, 0.86, 1.0])
    longitude = np.array([0.2, 0.7, 1.3, 2.1, 4.6])
    for region, angle in (("closed", np.pi / 2), ("cap", 0.0)):
        labels = np.column_stack((np.full_like(fraction, angle), longitude, fraction))
        _, jacobian = tube_jacobian(geometries[region], labels)
        expected = (
            np.sqrt(OUTER / (OUTER - INNER)) * (1 - fraction)[:, None, None] * jacobian[:, 2]
            if region == "cap"
            else np.zeros_like(jacobian[:, 0])
        )
        np.testing.assert_allclose(jacobian[:, 0], expected, rtol=0, atol=3e-12)


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_lower_surface_offsets_difference_the_same_geometry(geometries, region):
    """Stable subtraction does not change the traced polynomial."""
    label = np.array([0.37, 1.2])
    shifts = np.array([[0.02, -0.03], [-0.003, 0.004], [1e-5, -2e-5]])
    points = tube_jacobian(geometries[region], np.c_[label + shifts, np.ones(3)])[0]
    base = tube_jacobian(geometries[region], np.r_[label, 1][None])[0][0]
    for leg in (0, 1):
        actual = lower_surface_offset(geometries[region], label, shifts, leg)
        np.testing.assert_allclose(actual, points[:, leg] - base[leg], atol=2e-15, rtol=2e-11)


def test_lower_surface_offsets_retain_sub_ulp_longitude_motion(geometries):
    """A resolvable local displacement survives absolute rounding."""
    label = np.array([2.0471356412219982e-7, 0.19634954084936207])
    shifts = np.array([[0.0, 1e-20], [0.0, -1e-20]])
    np.testing.assert_array_equal(label + shifts[0], label)
    _, J = tube_jacobian(geometries["cap"], np.r_[label, 1][None])
    for leg in (0, 1):
        actual = lower_surface_offset(geometries["cap"], label, shifts, leg)
        expected = shifts[:, 1, None] * J[0, 1, leg]
        assert np.all(np.linalg.norm(actual, axis=-1) > 0)
        np.testing.assert_allclose(actual, expected, atol=1e-34, rtol=2e-13)


def test_cap_longitudes_meet_at_one_polar_field_line(geometries):
    """The omitted infinite-apex node is a limit, not a small ring."""
    longitude, fraction = np.meshgrid(np.linspace(0, 2 * np.pi, 17), [0, 0.3, 1])
    labels = np.column_stack(
        (np.full(longitude.size, np.pi / 2), longitude.ravel(), fraction.ravel())
    )
    points, jacobian = tube_jacobian(geometries["cap"], labels)
    points = points.reshape(3, 17, 2, 3)
    np.testing.assert_allclose(points - points[:, :1], 0, rtol=0, atol=2e-14)
    np.testing.assert_allclose(jacobian[:, 1], 0, rtol=0, atol=2e-14)


def test_endpoint_weight_tangent_is_the_derivative_of_its_position(geometries):
    """Transmission tangents differentiate the normalized curve."""
    angle, longitude = np.array([0.2, 0.8, 1.4]), np.array([0.3, 1.2, 3.4])
    step = 1e-3
    for region in ("closed", "cap"):
        for geometry in geometries[region]["boundaries"].values():
            x, tangent = endpoint_curve(geometry, angle, longitude)
            samples = [
                endpoint_sources(
                    geometry,
                    angle,
                    longitude + k * step,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="grazing",
                )[0]
                for k in (-2, -1, 1, 2)
            ]
            derivative = np.einsum("s,splc->plc", [1, -8, 8, -1], samples) / (12 * step)
            np.testing.assert_allclose(tangent, derivative, atol=3e-12, rtol=3e-10)
            np.testing.assert_allclose(np.sum(x * tangent, axis=-1), 0, atol=3e-15)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_boundary_jacobian_contraction_matches_the_full_volume_tensor(geometries, fraction):
    """A shared radial coordinate changes cost, not the traced field."""
    labels = np.array([[0.2, 0.7, fraction], [0.8, 1.2, fraction], [1.3, 2.3, fraction]])
    mixed = np.vstack((labels, [0.4, 0.8, 0.6]))
    for geometry in geometries.values():
        actual = tube_jacobian(geometry, labels)
        expected = tube_jacobian(geometry, mixed)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b[: len(labels)], rtol=3e-13, atol=3e-14)
        empty = tube_jacobian(geometry, np.empty((0, 3)))
        assert empty[0].shape == (0, 2, 3)
        assert empty[1].shape == (0, 3, 2, 3)


def test_jacobian_batches_only_the_exact_fourier_expansion(geometries, monkeypatch):
    """Bound temporary storage without changing physical derivatives."""
    from numpy.polynomial import chebyshev as cheb
    from scripts.tools.check_igrf_tube_field import tube_radial_jacobian

    a, v, f = np.meshgrid(
        np.linspace(0.03, 1.5, 7),
        np.arange(53) * (2 * np.pi / 53),
        np.linspace(0, 1, 13),
        indexing="ij",
    )
    labels = np.column_stack((a.ravel(), v.ravel(), f.ravel()))
    labels = labels[np.random.default_rng(155).permutation(len(labels))]
    a, v, f = labels.T
    einsum, chunks = np.einsum, []

    def counted(expression, *arrays, **kwargs):
        if expression == "pv,pvlc->plc":
            chunks.append(len(arrays[0]))
        return einsum(expression, *arrays, **kwargs)

    monkeypatch.setattr(np, "einsum", counted)
    for g in geometries.values():
        c = g["coefficients"]
        A, F = (
            cheb.chebvander(4 * a / np.pi - 1, len(c) - 1),
            cheb.chebvander(2 * f - 1, c.shape[1] - 1),
        )
        phase = np.exp(1j * v[:, None] * g["orders"])
        fields = []
        for d in (
            c,
            4 / np.pi * cheb.chebder(c, axis=0),
            c * (1j * g["orders"])[None, None, :, None, None],
            g["derivatives"],
        ):
            fields.append(
                einsum(
                    "pa,pt,pv,atvlc->plc",
                    A[:, : d.shape[0]],
                    F[:, : d.shape[1]],
                    phase,
                    d,
                    optimize=True,
                ).real
            )
        norm = np.linalg.norm(fields[0], axis=-1)[..., None]
        normal = fields[0] / norm
        derivative = np.stack(
            [(d - normal * np.sum(normal * d, axis=-1)[..., None]) / norm for d in fields[1:]],
            axis=1,
        )
        radius = tube_radius(g["region"], a, f)[0]
        radial = tube_radial_jacobian(g["region"], a, f)
        expected_x = radius[:, None, None] * normal
        expected_J = (
            radius[:, None, None, None] * derivative + radial[:, :, None, None] * normal[:, None]
        )
        actual_x, actual_J = tube_jacobian(g, labels)
        np.testing.assert_allclose(actual_x, expected_x, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(actual_J, expected_J, rtol=3e-12, atol=3e-14)
    assert len(chunks) == 24
    assert max(chunks) <= 2048


@pytest.mark.parametrize("inner_trace", [False, True])
def test_cap_potential_reuses_sources_without_mixing_observations(geometries, inner_trace):
    """Grouping a shared source rule must preserve each observation."""
    labels = np.array([[0.2, 0.7, 1.0], [0.8, 0.7, 1.0], [0.4, 0.7, 1.0]])
    x = tube_curve(geometries["closed"], labels)[0]
    samples = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.concatenate((labels, labels)),
        region=np.zeros(6, int),
    )
    calls = []

    def weight(x, xv):
        calls.append(len(x))
        return 1 + 0.2 * x[:, 0]

    options = dict(
        order=8, radial_degree=1, longitude_degree=2, source_weight=weight, inner_trace=inner_trace
    )
    grouped = cap_potential_array(geometries, samples, **options)
    assert len(calls) == 1
    separate = np.concatenate(
        [
            cap_potential_array(
                geometries, {k: v[i : i + 1] for k, v in samples.items()}, **options
            )
            for i in range(len(samples["points"]))
        ]
    )
    np.testing.assert_allclose(grouped, separate, atol=3e-15, rtol=3e-13)


def test_grouped_current_fields_keep_both_legs_and_cross_region_sources(geometries):
    """Sharing source geometry must preserve every source and point."""
    labels = np.array([[0.2, 0.7, 0.0], [0.8, 0.7, 0.0]])
    x = tube_curve(geometries["cap"], labels)[0]
    samples = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.concatenate((labels, labels)),
        region=np.ones(4, int),
    )
    options = dict(order=6, segments=16, radial_degree=1, longitude_degree=2)
    grouped = curve_current_array(geometries, samples, **options)
    separate = []
    for point, label in zip(samples["points"], samples["labels"], strict=True):
        fields = []
        for region in ("closed", "cap"):
            split = label.copy()
            if region == "closed":
                split[0] = np.pi / 2
            fields.append(
                curve_current_field(
                    geometries[region], point, split, **options, cap_profile="grazing"
                )
            )
        separate.append(np.concatenate(fields, axis=-1))
    np.testing.assert_allclose(grouped, separate, atol=2e-14, rtol=2e-12)


def test_scalar_current_potential_matches_independent_current_and_scales(geometries):
    """Scalar derivatives retain volume endpoints and both sheets."""
    step = 1e-4
    labels = np.array([0.8, 1.1, 1.0]) + np.vstack(
        (np.zeros(3), step * np.eye(3)[:2], -step * np.eye(3)[:2])
    )
    x, jac = tube_jacobian(geometries["closed"], labels)
    samples = dict(
        points=x[:, 0],
        labels=labels,
        region=np.zeros(len(labels), int),
        leg=np.zeros(len(labels), int),
    )
    amplitudes = np.random.default_rng(12).normal(size=(24, 2))
    options = dict(radial_degree=1, longitude_degree=1)
    direct = (
        lower_sheet_current_array(
            geometries, {k: v[:1] for k, v in samples.items()}, order=40, **options
        )[0]
        @ amplitudes
    )
    expected = jac[0, :2, 0] @ direct
    errors = []
    for order in (16, 32):
        potential, current = lower_current_potential(
            geometries, samples, amplitudes, order=order, **options
        )
        derivative = (potential[1:3] - potential[3:5]) / (2 * step)
        errors.append(np.linalg.norm(derivative - expected) / np.linalg.norm(expected))
        assert np.linalg.norm(current[0] - direct) / np.linalg.norm(direct) < 1e-8
    # Log-weight integration resolves both orders to the independent
    # centered-difference floor; increasing order need not lower that.
    assert max(errors) < 1e-8
    scaled = lower_current_potential(geometries, samples, 1e-9 * amplitudes, order=32, **options)
    for small, normal in zip(scaled, (potential, current), strict=True):
        np.testing.assert_allclose(small / 1e-9, normal, rtol=2e-11, atol=2e-12)
    for zero in lower_current_potential(
        geometries, samples, np.zeros_like(amplitudes), order=32, **options
    ):
        np.testing.assert_array_equal(zero, 0)


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_neighbouring_cap_current_resolves_its_interface_without_high_order(
    geometries, monkeypatch, region
):
    """Axisymmetric current conservation gives a separate exact answer.

    Equal cap alpha=1/t profiles have zero total current. Their northern
    integrated flux is 2/R, so the source-free closed region has
    K_theta=-2/(a R sin(theta)). No Green formula supplies this answer.
    """
    angles = (
        np.array([np.pi / 2 - 0.04, np.pi / 2 - 0.02])
        if region == "closed"
        else np.array([0.0006, 0.0024])
    )
    labels = np.column_stack((angles, [0.7, 0.7], [1.0, 1.0]))
    points = tube_jacobian(geometries[region], labels)[0][:, 0]
    source = dict(
        points=points, labels=labels, region=np.full(2, int(region == "cap")), leg=np.zeros(2, int)
    )
    n = points / INNER
    sin_theta = np.linalg.norm(n[:, :2], axis=1)
    etheta = (n * n[:, 2, None] - [0, 0, 1]) / sin_theta[:, None]
    expected = -2 / (INNER * OUTER * sin_theta)[:, None] * etheta
    if region == "cap":
        expected *= (1 - np.sin(angles))[:, None]
    errors = []
    for order in (12, 20):
        _, gradient = lower_current_potential(
            geometries,
            source,
            np.array([[0], [1], [1], [0], [0]]),
            order=order,
            radial_degree=0,
            longitude_degree=0,
        )
        errors.append(np.linalg.norm(gradient[..., 0] - expected) / np.linalg.norm(expected))
    assert errors[-1] < 2e-7
    assert errors[0] < 2e-6
    from scripts.tools import check_igrf_tube_field as tube

    monkeypatch.setattr(tube, "endpoint_panels", lambda bounds, **kw: np.asarray(bounds))
    _, unsplit = lower_current_potential(
        geometries,
        source,
        np.array([[0], [1], [1], [0], [0]]),
        order=20,
        radial_degree=0,
        longitude_degree=0,
    )
    assert np.linalg.norm(unsplit[..., 0] - expected) / np.linalg.norm(expected) > 100 * errors[-1]


@pytest.mark.parametrize("order", [12, 24])
@pytest.mark.parametrize("region", ["closed", "cap"])
def test_cap_current_at_cartesian_roundoff_scale_obeys_current_continuity(
    geometries, order, region
):
    """Distinct Duffy nodes can round to the same Cartesian point.

    Check both legs against integrated polar flux, not another Green
    evaluation. These labels reproduce the smallest work-grid angle
    and two longitudes from the failed IGRF preparation.
    """
    labels = np.array(
        [[7.561869841767122e-7, v, 1] for v in (0.6872233929727672, 1.030835089459151)]
    )
    if region == "closed":
        labels[:, 0] = np.pi / 2 - labels[:, 0]
    x = tube_jacobian(geometries[region], labels)[0]
    samples = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.tile(labels, (2, 1)),
        region=np.full(4, int(region == "cap")),
        leg=np.repeat([0, 1], 2),
    )
    normal = samples["points"] / INNER
    sine = np.linalg.norm(normal[:, :2], axis=1)
    theta = (normal * normal[:, 2, None] - [0, 0, 1]) / sine[:, None]
    expected = -2 * theta / (INNER * OUTER * sine[:, None])
    if region == "cap":
        expected *= 1 - np.sin(samples["labels"][:, 0, None])
    with np.errstate(divide="raise", invalid="raise"):
        potential, gradient = lower_current_potential(
            geometries,
            samples,
            np.array([[0], [1], [1], [0], [0]]),
            order=order,
            radial_degree=0,
            longitude_degree=0,
        )
    assert np.isfinite(potential).all()
    np.testing.assert_allclose(gradient[..., 0], expected, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("degree", [12, 24])
def test_high_degree_cap_green_current_matches_integrated_flux(geometries, degree):
    """Use current continuity, not Green kernels, for the exact field.

    On a dipole, alpha=P_p(2t-1)/t, t=sin(angle), gives
    K_theta=-2/(a R sin(theta))*integral_t^1 P_p(2s-1) ds.
    Equal profiles on both caps balance globally; for p>0 the closed
    region has zero enclosed polar flux and therefore zero current.
    """
    angles = np.array([0.00375, 0.25, 0.8])
    labels = np.column_stack((angles, np.full(3, 0.7), np.ones(3)))
    x = tube_jacobian(geometries["cap"], labels)[0]
    samples = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.tile(labels, (2, 1)),
        region=np.ones(6, int),
        leg=np.repeat([0, 1], 3),
    )
    n = samples["points"] / INNER
    sine = np.linalg.norm(n[:, :2], axis=1)
    theta = (n * n[:, 2, None] - [0, 0, 1]) / sine[:, None]
    primitive = np.polynomial.legendre.Legendre.basis(degree).integ()
    flux = np.tile((primitive(1) - primitive(2 * np.sin(angles) - 1)) / 2, 2)
    expected = -2 * flux[:, None] / (INNER * OUTER * sine[:, None]) * theta
    size = degree + 1
    amplitudes = np.zeros((3 * size + 2, 1))
    amplitudes[[size + degree, 2 * size + degree]] = 1
    errors = []
    # Start below convergence: at degree 12, orders 24 and 40 already
    # share the ~7e-11 geometry floor, so monotonicity there is noise.
    for order in (12, 24, 40):
        _, gradient = lower_current_potential(
            geometries, samples, amplitudes, order=order, radial_degree=degree, longitude_degree=0
        )
        errors.append(np.linalg.norm(gradient[..., 0] - expected) / np.linalg.norm(expected))
    assert errors[-1] < 2e-6
    assert errors[-1] < errors[0]


def test_grazing_potential_is_a_gradient_not_an_additional_volume_current(geometries):
    """Differentiate the scalar Green integral independently of B."""
    point, h = np.array([1.21, 0.17, 0.29]), 2e-5
    points = np.vstack((point, point + h * np.eye(3), point - h * np.eye(3)))
    samples = dict(
        points=points,
        labels=np.tile([0.2, 0.14, 0.5], (len(points), 1)),
        region=np.ones(len(points), dtype=int),
    )
    values = cap_potential_array(
        geometries,
        samples,
        order=16,
        radial_degree=1,
        longitude_degree=1,
        source_weight=lambda x, xv: 0.4 + x[:, 2] / INNER,
    )
    gradient = (values[1:4, 3] - values[4:7, 3]) / (2 * h)
    np.testing.assert_allclose(gradient, values[0, :3], atol=2e-9, rtol=3e-7)
    derivative = (values[1:4, :3] - values[4:7, :3]) / (2 * h)
    np.testing.assert_allclose(derivative, derivative.transpose(1, 0, 2), atol=2e-8)


@pytest.mark.parametrize("longitude", [0.0, 1.1780972450961724])
def test_sheet_green_current_resolves_close_footprints(geometries, longitude):
    """A dipole ring has zero cap current and known belt circulation.

    The closest observations are a few picoradii from the footprint.
    This tests the original unsoftened kernel at unchanged tolerance.
    """
    offset = np.array([1e-6, 1e-3])
    tables, expected = [], []
    flux = tube_sheet_geometry(geometries["cap"])["flux"][0].real
    for region in ("cap", "closed"):
        angle = offset if region == "cap" else np.pi / 2 - offset
        labels = np.column_stack((angle, np.full(2, longitude), np.ones(2)))
        points = tube_jacobian(geometries[region], labels)[0][:, 0]
        normal = points / INNER
        sine = np.linalg.norm(normal[:, :2], axis=1)
        theta = (normal * normal[:, 2, None] - [0, 0, 1]) / sine[:, None]
        expected.append(
            np.zeros_like(points) if region == "cap" else -flux * theta / (INNER * sine[:, None])
        )
        tables.append(
            dict(
                points=points,
                labels=labels,
                region=np.full(2, int(region == "cap")),
                leg=np.zeros(2, int),
            )
        )
    samples = {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
    _, gradient = lower_current_potential(
        geometries,
        samples,
        np.array([[0], [0], [0], [1], [1]]),
        order=16,
        radial_degree=0,
        longitude_degree=0,
    )
    np.testing.assert_allclose(gradient[..., 0], np.concatenate(expected), atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("leg", [0, 1])
def test_contracted_transmission_potential_preserves_source_weight_and_sheets(geometries, leg):
    """One physical lifting has scalar and gradient representations.

    Compare with the independent magnetic-potential kernel, then
    differentiate its scalar jump. Include both cap legs and both
    sheets; a spatially varying weight must stay inside the integral.
    """
    step = 2e-4
    labels = np.array([0.37, 1.1, 1.0]) + np.vstack(
        (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    x, jac = tube_jacobian(geometries["cap"], labels)
    samples = dict(points=x[:, leg], labels=labels, region=np.ones(9, int), leg=np.full(9, leg))
    amplitudes = np.random.default_rng(23).normal(size=(24, 2))
    amplitudes[:6] = 0  # Transmission sources are cap endpoints and sheets.
    options = dict(order=24, radial_degree=1, longitude_degree=1)
    potential, gradient = lower_current_potential(
        geometries,
        samples,
        amplitudes,
        source_weight=lambda x, xv: footprint_transmission_factor(dipole, x, xv),
        **options,
    )
    reference, _ = lower_potential_array(
        dipole,
        geometries,
        {k: v[:1] for k, v in samples.items()},
        transmission_lifting=True,
        grazing_lifting=True,
        inner_trace=True,
        **options,
    )
    expected = reference[0, 3:7] @ amplitudes[6:]
    np.testing.assert_allclose(potential[0], expected[0], rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(gradient[0], expected[1:], rtol=2e-9, atol=2e-10)
    derivative = np.einsum("s,asf->af", [1, -8, 8, -1], potential[1:].reshape(2, 4, 2)) / (
        12 * step
    )
    np.testing.assert_allclose(derivative, jac[0, :2, leg] @ gradient[0], rtol=3e-7, atol=2e-9)


@pytest.mark.parametrize("observations", [1, 33])
def test_scalar_source_operator_and_contracted_fields_are_identical(geometries, observations):
    """Contraction order changes cost, not mathematics."""
    labels = np.tile([0.7, 1.2, 1.0], (observations, 1))
    points = tube_curve(geometries["closed"], labels)[0][:, 0]
    samples = dict(
        points=points,
        labels=labels,
        region=np.zeros(observations, int),
        leg=np.zeros(observations, int),
    )
    amplitudes = np.random.default_rng(19).normal(size=(24, 3))
    options = dict(order=16, radial_degree=1, longitude_degree=1)
    operator = lower_current_potential(geometries, samples, np.eye(24), **options)
    fields = lower_current_potential(geometries, samples, amplitudes, **options)
    for full, contracted in zip(operator, fields, strict=True):
        np.testing.assert_allclose(full @ amplitudes, contracted, atol=3e-10, rtol=3e-9)
        np.testing.assert_allclose(
            contracted, np.broadcast_to(contracted[:1], contracted.shape), atol=3e-12
        )


def test_scalar_source_zero_padding_changes_neither_fields_nor_tiny_modes(geometries):
    """A common larger layout is storage, not extra physical sources."""
    labels = np.array([[0.7, 1.2, 1.0]])
    samples = dict(
        points=tube_curve(geometries["closed"], labels)[0][:, 0],
        labels=labels,
        region=np.zeros(1, int),
        leg=np.zeros(1, int),
    )
    small = np.random.default_rng(28).normal(size=(24, 3))
    large = np.zeros((3 * 54 + 18, 3))
    large[:162].reshape(3, 6, 9, 3)[:, :2, :3] = small[:18].reshape(3, 2, 3, 3)
    large[162:].reshape(2, 9, 3)[:, :3] = small[18:].reshape(2, 3, 3)
    reference = lower_current_potential(
        geometries, samples, small, order=16, radial_degree=1, longitude_degree=1
    )
    padded = lower_current_potential(
        geometries, samples, large, order=16, radial_degree=5, longitude_degree=4
    )
    for a, b in zip(padded, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=3e-10, rtol=3e-9)
    # A genuinely present high mode must survive at any amplitude.
    high = np.zeros((len(large), 1))
    high[53] = 1.0
    unit = lower_current_potential(
        geometries, samples, high, order=16, radial_degree=5, longitude_degree=4
    )
    tiny = lower_current_potential(
        geometries, samples, 1e-20 * high, order=16, radial_degree=5, longitude_degree=4
    )
    for a, b in zip(tiny, unit, strict=True):
        assert np.linalg.norm(b) > 1e-10
        np.testing.assert_allclose(a / 1e-20, b, atol=1e-12, rtol=2e-12)


@pytest.mark.parametrize("leg", [0, 1])
def test_inner_grazing_potential_jump_differentiates_to_its_load(geometries, leg):
    """Resolve the scalar log kernel on the correct observation leg."""
    step = 1e-4
    labels = np.array([0.37, 1.1, 1.0]) + np.vstack(
        (np.zeros(3), step * np.eye(3)[:2], -step * np.eye(3)[:2])
    )
    x, jac = tube_jacobian(geometries["cap"], labels)
    samples = dict(points=x[:, leg], labels=labels, region=np.ones(5, int), leg=np.full(5, leg))
    for order in (16, 24):
        values = cap_potential_array(
            geometries,
            samples,
            order=order,
            radial_degree=1,
            longitude_degree=1,
            source_weight=lambda x, xv: 0.4 + x[:, 2] / INNER,
            inner_trace=True,
        )
        derivative = (values[1:3, 3] - values[3:5, 3]) / (2 * step)
        expected = jac[0, :2, leg] @ values[0, 4:7]
        np.testing.assert_allclose(derivative, expected, atol=2e-8, rtol=2e-7)


def test_current_potential_requires_one_sided_traces_at_interfaces(geometries):
    """A discontinuous current needs a one-sided trace."""
    samples = dict(points=np.array([[INNER, 0, 0]]), labels=np.array([[0, 0, 1]]))
    with pytest.raises(ValueError, match="off chart interfaces"):
        lower_current_potential(
            geometries, samples, np.zeros((5, 1)), order=16, radial_degree=0, longitude_degree=0
        )


def test_high_longitude_current_requires_resolved_source_quadrature(geometries, record_property):
    """Keep an m=20 FAC mode; refine its integral, not its amplitude."""
    step = 2e-4
    labels = np.array([1.3, 2.4, 1.0]) + np.vstack(
        (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    x, jac = tube_jacobian(geometries["closed"], labels)
    samples = dict(
        points=x[:, 0],
        labels=labels,
        region=np.zeros(len(labels), int),
        leg=np.zeros(len(labels), int),
    )
    options = dict(radial_degree=5, longitude_degree=20)
    width = 6 * 41
    amplitudes = np.zeros((3 * width + 82, 1))
    amplitudes[width - 1] = 1.0
    references = []
    for order in (48, 64):
        current = endpoint_sheet_current(
            geometries["closed"]["boundaries"][INNER],
            x[0, 0],
            angle=1.3,
            longitude=2.4,
            order=order,
            cap_profile="grazing",
            **options,
        ).sum(axis=1)[:, -1]
        references.append(jac[0, :2, 0] @ current)
    np.testing.assert_allclose(references[0], references[1], atol=2e-10, rtol=2e-8)
    errors = []
    # Start genuinely underresolved. Order 16 can already be within
    # differentiation roundoff; demanding a hundredfold improvement
    # from that error floor tests cancellation, not convergence.
    for order in (8, 16, 24, 32, 40):
        potential, _ = lower_current_potential(
            geometries, samples, amplitudes, order=order, **options
        )
        derivative = np.einsum("s,as->a", [1, -8, 8, -1], potential[1:, 0].reshape(2, 4)) / (
            12 * step
        )
        errors.append(np.linalg.norm(derivative - references[-1]) / np.linalg.norm(references[-1]))
    record_property("high_longitude_scalar_current_errors", json.dumps(errors))
    assert errors[-1] < 2e-8
    assert errors[-1] < errors[0] / 100


def test_grazing_lifting_removes_the_singular_curl_with_moderate_quadrature(geometries):
    """Independent surface identity, including the zero-mean inverse.

    With etaP=1, etaH=0.6 and beta=etaH*b_r, rotate the CF inverse
    of beta*j_r. Then curl(E)=mean(beta*j_r)-K_theta*d_theta(beta)/a,
    instead of the unlifted 1/sqrt(distance) divergence. The mean is
    necessary because the sphere Green function omits its monopole.
    """
    hall = 0.6

    def beta(x, xv):
        b = dipole(x)[0]
        b /= np.linalg.norm(b, axis=-1)[:, None]
        return hall * np.einsum("pc,pc->p", b, x / INNER)

    z, w = roots_legendre(64)
    t = (z + 1) / 2
    mu = np.sqrt(1 - INNER / OUTER + INNER / OUTER * t**2)
    mean = (2 * hall * mu / np.sqrt(1 + 3 * mu**2)) @ w / (INNER**2 * OUTER)
    unlifted, lifted = [], []
    for angle in (0.2, 0.1, 0.05):
        h = 0.0002
        labels = np.column_stack((angle + np.arange(-2, 3) * h, np.full(5, 1.1), np.ones(5)))
        x = tube_curve(geometries["cap"], labels)[0][:, 0]
        normal = x / INNER
        theta = np.arccos(normal[:, 2])
        b = dipole(x)[0]
        b /= np.linalg.norm(b, axis=-1)[:, None]
        K = np.cross(normal, dipole_grazing_fields(x)[..., 0])
        phi = np.array([-np.sin(1.1), np.cos(1.1), 0])
        samples = dict(
            points=x, labels=labels, region=np.ones(5, dtype=int), leg=np.zeros(5, dtype=int)
        )
        errors = []
        d_beta = -2 * hall * np.sin(theta[2]) / (1 + 3 * np.cos(theta[2]) ** 2) ** 1.5
        expected = mean - (K[2] @ np.cross(phi, normal[2])) * d_beta / INNER
        for order in (16, 24):
            potential = cap_potential_array(
                geometries,
                samples,
                order=order,
                radial_degree=0,
                longitude_degree=0,
                source_weight=beta,
                inner_trace=True,
            )
            addition = np.cross(normal, potential[:, 4:7].sum(axis=-1))
            curls = []
            for current in (K, K + addition):
                E = (
                    current
                    - b * np.einsum("pc,pc->p", b, current)[:, None]
                    + hall * np.cross(current, b)
                )
                f = np.sin(theta) * (E @ phi)
                derivative = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
                theta_derivative = (theta[0] - 8 * theta[1] + 8 * theta[3] - theta[4]) / (12 * h)
                curls.append(derivative / (INNER * np.sin(theta[2]) * theta_derivative))
            errors.append(abs(curls[1] - expected))
        assert errors[-1] < 5e-8
        assert errors[0] < 7e-6
        unlifted.append(abs(curls[0]))
        lifted.append(abs(curls[1]))
    assert unlifted[-1] > 4 * unlifted[0]
    assert lifted[-1] < lifted[0]


def dipole_labels(point, region):
    """Invert the exact dipole chart without its interpolant."""
    r = np.linalg.norm(point)
    u = r**3 / sum(point[:2] ** 2)
    v = np.arctan2(point[1], point[0])
    if region == "closed":
        u = min(u, OUTER)
        angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
        fraction = np.sqrt((u - r) / (u - INNER))
    else:
        u = max(u, OUTER)
        angle = np.arccos(np.sqrt(OUTER / u))
        fraction = (np.sqrt(u - r) - np.sqrt(u - OUTER)) / (
            np.sqrt(u - INNER) - np.sqrt(u - OUTER)
        )
    return np.array([angle, v, fraction])


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_radius_parameter_has_exact_endpoints_and_consistent_derivative(region):
    """Keep analytic radii and actual traced field directions."""
    angles = np.array([0, 0.03, 0.51, 1.4, np.pi / 2])
    start, _ = tube_radius(region, angles, 0)
    end, _ = tube_radius(region, angles, 1)
    np.testing.assert_array_equal(end, np.full_like(angles, INNER))
    expected = endpoint_coordinates(region, angles)[0] if region == "closed" else OUTER
    np.testing.assert_allclose(start, expected, atol=0)
    r, derivative = tube_radius(region, angles, 0.41)
    h = 1e-4
    forward = tube_radius(region, angles, 0.41 + h)[0]
    backward = tube_radius(region, angles, 0.41 - h)[0]
    np.testing.assert_allclose((forward - backward) / (2 * h), derivative, atol=2e-12)
    assert np.all((INNER <= r) & (r <= OUTER))


def test_turning_point_derivatives_retain_sub_roundoff_radial_scales():
    """Small derivatives survive even when radii round to the boundary.

    Closed curves have r_f=-2*(R-a)*sin(angle)^2*f. At the upper
    cap endpoint, r_f/angle tends to -2*sqrt(R*(R-a)). These limits
    follow from the affine sqrt(u-r) coordinate, not finite differences
    of radii that have already become numerically indistinguishable.
    """
    angle = np.array([1e-16, 1e-14, 1e-12])
    closed = tube_radius("closed", angle, 0.4)[1]
    cap = tube_radius("cap", angle, 0.0)[1]
    np.testing.assert_allclose(closed / angle**2, -0.8 * (OUTER - INNER), rtol=3e-15, atol=0)
    np.testing.assert_allclose(
        cap / angle, -2 * np.sqrt(OUTER * (OUTER - INNER)), rtol=5e-12, atol=0
    )


@pytest.mark.parametrize("labels", [[0, 1.3, 0], [0.31, 1.3, 0.71], [np.pi / 2, 1.3, 1]])
def test_duffy_volume_rule_preserves_the_complete_source_measure(labels):
    """Include every part of the source volume without self-excision."""
    q, w = tube_volume_rule(labels, order=6)
    np.testing.assert_allclose(w.sum(), np.pi**2, atol=3e-14)
    np.testing.assert_allclose(w @ q, np.pi**2 * np.array([np.pi / 4, 1.3, 0.5]), atol=3e-14)
    assert np.all(w > 0)
    assert np.all(np.linalg.norm(q - labels, axis=-1) > 0)


def test_geometry_is_one_field_line_chart_including_endpoints_and_separator(geometries):
    """Check alignment with B0 and the shared endpoints."""
    labels = np.array([[0.013, 0.13, 0.19], [0.51, 1.39, 0.53], [1.49, 4.71, 0.91]])
    for region, g in geometries.items():
        x, tangent = tube_curve(g, labels)
        b = dipole(x)[0]
        alignment = np.linalg.norm(np.cross(tangent, b), axis=-1) / (
            np.linalg.norm(tangent, axis=-1) * np.linalg.norm(b, axis=-1)
        )
        assert alignment.max() < 2e-8
        u = endpoint_coordinates(region, labels[:, 0])[0]
        r = np.linalg.norm(x, axis=-1)
        np.testing.assert_allclose(
            r**3 / np.sum(x[..., :2] ** 2, axis=-1) / u[:, None], 1, rtol=3e-8
        )
        for radius, boundary in g["boundaries"].items():
            end_labels = labels.copy()
            end_labels[:, 2] = int(radius == INNER)
            expected, _ = endpoint_sources(
                boundary,
                labels[:, 0],
                labels[:, 1],
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
            )
            np.testing.assert_allclose(tube_curve(g, end_labels)[0], expected, atol=2e-15)
    closed, cap = labels.copy(), labels.copy()
    closed[:, 0], cap[:, 0] = np.pi / 2, 0
    for a, b in zip(
        tube_curve(geometries["closed"], closed), tube_curve(geometries["cap"], cap), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=3e-12)


def test_tensor_contractions_preserve_the_same_geometry_and_derivative(geometries):
    """Optimization changes contraction order, not the interpolation."""
    coordinates = ([0.03, 0.4, 1.2], [0.2, 3.1], [0.05, 0.3, 0.9, 1.0])
    labels = np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1)
    for g in geometries.values():
        direct = tube_curve(g, labels.reshape(-1, 3))
        tensor = tube_curve_grid(g, *coordinates)
        for a, b in zip(direct, tensor, strict=True):
            np.testing.assert_allclose(a, b.reshape(a.shape), atol=3e-15)


@pytest.mark.parametrize("labels", [[0.35, 0.41, 0.6], [0.45, 1.17, 1], [0.3, 2.13, 0]])
def test_singular_volume_field_converges_to_two_independent_ampere_primitives(geometries, labels):
    """Check full fields at both spheres and inside."""
    g = geometries["cap"]
    point = tube_curve(g, np.array([labels]))[0][0, 0]
    reference = dipole_grazing_fields(point)
    errors = []
    for order in (8, 16, 24):
        b = (
            tube_current_field(
                g,
                point,
                labels,
                order=order,
                radial_degree=1,
                longitude_degree=0,
                cap_profile="grazing",
            )
            .reshape(3, 2, 2)
            .sum(axis=1)
        )
        errors.append(np.linalg.norm(b - reference) / np.linalg.norm(reference))
    assert errors[-1] < 2e-6
    assert errors[-1] < errors[0] / 100


def test_cap_current_field_is_not_artificially_removed_from_closed_region(geometries):
    """The magnetic field extends beyond the current's own support."""
    point = np.array([1.2, 0.1, 0.3])
    assert np.linalg.norm(point) ** 3 / sum(point[:2] ** 2) < OUTER
    labels = dipole_labels(point, "cap")
    actual = (
        tube_current_field(
            geometries["cap"],
            point,
            labels,
            order=24,
            radial_degree=1,
            longitude_degree=0,
            cap_profile="grazing",
        )
        .reshape(3, 2, 2)
        .sum(axis=1)
    )
    np.testing.assert_allclose(actual, dipole_grazing_fields(point), atol=2e-8, rtol=2e-7)


def test_closed_and_bounded_cap_currents_recover_the_whole_dipole_current(geometries):
    """Reassemble the field of alpha=1 from disjoint regions."""
    point = np.array([1.0, 0.2, 0.7])
    actual = sum(
        tube_current_field(
            g,
            point,
            dipole_labels(point, region),
            order=24,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="bounded",
        ).sum(axis=-1)
        for region, g in geometries.items()
    )
    expected = np.cross([0, 0, 1], point) / np.linalg.norm(point) ** 3
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=2e-6)


def test_singular_current_is_recovered_by_independent_magnetic_differentiation(geometries):
    """Check Ampere and divergence, not just convergence of B values."""
    point, step = np.array([1.0, 0.2, 0.7]), 0.004
    psi = sum(point[:2] ** 2) / np.linalg.norm(point) ** 3
    t = np.sqrt(1 - OUTER * psi)
    expected = dipole(point)[0][:, None] * np.array([1, 2 * t - 1]) / t
    errors = []
    for order in (16, 24):
        derivative = []
        for axis in np.eye(3):
            values = []
            for k in (-2, -1, 1, 2):
                x = point + k * step * axis
                b = tube_current_field(
                    geometries["cap"],
                    x,
                    dipole_labels(x, "cap"),
                    order=order,
                    radial_degree=1,
                    longitude_degree=0,
                    cap_profile="grazing",
                )
                values.append(b.reshape(3, 2, 2).sum(axis=1))
            mm, m, p, pp = values
            derivative.append((mm - 8 * m + 8 * p - pp) / (12 * step))
        dx, dy, dz = derivative
        curl = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
        divergence = dx[0] + dy[1] + dz[2]
        errors.append(np.linalg.norm(curl - expected) / np.linalg.norm(expected))
        assert np.linalg.norm(divergence) / np.linalg.norm(expected) < 1e-8
    assert errors[-1] < 2e-6
    assert errors[-1] < errors[0] / 100


def test_local_quadrature_resolves_the_upper_grazing_ridge(geometries, record_property):
    """Resolve the actual source kernel without modifying alpha or B."""
    labels = np.array([0.03, 2.13, 0])
    geometry = geometries["cap"]
    point = tube_curve(geometry, labels[None])[0][0, 0]
    value, diagnostic = adaptive_tube_current_field(
        geometry,
        point,
        labels,
        radial_degree=1,
        longitude_degree=0,
        cap_profile="grazing",
        rtol=1e-2,
        atol=1e-4,
        endpoint_order=64,
    )
    value = value.reshape(3, 2, 2).sum(axis=1)
    expected = dipole_grazing_fields(point)
    error = np.linalg.norm(value - expected) / np.linalg.norm(expected)
    record_property("grazing_dipole_field_relative_error", float(error))
    record_property("quadrature_diagnostic", json.dumps(diagnostic))
    assert error < 1e-4


@pytest.mark.parametrize(
    "labels", [[0.03, 2.13, 0], [0.3, 2.13, 0], [0.35, 0.41, 0.6], [0.45, 1.17, 1]]
)
@pytest.mark.parametrize("longitude_order", [None, 48])
def test_curve_integral_resolves_grazing_field_without_volume_adaptation(
    geometries, labels, longitude_order
):
    """Exact Ampere primitive at both boundaries and in the gap."""
    geometry = geometries["cap"]
    point = tube_curve(geometry, np.array([labels]))[0][0, 0]
    reference = dipole_grazing_fields(point)
    errors = []
    for order in (8, 16, 32):
        value = (
            curve_current_field(
                geometry,
                point,
                labels,
                order=order,
                segments=128,
                radial_degree=1,
                longitude_degree=0,
                cap_profile="grazing",
                longitude_order=longitude_order,
            )
            .reshape(3, 2, 2)
            .sum(axis=1)
        )
        errors.append(np.linalg.norm(value - reference) / np.linalg.norm(reference))
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 100


def test_curve_integral_segment_refinement_keeps_independent_half_currents(geometries):
    """Check independent legs, not only their cancelling sum."""
    geometry = geometries["cap"]
    labels = np.array([0.03, 2.13, 0])
    point = tube_curve(geometry, labels[None])[0][0, 0]
    fields = [
        curve_current_field(
            geometry,
            point,
            labels,
            order=32,
            segments=segments,
            radial_degree=1,
            longitude_degree=1,
            cap_profile="grazing",
        )
        for segments in (32, 64, 128, 256)
    ]
    changes = [np.linalg.norm(a - b) for a, b in zip(fields[:-1], fields[1:], strict=True)]
    assert changes[-1] < changes[0] / 10
    assert changes[-1] / np.linalg.norm(fields[-1]) < 3e-6


def test_curve_integral_recovers_volume_current_by_magnetic_differentiation(geometries):
    """Polygonal integration must recover the curved physical FAC."""
    point, h = np.array([1.0, 0.2, 0.7]), 0.004
    psi = sum(point[:2] ** 2) / np.linalg.norm(point) ** 3
    t = np.sqrt(1 - OUTER * psi)
    expected = dipole(point)[0][:, None] * np.array([1, 2 * t - 1]) / t
    errors = []
    for order in (16, 32):
        derivative = []
        for axis in np.eye(3):
            values = [
                curve_current_field(
                    geometries["cap"],
                    x,
                    dipole_labels(x, "cap"),
                    order=order,
                    segments=128,
                    radial_degree=1,
                    longitude_degree=0,
                    cap_profile="grazing",
                )
                .reshape(3, 2, 2)
                .sum(axis=1)
                for x in (point + k * h * axis for k in (-2, -1, 1, 2))
            ]
            mm, m, p, pp = values
            derivative.append((mm - 8 * m + 8 * p - pp) / (12 * h))
        dx, dy, dz = derivative
        curl = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
        errors.append(np.linalg.norm(curl - expected) / np.linalg.norm(expected))
        assert np.linalg.norm(dx[0] + dy[1] + dz[2]) / np.linalg.norm(expected) < 3e-6
    assert errors[-1] < 3e-6
    assert errors[-1] < errors[0] / 5


def test_igrf_nonuniform_grazing_current_and_divergence_converge(record_property):
    """Differentiate B in the traced chart, then transform to Cartesian.

    Both cap legs share the six profile amplitudes in this control, so
    net current cancels exactly without an artificial return at origin.
    Radial and longitudinal profiles vary; j=alpha*B0 is evaluated from
    the independent IGRF, not from the reconstruction's derivatives.
    """
    with backend_context("numpy"):
        field = igrf_snapshot()
        g = prepare_tube_geometry(field, "cap", degree=20, along_degree=16, longitudes=40)
        longitude = np.arange(32) * 2 * np.pi / 32
        for angle, coordinate in ((0.0, 0), (np.pi / 2, 1)):
            endpoint = np.column_stack(
                (np.full_like(longitude, angle), longitude, np.ones_like(longitude))
            )
            _, jacobian = tube_jacobian(g, endpoint)
            np.testing.assert_allclose(jacobian[:, coordinate], 0, atol=3e-12)
        labels, step = np.array([0.35, 0.41, 0.6]), 0.002
        point = tube_curve(g, labels[None])[0][0, 0]
        u = endpoint_coordinates("cap", labels[:1])[0]
        alpha = source_profile("cap", u, labels[1:2], 1, 1, cap_profile="grazing")[0]
        expected = field(point)[0][:, None] * alpha
        errors = []
        for order in (16, 24, 32):
            dx, db = [], []
            for axis in np.eye(3):
                positions, magnetic = [], []
                for k in (-2, -1, 1, 2):
                    q = labels + k * step * axis
                    x = tube_curve(g, q[None])[0][0, 0]
                    b = tube_current_field(
                        g,
                        x,
                        q,
                        order=order,
                        radial_degree=1,
                        longitude_degree=1,
                        cap_profile="grazing",
                    )
                    positions.append(x)
                    magnetic.append(b.reshape(3, 2, 6).sum(axis=1))
                stencil = np.array([1, -8, 8, -1]) / (12 * step)
                dx.append(np.einsum("k,kc->c", stencil, positions))
                db.append(np.einsum("k,kcm->cm", stencil, magnetic))
            inverse = np.linalg.inv(np.stack(dx, axis=-1))
            derivative = np.einsum("ckm,kd->cdm", np.stack(db, axis=1), inverse)
            curl = np.stack(
                (
                    derivative[2, 1] - derivative[1, 2],
                    derivative[0, 2] - derivative[2, 0],
                    derivative[1, 0] - derivative[0, 1],
                )
            )
            divergence = np.einsum("ccm->m", derivative)
            errors.append(
                [
                    float(np.linalg.norm(curl - expected) / np.linalg.norm(expected)),
                    float(np.linalg.norm(divergence) / np.linalg.norm(expected)),
                ]
            )
    record_property("igrf_ampere_divergence_refinement_errors", json.dumps(errors))
    assert errors[-1][0] < 2e-5
    assert errors[-1][0] < errors[0][0] / 20
    assert errors[-1][1] < 2e-5
