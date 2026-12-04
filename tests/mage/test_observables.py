"""Independent finite-area measurements of saved native histories."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from scipy.special import roots_legendre
from scripts.tools.check_lifted_surface_modes import fourier_curl_moments, fourier_jump_moments
from scripts.tools.check_mage_observables import closed_indices, latitude_moments, longitude_rms
from scripts.tools.check_normal_trace import footprint_test_grid

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


@pytest.mark.parametrize("order", [1, 2, 6])
@pytest.mark.parametrize("phase", [0, 1])
def test_fourier_weak_curl_recovers_rotated_gradients_and_annihilates_gradients(order, phase):
    """Compare both real phases with the exact harmonic eigenvalue."""
    basis = SHBasis(16, order)
    mu, weights = roots_legendre(40)
    theta = np.arccos(mu)
    all_P = basis.legendre(theta)
    keep = np.asarray(basis.index_pairs)[:, 1] == order
    P, dP = all_P[:, keep], basis.legendre_derivative(theta, all_P)[:, keep]
    degrees = np.arange(order, 17)
    amplitude = np.arange(1.0, 7).reshape(2, 3)
    radius = 6.5e6
    for degree in (order, order + 1, 12):
        column = degree - order
        gradient = np.zeros((2, len(theta), 2, 2, 3))
        gradient[0, :, phase] = dP[:, column, None, None] * amplitude
        gradient[1, :, 1 - phase] = (
            (1 if phase else -1)
            * order
            * P[:, column, None, None]
            / np.sin(theta)[:, None, None]
            * amplitude
        )
        for electric, rotated in (
            (gradient, False),
            (np.stack((-gradient[1], gradient[0])), True),
        ):
            actual = (
                fourier_curl_moments(
                    P, dP, np.sin(theta), weights, electric, order=order, radius=radius
                )
                * ((2 * degrees + 1) / 4)[:, None, None, None]
            )
            expected = np.zeros_like(actual)
            if rotated:
                expected[column, phase] = -degree * (degree + 1) / radius * amplitude
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-15)


def test_fourier_weak_curl_detects_interface_sources_with_zero_off_interface_curl():
    """A piecewise field's two line sources must not disappear."""
    order, radius = 6, 2.0
    basis = SHBasis(16, order)
    nodes, weights = roots_legendre(48)
    low, high = -0.3, 0.6
    mu = (low + high) / 2 + (high - low) / 2 * nodes
    weights *= (high - low) / 2
    theta = np.arccos(mu)
    all_P = basis.legendre(theta)
    keep = np.asarray(basis.index_pairs)[:, 1] == order
    P, dP = all_P[:, keep], basis.legendre_derivative(theta, all_P)[:, keep]
    E = np.zeros((2, len(theta), 2))
    # E_phi=cos(m*phi)/sin(theta) only between the two latitudes.
    # Its classical radial curl is zero away from those latitudes.
    E[1, :, 0] = 1 / np.sin(theta)
    actual = fourier_curl_moments(P, dP, np.sin(theta), weights, E, order=order, radius=radius)
    endpoint = basis.legendre(np.arccos([low, high]))[:, keep]
    expected = np.stack(((endpoint[1] - endpoint[0]) / radius, np.zeros(P.shape[1])), axis=1)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    assert np.linalg.norm(actual) > 0.1

    # Compare explicit one-sided jumps with the independently integrated
    # weak curl. Both phases and trailing experiment axes are retained.
    amplitude = np.arange(1.0, 7).reshape(2, 3)
    endpoint_theta = np.arccos([low, high])
    jump = np.array([-1, 1])[:, None, None, None] / np.sin(endpoint_theta)[:, None, None, None]
    jump = jump * np.array([1, -2])[None, :, None, None] * amplitude
    line = fourier_jump_moments(endpoint, np.sin(endpoint_theta), jump, radius=radius)
    expected = actual[:, :1, None, None] * np.array([1, -2])[None, :, None, None] * amplitude
    np.testing.assert_allclose(line.sum(axis=0), expected, rtol=2e-12, atol=2e-13)
    assert line.shape == (2, P.shape[1], 2, 2, 3)


def test_component_moments_retain_phases_units_and_batch_axes():
    """Exact Fourier moments fix normalization and the RMS scale."""
    a, R, width = 1, 2, 5
    theta_c = np.rad2deg(np.arcsin(np.sqrt(a / R)))
    extra = [60, 90, 120]
    centres = np.r_[theta_c, 180 - theta_c, extra]
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=12,
        quadrature_order=12,
        band_half_width_degrees=width,
        extra_colatitudes=extra,
    )
    amplitude = np.arange(1.0, 7).reshape(2, 3)

    def fields(points):
        phi = np.deg2rad(points.phi)
        return (
            np.array([2 + 3 * np.cos(2 * phi), -1 + 4 * np.sin(3 * phi)])[:, :, None, None]
            * amplitude
        )

    actual, phases = latitude_moments(grid, centres, width, 12, fields, batch_size=93)
    expected = np.zeros_like(actual)
    expected[0, :, phases == 0] = 2 * amplitude
    expected[1, :, phases == 0] = -amplitude
    expected[0, :, phases == 2] = 3 * np.pi / 4 * amplitude
    expected[1, :, phases == -3] = np.pi * amplitude
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-14)
    rms = longitude_rms(actual, phases)
    reference = np.sqrt([2**2 + 3**2 / 2, (-1) ** 2 + 4**2 / 2])[:, None, None, None] * amplitude
    np.testing.assert_allclose(rms, np.broadcast_to(reference, rms.shape), rtol=3e-14, atol=3e-14)
    single, _ = latitude_moments(grid, centres, width, 12, fields, batch_size=grid.size)
    np.testing.assert_allclose(actual, single, rtol=3e-14, atol=3e-14)


def test_closed_injection_retains_caps_and_nonpotential_coordinates():
    """Only the high closed modes are removed in each real phase."""
    phases = np.array([0, 1, -1])
    D, degree, C = 4, 2, 3
    widths = D + 1 + 2 * (C + 1) + np.array([1, 2, 2])
    nu = widths.sum()
    indices = closed_indices(D, degree, C, phases, nu + 7)
    expected = []
    start = 0
    for phase, width in zip(phases, widths, strict=True):
        count = 1 if phase == 0 else 2
        expected.extend(range(start, start + count + degree + 1))
        expected.extend(range(start + count + D + 1, start + width))
        start += width
    expected.extend(range(nu, nu + 7))
    np.testing.assert_array_equal(indices, expected)


def test_two_meridians_preserve_nonaxisymmetric_component_moments():
    """Compare exact longitude integration with periodic quadrature."""
    m, a, R, width = 6, 1, 2, 2
    centres = [45, 135, 90]

    def fields(points):
        theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
        C = np.stack((np.sin(theta) ** 2, np.cos(theta), 1 + np.sin(theta)))
        S = np.stack((np.cos(theta), 1 + np.sin(theta), -np.sin(theta)))
        return (C * np.cos(m * phi) + S * np.sin(m * phi))[..., None] * np.array([1, 2, -3])

    def folded(points):
        return (
            np.stack([fields(SphericalGrid(theta=points.theta, phi=p)) for p in (0, 90 / m)], 2)
            * np.pi
            / 4
        )

    options = dict(
        inner_radius=a,
        outer_radius=R,
        quadrature_order=16,
        band_half_width_degrees=width,
        extra_colatitudes=[90],
    )
    direct, phases = latitude_moments(
        footprint_test_grid(longitude_order=12, **options), centres, width, 12, fields
    )
    actual, _ = latitude_moments(
        footprint_test_grid(longitude_order=0, **options), centres, width, 0, folded
    )
    selected = [np.flatnonzero(phases == p)[0] for p in (m, -m)]
    np.testing.assert_allclose(actual[:, :, 0], direct[:, :, selected], rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("centres", [["nan"], ["0"], ["179"], ["90", "90"]])
def test_selected_bands_cannot_be_silently_dropped(centres, monkeypatch):
    """Reject invalid window supports before loading histories."""
    from scripts.tools.check_mage_observables import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "check_mage_observables",
            "unused.json",
            "--frozen-scales",
            "unused-pilot.json",
            "--centres",
            *centres,
            "--output",
            "unused-output.json",
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
