"""Exact scalar tests across joined charts, without fitted fields."""

import numpy as np
import pytest
from scripts.tools.check_coupled_boundary_rows import (
    potential_test_coefficients,
    potential_test_shape,
)
from scripts.tools.observe_coupled_fields import CHARTS, UPPER_CHARTS, splines
from scripts.tools.observe_crossing_test_work import OUTER, crossing_test

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("charts", [CHARTS, UPPER_CHARTS])
@pytest.mark.parametrize("family", ["interior", "joined"])
def test_potential_tests_match_analytic_values_gradients_and_join_traces(charts, family):
    """Check chartwise values, derivatives and joined traces."""
    intervals, m, degree = 4, 3, 7
    coefficients, free, value_error, derivative_error = potential_test_coefficients(
        (intervals, m, degree), charts, family=family
    )
    basis = splines(intervals, degree)
    count = len(basis.c)
    q = np.linspace(0, 1, 63)
    phi = np.array([-0.4, 0.0, 0.7, 3.2])
    phases = np.column_stack((np.ones_like(phi), np.cos(phi), np.sin(phi)))
    phase_derivatives = np.column_stack((np.zeros_like(phi), -np.sin(phi), np.cos(phi)))
    for patch in range(len(charts)):
        nodes = patch * (count - 1) + np.arange(count)
        reverse = patch < len(charts) // 2
        if reverse:
            nodes = nodes[::-1]
        amplitudes = coefficients[nodes]
        # Evaluate the saved 1/cos/sin coefficients directly. Neither
        # expected values nor gradients use the helper under test.
        longitude = np.column_stack(
            (
                np.ones_like(phi),
                np.cos(phi[:, None] * np.arange(1, m + 1)),
                np.sin(phi[:, None] * np.arange(1, m + 1)),
            )
        )
        derivative = np.column_stack(
            (
                np.zeros_like(phi),
                -np.arange(1, m + 1) * np.sin(phi[:, None] * np.arange(1, m + 1)),
                np.arange(1, m + 1) * np.cos(phi[:, None] * np.arange(1, m + 1)),
            )
        )
        modal = (basis(q) @ amplitudes.reshape(count, -1)).reshape(len(q), 2 * m + 1, -1)
        modal_q = (basis(q, nu=1) @ amplitudes.reshape(count, -1)).reshape(modal.shape)
        values = np.einsum("qnf,ln->qlf", modal, longitude)
        gradient_q = np.einsum("qnf,ln->qlf", modal_q, longitude)
        gradient_phi = np.einsum("qnf,ln->qlf", modal, derivative)
        if family == "interior":
            f = 64 * q**3 * (1 - q) ** 3
            df = 192 * q**2 * (1 - q) ** 2 * (1 - 2 * q)
            first = 3 * patch
        else:
            s = (patch + (1 - q if reverse else q)) / len(charts)
            f = 16 * s**2 * (1 - s) ** 2
            df = 32 * s * (1 - s) * (1 - 2 * s) * (-1 if reverse else 1) / len(charts)
            first = 0
        expected = np.zeros_like(values)
        expected_q, expected_phi = expected.copy(), expected.copy()
        expected[..., first : first + 3] = f[:, None, None] * phases[None]
        expected_q[..., first : first + 3] = df[:, None, None] * phases[None]
        expected_phi[..., first : first + 3] = f[:, None, None] * phase_derivatives[None]
        np.testing.assert_allclose(values, expected, atol=3e-14)
        np.testing.assert_allclose(gradient_q, expected_q, atol=3e-13)
        np.testing.assert_allclose(gradient_phi, expected_phi, atol=3e-14)
    assert value_error < 2e-14
    assert derivative_error < 3e-13
    fixed = np.setdiff1d(np.arange(np.prod(coefficients.shape[:2])), free)
    np.testing.assert_array_equal(coefficients.reshape(-1, coefficients.shape[-1])[fixed], 0)
    joins = np.arange(1, len(charts)) * (count - 1)
    if family == "joined":
        assert np.min(coefficients[joins, 0, 0]) > 0.5
    else:
        np.testing.assert_array_equal(coefficients[joins], 0)


@pytest.mark.parametrize("rule", [(4, 0, 7), (4, 3, 3)])
@pytest.mark.parametrize("family", ["interior", "joined"])
def test_potential_test_requires_an_exactly_representable_trial(rule, family):
    """Do not refit a test into an insufficient physical trial."""
    with pytest.raises(ValueError, match="must contain"):
        potential_test_coefficients(rule, CHARTS, family=family)


@pytest.mark.parametrize("charts", [CHARTS, UPPER_CHARTS])
@pytest.mark.parametrize("family", ["interior", "joined"])
def test_polynomial_insertion_on_the_actual_clustered_resolution(charts, family):
    """The fine chart knots retain analytic values and derivatives."""
    _, _, value_error, derivative_error = potential_test_coefficients(
        (192, 3, 7), charts, family=family
    )
    assert value_error < 2e-13
    assert derivative_error < 2e-11


def test_potential_test_rejects_unknown_family():
    """Unsupported test shapes must not silently select a family."""
    with pytest.raises(ValueError, match="Choose"):
        potential_test_shape(np.linspace(0, 1, 7), 0, len(CHARTS), family="missing")


@pytest.mark.parametrize("leg", [0, 1])
def test_crossing_weight_preserves_physical_aperture_and_chart_interfaces(leg):
    """Check the localized test against a real-space box convolution."""
    center, half_width, modes, m = 0.7, np.pi / 48, 12, 16
    params = dict(
        leg=leg, longitude=center, edges=[OUTER - 0.0125, OUTER + 0.0125], half_width=half_width
    )
    coarse = crossing_test((24, m, 7), (24, modes), **params)
    fine = crossing_test((96, m, 7), (24, modes), **params)
    mvec = np.arange(1, m + 1)
    v = np.linspace(-np.pi, np.pi, 97, endpoint=False)
    F = np.column_stack((np.ones_like(v), np.cos(v[:, None] * mvec), np.sin(v[:, None] * mvec)))
    z, w = np.polynomial.legendre.leggauss(32)
    # The Fejér kernel is a squared wave sum with unit integral.
    angle = v[:, None] - (center + half_width * z)
    K = abs(np.exp(1j * angle[:, :, None] * np.arange(modes + 1)).sum(-1)) ** 2 / (modes + 1)
    window = half_width / (2 * np.pi) * (K @ w)
    np.testing.assert_allclose(2 * np.pi * window.mean(), 2 * half_width, atol=2e-15)
    q = np.linspace(0, 1, 61)
    for i, (region, endpoint) in enumerate(CHARTS):
        values = []
        for intervals, coeff in ((24, coarse), (96, fine)):
            B = splines(intervals, 7)
            idx = i * (len(B.c) - 1) + np.arange(len(B.c))
            if i < len(CHARTS) // 2:
                idx = idx[::-1]
            values.append((B(q) @ coeff[idx] @ F.T, B(q, nu=1) @ coeff[idx] @ F.T))
        np.testing.assert_allclose(values[1], values[0], atol=2e-12, rtol=2e-12)
        field = values[1][0]
        if endpoint == leg:
            np.testing.assert_allclose(field[-1 if region == "closed" else 0], window, atol=3e-15)
        else:
            np.testing.assert_array_equal(field, 0)
        assert field.min() > -3e-15 and field.max() < 1
