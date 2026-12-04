"""Independent diagnostic identities, not full-model acceptance."""

import runpy
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

audit = runpy.run_path(str(Path(__file__).with_name("audit.py")))


def sphere(labels, legs):
    """Analytic hemisphere charts with their exact tangent vectors."""
    a, v = labels[:, :2].T
    sign = 1 - 2 * legs
    n = np.column_stack((np.cos(a) * np.cos(v), np.cos(a) * np.sin(v), sign * np.sin(a)))
    ja = np.column_stack((-np.sin(a) * np.cos(v), -np.sin(a) * np.sin(v), sign * np.cos(a)))
    jv = np.column_stack((-np.cos(a) * np.sin(v), np.cos(a) * np.cos(v), np.zeros(len(a))))
    return 1.5 * n, 1.5 * np.stack((ja, jv), axis=1)


def test_manufactured_faraday_sign_and_metric():
    """A uniform magnetic rate has a known Cartesian electric curl."""
    step = 2e-4
    offsets = np.vstack(
        (
            np.zeros(3),
            step * np.array([-2, -1, 1, 2])[:, None] * [1, 0, 0],
            step * np.array([-2, -1, 1, 2])[:, None] * [0, 1, 0],
        )
    )
    labels = [0.4, 0.7, 0] + offsets
    constant = np.array([0.2, -0.15, 0.3])
    for leg in (0, 1):
        x, jac = sphere(labels, np.full(len(labels), leg))
        actual = audit["surface_curl"](-np.cross(constant, x) / 2, jac[0], x[0] / 1.5, step)
        np.testing.assert_allclose(actual, -constant @ x[0] / 1.5, atol=4e-13)


def test_interpolation_retains_polynomial_fourier_values_on_both_caps():
    """Reproduce a function within the declared interpolation space."""
    z, _ = roots_legendre(8)
    mu = (z + 1) / 2
    v = np.arange(24) * 2 * np.pi / 24
    scalar = (1 + mu[:, None] ** 3) * np.cos(3 * v)
    values = np.stack((scalar, -2 * scalar))[..., None] * np.array([1, 2, -0.5])
    labels = np.array([[0.12, 0.81, 0], [0.81, 4.12, 0], [1.22, 2.71, 0]])
    legs = np.array([0, 1, 0])
    actual = audit["interpolate_sources"](values, labels, legs)
    expected = (
        (1 + np.sin(labels[:, 0]) ** 3) * np.cos(3 * labels[:, 1]) * np.where(legs == 0, 1, -2)
    )
    np.testing.assert_allclose(actual, expected[:, None] * [1, 2, -0.5], atol=1e-14)


def test_regional_gradient_matches_cartesian_coordinate_potentials():
    """Compare shared and independent modes with Cartesian gradients."""
    labels = np.array([[0.12, 0.81, 0], [0.81, 4.12, 0], [1.22, 2.71, 0]])
    legs = np.array([0, 1, 0])
    x, jac = sphere(labels, legs)
    n = x / 1.5
    gradient = audit["regional_gradient"](labels, legs, jac, 2, 1)
    # First common columns are n_x and n_y.
    expected = (np.eye(3)[None] - n[..., None] * n[:, None]) / 1.5
    np.testing.assert_allclose(gradient[..., :2], expected[..., :2], atol=3e-15)
    # First independent column on each cap is mu=abs(n_z).
    for leg, column in [(0, 2), (1, 8)]:
        expected = ((1 - 2 * leg) * np.array([0, 0, 1]) - np.sin(labels[:, 0, None]) * n) / 1.5
        expected[legs != leg] = 0
        np.testing.assert_allclose(gradient[..., column], expected, atol=3e-15)
