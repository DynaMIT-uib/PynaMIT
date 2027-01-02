"""Endpoint regularity and preservation of the actual cap quadrature."""

import numpy as np
import pytest
from experiments.gap_native.angular_basis import cap_rule
from experiments.gap_native.sc_cap import cap_panel, cap_projection
from numpy.polynomial.legendre import legvander

from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("nodes", [3, 6, 12, 24])
@pytest.mark.parametrize("panel", [0, 1, 2])
def test_preserve_gauss_moments(nodes, panel):
    """Recover all samples and their native moments."""
    x, _ = _unit_gauss(nodes)
    y, _ = _unit_gauss(nodes + 7)
    eye = cap_panel(nodes, x, panel)
    for c in range(2):
        np.testing.assert_allclose(eye[..., c], np.eye(nodes), atol=1e-11)

    def tests(u):
        _, weights = cap_rule(3 * len(u), 2.98, 4.0, 8.0)
        w = np.split(weights, 3)[panel]
        return legvander(2 * u - 1, nodes - 1).T * w

    matrix = cap_panel(nodes, y, panel)
    for c in range(2):
        np.testing.assert_allclose(tests(y) @ matrix[..., c], tests(x), atol=1e-12)


@pytest.mark.parametrize("panel", [0, 1, 2])
def test_regular_endpoint(panel):
    """Check both components through the endpoints."""
    x, _ = _unit_gauss(6)
    y = np.linspace(0, 1, 53)
    a = cap_panel(len(x), y, panel)

    def pair(u):
        return np.column_stack(
            ((1 - u if panel == 2 else 1) * (2 + u**5), (u if panel == 0 else 1) * (1 - u**5))
        )

    np.testing.assert_allclose(np.einsum("tsc,sc->tc", a, pair(x)), pair(y), atol=1e-12)
    if panel == 0:
        assert not a[0, :, 1].any()
    elif panel == 2:
        assert not a[-1, :, 0].any()


@pytest.mark.parametrize("n,u,p", [(2, [0], 1), (6, [np.nan], 0), (4, [1.1], 2), (4, [0], 3)])
def test_invalid_panel(n, u, p):
    """Reject invalid panel inputs."""
    with pytest.raises(ValueError):
        cap_panel(n, u, p)


@pytest.mark.parametrize("panel", [0, 1, 2])
@pytest.mark.parametrize("nodes,fine", [(6, 6), (6, 24), (12, 24), (18, 24)])
def test_projection(panel, nodes, fine):
    """Preserve low moments of arbitrary fine complex currents."""
    x, _ = _unit_gauss(nodes)
    u, _ = _unit_gauss(fine)
    p = cap_projection(nodes, fine, panel)
    a = cap_panel(nodes, u, panel)
    for c in range(2):
        np.testing.assert_allclose(p @ a[..., c], np.eye(nodes), atol=1e-11)

    def moments(t):
        w = np.split(cap_rule(3 * len(t), 2.98, 4.0, 8.0)[1], 3)[panel]
        return legvander(2 * t - 1, nodes - 1).T * w

    rng = np.random.default_rng(42)
    y = rng.standard_normal((fine, 2)) + 1j * rng.standard_normal((fine, 2))
    np.testing.assert_allclose(moments(x) @ (p @ y), moments(u) @ y, atol=1e-12)


def test_undersampled_projection():
    """Reject a projection from fewer samples than moments."""
    with pytest.raises(ValueError, match="samples"):
        cap_projection(12, 6, 0)
