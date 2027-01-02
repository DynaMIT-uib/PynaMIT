"""Harmonic checks on the direct station operator."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI
from experiments.gap_native.sc_earth import PROFILES, SPHERE, reflection
from experiments.gap_native.sc_ground_green import images, rows, targets
from experiments.gap_native.sc_station import receiver, station_rows

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("sheet", [True, False])
def test_direct_station_sum(sheet):
    """Resolve primary, all image factors and the radial derivative."""
    x, north = receiver([62.0, 18.0, 500.0], 0)
    # Include a large radial component to test the Kelvin prefactor.
    axes = np.stack([north, x / np.linalg.norm(x)])
    nodes = np.array([1.0, 0.94, 0.55])
    t = targets(x[None], axes[None], nodes)
    rng = np.random.default_rng(45)
    u = rng.normal(size=(6, 3))
    u[:2] = [x, -x]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if sheet:
        h = -u[:, :, None]
        source = u
        kw = {}
        unit = u
    else:
        h = rng.normal(size=(len(u), 3, 2))
        r = np.linspace(1.03, 2.7, len(u))
        source = r[:, None] * u
        unit = u[:, None]
        kw = dict(line=(r[:, None], h[:, None]))
    direct = rows(tuple(a[0] for a in t), source, h)
    for k, direction in enumerate(axes):
        series = station_rows(x, direction, 2300, unit, **kw)
        check = np.zeros_like(direct[:, k])
        for n, (primary, image) in enumerate(series, 1):
            check[0] += primary.T
            check[1:] += (nodes**n * ((n + 1) / n))[:, None, None] * image.T
        err = np.linalg.norm(direct[:, k] - check) / np.linalg.norm(check)
        assert err < 1e-9
        np.testing.assert_allclose(direct[:, k, :, 2:], check[:, :, 2:], rtol=2e-8, atol=1e-14)


def test_layered_transfer():
    """Check the complex reflection over fast and slow transients."""
    s = np.array([0.01, 0.01 + 0.15j, 0.1 + 1.5j, 18.0])
    n = np.arange(1, 301)
    g = reflection(s, len(n), PROFILES["BC"])
    xi, weights = images(g, 12)
    err = (weights @ xi[:, None] ** n - g * n / (n + 1)) * (SPHERE / RI) ** n
    assert abs(err).max() < 5e-5


def test_station_domain():
    """Only station points in the source-free slab are allowed."""
    with pytest.raises(ValueError, match="conducting"):
        targets(np.array([[0, 0, RI]]), np.ones((1, 1, 3)), np.ones(1))
    with pytest.raises(ValueError, match="fractions"):
        targets(np.array([[0, 0, 0.5 * (RI + SPHERE)]]), np.ones((1, 1, 3)), [1.01])


def test_resistive_layer_high_degrees():
    """Check high degrees against a smaller sphere in vacuum."""
    s = np.array([0.00833, 0.008 + 0.21j, 0.1 + 1.5j, 18.0])
    n = np.arange(1, 301)
    # An insulating coating should add only vacuum attenuation.
    q = (SPHERE - 5000) / SPHERE
    core = reflection(s * q**2, len(n), ([0], [10.0]))
    coated = reflection(s, len(n), ([0, 5], [1e18, 10.0]))
    np.testing.assert_allclose(coated, core * q ** (2 * n + 1), atol=1e-12, rtol=1e-11)
    qc = reflection(s, len(n), PROFILES["Quebec"])
    assert np.all(np.abs(qc) < 1)
    assert np.all((s[:, None] * (1 - qc)).real > 0)
    np.testing.assert_allclose(
        qc[:, :96], reflection(s, 96, PROFILES["Quebec"]), atol=1e-12, rtol=1e-11
    )
