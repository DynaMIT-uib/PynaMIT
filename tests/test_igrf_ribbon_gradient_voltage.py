"""Curl-free arc work is a potential difference, not the full E."""

import numpy as np
import pytest
from scripts.tools import observe_ribbon_gradient_voltage as observer

from tests.test_igrf_source_solve import geometry  # noqa: F401


@pytest.mark.parametrize("upper", [False, True])
def test_gradient_endpoint_differences_reject_rotated_field(geometry, upper, monkeypatch):  # noqa: F811
    """Test sign, gauge, field separation and reference subtraction."""
    radius = observer.OUTER if upper else observer.INNER
    axis = np.array([0.23, -0.37, 0.71])
    added = np.array([-0.64, 0.17, 0.34])

    def loads(native, options, table, **kwargs):
        normal = table["points"] / radius

        def grad(k):
            return (k - normal * (normal @ k)[:, None]) / radius

        first = grad(axis) + np.cross(normal, grad(added))
        return None, np.stack((first, first + grad(added)), axis=-1), None

    monkeypatch.setattr(observer, "boundary_fields", loads)
    name = "upper" if upper else "lower"
    options = {name + "_source": (12, 4, 32, 8, 5), name + "_scalar": (12, 4, 5)}
    paths = [
        ("closed", None, "apex", 0.7, (1.425, 1.4875), (0.7, 0.7)),
        ("cap", 0, "longitude", 0.7, (1.55, 1.55), (0.6, 0.8)),
        ("cap", 1, "apex", 1.4, (1.52, 1.58), (1.4, 1.4)),
    ]
    samples, check = observer.surface_electric_samples(
        {}, options, geometry, None, np.array([1, 1.2]), upper=upper, order=8, longitudes=48
    )
    voltage, delta, _ = observer.gradient_arc_voltages(
        samples, geometry, paths, upper=upper, intervals=12, m=4, degree=5, rtol=1e-12
    )
    np.testing.assert_allclose(
        voltage[:, :3], delta @ np.column_stack((axis, added, check)), atol=3e-7
    )
    np.testing.assert_allclose(voltage[:, 3], 0, atol=3e-8)
    assert np.max(abs(voltage[:, 0])) > 0.01
