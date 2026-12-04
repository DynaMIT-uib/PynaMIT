"""Unequal one-sided regularity must not contaminate a smooth cap.

After subtracting its leading x^2 log(x), a closed FAC scalar can
retain x^3 log(x): C2, not analytic. The cap contains no source from
this closed-only family and has a smooth one-sided scalar. These
manufactured checks distinguish their endpoint extrapolation errors.
"""

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import tube_jacobian

from tests import test_igrf_log_sources

endpoint_geometry = test_igrf_log_sources.endpoint_geometry
log_sources = test_igrf_log_sources.log_sources

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def remainder(geometry, table):
    """Construct a C2 closed scalar and an exactly zero cap field."""
    values = np.zeros((len(table["points"]), 1))
    gradients = np.zeros((len(values), 3, 1))
    rows = table["region"] == 0
    angle = table["labels"][rows, 0]
    u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
    mu = np.sqrt(OUTER / u) * np.sin(angle)
    x = 1 - mu
    values[rows, 0] = mu**2 * x**3 * np.log(x)
    slope = 2 * mu * x**3 * np.log(x) - mu**2 * x**2 * (3 * np.log(x) + 1)
    slope *= INNER * np.sqrt(OUTER) * np.cos(angle) / u**1.5
    jacobian = tube_jacobian(geometry["closed"], table["labels"][rows])[1]
    tangent = jacobian[np.arange(len(jacobian)), :2, table["leg"][rows]]
    derivatives = np.column_stack((slope, np.zeros(len(slope))))
    gradients[rows, :, 0] = np.einsum(
        "pac,pa->pc",
        tangent,
        np.linalg.solve(tangent @ tangent.swapaxes(-1, -2), derivatives[..., None])[..., 0],
    )
    return values, gradients


def test_smaller_shared_value_error_can_increase_cap_curvature(log_sources, endpoint_geometry):
    """The first cap cell has physical width O(N^-4), not O(N^-2).

    Isolate only the common scalar-value correction by supplying the
    exact zero gradient trace. In eta=2*angle/pi it is
    delta*(1-4*t^3+3*t^4), t=eta/h. Its second derivative in physical
    coordinate x=eta^2 is delta/h^4*(-3/t+6). This example demonstrates
    why a smaller endpoint discrepancy alone is not an accuracy test.
    """
    geometry = endpoint_geometry[2]
    value_errors, curvatures = [], []
    for count in (12, 24):
        table = log_sources.chart_quadrature(
            geometry, "inner", order=count, longitudes=8, coordinate="dipole_mu"
        )
        values, gradients = remainder(geometry, table)
        prepared = log_sources.lower_scalar_maps(
            dict(
                table,
                current_values=values,
                current_gradients=gradients,
                current_longitude_degree=0,
                current_amplitudes=np.zeros((5, 1)),
            ),
            geometry,
            kinds=("current",),
        )
        delta = prepared["lower_current_endpoints"][1, 0, 0, 0, 0]
        h = 2 * np.arcsin((roots_legendre(count)[0][0] + 1) / 2) / np.pi
        t = np.array([0.1, 0.01])
        eta = h * t
        labels = np.column_stack((eta * np.pi / 2, np.zeros(2), np.ones(2)))
        actual, derivative = evaluate_lower_source_interpolant(
            values,
            table,
            labels,
            np.ones(2, int),
            np.zeros(2, int),
            mu_derivatives=prepared["lower_current_slopes"],
            endpoint_values=prepared["lower_current_endpoints"],
            footprint_derivatives=np.zeros((2, 2, 8, 1)),
            cap_coordinate="angle",
            derivatives=True,
        )
        np.testing.assert_allclose(actual[:, 0], delta * (1 - 4 * t**3 + 3 * t**4), rtol=2e-12)
        np.testing.assert_allclose(
            derivative[:, 0, 0] * np.pi / (4 * eta), delta / h**2 * (-6 * t + 6 * t**2), rtol=2e-12
        )
        curvature = abs(delta / h**4 * (-3 / t + 6))
        assert curvature[1] > 10 * curvature[0]
        value_errors.append(abs(delta))
        curvatures.append(curvature[0])
    assert value_errors[1] < value_errors[0] / 50
    assert curvatures[1] > 3 * curvatures[0]


@pytest.mark.parametrize("count", [12, 24])
def test_closed_log_preparation_uses_the_smooth_cap_trace(
    log_sources, endpoint_geometry, monkeypatch, count
):
    """No fitted closed endpoint error may enter the no-source cap."""
    geometry = endpoint_geometry[2]
    coefficients, orders = log_sources.closed_log_coefficients(
        geometry, longitudes=8, longitude_degree=0
    )
    singular = dict(closed_log_singular_coefficients=coefficients, closed_log_orders=orders)

    def manufactured(geometry, table, amplitudes, **kwargs):
        regular = remainder(geometry, table)
        known = log_sources.closed_log_singular_scalar(singular, geometry, table)
        return tuple(a + b for a, b in zip(regular, known, strict=True))

    monkeypatch.setattr(log_sources, "lower_current_potential", manufactured)
    source = log_sources.prepare_closed_log_sources(
        geometry, grid_order=count, longitudes=8, source_order=12, longitude_degree=0
    )
    assert str(source["closed_log_footprint_side"]) == "cap"
    np.testing.assert_array_equal(source["closed_log_endpoints"][0, :, 1], 0)
    np.testing.assert_array_equal(source["closed_log_endpoints"][1, :, 0], 0)
    np.testing.assert_array_equal(source["closed_log_footprint_derivatives"], 0)
    table = test_igrf_log_sources.samples(
        geometry, "cap", [0.0005, 0.001, 0.00375], [0.137, 1.417, 4.31], [0, 1, 0]
    )
    value, gradient = log_sources.evaluate_closed_log_sources(source, geometry, table)
    np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(gradient, 0)
