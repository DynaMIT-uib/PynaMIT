"""The closed FAC logarithm is kept in the same scalar and gradient."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import tube_jacobian

from tests import test_igrf_interface_transmission
from tests.test_igrf_current_projection import dipole

endpoint_geometry = test_igrf_interface_transmission.endpoint_geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def log_sources():
    """Load the independent source-preparation audit."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/closed_log_sources.py"
    )
    spec = importlib.util.spec_from_file_location("closed_log_sources_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def samples(geometry, region, angles, longitudes, legs):
    """Use actual chart positions and tangents at off-grid labels."""
    labels = np.column_stack((angles, longitudes, np.ones(len(angles))))
    points, jacobian = tube_jacobian(geometry[region], labels)
    return dict(
        points=points[np.arange(len(labels)), legs],
        labels=labels,
        region=np.full(len(labels), int(region == "cap")),
        leg=np.asarray(legs),
        surface_jacobian=jacobian[np.arange(len(labels)), :2, legs],
    )


def test_singular_coefficient_uses_the_conserved_physical_flux(log_sources, endpoint_geometry):
    """Recover the dipole normal current and leading logarithm sign."""
    geometry = endpoint_geometry[2]
    coefficients, orders = log_sources.closed_log_coefficients(
        geometry, longitudes=16, longitude_degree=0
    )
    v = np.arange(16) * 2 * np.pi / 16
    actual = (np.exp(1j * v[:, None] * orders) @ coefficients[:, :, 0]).real
    points, jacobian = tube_jacobian(
        geometry["closed"], np.c_[np.full(16, np.pi / 2), v, np.ones(16)]
    )
    br = np.sum(dipole(points)[0] * points / INNER, axis=-1)
    xu = endpoint_geometry[0]["footprint_tangent"](geometry["closed"], v)
    tangent = np.stack((2 * OUTER * (OUTER - INNER) / INNER * xu, jacobian[:, 1]), axis=2)
    grad_mu_squared = np.linalg.inv(tangent @ tangent.swapaxes(-1, -2))[..., 0, 0]
    np.testing.assert_allclose(-2 * actual * grad_mu_squared, br, rtol=2e-10, atol=1e-12)


def test_singular_scalar_gradient_differentiates_its_longitude_coefficient(
    log_sources, endpoint_geometry
):
    """Differentiate A(v) as well as the logarithmic radial shape."""
    geometry = endpoint_geometry[2]
    coefficients, orders = log_sources.closed_log_coefficients(
        geometry, longitudes=16, longitude_degree=2
    )
    source = dict(closed_log_singular_coefficients=coefficients, closed_log_orders=orders)
    table = samples(geometry, "closed", [0.4, 1.2, 1.54], [0.137, 1.417, 4.31], [0, 1, 0])
    _, gradient = log_sources.closed_log_singular_scalar(source, geometry, table)
    for coordinate in (0, 1):
        step = 2e-6
        values = []
        for sign in (-1, 1):
            shifted = table["labels"].copy()
            shifted[:, coordinate] += sign * step
            changed = samples(geometry, "closed", shifted[:, 0], shifted[:, 1], table["leg"])
            values.append(
                log_sources.closed_log_singular_scalar(
                    source, geometry, changed, include_gradient=False
                )[0]
            )
        expected = np.einsum("pc,pcf->pf", table["surface_jacobian"][:, coordinate], gradient)
        np.testing.assert_allclose(
            (values[1] - values[0]) / (2 * step), expected, atol=1e-10, rtol=3e-7
        )
    cap = samples(geometry, "cap", [0.02, 0.3], [0.2, 1.3], [0, 1])
    for value in log_sources.closed_log_singular_scalar(source, geometry, cap):
        np.testing.assert_array_equal(value, 0)


def test_preparation_restores_the_singular_scalar_after_interpolating_remainder(
    log_sources, endpoint_geometry, monkeypatch
):
    """A manufactured remainder tests subtraction and contraction."""
    geometry = endpoint_geometry[2]
    coefficients, orders = log_sources.closed_log_coefficients(
        geometry, longitudes=16, longitude_degree=1
    )
    singular = dict(closed_log_singular_coefficients=coefficients, closed_log_orders=orders)
    factors = np.array([0.2, -0.7, 1.1])

    def manufactured(geometry, table, amplitudes, **kwargs):
        value, gradient = log_sources.closed_log_singular_scalar(singular, geometry, table)
        normal = table["points"] / INNER
        value += table["points"][:, :1] * factors
        gradient += (np.array([1.0, 0.0, 0.0]) - normal[:, :1] * normal)[..., None] * factors
        return value, gradient

    monkeypatch.setattr(log_sources, "lower_current_potential", manufactured)
    source = log_sources.prepare_closed_log_sources(
        geometry, grid_order=12, longitudes=16, source_order=12, longitude_degree=1
    )
    table = samples(geometry, "closed", [0.3, 1.2, 1.565], [0.137, 1.417, 4.31], [0, 1, 0])
    expected, expected_gradient = manufactured(geometry, table, None)
    value, gradient = log_sources.evaluate_closed_log_sources(source, geometry, table)
    np.testing.assert_allclose(value, expected, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(gradient, expected_gradient, atol=2e-5, rtol=2e-4)
    contraction = np.array([[1.0, -0.4], [0.3, 1.4], [-0.2, 0.5]])
    actual = log_sources.evaluate_closed_log_sources(
        source, geometry, table, amplitudes=contraction
    )
    np.testing.assert_allclose(actual[0], value @ contraction, atol=1e-13)
    np.testing.assert_allclose(actual[1], gradient @ contraction, atol=1e-12)
    scalar_only = log_sources.evaluate_closed_log_sources(
        source, geometry, table, include_gradient=False
    )
    np.testing.assert_array_equal(scalar_only[0], value)
    assert scalar_only[1] is None


def test_current_only_preparation_reuses_the_paired_calculation(
    log_sources, endpoint_geometry, monkeypatch
):
    """CF sources need neither a fake lifting nor a main field."""
    geometry = endpoint_geometry[2]
    source = log_sources.chart_quadrature(
        geometry, "inner", order=12, longitudes=8, coordinate="dipole_mu"
    )
    normal = source["points"] / INNER
    scalar = source["points"][:, :1]
    gradient = (np.array([1.0, 0.0, 0.0]) - normal[:, :1] * normal)[..., None]
    source.update(
        current_values=scalar,
        current_gradients=gradient,
        current_longitude_degree=0,
        current_amplitudes=np.zeros((5, 1)),
        lifting_values=2 * scalar,
        lifting_gradients=2 * gradient,
        lifting=np.zeros((250, 1)),
    )
    prepare = log_sources.lower_scalar_maps
    paired = prepare(source, geometry)
    for key in ("lifting", "lifting_values", "lifting_gradients"):
        del source[key]

    def unnecessary_field():
        raise AssertionError("CF preparation must not evaluate a main field.")

    monkeypatch.setitem(prepare.__globals__, "igrf_snapshot", unnecessary_field)
    current = prepare(source, geometry, kinds=("current",))
    assert current.keys() == {key for key in paired if not key.startswith("lower_lifting_")}
    for key, value in current.items():
        np.testing.assert_array_equal(value, paired[key])
