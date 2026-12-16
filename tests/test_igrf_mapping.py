"""Independent Faraday mapping checks in non-axisymmetric geometry."""

import datetime as dt

import numpy as np
import ppigrf
import pytest
from kompe.math import backend_context, get_array_module
from scripts.tools.check_igrf_mapping import igrf_snapshot, mapping_check_data

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_tracing_batches(monkeypatch):
    """Keep provider work bounded for broadcast tracing coordinates."""
    from pynamit.geomagnetism import MainField

    field = MainField(kind="igrf", epoch=2020)
    theta = np.array([11.0, 63.0, 126.0])[:, None]
    radii = np.array([6500e3, 9567e3])
    expected = np.asarray(field.field_components(radii, theta, -37.0))
    provider = ppigrf.igrf_gc
    calls = []

    def sample(r, theta, phi, date):
        calls.append(r.size)
        return provider(r, theta, phi, date)

    monkeypatch.setattr(ppigrf, "igrf_gc", sample)
    result = field.field_components(np.tile(radii, 700), theta, -37.0)
    assert max(calls) <= 2048
    np.testing.assert_allclose(result, np.tile(expected, (1, 1, 700)), atol=1e-18)


@pytest.fixture(scope="module")
def igrf_field():
    """Prepare the CPU field once, independently of the map backend."""
    with backend_context("numpy"):
        return igrf_snapshot()


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_manufactured_background_matches_independent_igrf_provider(igrf_field):
    """Check normalization, radial powers, signs and rotation."""
    position = np.array([[0.6, 0.4, 1.05], [1.03, -0.38, 0.16], [-0.47, 0.31, -1.16]])
    radius = np.linalg.norm(position, axis=1)
    theta = np.arccos(position[:, 2] / radius)
    phi = np.arctan2(position[:, 1], position[:, 0])
    er = position / radius[:, None]
    et = np.stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)), axis=1
    )
    ep = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=1)
    Br, Bt, Bp = ppigrf.igrf_gc(
        radius * 6371.2, np.rad2deg(theta), np.rad2deg(phi), dt.datetime(2020, 1, 1)
    )
    expected = (Br[0, :, None] * er + Bt[0, :, None] * et + Bp[0, :, None] * ep) / 30000
    np.testing.assert_allclose(igrf_field(position)[0], expected, rtol=3e-13, atol=2e-15)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_quadrature_batches_bound_arrays_and_share_legendre_values(monkeypatch):
    """Batching changes memory, not fields, rates, or leading axes."""
    from scripts.tools import check_igrf_mapping as mapping

    basis, coefficients = mapping.igrf_coefficients()
    original, calls = basis._get_legendre_scipy, []

    def legendre(theta, compute_derivative=False):
        calls.append((len(theta), compute_derivative))
        return original(theta, compute_derivative=compute_derivative)

    monkeypatch.setattr(basis, "_get_legendre_scipy", legendre)
    monkeypatch.setattr(mapping, "igrf_coefficients", lambda: (basis, coefficients))
    field = mapping.igrf_snapshot()
    points = np.random.default_rng(512).normal(size=(2, 2053, 3))
    points *= 1.2 / np.linalg.norm(points, axis=-1)[..., None]
    actual = field(points)
    assert calls == [(4096, True), (10, True)]
    separate = [field(chunk) for chunk in np.array_split(points.reshape(-1, 3), 13)]
    for value, parts in zip(actual, zip(*separate, strict=True), strict=True):
        expected = np.concatenate(parts).reshape(value.shape)
        np.testing.assert_allclose(value, expected, rtol=3e-13, atol=3e-15)
    assert all(count <= 4096 and derivative for count, derivative in calls)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_manufactured_rates_obey_ampere_divergence_and_faraday(igrf_field):
    """Differentiate the analytic fields in Cartesian space, not SH."""
    position = np.array([[0.6, 0.4, 1.05], [1.03, -0.38, 0.16], [-0.47, 0.31, -1.16]])
    B0, rate, _ = igrf_field(position)
    step = 3e-4
    derivatives = []
    for offset in np.eye(3) * step:
        values = [
            np.concatenate(igrf_field(position + multiple * offset)[1:], axis=-1)
            for multiple in (-2, -1, 1, 2)
        ]
        derivatives.append((values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step))
    dx, dy, dz = derivatives
    curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
    divergence = dx[:, 0] + dy[:, 1] + dz[:, 2]
    np.testing.assert_allclose(curl[..., 0], B0, rtol=2e-10, atol=1e-11)
    np.testing.assert_allclose(curl[..., 1], 0, atol=1e-11)
    np.testing.assert_allclose(divergence[..., :2], 0, atol=1e-11)
    np.testing.assert_allclose(curl[..., 2:], -rate, rtol=2e-10, atol=1e-11)
    # Changing FACs need not change Br on either sphere.
    np.testing.assert_allclose(np.sum(position * rate[..., 0], axis=1), 0, atol=1e-15)


@pytest.fixture(
    scope="module",
    params=[
        (60, 90, "upper"),
        (20, 0, "ionosphere"),
        (-20, 90, "ionosphere"),
        (-60, 210, "upper"),
    ],
)
def traced_ribbons(request, igrf_field):
    """Reuse CPU traces for NumPy and JAX operator application."""
    latitude, longitude, endpoint = request.param
    with backend_context("numpy"):
        data = [
            mapping_check_data(igrf_field, latitude, longitude, step=step)
            for step in (5e-4, 2.5e-4)
        ]
    assert all(item["endpoint"] == endpoint for item in data)
    return data


def test_igrf_inductive_mapping_converges_to_independent_ideal_field(traced_ribbons):
    """Both FAC and potential rates map on caps and conjugate lines."""
    xp = get_array_module()
    errors = []
    for data in traced_ribbons:
        ribbon = {key: xp.asarray(value) for key, value in data["ribbon"].items()}
        electric = xp.asarray(data["electric"])
        transport, induction = ribbon_electric_field_operators(ribbon)
        mapped = transport(electric[0]) + induction(xp.asarray(data["magnetic_rate"]))
        scale = np.linalg.norm(electric[1], axis=(0, 1))
        errors.append(np.linalg.norm(mapped - electric[1], axis=(0, 1)) / scale)
        np.testing.assert_allclose(
            np.einsum("ec,ecm->em", data["main_field"], data["electric"][:, :, 0]), 0, atol=1e-14
        )
    assert np.max(errors[1]) < 5e-6
    # Centered transverse differences set the convergence order.
    np.testing.assert_allclose(errors[1] / errors[0], 0.25, rtol=0.025)


def test_igrf_mapping_reverses_and_is_independent_of_vector_frame(traced_ribbons):
    """The geometry contract is not tied to spherical components."""
    xp = get_array_module()
    data = traced_ribbons[-1]
    ribbon = {key: xp.asarray(value) for key, value in data["ribbon"].items()}
    electric = xp.asarray(data["electric"])
    rate = xp.asarray(data["magnetic_rate"])
    transport, induction = ribbon_electric_field_operators(ribbon)
    mapped = transport(electric[0]) + induction(rate)

    reverse = dict(
        area_weights=-ribbon["area_weights"][..., ::-1],
        endpoint_tangents=ribbon["endpoint_tangents"][::-1],
        endpoint_gradients=ribbon["endpoint_gradients"][::-1],
    )
    transport, induction = ribbon_electric_field_operators(reverse)
    np.testing.assert_allclose(
        transport(mapped) + induction(rate[:, ::-1]), electric[0], rtol=2e-13, atol=1e-13
    )

    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    rotation = xp.asarray(2 * np.outer(axis, axis) - np.eye(3))  # half turn, determinant +1
    rotated = dict(
        area_weights=xp.einsum("cd,adnq->acnq", rotation, ribbon["area_weights"]),
        endpoint_tangents=xp.einsum("cd,eadn->eacn", rotation, ribbon["endpoint_tangents"]),
        endpoint_gradients=xp.einsum("cd,eadn->eacn", rotation, ribbon["endpoint_gradients"]),
    )
    transport, induction = ribbon_electric_field_operators(rotated)
    result = transport(xp.einsum("cd,dnm->cnm", rotation, electric[0])) + induction(
        xp.einsum("cd,dnm->cnm", rotation, rate)
    )
    np.testing.assert_allclose(
        result, xp.einsum("cd,dnm->cnm", rotation, mapped), rtol=2e-13, atol=1e-13
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_tube_flux_converges_without_dipole_coordinates(traced_ribbons):
    """Verify tube flux conservation between actual IGRF endpoints."""
    errors = []
    for data in traced_ribbons:
        tangent = data["ribbon"]["endpoint_tangents"][..., 0]
        area = np.cross(tangent[:, 0], tangent[:, 1])
        flux = np.einsum("ec,ec->e", data["main_field"], area)
        errors.append(abs(flux[1] - flux[0]) / abs(flux[0]))
    assert errors[-1] < 5e-6
    np.testing.assert_allclose(errors[1] / errors[0], 0.25, rtol=0.03)
