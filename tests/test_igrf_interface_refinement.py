"""Local mesh changes must preserve physical fields and transmission."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_manufactured_closure import sphere_table

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def refinement(monkeypatch):
    """Load the audit equations without invoking its command line."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    return runpy.run_path(str(path / "interface_refinement.py"))


def test_refinement_knots_match_apex_offsets(refinement):
    """Different chart coordinates locate the same radial offsets."""
    a, R = refinement["INNER"], refinement["OUTER"]
    offsets, (mu, t) = refinement["interface_knots"](8, 3)
    closed = a * R / (R - (R - a) * mu**2)
    cap = R / (1 - t**2)
    np.testing.assert_allclose(R - closed, offsets, rtol=2e-13)
    np.testing.assert_allclose(cap - R, offsets, rtol=2e-13)
    np.testing.assert_allclose(offsets[1:], offsets[:-1] / 2)
    assert np.all(mu > 7 / 8)
    assert np.all(t < 1 / 8)


@pytest.mark.parametrize("cap", [False, True])
def test_inserted_directions_are_nested_and_keep_endpoint_zeros(refinement, cap):
    """Insertion retains old fields and the required endpoint zeros."""
    knots = refinement["interface_knots"](8, 3)[1][int(cap)]
    evaluate = refinement["inserted_splines"]
    full = evaluate(5, 8, knots, cap=cap)
    x = np.linspace(0, 1, 251)
    for level in (1, 2):
        partial = evaluate(5, 8, knots[:level], cap=cap)
        for derivative in (0, 1, 2):
            np.testing.assert_allclose(
                full(x, derivative)[:, :level], partial(x, derivative), rtol=2e-11, atol=1e-9
            )
    if cap:
        for derivative in range(4):
            np.testing.assert_array_equal(full(0, derivative), 0)
    else:
        for derivative in (0, 1):
            np.testing.assert_array_equal(full(np.array([0.0, 1.0]), derivative), 0)


@pytest.mark.parametrize(("region", "leg"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_refined_currents_are_gradients_of_the_same_scalars(refinement, region, leg):
    """Differentiate the scalar independently and retain each level."""
    knots = refinement["interface_knots"](8, 2)[1]
    splines = tuple(
        refinement["inserted_splines"](5, 8, k, cap=bool(r)) for r, k in enumerate(knots)
    )
    a, v = np.array([0.2, 0.8, 1.3]), np.array([0.7, 2.1, 4.0])

    def table(a, v):
        result = sphere_table(a, v)
        result["region"][:] = region
        result["leg"][:] = leg
        return result

    def evaluate(a, v):
        return refinement["refinement_fields"](table(a, v), splines, 3)

    original = table(a, v)
    n = original["points"] / refinement["INNER"]
    current = evaluate(a, v)[1]
    gradient = -np.cross(n[..., None], current, axis=1)
    step = 2e-6
    for coordinate in (0, 1):
        da, dv = step * np.eye(2)[coordinate]
        samples = np.array([evaluate(a + k * da, v + k * dv)[0] for k in (-2, -1, 1, 2)])
        derivative = np.einsum("s,spk->pk", [1, -8, 8, -1], samples) / (12 * step)
        np.testing.assert_allclose(
            np.einsum("pc,pck->pk", original["surface_jacobian"][:, coordinate], gradient),
            derivative,
            atol=1e-7,
            rtol=2e-7,
        )
    # Prefix columns represent the first level, not one selected side.
    first = tuple(
        refinement["inserted_splines"](5, 8, k[:1], cap=bool(r)) for r, k in enumerate(knots)
    )
    first_current = refinement["refinement_fields"](original, first, 3)[1]
    np.testing.assert_allclose(current[..., :28], first_current, atol=1e-11)
    np.testing.assert_allclose(np.einsum("pc,pck->pk", n, current), 0, atol=1e-13)


@pytest.mark.parametrize("leg", [0, 1])
def test_interface_crossing_loop_has_exact_gradient_and_stokes_balance(monkeypatch, leg):
    """Check loop signs and chart joins against an analytic dipole."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "resolved_scale_checks.py"))
    loop = functions["loop_quadrature"]
    a, R = functions["INNER"], functions["OUTER"]

    def analytic_geometry(geometry, labels):
        angle, longitude = labels[:, :2].T
        s, c = np.sin(angle), np.cos(angle)
        if geometry == "closed":
            u, du = a + (R - a) * s * s, 2 * (R - a) * s * c
        else:
            u, du = R / c**2, 2 * R * s / c**3
        rho, z = a * np.sqrt(a / u), a * np.sqrt(1 - a / u)
        rho_u, z_u = -rho / (2 * u), a * a / (2 * u * u * np.sqrt(1 - a / u))
        cv, sv = np.cos(longitude), np.sin(longitude)
        points = np.empty((len(angle), 2, 3))
        J = np.zeros((len(angle), 3, 2, 3))
        for k, sign in enumerate((1, -1)):
            points[:, k] = np.column_stack((rho * cv, rho * sv, sign * z))
            J[:, 0, k] = np.column_stack((rho_u * cv, rho_u * sv, sign * z_u)) * du[:, None]
            J[:, 1, k] = np.column_stack((-rho * sv, rho * cv, np.zeros(len(angle))))
        return points, J

    monkeypatch.setitem(loop.__globals__, "tube_jacobian", analytic_geometry)
    table, tangent, dimensions = loop(
        {"closed": "closed", "cap": "cap"},
        leg,
        2.7,
        0.15,
        0.2,
        (np.array([0.9, 0.99]), np.array([0.05, 0.15])),
        order=24,
    )
    x, y, z = table["points"].T
    gradient = np.column_stack((2 * x, z, y))  # Phi=x^2+y*z
    assert abs(np.sum(gradient * tangent)) < 2e-14
    electric = np.column_stack((-y / 2, x / 2, np.zeros(len(x))))
    exact_flux = 0.5 * a**3 * (1 / (R + 0.15) - 1 / (R - 0.15)) * 0.2
    np.testing.assert_allclose(np.sum(electric * tangent), exact_flux, atol=2e-14)
    assert dimensions["perimeter_m"] > 0
    assert set(table["region"]) == {0, 1}


def test_physical_loop_uses_one_tangential_normalization(monkeypatch):
    """Keep normal E out of the tangential circulation scale."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "physical_loop_checks.py"))
    calculate, radius = functions["loop_balance"], functions["INNER"]
    angle = np.arange(32) * 2 * np.pi / 32
    normal = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(angle))))
    direction = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros(len(angle))))
    tangent = direction * (radius * 2 * np.pi / len(angle))
    electric = direction[..., None] * np.array([1.0, 2.0])
    actual = calculate(radius * normal, tangent, electric)
    electric_scale = functions["MAGNETIC_SCALE_T"] * functions["REFERENCE_RADIUS_M"]
    np.testing.assert_allclose(actual["normalized_circulation"], [1, 2], atol=3e-15)
    np.testing.assert_allclose(
        actual["tangential_rms_V_per_m"], electric_scale * np.array([1, 2]), rtol=3e-15
    )
    np.testing.assert_allclose(
        actual["circulation_V"],
        electric_scale * functions["REFERENCE_RADIUS_M"] * radius * 2 * np.pi * np.array([1, 2]),
        rtol=3e-15,
    )
    assert actual["relative_tangential_field_change"] == pytest.approx(1)
    changed = calculate(radius * normal, tangent, electric + 100 * normal[..., None])
    for key, value in actual.items():
        np.testing.assert_allclose(changed[key], value, rtol=3e-14)
    reverse = calculate(radius * normal, -tangent, electric)
    np.testing.assert_allclose(reverse["normalized_circulation"], [-1, -2], atol=3e-15)
