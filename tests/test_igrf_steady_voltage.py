"""Independent equations of the steady field-line voltage control."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def reference(monkeypatch):
    """Import the diagnostic without running its CLI."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("steady_voltage")


def dipole_with_current_field(points):
    """Supply the analytic n=1 particular field, not an IGRF fit."""
    B = dipole(points)[0]
    return B, np.stack((np.cross(points, B), np.zeros_like(B)), axis=-1), None


def test_manufactured_magnetic_field_has_the_declared_igrf_current():
    """Differentiate the analytic magnetic field in Cartesian space."""
    field = igrf_snapshot()
    points = np.array([[1.1, 0.2, 0.4], [-0.6, 1.3, 0.1], [0.2, 0.1, 1.5]])
    step = 2e-4
    derivatives = []
    for axis in np.eye(3):
        samples = np.array([field(points + k * step * axis)[1][..., 0] for k in (-2, -1, 1, 2)])
        derivatives.append(np.einsum("s,spc->pc", [1, -8, 8, -1], samples) / (12 * step))
    d = np.stack(derivatives, axis=1)
    curl = np.column_stack(
        (d[:, 1, 2] - d[:, 2, 1], d[:, 2, 0] - d[:, 0, 2], d[:, 0, 1] - d[:, 1, 0])
    )
    np.testing.assert_allclose(curl, field(points)[0], rtol=1e-10, atol=2e-11)
    np.testing.assert_allclose(np.trace(d, axis1=1, axis2=2), 0, atol=2e-11)
    np.testing.assert_allclose(
        np.einsum("pc,pc->p", points, field(points)[1][..., 0]), 0, atol=1e-16
    )


def test_local_support_assembly_matches_full_dense_work(reference, geometry):
    """Exact sparse support changes neither Hall terms nor forcing."""
    space = dict(intervals=1, longitude_degree=2, radial_degree=3)
    actual, rhs = reference.voltage.assemble(dipole, geometry, **space, order=4, longitudes=12)
    dense, expected = np.zeros_like(actual), np.zeros_like(rhs)
    for lower in (True, False):
        table = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=4,
            longitudes=12,
            coordinate="angle",
            radial_intervals=1,
        )
        E = reference.voltage.electric_modes(dipole, table, geometry, **space)
        K = reference.voltage.boundary_current(dipole, table["points"], E, lower=lower)
        dense += np.einsum("pci,pcj,p->ij", E, K, table["weights"])
        drive = reference.voltage.benchmark_drive(dipole, table, geometry, lower=lower)
        imposed = reference.voltage.boundary_current(
            dipole, table["points"], drive[..., None], lower=lower
        )[..., 0]
        expected += np.einsum("pci,pc,p->i", E, imposed, table["weights"])
    np.testing.assert_allclose(actual, dense, rtol=2e-12, atol=1e-11)
    np.testing.assert_allclose(rhs, expected, rtol=2e-12, atol=1e-18)
    assert np.linalg.norm(actual - actual.T) > 0  # Hall is not symmetrized.


@pytest.mark.parametrize(("region", "lower"), [("closed", True), ("cap", True), ("cap", False)])
def test_manufactured_drives_recover_known_currents(reference, geometry, region, lower):
    """Both imposed drives use forward laws with the correct signs."""
    labels = np.array([[0.025, 0.7, lower], [0.7, 2.0, lower], [1.53, 4.1, lower]])
    for leg in (0, 1):
        table = reference.endpoint_table(geometry, region, leg, labels)
        _, E, current, magnetic = reference.manufactured_fields(
            dipole_with_current_field, table, geometry, lower=lower
        )
        drive = reference.manufactured_drive(
            dipole_with_current_field, table, geometry, lower=lower
        )
        recovered = reference.voltage.boundary_current(
            dipole_with_current_field, table["points"], (E - drive)[..., None], lower=lower
        )[..., 0]
        np.testing.assert_allclose(recovered, current, rtol=2e-11, atol=1e-16)
        forward = boundary_electric(
            dipole_with_current_field,
            table["points"],
            magnetic[..., None],
            sheet_current=current[..., None] if lower else None,
        )[1][..., 0]
        np.testing.assert_allclose(forward + drive, E, atol=1e-20)


def test_manufactured_voltage_and_currents_converge(reference, geometry):
    """Use analytic data, not A times a selected solution vector."""
    table = chart_quadrature(
        geometry, "inner", order=7, longitudes=12, coordinate="endpoint_mu", radial_intervals=2
    )
    phi, exact_E, _, _ = reference.manufactured_fields(
        dipole_with_current_field, table, geometry, lower=True
    )
    # cos(a)^2 is not a polynomial in the cap angle. Check actual
    # approximation convergence, not exact membership in the old space.
    errors = []
    for degree in (5, 7, 9):
        space = dict(intervals=2, longitude_degree=2, radial_degree=degree)
        values = reference.voltage.potential_traces(table, **space)[0]
        coefficients, _, rank, _ = np.linalg.lstsq(values, phi, rcond=None)
        assert rank == values.shape[1]
        evaluated = (
            reference.voltage.electric_modes(dipole_with_current_field, table, geometry, **space)
            @ coefficients
        )
        errors.append(np.linalg.norm(evaluated - exact_E) / np.linalg.norm(exact_E))
    assert errors[1] < errors[0] / 100
    assert errors[2] < errors[1] / 100
    assert errors[-1] < 1e-8
    rows = reference.current_patch_checks(
        dipole_with_current_field,
        geometry,
        coefficients,
        space,
        order=12,
        drive=reference.manufactured_drive,
    )
    assert max(r["normalized_current_defect"] for r in rows) < 2e-8
    solve_errors = []
    for order in (6, 10, 14):
        A, rhs = reference.voltage.assemble(
            dipole_with_current_field,
            geometry,
            **space,
            order=order,
            longitudes=24,
            drive=reference.manufactured_drive,
        )
        solved = np.linalg.solve(A, rhs)
        electric = (
            reference.voltage.electric_modes(dipole_with_current_field, table, geometry, **space)
            @ solved
        )
        solve_errors.append(np.linalg.norm(electric - exact_E) / np.linalg.norm(exact_E))
    assert solve_errors[1] < solve_errors[0] / 10
    # Both fine rules reach the voltage approximation error. Requiring
    # another tenfold reduction there would test quadrature noise.
    assert max(solve_errors[-2:]) < 1e-8


def test_current_patch_rejects_one_missing_endpoint_current(reference, geometry, monkeypatch):
    """The independent flux check detects a broken endpoint relation."""

    def fields(field, geometry, state, table, space, *, lower, drive, endpoint_map=None):
        points = table["points"]
        n = points / np.linalg.norm(points, axis=1)[:, None]
        magnetic = np.cross(points, dipole(points)[0])
        K = np.cross(n, magnetic) if lower else -np.cross(n, magnetic)
        if not lower:
            K *= 0.75
        return np.zeros_like(K), K

    monkeypatch.setattr(reference, "solved_fields", fields)
    rows = reference.current_patch_checks(dipole, geometry, None, {}, order=12, drive=None)
    assert max(r["normalized_current_defect"] for r in rows if r["region"] == "closed") < 1e-10
    assert min(r["normalized_current_defect"] for r in rows if r["region"] == "cap") > 1e-4


@pytest.mark.parametrize("profile", ["uniform", "varying", "sheet"])
def test_common_voltage_annihilates_analytic_transported_currents(reference, geometry, profile):
    """Check the boundary duality without solving either system.

    b=x cross B0 has curl(b)=B0 for the tilted dipole. Its lower
    K=n cross b and upper g=-n cross b therefore transport identical
    current between connected endpoints. Multiplication by the dipole
    flux psi gives nonuniform alpha=2*psi; a jump in the multiplier
    across the separating flux surface adds a field-aligned sheet.
    A separate analytic lower
    current n cross grad(x*z) tests the divergence-free sector.
    """
    from tests.test_igrf_field_line_geometry import AXIS, exact_dipole_map, tilted_dipole

    space = dict(intervals=2, longitude_degree=4, radial_degree=5)
    tables = reference.voltage.boundary_quadrature(
        geometry, intervals=2, order=20, longitudes=64, endpoint_map=exact_dipole_map
    )
    moments, scale, incomplete = 0.0, 0.0, 0.0
    for lower, table in tables.items():
        x = table["points"]
        n = x / np.linalg.norm(x, axis=1)[:, None]
        magnetic = np.cross(x, tilted_dipole(x)[0])
        if profile == "varying":
            psi = (1 - (n @ AXIS) ** 2) / np.linalg.norm(x, axis=1)
            magnetic *= psi[:, None]
        elif profile == "sheet":
            magnetic *= (1 + table["region"])[:, None]
        current = (1 if lower else -1) * np.cross(n, magnetic)
        scalar_gradient = np.column_stack((x[:, 2], np.zeros(len(x)), x[:, 0]))
        free = np.cross(n, scalar_gradient) if lower else np.zeros_like(current)
        electric = reference.voltage.electric_modes(tilted_dipole, table, geometry, **space)
        integrand = np.einsum("pcj,pci->pji", np.stack((current, free), axis=-1), electric)
        contribution = np.einsum("pji,p->ji", integrand, table["weights"])
        moments += contribution
        scale += np.einsum("pji,p->ji", abs(integrand), table["weights"])
        if lower:
            incomplete = contribution.copy()
    assert np.linalg.norm(moments) < 2e-9 * np.linalg.norm(scale)
    # The same check must detect a genuinely missing upper endpoint.
    assert np.linalg.norm(incomplete[0]) > 0.01 * np.linalg.norm(scale[0])


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_exact_grazing_jets_and_consistent_derivatives(reference, geometry, region):
    """Preserve tangency to actual B0 without changing the field."""
    from grazing_geometry import grazing_endpoint_map
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    # A deliberately coarse, dipolar starting geometry makes the
    # anchoring test independent of an already accurate IGRF fit.
    field = igrf_snapshot()
    evaluate = grazing_endpoint_map(field, geometry)
    fraction = float(region == "closed")
    labels = np.array([[0.0, 0.7, fraction], [0.0, 2.7, fraction]])
    points, J = evaluate(geometry[region], labels)
    B = field(points)[0]
    n = points / np.linalg.norm(points, axis=-1)[..., None]
    h = B / np.linalg.norm(B, axis=-1)[..., None]
    np.testing.assert_allclose(np.sum(n * h, axis=-1), 0, atol=2e-13)
    tangent = J[:, 0] / np.linalg.norm(J[:, 0], axis=-1)[..., None]
    np.testing.assert_allclose(np.cross(tangent, h), 0, atol=2e-13)
    labels[:, 0] = [0.03, 0.25]
    points, J = evaluate(geometry[region], labels)
    step = 2e-6
    for axis in (0, 1):
        offset = step * np.eye(3)[axis]
        derivative = (
            evaluate(geometry[region], labels + offset)[0]
            - evaluate(geometry[region], labels - offset)[0]
        ) / (2 * step)
        np.testing.assert_allclose(derivative, J[:, axis], rtol=3e-6, atol=3e-7)
    # The opposite boundary/endpoint is retained, not displaced to
    # hide an interface defect. In particular cap lower is untouched.
    labels[:, 0] = np.pi / 2
    original, _ = tube_jacobian(geometry[region], labels)
    actual, _ = evaluate(geometry[region], labels)
    np.testing.assert_allclose(actual, original, atol=2e-14)
