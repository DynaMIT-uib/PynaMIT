"""Manufactured forcing comes from fields, not the solved operator."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_jacobian

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def manufactured(monkeypatch):
    """Use the traced analytic dipole for isolated contracts."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.import_module("manufactured_steady")
    monkeypatch.setattr(module, "igrf_snapshot", lambda: dipole)
    return module


@pytest.mark.parametrize("region", ["closed", "cap"])
@pytest.mark.parametrize("leg", [0, 1])
def test_mapped_voltage_is_endpoint_scalar_difference_in_volts(
    manufactured, geometry, region, leg
):
    """Independent analytic integral checks mapping, signs and units."""
    nodes, weights = roots_legendre(24)
    v0, v1, a, voltage = 0.3, 1.2, 0.7, 1000.0
    v = (v1 + v0) / 2 + (v1 - v0) / 2 * nodes
    for endpoint in (0, 1) if region == "cap" else (1,):
        labels = np.column_stack((np.full_like(v, a), v, np.full_like(v, endpoint)))
        points, jac = tube_jacobian(geometry[region], labels)
        table = dict(
            points=points[:, leg],
            labels=labels,
            region=np.full(len(v), region == "cap"),
            leg=np.full(len(v), leg),
        )
        E = manufactured.mapped_electric(geometry, table, voltage)
        integral = np.einsum("pc,pc,p->", E, jac[:, 1, leg], weights) * (v1 - v0) / 2
        integral *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
        u = OUTER / np.cos(a) ** 2 if region == "cap" else INNER + (OUTER - INNER) * np.sin(a) ** 2
        expected = (
            -voltage
            * (u - INNER) ** 2
            / u**4
            * (np.cos(v1) + 0.3 * np.sin(2 * v1) - np.cos(v0) - 0.3 * np.sin(2 * v0))
        )
        np.testing.assert_allclose(integral, expected, rtol=2e-14)


def test_field_manufacture_detects_a_changed_operator(manufactured, geometry):
    """An assembly defect cannot be cancelled by constructing f=-D x."""
    work = importlib.import_module("steady_work")
    rng = np.random.default_rng(49)
    table = work.chart_quadrature(geometry, "inner", order=8, longitudes=16)
    normal = table["points"] / INNER
    modes = np.cross(normal[..., None], rng.normal(size=(len(normal), 3, 5)), axis=1)
    target = rng.normal(size=5) * 1e-4
    data = manufactured.physical_forcing(geometry, [(True, table, modes)], target, voltage=0)
    report, states, _ = manufactured.recovery(data["D"], data, target)
    np.testing.assert_allclose(states[:, 0], target, rtol=3e-14, atol=1e-18)
    assert report["represented_relative_error"][0] < 1e-13
    broken = data["D"].copy()
    broken[0, 1] += 0.1 * np.sqrt(broken[0, 0] * broken[1, 1])
    report, _, _ = manufactured.recovery(broken, data, target)
    assert report["represented_relative_error"][0] > 0.001


def test_manufactured_state_is_the_same_under_balanced_refinement(manufactured, geometry):
    """Refining the trial preserves the prescribed magnetic state."""
    work = importlib.import_module("steady_work")
    checks = importlib.import_module("steady_work_checks")
    first = work.small_trial(geometry, 1)
    first["steady"] = manufactured.known_state(geometry, first)
    for level in (2, 3):
        finer = work.small_trial(geometry, level)
        np.testing.assert_allclose(
            manufactured.known_state(geometry, finer), checks.embed_state(first, finer), atol=1e-18
        )
        batch = np.column_stack((first["steady"], 2 * first["steady"]))
        mapped = checks.embed_state(dict(first, steady=batch), finer)
        np.testing.assert_allclose(
            mapped,
            np.column_stack(
                (checks.embed_state(first, finer), 2 * checks.embed_state(first, finer))
            ),
            atol=1e-18,
        )


def test_mapped_manufactured_scalar_closes_all_fixed_paths(manufactured, geometry, monkeypatch):
    """Check the actual scalar on all lower loops and mapped ribbons."""
    checks = importlib.import_module("steady_work_checks")
    source = importlib.import_module("sources")

    def electric(h, geometry, field, table, **options):
        assert options["drive_scale"] == 0
        E = manufactured.mapped_electric(geometry, table, 1000.0)
        return None, E[..., None], None

    monkeypatch.setattr(checks, "boundary_values", electric)
    monkeypatch.setattr(source, "boundary_values", electric)
    rows, _ = checks.fixed_path_checks(
        dict(cap_longitude_degree=12, trial_lower_interface_intervals=8, steady=np.zeros(1)),
        geometry,
        perimeter_order=12,
        source_order=2,
        drive_scale=0,
    )
    assert max(abs(row.get("defect_V", row.get("ribbon_defect_V"))) for row in rows) < 2e-10


def test_geographic_enrichment_has_both_physical_hall_cross_terms(manufactured, geometry):
    """Keep the new row distinct from the nonsymmetric column."""
    control = importlib.import_module("geographic_potential_check")
    work = importlib.import_module("steady_work")
    table = work.chart_quadrature(geometry, "inner", order=7, longitudes=16)
    n = table["points"] / INNER
    rng = np.random.default_rng(104)
    modes = np.cross(n[..., None], rng.normal(size=(len(n), 3, 4)), axis=1)
    data = manufactured.physical_forcing(geometry, [(True, table, modes)], np.ones(4), voltage=0)
    all_modes = np.concatenate(
        (modes, (1e-4 / INNER * np.cross(n, [0, 0, 1]))[..., None]), axis=-1
    )
    _, E, _ = work.boundary_electric(dipole, table["points"], all_modes, sheet_current=all_modes)
    expected = np.einsum("pci,pcj,p->ij", all_modes, E, table["weights"])
    np.testing.assert_allclose(control.enrich_work(data), expected, rtol=2e-13, atol=2e-17)
    assert np.linalg.norm(expected[:-1, -1] - expected[-1, :-1]) > 1e-7


def test_geographic_enrichment_uses_the_exact_harmonic_current(manufactured, geometry):
    """SH observation preserves every old mode and adds analytic chi."""
    control = importlib.import_module("geographic_potential_check")
    work = importlib.import_module("steady_work")
    h = work.small_trial(geometry, 1)
    target = manufactured.known_state(geometry, h)
    augmented, states = control.observation_states(h, target, np.r_[target, 1.0])
    table = work.chart_quadrature(geometry, "inner", order=8, longitudes=16)
    trial = {k.removeprefix("trial_"): v for k, v in augmented.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    currents = work.potential_boundary_modes(
        trial, geometry, table, trial["projection"], lower=True, amplitudes=states[:count]
    )
    expected = 1e-4 / INNER * np.cross(table["points"] / INNER, [0, 0, 1])
    np.testing.assert_allclose(currents[..., 1] - currents[..., 0], expected, atol=2e-17)


@pytest.mark.parametrize("leg", [0, 1])
def test_mapped_scalar_closes_a_loop_crossing_the_separator(manufactured, geometry, leg):
    """Use both coordinate charts without dropping the interface."""
    grid = importlib.import_module("patch_grid")
    table, tangent, incidence, _ = grid.patch_grid(
        geometry, leg, [1.425, 1.575], [0.7, 1.2], (np.linspace(0, 1, 9)[1:-1],) * 2, order=12
    )
    assert set(table["region"]) == {0, 1}
    E = manufactured.mapped_electric(geometry, table, 1000.0)
    voltage = np.einsum("pc,pc,p->", E, tangent, incidence[:, 0])
    voltage *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    assert abs(voltage) < 2e-10


@pytest.mark.parametrize("degree,order", [(0, 0), (8, 12), (16, 28)])
def test_closed_test_voltage_has_exact_derivatives_and_zero_interface_trace(
    manufactured, degree, order
):
    """Check the analytic covector by complex-step differentiation."""
    control = importlib.import_module("closed_gradient_work")
    modes = [(degree, order)]
    v, q, step = np.linspace(0, 2 * np.pi, 33), 0.613, 1e-25
    _, derivative = control.closed_voltage(q, v, modes)
    dq = control.closed_voltage(q + step * 1j, v, modes)[0].imag / step
    dv = control.closed_voltage(q, v + step * 1j, modes)[0].imag / step
    np.testing.assert_allclose(derivative[:, 0], dq, atol=1e-14)
    np.testing.assert_allclose(derivative[:, 1], dv, atol=1e-14)
    for endpoint in (0.0, 1.0):
        phi, covector = control.closed_voltage(endpoint, v, modes)
        np.testing.assert_array_equal(phi, 0)
        np.testing.assert_array_equal(covector, 0)


def test_closed_test_voltage_integrates_to_endpoint_difference(manufactured, geometry):
    """Check the physical gradient on both curved footpoints."""
    control = importlib.import_module("closed_gradient_work")
    z, w = roots_legendre(48)
    a = (0.9 + 0.3) / 2 + (0.9 - 0.3) / 2 * z
    modes = [(8, 12), (16, 28)]
    q, dq = importlib.import_module("closed_hodge_check").meridian(a, "closed")
    for leg in (0, 1):
        labels = np.column_stack((a, np.full_like(a, 0.81), np.ones_like(a)))
        _, jacobian = tube_jacobian(geometry["closed"], labels)
        J = jacobian[:, :2, leg].copy()
        J[:, 0] /= dq[:, None]
        dual = importlib.import_module("closed_hodge_check").dual_vectors(J)[0]
        # Evaluate the scalar independently at each meridian sample.
        covector = np.concatenate(
            [control.closed_voltage(t, np.array([0.81]), modes)[1] for t in q]
        )
        E = -np.einsum("pac,pak->pck", dual, covector)
        integral = np.einsum("pck,pc,p->k", E, jacobian[:, 0, leg], w) * 0.3
        endpoints = importlib.import_module("closed_hodge_check").meridian(
            np.array([0.3, 0.9]), "closed"
        )[0]
        phi = [control.closed_voltage(t, np.array([0.81]), modes)[0][0] for t in endpoints]
        np.testing.assert_allclose(integral, phi[0] - phi[1], atol=2e-13)
