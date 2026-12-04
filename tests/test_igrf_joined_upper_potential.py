"""One scalar trace, its derivatives, source balance and steady load."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from experiments.igrf.boundary_geometry import (
    potential_boundary_modes,
    potential_work_moments,
    upper_potential_traces,
)
from experiments.igrf.surface_scalar import upper_spline_size

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def prepare(monkeypatch):
    """Load the preparation with an independently known dipole."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.import_module("joined_steady_prepare")
    monkeypatch.setattr(module, "igrf_snapshot", lambda: dipole)
    return module


def test_joined_scalar_gradient_and_transpose_share_one_trace(geometry):
    """Compare differentiation, synthesis and physical work."""
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    trial = dict(
        upper_spline_intervals=3,
        upper_spline_degree=3,
        upper_interface_longitude_degree=2,
        upper_potential_coordinates=np.ones(upper_spline_size(3, 3, 2)),
    )
    q = np.array([[0.0, 0.7, 0], [0.0, 0.7, 0], [0.3, 1.3, 0], [0.7, 2.4, 0]])
    leg = np.array([0, 1, 0, 1])

    def table(labels):
        x, J = tube_jacobian(geometry["cap"], labels)
        return dict(
            points=x[np.arange(len(labels)), leg],
            labels=labels,
            leg=leg,
            weights=np.linspace(0.2, 0.5, len(labels)),
        ), J[np.arange(len(labels)), :2, leg]

    data, J = table(q)
    values, G = upper_potential_traces(trial, geometry, data)
    np.testing.assert_array_equal(values[0], values[1])
    rng = np.random.default_rng(121)
    coefficients = rng.normal(size=(len(trial["upper_potential_coordinates"]), 2))
    for axis in (0, 1):
        step = 1e-6
        plus, minus = q.copy(), q.copy()
        plus[2:, axis] += step
        minus[2:, axis] -= step
        numeric = (
            upper_potential_traces(trial, geometry, table(plus)[0])[0]
            - upper_potential_traces(trial, geometry, table(minus)[0])[0]
        ) / (2 * step)
        analytic = np.einsum("pc,pci->pi", J[:, axis], G)
        np.testing.assert_allclose(numeric[2:], analytic[2:], atol=3e-9, rtol=3e-8)
    field = potential_boundary_modes(
        trial, geometry, data, None, lower=False, amplitudes=coefficients
    )
    np.testing.assert_allclose(field, G @ coefficients, atol=1e-15)
    E = rng.normal(size=(len(q), 3, 2))
    work = potential_work_moments(trial, geometry, data, None, E, lower=False)
    n = data["points"] / np.linalg.norm(data["points"], axis=1)[:, None]
    load = -np.cross(n[..., None], field, axis=1)
    direct = np.einsum("pci,pcj,p->ij", load, E, data["weights"])
    np.testing.assert_allclose(coefficients.T @ work, direct, atol=3e-14)


def test_geometry_rebuild_rebalances_without_changing_residues_or_sheets(prepare, geometry):
    """Rebalance bounded currents while preserving singular traces."""
    from scripts.tools.check_igrf_source_solve import current_flux_balance
    from steady_work import small_trial

    h = small_trial(geometry, 1, longitude_degree=1)
    changed = {
        region: dict(
            g,
            boundaries={
                r: dict(b, coefficients=b["coefficients"].copy())
                for r, b in g["boundaries"].items()
            },
        )
        for region, g in geometry.items()
    }
    # Change flux density alone to isolate the balance correction.
    for b in changed["cap"]["boundaries"].values():
        b["coefficients"][0, 1, 6] += 0.01
    fine, check = prepare.rebuild_trial(h, changed, intervals=2, degree=3, longitude=2)
    Q0, Q = h["coordinates"], fine["coordinates"]
    width = 25
    signs = (-1.0) ** np.arange(4)
    for leg in (0, 1):
        rows = slice((1 + leg) * 4 * width, (2 + leg) * 4 * width)
        np.testing.assert_allclose(
            np.einsum("p,pmk->mk", signs, Q[rows].reshape(4, width, -1)),
            np.einsum("p,pmk->mk", signs, Q0[rows].reshape(4, width, -1)),
            atol=1e-15,
        )
    np.testing.assert_array_equal(Q[12 * width :], Q0[12 * width :])
    balance = current_flux_balance(changed, radial_degree=3, longitude_degree=12)
    np.testing.assert_allclose(balance @ Q, 0, atol=2e-14)
    assert check["carrier_coordinate_change"] > 1e-6
    assert fine["trial_upper_potential_coordinates"].ndim == 1


def test_lower_control_embedding_keeps_currents_and_raw_scalar_change(prepare, geometry, tmp_path):
    """Use the nested control as a guess, not a new FAC constraint."""
    from potential_refinement import refine_regional_trial
    from steady_work import small_trial

    h = small_trial(geometry, 1, longitude_degree=1)
    h["steady"] = np.random.default_rng(907).normal(size=len(h["steady"]))
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    fine = refine_regional_trial(trial, np.array([0.25]), region="cap")
    lower, count = int(trial["upper_interface_start"]), int(fine["upper_interface_start"])
    delta = np.random.default_rng(908).normal(size=count)
    closure = tmp_path / "closure.json"
    parts = closure.with_suffix(".parts")
    parts.mkdir()
    correction = parts / "correction.npz"
    np.savez(correction, correction=delta)
    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, marker=1)
    refiner = Path(refine_regional_trial.__code__.co_filename)
    parent = dict(sha256="fixed parent", geometry=str(geometry_path))
    closure.write_text(
        json.dumps(
            dict(
                complete=True,
                steady_sha256=parent["sha256"],
                provenance={str(p): prepare.digest(p) for p in (geometry_path, refiner)},
                checkpoints={str(correction): prepare.digest(correction)},
                options=dict(region="cap", knots=[0.25]),
            )
        )
    )
    result, paths = prepare.refined_lower_guess(h, parent, closure)
    expected = fine["lower_interface_coordinates"][:, :lower] @ h["steady"][:lower] + delta
    np.testing.assert_allclose(
        result["trial_lower_interface_coordinates"] @ result["steady"][:count],
        expected,
        atol=2e-14,
    )
    np.testing.assert_array_equal(result["steady"][count:], h["steady"][lower:])
    for key in ("current_amplitudes", "coordinates", "lifting", "cap_coordinates"):
        np.testing.assert_array_equal(result[key], h[key])
    assert correction in paths
    with pytest.raises(ValueError, match="exact parent"):
        prepare.refined_lower_guess(h, dict(parent, sha256="other"), closure)
    np.savez(correction, correction=delta + 1)
    with pytest.raises(ValueError, match="Changed lower-control"):
        prepare.refined_lower_guess(h, parent, closure)


def test_steady_upper_block_solve_matches_its_direct_work(prepare, geometry, monkeypatch):
    """Solve the Poisson block and check its physical work."""
    import upper_source_work
    from steady_work import small_trial

    monkeypatch.setattr(upper_source_work, "igrf_snapshot", lambda: dipole)
    h, _ = prepare.rebuild_trial(
        small_trial(geometry, 1, longitude_degree=1), geometry, intervals=2, degree=3, longitude=2
    )
    state = np.random.default_rng(235).normal(size=(len(h["steady"]), 2)) * 1e-6
    rule = (4, 4, 24, 10)
    solved, _ = prepare.equilibrate_upper(h, geometry, state, rule, inverse_degree=3)
    work, loss, drive, _, _ = upper_source_work.upper_boundary_work(
        h, geometry, solved, rule, degree=3
    )
    lo = int(h["trial_upper_interface_start"])
    hi = lo + h["trial_upper_potential_coordinates"].size
    np.testing.assert_allclose(solved[:lo], state[:lo], rtol=0, atol=0)
    np.testing.assert_allclose(solved[hi:], state[hi:], rtol=0, atol=0)
    np.testing.assert_allclose(work[lo:hi], 0, atol=2e-19)
    np.testing.assert_allclose(np.sum(solved * work, axis=0), loss + drive, atol=1e-20)


def test_energy_projection_and_sources_use_the_same_joined_scalar(prepare, geometry):
    """Scalar moments independently check gradients and panel fluxes."""
    from experiments.igrf.surface_scalar import splines
    from kompe import SHBasis
    from magnetic_energy import free_potential_harmonics
    from scripts.tools.check_igrf_currents import OUTER
    from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
    from upper_potential_energy import upper_potential_sources

    trial = dict(
        upper_spline_intervals=3,
        upper_spline_degree=3,
        upper_interface_longitude_degree=2,
        upper_potential_coordinates=np.ones(upper_spline_size(3, 3, 2)),
    )
    amplitudes = np.random.default_rng(88).normal(size=(upper_spline_size(3, 3, 2), 2))
    basis = SHBasis(8, 8, legendre_method="scipy")
    table = chart_quadrature(
        geometry, "upper", order=16, longitudes=48, radial_breakpoints=np.unique(splines(3, 3).t)
    )
    scalar = upper_potential_traces(trial, geometry, table)[0] @ amplitudes
    Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    expected = (Y.T @ (table["weights"][:, None] * scalar)) / (OUTER**2 * norm[:, None])
    actual = free_potential_harmonics(
        trial, geometry, basis, lower=False, order=16, longitudes=48, amplitudes=amplitudes
    )
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    _, _, charge, moments, gradient_moments = upper_potential_sources(
        trial, geometry, basis, order=8, longitudes=48, amplitudes=amplitudes
    )
    np.testing.assert_allclose(moments, gradient_moments, atol=2e-8, rtol=2e-9)
    np.testing.assert_allclose(charge.sum(axis=(0, 1)), 0, atol=2e-12)
    ell = np.asarray(basis.n)
    np.testing.assert_allclose(
        gradient_moments, (ell * (ell + 1) * norm)[:, None] * actual, atol=2e-10
    )


def test_perimeter_and_flux_rules_include_upper_knots(prepare):
    """Convert upper spline knots to the path's mu coordinate."""
    from experiments.igrf.surface_scalar import splines
    from patch_grid import potential_knots

    h = dict(
        trial_lower_interface_intervals=2,
        trial_lower_closed_knots=[0.3],
        trial_lower_cap_knots=[0.4],
        trial_upper_spline_intervals=4,
        trial_upper_spline_degree=5,
    )
    closed, cap = potential_knots(h)
    np.testing.assert_array_equal(closed, [0.3, 0.5])
    upper = np.unique(splines(4, 5).t)[1:-1]
    np.testing.assert_array_equal(cap, np.union1d([0.4, 0.5], np.sin(upper * np.pi / 2)))
    assert np.all((cap > 0) & (cap < 1))


@pytest.mark.parametrize("lower", [False, True])
def test_trace_audit_separates_exact_low_modes_from_unresolved_energy(prepare, geometry, lower):
    """Known harmonics check projection and the energy-tail bound."""
    from kompe import SHBasis
    from potential_trace_check import boundary_trace_check
    from scripts.tools.check_igrf_currents import INNER, OUTER

    basis = SHBasis(6, 6)
    ell = np.asarray(basis.n)
    columns = [np.flatnonzero(ell == n)[0] for n in (1, 4)]
    coefficients = np.eye(len(ell))[:, columns]
    trial = dict(
        lower_potential_harmonics=coefficients,
        lower_potential_harmonic_degree=6,
        lower_interface_intervals=2,
        upper_interface_start=2,
        projection=np.empty((0, 0)),
        upper_potential_degree=6,
        upper_interface_radial_degree=2,
        upper_interface_longitude_degree=3,
        upper_potential_coordinates=np.pad(coefficients, ((0, 28), (0, 0))),
    )
    amplitudes = np.array([[1.0, -0.7], [0.3, 1.2]])
    result, projected, scalar = boundary_trace_check(
        trial, geometry, amplitudes, lower=lower, degrees=[2, 4, 6], order=24, longitudes=48
    )
    np.testing.assert_allclose(projected, coefficients @ amplitudes, atol=2e-10)
    np.testing.assert_allclose(scalar, projected, atol=2e-10)
    n = np.array([1, 4])
    norm = 4 * np.pi / (2 * n + 1)
    multiplier = INNER * n * (n + 1) / (2 * n + 1) if lower else OUTER * n
    exact = amplitudes.T @ ((multiplier * norm)[:, None] * amplitudes)
    for row in result["records"][1:]:
        np.testing.assert_allclose(row["free_magnetic_gram"], exact, atol=2e-9)
        assert max(row["tangential_relative_l2_error"]) < 1e-9
    coarse = result["records"][0]
    retained = np.diag(coarse["free_magnetic_gram"])
    error = (np.diag(exact) - retained) / retained
    assert np.all(error > 0)
    assert np.all(error <= coarse["conditional_energy_tail_bound_relative_to_retained"])


def test_ionospheric_pullback_keeps_covectors_and_work(geometry):
    """Footpoint labels preserve integrals, not Cartesian components."""
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    trial = dict(
        upper_spline_intervals=3,
        upper_spline_degree=3,
        upper_interface_longitude_degree=2,
        upper_potential_coordinates=np.ones(upper_spline_size(3, 3, 2)),
    )
    labels = np.array([[0.02, 0.3, 0], [0.15, 1.3, 0], [0.7, 2.2, 0]])
    upper, Ju = tube_jacobian(geometry["cap"], labels)
    footpoints = labels.copy()
    footpoints[:, 2] = 1
    lower, Ji = tube_jacobian(geometry["cap"], footpoints)
    coefficients = np.random.default_rng(308).normal(size=upper_spline_size(3, 3, 2))
    for leg in (0, 1):
        _, G = upper_potential_traces(
            trial,
            geometry,
            dict(points=upper[:, leg], labels=labels, leg=np.full(len(labels), leg)),
        )
        gradient = G @ coefficients
        covector = np.einsum("pac,pc->pa", Ju[:, :2, leg], gradient)
        a, v = Ji[:, 0, leg], Ji[:, 1, leg]
        area = np.cross(a, v)
        metric = np.sum(area**2, axis=1)
        mapped = (
            np.cross(v, area) * covector[:, :1] + np.cross(area, a) * covector[:, 1:]
        ) / metric[:, None]
        np.testing.assert_allclose(
            np.einsum("pac,pc->pa", Ji[:, :2, leg], mapped), covector, atol=3e-14
        )
        np.testing.assert_allclose(np.einsum("pc,pc->p", lower[:, leg], mapped), 0, atol=3e-13)
        # This pullback is NOT equality of the two Cartesian fields.
        assert np.linalg.norm(mapped - gradient) > 0.1
        # The work-conjugate surface current carries the area Jacobian.
        # Mapping it like the electric covector would change the power.
        components = np.array([[0.4, -0.2], [0.1, 0.7], [-0.8, 0.3]])
        upper_current = np.einsum("pac,pa->pc", Ju[:, :2, leg], components)
        area_upper = np.linalg.norm(np.cross(Ju[:, 0, leg], Ju[:, 1, leg]), axis=1)
        area_inner = np.sqrt(metric)
        inner_current = np.einsum("pac,pa->pc", Ji[:, :2, leg], components)
        inner_current *= (area_upper / area_inner)[:, None]
        np.testing.assert_allclose(
            np.einsum("pc,pc->p", gradient, upper_current) * area_upper,
            np.einsum("pc,pc->p", mapped, inner_current) * area_inner,
            atol=3e-14,
            rtol=2e-14,
        )


def test_harmonic_projection_resolves_test_functions_not_only_native_knots(prepare, geometry):
    """Polar quadrature must not invent high-degree field content."""
    from kompe import SHBasis
    from magnetic_energy import free_potential_harmonics

    trial = dict(
        lower_potential_harmonics=np.eye(3),
        lower_potential_harmonic_degree=1,
        upper_interface_start=3,
        lower_interface_intervals=16,
        projection=np.empty((0, 0)),
    )
    basis = SHBasis(72, 1, legendre_method="scipy")
    ell = np.asarray(basis.n)
    expected = np.zeros((basis.coefficient_count, 3))
    expected[ell == 1] = np.eye(3)
    actual = free_potential_harmonics(trial, geometry, basis, lower=True, order=8, longitudes=32)
    weight = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    relative = np.sqrt(
        np.sum(weight[:, None] * (actual - expected) ** 2, axis=0) / (8 * np.pi / 3)
    )
    assert np.max(relative) < 2e-9
