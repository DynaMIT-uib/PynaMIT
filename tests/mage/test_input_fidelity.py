"""The input diagnostic measures electric fields, not only voltages."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid, gauss_legendre_grid
from scripts.tools import check_mage_input as audit
from scripts.tools.check_mage_impedance import fit_reference
from scripts.tools.check_mage_input import potential_electric_field

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def test_voltage_derivative_components_units_and_step_convergence():
    """Differentiate an l=1 voltage with two time amplitudes."""
    grid = SphericalGrid(theta=[25, 65, 120, 155], phi=[17, 70, 153, 291])
    amplitude = np.array([2000, 5000])
    R = 9.5e6

    def potential(theta, phi):
        t, p = np.deg2rad(theta), np.deg2rad(phi)
        return (np.cos(t) + np.sin(t) * np.cos(p))[:, None] * amplitude

    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    expected = np.stack((np.sin(t) - np.cos(t) * np.cos(p), np.sin(p)))[..., None] * amplitude / R
    coarse = potential_electric_field(potential, grid, R, step=1e-3)
    fine = potential_electric_field(potential, grid, R, step=5e-4)
    np.testing.assert_allclose(fine, expected, rtol=5e-8)
    assert np.linalg.norm(coarse - expected) / np.linalg.norm(fine - expected) == pytest.approx(
        4, rel=1e-5
    )


def test_zero_extension_has_no_false_field_away_from_coverage_edge():
    """A continuous clipped voltage has a kink, not a voltage jump."""
    grid = SphericalGrid(theta=[30, 60, 90, 120, 150], phi=25)

    def potential(theta, phi):
        return np.maximum(abs(np.cos(np.deg2rad(theta))) - 0.6, 0)[:, None]

    E = potential_electric_field(potential, grid, 2, step=1e-4)
    np.testing.assert_array_equal(E[:, 1:4], 0)
    np.testing.assert_allclose(E[0, [0, 4], 0], [0.25, -0.25], rtol=2e-9)
    np.testing.assert_array_equal(E[1], 0)


def test_input_audit_reproduces_saved_fit_and_keeps_zero_coverage_explicit(tmp_path, monkeypatch):
    """Synthetic providers exercise the actual fit, load and report."""
    grid = gauss_legendre_grid(8)
    a, R, M = 6.5e6, 9.5e6, -8e15
    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    times = [0.0, 1.3, 4.0]
    amplitude = np.array([2000, 4000, 3000])

    def read_potential(path, steps, theta, phi, **kwargs):
        mu = np.cos(np.deg2rad(theta))
        return dict(
            time_seconds=np.array(times),
            potential=np.maximum(mu**2 - 0.2**2, 0)[:, None] * amplitude,
            potential_coverage=abs(mu) > 0.2,
        )

    cartesian = np.stack((np.zeros_like(t), np.zeros_like(t), np.ones_like(t))) * 1e-8

    @contextmanager
    def magnetic_reader(*args, **kwargs):
        yield SimpleNamespace(
            radial_face_position_m=(
                R * np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
            )[:, None, None],
            radial_face_solid_angle=np.asarray(grid.area_weights)[None, None],
            reconstruct_inner_magnetic_field=lambda step, radial_order: cartesian,
        )

    @contextmanager
    def potential_reader(*args, **kwargs):
        yield SimpleNamespace(
            equatorward_sm_latitude=float(np.rad2deg(np.arccos(np.sqrt(a / R * (1 - 0.2**2))))),
            _interpolators={
                name: SimpleNamespace(_latitude=np.array([1.0]), _latitude_order=np.array([0]))
                for name in ("NORTH", "SOUTH")
            },
            _history=lambda step: (
                {"Potential NORTH": np.zeros((1, 4)), "Potential SOUTH": np.zeros((1, 4))},
                None,
            ),
        )

    monkeypatch.setattr(audit, "GameraBoundaryReader", magnetic_reader)
    monkeypatch.setattr(audit, "_RemixRadialCurrentReader", potential_reader)
    monkeypatch.setattr(audit, "read_remix_boundary", read_potential)
    native = dict(
        inner_radius_m=a,
        outer_radius_m=R,
        dipole_moment_T_m3=M,
        directory=str(tmp_path),
        steps=[0, 1, 2],
        time_seconds=times,
        load_mass_density_kg_m3=1e-18,
        boris_speed_m_s=1e6,
    )
    prepared = tmp_path / "input.json"
    prepared.write_text(json.dumps(dict(native=native, input_degree=4, input_order=1)))
    B = np.stack((np.cos(t), -np.sin(t), np.zeros_like(t)))[..., None] * np.full(3, 1e-8)
    fit = fit_reference(
        SHBasis(4, 1),
        grid,
        read_potential(None, None, grid.theta, grid.phi)["potential"],
        {"linear": B},
    )
    np.savez(
        prepared.with_suffix(".npz"),
        **{
            "input/voltage_coefficients": fit["voltage"],
            "input/tangential_magnetic_coefficients/linear": fit["magnetic"]["linear"],
        },
    )
    output = tmp_path / "audit.json"
    audit.main([str(prepared), "--degrees", "4", "6", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["completed"]
    assert report["coverage"]["zero_extended_area_fraction"] > 0
    for ring in report["coverage"]["boundary_ring"].values():
        np.testing.assert_array_equal(ring["rms_voltage_jump_to_zero_V"], 0)
    base = report["fits"][0]
    assert base["saved_voltage_max_difference_V"] < 1e-10
    assert base["saved_magnetic_max_coefficient_difference_T"] < 1e-22
    assert max(base["constrained_equator_E_theta_max_V_m"]) < 1e-17
    assert max(base["E_fit_rms_V_m"]["zero_extended"]) > 0
    assert len(base["successive_input_drive_jump_rms_V_m"]["global"]) == 2
    for fitted in report["fits"]:
        assert np.all(
            np.array(fitted["gradient_fit_E_error_rms_V_m"]["global"])
            <= np.array(fitted["E_error_vs_proxy_rms_V_m"]["global"]) + 1e-16
        )
