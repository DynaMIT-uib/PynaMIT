"""Manufactured fields for the conditional sheet diagnostic."""

import json

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_normal_trace import (
    conditional_normal_equilibrium,
    divergence_free_electric_trace,
)
from scripts.tools.check_normal_trace import main as check_normal_trace

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("discontinuous", [False, True])
def test_direct_helmholtz_trace_separates_cf_and_df_without_a_latitude_bandlimit(discontinuous):
    """Analytical gradients, including a continuous potential's kink.

    No SH synthesis or analysis supplies the expected answer. Both
    real Fourier phases, the zonal mode and trailing batches are used.
    A kink gives discontinuous E; integration by parts must include
    its distributional curl without finite-difference derivatives.
    """
    centre = 0.37

    def gradient(points):
        th, ph = np.deg2rad(points.theta), np.deg2rad(points.phi)
        s, c = np.sin(th), np.cos(th)
        f = abs(c - centre) if discontinuous else c**3
        df = np.sign(c - centre) if discontinuous else 3 * c**2
        # V = sin(theta)^2*f(cos(theta))*(cos(2phi)+0.4sin(2phi))
        #     +0.3sin(theta)*sin(phi)+0.2cos(theta).
        phase = np.cos(2 * ph) + 0.4 * np.sin(2 * ph)
        return np.stack(
            (
                (2 * s * c * f - s**3 * df) * phase + 0.3 * c * np.sin(ph) - 0.2 * s,
                s * f * (-2 * np.sin(2 * ph) + 0.8 * np.cos(2 * ph)) + 0.3 * np.cos(ph),
            )
        )

    def fields(points):
        grad = gradient(points)
        df = np.stack((-grad[1], grad[0]))
        # Each column has independently chosen CF and DF amplitudes.
        return grad[..., None] * [1.0, -0.4, 0] + df[..., None] * [0, 0.7, -2.0]

    probes = SphericalGrid(theta=[13, 43, 79, 99, 121, 162], phi=[17, 81, 103, 271, 219, 306])
    grad = gradient(probes)
    expected = np.stack((-grad[1], grad[0]))[..., None] * [0, 0.7, -2.0]
    actual = divergence_free_electric_trace(
        fields, probes, max_order=2, quadrature_order=24, cosine_breaks=[centre]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=2e-13)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("polarity", [-1, 1])
def test_conditional_normal_solve_recovers_hall_coupled_fields_without_changing_source(polarity):
    """Recover m=0/1 normal fields with a nonzero electrostatic E.

    Exact potential fields above and below the sheet determine K_q.
    The fixed source current cancels K_q and adds R^-1 E_electrostatic.
    The latter is essential: merely cancelling K_q would not detect a
    reversed Hall sign used consistently on both sides of the solve.
    Frozen source values, not the responding total sheet K, stay fixed.
    """
    a, R, M = 6.5e6, 13e6, polarity * 8e15
    etaP, etaH, voltage = 0.1, 0.03, 1000.0
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    grid = dipole_boundary_grid(currents, 32, 3)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    s, c = np.sin(theta), np.cos(theta)
    # q1=3nT*sin(theta)*cos(phi)+0.7nT*cos(theta), both degree one;
    # q2=-0.4nT*sin(theta)*cos(theta)*sin(phi), degree two.
    grad1 = 1e-9 * np.stack((3 * c * np.cos(phi) - 0.7 * s, -3 * np.sin(phi)))
    grad2 = -0.4e-9 * np.stack(((c**2 - s**2) * np.sin(phi), c * np.cos(phi)))
    gradient_jump = sum(
        (2 * n + 1) / (n * (n + 1) * (1 - (a / R) ** (2 * n + 1))) * grad
        for n, grad in ((1, grad1), (2, grad2))
    )
    normal_current = -np.stack((-gradient_jump[1], gradient_jump[0])) / MU0

    # Phi=voltage*sin(theta)*cos(theta)^3*cos(phi). Differentiate
    # analytically, and simplify R^-1 E before reaching the equator.
    electric = voltage / a * np.stack((c**2 * (3 - 4 * c**2) * np.cos(phi), c**3 * np.sin(phi)))
    d = np.sqrt(1 + 3 * c**2)
    electrostatic_current = (
        voltage
        / (a * (etaP**2 + etaH**2))
        * np.stack(
            (
                d**2
                / 4
                * (
                    etaP * (3 - 4 * c**2) * np.cos(phi)
                    - 2 * etaH * polarity * c**2 / d * np.sin(phi)
                ),
                etaH * polarity * c * d / 2 * (3 - 4 * c**2) * np.cos(phi)
                + etaP * c**3 * np.sin(phi),
            )
        )
    )
    fixed_current = electrostatic_current - normal_current
    original = fixed_current.copy()
    fixed_current.flags.writeable = False
    basis = SHBasis(6, 1)
    q, p, residuals = conditional_normal_equilibrium(
        basis,
        grid,
        fixed_current,
        [2, 4, 6],
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        etaP=etaP,
        etaH=etaH,
    )
    np.testing.assert_array_equal(fixed_current, original)
    assert np.max(residuals) < 2e-14

    probes = SphericalGrid(
        theta=[17, 43, 77, 90, 111, 143, 169], phi=[8, 121, 283, 59, 178, 317, 201]
    )
    th, ph = np.deg2rad(probes.theta), np.deg2rad(probes.phi)
    expected = 1e-9 * (
        3 * np.sin(th) * np.cos(ph) + 0.7 * np.cos(th) - 0.4 * np.sin(th) * np.cos(th) * np.sin(ph)
    )
    actual = basis.scalar_evaluation_operator(probes)(q)
    np.testing.assert_allclose(
        actual, np.broadcast_to(expected[:, None], actual.shape), rtol=2e-11, atol=2e-21
    )

    # All normal resolutions must retain the physical curl-free E,
    # not obtain equilibrium by setting the total electric field zero.
    current = fixed_current[..., None] - basis.rhat_cross_gradient_operator(grid)(p)
    hr = (polarity * 2 * c / d)[:, None]
    recovered_E = np.stack(
        (
            etaP * hr**2 * current[0] + etaH * hr * current[1],
            -etaH * hr * current[0] + etaP * current[1],
        )
    )
    np.testing.assert_allclose(
        recovered_E,
        np.broadcast_to(electric[..., None], recovered_E.shape),
        rtol=2e-11,
        atol=2e-15,
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("saved_edges", [None, [6.5e6, 7e6, 10e6, 13e6]])
def test_normal_trace_cli_reads_explicit_case_spaces_from_partial_report(
    tmp_path, monkeypatch, saved_edges
):
    """Replay the actual cells, including older uniform-only reports."""
    a, R, M = 6.5e6, 13e6, -8e15
    normal = SHBasis(4, 1)
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    state_count = 2 * normal.coefficient_count + currents.coefficient_count + currents.orders.size
    case = {"settings": [4, 1, 6, 3, 8]}
    if saved_edges is not None:
        case["shell_edges_m"] = saved_edges
    projection = DipoleCurrentBasis.projection_operator
    sampled_radii = []

    def record_projection(self, basis, radii, **kwargs):
        sampled_radii.append(radii)
        return projection(self, basis, radii, **kwargs)

    monkeypatch.setattr(DipoleCurrentBasis, "projection_operator", record_projection)
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "completed": False,
                "current_coordinates": DipoleCurrentBasis.coordinate_convention,
                "native": {
                    "inner_radius_m": a,
                    "outer_radius_m": R,
                    "dipole_moment_T_m3": M,
                    "time_seconds": [0.0, 1.0],
                },
                "input_degree": 3,
                "input_order": 1,
                "cases": {"selected": case},
            }
        )
    )
    np.savez(
        source.with_suffix(".npz"),
        **{"selected/linear/reference/state": np.zeros((state_count, 1))},
    )
    output = tmp_path / "normal.json"
    check_normal_trace(
        [
            str(source),
            "--case",
            "selected",
            "--degrees",
            "4",
            "8",
            "--assembly-order",
            "16",
            "--diagnostic-order",
            "8",
            "--pedersen-conductance",
            "4",
            "--hall-conductance",
            "1",
            "--output",
            str(output),
        ]
    )
    result = json.loads(output.read_text())
    assert result["source_case"] == "selected"
    assert result["source_settings"] == [4, 1, 6, 3, 8]
    edges = np.linspace(a, R, 4) if saved_edges is None else np.asarray(saved_edges)
    assert len(sampled_radii) == 1
    np.testing.assert_array_equal(sampled_radii[0], (edges[:-1] + edges[1:]) / 2)
    assert result["fixed_junction_degree"] == 6
    assert result["conductance_S"] == {"pedersen": 4.0, "hall": 1.0}
    for case in result["cases"].values():
        assert case["point_curl_rms_nT_s"] == case["Br_rms_nT"] == case["K_rms_mA_m"] == 0
    assert result["cases"]["4"]["q_difference_from_source_relative"] is None


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("convention", [None, "legendre-v0"])
def test_normal_trace_rejects_unknown_saved_current_coordinates(tmp_path, capsys, convention):
    """Do not reinterpret coefficients saved in another basis."""
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"current_coordinates": convention}))
    with pytest.raises(SystemExit, match="2"):
        check_normal_trace(
            [
                str(source),
                "--case",
                "selected",
                "--degrees",
                "4",
                "8",
                "--assembly-order",
                "16",
                "--diagnostic-order",
                "8",
            ]
        )
    assert "Saved current coordinates are missing or incompatible" in capsys.readouterr().err
