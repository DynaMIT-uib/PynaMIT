"""Cartesian closure checks for the boundary-sensitivity audit.

This CPU Fourier/Laplace benchmark is not curved-model acceptance.
The gap has no inertia; the eliminated exterior can have inertia.
"""

import json

import numpy as np
import pytest
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.check_boundary_response import (
    force_free_gap_response,
    loaded_response_errors,
    main,
)

from pynamit.simulation.electrodynamics.alfven import (
    cold_plasma_half_space_admittance,
    quasistatic_half_space_response_operators,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

pytestmark = pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])


def _curl(value, dz, k):
    """Cartesian Fourier curl, independent of the transfer assembly."""
    dx, dy = 1j * k[0] * value, 1j * k[1] * value
    return np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("frequency", [0.03, 0.02 + 0.3j])
@pytest.mark.parametrize("exterior", ["exact", "constant", "quasistatic"])
def test_loaded_gap_satisfies_volume_equations_both_boundaries_and_energy(
    polarity, frequency, exterior
):
    """Check local equations and integrated power independently."""
    B = polarity * np.array([2.4e-5, -1.8e-5, 4e-5])
    k, density, height = np.array([0.8e-6, 0.6e-6]), 2e-18, 1.3e6
    K = np.linalg.norm(k)
    normal = B / np.linalg.norm(B)
    # The tensor's orthonormal order is (r,theta,phi); here the normal
    # is z, so supply B in (z,x,y) order for the actual Cartesian sheet.
    R = np.asarray(perpendicular_resistance_tensor(0.12, 0.07, normal[[2, 0, 1], None]))[1:, 1:, 0]
    if exterior == "quasistatic":
        magnetic, electric = quasistatic_half_space_response_operators(B, density, k)
        normal_trace = -1j * np.array([-k[1], k[0]]) / frequency
        Y = np.asarray(magnetic(normal_trace) + electric(np.eye(2)))
    else:
        Y = np.asarray(
            cold_plasma_half_space_admittance(
                B, density, k if exterior == "exact" else np.zeros(2), frequency
            ).to_matrix()
        )
    nodes, weights = roots_legendre(32)
    heights = np.r_[0, (nodes + 1) * height / 2, height]
    result = force_free_gap_response(B, k, frequency, height, R, Y, heights=heights)
    E, b, Ez, bz = (result[key] for key in ("electric", "magnetic", "electric_dz", "magnetic_dz"))
    current = _curl(b, bz, k) / MU0
    np.testing.assert_allclose(_curl(E, Ez, k), -frequency * b, rtol=3e-12, atol=2e-20)
    np.testing.assert_allclose(np.einsum("i,zij->zj", normal, E), 0, atol=5e-15)
    np.testing.assert_allclose(1j * k[0] * b[:, 0] + 1j * k[1] * b[:, 1] + bz[:, 2], 0, atol=2e-24)
    alpha = current[:, 2] / B[2]
    np.testing.assert_allclose(current, B[None, :, None] * alpha[:, None], rtol=3e-11, atol=2e-17)
    mapped_alpha = np.exp(-1j * (k @ B[:2]) / B[2] * heights)[:, None] * alpha[0]
    np.testing.assert_allclose(alpha, mapped_alpha, rtol=3e-11, atol=3e-13)
    # The Laplace current rate p*j obeys exactly the same mapping.
    np.testing.assert_allclose(frequency * alpha, frequency * mapped_alpha, rtol=3e-11, atol=1e-13)
    g = np.stack((b[:, 1], -b[:, 0]), axis=1) / MU0
    below = -1j * np.outer(np.array([-k[1], k[0]]) / K, b[0, 2]) / MU0
    sheet = result["sheet_current"]
    np.testing.assert_allclose(sheet, below - g[0], rtol=3e-12, atol=3e-16)
    np.testing.assert_allclose(E[0, :2], R @ sheet + np.eye(2), rtol=3e-12, atol=3e-15)
    np.testing.assert_allclose(g[-1], Y @ E[-1, :2], rtol=3e-12, atol=3e-15)

    drive = np.array([0.8 + 0.2j, -0.6 + 0.3j])
    b, E, g, sheet = (value @ drive for value in (b, E, g, sheet))
    gap_energy = np.sum(weights[:, None] * abs(b[1:-1]) ** 2) * height / (4 * MU0)
    below_energy = abs(b[0, 2]) ** 2 / (2 * MU0 * K)
    upper_power = np.vdot(E[-1, :2], g[-1]).real
    sheet_loss = np.vdot(sheet, R @ sheet).real
    forcing_power = -np.vdot(sheet, drive).real
    np.testing.assert_allclose(
        2 * frequency.real * (gap_energy + below_energy),
        forcing_power - sheet_loss - upper_power,
        rtol=5e-12,
    )
    assert sheet_loss > 0 and upper_power > 0
    assert result["boundary_residual"] < 1e-12


def test_zero_gap_recovers_direct_sheet_and_exterior_matching():
    """Collapsing the gap leaves just the two magnetic traces."""
    B, k, p = np.array([0, 0, 3e-5]), np.array([1e-6, -0.4e-6]), 0.2 + 0.3j
    R = np.array([[0.15, 0.06], [-0.06, 0.15]])
    Y = np.asarray(cold_plasma_half_space_admittance(B, 2e-18, k, p).to_matrix())
    K = np.linalg.norm(k)
    v = np.array([-k[1], k[0]]) / K
    both_sides = Y + K / (MU0 * p) * np.outer(v, v)
    expected = np.linalg.solve(np.eye(2) + R @ both_sides, np.eye(2))
    actual = force_free_gap_response(B, k, p, 0, R, Y, heights=[0])
    np.testing.assert_allclose(actual["electric"][0, :2], expected, rtol=3e-14, atol=1e-16)
    np.testing.assert_allclose(actual["sheet_current"], -both_sides @ expected, rtol=3e-14)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("frequency_direction", [1, 0.1 + 1j])
def test_slow_induction_recovers_the_independent_mapped_potential_solution(
    polarity, frequency_direction
):
    """Recover ordinary potential mapping with the same boundary load.

    For uniform oblique B, Phi(z)=Phi(0)*exp(-i*k.Bt/Bz*z).
    Steady continuity then gives k.(K+Y*Et)=0 at the lower endpoint.
    Combine this with K=R^-1*(Et-drive) and Et parallel to k; neither
    the magnetic transfer matrix nor a finite-frequency result enters
    this independent electrostatic solution. The limiting boundary is
    still the chosen impedance, not a prescribed-FAC condition.
    """
    B = polarity * np.array([2.4e-5, -1.8e-5, 4e-5])
    k, density, height = np.array([0.8e-6, 0.6e-6]), 2e-18, 1.3e6
    speed = np.linalg.norm(B) / np.sqrt(MU0 * density)
    normal = B / np.linalg.norm(B)
    R = np.asarray(perpendicular_resistance_tensor(0.12, 0.07, normal[[2, 0, 1], None]))[1:, 1:, 0]
    # k=0 selects the local, memoryless exterior load used here.
    Y = np.asarray(cold_plasma_half_space_admittance(B, density, [0, 0], 1).to_matrix())
    drive = np.array([0.8 + 0.2j, -0.6 + 0.3j])
    inverse_R = np.linalg.inv(R)
    amplitude = (k @ inverse_R @ drive) / (k @ (inverse_R + Y) @ k)
    parallel_wavenumber = k @ B[:2] / B[2]
    heights = np.linspace(0, height, 5)
    phase = np.exp(-1j * parallel_wavenumber * heights)
    expected_E = phase[:, None] * amplitude * np.r_[k, -parallel_wavenumber]
    expected_K = inverse_R @ (expected_E[0, :2] - drive)
    balance_scale = np.linalg.norm(k) * (
        np.linalg.norm(expected_K) + np.linalg.norm(Y @ expected_E[0, :2])
    )
    assert abs(k @ (expected_K + Y @ expected_E[0, :2])) < 10 * np.finfo(float).eps * balance_scale

    errors, fields = [], []
    # Slow relative to both exterior and resistive magnetic response,
    # not just to propagation at v_A. Here their speeds differ greatly.
    resistive_speed = np.linalg.eigvalsh((R + R.T) / 2).min() / MU0
    slow_rate = min(speed, resistive_speed) * np.linalg.norm(k)
    for epsilon in (1e-2, 1e-3, 1e-4, 1e-5):
        p = epsilon * slow_rate * frequency_direction
        solved = force_free_gap_response(B, k, p, height, R, Y, heights=heights)
        electric = solved["electric"] @ drive
        current = solved["sheet_current"] @ drive
        errors.append(
            max(
                np.linalg.norm(electric - expected_E) / np.linalg.norm(expected_E),
                np.linalg.norm(current - expected_K) / np.linalg.norm(expected_K),
            )
        )
        fields.append(np.linalg.norm(solved["magnetic"] @ drive))
    assert np.all(np.array(errors[1:]) < 0.12 * np.array(errors[:-1]))
    assert errors[-1] < 1e-4
    # A divergent 1/p magnetic response would invalidate this limit.
    assert np.all(np.array(fields[1:]) < 1.1 * np.array(fields[:-1]))


@pytest.mark.parametrize("epsilon", [0.001, 0.1, 1.0])
@pytest.mark.parametrize("exterior", ["exact", "constant", "quasistatic"])
def test_radial_hall_free_sheet_matches_two_scalar_boundary_value_solutions(epsilon, exterior):
    """Check affine shear and hyperbolic magnetic-storage solutions."""
    speed, K, height, eta = 8e5, 1e-6, 1.2e6, 0.15
    p = epsilon * speed * K
    normal_load = {"exact": np.sqrt(1 + epsilon**2), "constant": epsilon, "quasistatic": 1.0}[
        exterior
    ]
    Y = np.diag([epsilon, normal_load]) * K / (MU0 * p)
    result = force_free_gap_response(
        [0, 0, 3e-5], [K, 0], p, height, eta * np.eye(2), Y, heights=[0, height]
    )
    s, c = np.sinh(K * height), np.cosh(K * height)
    traction_ratio = (s + normal_load * c) / (c + normal_load * s)
    sheet_response = np.array(
        [1 / (MU0 * (speed + p * height)), K / (MU0 * p) * (1 + traction_ratio)]
    )
    expected = np.diag(1 / (1 + eta * sheet_response))
    np.testing.assert_allclose(result["electric"][0, :2], expected, rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(
        result["sheet_current"], -sheet_response[:, None] * expected, rtol=2e-13
    )


def test_loaded_audit_preserves_nominal_scales_and_separate_observables(tmp_path):
    """Preserve the existing scale report during the coupled sweep."""
    path = tmp_path / "boundary.json"
    main(["--output", str(path), "--coupled-gap"])
    report = json.loads(path.read_text())
    nominal, loaded = report["nominal"], report["loaded_gap"]
    assert len(nominal["epsilon"]) == len(nominal["degree"]) == 30
    p = np.array(nominal["laplace_frequency_real_s_inv"]) + 1j * np.array(
        nominal["laplace_frequency_imag_s_inv"]
    )
    expected = abs(p) / (
        nominal["alfven_speed_m_s"] * np.array(nominal["wavevector_magnitude_rad_m"])
    )
    np.testing.assert_array_equal(nominal["epsilon"], expected)
    assert len(loaded["cases"]) == 108
    for case in loaded["cases"]:
        assert len(case["samples"]) == len(loaded["epsilon"])
        for sample in case["samples"]:
            assert max(sample["boundary_residual"].values()) < 2e-10
            for method in ("constant", "quasistatic"):
                for observable in ("electric", "current"):
                    assert np.isfinite(sample[method][observable]["worst_output_relative"])


def test_reported_sheet_errors_match_independent_radial_scalar_solutions():
    """Check the error metric against independently solved responses."""
    B, speed, K, height, eta = np.array([0, 0, 3e-5]), 8e5, 1e-6, 1e6, 0.15
    epsilon = 0.01
    p = epsilon * speed * K
    density = np.dot(B, B) / (MU0 * speed**2)
    row = loaded_response_errors(B, density, [K, 0], p, height, eta * np.eye(2))[0]
    s, c = np.sinh(K * height), np.cosh(K * height)
    electric, current = {}, {}
    for name, load in (
        ("exact", np.sqrt(1 + epsilon**2)),
        ("constant", epsilon),
        ("quasistatic", 1),
    ):
        admittance = K / (MU0 * p) * (1 + (s + load * c) / (c + load * s))
        electric[name] = 1 / (1 + eta * admittance)
        current[name] = -admittance * electric[name]
    for name in ("constant", "quasistatic"):
        for quantity, values in (("electric", electric), ("current", current)):
            expected = abs(values[name] / values["exact"] - 1)
            assert row[name][quantity]["gradient_relative_action"] < 1e-13
            np.testing.assert_allclose(
                row[name][quantity]["coexact_relative_action"], expected, rtol=3e-7
            )
            np.testing.assert_allclose(
                row[name][quantity]["worst_output_relative"], expected, rtol=3e-7
            )
