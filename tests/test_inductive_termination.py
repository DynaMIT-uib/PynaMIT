"""Evolve a specified curved inductive continuation with existing maps.

This is the exact axisymmetric, Hall-free dipole twist. Three northern
and three southern flux samples end at an explicitly chosen absorber.
An intermediate sphere only partitions the energy; it is not another
load or state. These radii are benchmark inputs, not MAGE defaults.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    identity_linear_map,
    pointwise_component_map,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.induction import prepare_magnetic_correction
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("coordinates", ["physical", "mixed"])
@pytest.mark.parametrize("materialized", [False, True])
def test_curved_storage_composes_with_reference_correction(polarity, coordinates, materialized):
    """Recover the unsplit solution, matching E and magnetic power."""
    xp = get_array_module()
    a, R, termination, moment, speed = 6.5e6, 1.6 * 6.5e6, 2 * 6.5e6, polarity * 8e15, 8e5
    req = a * np.tile([2.2, 3.4, 6.0], 2)
    radii = np.array([a, R, termination])[:, None]
    sine = np.sqrt(radii / req)
    cosine = np.sqrt(1 - radii / req) * np.repeat([1, -1], 3)
    varpi = radii * sine
    B0 = moment / radii**3 * np.stack((2 * cosine, sine, np.zeros_like(sine)))
    B_squared = np.sum(B0**2, axis=0)
    # d|psi| dphi supplies the physical flux integration measure.
    flux_weights = abs(moment) / a * np.tile([0.05, 0.08, 0.04], 2)
    area = flux_weights / abs(B0[0])
    sigma = np.sign(B0[0, 0])
    J_gap = req**2 / abs(moment) * (abs(cosine[0]) - abs(cosine[1]))
    J_ext = req**2 / abs(moment) * (abs(cosine[1]) - abs(cosine[2]))
    J_total = req**2 / abs(moment) * (abs(cosine[0]) - abs(cosine[2]))
    etaP = np.array([[0.1, 0.15, 0.2, 0.12, 0.18, 0.22], [0.3, 0.25, 0.4, 0.24, 0.36, 0.44]])
    sheet_load = etaP * abs(B0[0, 0]) / (MU0 * varpi[0] ** 2 * B_squared[0])
    outgoing_load = speed / (varpi[2] ** 2 * np.sqrt(B_squared[2]))

    # F=C*x is a change of coordinates, not six extra exterior states.
    C = identity_linear_map(6)
    if coordinates == "mixed":
        C = as_linear_map(xp.asarray(np.eye(6) + 0.2 * np.roll(np.eye(6), 1, axis=1)))
    H_gap = C.adjoint() @ diagonal_linear_map(xp.asarray(flux_weights * J_gap / MU0)) @ C
    H_ext = C.adjoint() @ diagonal_linear_map(xp.asarray(flux_weights * J_ext / MU0)) @ C
    H = H_gap + H_ext
    if coordinates == "physical":
        assert H.is_diagonal
    expected_H = np.asarray(C.to_matrix()).T @ np.diag(flux_weights * J_total / MU0)
    expected_H = expected_H @ np.asarray(C.to_matrix())
    np.testing.assert_allclose(H.to_matrix(), expected_H, rtol=3e-14)

    sheet_values = np.stack((-np.diag(1 / (MU0 * varpi[0])), np.zeros((6, 6))))
    K = as_linear_map(xp.asarray(sheet_values), input_shape=(6,)) @ C
    upper_values = np.stack((np.zeros((6, 6)), np.diag(1 / (MU0 * varpi[2])), np.zeros((6, 6))))
    G = as_linear_map(xp.asarray(upper_values), input_shape=(6,)) @ C
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, 6))
    Z = alfven_impedance_operator(
        xp.asarray(B0[:, 2]), xp.asarray(B_squared[2] / (MU0 * speed**2)), normal
    )
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(
            xp.asarray(etaP[1]), 0, xp.asarray(B0[:, 0] / np.sqrt(B_squared[0]))
        )[1:, 1:]
    )
    A, _, drive_rate = magnetic_energy_evolution_operators(
        H,
        K,
        resistance,
        xp.asarray(area[0]),
        boundary_magnetic_load=G,
        boundary_impedance=Z,
        boundary_area_weights=xp.asarray(area[2]),
    )
    decay = (sheet_load[1] + outgoing_load) / J_total
    expected_A = np.linalg.solve(np.asarray(C.to_matrix()), -decay[:, None] * C.to_matrix())
    np.testing.assert_allclose(A(xp.eye(6)), expected_A, rtol=3e-13, atol=1e-16)
    if materialized:
        A = as_linear_map(A.to_matrix())

    # Hold the incoming drive that balanced the OLD ionospheric load.
    # Change only the load, not the reference F or its supplied drive.
    F_ref = np.array([0.01, -0.02, 0.03, -0.015, 0.01, 0.02])
    reference = xp.linalg.solve(C.to_matrix(), xp.asarray(F_ref))
    drive_theta = -(sheet_load[0] + outgoing_load) * F_ref * varpi[2] * abs(B0[0, 2])
    drive = xp.asarray(np.stack((np.zeros(6), drive_theta, np.zeros(6))))
    forcing = drive_rate(drive)
    advance = prepare_magnetic_correction(
        A, forcing, reference, reference_rate=xp.zeros(6), method="exponential"
    )
    times = np.array([0, 1e-5, 0.1, 3, 12, 60])
    correction = xp.concatenate(list(advance(xp.zeros(6), times, batch_size=2)), axis=-1)
    states = reference[:, None] + correction
    F = np.asarray(C(states))
    equilibrium = (sheet_load[0] + outgoing_load) / (sheet_load[1] + outgoing_load) * F_ref
    expected = equilibrium[:, None] + (F_ref - equilibrium)[:, None] * np.exp(
        -decay[:, None] * times
    )
    np.testing.assert_allclose(F, expected, rtol=3e-12, atol=1e-17)
    np.testing.assert_array_equal(correction[:, 0], 0)
    np.testing.assert_allclose(F[:, 0], F_ref, rtol=2e-15, atol=1e-17)
    assert np.linalg.norm(F[:, -1] - F_ref) > 1e-3

    # Reconstruct E at the matching sphere independently from each
    # side. Both the field and its analytic rate use the same FAC map.
    rates = A(states) + forcing[:, None]
    Fdot = np.asarray(C(rates))
    omega_I = sigma[:, None] * sheet_load[1, :, None] * F
    omega_T = sigma[:, None] * (
        (sheet_load[0] + outgoing_load)[:, None] * F_ref[:, None] - outgoing_load[:, None] * F
    )
    omega_M_gap = omega_I + (sigma * J_gap)[:, None] * Fdot
    omega_M_ext = omega_T - (sigma * J_ext)[:, None] * Fdot
    np.testing.assert_allclose(omega_M_gap, omega_M_ext, rtol=3e-12, atol=1e-19)
    E_T = Z(G(states)) + drive[:, :, None]
    np.testing.assert_allclose(
        E_T[1], -omega_T * (varpi[2] * B0[0, 2])[:, None], rtol=3e-12, atol=1e-18
    )
    # The initial magnetic field is continuous, but the new sheet E
    # and Fdot can jump. Their storage correction is finite, not zero.
    np.testing.assert_allclose(
        Fdot[:, 0], (sheet_load[0] - sheet_load[1]) * F_ref / J_total, rtol=3e-12
    )

    scale = (flux_weights / MU0)[:, None]
    entering = np.sum(-sigma[:, None] * omega_M_gap * F * scale, axis=0)
    leaving = np.sum(np.asarray(E_T * G(states)) * area[2, None, :, None], axis=(0, 1))
    stored = np.sum(np.asarray(states * H_ext(rates)), axis=0)
    sheet_power = np.sum(sheet_load[1, :, None] * F**2 * scale, axis=0)
    total_storage = np.sum(np.asarray(states * H(rates)), axis=0)
    np.testing.assert_allclose(entering, stored + leaving, rtol=2e-11, atol=1e-5)
    np.testing.assert_allclose(total_storage, -sheet_power - leaving, rtol=2e-11, atol=1e-5)

    # Merely attaching the terminal load without its inductance is
    # not this same model; the negative control must change the rate.
    missing_storage, _, _ = magnetic_energy_evolution_operators(
        H_gap,
        K,
        resistance,
        xp.asarray(area[0]),
        boundary_magnetic_load=G,
        boundary_impedance=Z,
        boundary_area_weights=xp.asarray(area[2]),
    )
    assert np.linalg.norm(missing_storage.to_matrix() - A.to_matrix()) > 0.1 * np.linalg.norm(
        A.to_matrix()
    )
