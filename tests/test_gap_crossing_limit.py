"""Physical limits of the two wave edges beside a tied dipole arc."""

import numpy as np
import pytest
from experiments.gap_native import crossing_limit as C
from kompe.constants import MU0

from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def _powers(system, *, band_only):
    """Check both dissipative terms against the full generator work."""
    work = np.array(
        [
            C.harmonic_work(system, m, omega, band_only=band_only)
            for m in (0, 1)
            for omega in (0, 0.1, 1)
        ]
    )
    assert np.all(work > 0)
    np.testing.assert_allclose(work[:, 0] + work[:, 1], work[:, 2], rtol=1e-8)
    return work[:, :2]


def test_vanishing_arc_recovers_the_common_fold():
    """A shrinking ribbon loses its inductance and keeps its load."""
    zero = C.dipole_case(0)
    fold = _powers(zero, band_only=True)
    step = C.step_response(zero)
    errors = []
    for interval in (0.005, 0.001):
        system = C.dipole_case(interval)
        y = C.ribbon_circuit(system)
        tau = system["attrs"]["tau_tie"]
        lower = system["currents"]["current"].transpose(0, 2, 1) @ (system["Q"] @ y)
        np.testing.assert_allclose(lower * C.RI, 0, atol=1e-12)
        # The opposite sheets on a shell at latitude ±x carry
        # cos(longitude) A/rad. The leading angular work is 2πx.
        # Integrating with |dr| ≃ 2 r_c x dx gives the cubic law.
        H = 4 * np.pi / 3 * MU0 * C.RC * tau**3
        assert y @ system["H"] @ y == pytest.approx(H, rel=1e-3, abs=0)
        # Each branch, including its matched cap, has impedance
        # mu0 v_A / m per Fourier amplitude. Integrate cos² over
        # both branches for m = 1.
        D = 2 * np.pi * MU0 * C.SPEED
        assert y @ system["D"] @ y == pytest.approx(D, rel=1e-8)
        harmonic_error = np.max(abs(_powers(system, band_only=True) / fold - 1))
        step_error = np.max(abs(C.step_response(system) / step - 1))
        errors.append(max(harmonic_error, step_error))
    assert errors[1] < 0.1 * errors[0]
    assert errors[1] < 1e-7


def test_last_connector_passes_its_magnetic_constraint_to_the_caps():
    """The cap response persists as the untied band disappears."""
    tied = C.dipole_case(100)
    assert not tied["interface"]["band"].any()
    reference = _powers(tied, band_only=False)
    y = C.ribbon_circuit(tied)
    H = y @ tied["H"] @ y
    errors = []
    for fraction in (2e-4, 2e-5):
        tau = C.TAU_O * (1 - fraction)
        system = C.dipole_case(dipole_arc_length(C.RC, tau) / C.SPEED)
        assert system["interface"]["band"].any()
        y = C.ribbon_circuit(system)
        errors.append(np.max(abs(_powers(system, band_only=False) / reference - 1)))
        assert y @ system["H"] @ y == pytest.approx(H, rel=6 * fraction)
    assert errors[1] < 0.2 * errors[0]
    assert errors[1] < 5e-4
