"""Mass normalization, dipole chart and profile domains."""

import numpy as np
import pytest
from experiments.gap_native.boris_density import flr_mass_density, mass_density
from scipy.constants import mu_0
from scipy.integrate import quad

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_rpi_density_conversion():
    """Compare radio sounding in cm^-3 with SI mass densities."""
    shell = np.array([2, 2.5, 3])
    n_cm3 = np.array([3081.058895, 1752.064136, 996.322642])
    rho = mass_density(shell, shell)
    np.testing.assert_allclose(rho, n_cm3 * 1.66053907e-21, rtol=1e-8, atol=0)
    lat = 0.5 * np.arccos(1 / np.sqrt(shell))
    r = shell * np.cos(lat) ** 2
    gain = 2 * np.cos(1.01 * np.pi / 4) ** (-0.75)
    result = mass_density(shell[:, None], np.column_stack((shell, r)), ion_mass_amu=[1, 2])
    np.testing.assert_allclose(result / rho[:, None], np.tile([1, gain], (3, 1)), rtol=1e-12)


def test_flr_transit():
    """Check the analytic nonrelativistic transit on a dipole arc."""
    L = 2.5
    angle = np.arccos(np.sqrt(1.5 / L))
    re, b0 = 6371.2e3, 30e-6

    def travel(lat):
        r = L * np.cos(lat) ** 2
        norm = np.sqrt(1 + 3 * np.sin(lat) ** 2)
        b = b0 * norm / r**3
        return re * L * np.cos(lat) * norm * np.sqrt(mu_0 * flr_mass_density(L, r)) / b

    # sqrt(rho) varies as sec^3, leaving cos^4 in the integral.
    moment = 3 * angle / 8 + np.sin(2 * angle) / 4 + np.sin(4 * angle) / 32
    eq = 2660.72506 * 1.66053907e-21
    expected = 2 * moment * L**4 * re * np.sqrt(mu_0 * eq) / b0
    assert quad(travel, -angle, angle)[0] == pytest.approx(expected, rel=1e-8)


def test_density_limits():
    """Require deliberate choices at domain and composition limits."""
    for func in (mass_density, flr_mass_density):
        for shell, r in ((2, 1.2), (1.59, 1.5), (3, 3.05), (np.nan, 2), (4.1, 3)):
            with pytest.raises(ValueError):
                func(shell, r)
    with pytest.raises(ValueError):
        flr_mass_density(3.3, 2.0)
    for mass in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            mass_density(2, 2, ion_mass_amu=mass)
    assert mass_density(1.55, 1.5, extrapolate=True) > 0
