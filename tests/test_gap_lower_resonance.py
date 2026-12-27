"""Independent dipole scalar wave equation for loaded lower legs."""

import numpy as np
import pytest
from experiments.gap_native.boris_igrf import RE, RI
from experiments.gap_native.boris_resonance import dipole
from experiments.gap_native.lower_density import mass_density
from experiments.gap_native.lower_resonance import frequencies
from scipy.constants import c, mu_0
from scipy.linalg import eigh_tridiagonal


class CenteredField:
    """Centered dipole in geocentric coordinates."""

    def field_components(self, r, theta, phi):
        """Return radial, south and east components in tesla."""
        B = -31.2e-6 * (RE / r) ** 3
        return 2 * B * np.cos(np.radians(theta)), B * np.sin(np.radians(theta)), np.zeros_like(phi)


@pytest.mark.parametrize("L", [2.4, 3.7])
def test_lower_dipole(L):
    """Compare to uniform stiffness in sine of dipole latitude."""
    chart = dict(ri=RI, phi=np.arange(0.0, 360.0, 90.0), field=CenteredField())
    values = frequencies(chart, L, 1536)
    u = np.linspace(-1.0, 1.0, 8193) * np.sqrt(1 - RI / (RE * L))
    h = u[1] - u[0]
    u = u[1:-1]
    r = L * (1 - u**2)
    for case in ("day", "night"):
        rho = mass_density(L, r, case=case)
        M = (L * RE * h) ** 2 * (mu_0 * rho * r**6 / (31.2e-6) ** 2 + (1 + 3 * u**2) / c**2)
        w2 = eigh_tridiagonal(
            2 / M, -1 / np.sqrt(M[1:] * M[:-1]), select="i", select_range=(0, 0), eigvals_only=True
        )[0]
        np.testing.assert_allclose(values[case], 1e3 * np.sqrt(w2) / (2 * np.pi), rtol=1e-5)
        assert np.all(values[case] < dipole(L, 1.5, c, 1))
