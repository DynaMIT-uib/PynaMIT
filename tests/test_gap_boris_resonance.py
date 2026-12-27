"""Check the ground-based frequency diagnostic independently."""

import numpy as np
import pytest
from experiments.gap_native.boris_igrf import RE, RI
from experiments.gap_native.boris_resonance import dipole, fundamental, traced
from scipy.constants import c


def test_string():
    """Check the discrete eigenvalue for a uniform line."""
    n = 100
    f = fundamental(np.full(n - 2, 1 / n), np.full(n - 1, 1 / n), np.full(2, 1 / n))
    assert f == pytest.approx(1e3 * n * np.sin(np.pi / (2 * n)) / np.pi, rel=1e-11)


class Dipole:
    """Independent vector field, radial, south and east, in tesla."""

    def field_components(self, r, theta, phi):
        """Evaluate the dipole at geocentric positions."""
        A = -3.12e-5 * (RE / r) ** 3
        return 2 * A * np.cos(np.radians(theta)), A * np.sin(np.radians(theta)), np.zeros_like(phi)


@pytest.mark.parametrize("L", [2.4, 3.7])
def test_resonance_metric(L):
    """Compare traced metric to the dipole equation in sin latitude."""
    chart = dict(ri=RI, phi=np.arange(0.0, 360.0, 45.0), field=Dipole())
    compliance, mass, ends = traced(chart, L, 1.5, 192)
    for speed, ions in [(1e6, 0), (1e6, 1), (c, 1), (c, 2)]:
        inertia = mass[..., 0] / speed**2 + mass[..., 1] * ions
        values = [fundamental(*row) for row in zip(compliance, inertia, ends, strict=True)]
        np.testing.assert_allclose(values, dipole(L, 1.5, speed, ions), rtol=2e-5)
    assert dipole(L, 1.5, 1e6, 1) < dipole(L, 1.5, 1e6, 0)
