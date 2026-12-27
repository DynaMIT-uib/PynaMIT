"""Independent zero-inertia magnetic controls on a dipole."""

import numpy as np
import pytest
from experiments.gap_native.lower_linkage import ORDERS, RC, RM, compare, shear_linkage
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("m", ORDERS)
def test_spherical_energy(m):
    """Integrate the circulation and trial in spherical coordinates."""
    # Integrate over spheres first, setting x = sin(latitude).
    nodes, weights = np.polynomial.legendre.leggauss(36)
    a = np.sqrt(1 - RC / RM)
    edge = a * (nodes + 1) / 2
    radius = RM * (1 - edge**2)
    dr = RM * edge * a * weights
    x = edge[:, None] * nodes
    dxdr = (edge * dr)[:, None] * weights
    q = (1 - RC * (1 - x * x) / radius[:, None]) / a**2
    h = q * q - q
    area = dxdr / (1 - x * x)
    bare = MU0 * np.pi * (1 if m else 2) * np.sum(h * h * area)
    psi = (radius[:, None] * np.sqrt(1 - x * x) / RM) ** m
    overlap = m * np.pi * np.sum(psi * h * area)
    gradient_norm = RM * (2 * m + 1) * np.pi * (weights @ (1 - nodes * nodes) ** m)
    model = shear_linkage(m, 16)
    assert model["meridional"] == pytest.approx(bare, rel=1e-12)
    assert model["one_gradient"] == pytest.approx(
        bare - MU0 * overlap**2 / gradient_norm, rel=1e-12
    )


def test_magnetic_projection():
    """Check the meridional return and the separate voltage problems."""
    models = compare(8)
    assert set(models) == set(ORDERS)
    axis = models[0]
    assert axis["native"] == pytest.approx(axis["meridional"], rel=1e-11)
    assert axis["native"] == pytest.approx(axis["potential_fold"], rel=1e-6)
    for m in ORDERS[1:]:
        case = models[m]
        assert 0 < case["native"] < case["one_gradient"] < case["meridional"]
        # A fold constraint shrinks the test space for the voltage.
        assert 0 < case["potential_fold"] < case["potential_separate"]
