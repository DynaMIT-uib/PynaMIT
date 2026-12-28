"""Check the radial moment, image cancellation and time centering."""

import numpy as np
import pytest
from experiments.gap_native.sc_timing import shell_rates


def test_axial_shell():
    """Uniform radial current coefficient, arbitrary dipole image."""
    r = np.array([1.8, 2.3, 2.4, 4.0])
    t = np.arange(9)[:, None] * 10.0
    # mu0 J_phi / sin(theta) = 3 t^3. The shell produces
    # D = 2 t^3 (r_outer - r). Add a uniform exterior and an image.
    d = 2 * t**3 * (r[-1] - r) + np.sin(t)
    image = t**2 / r**3
    mean_cube = np.diff(t**4, axis=0) / 40 * np.ones_like(r)
    signals = shell_rates(r, 10.0, d + image, d - image / 2, mean_cube, 2 * mean_cube)
    expected = (r[-1] - r[0]) * (6 * t[2:-2, 0] ** 2 + 400)
    np.testing.assert_allclose(signals.magnetic, expected)
    np.testing.assert_allclose(signals.plasma, expected / 3)
    np.testing.assert_allclose(signals.boris, 2 * expected / 3)


@pytest.mark.parametrize("simpson", [True, False])
def test_interior_dipole(simpson):
    """Time varying interior and exterior fields give no shell rate."""
    r = np.array([2.0, 4.0])
    t = np.arange(5)[:, None]
    u = t**4 / r**3
    j = np.zeros_like(u[1:])
    result = shell_rates(r, 1, t + u, t - u / 2, j, j, simpson=simpson)
    np.testing.assert_array_equal(result, np.zeros((3, 1)))


@pytest.mark.parametrize("r, dt, n", [([2, 1], 10, 4), ([1, 2], 0, 4), ([1, 2], 10, 5)])
def test_bad_shell(r, dt, n):
    """Reject bad geometry, cadence and staggered samples."""
    b = np.zeros((5, 2))
    j = np.zeros((n, 2))
    with pytest.raises(ValueError):
        shell_rates(r, dt, b, b, j, j)
