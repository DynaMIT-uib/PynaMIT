"""Line-tied frequency checks independent of the event."""

import numpy as np
import pytest
from experiments.gap_native.sc_resonance import frequencies


def straight(count):
    """Make a 10 Earth radius tube with uniform field of 100 nT."""
    return np.array(
        [np.linspace(-5, 5, count), *np.ones((3, count)) * np.array([[6], [100], [1]])]
    )


def test_uniform_tube():
    """Compute in SI, then convert to mHz."""
    speed = 100e-9 / np.sqrt(4e-7 * np.pi * 1.67262192369e-27 * 1e6)
    expected = np.arange(1, 6) * speed * 1000 / (2 * 10 * 6371200)
    np.testing.assert_allclose(frequencies(straight(801), n=5), expected, rtol=2e-5)


def dipole(count):
    """Sample the dipole uniformly in x = sin(latitude)."""
    x = np.linspace(-0.9, 0.9, count)
    f = np.sqrt(1 + 3 * x**2)
    s = 3 * (x * f + np.arcsinh(np.sqrt(3) * x) / np.sqrt(3))
    return np.array([s, 6 * (1 - x**2), 140 * f / (1 - x**2) ** 3, (1 - x**2) ** 1.5])


def test_dipole_convergence():
    """Check second order against the uniform string at exponent 6."""
    expected = np.arange(1, 6) * 140 * 21.812034 * 1000 / (2 * 1.8 * 6 * 6371.2)
    coarse, fine = (frequencies(dipole(k), 6, 5) for k in (201, 401))
    assert np.linalg.norm(fine - expected) < 0.27 * np.linalg.norm(coarse - expected)
    np.testing.assert_allclose(fine, expected, rtol=9e-5)


def test_invariance_and_scaling():
    """Reverse the line, renormalize h and double the field."""
    line = dipole(101)
    expected = frequencies(line)
    reverse = line[:, ::-1] * np.array([-1, 1, 2, 7])[:, None]
    np.testing.assert_allclose(frequencies(reverse), 2 * expected, rtol=1e-10)
    assert (frequencies(line, 3) < expected).all()


@pytest.mark.parametrize("row, value", [(0, -10), (1, 0), (2, np.nan), (3, -1)])
def test_bad_geometry(row, value):
    """Reject nonphysical line data."""
    line = straight(30)
    line[row, 5] = value
    with pytest.raises(ValueError):
        frequencies(line)


def test_too_few_nodes():
    """Reject unresolved modes."""
    with pytest.raises(ValueError):
        frequencies(straight(4), n=3)
