"""Verify the necessary compressive shock inequality."""

import numpy as np
import pytest
from experiments.gap_native.sc_driver import jump_check
from scipy.constants import proton_mass


def test_normal_momentum():
    """A normal compression with constant B saturates the bound."""
    v = np.array([[200.0, 1.0, 2.0], [100.0, 1.0, 2.0]])
    b = np.full((2, 3), 3.0)
    p = [1.0, 1.0 + 2e25 * proton_mass]
    for motion in [0, 123]:
        rise, cap = jump_check([1.0, 2.0], v + motion, b, p)
        assert rise == pytest.approx(cap)
    with pytest.raises(ValueError):
        jump_check([2.0, 1.0], v, b, p)


def test_magnetic_units():
    """Check the magnetic pressure increment of a 10 nT field."""
    rise, cap = jump_check([1.0, 2.0], np.zeros((2, 3)), [[0, 0, 0], [0, 10, 0]], [1.0, 1.0])
    assert rise == pytest.approx(1 / (8 * np.pi))
    assert cap == 0
