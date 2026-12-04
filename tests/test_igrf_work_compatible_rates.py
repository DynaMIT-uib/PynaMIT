"""Keep every work row when testing fields at a fixed magnetic rate."""

import numpy as np
import pytest
from scripts.tools.observe_compatible_surface_faraday import state_at_fixed_rate

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_mixed_work_at_fixed_magnetic_rate():
    """Recover mixed currents and retain a known out-of-space load."""
    # Resistive diagonal, skew Hall coupling and unequal units.
    W = np.array([[2, 1, 0], [-1, 2, 0], [0, 0, 3], [2, 1, 3.0]])
    units = np.array([1e-8, 2e4, 0.3])
    true_state = np.array([[2, -1], [3, 4], [0.5, -0.4]])
    magnetic_work = -W @ true_state
    state = state_at_fixed_rate(W * units, magnetic_work)
    np.testing.assert_allclose(units[:, None] * state, true_state, atol=2e-14)
    # Work outside the trial range cannot be balanced by changing state.
    missing = np.array([-1, 0, -1, 1.0])[:, None]
    extra = -magnetic_work + missing
    residual = (W * units) @ state_at_fixed_rate(W * units, extra) + extra
    np.testing.assert_allclose(residual, np.broadcast_to(missing, extra.shape), atol=2e-14)


def test_singular_state_response_is_not_regularized():
    """Reject a missing direction rather than regularizing it."""
    with pytest.raises(ValueError, match="dependent"):
        state_at_fixed_rate(np.array([[1.0, 2], [1, 2], [2, 4]]), np.ones((3, 1)))
