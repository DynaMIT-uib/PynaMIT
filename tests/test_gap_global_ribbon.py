"""Global induction on a split dipole current system."""

import numpy as np
import pytest
from experiments.gap_native.global_ribbon import native, projected_span, split_ribbon
from experiments.gap_native.lower_linkage import ORDERS, RC, RM, shear_linkage
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("m", ORDERS)
def test_energy_and_harmonic_moment(m):
    """Match meridional energy and one solid harmonic moment."""
    span = projected_span(m, 16, RC, RM, nodes=32)
    raw = span["raw"][1, 1]
    expected = shear_linkage(m, 16)
    assert raw == pytest.approx(expected["meridional"], rel=1e-12)
    # The span uses a unit angular norm. The normalized solid harmonic
    # continued to all space has gradient norm squared (2m+1) RM.
    projected = raw - MU0 * span["outer"][0, 1] ** 2 / ((2 * m + 1) * RM)
    assert projected == pytest.approx(expected["one_gradient"], rel=1e-12)
    assert span["H"][1, 1] <= projected
    coarse = projected_span(m, 8, RC, RM, nodes=32)
    np.testing.assert_allclose(span["H"], span["H"].T, atol=1e-13)
    assert np.linalg.eigvalsh(span["H"])[0] > 0
    assert np.linalg.eigvalsh(coarse["H"] - span["H"])[0] >= -1e-13
    if m == 0:
        np.testing.assert_array_equal(span["H"], span["raw"])


@pytest.mark.parametrize("m", ORDERS)
def test_global_cut_pairing(m):
    """Include mutual terms before identifying both currents."""
    full = projected_span(m, 16, RC, RM, nodes=32)["H"]
    split = split_ribbon(m, 16, RC + 0.25 * (RM - RC), nodes=32)
    L, X, U = split["low"], split["cross"], split["high"]
    joint = np.block([[L, X], [X.T, U]])
    assert np.linalg.eigvalsh(joint)[0] > 0
    np.testing.assert_allclose(split["H"], full, atol=2e-12, rtol=1e-12)
    if m:
        assert split["local"][1, 1] > 1.05 * full[1, 1]
        # Lower and upper regions have different profile mixtures.
        assert not np.allclose(X, X.T)
    else:
        np.testing.assert_array_equal(X, np.zeros((3, 3)))


def test_green_vs_native():
    """Check self and mutual terms against the native radial FEM."""
    for m, H in native(8).items():
        full = projected_span(m, 8, RC, RM, nodes=28)["H"]
        assert np.linalg.norm(H - full) < 2e-9 * np.linalg.norm(full)
