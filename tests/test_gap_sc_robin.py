"""Analytic and discrete controls for the inner magnetic load."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.sc_earth import PROFILES, SPHERE, reflection
from experiments.gap_native.sc_replay import _ground_columns, _project, discretization
from experiments.gap_native.sc_robin import boundary_work, load_earth, robin_increment
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("kind", ["free", "perfect", "layered"])
def test_spherical_sheet(kind):
    """Eliminate the shared trace of a free spherical current."""
    n = np.arange(1, 49)
    g = dict(
        free=np.zeros(48),
        perfect=np.ones(48),
        layered=reflection(0.01 + 0.1j, 48, PROFILES["BC"])[0],
    )[kind]
    norm = 4 * np.pi / (2 * n + 1)
    interior = MU0 * RI * n * norm + robin_increment(n, g)
    exterior = MU0 * RI * (n + 1) * norm
    # Each harmonic has (interior)|u|² + (exterior)|u-χ|².
    effective = interior * exterior / (interior + exterior)
    beta = g * (SPHERE / RI) ** (2 * n + 1)
    target = MU0 * RI * norm * n * (n + 1) / (2 * n + 1) * (1 - beta)
    np.testing.assert_allclose(effective, target, rtol=3e-14)
    assert np.all(effective.real > 0)


def test_boundary_commutes_with_restriction():
    """Cover cap traces, angular selection, cross terms and work."""
    opt = discretization(6, 4, rows=12, cells=8)
    opt.update(vacuum_degree=14, fast_modes=None)
    model = assemble(background("dipole", 16), **opt, order=0, speed=0)
    trial = _ground_columns(model["space"], 3, 2)
    reduced = _project(model, trial)
    u = boundary_work(model, 6, 4)
    v = boundary_work(reduced, 6, 4)
    g = reflection(0.03 + 0.08j, 6, PROFILES["BC"])[0]
    actual = load_earth(reduced, v, g)["H"]
    expected = _project(load_earth(model, u, g), trial)["H"]
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-13)
    np.testing.assert_allclose(actual.T, actual, rtol=2e-13, atol=1e-13)
    np.testing.assert_array_equal(load_earth(model, u, np.zeros(6))["H"], model["H"])
    with pytest.raises(ValueError):
        load_earth(reduced, v, g[:3])
    with pytest.raises(ValueError):
        boundary_work(reduced, 15, 3)


def test_complex_earth_power():
    """Include the imaginary part of the trace in real work."""
    from experiments.gap_native.global_induction import diagnose, solve
    from experiments.gap_native.sc_replay import delays

    opt = discretization(6, 4, rows=12, cells=8)
    opt.update(vacuum_degree=14, fast_modes=None)
    model = assemble(background("dipole", 16), **opt, order=0, speed=100)
    s = 0.03 + 0.08j
    g = reflection(s, 6, PROFILES["BC"])[0]
    loaded = load_earth(model, boundary_work(model, 6, 4), g)
    state = solve(loaded, s, return_time=delays(loaded))
    diag = diagnose(loaded, state, s)
    z = state["z"]
    earth_loss = -s.imag * np.vdot(z, (loaded["H"] - model["H"]) @ z).imag
    assert earth_loss > 1e-3 * abs(diag["wind"])
    assert diag["error"] < 1e-10
