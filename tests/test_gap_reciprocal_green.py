"""Real trials, complex frequencies and a passive Earth."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI
from experiments.gap_native.reciprocal_green import (
    line_trace,
    trace_forces,
    transfer_defect,
    work_weights,
)
from experiments.gap_native.sc_earth import PROFILES, reflection
from experiments.gap_native.sc_robin import robin_increment
from kompe.constants import MU0


def test_match_eliminated_exterior_at_each_order():
    """Eliminate the outer scalar in the original Robin problem."""
    # A scalar perturbation p contributes (n+1)p² outside and
    # n(p+x)² inside for a stream jump x. Apply the original Robin law
    # to the *inside* before minimizing over p.
    n = np.repeat(np.arange(1, 30), 3)
    s = np.array([0.002, 0.003 + 0.13j, 0.003 - 0.13j])
    g = reflection(s, max(n), PROFILES["BC"])
    unit = 4 * np.pi * MU0 * RI / (2 * n + 1)
    outside = (n + 1) * unit
    inside = n * unit + np.array([robin_increment(n, a) for a in g])
    expected = inside - inside**2 / (outside + inside)
    w = work_weights(n, g)
    np.testing.assert_allclose(w, expected, rtol=2e-14)
    np.testing.assert_allclose(w[1].conj(), w[2])
    assert np.min((s[:, None] * w).real) > 0


def test_traces_and_both_mutual_derivatives():
    """Compare the two actions with the assembled matrix."""
    rng = np.random.default_rng(831)
    n = np.arange(1, 12)
    line = rng.normal(size=(11, 5))
    sheet = rng.normal(size=(11, 3))
    np.testing.assert_allclose(line_trace(n, ((n + 1) / (2 * n + 1))[:, None] * line), line)
    g = reflection(0.03 + 0.06j, 11, PROFILES["BC"])[0]
    w = work_weights(n, g)
    a = rng.normal(size=(4, 8)) + 1j * rng.normal(size=(4, 8))
    y, z = trace_forces(line, sheet, w, a[:, :5], a[:, 5:])
    t = np.column_stack((line, sheet))
    h = t.T @ (w[:, None] * t)
    np.testing.assert_allclose(np.column_stack((y, z)), a @ h, atol=1e-12)
    np.testing.assert_allclose(h, h.T, atol=1e-12)
    assert np.linalg.norm(h - h.T.conj()) > 0.01


def test_reallocation_changes_no_physical_trace():
    """Equivalent streams and legs must cancel."""
    rng = np.random.default_rng(91)
    J = rng.normal(size=(12, 3))
    E = rng.normal(size=(7, 3))
    P = np.linalg.pinv(J)
    t = rng.normal(size=(8, 12))
    q = rng.normal(size=(8, 7))
    u = t + transfer_defect(t, q, J, E) @ P
    np.testing.assert_allclose(u @ J, q @ E, atol=1e-13)
    a, b = trace_forces(u, q, work_weights(np.arange(1, 9)), J.T, -E.T)
    np.testing.assert_allclose(a, 0.0, atol=2e-12)
    np.testing.assert_allclose(b, 0.0, atol=2e-12)


@pytest.mark.parametrize("degrees", [[], [0, 1], [1.3], [[1]]])
def test_reject_invalid_band(degrees):
    """Reject nonphysical or malformed degrees."""
    with pytest.raises(ValueError):
        work_weights(degrees)


def test_reject_missing_reflection_degrees():
    """Check the highest reflected harmonic."""
    with pytest.raises(ValueError):
        work_weights([1, 3], np.zeros(2))


def test_zero_flux_gram_removes_interior_and_rejects_earth_twice():
    """Start from a compressed dipole model with known interior work."""
    from experiments.gap_native.global_fields import background
    from experiments.gap_native.global_induction import assemble
    from experiments.gap_native.reciprocal_green import zero_flux_gram
    from experiments.gap_native.sc_replay import _ground_columns, _project, discretization
    from experiments.gap_native.sc_robin import boundary_work, load_earth

    opts = discretization(6, 4, rows=12, cells=8)
    opts.update(vacuum_degree=14, fast_modes=None)
    model = assemble(background("dipole", 16), **opts, order=0, speed=0)
    trial = _ground_columns(model["space"], 3, 2)
    reduced = _project(model, trial)
    upper = zero_flux_gram(reduced)
    np.testing.assert_allclose(upper, trial.T @ zero_flux_gram(model) @ trial, atol=2e-12)
    np.linalg.cholesky(upper)
    loaded = load_earth(reduced, boundary_work(reduced, 6, 4), np.ones(6))
    with pytest.raises(ValueError, match="unloaded"):
        zero_flux_gram(loaded)
