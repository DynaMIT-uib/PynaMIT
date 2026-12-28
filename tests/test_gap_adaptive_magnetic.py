"""Magnetic work, nesting and the coupled residual iteration."""

import numpy as np
import pytest
from experiments.gap_native.adaptive_magnetic import (
    adaptive_states,
    coupled_columns,
    enrich,
    nested_magnetic,
)
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.current_green import CurrentGreen
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import (
    angular_state,
    angular_system,
    assemble,
    diagnose,
)
from experiments.gap_native.igrf_sweep import projected_solution
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.weak_study import COARSE
from scipy.sparse import block_diag, eye, hstack

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
S = (1 + 2j * np.pi) / 10


@pytest.fixture(scope="module")
def models():
    """Include zero-weight probes and both exterior channels."""
    chart = background("dipole", 12)
    args = dict(
        grid_options("budget"),
        degree=4,
        radial=3,
        order=4,
        rows=18,
        cells=12,
        fast_modes=(2, 1),
        sheet_panels=COARSE,
        regular_current=True,
        sample_apex=RI * np.array([1.2, 3.8]),
        radial_quadrature=7,
        speed=0,
        incoming=smooth_wave,
    )
    edges = np.array([0, 0.11, 0.36, 0.67, 1])
    return tuple(assemble(chart, **args, radial_shells=edges[::stride]) for stride in (1, 2, 4))


@pytest.mark.parametrize("index,stride", [(1, 2), (2, 4)])
def test_parent_work(models, index, stride):
    """Test prolongation against a separate coarse assembly."""
    fine, coarse = models[0], models[index]
    P = nested_magnetic(fine["space"], 4, stride=stride)
    Q = block_diag((P, eye(len(fine["f"]))), format="csc")
    H = Q.T @ fine["H"] @ Q
    np.testing.assert_allclose(H, coarse["H"], atol=2e-10, rtol=2e-10)
    for a, b in zip(fine["legs"], coarse["legs"], strict=True):
        B = a["B"].reshape(-1, P.shape[0]) @ P
        assert np.linalg.norm(B - b["B"].reshape(B.shape)) < 1e-10 * np.linalg.norm(B)


def test_selective_columns(models):
    """Recover omitted feedback with distinct trial and test spaces."""
    model = models[0]
    delay = delays(model)
    A, h = angular_system(model, S, delay)
    P = nested_magnetic(model["space"], 2)
    m = P.shape[0]
    A[:m] /= S
    h[:m] /= S
    columns, rhs = coupled_columns(model, S, delay, P, include_sheet=True, columns=53)
    Q = block_diag((P, eye(len(h) - m)), format="csc")
    np.testing.assert_allclose(rhs, h, atol=1e-9)
    np.testing.assert_allclose(columns, A @ Q, rtol=2e-10, atol=1e-10)


def test_frozen_work_and_galerkin(models):
    """Recover the missing work without using a fine solution."""
    model = models[0]
    delay = delays(model)
    green = CurrentGreen(model)
    A, h = angular_system(model, S, delay)
    m = green.width
    P = nested_magnetic(model["space"], 2)
    hist = []
    for step, z, relative, D in adaptive_states(model, S, delay, 2, steps=8, rtol=1e-9):
        assert np.isrealobj(D)
        state = angular_state(model, S, delay, z)
        diag = diagnose(model, state, S)
        assert diag["error"] < 1e-10
        hist.append(diag["div"] * np.sqrt(diag["magnetic"]))
        np.testing.assert_allclose(relative, hist[-1] / hist[0], rtol=1e-5, atol=1e-9)
        if step in (0, 2, 8):
            Q = block_diag((hstack((P, D)), eye(len(h) - m)), format="csc")
            full = projected_solution(A, h, Q)
            assert np.linalg.norm(full - z) < 2e-7 * np.linalg.norm(full)
            currents = state["current"]
            ray, stream = green.inductance(currents, z[m:])
            minimum = np.vdot(z[m:], stream)
            for x, b, leg in zip(currents, ray, model["legs"], strict=True):
                minimum += np.vdot(x, leg["w"][:, None] * b)
            np.testing.assert_allclose(minimum, diag["magnetic"] - hist[-1] ** 2, rtol=1e-10)
    assert hist[-1] < 0.01 * hist[0]


def test_real_and_full_spaces():
    """Use one direction for real loads and stop at full rank."""
    H = np.diag([1.0, 2.0, 3.0, 4.0])
    A = H + 0.1 * np.ones((4, 4))
    b = np.arange(4.0)
    P = eye(4, format="csc")[:, :1]
    states = list(enrich(H, P, A @ P, b, lambda d: A @ d, steps=5))
    assert states[1][3].shape == (4, 1)
    np.testing.assert_allclose(A @ states[-1][1], b, atol=1e-12)
    for rhs, trial in [(np.zeros(4), P), (b, eye(4))]:
        result = list(enrich(H, trial, A @ trial, rhs, None, steps=3))
        assert len(result) == 1 and result[0][2] == 0


def test_bad_nesting(models):
    """Reject shell means and invalid subdivisions."""
    space = models[0]["space"]
    for degree, stride in [(5, 2), (0, 1), (3, 3), (3, 0)]:
        with pytest.raises(ValueError):
            nested_magnetic(space, degree, stride=stride)
    with pytest.raises(ValueError):
        nested_magnetic({}, 2)


def test_real_laplace_and_zero_drive():
    """Handle a single real phase without a matched exterior."""
    model = assemble(
        background("dipole", 12),
        degree=3,
        radial_shells=4,
        radial_quadrature=3,
        order=3,
        cells=10,
        rows=8,
        light_background=True,
    )
    result = list(adaptive_states(model, 0.2, None, 2, steps=3))
    assert result[1][3].shape[1] == 1
    for leg in model["legs"]:
        leg["f"].fill(0)
    model["f"].fill(0)
    result = list(adaptive_states(model, 0.2, None, 2, steps=3))
    assert len(result) == 1 and result[0][2] == 0


def test_no_complex_trial():
    """Require real bases even at complex frequencies."""
    with pytest.raises(ValueError, match="real magnetic"):
        list(enrich(np.eye(2), np.eye(2, dtype=complex), np.eye(2), np.ones(2), None, steps=1))
