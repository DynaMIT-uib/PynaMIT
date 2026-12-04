"""Fixed-rate work compatibility on a manufactured induction ODE."""

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scripts.tools.observe_scalar_work_closure import boundary_forms, scalar_increment
from scripts.tools.observe_work_defect_voltage import compatible_increments

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

# isort: split
from coupled_time import response_directions
from coupled_work import prepare_boundary
from current_basis import CurrentBasis


@pytest.mark.parametrize("use_direct_inverse", [False, True])
def test_instantaneous_and_integrated_loop_with_hall_work(use_direct_inverse):
    """Compare with a direct solve and independently integrated flux."""
    rng = np.random.default_rng(703)
    A, B = rng.normal(size=(2, 6, 6))
    H = A.T @ A + np.eye(6)
    W = B.T @ B + np.eye(6) + 0.3 * (A - A.T)
    seed = rng.normal(size=6)
    scale = np.arange(1, 7)
    gamma = 1.2
    times = [0, 0.13, 0.7, 2.5]
    trial = list(
        response_directions(H, W, lambda a: np.linalg.solve(W, a), (1 - gamma) * seed, scale, 4)
    )
    V, HV, WV = trial[-2]
    # A non-coordinate observer mixes potential and current components.
    area = rng.normal(size=(2, 6))
    magnetic, load = area @ H, area @ W
    z0 = (scale[:, None] * V).T @ (scale * ((1 - gamma) * seed))
    gen = -np.linalg.solve(V.T @ H @ V, V.T @ W @ V)

    def physical(t):
        return gamma * seed + V @ expm(t * gen) @ z0

    def rate(t):
        return V @ gen @ expm(t * gen) @ z0

    if use_direct_inverse:
        wd = -(H @ rate(0) + W @ (physical(0) - gamma * seed))
        extra = np.linalg.solve(W, wd)
    else:
        extra, wd = trial[-1][0][:, -1], trial[-1][2][:, -1]
    data = compatible_increments(V, HV, WV, extra, wd, scale, seed, np.zeros(6), gamma, times)
    correction = data["increment"]

    def direct(t):
        return -np.linalg.solve(W, H @ rate(t) + W @ (physical(t) - gamma * seed))

    expected = [direct(t) for t in times] + [
        quad_vec(direct, lo, hi)[0] / (hi - lo)
        for lo, hi in zip(times[:-1], times[1:], strict=True)
    ]
    np.testing.assert_allclose(correction, np.column_stack(expected), atol=2e-13)
    np.testing.assert_allclose(data["remaining"], 0, atol=9e-13)
    original = magnetic @ rate(0) + load @ (physical(0) - gamma * seed)
    assert np.linalg.norm(original) > 1e-3
    for i, (lo, hi) in enumerate(zip(times[:-1], times[1:], strict=True)):
        flux_change = magnetic @ (physical(hi) - physical(lo))
        electric_work = quad_vec(lambda t: load @ (physical(t) - gamma * seed), lo, hi)[0]
        np.testing.assert_allclose(
            flux_change + electric_work + (hi - lo) * load @ correction[:, len(times) + i],
            0,
            atol=2e-13,
        )


def test_incompatible_work_direction_is_left_visible():
    """The diagnostic cannot remove a row outside its work span."""
    V = np.eye(3)[:, :1]
    H = np.array([[2.0, 0, 0.5], [0, 1, 0], [0.5, 0, 2.0]])
    W = np.eye(3)
    extra = np.array([0.0, 1.0, 0.0])
    data = compatible_increments(
        V,
        H @ V,
        W @ V,
        extra,
        W @ extra,
        np.ones(3),
        V[:, 0],
        np.array([0.0, 0.0, 0.03]),
        1.2,
        [0, 1],
    )
    np.testing.assert_allclose(data["remaining"], data["raw"] + W @ data["increment"], atol=1e-15)
    np.testing.assert_allclose(data["remaining"][:2], 0, atol=1.0e-15)
    assert np.min(abs(data["remaining"][2])) > 0.03


@pytest.mark.parametrize("upper", [False, True])
def test_scalar_only_correction_matches_independent_full_work_rows(geometry, upper):
    """Do not change a FAC to cancel a prescribed scalar residual."""
    name = "upper" if upper else "lower"
    options = {name + "_source": [4, 3, 28, 8, 3], name + "_scalar": [5, 2, 3]}
    trial = dict(
        lower_interface_intervals=2, lower_closed_knots=[0.37, 0.93], lower_cap_knots=[0.41]
    )
    current = CurrentBasis(geometry, closed=[2, 1], cap=[2, 1], log_order=1, paired_log=True)
    _, ref, Rref, _ = prepare_boundary(
        {"trial_" + k: v for k, v in trial.items()},
        geometry,
        current.coordinates(),
        dipole,
        upper=upper,
        source_rule=options[name + "_source"],
        scalar_rule=options[name + "_scalar"],
    )
    _, form, R, _ = boundary_forms(geometry, dipole, trial, options, upper)
    form.factor(R, rotated=True)
    rng = np.random.default_rng(13)
    expected = rng.normal(size=(*ref.shape, 3))
    expected.reshape(-1, 3)[ref.fixed] = 0
    # Independently generate the source from the actual full boundary
    # operator's metric, load tensor and gradient (not the LU).
    injected = Rref @ ref.gradient(expected, rotated=True)
    free = np.setdiff1d(np.arange(np.prod(ref.shape)), ref.fixed)
    residual = -ref.gradient_work(injected, rotated=True).reshape(-1, 3)[free]
    recovered, remaining = scalar_increment(form, R, residual)
    np.testing.assert_allclose(recovered, expected, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(remaining, 0, atol=3e-11 * np.max(abs(residual)))
