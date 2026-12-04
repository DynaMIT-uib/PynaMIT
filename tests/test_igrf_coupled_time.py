"""Full-state temporal projection versus an independent dense solve."""

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm, solve
from scipy.sparse.linalg import LinearOperator

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_external_rate_uses_receiver_energy_and_full_hall_work():
    """The donor selects a trial, not its governing equation."""
    from scipy.integrate import solve_ivp
    from scripts.tools.solve_coupled_cross_mass import extend_trial, step_coordinates

    H = np.array([[2.0, 0.2, 0.1], [0.2, 1.5, -0.3], [0.1, -0.3, 1.1]])
    W = np.diag([1.0, 2.0, 0.4]) + np.array([[0.0, 1.0, -0.6], [-1.0, 0.0, 0.3], [0.6, -0.3, 0.0]])
    f = np.array([0.5, -0.2, 1.0])
    donor = H + np.diag([0.2, -0.1, 0.4])
    u = solve(donor, f)
    v = np.eye(3)[:, :2]
    U, mass, work = extend_trial(v, H @ v, W @ v, u, W @ u, u @ H @ u, np.array([0.1, 2.0, 0.5]))
    np.testing.assert_allclose(mass, U.T @ H @ U, atol=1e-14)
    np.testing.assert_allclose(work, U.T @ W @ U, atol=1e-14)
    t = np.array([0.0, 0.02, 0.5, 2.0])
    x, dx, xm, dxm = step_coordinates(mass, work, U.T @ f, t)

    # Integrate the original spatial ODE and its running time integral,
    # independently of the reduced generator or its energy basis.
    def physics(time, y):
        return np.r_[solve(H, f - W @ y[:3]), y[:3]]

    y = solve_ivp(
        physics, (t[0], t[-1]), np.zeros(6), t_eval=t, method="DOP853", rtol=2e-13, atol=1e-15
    ).y
    np.testing.assert_allclose(U @ x, y[:3], atol=2e-13)
    np.testing.assert_allclose(
        H @ U @ dx + W @ U @ x, np.broadcast_to(f[:, None], x.shape), atol=2e-13
    )
    np.testing.assert_allclose(U @ xm, np.diff(y[3:]) / np.diff(t), atol=2e-13)
    np.testing.assert_allclose(U @ dxm, np.diff(y[:3]) / np.diff(t), atol=2e-13)


def test_affine_step_can_have_a_zero_decay_mode():
    """A constant load drives linear growth in a neutral mode."""
    from scripts.tools.solve_coupled_cross_mass import step_coordinates

    t = np.array([0.0, 1.0, 4.0])
    z, dz, mean, dmean = step_coordinates(np.array([[2.0]]), np.zeros((1, 1)), np.array([3.0]), t)
    np.testing.assert_allclose(z[0], 1.5 * t)
    np.testing.assert_allclose(mean[0], 0.75 * (t[1:] + t[:-1]))
    np.testing.assert_allclose(dz, 1.5)
    np.testing.assert_allclose(dmean, 1.5)


def test_magnetic_step_preserves_equations_and_power_in_mixed_current_and_potential_units():
    """A unit change preserves Hall work and measured mass asymmetry."""
    from scipy.integrate import solve_ivp
    from scripts.tools.solve_coupled_current_potential import magnetic_step

    energy = np.array([[2.0, 0.5, -0.1], [0.45, 1.0, 0.4], [-0.1, 0.4, 1.5]])
    load = np.array([[0.8, -2, 0.3], [2, 1.3, -0.5], [-0.3, 0.5, 0.25]])
    drive = np.array([1.4, 0.2, -0.8])
    t = np.array([0.0, 0.01, 0.5, 5.0])
    units = np.array([1e-5, 1.0, 3e5])
    mass = energy * np.outer(units, units)
    work = load * np.outer(units, units)
    x, dx, mean, dmean = magnetic_step(mass, work, drive * units, t)

    # Integrate independently in physical units, including the mean.
    def equation(time, y):
        return np.r_[solve(energy, drive - load @ y[:3]), y[:3]]

    exact = solve_ivp(
        equation, (0, t[-1]), np.zeros(6), t_eval=t, method="DOP853", rtol=1e-13, atol=1e-15
    ).y
    np.testing.assert_allclose(units[:, None] * x, exact[:3], atol=2e-13)
    np.testing.assert_allclose(
        (mass @ dx + work @ x) / units[:, None],
        np.broadcast_to(drive[:, None], x.shape),
        atol=2e-13,
    )
    np.testing.assert_allclose(units[:, None] * mean, np.diff(exact[3:]) / np.diff(t), atol=2e-13)
    np.testing.assert_allclose(units[:, None] * dmean, np.diff(exact[:3]) / np.diff(t), atol=2e-13)
    z, dz = exact[:3], solve(energy, drive[:, None] - load @ exact[:3])
    np.testing.assert_allclose(
        np.sum(x * (((mass + mass.T) / 2) @ dx), axis=0),
        np.sum(z * (((energy + energy.T) / 2) @ dz), axis=0),
        atol=2e-13,
    )


def test_equilibrated_hall_load_has_continuous_state_and_correct_rates_and_means():
    """A damped rotation has an analytic complex solution."""
    from scripts.tools.solve_coupled_current_potential import equilibrated_load_step

    t = np.array([0, 0.15, 0.8, 3.0])
    mass = 2 * np.eye(2)
    work = np.array([[1.5, -0.8], [0.8, 1.5]])
    drive = np.array([2.0, -3.0])
    gain = 1.2
    x, dx, mean, pre = equilibrated_load_step(mass, work, drive, t, drive_scale=gain)
    decay = (1.5 + 0.8j) / 2
    start = -(2 - 3j) / (1.5 + 0.8j)
    transient = (1 - gain) * start * np.exp(-decay * t)
    np.testing.assert_allclose(x[0] + 1j * x[1], gain * start + transient, rtol=2e-13)
    np.testing.assert_allclose(dx[0] + 1j * dx[1], -decay * transient, rtol=2e-13)
    expected = gain * start - np.diff(transient) / (decay * np.diff(t))
    np.testing.assert_allclose(mean[0] + 1j * mean[1], expected, rtol=2e-13)
    np.testing.assert_allclose(pre, 0, atol=7e-16)


def test_magnetic_step_does_not_shift_or_truncate_an_invalid_energy():
    """Do not repair a nonpositive magnetic-energy direction."""
    from scripts.tools.solve_coupled_current_potential import magnetic_step

    with pytest.raises(ValueError, match="positive self energy"):
        magnetic_step(np.diag([-1.0, 1.0]), np.eye(2), np.ones(2), [0, 1])
    with pytest.raises(np.linalg.LinAlgError):
        magnetic_step(np.array([[1, 2], [2, 1]]), np.eye(2), np.ones(2), [0, 1])


def test_response_refinement_retains_full_ode_energy_and_reuses_products(monkeypatch):
    """Retain all states and avoid an inner magnetic-mass inverse."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response, response_directions

    rng = np.random.default_rng(4401)
    count = 24
    rotation, _ = np.linalg.qr(rng.normal(size=(count, count)))
    H = (rotation * np.geomspace(0.03, 9, count)) @ rotation.T
    skew = rng.normal(size=(count, count))
    W = np.diag(np.linspace(1, 2, count)) + 0.04 * (skew - skew.T)
    forcing = rng.normal(size=count)
    before, after = solve(W, -forcing), solve(W, -1.2 * forcing)
    initial, scale = before - after, np.geomspace(0.5, 2, count)
    times = np.array([0.0, 0.2, 5.0, 20.0])
    exact = np.column_stack([expm(-t * solve(H, W)) @ initial for t in times])
    products = []

    def mass_action(vector):
        products.append(vector.copy())
        return H @ vector

    mass = LinearOperator(H.shape, dtype=float, matvec=mass_action)

    def solve_work(rhs):
        return solve(W, rhs)

    first = list(response_directions(mass, W, solve_work, initial, scale, 8))[-1]
    assert len(products) == 8
    refined = list(response_directions(mass, W, solve_work, initial, scale, count, prepared=first))
    assert len(products) == count
    errors = []
    for V, HV, WV in (first, refined[7], refined[-1]):
        states, rates, residual, projected_mass, projected_work, rate_work = projected_response(
            V, HV, WV, initial, scale, times
        )
        np.testing.assert_allclose(states[:, 0] + after, before, atol=1e-14)
        np.testing.assert_allclose(residual, H @ rates + W @ states, atol=2e-14)
        np.testing.assert_allclose(rate_work, H @ rates, atol=2e-14)
        np.testing.assert_allclose(V.T @ residual, 0, atol=2e-13)
        # Physical magnetic energy and boundary work use the SAME
        # state/rate, even before the temporal trial has converged.
        np.testing.assert_allclose(
            np.sum(states * (H @ rates + W @ states), axis=0), 0, atol=2e-14
        )
        assert np.linalg.eigvalsh(projected_mass).min() > 0
        assert np.linalg.norm(projected_work - projected_work.T) > 1e-3
        errors.append(np.linalg.norm(states[:, 1:] - exact[:, 1:]))
    assert errors[1] < errors[0] / 10
    assert errors[2] < 1e-12
    assert np.linalg.norm(residual) < 1e-12
    assert len(products) == count  # Times/diagnostics reused prepared products.


def test_invariant_response_space_stops_without_changing_the_equation(monkeypatch):
    """A resolved single decay needs no additional direction."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response, response_directions

    H, W = np.diag([2.0, 5.0]), np.eye(2)
    initial, scale = np.array([1.0, 0.0]), np.ones(2)
    trials = list(response_directions(H, W, lambda x: x, initial, scale, 2))
    assert len(trials) == 1
    states, _, residual, _, _, _ = projected_response(*trials[0], initial, scale, [0, 3])
    np.testing.assert_allclose(states, [[1, np.exp(-1.5)], [0, 0]], atol=1e-15)
    np.testing.assert_allclose(residual, 0, atol=1e-15)


def test_inverse_krylov_defect_has_the_last_rate_time_profile(monkeypatch):
    """Explain the temporal defect without correcting or hiding it.

    W^-1 H V = V T + v_next h e_last.T implies that the full
    Galerkin defect is a fixed spatial vector times zdot_last.
    This identity concerns the ODE approximation, not Faraday accuracy.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response, response_directions

    rng = np.random.default_rng(4402)
    count = 18
    A = rng.normal(size=(count, count))
    H = A.T @ A + np.eye(count)
    skew = rng.normal(size=(count, count))
    W = np.diag(np.linspace(1, 2, count)) + 0.08 * (skew - skew.T)
    initial, scale = rng.normal(size=count), np.geomspace(0.5, 2, count)
    V, HV, WV = list(response_directions(H, W, lambda x: solve(W, x), initial, scale, 5))[-1]
    _, rates, residual, *_ = projected_response(V, HV, WV, initial, scale, [0, 0.5, 5, 20])
    reduced_rates = (scale[:, None] * V).T @ (scale[:, None] * rates)
    profile = reduced_rates[-1] / np.linalg.norm(reduced_rates[-1])
    assert np.linalg.norm(residual) > 1e-3  # Deliberately unresolved.
    remainder = residual - (residual @ profile)[:, None] * profile
    assert np.linalg.norm(remainder) / np.linalg.norm(residual) < 3e-12


def test_time_projection_rejects_indefinite_mass_instead_of_repairing_it(monkeypatch):
    """Reject a deficient mass rather than manufacture a trajectory."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response

    V = np.eye(2)
    with pytest.raises(ArithmeticError, match="not positive"):
        projected_response(V, np.diag([1.0, -0.1]), V, np.ones(2), np.ones(2), [0, 1])


def test_fast_modes_require_rate_refinement_without_changing_initial_state(
    monkeypatch, record_property
):
    """Separate initial continuity from initial-rate convergence."""
    import json

    from scipy.sparse.linalg import aslinearoperator

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response, response_directions

    n = np.arange(1, 513, dtype=float)
    H, W = aslinearoperator(np.diag(1 / n)), aslinearoperator(np.eye(len(n)))
    initial, scale, times = 1 / n**2, np.ones(len(n)), np.array([0.0, 0.01, 0.5, 5.0])
    exact = initial[:, None] * np.exp(-n[:, None] * times)
    exact_rate = -n[:, None] * exact
    rows = []
    for V, HV, WV in response_directions(H, W, lambda rhs: rhs, initial, scale, 48):
        if V.shape[1] not in (8, 16, 32, 48):
            continue
        states, rates, residual, *_ = projected_response(V, HV, WV, initial, scale, times)
        np.testing.assert_allclose(states[:, 0], initial, atol=3e-16)
        rows.append(
            dict(
                dimension=V.shape[1],
                state_error=np.linalg.norm(states - exact, axis=0).tolist(),
                rate_error=np.linalg.norm(rates - exact_rate, axis=0).tolist(),
                relative_residual=(
                    np.linalg.norm(residual, axis=0) / np.linalg.norm(initial)
                ).tolist(),
            )
        )
    rate_errors = np.array([r["rate_error"] for r in rows])
    assert np.all(rate_errors[1:, 0] < rate_errors[:-1, 0] / 5)
    assert rows[-1]["relative_residual"][0] < 1e-9
    # Later-time accuracy must not be used to certify the initial rate.
    assert rows[1]["relative_residual"][0] > 1e-5
    assert rows[1]["relative_residual"][2] < 1e-7
    record_property("analytic_modal_refinement", json.dumps(rows))


@pytest.mark.parametrize("transpose", [False, True])
def test_energy_check_uses_quadratic_form_without_changing_raw_evolution(monkeypatch, transpose):
    """A matrix triangle is neither its energy nor its evolution."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from coupled_time import projected_response

    V = np.eye(2)
    mass = np.array([[1.0, 3.0], [-3.0, 1.0]])
    if transpose:
        mass = mass.T
    initial, times = np.array([1.0, -0.3]), np.array([0.0, 0.2, 1.0])
    values, rates, residual, raw, _, _ = projected_response(V, mass, V, initial, np.ones(2), times)
    exact = np.column_stack([expm(-t * solve(mass, V)) @ initial for t in times])
    np.testing.assert_array_equal(raw, mass)
    np.testing.assert_allclose(values, exact, atol=2e-15)
    np.testing.assert_allclose(mass @ rates + values, 0, atol=2e-15)
    np.testing.assert_allclose(residual, 0, atol=2e-15)
    # Either isolated triangle can conceal a negative-energy direction.
    indefinite = np.array([[1.0, 4.0], [0.0, 1.0]])
    if transpose:
        indefinite = indefinite.T
    with pytest.raises(ArithmeticError, match="not positive"):
        projected_response(V, indefinite, V, initial, np.ones(2), times)
