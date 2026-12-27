"""Check toroidal dipole inertia at movable lower interfaces."""

import numpy as np
import pytest
from experiments.gap_native.boris_igrf import RE, RI
from experiments.gap_native.lower_density import mass_density
from experiments.gap_native.lower_modes import (
    admittance,
    bounded_current,
    current,
    dipole_weight,
    frequencies,
    grid,
    section,
)
from scipy.constants import mu_0


def test_uniform_string():
    """Compare both terminal currents and five modes with a string."""
    x = np.linspace(-0.7, 0.7, 2401)
    w = np.full_like(x, 65.0)
    parts = [section(x, w)]
    T = np.ptp(x) * np.sqrt(w[0])
    np.testing.assert_allclose(frequencies(parts), 500 * np.arange(1, 6) / T, rtol=2e-6)
    s = 0.021 + 0.33j
    expected = (
        np.array([[np.cosh(s * T), -1], [-1, np.cosh(s * T)]])
        * np.sqrt(w[0])
        / (mu_0 * RE * np.sinh(s * T))
    )
    np.testing.assert_allclose(admittance(parts, s), expected, rtol=3e-6)


def test_terminal_work():
    """Check stored inertial and magnetic work at complex frequency."""
    x = np.linspace(0, 1, 125) ** 1.5
    w = 5 + 15 * x**2
    s = 0.12 + 0.37j
    voltage = np.array([0.7 + 0.23j, -1.0])
    for method in ["empty", 0, 1, 3, "full"]:
        K, M = section(x, w, method)
        A = (K + s**2 * M).toarray()
        trial = np.empty(len(A), complex)
        trial[[0, -1]] = voltage
        trial[1:-1] = np.linalg.solve(A[1:-1, 1:-1], -A[1:-1][:, [0, -1]] @ voltage)
        Y = admittance([(K, M)], s)
        np.testing.assert_allclose(Y, Y.T, atol=5e-12)
        incoming = np.vdot(voltage, Y @ voltage).real
        work = np.vdot(trial, M @ trial + K @ trial / abs(s) ** 2).real * s.real / (mu_0 * RE)
        assert incoming == pytest.approx(work, rel=1e-10)
        correction = Y - admittance([section(x, w, "empty")], s)
        assert np.linalg.eigvalsh(correction.real).min() >= -1e-13


def test_exact_join_asymmetric():
    """Check two unequal legs, including a nonuniform density."""
    x = np.linspace(-0.65, 0.7, 861)
    w = 4 + 13 * (x + 0.32) ** 2
    direct = [section(x, w)]
    legs = [section(x[j : k + 1], w[j : k + 1]) for j, k in [(0, 115), (115, 520), (520, 860)]]
    np.testing.assert_allclose(frequencies(legs), frequencies(direct), rtol=1e-10)
    np.testing.assert_allclose(current(legs, 2.4), current(direct, 2.4), atol=1e-10)


def test_end_mass():
    """Keep the static force and first inertial term independently."""
    x = np.linspace(0, 1, 600)
    K, M = section(x, np.ones_like(x), 0)
    np.testing.assert_allclose(K.toarray(), [[1, -1], [-1, 1]])
    np.testing.assert_allclose(M.toarray(), np.array([[2, 1], [1, 2]]) / 6, atol=1e-6)


def test_dipole_reduction():
    """Check that a line-tied fundamental can hide driven errors."""
    L = 2.4
    u, spans = grid(L, [1.5], 512)
    k = spans[0]
    np.testing.assert_allclose(L * (1 - u[[0, k, -k - 1, -1]] ** 2), [RI / RE, 1.5, 1.5, RI / RE])
    w = dipole_weight(L, u, mass_density(L, L * (1 - u**2)))
    target = [section(u, w)]
    actual = frequencies(target)
    driven = current(target, L)
    upper = section(u[k:-k], w[k:-k])
    errors = {}
    for method in ("empty", 0, 1, 2):
        parts = [
            section(u[: k + 1], w[: k + 1], method),
            upper,
            section(u[-k - 1 :], w[-k - 1 :], method),
        ]
        modes = frequencies(parts)
        relative = np.linalg.norm(current(parts, L) - driven, axis=(1, 2)) / np.linalg.norm(
            driven, axis=(1, 2)
        )
        errors[method] = (modes / actual - 1, relative)
    assert errors["empty"][0][0] < 2e-3
    assert errors["empty"][1][2] > 0.65
    assert errors[0][1][0] > 0.3
    assert errors[1][1].max() < 5e-4
    assert abs(errors[2][0]).max() < 5e-7 and errors[2][1].max() < 5e-8


def test_cut_at_apex():
    """Collapse the exterior and retain the common apex voltage."""
    L = 3.7
    u, _ = grid(L, [1.5], 512)
    w = dipole_weight(L, u, mass_density(L, L * (1 - u**2), case="night"))
    n = len(u) // 2
    target = current([section(u, w)], L)
    errors = []
    for method in ("full", 2, 4):
        pieces = [section(u[: n + 1], w[: n + 1], method), section(u[n:], w[n:], method)]
        errors.append(
            np.linalg.norm(current(pieces, L) - target, axis=(1, 2))
            / np.linalg.norm(target, axis=(1, 2))
        )
    assert errors[0].max() < 1e-9
    assert errors[1][0] > 0.1
    assert errors[2].max() < 4e-4


def test_reduction_error_bound():
    """Check a posteriori bounds on three asymmetric loaded spans."""
    x = np.linspace(-0.74, 0.74, 881)
    w = 100 + 450 * (x + 0.5) ** 2
    periods = np.geomspace(6.0, 50.0, 23)
    reference = current([section(x, w)], 2.8, periods)
    spans = [slice(0, 267), slice(266, 421), slice(420, None)]
    for order in (0, 1, 2, 4):
        compressed = [section(x[j], w[j], order, residual=True) for j in spans]
        estimate, bound = bounded_current(compressed, 2.8, periods)
        independent = current([section(x[j], w[j], order) for j in spans], 2.8, periods)
        np.testing.assert_allclose(estimate, independent, atol=1e-11)
        error = np.linalg.norm(estimate - reference, axis=(1, 2))
        assert np.all(error <= bound + 2e-10)
        assert np.all(bound > 0)
