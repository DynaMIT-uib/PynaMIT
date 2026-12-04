"""Independent field, interface and energy checks of a transient."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import roots_legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def exact():
    """Load the exact fields without executing the reporting CLI."""
    return runpy.run_path(
        str(
            Path(__file__).parents[1]
            / "docs/validation/igrf_interface_transmission_2026-10-24/manufactured_induction.py"
        )
    )


def test_closed_potential_matches_independent_fourier_sum(exact):
    """Check the closed expression against a decaying Fourier sum."""
    x, z = np.array([-2.1, -0.3, 0.2, 1.4]), np.array([0.2, -0.4, 0.3, -0.2])
    n = np.arange(1, 301)[:, None]
    phase, decay = n * x, np.exp(-n * abs(z))
    reference = [
        (decay * np.sin(phase) / n**2).sum(0),
        (decay * np.cos(phase) / n).sum(0),
        (decay * np.sin(phase) / n).sum(0),
    ]
    np.testing.assert_allclose(exact["potential"](x, z), reference, atol=2e-15, rtol=1e-14)


@pytest.mark.parametrize("below", [False, True])
def test_volume_equations_and_faraday_use_independent_derivatives(exact, below):
    """Differentiate full Cartesian fields, not source formulas."""
    x, z = np.array([-1.2, -0.23, 0.3, 1.4]), np.array([0.2, 0.4, 0.1, 0.7])
    if below:
        z = -z
    time, step = 0.37, 2e-4

    def derivative(dx, dz, dt):
        samples = [
            exact["fields"](
                x + k * step * dx, z + k * step * dz, time + k * step * dt, below=below
            )
            for k in (-2, -1, 1, 2)
        ]
        return np.einsum("k,k...->...", [1, -8, 8, -1], samples) / (12 * step)

    b, E, j = exact["fields"](x, z, time, below=below)
    dx, dz, dt = derivative(1, 0, 0), derivative(0, 1, 0), derivative(0, 0, 1)
    curl_b = np.stack((-dz[0, :, 1], dz[0, :, 0] - dx[0, :, 2], dx[0, :, 1]), -1)
    curl_E = np.stack((-dz[1, :, 1], dz[1, :, 0] - dx[1, :, 2], dx[1, :, 1]), -1)
    np.testing.assert_allclose(dx[0, :, 0] + dz[0, :, 2], 0, atol=1e-10)
    np.testing.assert_allclose(curl_b, j, atol=1e-10)
    np.testing.assert_allclose(dt[0] + curl_E, 0, atol=1e-10)
    np.testing.assert_array_equal(E[:, 2], 0)
    np.testing.assert_array_equal(j[:, :2], 0)
    np.testing.assert_allclose(dz[2], 0, atol=1e-12)
    assert np.linalg.norm(dt[0]) > 0.1


def test_both_boundary_laws_and_sheet_transmission(exact):
    """Check loads and jumps without inferring them from field rates."""
    x, time, depth, p, h, rate = np.array([-2.0, -0.4, 0.3, 1.7]), 0.3, 0.8, 0.4, 0.8, 0.7
    plus, E, _ = exact["fields"](x, 0, time)
    minus, below_E, _ = exact["fields"](x, 0, time, below=True)
    K = np.cross([0, 0, 1], plus - minus)
    np.testing.assert_allclose(E[:, :2], K[:, :2] @ np.array([[p, -h], [h, p]]), atol=1e-15)
    np.testing.assert_array_equal(E, below_E)
    np.testing.assert_array_equal(plus[:, 2], minus[:, 2])
    np.testing.assert_allclose(np.sum(K * E, axis=-1), p * np.sum(K**2, axis=-1), atol=1e-15)

    # A fixed prescribed drive, independent of the numerical amplitude.
    upper_b, upper_E, _ = exact["fields"](x, depth, 0)
    g = -np.cross([0, 0, 1], upper_b)
    drive = upper_E - 1.2 * g
    a = np.exp(-rate * time)
    np.testing.assert_allclose(
        exact["fields"](x, depth, time)[1], 1.2 * a * g + a * drive, atol=1e-15
    )

    # Approach the vertical separating sheet; E's tangential jump
    # vanishes although its normal jump and sheet current do not.
    for epsilon in (1e-4, 1e-6):
        B, E, _ = exact["fields"](np.array([-epsilon, epsilon]), depth / 2, time)
        jump = B[1] - B[0]
        expected_sheet = -2 * np.pi * p * a / h
        assert jump[1] == pytest.approx(expected_sheet, abs=20 * epsilon * abs(np.log(epsilon)))
        np.testing.assert_allclose(np.cross([1, 0, 0], E[1] - E[0]), 0, atol=10 * epsilon)


def test_current_continuity_includes_the_sheet_measure(exact):
    """Integrate ordinary FAC and add the independent sheet current."""
    left, right, time, rate, p, h = -0.6, 0.4, 0.3, 0.7, 0.4, 0.8
    a = np.exp(-rate * time)
    j_integral = sum(
        quad(lambda x: exact["fields"](x, 0.4, time)[2][2], lo, hi, epsabs=1e-11)[0]
        for lo, hi in [(left, 0), (0, right)]
    )
    sheet = -2 * np.pi * p * a / h
    T = exact["fields"](np.array([left, right]), 0.4, time)[0][:, 1]
    np.testing.assert_allclose(j_integral + sheet, T[1] - T[0], atol=2e-13)
    assert abs(j_integral - (T[1] - T[0])) > 1  # Omitting the sheet must fail.


def test_energy_converges_without_cutoff_and_ribbons_include_magnetic_rate(exact):
    """Refine integration without regularizing the physical fields."""
    rows = [exact["check"](q) for q in (12, 24, 48)]
    errors = [abs(r["relative_energy_error"]) for r in rows]
    assert errors[1] < errors[0] / 50
    assert errors[2] < errors[1] / 50
    assert errors[-1] < 1e-9
    assert abs(rows[-1]["relative_energy_balance"]) < 1e-11
    for row in rows:
        assert row["sheet_loss"] > 0 and row["upper_absorbed_power"] > 0
        assert row["upper_outward_power"] == pytest.approx(
            row["upper_absorbed_power"] - row["upper_input_power"], abs=1e-14
        )
        for ribbon in row["ribbons"]:
            assert abs(ribbon["residual"]) < 1e-14
            assert abs(ribbon["flux_rate"]) > 0.01


def test_assembled_one_mode_evolution_recovers_prescribed_transient(exact):
    """Use independent work and volume-energy integrals in the ODE.

    This checks one manufactured mode, NOT the IGRF evolution operator.
    The reference drive is prescribed as exp(-rate*t); it does not
    depend on the computed magnetic amplitude.
    """
    z, w = roots_legendre(48)
    s, weights = (z + 1) / 2, w / 2
    x, weights = np.r_[-np.pi * s**2, np.pi * s**2], np.tile(2 * np.pi * s * weights, 2)
    B, E, _ = exact["fields"](x, 0.8, 0)
    g = -np.cross([0, 0, 1], B)
    drive = E - 1.2 * g
    control = exact["check"](48, time=0)
    H = 2 * control["energy"]
    D = control["sheet_loss"] + control["upper_absorbed_power"]
    f = np.einsum("pc,pc,p->", g, drive, weights)
    generator = np.array([[-D / H, -f / H], [0, -0.7]])
    for time in [0, 0.2, 1, 3]:
        a, reference = expm(time * generator) @ [1, 1]
        np.testing.assert_allclose(a, np.exp(-0.7 * time), atol=2e-10)
        rate = (-D * a - f * reference) / H
        np.testing.assert_allclose(rate, -0.7 * a, atol=2e-10)


def test_logarithmic_interface_coefficient_follows_dynamic_faraday():
    """The local coefficient is a consequence, not an extra load law."""
    x, time, p, h = sp.symbols("x time p h", positive=True)
    a = sp.Function("a")(time)
    # b_z=-a log(x), j_z=a' log(x)/h; R_yx=-h. Thus
    # beta_dot + 2 R_yy chi_log - R_yx j_log = 0 with chi_log=0.
    beta, j_log = -a, sp.diff(a, time) / h
    assert sp.simplify(sp.diff(beta, time) + h * j_log) == 0
    assert sp.diff(beta, time) != 0


def test_logarithmic_curl_is_visible_to_weak_tests_without_an_edge_delta():
    """Retain the logarithm in integration by parts, without a delta.

    chi=(1-x^2)^2 x^2 log|x| has a continuous first derivative.
    Its second derivative is integrable. Splitting at zero adds no
    interface term because both chi and chi' have common zero limits.
    """
    x = sp.symbols("x", positive=True)
    chi = (1 - x * x) ** 2 * x * x * sp.log(x)
    test = (1 - x * x) ** 2
    assert sp.limit(chi, x, 0, dir="+") == 0
    assert sp.limit(sp.diff(chi, x), x, 0, dir="+") == 0
    weak = sp.integrate(sp.diff(test, x) * sp.diff(chi, x), (x, 0, 1)) * 2
    strong = sp.integrate(test * sp.diff(chi, x, 2), (x, 0, 1)) * 2
    assert strong != 0
    assert sp.simplify(weak + strong) == 0


def test_weighted_faraday_integrals_keep_nonzero_curl(monkeypatch):
    """Weak/strong agreement is not permission to report zero curl."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    measure = runpy.run_path(str(directory / "weak_faraday_check.py"))["weak_and_strong"]
    z, w = roots_legendre(16)
    u, v = np.meshgrid(0.45 + 0.25 * z, 0.05 + 0.25 * z, indexing="ij")
    u, v = u.ravel(), v.ravel()
    weights = (w[:, None] * w[None, :] * 0.25**2).ravel()
    xu, xv = np.tile([1, 0, 0], (len(u), 1)), np.tile([0, 1, 0], (len(u), 1))
    E = np.column_stack((np.zeros_like(u), u * u + 0.3 * v, np.zeros_like(u)))
    Eu = np.column_stack((np.zeros_like(u), 2 * u, np.zeros_like(u)))
    Ev = np.tile([0, 0.3, 0], (len(u), 1))
    result = measure(u, v, xu, xv, weights, E, Eu, Ev, (0.2, 0.7, -0.2, 0.3))
    assert result["weighted_curl"] == pytest.approx(0.05625, abs=2e-15)
    assert abs(result["identity_defect"]) < 1e-15
    assert abs(result["normalized_weak_work"]) > 0.01
