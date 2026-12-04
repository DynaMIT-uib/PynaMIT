"""Analytic data and interface regularity in the approximation audit."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from tests.test_igrf_manufactured_closure import sphere_table

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize(("region", "leg"), [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize(
    ("module", "function", "arguments"),
    [
        ("approximation_check.py", "exact_fields", ()),
        ("remainder_enrichment.py", "remainder_fields", (3,)),
        ("remainder_enrichment.py", "target_fields", ()),
    ],
)
def test_nonpolynomial_targets_have_the_declared_gradients(
    monkeypatch, region, leg, module, function, arguments
):
    """Differentiate the scalar independently of its current."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    function = runpy.run_path(str(path / module))[function]

    def evaluate(table):
        return function(table, *arguments)

    a, v = np.array([0.2, 0.8, 1.3]), np.array([0.7, 2.1, 4.0])

    def table(a, v):
        t = sphere_table(a, v)
        t["region"][:] = region
        t["leg"][:] = leg
        return t

    original = table(a, v)
    current = evaluate(original)[1]
    n = original["points"] / np.linalg.norm(original["points"], axis=1)[:, None]
    gradient = -np.cross(n[..., None], current, axis=1)
    step = 1e-4
    for coordinate in range(2):
        da, dv = step * np.eye(2)[coordinate]
        samples = np.array([evaluate(table(a + k * da, v + k * dv))[0] for k in (-2, -1, 1, 2)])
        derivative = np.einsum("s,spk->pk", [1, -8, 8, -1], samples) / (12 * step)
        np.testing.assert_allclose(
            np.einsum("pc,pck->pk", original["surface_jacobian"][:, coordinate], gradient),
            derivative,
            atol=2e-10,
            rtol=2e-8,
        )


def test_enrichment_adds_the_log_target_but_not_the_variable_remainder(monkeypatch):
    """Distinguish exact reproduction from independent approximation."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "remainder_enrichment.py"))
    table = sphere_table(np.array([0.2, 0.8, 1.3]), np.array([0.7, 2.1, 4.0]))
    table["region"][:] = 0
    table["leg"][:] = 0
    scalar, current = functions["remainder_fields"](table, 2)
    exact_scalar, exact_current = functions["target_fields"](table)
    np.testing.assert_allclose(-32 * scalar[:, 1], exact_scalar[:, 1], atol=2e-15)
    np.testing.assert_allclose(-32 * current[..., 1], exact_current[..., 1], atol=2e-15)
    assert np.ptp(exact_scalar[:, 3] / exact_scalar[:, 1]) > 0.1
    # The unused opposite-leg amplitudes are identically zero here.
    np.testing.assert_array_equal(current[..., 5:], 0)


def test_log_remainder_preserves_leading_transmission_conditions():
    """Keep value, slope and curvature unchanged at the footprint."""
    x = sp.symbols("x", positive=True)
    profile = (1 - x) ** 2 * x**3 * sp.log(x)
    for order in (0, 1, 2):
        assert sp.limit(sp.diff(profile, x, order), x, 0, dir="+") == 0
    for order in (0, 1):
        assert sp.limit(sp.diff(profile, x, order), x, 1) == 0


def test_weighted_green_lifting_leaves_a_real_higher_order_remainder():
    """Leading transmission cancellation is not the whole equation.

    Local flat, axisymmetric example: psi''=-log(x), chi_lift''=
    -kappa(x)*log(x), E_t=-kappa(x)*psi'+chi_lift'. The weighted
    Green lifting cancels the logarithm but leaves -kappa'*psi'.
    A free x^3 log(x) correction is required when kappa varies.
    This is a boundary identity, not a new constitutive assumption.
    """
    x = sp.symbols("x", positive=True)
    k0, k1 = sp.symbols("k0 k1", real=True)
    kappa = k0 + k1 * x
    psi = -(x**2) * sp.log(x) / 2 + 3 * x**2 / 4
    chi_lift = sp.integrate(sp.integrate(-kappa * sp.log(x), x), x)
    residual = sp.simplify(sp.diff(-kappa * psi.diff(x) + chi_lift.diff(x), x))
    assert sp.simplify(residual + k1 * psi.diff(x)) == 0
    correction = sp.integrate(sp.integrate(-residual, x), x)
    assert sp.simplify(correction.diff(x, 2) + residual) == 0
    assert sp.limit(correction, x, 0, dir="+") == 0
    assert sp.limit(correction.diff(x), x, 0, dir="+") == 0
    assert sp.limit(correction.diff(x, 2), x, 0, dir="+") == 0
    assert sp.simplify(correction.expand().coeff(sp.log(x))) == -k1 * x**3 / 6


def test_a_current_work_row_cannot_certify_faraday_or_mapping_alone():
    """Show exactly how a lifting can mix two nonzero defects.

    This periodic-plane identity concerns test fields, not a proposed
    physical solution. For E=-grad(Phi)+J grad(W), K_test=grad(psi)
    +J grad(chi), integration gives -integral(j_test*Phi) minus
    integral(chi*curl(E)). Both terms can be nonzero and cancel.
    Separate potential tests and independent mapping checks matter.
    """
    x, y = sp.symbols("x y", real=True)
    psi = chi = Phi = W = sp.sin(x)
    rotation = sp.Matrix([[0, -1], [1, 0]])

    def gradient(value):
        return sp.Matrix([value.diff(x), value.diff(y)])

    electric = -gradient(Phi) + rotation * gradient(W)
    test = gradient(psi) + rotation * gradient(chi)
    curl = electric[1].diff(x) - electric[0].diff(y)
    j = -(psi.diff(x, 2) + psi.diff(y, 2))
    potential_work = sp.integrate(-j * Phi, (x, 0, 2 * sp.pi), (y, 0, 2 * sp.pi))
    faraday_work = sp.integrate(-chi * curl, (x, 0, 2 * sp.pi), (y, 0, 2 * sp.pi))
    assert potential_work == -2 * sp.pi**2
    assert faraday_work == 2 * sp.pi**2
    assert sp.simplify(test.dot(electric)) == 0
    assert curl == -sp.sin(x)
