"""Independent physical energy and power checks for the native audit."""

import json
import sys

import numpy as np
import pytest
from kompe import SHBasis, gauss_legendre_grid
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.check_lifted_work import (
    current_phase_energy,
    energy_work_budget,
    lifted_potential_gram,
)
from scripts.tools.check_mage_work import main, potential_gram, sheet_power

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def energy_report():
    """Two samples and independently refined physical power terms."""
    rate = [[-2.0, -3.0]] * 2
    zero = np.zeros((2, 2)).tolist()
    power = np.zeros((4, 2, 2))
    power[0] = -np.asarray(rate)
    return dict(
        completed=True,
        states=["reference", "response"],
        samples=[0, 1],
        boundary=[dict(order=q, power_W=power.tolist()) for q in (1, 2, 3)],
        potential=[
            dict(quadrature_order=q, lift_degree=d, rate_W=rate)
            for q, d in ((1, 3), (2, 3), (3, 1), (3, 2), (3, 3))
        ],
        current=[
            dict(field_degree=d, angular_order=a, radial_order=r, rate_W=zero)
            for d, a, r in (
                (3, 1, 3),
                (3, 2, 3),
                (3, 3, 1),
                (3, 3, 2),
                (3, 3, 3),
                (1, 3, 3),
                (2, 3, 3),
            )
        ],
        balance=dict(residual_W=zero),
    )


def test_energy_budget_keeps_frozen_scales_and_separate_boundary_errors():
    """Opposite boundary errors must not masquerade as precision."""
    report = energy_report()
    for row, error in zip(report["boundary"], (0.002, 0.001, 0), strict=True):
        power = np.asarray(row["power_W"])
        power[0] += error
        power[2] -= error
        row["power_W"] = power.tolist()
    result = energy_work_budget(report, [1, 2])
    np.testing.assert_array_equal(result["residual_W"], 0)
    np.testing.assert_allclose(result["uncertainty_W"], [[0.002, 0.002, 0]] * 2, atol=1e-15)
    assert result["frozen_scales_W"] == [1, 2, 2]
    assert not result["all_checks_pass_for_listed_controls"]


def test_energy_budget_does_not_cancel_independent_energy_errors():
    """Do not cancel potential and current quadrature errors."""
    report = energy_report()
    # Potential and current quadrature errors cancel in the balance,
    # but are measured separately, as required by the work identity.
    for row in report["potential"]:
        if row["quadrature_order"] == 1:
            row["rate_W"] = (np.asarray(row["rate_W"]) + 8e-5).tolist()
    for row in report["current"]:
        if row["angular_order"] == 1:
            row["rate_W"] = (np.asarray(row["rate_W"]) - 8e-5).tolist()
    result = energy_work_budget(report, [1, 1])
    np.testing.assert_allclose(result["uncertainty_W"], [[1.6e-4, 1.6e-4, 0]] * 2, atol=1e-15)
    assert not result["all_checks_pass_for_listed_controls"]


@pytest.mark.parametrize("defect", ["missing_level", "unfinished", "nonfinite", "zero_scale"])
def test_energy_budget_rejects_incomplete_evidence(defect):
    """An incomplete rule or invalid scale cannot produce a pass."""
    report, scales = energy_report(), [1, 2]
    if defect == "missing_level":
        report["current"].pop()
    elif defect == "unfinished":
        report["completed"] = False
    elif defect == "nonfinite":
        report["boundary"][0]["power_W"][0][0][0] = np.nan
    else:
        scales[0] = 0
    with pytest.raises(ValueError):
        energy_work_budget(report, scales)


def test_energy_budget_retains_all_samples_and_both_totals():
    """Qualify the measured controls, not the entire model."""
    result = energy_work_budget(energy_report(), [1, 2])
    assert result["all_checks_pass_for_listed_controls"]
    assert np.asarray(result["passed_for_listed_controls"]).shape == (2, 3)
    assert len(result["controls"]) == 6
    assert "full_model_accepted" not in result


@pytest.mark.parametrize(
    "option", ["--potential-orders", "--current-refinements", "--boundary-orders"]
)
@pytest.mark.parametrize("levels", [[1, 1, 1], [3, 2, 1], [0, 1, 2]])
def test_power_audit_requires_distinct_increasing_refinements(
    option, levels, tmp_path, monkeypatch
):
    """Repeating one quadrature cannot establish zero uncertainty."""
    argv = ["check_mage_work", str(tmp_path / "not-read.npz")]
    for name in ("--potential-orders", "--current-refinements", "--boundary-orders"):
        argv += [name, *map(str, levels if name == option else [1, 2, 3])]
    argv += ["--outer-energy-degree", "8", "--output", str(tmp_path / "not-written.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
    assert not (tmp_path / "not-written.json").exists()


def test_sheet_power_keeps_hall_zero_and_parallel_nullspace():
    """Joule work is etaP*|K cross h|²; Hall does no work."""
    rng = np.random.default_rng(399)
    direction = rng.normal(size=(3, 7))
    direction /= np.linalg.norm(direction, axis=0)
    K = rng.normal(size=(3, 7, 4))
    etaP, etaH = 0.4, 0.7
    pedersen, hall = sheet_power(K, direction, etaP, etaH)
    expected = etaP * np.sum(np.cross(K, direction[..., None], axis=0) ** 2, axis=0)
    np.testing.assert_allclose(pedersen, expected, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(hall, 0, atol=5e-16)
    parallel = direction[..., None] * np.arange(4)
    np.testing.assert_allclose(sheet_power(parallel, direction, etaP, etaH), 0, atol=2e-15)


def test_fractional_refinement_must_change_the_actual_quadrature(tmp_path, monkeypatch):
    """Different factors must give different quadrature rules."""
    checkpoint = tmp_path / "small.npz"
    np.savez(
        checkpoint,
        assembly_metadata_json=json.dumps(
            dict(settings=dict(energy_panels=2, energy_angular=4, energy_radial=2), native={})
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_work",
            str(checkpoint),
            "--potential-orders",
            "4",
            "--current-refinements",
            "1",
            "1.01",
            "1.02",
            "--boundary-orders",
            "4",
            "--outer-energy-degree",
            "8",
            "--output",
            str(tmp_path / "not-written.json"),
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2


@pytest.mark.parametrize("schmidt", [False, True])
def test_complete_potential_energy_matches_solid_harmonic_volume_integral(schmidt):
    """Construct V=c*r^n+d*r^(-n-1), without the normal-field map.

    Normal continuity at a and [V]/a=u give d directly. V(R)/R=v
    fixes c; the lower regular coefficient follows from continuity.
    Include cross terms between three independent physical fields.
    """
    a, R = 1.3, 2.4
    basis = SHBasis(3, 2, schmidt_quasi_normalized=schmidt)
    grid = gauss_legendre_grid(8)
    Y = basis.scalar_evaluation_array(grid)
    gradient = basis.surface_gradient_array(grid)
    n = basis.n[:, None]
    u, v = np.random.default_rng(915).normal(size=(2, basis.coefficient_count, 3))
    d = n / (2 * n + 1) * a ** (n + 2) * u
    c = R ** (1 - n) * (v - d * R ** (-n - 2))
    e = c - (n + 1) / n * d * a ** (-2 * n - 1)
    nodes, weights = roots_legendre(32)
    gram = np.zeros((3, 3))
    for lo, hi in ((0, a), (a, R)):
        for r, dr in zip(lo + (hi - lo) * (nodes + 1) / 2, (hi - lo) * weights / 2, strict=True):
            if hi == a:
                br = -n * e * r ** (n - 1)
                bt = -e * r ** (n - 1)
            else:
                br = -n * c * r ** (n - 1) + (n + 1) * d * r ** (-n - 2)
                bt = -(c * r ** (n - 1) + d * r ** (-n - 2))
            B = np.concatenate(((Y @ br)[None], gradient @ bt))
            gram += r * r * dr / MU0 * np.einsum("cpi,cpj,p->ij", B, B, grid.area_weights)
    norms = np.einsum("pn,p,pn->n", Y, grid.area_weights, Y)
    free_weight = a**3 / MU0 * norms * basis.n * (basis.n + 1) / (2 * basis.n + 1)
    free = u.T @ (free_weight[:, None] * u)
    measured = potential_gram(basis, u, v, free, np.zeros_like(gram), a=a, R=R)
    np.testing.assert_allclose(measured, gram, rtol=2e-13, atol=2e-7)
    if schmidt:
        # Split the same physical field into regional and current-lift
        # contributions. The volume integral above does not know this
        # coordinate split, so it tests all of its mixed energy terms.
        lift = np.random.default_rng(521).normal(size=(2,) + u.shape)
        lower = u - lift[0]
        free_regional = lower.T @ (free_weight[:, None] * lower)
        lifted = lifted_potential_gram(basis.n, lower, v - lift[1], lift, free_regional, a=a, R=R)
        np.testing.assert_allclose(lifted, gram, rtol=3e-13, atol=2e-7)


@pytest.mark.parametrize("order", [1, 2])
def test_current_phase_energy_retains_both_phases_and_sheet_cross_terms(order):
    """The compact quadrature equals the complete Fourier-pair Gram."""
    from kompe.math import take_linear_map
    from scripts.tools.check_gap_reconstruction import continuous_current_energy

    from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis

    a, R = 1.3, 2.4
    currents = DipoleCurrentBasis(1, 2, inner_radius=a, outer_radius=R, dipole_moment=-3.0)
    basis = SHBasis(5, 2)
    raw = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    phases = raw[np.argmax(abs(currents.embedding.to_matrix()), axis=0)]
    positive, negative = (np.flatnonzero(phases == phase) for phase in (order, -order))
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    sine, cosine = (np.flatnonzero(signed == phase) for phase in (-order, order))
    amplitude = np.random.default_rng(321).normal(size=(sine.size, positive.size))

    def poloidal(r):
        # A manufactured solenoidal poloidal flux, zero at both ends.
        r = np.asarray(r)[:, None, None]
        S = (r - a) ** 2 * (R - r) ** 2 * amplitude
        D = 2 * (r - a) * (R - r) * (R + a - 2 * r) * amplitude
        n = np.asarray(basis.n)[sine][None, :, None]
        return n * (n + 1) * S / r**2, D / r

    def full_poloidal(r):
        output = []
        for values in poloidal(r):
            full = np.zeros((len(r), basis.coefficient_count, currents.coefficient_count))
            full[:, sine[:, None], positive] = values
            full[:, cosine[:, None], negative] = -values
            output.append(full)
        return tuple(output)

    edges = np.linspace(a, R, 3)
    options = dict(source_order=16, angular_order=12, radial_order=3)
    compact = current_phase_energy(currents, basis, poloidal, edges, order=order, **options)
    phases = np.r_[phases, currents.orders, currents.orders]
    pairs = [np.flatnonzero(phases == phase) for phase in (order, -order)]
    selected = np.concatenate(pairs)
    complete = continuous_current_energy(
        currents,
        basis,
        full_poloidal,
        edges,
        grazing_orders=currents.orders,
        coefficients=take_linear_map((len(phases),), selected).adjoint(),
        **options,
    )
    count = len(pairs[0])
    np.testing.assert_allclose(complete[:count, :count], compact, rtol=3e-13, atol=2e-7)
    np.testing.assert_allclose(complete[count:, count:], compact, rtol=3e-13, atol=2e-7)
    np.testing.assert_allclose(complete[:count, count:], 0, atol=2e-8)
