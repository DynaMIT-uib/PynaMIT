"""IGRF current labels and distributional interface conditions.

These are source-space tests, not acceptance of a loaded IGRF solution.
The SciPy traces are prepared once; portable maps reuse their arrays.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context, get_array_module, get_backend
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_field import nonuniform_current
from scripts.tools.check_igrf_currents import (
    INNER,
    OUTER,
    apex_chart,
    cap_balance,
    chart_checks,
    connectivity_check,
    current_arrays,
    source_history,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator


@pytest.fixture(scope="module")
def separator_charts():
    """Prepare both legs and independently refine chart derivatives."""
    with backend_context("numpy"):
        field = igrf_snapshot()
        nodes, weights = roots_legendre(20)
        fractions = np.r_[0, (nodes + 1) / 2, 1]
        charts = [
            [
                apex_chart(field, OUTER, np.deg2rad(15), direction, fractions, step=step)
                for step in (1e-3, 5e-4, 2.5e-4)
            ]
            for direction in (-1, 1)
        ]
    return charts, np.r_[0, weights / 2, 0]


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_actual_igrf_separator_flux_and_weak_current_converge(separator_charts):
    """Flux, sheet Ampere and weak divergence use independent traces."""
    charts, weights = separator_charts
    for leg in charts:
        checks = [chart_checks(chart, weights) for chart in leg]
        for name in (
            "flux_relative_error",
            "volume_weak_relative_error",
            "sheet_weak_relative_error",
            "ampere_jump_relative_error",
            "magnetic_tangency_relative_error",
        ):
            errors = [item[name] for item in checks]
            assert errors[-1] < 1e-5, (name, errors)
            np.testing.assert_allclose(np.array(errors[1:]) / errors[:-1], 0.25, rtol=0.025)
        assert checks[-1]["normal_jump_relative_error"] < 1e-14
        # This snapshot's coordinates are substantially nonorthogonal.
        # An Ampere primitive is NOT a divergence-free magnetic jump.
        assert checks[-1]["uncorrected_primitive_normal_jump"] > 0.1
        assert checks[-1]["geographic_longitude_negative_control"] > 1e-4
        chart = leg[-1]
        np.testing.assert_allclose(
            np.linalg.norm(chart["positions"][[0, -1]], axis=1), [OUTER, INNER], rtol=1e-12
        )
        assert np.all(np.linalg.norm(chart["positions"][1:], axis=1) < OUTER)


def test_nonuniform_current_and_rate_use_cached_linear_maps(separator_charts):
    """A time-dependent FAC is not quietly treated as constant alpha."""
    xp = get_array_module()
    chart = separator_charts[0][0][-1]
    with backend_context("numpy"):
        arrays = current_arrays(chart)
    maps = [as_linear_map(xp.asarray(array), input_shape=(array.shape[-1],)) for array in arrays]

    def evaluate(alpha, sigma):
        return maps[0](alpha), maps[1](sigma), maps[2](sigma)

    if get_backend() == "jax":
        from jax import jit

        evaluate = jit(evaluate)
    for time in (0.0, 0.7, 1.8):
        alpha, alpha_dot, sigma, sigma_dot = source_history(time)
        jdot, Kdot, bjump_dot = evaluate(xp.asarray(alpha_dot), xp.asarray(sigma_dot))
        assert np.linalg.norm(jdot) > 0.01
        assert np.linalg.norm(Kdot) > 0.01
        step = 1e-4
        minus, plus = source_history(time - step), source_history(time + step)
        earlier = evaluate(xp.asarray(minus[0]), xp.asarray(minus[2]))
        later = evaluate(xp.asarray(plus[0]), xp.asarray(plus[2]))
        for rate, left, right in zip((jdot, Kdot, bjump_dot), earlier, later, strict=True):
            np.testing.assert_allclose(rate, (right - left) / (2 * step), rtol=3e-8, atol=3e-10)
        normal = chart["gradients"][:, 0]
        normal = normal / np.linalg.norm(normal, axis=1)[:, None]
        np.testing.assert_allclose(np.cross(normal, bjump_dot), Kdot, rtol=1e-6, atol=1e-9)
    # Backends and materialization preserve operator shape and units.
    for array, linear_map in zip(arrays, maps, strict=True):
        np.testing.assert_allclose(linear_map.to_array(), array, rtol=1e-14, atol=1e-14)
        assert linear_map.output_shape == array.shape[:-1]


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_volume_jump_is_not_a_sheet_and_half_sheets_need_junction_balance(separator_charts):
    """Distinguish jump(j), delta current and line-current imbalance."""
    legs, _ = separator_charts
    for refinements in legs:
        chart = refinements[-1]
        # Different finite alpha values on either side of the magnetic
        # separator cause no surface divergence: n.[j] = 0.
        normal = chart["geometric_normal"]
        current_jump = (1.3 - (-0.7)) * chart["field"]
        defect = np.sum(normal * current_jump, axis=1)
        assert np.max(abs(defect) / np.linalg.norm(current_jump, axis=1)) < 1e-5
    # Current carried to the common apex by one sheet leg must leave on
    # the other, unless an explicit boundary line-current return exists.
    # The conormal comes from surface geometry, not Br (which is 0).
    currents = []
    for refinements in legs:
        chart = refinements[-1]
        _, sheet, _ = current_arrays(chart)
        tangent_v = chart["frame"][0, :, 1]
        tangent_s = chart["frame"][0, :, 2]
        conormal = -(tangent_s - tangent_v * (tangent_v @ tangent_s) / (tangent_v @ tangent_v))
        conormal /= np.linalg.norm(conormal)
        currents.append(conormal @ sheet[0, :, 0] * np.linalg.norm(tangent_v))
    assert abs(sum(currents)) < 1e-10 * max(abs(value) for value in currents)
    assert abs(currents[0] + 1.3 * currents[1]) > 0.1 * abs(currents[0])


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_closed_and_cap_segments_approach_the_same_separator():
    """Connectivity changes but the limiting footprints agree."""
    with backend_context("numpy"):
        results = connectivity_check(igrf_snapshot(), np.deg2rad(110))
    for result in results:
        assert result["closed_outer_crossings"] == [0, 0]
        np.testing.assert_allclose(result["cap_upper_radii"], OUTER, atol=2e-12)
    excluded = np.array([item["excluded_arc_length"] for item in results])
    distance = np.array([item["footprint_distances"] for item in results])
    # Offset decreases by four: footprint shift is linear in offset;
    # the omitted apex arc shrinks as sqrt(offset), not the whole leg.
    np.testing.assert_allclose(excluded[1:] / excluded[:-1], 0.5, rtol=0.01)
    np.testing.assert_allclose(distance[1:] / distance[:-1], 0.25, rtol=0.025)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_igrf_cap_balance_is_explicit_not_hidden_in_a_solver():
    """Independent cap currents obey a global Ampere constraint."""
    with backend_context("numpy"):
        field = igrf_snapshot()
        coarse = cap_balance(field, 3, 12)
        middle = cap_balance(field, 5, 24)
        fine = cap_balance(field, 7, 48)
    assert np.linalg.norm(middle - fine) / np.linalg.norm(fine) < 1e-6
    assert np.linalg.norm(middle - fine) < 0.001 * np.linalg.norm(coarse - middle)
    np.testing.assert_array_equal(fine[:3], -fine[3:])
    common = np.array([0.3, 0.2, -0.1])
    assert abs(fine @ np.r_[common, common]) < 1e-16
    unbalanced = np.array([1, 0, 0, 0, 0, 0])
    assert abs(fine @ unbalanced) > 0.1
    # An explicit zero-net mode in ONE cap, with its return FAC in the
    # same belt: an explicit constraint, not a pseudoinverse applied to
    # a supposedly unconstrained solution.
    balanced = np.array([-fine[1] / fine[0], 1, 0, 0, 0, 0])
    assert abs(fine @ balanced) < 1e-16


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_nonuniform_fac_transport_and_divergence_use_actual_igrf(separator_charts):
    """Inverse tracing and Cartesian divergence independently agree."""
    positions = np.concatenate([leg[-1]["positions"][[5, 12, -1]] for leg in separator_charts[0]])
    with backend_context("numpy"):
        field = igrf_snapshot()
        B = field(positions)[0]
        j = nonuniform_current(field, positions, rtol=2e-12)
        alpha = np.einsum("pc,pcm->pm", B, j) / np.sum(B**2, axis=1)[:, None]
        np.testing.assert_allclose(alpha, np.broadcast_to(alpha[0], alpha.shape), rtol=1e-9)
        np.testing.assert_allclose(np.cross(j, B[..., None], axis=1), 0, atol=1e-15)
        divergence_errors = []
        for step in (1e-3, 5e-4):
            divergence = np.zeros_like(alpha)
            for axis, offset in enumerate(np.eye(3) * step):
                minus = nonuniform_current(field, positions - offset, rtol=2e-12)
                plus = nonuniform_current(field, positions + offset, rtol=2e-12)
                divergence += (plus[:, axis] - minus[:, axis]) / (2 * step)
            divergence_errors.append(np.linalg.norm(divergence) / np.linalg.norm(j))
    assert divergence_errors[-1] < 5e-5
    np.testing.assert_allclose(divergence_errors[1] / divergence_errors[0], 0.25, rtol=0.015)


def test_grazing_load_can_carry_an_explicit_boundary_sheet_current_trace():
    """A local steady example does NOT require equal half-sheet states.

    In normalized Cartesian coordinates, the gap is z<0 and its
    potential background is B0=(1-2z,0,-2x). The magnetic separator
    u=z-z²+x²=0 touches the upper plane. Choose different constants
    sigma on its two legs, b=-mu0*sigma*H(u)*ey. Then div(b)=0 and
    curl(b)/mu0=sigma*B0*delta(u) inside the gap. No volume FAC is
    required. The upper NORMAL current has a line distribution even
    though B0n vanishes at x=0. Its flux balances the sheet endpoints.

    Phi=mu0*sign(x)*sigma*(sqrt(1+4u)-1)/2 in each cap, zero in u<0,
    is continuous at the separator. E=-grad(Phi) is ideal, curl free
    distributionally, and satisfies the existing upper impedance with
    vA=1. This prevents incorrectly enforcing equal half sheets from
    Br=0 alone. It is a LOCAL STATIC example, not dynamic IGRF closure
    or a demonstration of global current balance on a closed sphere.
    """
    xp = get_array_module()
    x = xp.asarray([-0.4, -0.1, -1e-5, 1e-5, 0.1, 0.4])
    sigma = xp.where(x < 0, 0.7, 1.3)
    B0 = xp.stack((xp.ones_like(x), xp.zeros_like(x), -2 * x))
    normal = xp.broadcast_to(xp.asarray([0.0, 0.0, 1.0])[:, None], B0.shape)
    b = xp.stack((xp.zeros_like(x), -MU0 * sigma, xp.zeros_like(x)))
    g = -xp.cross(normal, b, axis=0) / MU0
    gradient_u = xp.stack((2 * x, xp.zeros_like(x), xp.ones_like(x)))
    E = -MU0 * xp.sign(x) * sigma / xp.sqrt(1 + 4 * x**2) * gradient_u
    Z = alfven_impedance_operator(B0, xp.sum(B0**2, axis=0) / MU0, normal)
    np.testing.assert_allclose(Z(g), E - normal * xp.sum(normal * E, axis=0), atol=1e-20)
    np.testing.assert_allclose(xp.sum(E * B0, axis=0), 0, atol=1e-20)
    assert bool(xp.all(xp.sum(Z(g) * g, axis=0) >= 0))
    # Surface Stokes: integral j_z dx = [b_y]/mu0. The SAME signed
    # current is carried by the two sheets through z=-epsilon.
    upper_current = float((b[1, -1] - b[1, 0]) / MU0)
    epsilon = 0.01
    crossings = np.array([-1, 1]) * np.sqrt(epsilon + epsilon**2)
    sheet_flux = sum(
        value * (-2 * point) / abs(2 * point)
        for point, value in zip(crossings, [0.7, 1.3], strict=True)
    )
    assert upper_current == pytest.approx(sheet_flux)
    assert abs(upper_current) > 0.5
