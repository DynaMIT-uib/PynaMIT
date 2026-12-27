"""Angular support, power and weak flux through undriven footprints."""

import numpy as np
import pytest
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.continuity_return import RM, SEP
from experiments.gap_native.global_fields import RI, background, interior_coefficients
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover, solve
from experiments.gap_native.matched_study import TOP, delays, smooth_wave
from experiments.gap_native.weak_static import axis_wave
from experiments.gap_native.weak_stream import shapes, sheet_splines
from experiments.gap_native.weak_study import closed_moments, degree_mask

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
S = (1 + 2j * np.pi) / 60
SMALL = dict(
    grid_options("budget"),
    order=5,
    radial=3,
    rows=24,
    cells=16,
    degree=4,
    max_order=1,
    flux_modes=(1, 1),
    vacuum_degree=16,
    sheet_panels=(3, 1, 2, 2),
    speed=0,
)


def test_stream_derivatives_and_traces():
    """Check C² at the exchange sphere and C⁰ at the null."""
    spline = sheet_splines(dict(rm=RM, arc_top=TOP), SEP, SMALL["sheet_panels"])
    y = np.linspace(-0.967, 0.957, 19)
    phi = np.arange(len(y)) * 0.21
    d = 1e-6
    val, dy, dp = shapes(spline, y, phi, 2).transpose(1, 0, 2)
    for a, b, target in [(d, 0, dy), (0, d, dp)]:
        diff = shapes(spline, y + a, phi + b, 2) - shapes(spline, y - a, phi - b, 2)
        np.testing.assert_allclose(diff[:, 0] / (2 * d), target, atol=5e-7)
    assert np.all(np.isfinite(val))
    for edge in (RM, SEP):
        q = np.sqrt(1 - RI / edge)
        left, right = shapes(spline, q + np.array([-1e-12, 1e-12]), np.array([0.3, 0.3]), 2)
        np.testing.assert_allclose(left[[0, 2]], right[[0, 2]], atol=1e-8)
        if edge == RM:
            np.testing.assert_allclose(left[1], right[1], atol=1e-8)
        else:
            assert np.max(abs(left[1] - right[1])) > 1


def test_weak_flux_integral():
    """Integrate the flux of a manufactured sheet."""
    # Manufactured poleward flux F=q and azimuthal flux G=sin(2φ)
    # over a unit field-normal area. The polarization is 3s.
    q, w = np.polynomial.legendre.leggauss(12)
    cols = 10
    phi = np.tile(np.arange(cols) * 2 * np.pi / cols, len(q))
    q = np.repeat((1 + q) / 2, cols)
    n = len(q)
    foot = dict(
        field=np.tile([1.0, 0.0, 0.0], (n, 1)),
        area=np.ones(n) / RI**2,
        polar=np.ones(n),
        radial=np.tile([1.0, 0.0], (n, 1)),
        wind_radial=0.0,
    )
    leg = dict(
        w=np.repeat(w * np.pi / cols, cols),
        foot=foot,
        q=q,
        end=np.broadcast_to(np.eye(2), (n, 2, 2)),
    )
    model = dict(legs=[dict(leg, side=side) for side in (1, -1)])
    state = dict(current=[np.column_stack((q, np.sin(2 * phi)))] * 2)
    result = closed_moments(model, state, S, [np.tile([3.0, 0.0], (n, 1))] * 2)
    expected = -(1 + 2 * np.cos(2 * phi[:cols]) + 3 * S)
    np.testing.assert_allclose(result["weak"] * 1e-9, np.tile(expected, (5, 1)), atol=1e-13)


def test_nested_response():
    """Compare a restricted solve to independent assembly."""
    chart = background("dipole", 6)
    large = assemble(chart, **SMALL, incoming=smooth_wave)
    small = assemble(chart, **dict(SMALL, degree=2), incoming=smooth_wave)
    keep = degree_mask(large["space"], 2, len(large["f"]))
    state = recover(*condense(large, S, return_time=delays(large)), keep=keep)
    direct = solve(small, S, return_time=delays(small))
    for a, b in zip(state["current"], direct["current"], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=2e-6)
    np.testing.assert_allclose(
        interior_coefficients(large["space"], state["z"]),
        interior_coefficients(small["space"], direct["z"]),
        atol=1e-7,
    )
    assert diagnose(large, state, S)["error"] < 1e-11


def test_hall_reversal():
    """Reverse the Hall deflection and check the zero-Hall null."""
    chart = background("dipole", 4)

    def signal(hall):
        model = assemble(
            chart, **dict(SMALL, max_order=0, flux_modes=(1, 0)), incoming=axis_wave, hall=hall
        )
        state = solve(model, S, return_time=delays(model))
        d = diagnose(model, state, S)
        assert d["error"] < 1e-11 and d["div"] < 1e-9 and d["open"] > 0
        return d["sheet"][0], interior_coefficients(model["space"], state["z"])

    null, g = signal(0.0)
    assert np.max(abs(null)) < 1e-13 and np.max(abs(g)) < 1e-8
    n, gn = signal(8.0)
    p, gp = signal(-8.0)
    assert np.linalg.norm(n) > 1e-6 and np.linalg.norm(gn) > 1.0
    np.testing.assert_allclose(n * [1, -1], p, atol=1e-12)
    np.testing.assert_allclose(gn, -gp, atol=1e-8)


def test_dipole_label_invariance():
    """Recover geographical angles in an aligned dipole."""
    chart = background("dipole", 6)
    values = []
    for labels in (False, True):
        model = assemble(chart, **SMALL, incoming=smooth_wave, magnetic_labels=labels)
        state = solve(model, S, return_time=delays(model))
        d = diagnose(model, state, S)
        assert d["error"] < 1e-11
        values.append(
            [np.concatenate(d["sheet"]), interior_coefficients(model["space"], state["z"])]
        )
    for a, b in zip(*values, strict=True):
        assert np.linalg.norm(a - b) < 2e-9 * np.linalg.norm(a)


def test_independent_stream_vacuum():
    """Project a pure zonal dipole stream on the physical sphere."""
    chart = background("dipole", 6)
    model = assemble(chart, **SMALL, incoming=smooth_wave)
    space = model["space"]
    spline = sheet_splines(space, SEP, SMALL["sheet_panels"])
    # A linear spline is exact at the Greville abscissae.
    x = np.array([np.mean(spline.t[i + 1 : i + 4]) for i in range(len(spline.c))])
    coeff = np.zeros(len(model["f"]))
    coeff[: len(x) - 1] = x[1:] - x[0]
    z = np.r_[np.zeros(space["low"].shape[1]), coeff]
    trace = interior_coefficients(space, z)
    target = np.zeros_like(trace)
    target[space["interior_basis"].cosine_index_pairs.index((1, 0))] = 1.0
    np.testing.assert_allclose(trace, target, atol=1e-9)


def test_igrf_stream_uses_the_projected_coordinates():
    """A degree-one magnetic stream has a known edge flux on RI.

    With y = sin(label latitude), the zonal harmonic is exactly y.
    Check the jump in the physical south and east frame on both
    patches without using the volume gradient pullback as reference.
    """
    from experiments.gap_native.weak_fold import match_fold

    chart = match_fold(background("igrf", 12))
    options = dict(SMALL, sheet_panels=None, magnetic_labels=True)
    model = assemble(chart, **options)
    basis = model["space"]["basis"]
    i = basis.cosine_index_pairs.index((1, 0))
    for leg in model["legs"]:
        foot = leg["foot"]
        q = leg["q"]
        side = leg["side"]
        if leg["terminal"] is None:
            dy = side * np.sqrt(1 - RI / RM)
        else:
            y = side * np.sqrt(1 - RI / leg["apex"])
            dy = np.pi * np.sin(np.pi * q) * RI / (4 * y * RM)
        expected = -side * foot["jump"][:, :, 1] * np.asarray(dy).reshape(-1, 1)
        np.testing.assert_allclose(foot["stream"][:, :, i], expected, atol=1e-10)


def test_batched_global_induction():
    """Split a batch across ψ and χ and recover both caps."""
    from experiments.gap_native.global_induction import angular_state, angular_system

    model = assemble(background("dipole", 8), **SMALL, incoming=smooth_wave, fast_modes=(3, 1))
    delay = delays(model)
    system = condense(model, S, return_time=delay)
    direct = recover(*system)
    A, b = angular_system(model, S, delay, columns=31)
    np.testing.assert_allclose(A, system[0], atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(b, system[1], atol=1e-10, rtol=1e-11)
    state = angular_state(model, S, delay, direct["z"])
    for key in ("current", "return_voltage", "apex"):
        for x, y in zip(state[key], direct[key], strict=True):
            np.testing.assert_allclose(x, y, atol=2e-9, rtol=1e-10)
    assert diagnose(model, state, S)["error"] < 1e-11
    with pytest.raises(ValueError, match="positive"):
        angular_system(model, S, delay, columns=0)
    with pytest.raises(ValueError, match="travel time"):
        angular_system(model, S, None)
    with pytest.raises(ValueError, match="full magnetic"):
        angular_state(model, S, delay, direct["z"][:-1])


def test_completed_closed_stream():
    """Check compact gradients, apex balance and work."""
    from experiments.gap_native.global_induction import angular_state
    from experiments.gap_native.igrf_sweep import projected_solution
    from experiments.gap_native.weak_stream import stream_coordinates
    from scipy.sparse import block_diag, eye, hstack

    model = assemble(background("dipole", 8), **SMALL, incoming=smooth_wave)
    space = model["space"]
    spline = sheet_splines(space, SEP, SMALL["sheet_panels"])
    R, E = stream_coordinates(spline, np.sqrt(1 - RI / RM), SMALL["max_order"])
    assert E.shape[1] == 6
    T = block_diag((eye(space["low"].shape[1]), hstack((R, E))), format="csr")
    assert T.shape == model["H"].shape
    coeff = E @ np.arange(1.0, 1 + E.shape[1])
    moves = []
    for leg in model["legs"]:
        foot = leg["foot"]
        K = foot["stream"] @ coeff
        if leg["terminal"] is None:
            moves.append(np.linalg.solve(foot["jump"], K[..., None])[..., 0])
        else:
            np.testing.assert_allclose(K, 0, atol=1e-12)
    np.testing.assert_allclose(moves[0], -moves[1], atol=1e-12)
    assert np.linalg.norm(moves[0]) > 1
    delay = delays(model)
    system = condense(model, S, return_time=delay)
    direct = recover(*system)
    z = projected_solution(system[0], system[1], T)
    state = angular_state(model, S, delay, z)
    check = diagnose(model, state, S)
    expected = diagnose(model, direct, S)
    for key in ("magnetic", "kinetic", "joule"):
        np.testing.assert_allclose(check[key], expected[key], rtol=1e-10)
    for x, y in zip(check["sheet"], expected["sheet"], strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-9)


def test_green_columns_reproduce_independent_assembly():
    """Check volume, trace and mutual work after reduction."""
    from experiments.gap_native.global_induction import angular_state, angular_system
    from experiments.gap_native.igrf_sweep import projected_solution
    from experiments.gap_native.surface_modes import radial_columns
    from scipy.sparse import block_diag, eye

    chart = background("dipole", 8)
    full = assemble(chart, **SMALL, incoming=smooth_wave)
    options = dict(SMALL, degree=2, surface_modes=(4, 2))
    reduced = assemble(chart, **options, incoming=smooth_wave)
    delay = delays(full)
    A, b = angular_system(full, S, delay, columns=37)
    low = radial_columns(full["space"], 2, 2)
    trial = block_diag((low, eye(len(full["f"]))), format="csr")
    assert trial.shape == (len(A), len(reduced["H"]))
    z = projected_solution(A, b, trial)
    state = angular_state(full, S, delay, z)
    direct = solve(reduced, S, return_time=delay)
    for x, y in zip(state["current"], direct["current"], strict=True):
        np.testing.assert_allclose(x, y, rtol=2e-8, atol=2e-6)
    assert diagnose(full, state, S)["error"] < 1e-10


def test_closed_gradient_in_igrf():
    """Carry an even stream through the volume on the curved rays."""
    from experiments.gap_native.igrf_sweep import gradient_check
    from experiments.gap_native.weak_fold import match_fold
    from experiments.gap_native.weak_stream import stream_coordinates

    chart = match_fold(background("igrf", 12))
    space = dict(rm=RM, arc_top=TOP)
    spline = sheet_splines(space, SEP, SMALL["sheet_panels"])
    order = 3
    chi = np.random.default_rng(194).normal(size=(2 * order + 1) * len(spline.c) - 1)
    defect, jump = gradient_check(chart, space, spline, order, chi, rows=20, cells=16)
    assert defect < 1e-12 and jump < 1e-12
    with pytest.raises(ValueError, match="order"):
        stream_coordinates(spline, 0.8, -1)
    with pytest.raises(ValueError, match="symmetric"):
        stream_coordinates(spline.insert_knot(0, 2), 0.8, 2)


def test_exact_interior_moment_of_moved_gradient():
    """Shifting a compact gradient cannot change the ground field."""
    from experiments.gap_native.surface_modes import closed_trace_correction, current_trace
    from experiments.gap_native.weak_stream import stream_coordinates

    options = dict(SMALL, trace_modes=(8, 4), sample_apex=np.array([1.2 * RI, 1.5 * RI]))
    model = assemble(background("dipole", 12), **options, incoming=smooth_wave)
    solution = solve(model, S, return_time=delays(model))
    spline = sheet_splines(model["space"], SEP, SMALL["sheet_panels"])
    _, E = stream_coordinates(spline, np.sqrt(1 - RI / RM), SMALL["max_order"])
    correction = closed_trace_correction(model, E)
    # Apply the exact change to the two sources for the reciprocal
    # diagnostic only. Neither state is re-solved.
    stream = E @ (np.arange(1, 1 + E.shape[1]) * (123.0 + 250j))
    shifted = dict(z=solution["z"].copy(), current=[x.copy() for x in solution["current"]])
    shifted["z"][-len(stream) :] -= stream
    for leg, x in zip(model["legs"][:2], shifted["current"][:2], strict=True):
        f = leg["foot"]
        K = f["stream"] @ stream
        x[:, :2] += np.linalg.solve(f["jump"], K[..., None])[..., 0]
    raw = current_trace(model, solution) - current_trace(model, shifted)
    assert np.linalg.norm(raw) > 1e-4
    direct = current_trace(model, solution, correction=correction)
    moved = current_trace(model, shifted, correction=correction)
    np.testing.assert_allclose(direct, moved, atol=2e-10, rtol=2e-12)
    with pytest.raises(ValueError, match="columns"):
        closed_trace_correction(model, E[:-1])


def test_regular_stream_is_a_variational_restriction():
    """Remove only the cubic cusp, retaining the odd part and work."""
    from experiments.gap_native.weak_stream import stream_coordinates
    from scipy.sparse import block_diag, eye, hstack

    chart = background("dipole", 8)
    full = assemble(chart, **SMALL, incoming=smooth_wave)
    regular = assemble(chart, **SMALL, incoming=smooth_wave, regular_current=True)
    spline = regular["space"]["sheet_spline"]
    assert 0 not in spline.t
    k = spline.insert_knot(0.0).c
    np.testing.assert_array_equal(spline.insert_knot(0.0).t, full["space"]["sheet_spline"].t)
    # The zonal gauge omits the first coefficient in both spaces.
    U = block_diag([k[1:, 1:]] + [k] * (2 * SMALL["max_order"]), format="csr")
    T = block_diag((eye(full["space"]["low"].shape[1]), U), format="csr")
    np.testing.assert_allclose(T.T @ full["H"] @ T, regular["H"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(U.T @ full["R"] @ U, regular["R"], atol=1e-12)
    for old, new in zip(full["legs"], regular["legs"], strict=True):
        for key in ("forward", "back"):
            a = old[key] if key == "forward" else old[key].swapaxes(1, 2)
            b = new[key] if key == "forward" else new[key].swapaxes(1, 2)
            np.testing.assert_allclose(
                a.reshape(-1, U.shape[0]) @ U, b.reshape(-1, U.shape[1]), atol=1e-12
            )
    R, E = stream_coordinates(spline, np.sqrt(1 - RI / RM), SMALL["max_order"])
    assert E.shape[1] == 1 + 2 * SMALL["max_order"]
    basis = hstack((R, E)).toarray()
    assert np.linalg.matrix_rank(basis) == basis.shape[0] == basis.shape[1]
    # y close to zero is on exactly one polynomial, with an unrestricted
    # cubic odd term and no third derivative jump.
    assert np.max(abs(spline(0, 3))) > 0
    np.testing.assert_array_equal(spline(-1e-7, 3), spline(1e-7, 3))
