"""Inductive gap, step 4: linkage evolution.

Centered dipole, current-free circuits, Pedersen and Hall conductance.
The propagator is exact for piecewise-linear inputs: the energy
identity holds to the quadrature of the power, the jump and impulse
relations hold to roundoff, and the only time-discretization error is
the interpolation of sampled inputs. The line voltages (V5) of a pure
magnetic jump and of a switch of the incoming potential are compared
with the standalone reference (B.14).
"""

import functools
import json
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_upper_boundary,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import (
    gap_circuit_basis,
    gap_linkage_evolution,
)
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
)
from pynamit.simulation.electrodynamics.gap_voltage import gap_line_integrals
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    wind_to_vector_E_tensor,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RM, BE = 6500e3, 9567.15e3, 3.0e-5
LINE_LONGITUDE = 37.0
REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "gap"
    / "results"
    / "direct_checks_2026-12-08.json"
)


def _field():
    return MainField(kind="dipole", epoch=2020, B0=BE)


def test_circuit_basis_removes_only_net_current():
    """Keep every closed tube and the whole zero-net-current space."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=3)
    upper = gap_upper_boundary(field, items, RI, RM)
    Q = gap_circuit_basis(field, items, RI, RM, 0, upper=upper)
    net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    normal = net / np.linalg.norm(net)
    identity = np.eye(len(items))
    np.testing.assert_allclose(Q @ Q.T, identity - np.outer(normal, normal), atol=1e-14, rtol=0)
    closed = [i for i, item in enumerate(items) if item[0] == "closed"]
    np.testing.assert_array_equal(Q[:, : len(closed)], identity[:, closed])


@functools.cache
def _system():
    """Reduced H, F, D, a wind forcing s and an external field e."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=4, cap_degree=3)
    basis = SHBasis(10, 1)
    inductance = gap_inductance(field, items, RI, RM, basis, equivalent_degree=10)
    currents = gap_ionosphere_currents(field, items, RI, RM, basis, equivalent_degree=10)
    Q = gap_circuit_basis(field, items, RI, RM, inductance["equivalent_index"].size)
    etaP, etaH = conductance_to_resistance(5.0, 10.0)
    latitude = np.deg2rad(90.0 - currents["grid"].theta)
    longitude = np.deg2rad(currents["grid"].phi)
    wind = 100.0 * np.stack(
        (np.sin(latitude) * np.cos(longitude), np.cos(latitude) * (1.0 + 0.5 * np.sin(longitude)))
    )
    E = np.einsum("abp,bp->ap", np.asarray(wind_to_vector_E_tensor(currents["field"])), wind)
    external = 1e-8 * np.random.default_rng(0).normal(size=basis.n.size) * (basis.n <= 3)
    return {
        "H": Q.T @ inductance["H"] @ Q,
        "F": Q.T @ inductance["F"],
        "D": Q.T @ gap_ionospheric_load(currents, etaP, etaH) @ Q,
        "s": Q.T @ gap_ionospheric_forcing(currents, E),
        "e": external,
        "P_inner": Q.T @ inductance["P_inner"],
        "degree": np.asarray(basis.n, dtype=float),
    }


def _evolve(system, knots, external, forcing, times, **kwargs):
    kwargs.setdefault("initial_amplitudes", np.zeros(system["H"].shape[0]))
    return gap_linkage_evolution(
        system["H"], system["F"], system["D"], knots, external, forcing, times, **kwargs
    )


def test_exact_ramp_with_sparse_outputs_and_jumps():
    """Resolve ramps, field jumps and voltage impulses analytically."""
    # 2 y' + 4 y = s - 3 e'. Between jumps e'=1 and s=5+4t,
    # so y=t is a particular solution. Each jump adds a decaying
    # transient (Δp - 3 Δe)/2, even at the first and final knots.
    knots = np.array([0, 0, 1, 1, 2, 3, 3])
    external = knots + [0, 2, 2, 1, 1, 1, 4]
    impulses = [(0, [2]), (1, [1]), (1, [2]), (3, [5])]
    for times in (np.array([0, 1, 1.5, 3]), np.array([2.1, 2.4]), np.array([0.25])):
        result = gap_linkage_evolution(
            [[2]],
            [[3]],
            [[4]],
            knots,
            external[None],
            (5 + 4 * knots)[None],
            times,
            initial_amplitudes=[0],
            impulses=impulses,
            return_rates=True,
        )
        e = times + 2 - (times >= 1) + 3 * (times >= 3)
        y = times - 2 * np.exp(-2 * times)
        y += 3 * (times >= 1) * np.exp(-2 * (times - 1)) - 2 * (times >= 3)
        np.testing.assert_allclose(result["external_rate"], 1.0)
        np.testing.assert_allclose(
            result["amplitude_rate"], (1 + 2 * (times - y))[None], atol=1e-13
        )
        np.testing.assert_allclose(result["external"], e[None], atol=1e-14)
        np.testing.assert_allclose(result["amplitudes"], y[None], rtol=1e-13)
        np.testing.assert_allclose(result["linkage"], (2 * y + 3 * e)[None], rtol=1e-13)
        np.testing.assert_allclose(result["energy"], y**2, rtol=1e-13)


def test_energy_balance_with_jumps_and_impulses():
    """Energy identity, forced and unforced, with the jump formula.

    U(T) - U(0) = int (y.s - y.D_P y - y.F de/dt) dt
    - (y+ + y-).F de / 2 at the jump + (y+ + y-).I / 2 at the impulse.
    D_P is the symmetric part of D: the Hall part does no work. The
    power is integrated with Gauss-Legendre nodes on every interval.
    """
    system = _system()
    F, s, e = system["F"], system["s"], system["e"]
    D_P = 0.5 * (system["D"] + system["D"].T)
    knots = np.array([0.0, 20.0, 40.0, 40.0, 60.0, 90.0, 150.0])
    external = np.stack([0 * e, e, e, -0.5 * e, -0.5 * e, 0.2 * e, 0.2 * e], axis=1)
    forcing = np.stack([0 * s, s, 0.5 * s, -s, 0.3 * s, 0 * s, 0 * s], axis=1)
    impulse = 50.0 * s
    nodes, weights = np.polynomial.legendre.leggauss(30)
    distinct = np.unique(knots)
    inside, inside_weights, interval = [], [], []
    for index, (a, b) in enumerate(zip(distinct[:-1], distinct[1:], strict=True)):
        inside.append(a + (b - a) * (nodes + 1.0) / 2.0)
        inside_weights.append((b - a) * weights / 2.0)
        interval.append(np.full(nodes.size, index))
    inside, inside_weights = np.concatenate(inside), np.concatenate(inside_weights)
    interval = np.concatenate(interval)
    times = np.sort(np.concatenate((inside, distinct)))
    result = _evolve(system, knots, external, forcing, times, impulses=[(60.0, impulse)])
    y = result["amplitudes"]
    power = np.zeros(3)
    for t, w, index in zip(inside, inside_weights, interval, strict=True):
        a, b = distinct[index], distinct[index + 1]
        left, right = np.flatnonzero(knots == a)[-1], np.flatnonzero(knots == b)[0]
        fraction = (t - a) / (b - a)
        s_t = (1.0 - fraction) * forcing[:, left] + fraction * forcing[:, right]
        rate = (external[:, right] - external[:, left]) / (b - a)
        y_t = y[:, np.flatnonzero(times == t)[0]]
        power += w * np.array([y_t @ s_t, -y_t @ D_P @ y_t, -y_t @ F @ rate])
    # States just before the jump (40 s) and the impulse (60 s).
    before = [
        _evolve(system, knots[:n], external[:, :n], forcing[:, :n], [t])
        for n, t in ((3, 40.0), (5, 60.0))
    ]
    after = [np.flatnonzero(times == t)[0] for t in (40.0, 60.0)]
    jump = -0.5 * (y[:, after[0]] + before[0]["amplitudes"][:, 0]) @ F @ (-1.5 * e)
    kick = 0.5 * (y[:, after[1]] + before[1]["amplitudes"][:, 0]) @ impulse
    # Exact relations at the events: continuous linkage, Delta p = I.
    p = result["linkage"]
    assert np.max(np.abs(p[:, after[0]] - before[0]["linkage"][:, 0])) < 1e-12 * np.max(
        np.abs(p[:, after[0]])
    )
    assert np.max(np.abs(p[:, after[1]] - before[1]["linkage"][:, 0] - impulse)) < 1e-12 * (
        np.max(np.abs(impulse))
    )
    U = result["energy"]
    for event, state, expected in zip(after, before, (jump, kick), strict=True):
        assert U[event] - state["energy"][0] == pytest.approx(expected, rel=1e-11)
    balance = U[-1] - U[0] - (np.sum(power) + jump + kick)
    assert abs(balance) < 1e-9 * (np.sum(np.abs(power)) + abs(jump) + abs(kick))
    # Unforced decay on the last interval: U falls by the Pedersen work.
    unforced = times >= 90.0
    assert np.all(np.diff(U[unforced]) < 0)
    work = sum(
        w * (y[:, np.flatnonzero(times == t)[0]] @ D_P @ y[:, np.flatnonzero(times == t)[0]])
        for t, w, index in zip(inside, inside_weights, interval, strict=True)
        if index == distinct.size - 2
    )
    start, end = np.flatnonzero(times == 90.0)[0], times.size - 1
    assert U[end] - U[start] == pytest.approx(-work, rel=1e-9)


def test_external_jump_freezes_the_total_field_below_the_ionosphere():
    """H dy = -F de: the total radial field on R_I does not jump.

    The jump response plus the external field: the potential field
    below R_I, which continues that radial field, is therefore
    unchanged by a pure magnetic jump (handoff test 4).
    """
    system = _system()
    e, s, degree = system["e"], system["s"], system["degree"]
    knots = np.array([0.0, 30.0, 30.0])
    external = np.stack([0 * e, e, -2.0 * e], axis=1)
    forcing = np.stack([s, s, s], axis=1)
    before = _evolve(system, knots[:2], external[:, :2], forcing[:, :2], [30.0])
    after = _evolve(system, knots, external, forcing, [30.0])
    change = after["amplitudes"][:, 0] - before["amplitudes"][:, 0]
    response = degree * (degree + 1.0) * (change @ system["P_inner"]) / RI
    applied = (RI / RM) ** (degree - 1.0) * (-3.0 * e)
    assert np.max(np.abs(response + applied)) < 1e-10 * np.max(np.abs(applied))


def test_impulse_is_the_limit_of_short_pulses():
    """Delta p = int s dt: short pulses converge to the impulse.

    A triangular pulse of width w differs from the impulse by O(w^2).
    """
    system = _system()
    impulse, zero = 50.0 * system["s"], np.zeros(system["s"].size)
    no_field = np.zeros((system["e"].size, 3))
    exact = _evolve(
        system,
        [0.0, 10.0, 40.0],
        no_field,
        np.zeros((zero.size, 3)),
        [40.0],
        impulses=[(10.0, impulse)],
    )["amplitudes"][:, 0]
    errors = []
    for width in (2.0, 1.0, 0.5):
        knots = [0.0, 10.0 - width / 2, 10.0, 10.0 + width / 2, 40.0]
        forcing = np.stack([zero, zero, 2.0 * impulse / width, zero, zero], axis=1)
        pulse = _evolve(system, knots, np.zeros((system["e"].size, 5)), forcing, [40.0])[
            "amplitudes"
        ][:, 0]
        errors.append(np.max(np.abs(pulse - exact)) / np.max(np.abs(exact)))
    assert errors[-1] < 1e-4
    for coarse, fine in zip(errors[:-1], errors[1:], strict=True):
        assert 3.5 < coarse / fine < 4.5


def test_sampled_inputs_converge_at_second_order():
    """Linearly interpolated samples are second order (handoff test 7).

    Sinusoidal wind forcing and external field, sampled every 8, 4 and
    2 s, against samples every 0.25 s.
    """
    system = _system()
    s, e = system["s"], system["e"]

    def final(step):
        knots = np.arange(0.0, 240.0 + step / 2, step)
        forcing = s[:, None] * np.sin(2 * np.pi * knots / 120.0)
        external = e[:, None] * (1.0 - np.cos(2 * np.pi * knots / 150.0))
        return _evolve(system, knots, external, forcing, [240.0])["amplitudes"][:, 0]

    reference = final(0.25)
    errors = [np.max(np.abs(final(step) - reference)) for step in (8.0, 4.0, 2.0)]
    errors = np.array(errors) / np.max(np.abs(reference))
    assert errors[0] < 1e-2
    for coarse, fine in zip(errors[:-1], errors[1:], strict=True):
        assert 3.5 < coarse / fine < 4.5


def test_constant_inputs_reach_the_steady_state():
    """With constant inputs a disturbed state relaxes to D y = s.

    It starts from the opposite steady state, disturbed by a magnetic
    jump, and is held for 2e4 s (46 times the slowest decay time).
    """
    system = _system()
    s, e = system["s"], system["e"]
    H, F, D = system["H"], system["F"], system["D"]
    initial = -np.linalg.solve(D, s) - np.linalg.solve(H, F @ (3.0 * e))
    knots = np.linspace(0.0, 2e4, 11)
    result = _evolve(
        system,
        knots,
        np.repeat(e[:, None], knots.size, axis=1),
        np.repeat(s[:, None], knots.size, axis=1),
        [2e4],
        initial_amplitudes=initial,
    )
    steady = np.linalg.solve(D, s)
    assert np.max(np.abs(result["amplitudes"][:, 0] - steady)) < 1e-9 * np.max(np.abs(steady))


def test_shell_green_function_and_radial_rule_at_arbitrary_points():
    """Point evaluations behind the line integrals.

    chi = (-Lap)^-1 jr between nodes reproduces the nodal values
    (m = 1, 2) and, for m = 0, the nodal slope -F/(1 - x^2) with zero
    mean. The radial rule integrates to arbitrary radii exactly for
    smooth integrands.
    """
    from pynamit.simulation.electrodynamics import gap_inductance as G

    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=3)
    caps = G.gap_cap_footprints(field, items, RI, RM, 56, 8)
    radius = 0.5 * (RI + RM)
    parts, sheets = G.gap_shell_quadrature(field, items, RI, RM, radius, caps, 48)
    cap_tau = {0: caps["rule"]["tau"][::-1], 3: caps["rule"]["tau"]}

    def at(passes, order, index, j, shift=0.0):
        x = parts[index]["rule"]["x"][j] + shift
        tau = cap_tau[index][j] if index in cap_tau else abs(x)
        return G._green_at(parts, passes, order, index, tau, x)

    for order in (1, 2):
        passes = G._green_passes(parts, sheets, radius, order)
        scale = max(np.max(np.abs(p)) for p in passes["potential"])
        for index in range(4):
            for j in (0, 7, parts[index]["rule"]["x"].size - 1):
                value = at(passes, order, index, j)
                assert np.max(np.abs(value - passes["potential"][index][:, j])) < 1e-12 * scale
    passes = G._green_passes(parts, sheets, radius, 0)
    slope = (at(passes, 0, 2, 10, 1e-6) - at(passes, 0, 2, 10, -1e-6)) / 2e-6
    expected = passes["derivative"][2][:, 10]
    assert np.max(np.abs(slope - expected)) < 1e-8 * np.max(np.abs(passes["derivative"][2]))
    mean = sum(
        np.array([at(passes, 0, index, j) for j in range(part["rule"]["x"].size)]).T
        * part["rule"]["dx"]
        @ part["rule"]["weights"]
        for index, part in enumerate(parts)
    )
    assert np.max(np.abs(mean)) < 1e-12 * np.max(np.abs(at(passes, 0, 3, 0)))
    rule = G.gap_radial_rule(RI, RM, 20)
    radii = np.array([1.0001 * RI, 7.3e6, 9.0e6, 0.99999 * RM])
    above, below = G._radial_rows(rule, radii)
    f = (rule["radius"] / RM) ** 3
    np.testing.assert_allclose(above @ f, RM / 4 * (1 - (radii / RM) ** 4), rtol=1e-11)
    np.testing.assert_allclose(
        below @ f, RM / 4 * ((radii / RM) ** 4 - (RI / RM) ** 4), rtol=1e-11
    )


@functools.cache
def _v5_lines(cap_degree, degree, northern_only=False):
    """Line integrals on the reference's lines (B.14), with H, F and Q.

    Closed lines at L/R_M = 0.75, 0.85, 0.93, 0.98; upper-connected
    lines crossing R_M at tau = 0.02, 0.1, 0.3, 0.6, 0.85, north (then
    south); all at magnetic longitude 37 degrees.
    """
    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=cap_degree)
    basis = SHBasis(degree, 1)
    inductance = gap_inductance(field, items, RI, RM, basis, equivalent_degree=degree)
    Q = gap_circuit_basis(field, items, RI, RM, inductance["equivalent_index"].size)
    closed = RM * np.array([0.75, 0.85, 0.93, 0.98])
    tau = np.array([0.02, 0.1, 0.3, 0.6, 0.85])
    latitude = np.rad2deg(np.arccos(np.sqrt(RI / np.concatenate((closed, RM / (1 - tau**2))))))
    if not northern_only:
        latitude = np.concatenate((latitude, -latitude[closed.size :]))
        tau = np.concatenate((tau, -tau))
    lines = np.stack((latitude, np.full(latitude.size, LINE_LONGITUDE)), axis=1)
    circuits, external = gap_line_integrals(field, items, RI, RM, basis, lines, inductance)
    return {
        "field": field,
        "items": items,
        "basis": basis,
        "inductance": inductance,
        "Q": Q,
        "circuits": circuits,
        "external": external,
        "crossing": tau,  # signed sine of latitude at the R_M crossing
    }


def _jump_residuals(lines):
    """Total line integrals after a magnetic jump (m = 1, l = 1)."""
    basis, inductance, Q = lines["basis"], lines["inductance"], lines["Q"]
    de = ((basis.n == 1) & (basis.m == 1)).astype(float)
    de[np.flatnonzero(de)[1:]] = 0.0
    dy = -np.linalg.solve(Q.T @ inductance["H"] @ Q, Q.T @ inductance["F"] @ de)
    applied = lines["external"] @ de
    total = lines["circuits"] @ (Q @ dy) + applied
    return total / np.max(np.abs(applied[4:])), applied


def test_magnetic_jump_is_ideal_along_field_lines():
    """V5, pure magnetic jump: int b.dA ds vanishes on every line.

    dA is the total change, response plus external field (Mie gauge).
    Closed lines (footprint to footprint) vanish to roundoff. Upper
    lines (footprint to crossing) carry the residual of one polynomial
    interval per cap, which matches the standalone reference (B.14,
    K = 1, l_max = 80) line by line; loops follow as differences.
    """
    residual, applied = _jump_residuals(_v5_lines(6, 80))
    closed, north, south = residual[:4], residual[4:9], residual[9:]
    assert np.max(np.abs(closed)) < 1e-6
    # The cancellation on closed lines is not trivial.
    assert np.min(np.abs(applied[:4])) > 0.05 * np.max(np.abs(applied[4:]))
    reference = json.loads(REFERENCE.read_text())["line_voltages_m1"]["levels"]["1"]["jump"]
    for side, values in ((north, "upper_north_rel"), (south, "upper_south_rel")):
        np.testing.assert_allclose(np.abs(side), reference[values], rtol=0, atol=2e-5)


def test_switch_is_ideal_along_field_lines():
    """V5, switch: a step of the incoming potential g_M at fixed e.

    The rate jumps by H dy/dt = -<j, dg_M>; footprint potentials do
    not jump. Along +b, dPhi = -b.dA/dt ds, so int b.dA/dt ds vanishes
    on closed lines and equals -dg_M at the crossing on upper lines.
    The drive is the reference's compatible one (m = 1, 1 kV); residuals
    relative to its largest value match the reference (B.14, K = 1).
    """
    lines = _v5_lines(6, 80)
    inductance, Q, items = lines["inductance"], lines["Q"], lines["items"]
    upper = gap_upper_boundary(lines["field"], items, RI, RM)

    def drive(x, longitude):
        theta = np.arccos(x)
        return 1e3 * np.cos(theta) ** 2 * (1 + np.cos(theta)) * np.sin(theta) * np.cos(longitude)

    step = gap_upper_potential_forcing(
        upper,
        drive(upper["branch"] * upper["tau"], upper["longitude"]),
        drive(np.zeros(upper["sheet_longitude"].size), upper["sheet_longitude"]),
        equivalent_count=inductance["equivalent_index"].size,
    )
    rate = Q @ np.linalg.solve(Q.T @ inductance["H"] @ Q, Q.T @ step)
    total = lines["circuits"] @ rate
    longitude = np.deg2rad(LINE_LONGITUDE)
    scale = np.max(np.abs(drive(np.linspace(-1, 1, 201), longitude)))
    closed = total[:4] / scale
    upper_residual = (total[4:] + drive(lines["crossing"], longitude)) / scale
    assert np.max(np.abs(closed)) < 1e-7
    reference = json.loads(REFERENCE.read_text())["line_voltages_m1"]["levels"]["1"]["switch"]
    expected = reference["upper_north_rel"] + reference["upper_south_rel"]
    np.testing.assert_allclose(np.abs(upper_residual), expected, rtol=0, atol=2e-6)


def test_jump_line_residuals_fall_with_cap_refinement():
    """Upper-line residuals fall as the cap polynomial degree rises."""
    coarse, _ = _jump_residuals(_v5_lines(6, 20, northern_only=True))
    fine, _ = _jump_residuals(_v5_lines(12, 20, northern_only=True))
    assert np.max(np.abs(fine[4:])) < 0.6 * np.max(np.abs(coarse[4:]))


def test_traced_line_faraday_voltages():
    """Trace a dipole and recover both integrated Faraday tests.

    The longitude lies between columns. Include a closed line and
    both outward paths, with independent signs of B_r and dr.
    """
    from pynamit.geomagnetism.field_lines import TracedMainField, separatrix_magnetic_latitude

    field = _field()
    items = gap_current_items(max_order=1, closed_count=4, cap_degree=4)
    basis = SHBasis(4, 1)
    inductance = gap_inductance(field, items, RI, RM, basis, equivalent_degree=4)
    Q = gap_circuit_basis(field, items, RI, RM, inductance["equivalent_index"].size)
    jump = ((basis.n == 1) & (basis.m == 1)).astype(float)
    upper = gap_upper_boundary(field, items, RI, RM)
    tau = upper["branch"] * upper["tau"]
    step = gap_upper_potential_forcing(
        upper,
        tau**2 * (1 + tau) * np.sqrt(1.0 - tau**2) * np.cos(upper["longitude"]),
        np.zeros_like(upper["sheet_longitude"]),
        equivalent_count=basis.n.size,
    )
    rhs = np.column_stack((-inductance["F"] @ jump, step))
    response = Q @ np.linalg.solve(Q.T @ inductance["H"] @ Q, Q.T @ rhs)
    rim = separatrix_magnetic_latitude(field, RI, RM)
    lines = [(24.0, 37.0), (51.0, 37.0), (-51.0, 71.0), (rim, 37.0), (-rim, 37.0)]
    options = dict(node_count=8, cap_count=14, closed_count=12, longitude_count=8)
    expected, applied = gap_line_integrals(
        field, items, RI, RM, basis, lines, inductance, **options
    )
    traced, external = gap_line_integrals(
        TracedMainField(field, RI, step=0.01),
        items,
        RI,
        RM,
        basis,
        lines,
        inductance,
        reference_field=field,
        **options,
    )
    # The two sheet limits have the same endpoint on R_M. Their
    # difference gives the through voltage, never two copies of it.
    assert np.linalg.norm(applied[-1] - applied[-2]) > 0.1 * RM**2
    actual = traced @ response
    target = expected @ response
    actual[:, 0] += external @ jump
    target[:, 0] += applied @ jump
    np.testing.assert_allclose(
        actual[:, 0] / np.max(abs(applied @ jump)),
        target[:, 0] / np.max(abs(applied @ jump)),
        atol=2e-6,
    )
    np.testing.assert_allclose(actual[:, 1], target[:, 1], atol=2e-6)


def test_line_integrals_end_at_a_lower_radius():
    """With an end radius, paths stop at it and integrals add up.

    A closed line from its southern to its northern footprint equals
    the southern half to the apex minus the northern half to the apex;
    an upper-connected line to R_M equals its part to a lower radius
    plus the rest, checked against a lower end on the same line.
    """
    lines = _v5_lines(6, 20, northern_only=True)
    field, items, basis = lines["field"], lines["items"], lines["basis"]
    inductance = lines["inductance"]

    def integrals(points, end_radius=None):
        return gap_line_integrals(
            field, items, RI, RM, basis, points, inductance, end_radius=end_radius
        )

    latitude = 25.0
    apex = RI / np.cos(np.deg2rad(latitude)) ** 2
    full = integrals([(latitude, LINE_LONGITUDE)])
    halves = integrals([(-latitude, LINE_LONGITUDE), (latitude, LINE_LONGITUDE)], apex)
    for whole, half in zip(full, halves, strict=True):
        tolerance = 1e-10 * np.abs(whole).max()
        np.testing.assert_allclose(whole[0], half[0] - half[1], rtol=0, atol=tolerance)
    # The default end is R_M, and a larger end radius is capped there.
    upper = [(45.0, LINE_LONGITUDE)]
    for a, b in zip(integrals(upper), integrals(upper, 2.0 * RM), strict=True):
        np.testing.assert_array_equal(a, b)
    # A lower end shortens the path: the integral changes and converges
    # to the full one as the end radius approaches R_M.
    near = integrals(upper, 0.999 * RM)
    lower = integrals(upper, 0.8 * RM)
    whole = integrals(upper)
    scale = np.abs(whole[0]).max()
    assert np.abs(near[0] - whole[0]).max() < 1e-2 * scale
    assert np.abs(lower[0] - whole[0]).max() > 1e-2 * scale


def test_equivalent_sheet_elimination_preserves_linkage_and_frozen_flux():
    """Check simultaneous magnetic jumps and potential impulses."""
    from kompe.constants import MU0

    from pynamit.simulation.electrodynamics.gap_evolution import gap_impulse_response

    field = _field()
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=3)
    basis = SHBasis(6, 2)
    full = gap_inductance(field, items, RI, RM, basis, equivalent_degree=6)
    reduced = gap_inductance(
        field,
        items,
        RI,
        RM,
        basis,
        equivalent_degree=0,
        toroidal=full["toroidal"],
        sources=full["sources"],
    )
    Q = gap_circuit_basis(field, items, RI, RM, 0)
    upper = gap_upper_boundary(field, items, RI, RM)
    phi = 1e3 * upper["tau"] ** 2 * np.cos(upper["longitude"])
    voltage = gap_upper_potential_forcing(upper, phi, np.zeros_like(upper["sheet_weight"]))
    jump = 1e-8 * np.cos(np.arange(basis.n.size))
    external = np.column_stack((jump, 0 * jump, jump))
    forcing = np.column_stack((0 * voltage, voltage, voltage))
    fac, sheet, P = gap_impulse_response(reduced, basis, RI, RM, Q, external, forcing)
    y = np.vstack((fac, sheet))
    space = gap_circuit_basis(field, items, RI, RM, basis.n.size)
    rhs = np.vstack((forcing, np.zeros_like(sheet))) - full["F"] @ external
    expected = space @ np.linalg.solve(space.T @ full["H"] @ space, space.T @ rhs)
    error = np.sum((y - expected) * (full["H"] @ (y - expected)), axis=0)
    assert np.max(error / np.sum(expected * rhs, axis=0)) < 1e-20
    np.testing.assert_allclose(P, full["P_outer"].T @ expected, rtol=1e-10, atol=1e-13)
    n = basis.n[:, None]
    scalar = reduced["P_inner"].T @ fac + MU0 * RI / (2 * n + 1) * sheet
    br = n * (n + 1) / RI * scalar + (RI / RM) ** (n - 1) * external
    np.testing.assert_allclose(br, 0.0, atol=1e-20)


@pytest.mark.parametrize("slope", [0.0, 1e-5])
def test_long_forcing_interval(slope):
    """Recover the asymptotic solution under a held or ramped drive."""
    H = np.diag([1.0, 3.0, 8.0])
    D = np.array([[0.31, 0.02, 0.0], [-0.02, 0.03, -0.01], [0.0, 0.01, 0.009]])
    times = np.array([0.0, 2e5, 4e5])
    start = np.array([5e7, -3e6, 1e4])
    rate = slope * np.array([3e6, 2e7, -2e5])
    forcing = start[:, None] + rate[:, None] * times
    solution = gap_linkage_evolution(
        H,
        np.zeros((3, 1)),
        D,
        times[[0, -1]],
        np.zeros((1, 2)),
        forcing[:, [0, -1]],
        times,
        initial_amplitudes=np.zeros(3),
    )
    # All transients have decayed. D y = f(t) - H D^{-1} f' exactly
    # for the affine particular solution, including the Hall terms.
    drift = H @ np.linalg.solve(D, rate)
    expected = np.linalg.solve(D, forcing[:, 1:] - drift[:, None])
    np.testing.assert_allclose(solution["amplitudes"][:, 1:], expected, rtol=1e-9)
