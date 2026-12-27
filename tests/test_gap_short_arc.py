"""Inductance and external flux of a dipole arc above the cut."""

import numpy as np
import pytest
from kompe import SphericalGrid
from kompe.constants import MU0

from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.electrodynamics.gap_inductance import _radial_rows, gap_radial_rule
from pynamit.simulation.inductive_gap import assemble_gap, evolve_gap, gap_interface_forcing

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6.5e6, 9.75e6, 19.5e6
SPEED = 1e6


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("interval", [1, 0.05, 0.005, 0.001])
def test_short_arc_ribbon(m, interval):
    """Test a physical loop against field bounds and Stokes' law.

    The return is on r_c at fixed longitude, beneath the arc.
    In each meridian the enclosed ribbon has radial thickness
    L(a²-x²), x = cos(theta), |x| < a, and outward normal e_phi.
    """
    inputs = InputPreparation(Nmax=5, Mmax=m, Ncs=6, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    system = assemble_gap(
        inputs,
        [0, 1],
        coupling_radius=RC,
        coupling_interval=interval,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        cap_degree=2,
        closed_count=2,
        load_degree=8,
        max_order=m,
        current_basis="flux",
        radial_nodes_per_piece=12,
    )
    a = system["attrs"]["tau_tie"]
    L = RC / (1 - a**2)
    nodes, w = np.polynomial.legendre.leggauss(40)
    # On a shell r = L(1-u²), the two radial sources at ±u give
    # the toroidal lower bound from the Fourier Green function.
    # B_phi = mu0 I(phi)/(r sin(theta)) in the ribbon, zero outside,
    # has exactly the prescribed curl. Removing its gradient part
    # only decreases the energy. The two bounds agree to order a³.
    u = a * (nodes + 1) / 2
    lower = np.pi * MU0 * L * a / m * (w @ (-u * np.expm1(-2 * m * np.arctanh(u))))
    upper = 2 * np.pi * MU0 * L * a * (w @ (u * np.arctanh(u)))
    # For unit incident B_r = Y_lm on r_c, integrate B_phi through
    # the ribbon. Only the opposite azimuthal phase contributes.
    # B_phi = (r/r_c)^(l-1) d_phi Y_lm / (l sin(theta)). Integrate
    # r B_phi by Gauss quadrature in the local ribbon thickness.
    basis = inputs.geometry.poloidal_basis
    degree = basis.n
    x = a * nodes
    width = (a**2 - x**2) / (1 - a**2)
    t, dt = np.polynomial.legendre.leggauss(4)
    radius = 1 + width[:, None] * (t + 1) / 2
    radial = width[:, None] * np.einsum("r,xrk->xk", dt / 2, radius[:, :, None] ** degree)
    decaying = width[:, None] * np.einsum("r,xrk->xk", dt / 2, radius[:, :, None] ** (-degree - 1))
    for phase, longitude, sign in (("cos", 90.0 / m, 1), ("sin", 0.0, -1)):
        # The passing current is one independent ribbon circuit.
        row = next(
            i
            for i, (kind, _, order, parity) in enumerate(system["items"])
            if (kind, order, parity) == ("sheet_tied", m, phase)
        )
        j = np.argmax(abs(system["Q"][row]))
        assert system["Q"][row, j] == pytest.approx(1)
        assert lower <= system["H"][j, j] <= upper
        grid = SphericalGrid(theta=np.degrees(np.arccos(x)), phi=np.full_like(x, longitude))
        Y = basis.scalar_evaluation_array(grid, persist=False) * (basis.m == m)
        angular = sign * np.pi * m * a * w / (1 - x**2)
        # On the cut itself the same harmonic gives the projected
        # path. Check the voltage adjoint in V per T/s.
        port = system["interface"]
        phase_value = np.cos if phase == "cos" else np.sin
        test = port["edge_branch"] * port["edge_weight"] * (port["edge_name"] == "inner")
        test *= phase_value(m * port["edge_longitude"])
        path = RC**2 * (angular @ Y) / (degree * (degree + 1))
        error = np.max(abs(test @ port["edge_inductive_voltage"] - path)) / np.max(abs(path))
        assert error < 1e-10
        flux = RC**2 * (angular @ (Y * radial)) / degree
        error = np.max(abs(system["F"][j] - flux)) / np.max(abs(flux))
        assert error < 1e-11
        # A decaying test field gives the trace inside the loop
        # by reciprocity. Schmidt normalization gives (2l+1) N=4π.
        trace = -MU0 / (4 * np.pi) * (angular @ (Y * decaying)) / (degree + 1)
        inner = trace * (RI / RC) ** degree
        # Each lower equivalent sheet tests the corresponding
        # inner harmonic of the ribbon without leg cancellation.
        mutual = RI**2 * degree * (degree + 1) * (4 * np.pi / (2 * degree + 1)) * inner
        error = np.max(abs(system["H"][j, -degree.size :] - mutual)) / np.max(abs(mutual))
        assert error < 1e-11
        interior, exterior = system["circuit_traces"]
        assert np.max(abs(exterior[j] - trace)) < 1e-11 * np.max(abs(trace))
        assert np.max(abs(interior[j] - inner)) < 1e-11 * np.max(abs(inner))
        for name, target in (("P_outer", trace), ("P_inner", inner)):
            # The two legs separately have finite traces. Allow
            # roundoff in subtracting them from the passing arc.
            terms = system["Q"][:, j, None] * system[name]
            roundoff = 16 * np.finfo(float).eps * np.max(np.sum(abs(terms), axis=0))
            assert np.max(abs(terms.sum(axis=0) - target)) < roundoff + 1e-11 * np.max(abs(target))


@pytest.mark.parametrize("coordinate", ["crossing", "flux"])
def test_radial_integration_at_the_last_tied_tube(coordinate):
    """Integrate an analytic field through and across the new panels."""
    items = gap_current_items(
        1,
        3,
        2,
        current_basis="flux",
        cap_profile="flux",
        radius_ratio=RI / RC,
        tau_o=np.sqrt(1 - RC / RM),
        tau_tie=5e-5,
    )
    rule = gap_radial_rule(RI, RC, 5, nodes_per_piece=20, coordinate=coordinate, items=items)
    edges = rule["edges"]
    assert len(edges) > 2
    target = RC * (1 - (0.4 * edges[:-1] + 0.6 * edges[1:]) ** 2)
    above, below = _radial_rows(rule, target)
    r = rule["radius"] / RC
    for n in (0, 2, 5):

        def primitive(x, power=n + 1):
            return RC * (x / RC) ** power / power

        np.testing.assert_allclose(
            above @ r**n, primitive(RC) - primitive(target), atol=1e-8, rtol=1e-12
        )
        np.testing.assert_allclose(
            below @ r**n, primitive(target) - primitive(RI), atol=1e-8, rtol=1e-12
        )


def test_ribbon_step_with_hall():
    """Invert the step current directly in the Laplace domain."""
    inputs = InputPreparation(Nmax=3, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    options = dict(
        coupling_radius=RC,
        coupling_interval=0.001,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        cap_degree=2,
        closed_count=3,
        load_degree=7,
        max_order=1,
    )
    times = np.array([0.0, 1.0, 10.0, 100.0])
    system = assemble_gap(inputs, times, **options)
    p = system["interface"]
    generator = {}
    for prefix, mask in (("", p["band"]), ("edge_", p["edge_name"] != "cap")):
        g = (
            1e3
            * mask
            * p[prefix + "branch"]
            * p[prefix + "tau"] ** 2
            * np.cos(p[prefix + "longitude"])
        )
        generator[prefix + "potential"] = np.column_stack((g, g))
    rhs = gap_interface_forcing(system, **generator)[:, 0]
    sol = evolve_gap(inputs, times, driver_times=[0, 100], generator=generator, **options)
    H, D = system["H"], system["D"]
    np.testing.assert_array_equal(sol.amplitude[0], 0.0)
    # Midpoint Talbot contour for the step response
    # (D + s H)^-1 rhs / s. Pair the two complex conjugate halves.
    count = 18
    theta = (np.arange(count) + 0.5) * np.pi / count
    cot = 1 / np.tan(theta)
    z = 0.4 * count * theta * (cot + 1j)
    weights = 0.4 * np.exp(z) * (1 + 1j * (theta * (cot**2 + 1) - cot)) / z
    for t, y in zip(times[1:], sol.amplitude.values[1:], strict=True):
        reference = np.zeros_like(y)
        for node, w in zip(z, weights, strict=True):
            A = D + (node / t) * H
            scale = np.sqrt(abs(A.diagonal()))
            current = np.linalg.solve(A / np.outer(scale, scale), rhs / scale) / scale
            reference += (w * current).real
        delta = y - reference
        assert np.sqrt(abs(delta @ D @ delta) / (reference @ D @ reference)) < 1e-8


def test_stiff_ramp_and_jump():
    """Resolve both a picosecond loop and a 10 s circuit exactly."""
    H = np.diag([1e-12, 10.0])
    D = np.eye(2)
    knots = np.array([0.0, 1.0, 1.0, 3.0])
    external = np.array([[0.0, 0.0, 1.0, 3.0]])
    F = H[:, :1]
    times = np.array([0.0, 1e-12, 1e-10, 0.1, 1.0, 2.0, 3.0])
    state = gap_linkage_evolution(
        H,
        F,
        D,
        knots,
        external,
        np.vstack([knots, knots]),
        times,
        initial_amplitudes=np.zeros(2),
        resolve_fast_modes=True,
        return_rates=True,
    )
    tau = H.diagonal()[:, None]
    growth = -np.expm1(-times / tau)
    y = times - tau * growth
    rate = growth.copy()
    # At t=1, the unit flux jump causes a unit drop in y_fast.
    # Subsequent unit flux slope contributes -tau to the drive.
    active = times >= 1
    decay = np.exp(-(times[active] - 1) / tau[0, 0])
    y[0, active] -= decay + tau[0, 0] * (1 - decay)
    rate[0, active] += (1 / tau[0, 0] - 1) * decay
    np.testing.assert_allclose(state["amplitudes"], y, atol=1e-14, rtol=1e-11)
    np.testing.assert_allclose(state["amplitude_rate"], rate, atol=1e-14, rtol=1e-11)
