"""Test the wind reference and projected time evolution."""

import numpy as np
import pytest
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_volume as M
from experiments.gap_native import order_evolution as E
from experiments.gap_native import order_study as S
from experiments.gap_native import order_voltages as V
from experiments.gap_native.igrf_pairing import RI, RM
from kompe.constants import MU0

from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_eighth_harmonic():
    """Resolve a harmonic hidden from both longer arcs."""
    phi = np.arange(64) * (2 * np.pi / 64)
    voltage = np.exp(8j * phi)
    short = B.arc(voltage, 64, steps=0.5, starts=32)[0]
    np.testing.assert_allclose(short, 0.25j * np.exp(8j * phi[::2]), atol=2e-15)
    for width in (45, 90):
        np.testing.assert_allclose(V.adjacent(short, width), 0, atol=2e-15)
    expected = np.zeros(17)
    expected[8] = 0.25
    np.testing.assert_allclose(V.spectrum(short), expected, atol=2e-15)
    with pytest.raises(ValueError, match="longitude grid"):
        B.arc(voltage, 64, steps=0.5, starts=8)


def test_restrict_upper_potential():
    """Keep both branches, the shared trace and the single gauge."""
    tau = np.array([0, 0.25, 0.8, 0.1, 0.64])
    branch = np.array([1, 1, 1, -1, -1])
    phi = np.arange(len(tau)) * 0.77

    def sample(order, degree):
        profiles = []
        for m in range(order + 1):
            f, _ = _load_profiles(m, degree, tau, branch)
            for phase in (np.cos, np.sin) if m else (np.cos,):
                profiles.append(f * phase(m * phi))
        return np.vstack(profiles)

    full = sample(S.LOAD, S.DEGREE)
    np.testing.assert_array_equal(full[S.load_indices(8, 44)], sample(8, 44))


def test_sheet_mutual_energy():
    """Recover the two surface pairings by all-space integration."""
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    sample = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=16)
    above, below = G._radial_rows(rule, sample["radius"])
    for k in (1, 4, 16):
        _, weights, lower, upper, _ = M.radial_fields(rule, sample, above, below, k)
        fields = np.stack((lower, upper))
        actual = (fields * weights) @ fields.T
        # A unit rotated sheet produces a continuous poloidal P.
        # Evaluate each P on both sheets and pair it with K.
        factor = 4 * np.pi * k * (k + 1) * MU0 / (2 * k + 1) ** 2
        mutual = RI**2 * RM * (RI / RM) ** k
        expected = factor * np.array([[RI**3, mutual], [mutual, RM**3]])
        np.testing.assert_allclose(actual, expected, rtol=2e-13)


def test_eliminate_hall_sheet():
    """Recover a nonsymmetric three-current circuit with one null."""
    fac = np.array([[0.4]])
    streams = np.array([[-0.6, 0.8]])
    Q = np.array([[1, 0, 0], [0.4, -0.6, 0.8]])
    H = np.array([[2.3, 0.1], [0.1, 1.1]])
    D = np.array([[1.2, 2.3, -3.1], [-2.3, 0.45, 1.2], [3.1, -1.2, 1.5]])
    force = np.array([0.5, -0.8j, 1.3])
    X, offset, reduced, rhs, _ = E.eliminate((fac, streams), D, force)
    np.testing.assert_allclose(Q @ X, np.eye(2), atol=2e-15)
    np.testing.assert_allclose(Q @ offset, 0, atol=2e-15)
    assert np.linalg.eigvalsh(reduced + reduced.T).min() > 0
    for omega in (0, 0.1, 13):
        exact = np.linalg.solve(D + 1j * omega * (Q.T @ H @ Q), force)
        y = X @ np.linalg.solve(reduced + 1j * omega * H, rhs) + offset
        np.testing.assert_allclose(y, exact, rtol=1e-13)
    with pytest.raises(ValueError, match="span"):
        E.eliminate((fac, streams * 0), D, force)


def test_nested_line_voltage_solve():
    """Compare a restricted circuit solve with direct reassembly."""
    from experiments.gap_native.line_voltages import restrict

    from pynamit import InputPreparation, Simulation
    from pynamit.simulation import inductive_gap as gap

    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=6, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    inputs.set_neutral_wind(
        20 * np.sin(theta) + 10 * np.cos(2 * theta) * np.cos(phi),
        -10 * np.cos(theta) * np.sin(phi),
        grid=grid,
    )
    opts = dict(
        upper_closure="common",
        alfven_speed=1e6,
        max_order=1,
        load_degree=12,
        radial_nodes_per_piece=24,
    )
    large = gap.assemble_gap(
        inputs, [0, 0.5], cap_degree=5, closed_count=6, reconstruct=True, **opts
    )
    sim = Simulation.from_inputs(inputs)
    sim.evolve_inductive_gap([0, 0.5], cap_degree=3, closed_count=3, **opts)
    run = sim.results.reconstruct_gap()
    small = run.system
    expected = run.at(0.5).amplitudes
    # Express alternate independent currents in different units.
    # Restriction in these units must preserve the physical state.
    scale = np.ones(len(large["H"]))
    scale[::2] = 1e-7
    large["Q"] *= scale
    large["forcing"] *= scale[:, None]
    for key in ("H", "D"):
        large[key] *= np.outer(scale, scale)
    x, rate, errors = restrict(large, 1, 3, 3)
    assert max(errors) < 1e-8
    # Match the physical tube and magnetic moments in their
    # respective bases. The independent circuit bases can differ.
    retained = [large["items"].index(it) for it in small["items"]]
    retained.extend(range(len(large["items"]), len(x)))
    actual = np.column_stack((x[retained, 1], rate[retained, 1]))
    # Per-component absolute tolerances in the units of each kind.
    kinds = np.array([it[0] for it in small["items"]] + ["magnetic"] * len(run.basis.n))
    for kind in np.unique(kinds):
        take = kinds == kind
        scale = abs(expected[take]).max(axis=0)
        assert np.all(abs(actual[take] - expected[take]) < 1e-7 * scale)
