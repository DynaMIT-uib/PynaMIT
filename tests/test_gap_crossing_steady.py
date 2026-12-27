"""Steady dipole controls at the paper's 1.5 Earth-radius cut.

Tying a closed arc removes its voltage at zero frequency. Moving the
open load to a different inclination still changes its impedance.
Test both effects independently with an axisymmetric wind. Also test
the grazing jump for the nonaxisymmetric wind of the paper.
"""

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_currents import fac_label_matrix
from pynamit.simulation.inductive_gap import assemble_gap, gap_interface_forcing

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC = EARTH_RADIUS_M + 110e3, 1.5 * EARTH_RADIUS_M
OCB = np.radians(70.0)
RM = RI / np.cos(OCB) ** 2
BE, SPEED, U, PEDERSEN = 3e-5, 1e6, 100.0, 5.0
BI = BE * (EARTH_RADIUS_M / RI) ** 3


def _inputs(order, hall):
    inputs = InputPreparation(Nmax=5, Mmax=order, Ncs=6, RI=RI, RM=RM, main_field_B0=BE)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=PEDERSEN * one, hall=hall * one, grid=grid)
    return inputs


def _resistances(x, radius):
    """Series coefficients for the ionosphere and the wave, in ohm.

    For x = |sin(footprint latitude)| and I = -R_I sqrt(1-x²) K_theta
    the two voltage gradients per unit x are 2 x I/(1-x²) times
    these coefficients. The upper one depends on the crossing
    inclination at the chosen radius.
    """
    crossing_squared = 1 - radius / RI * (1 - x**2)
    return 2 * x / (PEDERSEN * (1 + 3 * x**2)), MU0 * SPEED / np.sqrt(1 + 3 * crossing_squared)


def test_matched_steady_zonal_current():
    """Recover the same nonzero closed, edge and cap currents.

    The wind is antisymmetric, with W_theta = 2 U B_I x⁴ sin(theta).
    An ideal connection gives E_theta = 0 on closed lines. On the
    open cap the current is attenuated by Z_I / (Z_I + Z_A), using
    the resistance coefficients above. Match the reference by
    supplying the difference in open-load voltages at r_c.
    """
    inputs = _inputs(0, hall=1e-7)
    grid = inputs.model_grid
    theta = np.deg2rad(grid.theta)
    inputs.set_neutral_wind(
        np.zeros_like(theta), U * np.sin(theta) * np.cos(theta) ** 3, grid=grid
    )
    options = dict(
        alfven_speed=SPEED,
        cap_degree=10,
        closed_count=4,
        load_degree=22,
        max_order=0,
        current_basis="flux",
        cap_profile="flux",
        radial_nodes_per_piece=12,
    )
    whole = assemble_gap(inputs, [0, 1], **options)
    tied = assemble_gap(
        inputs, [0, 1], coupling_radius=RC, arc_speed=SPEED, coupling_interval=200, **options
    )
    port = tied["interface"]
    assert not port["band"].any()
    x0 = np.sin(OCB)
    x = np.sqrt(1 - RI / RC * (1 - port["tau"] ** 2))
    # Integrate (Z_A(R_M) - Z_A(r_c)) times the reference current
    # and 2 x/(1-x²) from the OCB. Its edge voltage is zero.
    z, w = np.polynomial.legendre.leggauss(32)
    u = x0 + (x - x0)[:, None] * (z + 1) / 2
    lower, original = _resistances(u, RM)
    _, local = _resistances(u, RC)
    gradient = 2 * U * BI * RI * u**4 * (original - local) / (lower + original)
    voltage = port["branch"] * (x - x0) / 2 * (gradient @ w)
    match = gap_interface_forcing(tied, voltage, np.zeros_like(port["edge_weight"]))

    def check(system, load_radius, drive=0):
        bottom = system["currents"]
        x = abs(np.cos(np.deg2rad(bottom["grid"].theta)))
        cap = x > x0
        lower, upper = _resistances(x[cap], load_radius)
        exact = -PEDERSEN * U * BI / 2 * np.sqrt(1 - x**2) * x**2 * (1 + 3 * x**2)
        exact[cap] *= lower / (lower + upper)
        y = system["Q"] @ np.linalg.solve(system["D"], system["forcing"][:, 0] + drive)
        K = bottom["current"][0].T @ y
        for region in (cap, ~cap):
            error = np.max(abs(K[region] - exact[region]))
            assert error < 1e-6 * np.max(abs(exact[region]))
        line = bottom["sheet_current"].T @ y[: len(system["items"])]
        north = np.isclose(bottom["sheet_grid"].theta, 90 - np.degrees(OCB))
        # The outward OCB current is the difference in -r sinθ Kθ
        # between the two sides, in amperes per radian.
        lower, upper = _resistances(x0, load_radius)
        closed = PEDERSEN * U * BI * RI / 2 * (1 - x0**2) * x0**2 * (1 + 3 * x0**2)
        expected = closed * upper / (lower + upper)
        np.testing.assert_allclose(line[north], expected, rtol=1e-6)
        return np.mean(line[north])

    reference = check(whole, RM)
    assert check(tied, RM, match) == pytest.approx(reference, rel=1e-6)
    # Without the correction even the exact steady states differ.
    assert abs(check(tied, RC) / reference - 1) > 0.05


def test_truncated_wind_jump_and_reconnection():
    """Average the signed m=1 FAC on adjacent half-degree strips.

    Exclude line currents. Zero incident voltage on the untied band
    reproduces the truncation artefact for this wind. The new band
    and the old independent absorbers have different trial spaces.
    """
    inputs = _inputs(1, hall=8.0)
    grid = inputs.model_grid
    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    speed = U * np.sqrt(15 / (8 * np.pi))
    inputs.set_neutral_wind(
        speed * np.cos(2 * t) * np.cos(p), -speed * np.cos(t) * np.sin(p), grid=grid
    )
    grazing = np.arccos(np.sqrt(RI / RC))
    x0 = np.sin(grazing)
    z, w = np.polynomial.legendre.leggauss(32)
    z, w = (z + 1) / 2, w / 2

    def jump(**options):
        system = assemble_gap(
            inputs,
            [0, 1],
            alfven_speed=SPEED,
            cap_degree=12,
            closed_count=8,
            load_degree=28,
            max_order=1,
            stream_degree=16,
            current_basis="flux",
            radial_nodes_per_piece=12,
            **options,
        )
        items = system["items"]
        fac = system["Q"][: len(items)] @ np.linalg.solve(system["D"], system["forcing"][:, 0])
        mean = []
        for side in (-1, 1):
            # Offset x² from the fold by z² to integrate a possible
            # 1/tau singularity. d(area)/area = dx/(x1-x0).
            x1 = np.sin(grazing + side * np.radians(0.5))
            x = np.sqrt(x0**2 + z**2 * (x1**2 - x0**2))
            weight = w * z * (x1 + x0) / x
            lat = np.degrees(np.arcsin(x))
            # Remove any m=0 component before taking the magnitude.
            signed = []
            for lon in (0, 90, 180, 270):
                alpha = fac_label_matrix(items, lat, np.full_like(x, lon), np.degrees(grazing))
                signed.append(weight @ (-2 * BI * x * (alpha @ fac)))
            mean.append(abs(np.fft.rfft(signed)[1]) / 2)
        return mean[0] / mean[1]

    truncated = jump(outer_radius=RC)
    assert 60 < truncated < 64
    assert jump(coupling_radius=RC) == pytest.approx(truncated, rel=0.01)
    for interval in (5, 200):
        connected = jump(coupling_radius=RC, coupling_interval=interval, arc_speed=SPEED)
        assert 0.97 < connected < 1.01
