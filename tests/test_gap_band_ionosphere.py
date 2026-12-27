"""Ionospheric charge and work below a dipole coupling sphere."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_currents import (
    gap_current_items,
    gap_current_primitives,
)
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI, RC = 6500e3, 9750e3
TAU_O = 0.72
GRAZE = np.sqrt(1 - RI / RC)
OCB = np.sqrt(1 - RI / RC * (1 - TAU_O**2))


def _footprints(order, stream_degree, tie):
    field = MainField(kind="dipole", epoch=2020, B0=3e-5)
    items = gap_current_items(
        order,
        4,
        3,
        current_basis="flux",
        radius_ratio=RI / RC,
        cap_profile="flux",
        tau_o=TAU_O,
        tau_tie=tie,
    )
    bottom = gap_ionosphere_currents(
        field,
        items,
        RI,
        RC,
        SHBasis(3, order),
        equivalent_degree=3,
        stream_degree=stream_degree,
        cap_count=32,
        closed_count=24,
        longitude_count=2 * order + 4,
    )
    return items, bottom


@pytest.mark.parametrize("stream_degree", [None, 5])
@pytest.mark.parametrize("tie", [0, 0.025, TAU_O])
def test_line_current_heat(stream_degree, tie):
    """An OCB current closes across the whole belt including the band.

    For +1 A/rad in the south, -1 in the north, K_theta equals
    1/(RI cos(latitude)) between those circles and zero elsewhere.
    The Pedersen factor for a meridional current is 4x²/(1+3x²),
    x = sin(latitude). Integrate the heat exactly.
    """
    items, bottom = _footprints(0, stream_degree, tie)
    x = np.cos(np.deg2rad(bottom["grid"].theta))
    np.testing.assert_array_equal(bottom["closed"], abs(x) < OCB)
    np.testing.assert_array_equal(bottom["band"], (abs(x) > GRAZE) & (abs(x) < OCB))
    assert bottom["area"][bottom["band"]].sum() / (4 * np.pi * RI**2) == pytest.approx(
        OCB - GRAZE, abs=1e-13
    )

    kinds = [item[0] for item in items]
    K = bottom["current"]
    y = np.zeros(K.shape[1])
    for side, sign in (("north", -1), ("south", 1)):
        cap = kinds.index(f"sheet_{side}")
        y[cap] = sign
        if tie < TAU_O:
            # Counterflow on the two coincident legs is invisible
            # to the ionosphere, which sees their sum.
            band = kinds.index(f"sheet_band_{side}")
            np.testing.assert_array_equal(K[:, cap], K[:, band])
    south, east = K.transpose(0, 2, 1) @ y
    np.testing.assert_allclose(south * RI * np.sqrt(1 - x**2), bottom["closed"], atol=1e-13)
    np.testing.assert_allclose(east * RI, 0, atol=1e-13)
    heat = 4 * np.pi * 0.2 * (np.arctanh(OCB) - np.arctan(np.sqrt(3) * OCB) / np.sqrt(3))
    load = gap_ionospheric_load(bottom, 0.2, 0.1)
    assert y @ load @ y == pytest.approx(heat, rel=2e-12)


@pytest.mark.parametrize("stream_degree", [None, 5])
def test_potential_work(stream_degree):
    """Compare voltage work with the radial and line currents.

    A nonzonal gradient tests the jumps and the odd-order polar
    tail of each cap. Every continuous free stream does zero work.
    """
    items, bottom = _footprints(2, stream_degree, 0.025)

    def potential(grid):
        t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
        return np.sin(t) * np.cos(t) * np.cos(p) + np.sin(t) ** 2 * np.sin(2 * p)

    grid = bottom["grid"]
    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    south = np.cos(2 * t) * np.cos(p) + np.sin(2 * t) * np.sin(2 * p)
    east = -np.cos(t) * np.sin(p) + 2 * np.sin(t) * np.cos(2 * p)
    gradient = np.stack((south, east)) / RI
    work = gap_ionospheric_forcing(bottom, -gradient)
    radial = bottom["jr"] @ (bottom["area"] * potential(grid))
    line = bottom["sheet_current"] @ (bottom["sheet_weight"] * potential(bottom["sheet_grid"]))
    # Scale by Cauchy-Schwarz, including the narrow tied interval.
    norm = np.sqrt(np.sum(bottom["current"] ** 2 * bottom["area"], axis=(0, 2)))
    norm *= np.sqrt(np.sum(gradient**2 * bottom["area"]))
    work[: len(items)] -= radial + line
    assert np.max(abs(work) / norm) < 1e-10


@pytest.mark.parametrize("tie", [0, 0.3, TAU_O])
def test_ocb_strips_across_the_fold(tie):
    """Count each leg once and integrate across all reached panels.

    The m=0 first profile is unity in alpha except on the untied
    band, where it is 1/tau. The m=1 first cap mode is proportional
    to cos(latitude) and has a cubic flux primitive.
    """
    items, bottom = _footprints(1, 5, tie)
    edge = np.degrees(np.arcsin(OCB))
    widths = np.array([0.5, 0, 1e-5, 18, 25, 90 - edge])
    strips = gap_current_primitives(bottom, items, edge, widths)
    np.testing.assert_array_equal(strips["open"][:, 1], 0)
    np.testing.assert_array_equal(strips["closed"][:, 1], 0)
    low = np.sin(np.radians(edge - widths)) ** 2
    tau = np.sqrt(np.maximum(0, (low - GRAZE**2) * RC / RI))
    high = np.cos(np.radians(edge + widths))
    flux = 3e-5 * EARTH_RADIUS_M**3 / RI
    kinds = [item[0] for item in items]
    for h, side in enumerate(("north", "south")):
        signed = flux * (2 * h - 1)
        cap = strips["open"][h, :, 0] / signed
        belt = strips["closed"][h, :, 0] / signed
        polar = np.sqrt(1 - OCB**2)
        np.testing.assert_allclose(cap[:, kinds.index(side)], polar**2 - high**2, atol=2e-15)
        first = next(i for i, (name, _, m, _) in enumerate(items) if name == side and m == 1)
        cubic = 2 * np.sqrt(2) * (polar**3 - high**3) / (3 * polar)
        np.testing.assert_allclose(cap[:, first], cubic, atol=2e-15)
        np.testing.assert_allclose(belt[:, 0], np.maximum(0, GRAZE**2 - low), atol=2e-15)
        line = strips["line"][h, 0]
        assert line[kinds.index(f"sheet_{side}")] == 1
        if tie < TAU_O:
            expected = 2 * RI / RC * (TAU_O - np.maximum(tau, tie))
            np.testing.assert_allclose(belt[:, kinds.index(f"band_{side}")], expected, atol=2e-15)
            assert line[kinds.index(f"sheet_band_{side}")] == 1
            fold = kinds.index(f"sheet_fold_{side}")
            assert line[fold] == 0
            np.testing.assert_array_equal(strips["closed"][h, :, 0, fold], tau <= tie)
        if tie:
            expected = RI / RC * np.maximum(0, tie**2 - tau**2)
            np.testing.assert_allclose(belt[:, kinds.index("tied")], expected, atol=2e-15)
            index = kinds.index("sheet_tied")
            assert line[index] == (1 - 2 * h if tie == TAU_O else 0)
            inside = (tau <= tie) & (tie < TAU_O)
            np.testing.assert_array_equal(strips["closed"][h, :, 0, index], (1 - 2 * h) * inside)
