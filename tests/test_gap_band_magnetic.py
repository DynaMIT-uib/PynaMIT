"""Independent dipole checks for magnetic energy below the cut."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.integrate import quad

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import (
    gap_cap_footprints,
    gap_inductance,
    gap_poloidal_sources,
    gap_radial_rule,
    gap_shell_quadrature,
    shell_current_pairing,
)
from pynamit.simulation.electrodynamics.gap_voltage import gap_line_integrals

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, BE = 6500e3, 13000e3, 3e-5
OCB = 0.72
MOMENT = BE * EARTH_RADIUS_M**3


def _items(tie):
    return gap_current_items(
        1,
        3,
        2,
        current_basis="flux",
        radius_ratio=RI / RC,
        cap_profile="flux",
        tau_o=OCB,
        tau_tie=tie,
    )


def _first(items, name, m):
    return next(
        i
        for i, (kind, _, order, phase) in enumerate(items)
        if kind == name and order == m and phase == "cos"
    )


@pytest.mark.parametrize("tie", [0.0, 0.025, OCB])
def test_oblique_line_currents(tie):
    """Ampere sees one line at the OCB, even for two load edges.

    For m=0 a unit line and its opposite carry a unit cumulative
    current between -x and x. For m=1 two unit cosine lines pair
    as pi/2 exp(-|atanh x - atanh x'|) on the shell.
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    items = _items(tie)
    caps = gap_cap_footprints(field, items, RI, RC, 32, 6)
    for r in (RI, 0.75 * RC, (1 - 1e-8) * RC, RC):
        parts, sheets = gap_shell_quadrature(field, items, RI, RC, r, caps, 24)
        x = np.sqrt(1 - r / RC * (1 - OCB**2))
        # The unweighted area integral is poorly resolved just
        # below the cut. The energy uses its own positive rule.
        if r <= 0.75 * RC or r == RC:
            area = sum(p["solid_angle"].sum() for p in parts)
            assert area == pytest.approx(4 * np.pi, rel=1e-12)
        H = shell_current_pairing(parts, sheets, r)
        north, south = (_first(items, "sheet_" + side, 0) for side in ("north", "south"))
        pair = H[north, north] + H[south, south] - 2 * H[north, south]
        assert pair == pytest.approx(4 * np.pi * np.arctanh(x), rel=1e-11)
        north, south = (_first(items, "sheet_" + side, 1) for side in ("north", "south"))
        assert H[north, north] == pytest.approx(np.pi / 2, rel=1e-12)
        assert H[north, south] == pytest.approx(np.pi / 2 * (1 - x) / (1 + x), rel=1e-12)
        if tie < OCB:
            band = _first(items, "sheet_band_north", 1)
            np.testing.assert_array_equal(H[north], H[band])
            # Mutual term between lines on opposite edges of the band.
            fold = _first(items, "sheet_fold_north", 1)
            xf = np.sqrt(1 - r / RC * (1 - tie**2))
            expected = np.pi / 2 * np.exp(np.arctanh(xf) - np.arctanh(x))
            assert H[north, fold] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("tie", [0.0, 0.025])
def test_constant_current_per_crossing_cosine(tie):
    """Axisymmetric pairing of the two opposite band currents.

    A unit alpha=1/tau on both legs carries 2M/r_c per radian
    per unit tau. Its cumulative current in the band decreases
    linearly to zero at the OCB. Below the first crossing it is
    constant in magnitude, including across the equator.
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    items = _items(tie)
    caps = gap_cap_footprints(field, items, RI, RC, 32, 6)
    indices = [_first(items, "band_" + side, 0) for side in ("north", "south")]
    for r in (RI, 0.75 * RC, RC):
        parts, sheets = gap_shell_quadrature(field, items, RI, RC, r, caps, 24)
        H = shell_current_pairing(parts, sheets, r)
        rho = r / RC
        x0 = np.sqrt(1 - rho + rho * tie**2)
        x1 = np.sqrt(1 - rho + rho * OCB**2)

        def density(x, rho):
            t = np.sqrt((x**2 - (1 - rho)) / rho)
            return (OCB - t) ** 2 / (1 - x**2)

        expected = (OCB - tie) ** 2 * np.arctanh(x0) + quad(
            density, x0, x1, args=(rho,), epsabs=1e-13, epsrel=1e-13
        )[0]
        expected *= 4 * np.pi * (2 * MOMENT / RC) ** 2
        assert H[np.ix_(indices, indices)].sum() == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("tie", [0.0, 0.025])
def test_dipole_poloidal_source(tie):
    """Project the oblique OCB sheet and the band near tangency.

    In the north B_theta/B_r = sqrt(1-x²)/(2x), so for one
    A/radian times cos(phi) the l=m=1 sine moment is
    3 sqrt(1-x²)/(16 x r²). For the first band profile integrate
    this against -2M/r_c d tau using u=asinh(sqrt(rho) tau / sigma).
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    items = _items(tie)
    radii = RC * np.array([0.5, 0.95, 1 - 1e-10])
    rule = {"radius": radii, "weight": np.ones_like(radii)}
    sources = gap_poloidal_sources(
        field, items, RI, RC, SHBasis(1, 1), rule, cap_count=32, closed_count=12
    )
    for r, Q in zip(radii, sources, strict=True):
        rho = r / RC
        x = np.sqrt(1 - rho * (1 - OCB**2))
        expected = 3 * np.sqrt(1 - x**2) / (16 * x * r**2)
        for name in ("sheet_north", "sheet_band_north"):
            i = _first(items, name, 1)
            assert Q[i, -1] == pytest.approx(expected, rel=1e-12, abs=0)
        scale = np.sqrt(r / (RC - r))
        a, b = np.arcsinh(scale * np.array([tie, OCB]))
        integral = quad(
            lambda u, s: np.sqrt(1 - (np.sinh(u) / s) ** 2),
            a,
            b,
            args=(scale,),
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]
        expected = -3 * MOMENT / (8 * RC * r**2) * integral
        i = _first(items, "band_north", 1)
        assert Q[i, -1] == pytest.approx(expected, rel=1e-8, abs=0)


def test_line_integrals_across_the_split_shell():
    """Evaluate a known line source in the belt and all three panels.

    For a north-south line pair the m=0 inverse Laplacian times
    r² is atanh(x) between the lines, constant beyond. A northern
    cosine line instead gives the m=1 exponential Green function.
    Retain only m=0 poloidal harmonics to isolate A_r.
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    items = _items(0.25)
    basis = SHBasis(2, 0)
    options = dict(cap_count=20, closed_count=18, longitude_count=4)
    magnetic = gap_inductance(
        field,
        items,
        RI,
        RC,
        basis,
        equivalent_degree=0,
        radial_rule=gap_radial_rule(RI, RC, 2, nodes_per_piece=6),
        **options,
    )
    stop = 0.9 * RC
    apex = RC / (1 - OCB**2)
    # A through line, short arc, wave-driven band, OCB and open cap.
    L = RC * np.array([0.7, 1 / (1 - 0.13**2), 1 / (1 - 0.56**2), apex / RC, 3.0])
    sign = np.array([1, -1, 1, -1, 1])
    latitude = sign * np.degrees(np.arccos(np.sqrt(RI / L)))
    lines = np.column_stack((latitude, np.zeros_like(latitude)))
    measured, _ = gap_line_integrals(
        field, items, RI, RC, basis, lines, magnetic, node_count=12, end_radius=stop, **options
    )
    north, south = (_first(items, "sheet_" + side, 0) for side in ("north", "south"))
    cosine = _first(items, "sheet_north", 1)
    for j, length in enumerate(L):
        start = np.sin(np.deg2rad(latitude[j]))
        if length < stop:
            start, end = -abs(start), abs(start)
        else:
            end = sign[j] * np.sqrt(1 - stop / length)

        def integrand(x, length, order):
            r = length * (1 - x**2)
            s = np.arctanh(x)
            edge = np.arctanh(np.sqrt(1 - r / apex))
            potential = np.clip(s, -edge, edge) if order == 0 else np.exp(-abs(s - edge)) / 2
            return -2 * MU0 * length * x * potential

        exact = quad(integrand, start, end, args=(length, 0))[0]
        assert measured[j, north] - measured[j, south] == pytest.approx(exact, rel=1e-8)
        exact = quad(integrand, start, end, args=(length, 1))[0]
        assert measured[j, cosine] == pytest.approx(exact, rel=1e-8)
