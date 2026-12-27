"""Independent field energy and Faraday checks on exterior ribbons."""

import shutil

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.geomagnetism.open_flux import _apex_rim, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_crossing_arcs import crossing_arcs
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_chart
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6500e3, 9750e3, 19500e3
PHI = np.arange(32) * 360 / 32


def _arcs(field, interval):
    flux = open_flux_per_longitude(field, RM, PHI)
    rim = _apex_rim(field, RI, flux)
    chart = crossing_chart(field, RI, RC, rim, interval, 1e6)
    items = gap_current_items(
        1,
        2,
        2,
        current_basis="flux",
        cap_profile="flux",
        radius_ratio=RI / RC,
        tau_o=chart["tau_o"],
        tau_tie=chart["tau_tie"],
    )
    basis = SHBasis(4, 4)
    arcs = crossing_arcs(chart, items, basis, 2, rows=16, intervals=4, order=3)
    # The field with Y = sin(theta) sin(phi) has W_theta = cos(phi).
    grid = SphericalGrid(theta=[90.0], phi=[90.0])
    y = basis.scalar_evaluation_array(grid, persist=False)[0]
    j = np.argmax((basis.n == 1) * y)
    return chart, items, basis, arcs, j


@pytest.mark.parametrize("interval", [0.001, 5.0, 100.0])
def test_dipole_compact_field(interval):
    """Integrate the dipole ribbon directly in latitude and radius."""
    chart, items, _, arc, j = _arcs(MainField(B0=3e-5), interval)
    a = chart["tau_tie"]
    # x = sin(latitude), thickness in units of the cut radius.
    u, w = _unit_gauss(32)
    angle = np.arcsin(a)
    x = np.sin(angle * u)
    thickness = (a**2 - x**2) / (1 - a**2)
    rise = thickness[:, None] * u
    dA = 2 * angle * (w * thickness)[:, None] * w
    q = (x[:, None] ** 2 + rise) / ((1 + rise) * a**2)
    # Current per radian in the two lowest regular modes, and
    # on the line. Positive outward sheet opposes the regular FAC.
    circulation = np.stack((q - 1, q**2 - q, np.ones_like(q)))
    for m in (0, 1):
        indices = [
            i
            for i, (name, p, order, phase) in enumerate(items)
            if order == m
            and phase == "cos"
            and (name == "sheet_tied" or (name == "tied" and p.index < 2))
        ]
        H = arc["H"][np.ix_(indices, indices)]
        if m == 0:
            # The particular H_phi is already divergence-free.
            weight = dA / np.sqrt(1 - x[:, None] ** 2)
            exact = (
                2
                * np.pi
                * MU0
                * RC
                * np.einsum("ij,kij,lij->kl", weight, circulation, circulation)
            )
            np.testing.assert_allclose(H, exact, rtol=1e-11)
            upper = exact[-1, -1] / 2
        else:
            # Pure toroidal energy bounds the projected field from
            # below. Keeping the trial field gives an upper bound.
            L = RC / (1 - a**2)
            radial = a * u
            lower = 2 * np.pi * MU0 * L * a * (w @ (-radial * np.expm1(-2 * np.arctanh(radial))))
            assert lower <= H[-1, -1] <= upper * (1 + 1e-13)
            F = np.pi * np.sum(2 * (1 + rise) * dA * circulation, axis=(1, 2))
            C = -MU0 * RC / 8 * np.sum(dA * circulation / (1 + rise) ** 2, axis=(1, 2))
            np.testing.assert_allclose(arc["F"][indices, j], F, rtol=1e-11)
            np.testing.assert_allclose(arc["C"][j, indices], C, rtol=1e-11)
            assert arc["edge_path"][0, j] == pytest.approx(2 * np.pi * angle, rel=1e-12)
            np.testing.assert_allclose(arc["path"][indices[-1]], arc["edge_path"][0], atol=1e-14)


@pytest.mark.skipif(shutil.which("cc") is None, reason="Fixed IGRF uses a native evaluator.")
def test_traced_arc_stokes():
    """Compare the projected volume source with both actual paths."""
    from experiments.gap_native.fixed_igrf import FixedIGRF

    field = TracedMainField(FixedIGRF((RI - EARTH_RADIUS_M) / 1e3), RI)
    chart, items, basis, arc, j = _arcs(field, 5.0)
    i = items.index(("sheet_tied", chart["tau_tie"], 1, "cos"))
    half = np.arcsin(chart["physical_tie"])
    u, w = _unit_gauss(32)
    angle = u[:, None] * half
    r = chart["tie"] * np.cos(angle) ** 2
    cut = np.full_like(r, chart["r0"])
    path = regular = decaying = 0.0
    # W . dn = (n cross dn)_y. Follow the actual arc and return
    # along the curve on the cut at fixed apex longitude.
    for side in (-1, 1):
        weight = -side * w[:, None] * half * np.cos(np.radians(PHI)) * 2 * np.pi / len(PHI)
        e, _, ea, _ = _direction(chart, side, cut, angle)
        path += np.sum(weight * np.cross(e, ea)[..., 1])
        e, er, ea, _ = _direction(chart, side, r, angle)
        tangent = ea - (2 * r * np.tan(angle))[..., None] * er
        moment = weight * np.cross(e, tangent)[..., 1]
        regular += np.sum(moment * (r / cut) ** 2)
        decaying += np.sum(moment * cut / r)
    assert arc["path"][i, j] == pytest.approx(path, rel=1e-12)
    assert arc["F"][i, j] == pytest.approx(regular - path, rel=1e-11, abs=0)
    n = basis.n
    G = 4 * np.pi * n * (n + 1) / (MU0 * RC)
    assert arc["C"][j, i] * G[j] == pytest.approx(decaying - path, rel=1e-11, abs=0)
    # Even after subtracting the potential energy of the trace
    # there is a positive confined field for every tied current.
    residual = arc["H"] - arc["C"].T @ (G[:, None] * arc["C"])
    active = np.flatnonzero(arc["H"].diagonal())
    assert np.linalg.eigvalsh(residual[np.ix_(active, active)])[0] > 0
