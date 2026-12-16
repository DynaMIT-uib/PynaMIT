"""A dipole current band that approaches a fixed separatrix sheet."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial import legendre

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance, gap_radial_rule
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_load,
)

RI, RM, SPEED = 6500e3, 9567.15e3, 1e6
pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def band_integrals(p):
    """Integrate the explicit B_phi and both sheet losses over z."""
    nodes, weights = legendre.leggauss(96)
    z, w = (1 + nodes) / 2, weights / 2
    x = np.sqrt(1 - (RI / RM) * (1 - z * z))
    F = (1 - z) ** p
    weight = 2 * np.pi * w * F**2 / (1 - z * z)
    energy = MU0 * RM * (weight @ (z * (x - z) / (1 - z * z)))
    lower = (5 / 89) * (weight @ (4 * x * z / (1 + 3 * x * x)))
    upper = MU0 * SPEED * (weight @ (2 * z / np.sqrt(1 + 3 * z * z)))
    return np.array([energy, lower, upper])


def test_sheet_and_current_band():
    """Compare energy and losses with an exact poloidal current."""
    field = MainField(kind="dipole", epoch=2020, B0=3e-5)
    basis = SHBasis(2, 0)
    items = gap_current_items(0, 1, 15)
    args = field, items, RI, RM
    top = gap_upper_boundary(*args, cap_count=64, longitude_count=6)
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * SPEED**2)
    load = gap_alfven_load(top, density, max_order=0, load_degree=36)
    currents = gap_ionosphere_currents(*args, basis, equivalent_degree=0, longitude_count=6)
    work = gap_ionospheric_load(currents, 5 / 89, 8 / 89)
    rule = gap_radial_rule(RI, RM, 2, nodes_per_piece=32)
    magnetic = gap_inductance(
        *args, basis, equivalent_degree=0, longitude_count=6, radial_rule=rule
    )
    nodes, w = legendre.leggauss(32)
    z = (nodes + 1) / 2
    # At R_M set jr = -F'(z)/R_M^2 and add -1 A/rad on the rim.
    north = top["branch"] > 0
    Bz = np.mean(top["field"][0, north] / top["tau"][north])
    previous = None
    for p in (4, 8, 16):
        y = np.zeros(len(items))
        for j, (kind, k, _, _) in enumerate(items):
            if kind == "sheet_north":
                y[j] = -1
            elif kind == "north":
                mode = legendre.legval(nodes, np.eye(k + 1)[-1]) * np.sqrt(2 * k + 1)
                y[j] = np.sum(w * mode * p * (1 - z) ** (p - 1)) / (2 * RM**2 * Bz)
        jr = top["jr"].T @ y
        np.testing.assert_allclose(
            RM**2 * jr[north], p * (1 - top["tau"][north]) ** (p - 1), atol=2e-11
        )
        np.testing.assert_allclose(top["area"] @ jr, 2 * np.pi, atol=1e-10)
        expected = band_integrals(p)
        direct = [0.5 * y @ magnetic["H"] @ y, y @ work @ y, y @ load["D"] @ y]
        np.testing.assert_allclose(direct, expected, rtol=2e-7, atol=0)
        # The band cancels a fixed rim current in every case,
        # yet its ordinary upper endpoint grows without bound.
        assert np.isclose((top["sheet_current"].T @ y).min(), -1)
        if previous is not None:
            assert np.all(expected < 0.35 * previous)
        previous = expected
