"""Dipole arcs above the coupling sphere, in isolation."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.integrate import quad

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_connector import add_connector_energy, connector_limit
from pynamit.simulation.electrodynamics.gap_currents import ClosedFluxProfile, gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance, gap_radial_rule

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC = 6500e3, 9750e3
BE, SPEED = 3e-5, 1e6


def test_tie_limit_is_one_exterior_transit():
    """Integrate ds in magnetic latitude instead of crossing cosine."""
    tau_o = 0.73
    assert connector_limit(RC, tau_o, 0, SPEED) == 0
    assert connector_limit(RC, tau_o, 100, SPEED) == tau_o

    def ds(latitude):
        return np.hypot(np.cos(latitude) ** 2, np.sin(2 * latitude))

    for interval in (0.01, 5, 20):
        tau = connector_limit(RC, tau_o, interval, SPEED)
        apex = RC / (1 - tau**2)
        time = 2 * apex * quad(ds, 0, np.arcsin(tau))[0] / SPEED
        assert time == pytest.approx(interval, rel=2e-14)
    with pytest.raises(ValueError, match="interval"):
        connector_limit(RC, tau_o, -1, SPEED)
    with pytest.raises(ValueError, match="speed"):
        connector_limit(RC, tau_o, 5, np.nan)


@pytest.mark.parametrize("tau", [0.001, 0.5, 0.8])
def test_exterior_flux_ribbons_and_poloidal_work(tau):
    """Check arc self energy, both sheet couplings and regular drive.

    Suppress volume sources below the cut to isolate the arc, keeping
    the ionospheric harmonics and a unit upper rotational moment.
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    basis = SHBasis(3, 1)
    apex = RC / (1 - tau**2)
    items = [
        ("tied", ClosedFluxProfile(0, RC / apex), 0, "cos"),
        ("sheet_tied", tau, 0, "cos"),
        ("north", 0, 1, "cos"),
        ("sheet_tied", tau, 1, "cos"),
    ]
    n = len(items)
    k = np.flatnonzero((basis.n == 3) & (basis.m == 1))[-1]  # sine
    moments = np.zeros((n, len(basis.n)))
    moments[2, k] = 1.0
    lower = gap_inductance(
        field,
        items,
        RI,
        RC,
        basis,
        equivalent_degree=3,
        radial_rule=gap_radial_rule(RI, RC, 3, nodes_per_piece=4),
        sources=np.zeros((4, n, len(basis.n))),
        toroidal=np.zeros((n, n)),
        upper_moments=moments,
    )
    add_connector_energy(
        lower, field, items, RI, RC, basis, tau, nodes_per_piece=16, longitude_count=6
    )
    H = lower["H"]
    np.testing.assert_allclose(H, H.T, rtol=1e-14)
    np.testing.assert_allclose(H[:n, :n], lower["poloidal"][:n, :n] + lower["toroidal"])

    # Axisymmetry. For psi=M/L, the exterior ribbon law gives
    # J dpsi = (2 L² x/M) (2 M x/r_c) dx. The enclosed current per
    # radian is 1 for the passing sheet and -(psi-psi_edge) for
    # unit alpha (Earth-like polarity). Integrate 2 pi mu0 J I_i I_j.
    x, w = np.polynomial.legendre.leggauss(64)
    x, w = tau * (x + 1) / 2, tau * w / 2
    dipole = BE * EARTH_RADIUS_M**3
    current = np.stack((-dipole / RC * (tau**2 - x**2), np.ones_like(x)))
    weight = 8 * np.pi * MU0 * RC * x**2 / (1 - x**2) ** 2
    exact = (current * (w * weight)) @ current.T
    np.testing.assert_allclose(H[:2, :2], exact, rtol=1e-8)

    # Passing sheet cos(lon) in A/rad. Along its two half arcs,
    # Y_31 = sqrt(3/8) sqrt(1-x²) (5 x² - 1) sin(lon). Projection
    # onto -rhat x grad Y_31 cancels the meridional line Jacobian.
    def measure(x):
        return 2 * np.pi * apex * np.sqrt(3 / 8) * np.sqrt(1 - x**2) * (5 * x**2 - 1)

    norm = lower["norms"][k]
    regular = quad(lambda x: measure(x) * (1 - x**2) ** 3, 0, tau)[0]
    decaying = quad(lambda x: measure(x) * (RC / (apex * (1 - x**2))) ** 4, 0, tau)[0]
    P_cut = MU0 * decaying / (RC * 7 * norm * 12)
    P_inner = P_cut * (RI / RC) ** 3
    assert lower["P_outer"][3, k] == pytest.approx(P_cut, rel=1e-8, abs=0)
    assert lower["P_inner"][3, k] == pytest.approx(P_inner, rel=1e-8, abs=0)
    assert H[3, 2] == pytest.approx(RC**2 * P_cut, rel=1e-8)
    assert H[3, n + k] == pytest.approx(RI**2 * 12 * norm * P_inner, rel=1e-8)
    assert lower["F"][3, k] == pytest.approx(apex * regular * (apex / RC) ** 2 / 12, rel=1e-8)


def test_connector_recovers_an_uncut_nonaxisymmetric_circuit():
    """A cut anywhere along a closed line cannot change its field."""
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    basis = SHBasis(5, 1)
    tau = 0.5
    apex = RC / (1 - tau**2)
    items = gap_current_items(
        1,
        2,
        1,
        current_basis="flux",
        radius_ratio=RI / RC,
        cap_profile="flux",
        tau_o=0.7,
        tau_tie=tau,
    )
    whole = [
        ("closed", ClosedFluxProfile(0, RI / apex), 1, "cos"),
        ("closed", ClosedFluxProfile(1, RI / apex), 1, "cos"),
        ("sheet_closed", 0, 1, "cos"),
    ]
    rule = dict(equivalent_degree=5, cap_count=20, closed_count=20, longitude_count=6)
    split = gap_inductance(field, items, RI, RC, basis, **rule)
    add_connector_energy(
        split, field, items, RI, RC, basis, tau, nodes_per_piece=16, longitude_count=6
    )
    reference = gap_inductance(field, whole, RI, apex, basis, **rule)

    # Express the global constant and linear flux profiles in the
    # local Legendre bases below and above the grazing apex.
    f = (1 - RI / RC) / (1 - RI / apex)
    select = [
        j
        for j, (kind, _, m, phase) in enumerate(items)
        if kind in ("closed", "tied", "sheet_tied") and (m, phase) == (1, "cos")
    ]
    X = np.zeros((len(reference["H"]), len(split["H"])))
    X[0, select] = [1, 0, 1, 0, 0]
    X[1, select] = [f - 1, f, f, 1 - f, 0]
    X[2, select[-1]] = 1
    X[3:, len(items) :] = np.eye(len(basis.n))
    scale = np.sqrt(np.diag(reference["H"]))
    error = X @ split["H"] @ X.T - reference["H"]
    assert np.max(abs(error) / np.outer(scale, scale)) < 1e-8
    for key in ("F", "P_inner"):
        exact = reference[key]
        if key == "F":
            exact = exact * (apex / RC) ** (basis.n - 1)
        delta = X @ split[key] - exact
        assert np.max(np.max(abs(delta), axis=1) / np.max(abs(exact), axis=1)) < 1e-8
