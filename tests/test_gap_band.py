"""Coupling sphere below R_M: the band of crossing closed lines.

Centred dipole, cut at r_c grazing at 60 deg, open-closed boundary at
70 deg. On r_c the area element is r_c^2 d(tau) d(lon) per branch (tau
= |sin| of the crossing latitude). For a uniform Alfven speed the load
form in the flux coordinate s = 1 - tau^2 is

    Sigma_A int [ s sqrt(4 - 3 s) d_s(phi) d_s(w)
                  + d_lon(phi) d_lon(w) / (s sqrt(4 - 3 s)) ] ds dlon

on each branch (as in test_gap_hemispheric). Neither uses the rule or
the gradient map of the module.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from scipy.integrate import quad
from scipy.special import eval_jacobi

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_band import (
    band_cap_loads,
    band_cap_upper,
    load_voltage,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, BE, SPEED = 6500e3, 3.0e-5, 1e6
GRAZE, OCB = 60.0, 70.0
RC = RI / np.cos(np.radians(GRAZE)) ** 2
SIGMA_A = 1.0 / (MU0 * SPEED)
TAU_O = np.sqrt(1.0 - np.cos(np.radians(OCB)) ** 2 / np.cos(np.radians(GRAZE)) ** 2)


def _setup(max_order=1, band_degree=7, cap_degree=7, nodes=40):
    field = MainField(kind="dipole", epoch=2020, B0=BE)
    upper = band_cap_upper(
        field, RI, RC, OCB, band_count=nodes, cap_count=nodes, longitude_count=8
    )
    load = band_cap_loads(
        upper, SPEED, max_order=max_order, band_degree=band_degree, cap_degree=cap_degree
    )
    return upper, load


def test_rule_covers_the_coupling_sphere_once():
    """Band and cap crossings tile r_c; the boundary is at tau_o."""
    upper, _ = _setup()
    assert abs(upper["area"].sum() / (4 * np.pi * RC**2) - 1) < 1e-12
    assert abs(upper["tau_o"] - TAU_O) < 1e-12
    band = upper["band"]
    # Band and caps each cover their tau interval on both branches.
    assert abs(upper["area"][band].sum() / (4 * np.pi * RC**2) - TAU_O) < 1e-12


def _band_profile(k, x):
    """x^2 P_k^(2,0)(1 - 2x) and its x derivative."""
    return x**2 * eval_jacobi(k, 2, 0, 1 - 2 * x), (k + 2) * x * eval_jacobi(k, 1, 1, 1 - 2 * x)


def _cap_profile(m, k, s):
    """s^(m/2) P_k^(0,m)(2s - 1) and its s derivative."""
    x = 2.0 * s - 1.0
    Q = eval_jacobi(k, 0, m, x)
    dQ = (k + m + 1) * eval_jacobi(k - 1, 1, m + 1, x) if k else 0.0 * s
    with np.errstate(divide="ignore", invalid="ignore"):
        dG = 0.5 * m * s ** (m / 2 - 1) * Q + s ** (m / 2) * dQ
    return s ** (m / 2) * Q, dG


def _gauss(count=200):
    z, w = np.polynomial.legendre.leggauss(count)
    return 0.5 * (z + 1.0), 0.5 * w


def test_loads_match_flux_coordinates():
    """Band and cap stiffness equal their flux-coordinate integrals."""
    upper, load = _setup()
    u, du = _gauss()
    q = 1.0 - TAU_O**2
    K = load["K"]
    labels, sheet = load["labels"], load["sheet"]
    expected = np.zeros_like(K)
    # Band: s = 1 - tau_o^2 x^2 on each branch, x in (0, 1).
    s_b = 1.0 - TAU_O**2 * u**2
    zonal_w = 2 * TAU_O**2 * u / (s_b * np.sqrt(4 - 3 * s_b))
    # Caps: s = q s', s' = v^2, v in (0, 1).
    s_c = u**2

    def band_fn(kind):
        if kind == "fold":
            return np.ones_like(u), np.zeros_like(u)
        return _band_profile(int(kind[5:]), u)

    for a, (ma, pa, ka) in enumerate(labels):
        for b, (mb, pb, kb) in enumerate(labels):
            if (ma, pa) != (mb, pb) or sheet[a] != sheet[b]:
                continue
            m = ma
            length = 2.0 * np.pi if m == 0 else np.pi
            if sheet[a] == "band":
                sides_a = {"north", "south"} if ka == "fold" else {ka[:5]}
                sides_b = {"north", "south"} if kb == "fold" else {kb[:5]}
                common = len(sides_a & sides_b)
                if not common:
                    continue
                (Ga, dGa), (Gb, dGb) = band_fn(ka), band_fn(kb)
                # (dG/ds)^2 |ds| = G'(x)^2 / (2 tau_o^2 x) dx; G'
                # already carries one x.
                with np.errstate(divide="ignore", invalid="ignore"):
                    radial = np.sum(
                        du * np.sqrt(4 - 3 * s_b) * s_b * dGa * dGb / (2 * TAU_O**2 * u)
                    )
                zonal = np.sum(du * Ga * Gb * zonal_w) if m else 0.0
                expected[a, b] = common * SIGMA_A * (length * radial + m**2 * np.pi * zonal)
            else:
                (Ga, dGa), (Gb, dGb) = (
                    _cap_profile(m, int(ka[5:]), s_c),
                    _cap_profile(m, int(kb[5:]), s_c),
                )
                root = np.sqrt(4 - 3 * q * s_c)
                ds = 2 * u * du  # ds' = 2 v dv
                radial = np.sum(ds * s_c * root * dGa * dGb)
                zonal = np.sum(ds * Ga * Gb / (s_c * root)) if m else 0.0
                expected[a, b] = SIGMA_A * (length * radial + m**2 * np.pi * zonal)
    scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
    assert np.max(np.abs(K - expected) / scale) < 1e-9


def _weight(t):
    """w(tau) = s sqrt(4 - 3 s) / (2 tau), s = 1 - tau^2."""
    return (1 - t**2) * np.sqrt(1 + 3 * t**2) / (2 * t)


def test_band_carries_an_axisymmetric_current_across_the_equator():
    """Up through the northern band, down through the southern.

    With one sheet per hemisphere this current would have nowhere to
    go. Across the equator the 1-D solution is

        phi(tau) = int_0^tau r_c^2 J(t) / (Sigma_A w(t)) dt,

    with J(t) the band current from t to tau_o, zero at the fold (the
    band's gauge for m = 0).
    """
    upper, load = _setup(max_order=0, band_degree=14, cap_degree=4, nodes=48)
    amplitude = 1e-9  # A/m^2

    def j_north(t):
        return amplitude * np.sin(np.pi * t / TAU_O) ** 2

    tau, branch = upper["tau"], upper["branch"]
    current = np.where(upper["band"], branch * j_north(tau), 0.0)
    _, phi = load_voltage(load, upper, current)

    def exact(t):
        def J(x):
            return quad(j_north, x, TAU_O)[0]

        return quad(lambda x: RC**2 * J(x) / (SIGMA_A * _weight(x)), 0.0, t, limit=200)[0]

    probe = np.flatnonzero(upper["band"] & (upper["longitude"] == 0.0))
    reference = np.array([exact(t) for t in tau[probe]]) * branch[probe]
    assert np.max(np.abs(phi[probe] - reference)) < 1e-6 * np.max(np.abs(reference))


def test_cap_edge_current_enters_at_the_open_closed_boundary():
    """A cap current balanced by a line current at its edge (m = 0).

    Sigma_A w phi' = -I - r_c^2 int_tau_o^tau j at the edge and
    inside. The cap's gauge is the zero mean in its flux coordinate,
    so compare differences.
    """
    upper, load = _setup(max_order=0, band_degree=4, cap_degree=14, nodes=48)
    amplitude = 2e-9

    def j_cap(t):
        return amplitude * np.cos(0.5 * np.pi * (t - TAU_O) / (1 - TAU_O))

    total = RC**2 * quad(j_cap, TAU_O, 1.0)[0]
    tau, branch = upper["tau"], upper["branch"]
    north = branch > 0
    current = np.where(~upper["band"] & north, j_cap(tau), 0.0)
    edge = np.where(upper["edge_branch"] > 0, -total, 0.0)  # A per radian, outward
    _, phi = load_voltage(load, upper, current, cap_edge_current=edge)

    def slope(t):
        return (total - RC**2 * quad(j_cap, TAU_O, t)[0]) / (SIGMA_A * _weight(t))

    probe = np.flatnonzero(~upper["band"] & north & (upper["longitude"] == 0.0))
    t = tau[probe]
    reference = np.array([quad(slope, t[0], x)[0] for x in t])
    model = phi[probe] - phi[probe][0]
    assert np.max(np.abs(model - reference)) < 1e-6 * np.max(np.abs(reference))
    # Nothing reaches the band or the other cap.
    assert np.max(np.abs(phi[upper["band"]])) < 1e-9 * np.max(np.abs(phi))
