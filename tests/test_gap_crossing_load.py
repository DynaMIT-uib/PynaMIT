"""Voltage gradients and electrical transfers on a traced cut."""

import shutil

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial import legendre as leg

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.open_flux import _apex_rim, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_band import band_cap_loads, band_cap_upper
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_chart
from pynamit.simulation.electrodynamics.gap_crossing_load import traced_crossing_load
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis
from pynamit.simulation.electrodynamics.gap_inductance import _shell_vectors
from pynamit.simulation.electrodynamics.gap_shear import shear_return
from pynamit.simulation.inductive_gap import _interface, gap_interface_forcing, gap_interface_state

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6500e3, 9750e3, 19500e3
SPEED = 1e6
LONGITUDE = np.arange(32) * 360 / 32


def _case(field, interval, radius):
    flux = open_flux_per_longitude(field, radius, LONGITUDE)
    rim = _apex_rim(field, RI, flux)
    chart = crossing_chart(field, RI, RC, rim, interval, SPEED)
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
    top, load = traced_crossing_load(chart, items, SPEED, 2, 6, 28)
    return items, top, load


@pytest.mark.parametrize("interval", [0, 5, 100])
def test_dipole_on_traced_cut(interval):
    """Compare the full voltage stiffness with the dipole rule."""
    field = MainField(B0=3e-5)
    _, top, load = _case(field, interval, RM)
    dipole = band_cap_upper(
        field,
        RI,
        RC,
        np.degrees(np.arccos(np.sqrt(RI / RM))),
        tau_tie=top["tau_tie"],
        band_count=36,
        cap_count=36,
        longitude_count=12,
    )
    K = band_cap_loads(dipole, SPEED, max_order=2, band_degree=6, cap_degree=6)["K"]
    np.testing.assert_allclose(top["physical_tau"], top["tau"], atol=2e-15)
    np.testing.assert_allclose(top["gradient_map"] - np.eye(2)[:, :, None], 0, atol=2e-10)
    np.testing.assert_allclose(load["K"], K, atol=1e-10, rtol=1e-10)


def test_oblique_band_gradient():
    """Differentiate q cos(phi) at fixed physical crossing latitude."""
    field = MainField(B0=3e-5)
    radius = RM * (1 + 0.17 * np.cos(np.radians(LONGITUDE)))
    _, p, load = _case(field, 5, radius)
    phi = p["longitude"]
    tau = p["physical_tau"]
    c = np.sqrt(1 - tau**2)
    a = p["tau_tie"]
    L = RM * (1 + 0.17 * np.cos(phi))
    b = np.sqrt(1 - RC / L)
    db = -0.17 * np.sin(phi) * RM * RC / (2 * b * L**2)
    q = (tau - a) / (b - a)
    south = -p["branch"] * c * np.cos(phi) / (b - a)
    east = -q * (np.sin(phi) + db * np.cos(phi) / (b - a)) / c
    v = np.zeros(len(load["K"]))
    for name in ("north", "south"):
        for j in (0, 1):
            v[load["labels"].index((1, "cos", f"{name}{j}"))] = 0.5
    use = p["band"]
    np.testing.assert_allclose(load["gradient"] @ v, np.stack((south, east)) * use, atol=1e-11)
    radial = 2 * tau / np.sqrt(1 + 3 * tau**2)
    work = (south**2 / radial + east**2 * radial) * use
    assert v @ load["K"] @ v == pytest.approx(work @ p["area"] / (MU0 * SPEED * RC**2), rel=1e-11)


@pytest.mark.skipif(shutil.which("cc") is None, reason="The optional experiment uses cc.")
def test_igrf_extra_edge_phases():
    """Verify the upper work when geometry couples Fourier orders."""
    from experiments.gap_native.fixed_igrf import FixedIGRF
    from kompe.constants import EARTH_RADIUS_M

    from pynamit.geomagnetism.field_lines import TracedMainField

    field = TracedMainField(FixedIGRF((RI - EARTH_RADIUS_M) / 1e3), RI)
    items, top, load = _case(field, 0, RM)
    Q = gap_circuit_basis(
        field, items, RI, RC, 0, upper=top, hemispheric=True, lobe_loss=load["D"]
    )
    np.testing.assert_allclose(top["net"] @ Q, 0, atol=1e-13)
    tests = top["neutral_edge_tests"]
    assert len(tests) == 8
    basis = SHBasis(3, 3)
    line, edge, _ = shear_return(top, load, basis, SPEED, 2, 6)
    np.testing.assert_allclose(tests @ edge, 0, atol=1e-12)

    # For each coordinate harmonic Y_i = rhat_i the slope of
    # the inductive voltage at the fold must cancel W_i along
    # the actual field. Differentiate both traces independently.
    n = len(LONGITUDE)
    r = _shell_vectors(top["grid"])
    rim = _shell_vectors(top["sheet_grid"])[:n]
    Y = basis.scalar_evaluation_array(top["grid"], persist=False)
    voltage = line @ np.linalg.lstsq(Y, r, rcond=None)[0]
    for side in (-1, 1):
        points = top["band"] & (top["branch"] == side)
        tau = top["tau"][points][::n]
        values = np.hstack((r[points], voltage[points])).reshape(len(tau), -1)
        modes = leg.legfit(2 * tau / top["tau_o"] - 1, values, len(tau) - 1)
        slope = leg.legval(-1, leg.legder(modes)) * 2 / top["tau_o"]
        tangent, lifted = np.split(slope.reshape(n, 6), 2, axis=1)
        np.testing.assert_allclose(lifted, np.cross(tangent, rim), atol=5e-6)

    p = _interface(top, load, items, SPEED)
    for key in (
        "tau_tie",
        "edge_name",
        "band",
        "neutral_edge_tests",
        "edge_solve",
        "edge_response",
    ):
        p[key] = top[key]
    system = dict(Q=Q, interface=p)
    random = np.random.default_rng(312)
    x = random.normal(size=Q.shape[1])
    fac = Q @ x
    g = random.normal(size=len(p["K"]))
    drive = dict(potential=p["values"].T @ g, edge_potential=p["edge_values"].T @ g)
    state = gap_interface_state(system, x, **drive)
    np.testing.assert_allclose(tests @ state["edge_potential"], 0, atol=1e-11)
    rhs = p["values"] @ (p["area"] * state["current"])
    rhs += p["edge_values"] @ (p["edge_weight"] * state["edge_current"])
    np.testing.assert_allclose(p["K"] @ state["coefficients"], rhs, atol=1e-11)
    f = gap_interface_forcing(system, **drive)
    work = (state["current"] * state["potential"]) @ p["area"]
    work += (state["edge_current"] * state["edge_potential"]) @ p["edge_weight"]
    assert work == pytest.approx(fac @ load["D"] @ fac - x @ f, rel=1e-11)
    # A nonzero m=2 response is present even without a generator.
    free = gap_interface_state(system, x)
    np.testing.assert_allclose(tests @ free["edge_potential"], 0, atol=1e-11)
    assert np.linalg.norm(tests[4:] @ free["edge_current"]) > 1e-6
