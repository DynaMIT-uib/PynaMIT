"""Charge, work and geometry of the open--closed boundary."""

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M

from pynamit import InputPreparation, Simulation
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import (
    footprint_open_flux,
    outer_radius_from_flux,
    polar_cap_flux,
)
from pynamit.simulation import inductive_gap as gap
from pynamit.simulation.electrodynamics.gap_inductance import gap_radial_rule

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI = EARTH_RADIUS_M + 110e3
B0 = 3e-5
LAT = 60.0
RM = RI / np.cos(np.deg2rad(LAT)) ** 2


def test_equivalent_flux_and_shape():
    """Two distinct contours enclose the same dipole flux."""
    field = MainField(B0=B0)
    target = 2 * np.pi * B0 * EARTH_RADIUS_M**3 / RM
    phi = np.arange(1024) * 360 / 1024
    for a in (0.0, 0.25):
        s = RI / RM * (1 + a * np.cos(np.radians(phi)))
        latitude = np.degrees(np.arccos(np.sqrt(s)))
        for sign in (-1, 1):
            flux = footprint_open_flux(field, RI, sign * latitude, phi)
            assert flux == pytest.approx(target, rel=8e-6)
            assert outer_radius_from_flux(field, RI, flux) == pytest.approx(RM, rel=8e-6)
    with pytest.raises(ValueError):
        footprint_open_flux(field, RI, [70] * 4, [0, 180, 90, 270])
    with pytest.raises(ValueError):
        outer_radius_from_flux(field, RI, 2 * np.pi * B0 * EARTH_RADIUS_M**3 / RI * 1.01)


def test_igrf_flux_inverse():
    """The two IGRF polarities give the same flux on the upper cut."""
    from experiments.gap_native.fixed_igrf import FixedIGRF

    field = FixedIGRF(110.0)
    flux = polar_cap_flux(field, RM)
    assert 0.9 < flux / polar_cap_flux(MainField(B0=B0), RM) < 1.1
    assert outer_radius_from_flux(field, RI, flux) == pytest.approx(RM, rel=1e-8)


def test_radial_primitives():
    """Recover the integrated constant at every radial node."""
    rule = gap_radial_rule(RI, RM, 10, pieces=3, nodes_per_piece=8)
    r = rule["radius"]
    assert len(r) == 24
    np.testing.assert_allclose(rule["below"].sum(1), r - RI, atol=1e-7, rtol=1e-13)
    np.testing.assert_allclose(rule["above"].sum(1), RM - r, atol=1e-7, rtol=1e-13)
    for count in (-1, 0, 1.5, True):
        with pytest.raises(ValueError):
            gap_radial_rule(RI, RM, 10, pieces=count)


def prepared():
    """Small dipole wind with a nonzero cap slope."""
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=B0)
    grid = inputs.model_grid
    x = np.cos(np.deg2rad(grid.theta))
    p = np.deg2rad(grid.phi)
    inputs.set_conductance(pedersen=5 * np.ones(grid.size), hall=8 * np.ones(grid.size), grid=grid)
    inputs.set_neutral_wind(100 * (2 * x**2 - 1) * np.cos(p), -100 * x * np.sin(p), grid=grid)
    return inputs


OPTIONS = dict(
    alfven_speed=1e6,
    upper_closure="shear",
    cap_profile="primitive",
    max_order=1,
    radial_nodes_per_piece=8,
    radial_pieces=3,
    cap_degree=5,
    closed_count=5,
    load_degree=12,
    stream_degree=8,
)


@pytest.mark.parametrize("basis", ["local", "legendre", "flux"])
def test_integrated_cap_slope_and_line(basis):
    """The primitive of sqrt(1-tau^2) is analytic on either cap."""
    model = gap.assemble_gap(prepared(), [0.0, 10.0], current_basis=basis, **OPTIONS)
    items = model["items"]
    widths = np.array([0.5, 0.0, 1e-5, 5.0])
    maps = gap.gap_current_primitives(model["currents"], items, LAT, widths)
    t = np.sqrt(
        np.maximum(0.0, 1 - (np.cos(np.radians(LAT + widths)) / np.cos(np.radians(LAT))) ** 2)
    )
    expected = B0 * EARTH_RADIUS_M**3 / RM * (t * np.sqrt(1 - t**2) + np.arcsin(t))
    for h, side in enumerate(("north", "south")):
        i = items.index((side, 0, 1, "cos"))
        np.testing.assert_allclose(maps["open"][h, :, 0, i], (2 * h - 1) * expected, rtol=2e-9)
        np.testing.assert_array_equal(maps["line"][:, :, i], 0.0)
        j = items.index(("sheet_closed", 0, 0, "cos"))
        assert maps["line"][h, 0, j] == 1 - 2 * h
        np.testing.assert_array_equal(maps["closed"][h, :, :, j], 0.0)
    if basis == "flux":
        # The first shifted Legendre mode integrates to xi(1-xi).
        xi = (np.sin(np.radians(LAT - widths)) / np.sin(np.radians(LAT))) ** 2
        flux = B0 * EARTH_RADIUS_M**3 / RI * np.sin(np.radians(LAT)) ** 2
        for h in range(2):
            np.testing.assert_allclose(
                maps["closed"][h, :, 0, 1],
                (2 * h - 1) * flux * xi * (1 - xi),
                rtol=2e-8,
                atol=1e-6,
            )
    H, Q = model["H"], model["Q"]
    count = len(H) - model["P_inner"].shape[1]
    np.testing.assert_allclose(H[: count - 6, count - 6 : count], 0, atol=1.0e-8)
    np.testing.assert_allclose(H[count - 6 : count, count - 6 : count], np.eye(6), atol=1.0e-8)
    Y = np.linalg.solve(model["D"] + 1j * 0.03 * H, model["forcing"][:, 0])
    y = (Q @ Y)[: len(items)]
    np.testing.assert_allclose(
        np.vdot(Y, model["forcing"][:, 0]).imag - np.vdot(Y, model["D"] @ Y).imag,
        0.03 * np.vdot(Y, H @ Y).real,
        rtol=1e-10,
    )
    for h in (1, -1):
        top = model["interface"]
        face = top["branch"] == h
        rim = top["edge_branch"] == h
        net = (
            top["jr"][:, face] @ top["area"][face]
            + top["edge_current"][:, rim] @ top["edge_weight"][rim]
        )
        assert abs(net @ y) < 1.0e-6


def test_public_band_trajectory(tmp_path):
    """A zero aperture isolates the sheet after a saved wind step."""
    data = Simulation.from_inputs(prepared()).evolve_inductive_gap(
        [0.0, 10.0, 180.0], ocb_half_widths=[0.0, 0.5], **OPTIONS
    )
    assert data.radial_nodes == 24
    assert data.ocb_band_current.attrs["units"] == "A rad-1"
    np.testing.assert_array_equal(
        data.ocb_band_current.isel(ocb_half_width=0), data.ocb_line_current
    )
    assert np.max(abs(data.ocb_open_current)) > 0
    path = tmp_path / "rim.nc"
    data.to_netcdf(path, engine="scipy")
    import xarray as xr

    with xr.open_dataset(path, engine="scipy") as restored:
        np.testing.assert_allclose(restored.ocb_band_current, data.ocb_band_current)
    with pytest.raises(ValueError, match="common"):
        gap.assemble_gap(prepared(), [0.0, 1.0], **(OPTIONS | dict(upper_closure="common")))


@pytest.mark.parametrize("degree", [1, 12, 24])
def test_compact_green_energy(degree):
    """Compare thick-panel work and traces with a uniform source."""
    from scipy.integrate import quad

    from pynamit.simulation.electrodynamics import gap_inductance as G

    a = 0.117
    for nodes, tolerance in ((8, 5e-6), (12, 1e-11), (28, 5e-10), (36, 1e-11)):
        if nodes >= 28:
            rule = gap_radial_rule(a, 1.0, degree, coordinate="flux", nodes_per_piece=nodes)
            above, below = G._radial_rows(rule, rule["radius"])
            np.testing.assert_allclose(above, rule["above"], atol=2e-14)
            np.testing.assert_allclose(below, rule["below"], atol=2e-14)
        else:
            rule = gap_radial_rule(a, 1.0, degree, pieces=3, nodes_per_piece=nodes)
        gram, inner, outer = G._green_gram(rule, degree)
        f = rule["radius"] ** 2

        def primitive(t):
            return (t**3 - a**3 * (a / t) ** degree) / (degree + 3)

        integral = quad(lambda t: (primitive(t) / t) ** 2, a, 1.0, epsabs=1e-15)[0]
        energy = primitive(1.0) ** 2 + (2 * degree + 1) * integral
        expected = quad(lambda t: t * (a / t) ** degree, a, 1.0, epsabs=1e-15)[0]
        assert f @ gram @ f == pytest.approx(energy, rel=tolerance, abs=0)
        assert inner @ f == pytest.approx(expected, rel=tolerance, abs=0)
        assert outer @ f == pytest.approx(primitive(1.0), rel=tolerance, abs=0)
        # Test energy of the volume plus the two surface sources.
        extended = np.block(
            [
                [gram, inner[:, None], outer[:, None]],
                [inner[None], np.array([[1 / a]]), np.array([[a**degree]])],
                [outer[None], np.array([[a**degree]]), np.ones((1, 1))],
            ]
        )
        assert np.linalg.eigvalsh(extended)[0] > -2.0e-14
        low, high = G._green_rows(rule, degree, np.array([a, 0.456, 1.0]))
        np.testing.assert_allclose(low[-1], outer, atol=5e-14)
        np.testing.assert_allclose(high[0], inner, atol=5e-14)
        # A partial interval does not benefit from full-panel Gauss
        # cancellation. Check its convergence separately at 28 and 36.
        interior = 1e-8 if nodes == 28 else tolerance
        assert low[1] @ f == pytest.approx(primitive(0.456) / 0.456, rel=interior)


def test_logarithmic_shell_panels():
    """At fixed ratio, each panel resolves the same range of powers."""
    rule = gap_radial_rule(RI, RM, 8, nodes_per_piece=8, pieces=3, geometric=True)
    np.testing.assert_allclose(RM * (1 - rule["edges"] ** 2), np.geomspace(RM, RI, 4))
    np.testing.assert_allclose(rule["weight"].sum(), RM - RI)
    with pytest.raises(ValueError, match="radius_ratio"):
        gap.gap_current_items(1, 2, 2, current_basis="flux")


def test_flux_trajectory_radial_refinement():
    """Check the public path through both flux coordinates."""
    settings = dict(OPTIONS, current_basis="flux", radial_coordinate="flux", radial_pieces=1)
    history = []
    for shells in (28, 36):
        settings["radial_nodes_per_piece"] = shells
        run = Simulation.from_inputs(prepared()).evolve_inductive_gap(
            [0.0, 10.0, 180.0], ocb_half_widths=[0.0, 0.5], **settings
        )
        assert run.radial_nodes == shells and run.radial_coordinate == "flux"
        assert run.current_basis == "flux"
        history.append(run.ocb_band_current.values)
    coarse, fine = history
    assert np.linalg.norm(fine) > 0
    assert np.linalg.norm(coarse - fine) / np.linalg.norm(fine) < 1e-3
    with pytest.raises(ValueError, match="single flux panel"):
        gap_radial_rule(RI, RM, 8, coordinate="flux", pieces=3)
