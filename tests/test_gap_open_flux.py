"""Researcher-facing tests of the stationary open-flux boundary."""

import numpy as np
import pytest
import xarray as xr
from kompe.constants import EARTH_RADIUS_M

from pynamit import InputPreparation, Simulation, SimulationGeometry, SimulationResults
from pynamit.geomagnetism.field_lines import polar_cap_flux
from pynamit.geomagnetism.open_flux import open_flux_per_longitude

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI = EARTH_RADIUS_M + 110e3
RADIUS = 2.5 * RI
PHI = np.arange(36) * 10.0
OPTIONS = dict(
    alfven_speed=1e6,
    cap_degree=3,
    closed_count=4,
    max_order=1,
    load_degree=8,
    load_order=3,
    stream_degree=6,
    radial_pieces=6,
    ocb_half_widths=[0.0, 0.5, 2.0],
)


def _inputs(kind="dipole", rm=None):
    opts = dict(Nmax=4, Mmax=4, Ncs=6, RI=RI, RM=rm, main_field_kind=kind)
    if kind == "igrf":
        from experiments.gap_native.fixed_igrf import FixedIGRF

        base = InputPreparation(**opts, main_field_epoch=2020.0)
        inputs = InputPreparation.from_geometry(
            SimulationGeometry(
                base.geometry.horizontal_basis,
                base.model_grid,
                FixedIGRF(110),
                base.config,
                solid_harmonics=base.geometry.solid_harmonics,
                conductance_basis=base.geometry.conductance_basis,
            )
        )
    else:
        inputs = InputPreparation(**opts, main_field_B0=30e-6)
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 8.0), grid=grid
    )
    return inputs


def _drive(inputs):
    generator = np.zeros((2 * 8 * 7 - 2, 3))
    generator[[14, 22], 1:] = 1000
    incident = np.zeros((inputs.geometry.poloidal_basis.coefficient_count, 3))
    incident[0, -1] = 1e5
    return dict(generator=generator, incident_flux=incident, driver_times=[0, 1, 3])


@pytest.mark.parametrize("kind", ["dipole", "igrf"])
def test_flux_selects_cut_and_balances_power(kind, tmp_path):
    """Conserve charge, signed strips and power with both sources."""
    inputs = _inputs(kind)
    q = open_flux_per_longitude(inputs.main_field, RADIUS, PHI)
    if kind == "igrf":
        assert np.ptp(q) > 1e-4 * np.mean(q)
    outputs = []
    for profile in (q, q * (1 + 0.1 * np.cos(np.radians(PHI)))):
        sim = Simulation.from_inputs(inputs)
        r = sim.evolve_inductive_gap(
            [0, 0.5, 1, 2, 3], open_flux=profile, **_drive(inputs), **OPTIONS
        )
        outputs.append(r)
        np.testing.assert_allclose(r.open_flux_per_longitude, profile)
        np.testing.assert_allclose(r.open_flux_Wb, 2 * np.pi * profile.mean())
        np.testing.assert_allclose(r.incoming_voltage[:, 14], [0, 250, 500, 500, 500])
        np.testing.assert_allclose(r.area.sum(), 4 * np.pi * RI**2, rtol=2e-7)
        np.testing.assert_allclose(r.ocb_band_current[:, :, 0], r.ocb_line_current, atol=1e-10)
        np.testing.assert_allclose(
            r.net_alfven_power, r.outgoing_power - r.incoming_power, atol=2e-7, rtol=1e-10
        )
        if r.termination == "linear":
            for name in ("upper_Bn", "upper_Bn_rate"):
                flux = r[name] * r.crossing_area
                # No magnetic monopole in the total normal trace.
                assert abs(flux.sum("crossing")).max() < 1e-6 * abs(flux).sum("crossing").max()
        for side in (-1, 1):
            current = r.upper_jr if "upper_jr" in r else r.upper_jn
            bulk = (current * r.crossing_area * (r.crossing_branch == side)).sum("crossing")
            line = (r.edge_current * r.edge_weight * (r.edge_branch == side)).sum("edge")
            np.testing.assert_allclose(bulk + line, 0, atol=5e-8)
        np.testing.assert_allclose(
            r.magnetic_energy_rate + r.joule_power + r.outgoing_power - r.incoming_power,
            r.incident_magnetic_power,
            rtol=1e-8,
            atol=1e-6,
        )
        assert 0 < r.closed_joule_power[-1] <= r.joule_power[-1]
        assert np.linalg.norm(r.Br[-1]) > 0
    sphere, shaped = outputs
    assert sphere.termination == "sphere"
    assert shaped.termination == "linear"
    assert "upper_Br" not in shaped
    np.testing.assert_allclose(sphere.last_returning_apex, RADIUS, rtol=5e-11)
    np.testing.assert_allclose(
        sphere.upper_flux_rate * sphere.degree * (sphere.degree + 1),
        sphere.upper_Br_rate * RADIUS**2,
        rtol=1e-10,
        atol=1e-8,
    )
    if kind == "dipole":
        sim.save(tmp_path / "results", artifact_storage="netcdf")
        xr.testing.assert_identical(
            SimulationResults.from_directory(tmp_path / "results").inductive_gap, shaped
        )
        scalar = Simulation.from_inputs(inputs).evolve_inductive_gap(
            shaped.time,
            open_flux=polar_cap_flux(inputs.main_field, RADIUS),
            **_drive(inputs),
            **OPTIONS,
        )
        np.testing.assert_allclose(scalar.Br, sphere.Br, atol=1e-18)


def test_wind_near_round_limit():
    """Keep the current space fixed as the last apex varies."""
    inputs = _inputs()
    grid = inputs.model_grid
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    east = 20 * np.cos(phi) * np.sin(theta) ** 2
    inputs.set_neutral_wind(0 * east, east, grid=grid)
    q = open_flux_per_longitude(inputs.main_field, RADIUS, PHI)
    results = []
    for variation in [0, 1e-6]:
        profile = q * (1 + variation * np.cos(np.deg2rad(PHI)))
        r = Simulation.from_inputs(inputs).evolve_inductive_gap(
            [0, 1, 10], open_flux=profile, **OPTIONS
        )
        assert r.wind_power[-1] > 0
        np.testing.assert_allclose(
            r.magnetic_energy_rate + r.joule_power + r.net_alfven_power,
            r.wind_power,
            rtol=1e-10,
            atol=1e-6,
        )
        np.testing.assert_allclose(r.net_alfven_power, r.alfven_power, atol=1e-8)
        results.append(r)
    a, b = results
    assert a.termination == "sphere" and b.termination == "linear"
    for key in ["Br", "joule_power", "magnetic_energy", "ocb_band_current", "upper_flux"]:
        assert np.linalg.norm(a[key] - b[key]) < 1e-4 * np.linalg.norm(a[key])


def test_stationary_incident_harmonic():
    """A pre-existing incident field extends regularly through Earth."""
    inputs = _inputs(rm=3.0 * RI)
    basis = inputs.geometry.poloidal_basis
    n = np.asarray(basis.n)
    ro = RADIUS
    c = np.arange(1, len(n) + 1) * 1e4
    r = Simulation.from_inputs(inputs).evolve_inductive_gap(
        [0, 1],
        open_flux=polar_cap_flux(inputs.main_field, ro),
        incident_flux=np.stack([c, c], axis=1),
        **OPTIONS,
    )
    expected = c * n * (n + 1) / ro**2
    np.testing.assert_allclose(r.upper_Br[-1], expected, rtol=2e-11)
    np.testing.assert_allclose(r.Br[-1], expected * (RI / ro) ** (n - 1), rtol=2e-11)
    np.testing.assert_allclose(
        r.ground_Br[-1], expected * (EARTH_RADIUS_M / ro) ** (n - 1), rtol=2e-11
    )
    np.testing.assert_array_equal(r.magnetic_energy, 0)


def test_reject_ambiguous_cut_and_unresolved_data(monkeypatch):
    """Do not silently move a driver or discard geometry options."""
    inputs = _inputs(rm=RADIUS)
    q = open_flux_per_longitude(inputs.main_field, RADIUS, PHI)

    def solve(profile, **kw):
        return Simulation.from_inputs(inputs).evolve_inductive_gap(
            [0, 1], open_flux=profile, **(OPTIONS | kw)
        )

    with pytest.raises(ValueError, match="positive"):
        solve(-q)
    with pytest.raises(ValueError, match="longitude"):
        solve(np.stack([q, q]))
    with pytest.raises(ValueError, match="longitude"):
        solve(q[:6] * np.linspace(1, 1.05, 6))
    with pytest.raises(ValueError, match="shear"):
        solve(q, upper_closure="common")
    with pytest.raises(ValueError, match="flux"):
        solve(q, current_basis="local")
    with monkeypatch.context() as local:
        local.setenv("PYNAMIT_GAP_RSS_LIMIT", "1024")
        with pytest.raises(MemoryError, match="Dense gap"):
            solve(q)
    zero = np.zeros(inputs.geometry.poloidal_basis.coefficient_count)
    inputs.set_coefficients("gap_boundary", {"external_Br": zero, "incoming_potential": zero})
    with pytest.raises(ValueError, match="prepared RM"):
        solve(0.95 * q)
    with pytest.raises(ValueError, match="prepared RM"):
        solve(q * (1 + 0.1 * np.cos(np.deg2rad(PHI))))
    with pytest.raises(ValueError, match="either"):
        solve(q, **_drive(inputs))
