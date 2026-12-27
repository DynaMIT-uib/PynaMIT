"""End-to-end IGRF evolution on a distorted, stationary apex rim."""

import numpy as np
import pytest

from pynamit import InputPreparation, Simulation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.geomagnetism.open_flux import open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart
from pynamit.simulation.inductive_gap import assemble_gap

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6500e3, 9750e3, 19500e3
LONGITUDE = np.arange(32) * 360 / 32
RIM = RM * (1 + 0.05 * np.cos(np.radians(LONGITUDE)))
TIMES = np.array([0.0, 1.0, 5.0, 10.0, 100.0])


@pytest.fixture(scope="module")
def experiment():
    """Reuse one fixed field and its traced legs."""
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=RM, main_field_kind="igrf", main_field_epoch=2020
    )
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    inputs.set_neutral_wind(
        100 * np.cos(np.radians(grid.theta)), 20 * np.sin(np.radians(grid.phi)), grid=grid
    )
    field = IGRFTraceField(inputs.main_field, RI)
    chart = traced_tube_chart(field, RI, LONGITUDE)
    options = dict(
        chart=chart,
        open_flux=open_flux_per_longitude(inputs.main_field, RIM, LONGITUDE),
        coupling_radius=RC,
        arc_speed=1e6,
        alfven_speed=1e6,
        cap_degree=2,
        closed_count=3,
        load_degree=8,
        max_order=1,
        load_order=2,
        stream_degree=4,
        radial_pieces=5,
        radial_nodes_per_piece=4,
    )
    return inputs, options


@pytest.mark.parametrize(("interval", "patches"), [(0, 3), (5, 4), (100, 2)])
def test_traced_charge_and_power(experiment, interval, patches):
    """Each wave sheet and the whole lower ionosphere are neutral."""
    inputs, options = experiment
    system = assemble_gap(inputs, TIMES, coupling_interval=interval, reconstruct=True, **options)
    H, Q = system["H"], system["Q"][: len(system["items"])]
    np.testing.assert_array_equal(H, H.T)
    np.linalg.cholesky(H)
    upper = system["upper"]
    assert len(upper["net"]) == patches
    np.testing.assert_allclose(upper["net"] @ Q, 0, atol=1e-12)
    # Reintegrate over the real surface including every line measure.
    bottom = system["currents"]
    np.testing.assert_allclose(bottom["area"].sum(), 4 * np.pi * RI**2, rtol=4e-8)
    net = bottom["jr"] @ bottom["area"]
    for line in system["tubes"]["lines"].values():
        net += (2 * np.pi / len(LONGITUDE)) * line.sum(axis=0)
    np.testing.assert_allclose(net @ Q, 0, atol=1e-12)
    if interval != 5:
        return
    port = system["interface"]
    ramp = np.minimum(TIMES / 5, 1)
    drive = {}
    for key in ("", "edge_"):
        tau = port[key + "tau"]
        v = 1e3 * port[key + "branch"] * np.cos(port[key + "longitude"])
        drive[key + "potential"] = np.outer(v * tau**2 * np.sqrt(1 - tau**2), ramp)
    flux = np.outer(1e3 * np.cos(np.arange(system["F"].shape[1])), ramp)
    result = Simulation.from_inputs(inputs).evolve_inductive_gap(
        TIMES,
        driver_times=TIMES,
        generator=drive,
        incident_flux=flux,
        coupling_interval=interval,
        ocb_half_widths=[0, 0.5],
        **options,
    )
    np.testing.assert_allclose(result.last_returning_apex, RIM, atol=1e-4, rtol=0)
    assert np.all((RC < result.last_tied_apex) & (result.last_tied_apex < RIM))
    assert np.ptp(result.last_tied_apex.values) > 1e4
    np.testing.assert_allclose(result.incoming_potential, drive["potential"].T / 2)
    np.testing.assert_allclose(result.edge_incoming_potential, drive["edge_potential"].T / 2)
    loss = result.joule_power + result.net_alfven_power + result.magnetic_energy_rate
    source = result.incident_magnetic_power + result.wind_power
    assert abs(result.incident_magnetic_power).max() > 0
    assert abs(result.net_alfven_power).max() > 0
    assert abs(loss - source).max() < 1e-11 * result.joule_power.max()
    line = result.ocb_line_current
    np.testing.assert_allclose(result.ocb_band_current.sel(ocb_half_width=0), line)
    cap = result.edge_tau == result.attrs["tau_o"]
    for i, side in enumerate((1, -1)):
        mask = cap & (result.edge_branch == side)
        pair = result.edge_current.values[:, mask.values].reshape(len(TIMES), 2, -1)
        np.testing.assert_allclose(line[:, i], pair.sum(axis=1), atol=1e-8)


def test_ribbons_include_every_resolved_voltage_phase(experiment):
    """Both m=1 and m=2 loops have cubic energy and no long legs."""
    inputs, options = experiment
    energy = []
    for interval in (0.01, 0.005):
        system = assemble_gap(inputs, TIMES, coupling_interval=interval, **options)
        items = system["items"]
        passing = [i for i, (name, _, m, _) in enumerate(items) if name == "sheet_tied" and m]
        assert len(passing) == 4
        Q = system["Q"][: len(items)]
        loops = np.nonzero(Q[passing])[1]
        for line in system["tubes"]["lines"].values():
            np.testing.assert_allclose(line @ Q[:, loops], 0, atol=1e-13)
        energy.append(system["H"][loops, loops])
    assert np.min(energy) > 0
    np.testing.assert_allclose(energy[0] / energy[1], 8, rtol=1e-4)


def test_reject_unresolved_quadratic_work():
    """A full-rank stream lift can still lose the quadratic work."""
    from pynamit.simulation.electrodynamics.gap_stream import eliminate_stream

    moment = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-9]])
    with pytest.raises(ValueError, match="stream_degree"):
        eliminate_stream(moment, np.eye(2), np.zeros((2, 1)), rcond=np.sqrt(np.finfo(float).eps))


def test_traced_harmonic_fold_limit(experiment):
    """A resolved voltage can excite phases above the FAC order."""
    from experiments.gap_native.crossing_igrf import harmonic

    inputs, options = experiment
    # Use the spherical apex rim. Harmonic forcing here measures the
    # wave-driven increment, independent of the stationary wind.
    options = dict(options, load_order=3)
    del options["open_flux"]
    common, narrow = [
        harmonic(assemble_gap(inputs, TIMES, coupling_interval=t, **options)) for t in (0, 0.001)
    ]
    # Heating, wave power, magnetic storage and physical OCB current.
    np.testing.assert_allclose(narrow, common, rtol=2e-5)
