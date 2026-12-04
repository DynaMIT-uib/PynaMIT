"""Streaming and recorded evolution share one physical trajectory."""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module

from pynamit import Simulation


@pytest.fixture
def simulation():
    """Uniform conductance gives analytic harmonic relaxation."""
    simulation = Simulation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        main_field_kind="radial",
        enable_pfac_coupling=False,
        integrator="exponential",
        save_equilibria=False,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    initial = get_array_module().linspace(
        1e-9, 2e-9, simulation.geometry.poloidal_basis.coefficient_count
    )
    simulation.set_state(initial)
    return simulation


@pytest.mark.parametrize("integrator", ["euler", "exponential", "RK45"])
@pytest.mark.parametrize("batch_size", [1, 3, 32])
def test_streamed_and_recorded_fields_match_across_input_events(
    simulation, integrator, batch_size
):
    """Sampling and recording must not alter physical event timing."""
    initial = simulation.induced_Br
    simulation = Simulation.from_inputs(simulation.inputs, integrator=integrator)
    simulation.set_state(initial)
    space = simulation.inputs.schema.input_field_spaces["boundary_jr"]
    simulation.inputs.set_coefficients(
        "boundary_jr", np.linspace(-1e-7, 1e-7, space.size), time=0.15
    )
    recorded = Simulation.from_inputs(simulation.inputs)
    recorded.set_state(simulation.induced_Br)
    options = dict(output_times=[0, 0.1, 0.15, 0.15001, 0.2, 0.35], sample_equilibrium=True)
    if integrator == "euler":
        options["dt"] = 0.0005
    recorded.evolve_to_time(0.35, samples_per_write=3, quiet=True, **options)
    blocks = []
    for times, outputs in simulation.iter_evolve_to_time(0.35, batch_size=batch_size, **options):
        assert 0 < times.size <= batch_size
        assert simulation.current_time == times[-1]
        np.testing.assert_array_equal(
            simulation.induced_Br, outputs["dynamic"]["induced_Br"][..., -1]
        )
        blocks.append((times, outputs))
    assert not simulation.outputs
    for key in ("dynamic", "equilibrium"):
        series = recorded.results.output_series
        times = np.concatenate([block[0] for block in blocks])
        np.testing.assert_array_equal(times, recorded.outputs[key].time.values)
        for name in blocks[0][1][key]:
            values = np.concatenate([np.asarray(block[1][key][name]) for block in blocks], axis=-1)
            stored = recorded.outputs[key][series.get_data_var_name(key, name)].values.T
            # Scalar and block products can round cancellation in an
            # equilibrium's zero electric potential differently (volts).
            atol = 1e-13 if name in ("Phi", "W") else 1e-20
            np.testing.assert_allclose(values, stored, rtol=2e-10, atol=atol)


def test_stream_does_not_touch_storage_and_yielded_values_are_independent(simulation, monkeypatch):
    """A consumer may discard or edit samples without changing state."""

    def unexpected(*args, **kwargs):
        pytest.fail("Streaming must not retain or save a history.")

    monkeypatch.setattr(simulation.results.output_series, "add_entries", unexpected)
    monkeypatch.setattr(simulation, "_save_output", unexpected)
    stream = simulation.iter_evolve_to_time(0.5, output_times=[0.1, 0.2, 0.3], batch_size=2)
    times, outputs = next(stream)
    assert times.tolist() == [0.1, 0.2]
    assert simulation.current_time == 0.2
    state = np.asarray(simulation.induced_Br).copy()
    values = outputs["dynamic"]["induced_Br"]
    assert get_array_module(values) is get_array_module()
    if isinstance(values, np.ndarray):
        values[:] = 0
    np.testing.assert_array_equal(simulation.induced_Br, state)
    stream.close()
    assert simulation.current_time == 0.2
    # An abandoned stream may have calculated an unsampled endpoint,
    # but that endpoint must not overwrite the last yielded checkpoint.
    next_stream = simulation.iter_evolve_to_time(0.5, output_times=[])
    time, fields = next(next_stream)
    assert time.tolist() == [0.5]
    degree = simulation.geometry.poloidal_basis.n
    rate = (5 / 34) * (2 * degree + 1) / (MU0 * simulation.config.RI)
    np.testing.assert_allclose(
        fields["dynamic"]["induced_Br"][:, 0], state * np.exp(-0.3 * rate), rtol=1e-11
    )
    next_stream.close()


def test_streamed_checkpoint_can_be_recorded_and_reopened(simulation, tmp_path):
    """Recording is an explicit consumer choice."""
    for _ in simulation.iter_evolve_to_time(0.3, output_times=[]):
        pass
    assert not simulation.outputs
    simulation.record_state()
    simulation.save(tmp_path)
    reopened = Simulation.from_directory(tmp_path)
    assert reopened.current_time == 0.3
    np.testing.assert_array_equal(reopened.induced_Br, simulation.induced_Br)


def test_editing_yielded_times_does_not_change_the_schedule(simulation):
    """Yielded times must be independent of the working schedule."""
    stream = simulation.iter_evolve_to_time(0.3, output_interval=0.1, batch_size=2)
    times, _ = next(stream)
    times[:] = 100
    remaining = np.concatenate([times for times, _ in stream])
    np.testing.assert_allclose(remaining, [0.1, 0.2, 0.3], rtol=0, atol=1e-15)


def test_state_only_stream_skips_diagnostic_reconstruction(simulation, monkeypatch):
    """Sampling induced Br alone must not solve diagnostic fields."""
    from pynamit.simulation.response import ElectrodynamicResponse

    def unexpected(*args, **kwargs):
        pytest.fail("State-only streaming must not reconstruct diagnostics.")

    monkeypatch.setattr(ElectrodynamicResponse, "output_coefficients", unexpected)
    for times, outputs in simulation.iter_evolve_to_time(
        0.3, output_interval=0.1, field_names=("induced_Br",), sample_equilibrium=True
    ):
        assert outputs.keys() == {"dynamic", "equilibrium"}
        assert outputs["dynamic"].keys() == {"induced_Br"}
        assert outputs["equilibrium"].keys() == {"induced_Br"}
        assert simulation.current_time == times[-1]
    assert not simulation.outputs


def test_stream_field_selection_fails_before_advancing(simulation):
    """An invalid output field leaves the live state unchanged."""
    with pytest.raises(ValueError, match="Unknown output fields"):
        simulation.iter_evolve_to_time(0.3, field_names=("not_a_field",))
    assert simulation.current_time == 0


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_invalid_batch_size_fails_before_evolution(simulation, batch_size):
    """Reject invalid batch controls before advancing the live state."""
    with pytest.raises(ValueError, match="batch_size"):
        simulation.iter_evolve_to_time(0.2, batch_size=batch_size)
    assert simulation.current_time == 0
