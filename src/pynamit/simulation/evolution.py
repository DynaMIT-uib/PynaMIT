"""Input-event scheduling and backend-native physical samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from kompe.math import get_array_module

from pynamit.simulation.electrodynamics import induction
from pynamit.simulation.response import ElectrodynamicResponse
from pynamit.storage.field_time_series import time_roundoff

if TYPE_CHECKING:
    from pynamit.simulation.simulation import Simulation

DEFAULT_DT_SECONDS = induction.DEFAULT_DT_SECONDS
DEFAULT_OUTPUT_INTERVAL_SECONDS = 0.1
DEFAULT_RTOL = induction.DEFAULT_RTOL
DEFAULT_ATOL = induction.DEFAULT_ATOL
DEFAULT_BATCH_SIZE = 32


def _integer_option(value, *, name, minimum=1):
    """Check integer counts and orders without silent truncation."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _boolean_option(value, *, name):
    """Return a boolean without accepting arbitrary truthy values."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean value.")
    return bool(value)


@dataclass(frozen=True)
class _EvolutionOptions:
    """Validated output times and integration controls."""

    target_time: float
    dt: float | None
    output_interval: float | None
    output_times: tuple[float, ...] | None
    batch_size: int
    rtol: float
    atol: float
    initialize_from_equilibrium: bool
    sample_equilibrium: bool

    @classmethod
    def from_values(
        cls,
        config,
        *,
        t,
        dt,
        output_interval,
        output_times,
        batch_size,
        rtol,
        atol,
        initialize_from_equilibrium,
        sample_equilibrium,
    ):
        """Normalize public options before numerical work."""
        if isinstance(t, (bool, np.bool_)):
            raise ValueError("t must be a finite, non-negative simulation time.")
        target_time = float(t)
        if not np.isfinite(target_time) or target_time < 0:
            raise ValueError("t must be a finite, non-negative simulation time.")
        if config.integrator == "euler":
            dt = DEFAULT_DT_SECONDS if dt is None else dt
            if isinstance(dt, (bool, np.bool_)) or not np.isfinite(dt) or dt <= 0:
                raise ValueError("dt must be finite and greater than zero.")
            dt = float(dt)
        elif dt is not None:
            raise ValueError("dt controls Euler stepping; omit it for other integrators.")
        for name, tolerance in (("rtol", rtol), ("atol", atol)):
            if (
                isinstance(tolerance, (bool, np.bool_))
                or not np.isfinite(tolerance)
                or tolerance <= 0
            ):
                raise ValueError(f"{name} must be finite and greater than zero.")

        if output_times is not None:
            if output_interval is not None:
                raise ValueError("Specify output_interval or output_times, not both.")
            times = np.asarray(output_times)
            if times.dtype.kind == "b":
                raise ValueError("output_times must contain numerical times, not booleans.")
            times = np.asarray(times, dtype=float)
            if (
                times.ndim != 1
                or not np.all(np.isfinite(times))
                or np.any(times < 0)
                or np.any(times > target_time)
                or np.any(np.diff(times) <= time_roundoff(times[1:]))
            ):
                raise ValueError("output_times must be increasing times between zero and t.")
            output_times = tuple(map(float, times))
        else:
            output_interval = (
                DEFAULT_OUTPUT_INTERVAL_SECONDS if output_interval is None else output_interval
            )
            if (
                isinstance(output_interval, (bool, np.bool_))
                or not np.isfinite(output_interval)
                or output_interval <= 0
            ):
                raise ValueError("output_interval must be finite and greater than zero.")
            output_interval = float(output_interval)

        sample_equilibrium = (
            config.save_equilibria
            if sample_equilibrium is None
            else _boolean_option(sample_equilibrium, name="sample_equilibrium")
        )
        return cls(
            target_time=target_time,
            dt=dt,
            output_interval=output_interval,
            output_times=output_times,
            batch_size=_integer_option(batch_size, name="batch_size"),
            rtol=float(rtol),
            atol=float(atol),
            initialize_from_equilibrium=_boolean_option(
                initialize_from_equilibrium, name="initialize_from_equilibrium"
            ),
            sample_equilibrium=sample_equilibrium,
        )


class _TimeEvolution:
    """Schedule forcing, evolution, and output for one simulation."""

    def __init__(self, simulation: Simulation):
        self.simulation = simulation
        self._input_series = None
        self._input_values = {}
        self._forcing_values = {}
        self._forcing_response = None
        self._noninductive_response = None
        self._equilibrium_state = None
        self._stepper_setup = None
        self._stepper_forcing = None
        self._stepper = None

    def _response_and_forcing(self, entries):
        """Update the physical response from already selected inputs."""
        simulation = self.simulation
        series = simulation.inputs.input_series
        previous = self._input_values if series is self._input_series else {}
        response = self._forcing_response
        if (
            response is None
            or "conductance" not in previous
            or entries["conductance"] is not previous["conductance"]
        ):
            response = ElectrodynamicResponse.from_conductance(
                simulation.geometry,
                simulation.config,
                series.get_field_space("conductance"),
                entries["conductance"],
                previous=simulation._response,
            )
        changed = response is not self._forcing_response
        forcing_values = self._forcing_values.copy() if series is self._input_series else {}
        for key, variables in series.variables.items():
            if key == "conductance":
                continue
            values = entries[key]
            if key in previous and values is previous[key]:
                continue
            changed = True
            if values is None:
                for name in variables:
                    forcing_values.pop(name, None)
                continue
            # Storage already owns, shapes, and gauges these fields.
            xp = get_array_module()
            forcing_values.update({name: xp.asarray(values[name]) for name in variables})
        self._input_series = series
        self._input_values = entries
        self._forcing_values = forcing_values
        self._forcing_response = simulation._response = response
        if changed:
            self._noninductive_response = None
            self._equilibrium_state = None
        if self._noninductive_response is None:
            self._noninductive_response = response.solve_noninductive_response(
                **self._forcing_values
            )
        return response, *self._noninductive_response

    def iter_coefficients(self, options, *, field_names=None):
        """Yield backend-native samples without retaining histories.

        Each yield leaves the live state at its last sample. Resuming
        this iterator continues the same accepted solver steps; closing
        it leaves a usable checkpoint and never performs hidden work.
        """
        simulation = self.simulation
        start_time = float(simulation.current_time)
        target_time = options.target_time
        if start_time > target_time + time_roundoff(target_time):
            raise ValueError(
                f"Target time {target_time:g} s precedes the active checkpoint at "
                f"{start_time:g} s. Start from an earlier trajectory to backfill outputs."
            )
        if options.output_times is None:
            interval = options.output_interval
            first = max(0, int(np.ceil(start_time / interval)))
            last = int(np.floor(target_time / interval))
            times = np.arange(first, last + 1, dtype=float) * interval
        else:
            times = np.asarray(options.output_times, dtype=float)
            if np.any(times < start_time - time_roundoff(start_time)):
                raise ValueError("output_times precede the active checkpoint.")
        # Explicit output_times do not implicitly add the initial state.
        # Always emit the final state, including an off-grid target.
        times = np.append(times[times < target_time - time_roundoff(target_time)], target_time)
        dynamic_state = simulation._evolution_state
        series = simulation.inputs.input_series
        if simulation.config.alfven_speed is not None and "boundary_Br" in series.datasets:
            normal_field = series.datasets["boundary_Br"]
            name = series.get_data_var_name("boundary_Br", "boundary_Br")
            values = normal_field[name].transpose("time", ...).values
            if np.any(values != values[0]) or (
                float(normal_field.time.values[0]) > 0 and np.any(values[0] != 0)
            ):
                raise NotImplementedError(
                    "The radial Alfvén model requires time-independent outer Br from t=0. "
                    "A changing normal field needs compatible gap Faraday forcing."
                )
        intervals = series.iter_intervals(
            start_time,
            target_time,
            previous=self._input_values if series is self._input_series else None,
        )
        output_index = 0
        for left, right, entries in intervals:
            response, E, jr = self._response_and_forcing(entries)
            if dynamic_state is None:
                if options.initialize_from_equilibrium:
                    self._equilibrium_state = induction.equilibrium_state(
                        response, E, self._forcing_values.get("incoming_alfven_voltage")
                    )
                    dynamic_state = get_array_module(self._equilibrium_state).array(
                        self._equilibrium_state, copy=True
                    )
                else:
                    size = simulation.geometry.poloidal_basis.coefficient_count
                    if simulation.config.alfven_speed is not None:
                        size += simulation.geometry.horizontal_basis.coefficient_count
                    dynamic_state = get_array_module().zeros(size)
                simulation._set_evolution_state(dynamic_state, left)
            # Magnetic states are continuous across forcing changes.
            # Algebraic fields use new inputs, also at the final time.
            while output_index < times.size and times[output_index] <= left + time_roundoff(left):
                batch_times = times[output_index : output_index + 1]
                simulation.current_time = float(batch_times[-1])
                yield (
                    batch_times.copy(),
                    self._sample_coefficients(
                        dynamic_state[..., None],
                        response,
                        E,
                        jr,
                        options.sample_equilibrium,
                        field_names,
                    ),
                )
                output_index += 1
            if right <= left:
                continue
            stop = int(np.searchsorted(times, right - time_roundoff(right), side="left"))
            interior = times[output_index:stop]
            evaluation_times = np.append(interior, right)
            setup = (response, options.dt, options.rtol, options.atol)
            if setup != self._stepper_setup or E is not self._stepper_forcing:
                self._stepper = induction.build_induction_stepper(
                    response,
                    E,
                    incoming_alfven_voltage=self._forcing_values.get("incoming_alfven_voltage"),
                    dt=options.dt,
                    rtol=options.rtol,
                    atol=options.atol,
                )
                self._stepper_setup = setup
                self._stepper_forcing = E
            samples = self._stepper(
                dynamic_state,
                evaluation_times - left,
                output_interval=options.output_interval,
                batch_size=options.batch_size,
            )
            index = 0
            for states in samples:
                count = states.shape[-1]
                batch_times = evaluation_times[index : index + count]
                sampled_count = min(count, interior.size - index)
                if sampled_count > 0:
                    # This block may include an unsampled endpoint.
                    # Expose only the last yielded sample as live state
                    # until the caller requests further evolution.
                    simulation._set_evolution_state(
                        states[..., sampled_count - 1], batch_times[sampled_count - 1]
                    )
                    yield (
                        batch_times[:sampled_count].copy(),
                        self._sample_coefficients(
                            states[..., :sampled_count],
                            response,
                            E,
                            jr,
                            options.sample_equilibrium,
                            field_names,
                        ),
                    )
                    output_index += sampled_count
                dynamic_state = states[..., -1]
                simulation._set_evolution_state(dynamic_state, batch_times[-1])
                index += count

    def _sample_coefficients(
        self, magnetic_state, response, E, jr, sample_equilibrium, field_names
    ):
        """Evaluate fields with a trailing sample axis."""
        xp = get_array_module(magnetic_state, E, jr)
        # Own yielded states so edits cannot alter live checkpoints
        # or the stepper's pending state. Calculate other fields.
        states = {"dynamic": magnetic_state}
        if sample_equilibrium:
            if self._equilibrium_state is None:
                self._equilibrium_state = induction.equilibrium_state(
                    response, E, self._forcing_values.get("incoming_alfven_voltage")
                )
            equilibrium = xp.broadcast_to(self._equilibrium_state[..., None], magnetic_state.shape)
            states["equilibrium"] = equilibrium
        outputs = {}
        for key, state in states.items():
            state = xp.array(state, copy=True)
            count = self.simulation.geometry.poloidal_basis.coefficient_count
            Br = state[:count]
            T = state[count:] if self.simulation.config.alfven_speed is not None else None
            # State-only consumers need neither electric potentials
            # nor boundary current. Do not reconstruct them at all.
            fields = {"induced_Br": Br}
            if T is not None:
                fields["toroidal_magnetic_potential"] = T
            if field_names is None or not set(field_names) <= fields.keys():
                fields = response.output_coefficients(
                    Br, E[..., None], jr[..., None], toroidal_magnetic_potential=T
                )
            outputs[key] = (
                fields if field_names is None else {name: fields[name] for name in field_names}
            )
        return outputs
