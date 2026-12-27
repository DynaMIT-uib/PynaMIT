"""Configure and evolve a coupled PynaMIT simulation."""

from dataclasses import replace

import numpy as np
from kompe.constants import EARTH_RADIUS_M
from kompe.math import get_array_module

from pynamit.results.simulation_results import SimulationResults
from pynamit.simulation.config import SimulationConfig
from pynamit.simulation.electrodynamics import induction, interhemispheric
from pynamit.simulation.evolution import (
    DEFAULT_ATOL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_RTOL,
    _boolean_option,
    _EvolutionOptions,
    _integer_option,
    _TimeEvolution,
)
from pynamit.simulation.input_manifest import (
    validate_prepared_input_compatibility,
    validate_radial_current_domain,
)
from pynamit.simulation.input_preparation import InputPreparation
from pynamit.simulation.response import ElectrodynamicResponse
from pynamit.storage.field_time_series import FieldTimeSeries, time_roundoff

DEFAULT_SAMPLES_PER_WRITE = 10


class Simulation:
    """Configure, drive, evolve, and persist one coupled MIT simulation.

    ``inputs`` is an :class:`InputPreparation`: set or inspect forcing
    there, then evolve the simulation. Without a directory, inputs and
    outputs stay in memory until ``save(directory)`` is called.

    ``current_time`` and ``induced_Br`` are the live dynamic state,
    independent of recorded results. With ``alfven_speed``,
    ``toroidal_magnetic_potential`` is an additional independent state
    in tesla. Both fields are None initially.
    Use ``set_state`` for an initial condition and ``restore_state``
    for a recorded checkpoint. Opening a saved simulation restores
    its latest dynamic checkpoint once, not on each continuation.
    """

    def __init__(
        self,
        simulation_directory=None,
        *,
        Nmax=20,
        Mmax=20,
        Ncs=30,
        model_grid=None,
        RI=EARTH_RADIUS_M + 110.0e3,
        RM=None,
        magnetic_boundary_shielding=False,
        main_field_kind="dipole",
        main_field_epoch=None,
        main_field_B0=None,
        fac_integration_radii=None,
        enable_pfac_coupling=True,
        enable_interhemispheric_coupling=False,
        interhemispheric_coupling_latitude=50,
        interhemispheric_electric_field_weight=1e-5,
        boundary_jr_remapping=None,
        boundary_Br_remapping=None,
        conductance_basis=None,
        u_remapping=None,
        Q_eff_remapping=None,
        E_neutral_wind_remapping=None,
        t0="2020-01-01 00:00:00",
        save_equilibria=True,
        integrator="euler",
        alfven_speed=None,
        least_squares_solver=None,
        least_squares_tolerance=1e-15,
        least_squares_preconditioner=None,
        reuse_preconditioner=False,
        toroidal_potential_regularization_lambda=0.0,
        artifact_storage="auto",
        operator_cache_directory=None,
        horizontal_basis_kind="SH",
        area_weighted_least_squares=False,
    ):
        """Initialize a coupled MIT simulation.

        Parameters
        ----------
        simulation_directory : path-like, optional
            Directory for persisted settings, inputs, and outputs.
        Nmax, Mmax, Ncs : int, optional
            Spherical-harmonic truncation and cubed-sphere resolution.
        model_grid : kompe.SphericalGrid, optional
            Physical coupling points and quadrature weights, independent
            of coefficient bases. Defaults to a CS mesh with Ncs cells
            along each face edge.
        RI, RM : float, optional
            Ionospheric and magnetospheric radii in meters.
        magnetic_boundary_shielding : bool, optional
            Impose a shielding condition at ``RM``.
        main_field_kind, main_field_epoch, main_field_B0 : optional
            Main-field model, decimal-year epoch, and optional field
            magnitude override.
        fac_integration_radii : array-like, optional
            Radii used to integrate the FAC poloidal field.
        enable_pfac_coupling : bool, optional
            Include the FAC poloidal field in the coupled response.
        enable_interhemispheric_coupling : bool, optional
            Couple conjugate current and electric-field solutions.
        interhemispheric_coupling_latitude : float, optional
            Absolute latitude bounding the coupled low-latitude region.
        interhemispheric_electric_field_weight : float, optional
            Relative least-squares weight of the conjugate constraint.
        boundary_jr_remapping, boundary_Br_remapping,
        conductance_basis, u_remapping,
        Q_eff_remapping, E_neutral_wind_remapping :
            Sample remapping choices, except ``conductance_basis`` which
            selects conductance storage. The simulation schema
            determines the coefficient spaces. Each projection route
            has defaults resolved against the actual horizontal basis.
        t0 : str, optional
            Physical start time.
        save_equilibria : bool, optional
            Save instantaneous induction equilibria by default.
        integrator : str, optional
            Integrator used for magnetic-state evolution.
        alfven_speed : float, optional
            Fixed upper shear-Alfvén speed in m/s. When set, evolve
            both Br and toroidal magnetic potential instead of imposing
            FAC algebraically. Currently requires radial geometry, SH,
            and finite RM. Input is ``incoming_alfven_voltage``; the
            prescribed outer normal magnetic field must remain fixed.
        least_squares_solver, least_squares_preconditioner : optional
            Shared algorithm and preconditioner for input and response
            fits. Defaults are SH ``normal_pinv`` and CS ``lsmr``.
        least_squares_tolerance : float, optional
            Shared fit tolerance; see ``kompe.math.LeastSquaresSolver``
            for its algorithm-specific meaning. Fixed geometric inverse
            operators are independent of these fit settings.
        reuse_preconditioner : bool, optional
            Reuse a compatible iterative-solver preconditioner.
        toroidal_potential_regularization_lambda : float, optional
            Regularization strength for the toroidal-potential solve.
        artifact_storage : {'auto', 'netcdf', 'zarr'}, optional
            Preferred storage backend for newly saved artifacts.
        operator_cache_directory : path-like, optional
            Shared cache for deterministic numerical operators.
        horizontal_basis_kind : {'SH', 'CS'}, optional
            Horizontal surface basis.
        area_weighted_least_squares : bool, optional
            Use surface-area weights for projections without explicit
            weights.
        """
        config = SimulationConfig(
            RI=RI,
            RM=RM,
            magnetic_boundary_shielding=magnetic_boundary_shielding,
            interhemispheric_coupling_latitude=interhemispheric_coupling_latitude,
            enable_pfac_coupling=enable_pfac_coupling,
            enable_interhemispheric_coupling=enable_interhemispheric_coupling,
            fac_integration_radii=fac_integration_radii,
            interhemispheric_electric_field_weight=interhemispheric_electric_field_weight,
            main_field_kind=main_field_kind,
            main_field_epoch=main_field_epoch,
            main_field_B0=main_field_B0,
            boundary_jr_remapping=boundary_jr_remapping,
            boundary_Br_remapping=boundary_Br_remapping,
            u_remapping=u_remapping,
            Q_eff_remapping=Q_eff_remapping,
            E_neutral_wind_remapping=E_neutral_wind_remapping,
            area_weighted_least_squares=area_weighted_least_squares,
            t0=t0,
            save_equilibria=save_equilibria,
            integrator=integrator,
            alfven_speed=alfven_speed,
            least_squares_solver=least_squares_solver,
            least_squares_tolerance=least_squares_tolerance,
            least_squares_preconditioner=least_squares_preconditioner,
            reuse_preconditioner=reuse_preconditioner,
            toroidal_potential_regularization_lambda=toroidal_potential_regularization_lambda,
        )
        self.inputs = InputPreparation.from_config(
            config,
            input_directory=simulation_directory,
            artifact_storage=artifact_storage,
            operator_cache_directory=operator_cache_directory,
            Nmax=Nmax,
            Mmax=Mmax,
            Ncs=Ncs,
            horizontal_basis_kind=horizontal_basis_kind,
            conductance_basis=conductance_basis,
            model_grid=model_grid,
        )
        self._open_simulation_runtime()

    def _open_simulation_runtime(self):
        """Initialize output and evolution state."""
        if self.inputs._constraint_norm != interhemispheric.CONSTRAINT_NORM:
            raise ValueError(
                "Saved settings use an older electrodynamic constraint norm. "
                "Read the trajectory with SimulationResults.from_directory, or start a new "
                "experiment with Simulation.from_inputs(InputPreparation.from_directory(...))."
            )
        self.results = SimulationResults(self.inputs)
        self.config = self.inputs.config
        self.main_field = self.inputs.main_field
        self.model_grid = self.inputs.model_grid
        self.operator_cache = self.inputs.operator_cache
        self._response = None
        self.current_time = 0.0
        self.induced_Br = None
        self.toroidal_magnetic_potential = None
        self._time_evolution = _TimeEvolution(self)
        if "dynamic" in self.outputs:
            self.restore_state()
        elif self.results.inductive_gap is not None:
            self.current_time = float(self.results.inductive_gap.time.values[-1])

    def _require_ordinary_state(self):
        """Keep linkage histories separate from radial evolution."""
        if (
            self.results.inductive_gap is not None
            or "gap_boundary" in self.results.input_series.datasets
        ):
            raise ValueError("Use evolve_inductive_gap on a fresh simulation for gap inputs.")

    @property
    def outputs(self):
        """Return the live output datasets on their native grids."""
        return self.results.outputs

    @property
    def geometry(self):
        """Return the shared, lazily constructed physical geometry."""
        return self.results.geometry

    def set_state(self, induced_Br, *, toroidal_magnetic_potential=None, time=None):
        """Set the magnetic coefficients and their time in seconds.

        With an Alfvén load, supply both induced Br and toroidal
        magnetic potential T, in tesla. They are independent dynamic
        states; neither is inferred from the other. The ordinary
        algebraic-FAC model accepts only induced Br.

        Own a backend array, independent of the caller and recorded
        results. Omitted time means the current live time. No output is
        written; the next evolution starts here, not at a saved row.
        Use a new simulation to branch before existing dynamic output.
        """
        self._require_ordinary_state()
        time = FieldTimeSeries._time_value(self.current_time if time is None else time)
        if time < 0:
            raise ValueError("State time must be non-negative.")
        dynamic = self.outputs.get("dynamic")
        if dynamic is not None and time < float(dynamic.time.values[-1]) - time_roundoff(time):
            raise ValueError(
                "State time precedes recorded dynamic output; use a new simulation to branch."
            )
        if (self.config.alfven_speed is None) != (toroidal_magnetic_potential is None):
            raise ValueError(
                "Supply toroidal_magnetic_potential exactly when an Alfvén load is enabled."
            )
        fields = {"induced_Br": induced_Br}
        if toroidal_magnetic_potential is not None:
            fields["toroidal_magnetic_potential"] = toroidal_magnetic_potential
        for name, values in fields.items():
            space = self.results.schema.output_field_spaces["dynamic"][name]
            values = space.validate_coefficients(values)
            if values.shape != space.shape:
                raise ValueError(f"{name} must have shape {space.shape}, without batch axes.")
            xp = get_array_module(values)
            if not bool(xp.all(xp.isfinite(values))):
                raise ValueError(f"{name} must contain finite coefficients.")
            fields[name] = xp.array(values, copy=True)
        # Validate the whole checkpoint before changing either field.
        for name, values in fields.items():
            setattr(self, name, values)
        self.current_time = time

    @property
    def _evolution_state(self):
        """Pack the evolved magnetic degrees of freedom."""
        self._require_ordinary_state()
        if self.induced_Br is None or self.config.alfven_speed is None:
            return self.induced_Br
        xp = get_array_module(self.induced_Br, self.toroidal_magnetic_potential)
        return xp.concatenate((self.induced_Br, self.toroidal_magnetic_potential))

    def _set_evolution_state(self, state, time):
        """Own an accepted solver checkpoint."""
        xp = get_array_module(state)
        count = self.geometry.poloidal_basis.coefficient_count
        self.induced_Br = xp.array(state[:count], copy=True)
        if self.config.alfven_speed is not None:
            self.toroidal_magnetic_potential = xp.array(state[count:], copy=True)
        self.current_time = float(time)

    def restore_state(self, results=None, *, time=None):
        """Restore an exact dynamic checkpoint, latest by default.

        ``results`` defaults to this simulation's recorded results.
        Pass another SimulationResults to start an independent branch.
        Coefficient space, radius, frame, and time origin must agree.
        Never interpolate or borrow a nearby checkpoint.
        """
        results = self.results if results is None else results
        series = results.output_series
        dynamic = series.datasets.get("dynamic")
        if dynamic is None:
            raise ValueError("No dynamic checkpoint is available to restore.")
        if (self.config.alfven_speed is None) != (results.config.alfven_speed is None):
            raise ValueError("Checkpoint and simulation use different FAC evolution models.")
        source_space = series.get_field_space("dynamic", "induced_Br")
        target_space = self.results.schema.output_field_spaces["dynamic"]["induced_Br"]
        if source_space.signature != target_space.signature or any(
            getattr(results.config, name) != getattr(self.config, name)
            for name in ("RI", "horizontal_coordinate_system", "t0")
        ):
            raise ValueError(
                "Checkpoint coordinates, time origin, or coefficient space do not match."
            )
        if (
            self.config.main_field_kind == "dipole"
            and results.config.main_field_epoch != self.config.main_field_epoch
        ):
            raise ValueError("Checkpoint dipole coordinate epochs do not match.")
        time = (
            float(dynamic.time.values[-1]) if time is None else FieldTimeSeries._time_value(time)
        )
        matches = np.flatnonzero(np.abs(dynamic.time.values - time) <= time_roundoff(time))
        if not matches.size:
            raise ValueError(f"No dynamic checkpoint exists at t={time:g} s.")
        time = float(dynamic.time.values[matches[-1]])
        variables = ("induced_Br",)
        if self.config.alfven_speed is not None:
            for name in ("RM", "magnetic_boundary_shielding"):
                if getattr(results.config, name) != getattr(self.config, name):
                    raise ValueError("Checkpoint magnetic boundary geometry does not match.")
            source_T = series.get_field_space("dynamic", "toroidal_magnetic_potential")
            target_T = self.results.schema.output_field_spaces["dynamic"][
                "toroidal_magnetic_potential"
            ]
            if source_T.signature != target_T.signature:
                raise ValueError("Checkpoint toroidal coefficient spaces do not match.")
            variables += ("toroidal_magnetic_potential",)
        self.set_state(**series.get_entry("dynamic", time, variables=variables), time=time)

    @property
    def simulation_directory(self):
        """Return the directory, or None for an in-memory simulation."""
        return self.results.simulation_directory

    def save(self, directory=None, *, artifact_storage=None):
        """Save recorded histories and enable automatic later writes.

        To record an edited or newly set live state first, call
        ``record_state()``. Saving histories does not
        change their coefficients to match an unrecorded live state.
        """
        self.results.save(directory, artifact_storage=artifact_storage)

    def output_coefficients(self):
        """Evaluate live output without recording it.

        Return physical induced Br, boundary current, and electric
        potentials. Unlike sampling ``results``, this sees an edited
        live field even when no output has been recorded at this time.
        """
        self._require_ordinary_state()
        if self.induced_Br is None:
            raise ValueError("Initialize the live state before evaluating its output.")
        series = self.results.input_series
        evolution = self._time_evolution
        _, _, entries = next(
            series.iter_intervals(
                self.current_time,
                self.current_time,
                previous=evolution._input_values if series is evolution._input_series else None,
            )
        )
        response, E, jr = evolution._response_and_forcing(entries)
        return response.output_coefficients(
            self.induced_Br, E, jr, toroidal_magnetic_potential=self.toroidal_magnetic_potential
        )

    def equilibrium_coefficients(self, time=None, *, interpolation=False):
        """Calculate equilibria without changing state or histories.

        ``time`` is seconds after t0, defaulting to the live time.
        A 1-D query retains order and repetitions as a trailing
        time axis. Times need not follow the live trajectory. Inputs are
        held at their timestamps unless interpolation is requested.
        Missing optional forcing is zero before onset; conductance is
        required. Consecutive cases with equal conductance share one
        batched closure solve.
        """
        self._require_ordinary_state()
        time = self.current_time if time is None else time
        series = self.results.input_series
        conductance = series.get_entry("conductance", time, interpolation)
        times = np.atleast_1d(np.asarray(time, dtype=float))
        if np.any(times < 0):
            raise ValueError("Equilibrium times must be non-negative.")
        if conductance is None:
            raise ValueError("Conductance is required at every requested equilibrium time.")
        scalar = np.ndim(time) == 0
        if scalar:
            conductance = {name: values[..., None] for name, values in conductance.items()}
        same = np.ones(times.size - 1, dtype=bool)
        for values in conductance.values():
            same &= np.all(values[..., 1:] == values[..., :-1], axis=tuple(range(values.ndim - 1)))
        boundaries = np.r_[0, np.flatnonzero(~same) + 1, times.size]
        batches = []
        response = self._response
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            response = ElectrodynamicResponse.from_conductance(
                self.geometry,
                self.config,
                series.get_field_space("conductance"),
                {name: values[..., start] for name, values in conductance.items()},
                previous=response,
            )
            forcing = {}
            for key in series.datasets:
                if key != "conductance":
                    forcing.update(
                        series.get_entry(key, times[start:stop], interpolation, fill_value=0)
                    )
            E, jr = response.solve_noninductive_response(**forcing)
            state = induction.equilibrium_state(
                response, E, forcing.get("incoming_alfven_voltage")
            )
            count = self.geometry.poloidal_basis.coefficient_count
            T = state[count:] if self.config.alfven_speed is not None else None
            fields = response.output_coefficients(
                state[:count], E, jr, toroidal_magnetic_potential=T
            )
            xp = get_array_module(state)
            # Without forcing, the zero solution has no batch axis.
            batches.append(
                {
                    name: xp.broadcast_to(
                        value[..., None] if value.ndim == 1 else value,
                        value.shape[:1] + (stop - start,),
                    )
                    for name, value in fields.items()
                }
            )
        self._response = response
        fields = (
            batches[0]
            if len(batches) == 1
            else {
                name: xp.concatenate([batch[name] for batch in batches], axis=-1)
                for name in batches[0]
            }
        )
        return {name: value[..., 0] for name, value in fields.items()} if scalar else fields

    def record_state(self, *, save=True):
        """Record the live dynamic state without advancing it.

        Return the recorded coefficient dictionary. If a directory is
        bound, ``save=True`` also writes the dynamic stream. Equilibrium
        diagnostics are independent; use ``sample_equilibria`` for them.
        """
        fields = self.output_coefficients()
        self.results.output_series.add_entry("dynamic", fields, self.current_time)
        if save:
            self._save_output("dynamic")
        return fields

    def sample_equilibria(
        self,
        times,
        *,
        interpolation=False,
        samples_per_write=DEFAULT_SAMPLES_PER_WRITE,
        save=True,
        quiet=False,
    ):
        """Record independent equilibria, including earlier times.

        Evaluate bounded batches without changing the live
        trajectory. ``save`` writes to an already bound directory. No
        integrator, step size, or dynamic checkpoint is involved.
        """
        times = np.asarray(times)
        if (
            times.ndim != 1
            or not times.size
            or times.dtype.kind not in "fiu"
            or not np.all(np.isfinite(times))
            or np.any(times < 0)
            or np.any(times[1:] <= times[:-1] + time_roundoff(times[1:]))
        ):
            raise ValueError("times must be a nonempty, increasing array of non-negative times.")
        size = _integer_option(samples_per_write, name="samples_per_write")
        for start in range(0, times.size, size):
            batch_times = times[start : start + size]
            fields = self.equilibrium_coefficients(batch_times, interpolation=interpolation)
            xp = get_array_module(*fields.values())
            self.results.output_series.add_entries(
                "equilibrium",
                {name: xp.moveaxis(value, -1, 0) for name, value in fields.items()},
                batch_times,
            )
            if save:
                self._save_output("equilibrium")
            if not quiet:
                print(f"Equilibrium at t = {batch_times[-1]:g} / {times[-1]:g} s", flush=True)

    def _save_output(self, *keys):
        """Persist outputs and their magnetic reconstruction data."""
        if self.geometry.main_field.kind != "radial" and self.config.enable_pfac_coupling:
            self.results.save_boundary_jr_to_gap_Br_matrix_if_missing(
                self.geometry.boundary_jr_to_gap_Br_matrix
            )
        if self.results.artifact_store is not None:
            # A recorded trajectory must carry its current forcing, even
            # after a separate input export to another directory.
            if self.inputs.artifact_store is not self.results.artifact_store:
                for key in self.inputs:
                    self.inputs.input_series.save(key, self.results.artifact_store)
            for key in keys:
                self.results.output_series.save(key, self.results.artifact_store)

    def __repr__(self):
        """Summarize the live simulation for interactive sessions."""
        inputs = ", ".join(sorted(self.inputs)) or "none"
        outputs = ", ".join(sorted(self.outputs)) or "none"
        return (
            f"Simulation(horizontal_basis={self.geometry.horizontal_basis!r}, "
            f"model_points={self.model_grid.size}, current_time={float(self.current_time):g}, "
            f"inputs=[{inputs}], outputs=[{outputs}], "
            f"simulation_directory={self.simulation_directory!r})"
        )

    @property
    def response(self):
        """Return the fixed response for conductance at current time."""
        return self.response_at_time(self.current_time)

    def response_at_time(self, time, *, interpolation=False):
        """Return a fixed response without changing simulation time."""
        series = self.results.input_series
        self._response = ElectrodynamicResponse.from_conductance(
            self.geometry,
            self.config,
            series.get_field_space("conductance"),
            series.get_entry("conductance", time, interpolation),
            previous=self._response,
        )
        return self._response

    @classmethod
    def from_config(
        cls,
        config: SimulationConfig,
        *,
        simulation_directory=None,
        artifact_storage="auto",
        operator_cache_directory=None,
        geometry=None,
        **spatial_options,
    ):
        """Construct a simulation from a normalized configuration."""
        if not isinstance(config, SimulationConfig):
            raise TypeError("Simulation.from_config requires a SimulationConfig.")
        simulation = cls.__new__(cls)
        simulation.inputs = InputPreparation.from_config(
            config,
            input_directory=simulation_directory,
            artifact_storage=artifact_storage,
            operator_cache_directory=operator_cache_directory,
            geometry=geometry,
            **spatial_options,
        )
        simulation._open_simulation_runtime()
        return simulation

    @classmethod
    def from_directory(
        cls, simulation_directory, *, artifact_storage="auto", operator_cache_directory=None
    ):
        """Reopen a trajectory with its saved physical configuration."""
        simulation = cls.__new__(cls)
        simulation.inputs = InputPreparation.from_directory(
            simulation_directory,
            artifact_storage=artifact_storage,
            operator_cache_directory=operator_cache_directory,
        )
        simulation._open_simulation_runtime()
        return simulation

    @classmethod
    def from_geometry(
        cls, geometry, *, simulation_directory=None, artifact_storage="auto", **settings
    ):
        """Reuse geometry with independent inputs and outputs."""
        simulation = cls.__new__(cls)
        simulation.inputs = InputPreparation.from_geometry(
            geometry,
            input_directory=simulation_directory,
            artifact_storage=artifact_storage,
            **settings,
        )
        simulation._open_simulation_runtime()
        return simulation

    @classmethod
    def from_inputs(
        cls,
        inputs: InputPreparation,
        *,
        simulation_directory=None,
        artifact_storage="auto",
        **settings,
    ):
        """Copy prepared inputs into an independent simulation.

        Inherit the preparation's configuration and apply explicit
        simulation-setting overrides. Coefficient spaces, physical
        coordinates and time origin must remain compatible. Source
        datasets are loaded and copied once; later edits or deletion
        of the source package cannot change this trajectory.
        """
        if not isinstance(inputs, InputPreparation):
            raise TypeError("Simulation.from_inputs requires an InputPreparation.")
        config = replace(inputs.config, **settings)
        validate_prepared_input_compatibility(inputs.config, config, input_datasets=tuple(inputs))
        if "boundary_jr" in inputs:
            validate_radial_current_domain(inputs["boundary_jr"], config)
        if (
            "E_neutral_wind" in inputs
            and "E_neutral_wind_r" not in inputs.schema.input_variables["E_neutral_wind"]
        ):
            raise ValueError(
                "These electric-wind inputs lack radial E. Re-prepare E_neutral_wind "
                "with all three components before starting a new simulation."
            )
        simulation = cls.from_config(
            config,
            simulation_directory=simulation_directory,
            artifact_storage=artifact_storage,
            geometry=inputs.geometry,
        )
        if simulation.inputs or simulation.outputs:
            raise ValueError("Use an empty destination when constructing from prepared inputs.")
        simulation.results.input_series.datasets.update(
            {key: dataset.compute().copy(deep=True) for key, dataset in inputs.items()}
        )
        if simulation.results.artifact_store is not None:
            simulation.save()
        return simulation

    def evolve_inductive_gap(
        self,
        output_times,
        *,
        alfven_speed,
        open_flux=None,
        driver_times=None,
        generator=None,
        incident_flux=None,
        cap_degree=6,
        closed_count=6,
        load_degree=24,
        max_order=None,
        load_order=None,
        ionosphere_refinement=1,
        radial_nodes_per_piece=None,
        radial_pieces=None,
        geometric_radial=False,
        radial_coordinate="crossing",
        cap_profile=None,
        ocb_half_widths=None,
        stream_degree=None,
        stream_order=None,
        current_basis=None,
        upper_closure="shear",
        coupling_radius=None,
        coupling_interval=0.0,
        arc_speed=None,
        chart=None,
    ):
        """Evolve one quiet-start linkage trajectory from t=0 (seconds).

        Use fixed conductance and optional piecewise-linear winds.
        Supply alfven_speed in m/s. Each cap has its own outgoing
        shear load. Include the normal component of the shear field
        and a decaying potential remainder in the magnetic linkage.
        The same moments give the inductive voltage correction.

        On a dipole or IGRF set coupling_radius (m) below RM to expose
        crossing closed lines. Set coupling_interval (s) and
        arc_speed (m/s) to tie arcs shorter than one interval.
        With no interval every crossing goes to a wave port.
        For sampled open-circuit voltages pass a generator dict
        with potential and edge_potential in V, point by time,
        ordered as in assemble_gap(...)["interface"]. Each is
        twice the incoming wave. The two OCB values may differ.
        Incident flux is on the cut and must admit regular
        continuation through the tied arcs. For IGRF or an
        asymmetric OCB use one regular transit-time contour
        at all longitudes. The return stays at fixed apex
        longitude on the cut. crossing_apex_tau and edge_apex_tau
        give sqrt(1-r_c/L) using each physical apex radius L.
        Reuse assemble_gap(...)["crossing_chart"] as chart for
        the same field, RI and longitude grid on a lower cut.

        Pass open_flux as a positive scalar in Wb per cap for a
        sphere, or a 1D array in Wb per radian of apex longitude
        sampled uniformly from zero, excluding 360 degrees. The
        latter fixes the last returning apex at each longitude.
        The linear continuation has a common polar radius equal
        to the mean apex radius. Use a dipole or a regular IGRF
        chart, with one transition per longitude. The geometry is
        stationary. No prepared RM is needed for this workflow.

        Supply generator (V) and incident_flux (Wb) independently,
        as (coefficient, time) arrays on driver_times in seconds.
        Default times are the assembly knots from zero through the
        last output. The generator is twice the incident voltage
        in the two-cap load basis with a shared resolved rim value
        up to constants. Incident perturbation coefficients use
        the magnetic flux basis in poloidal harmonic order. On a
        sphere c_lm = RM² Br_lm / [l(l+1)]. Self flux is added by
        the solve. See the inductive gap numerics for basis order.

        The current primitive keeps separate open, closed and line
        measures. Pass ocb_half_widths in degrees of label latitude
        for the signed integrals in A/rad. Zero isolates the line.
        The open-flux solve uses normalized flux labels on the belt
        and a continuous stream with separate slopes on each side.
        Refine load_degree and load_order for wave work, the number
        of longitude samples for the chart and radial_pieces and
        radial_nodes_per_piece for the volume. This dense SciPy
        computation runs on the CPU. Check each driver for convergence.

        Omit open_flux to use the prepared RM sphere and its Green
        integral. A prepared gap_boundary supplies spherical
        external_Br (T) and incoming_potential (generator V) on
        that sphere only. It requires a vanishing slope along the
        grazing field. This route also supports the article's local
        splines, radial_coordinate="flux", geometric_radial and
        separate lower sampling via ionosphere_refinement. Set
        stream_degree for separate slopes on the prepared sphere.
        Use upper_closure="common" only for the original volume
        reconstruction. Other historical returns are study controls.

        Return ``results.inductive_gap``. Use ``Simulation.from_inputs``
        for a different trajectory.
        """
        from kompe.math import backend_context

        from pynamit.simulation.inductive_gap import evolve_gap

        if upper_closure not in ("shear", "common"):
            raise ValueError(
                "Use upper_closure='shear' for trajectories or 'common' for legacy "
                "field reconstruction. Historical controls are available in assemble_gap."
            )
        if self.outputs or self.induced_Br is not None:
            raise ValueError("Use a fresh simulation for inductive gap evolution.")
        # The traced shells, factorization and xarray histories share
        # one CPU boundary. Either backend can prepare the inputs.
        with backend_context("numpy"):
            trajectory = evolve_gap(
                self.inputs,
                output_times,
                alfven_speed=alfven_speed,
                open_flux=open_flux,
                driver_times=driver_times,
                generator=generator,
                incident_flux=incident_flux,
                cap_degree=cap_degree,
                closed_count=closed_count,
                load_degree=load_degree,
                load_order=load_order,
                max_order=max_order,
                ionosphere_refinement=ionosphere_refinement,
                radial_nodes_per_piece=radial_nodes_per_piece,
                radial_pieces=radial_pieces,
                geometric_radial=geometric_radial,
                radial_coordinate=radial_coordinate,
                cap_profile=cap_profile,
                ocb_half_widths=ocb_half_widths,
                stream_degree=stream_degree,
                stream_order=stream_order,
                current_basis=current_basis,
                upper_closure=upper_closure,
                coupling_radius=coupling_radius,
                coupling_interval=coupling_interval,
                arc_speed=arc_speed,
                chart=chart,
            )
        self.results.record_inductive_gap(trajectory)
        self.current_time = float(trajectory.time.values[-1])
        return trajectory

    def iter_evolve_to_time(
        self,
        t,
        *,
        dt=None,
        output_interval=None,
        output_times=None,
        batch_size=DEFAULT_BATCH_SIZE,
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
        initialize_from_equilibrium=True,
        sample_equilibrium=False,
        field_names=None,
    ):
        """Stream evolution without retaining or saving output history.

        Yield ``(times, outputs)`` with at most ``batch_size`` samples.
        ``times`` contains seconds after t0. ``outputs['dynamic']`` maps
        physical field names to backend arrays with a trailing time
        axis; ``sample_equilibrium=True`` adds an ``'equilibrium'`` map.
        The final time is always emitted. Integration controls and
        input-event timing are the same as in ``evolve_to_time``.

        Each yield leaves the live state at its last sample. Closing
        or abandoning the iterator does not advance it further. Do not
        edit the simulation or inputs while resuming an active iterator;
        close it first, then start a new one from the live checkpoint.
        Yielded arrays may be edited independently of the simulation.
        ``record_state()`` explicitly saves a streamed live checkpoint.

        ``field_names`` selects output coefficients. For example,
        ``field_names=("induced_Br",)`` skips diagnostic reconstruction
        entirely. Omitted names return the full output fields.
        """
        options = _EvolutionOptions.from_values(
            self.config,
            t=t,
            dt=dt,
            output_interval=output_interval,
            output_times=output_times,
            batch_size=batch_size,
            rtol=rtol,
            atol=atol,
            initialize_from_equilibrium=initialize_from_equilibrium,
            sample_equilibrium=sample_equilibrium,
        )
        if field_names is not None:
            if isinstance(field_names, str):
                raise TypeError("field_names must be a collection of field names.")
            field_names = tuple(dict.fromkeys(field_names))
            unknown = set(field_names) - self.results.schema.output_field_spaces["dynamic"].keys()
            if unknown:
                raise ValueError(f"Unknown output fields: {sorted(unknown)}.")
        return self._time_evolution.iter_coefficients(options, field_names=field_names)

    def evolve_to_time(
        self,
        t,
        *,
        dt=None,
        output_interval=None,
        output_times=None,
        samples_per_write=DEFAULT_SAMPLES_PER_WRITE,
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
        quiet=False,
        initialize_from_equilibrium=True,
        sample_equilibrium=None,
    ):
        """Evolve the inductive solution to ``t`` seconds after ``t0``.

        ``output_interval`` is a spacing in seconds, anchored at t0
        (default 0.1 s). Or, ``output_times`` gives increasing
        seconds after t0; it does not implicitly add the initial state.
        The final time is always retained as a restart checkpoint.

        Euler's ``dt`` (default 0.5 ms) is independent of output times.
        Omit dt for exponential or adaptive integration. SciPy methods
        control physical magnetic coefficients with ``rtol`` (1e-3)
        and ``atol`` (1e-12 tesla), including T when FAC evolves.
        The internal coordinate conversion
        preserves these bounds. These are not least-squares tolerances.

        ``sample_equilibrium`` also records independent diagnostics.
        Use ``sample_equilibria(times)`` for equilibrium-only output.

        ``samples_per_write`` controls batching of xarray updates and
        optional disk writes. Completed samples are also exposed on
        return or interruption. Input changes occur at their timestamps;
        input values remain held constant between records.
        Use ``iter_evolve_to_time`` for backend-native batches without
        building a result history or writing files.
        """
        simulation = self
        config = simulation.config
        output_series = simulation.results.output_series
        quiet = _boolean_option(quiet, name="quiet")
        samples_per_write = _integer_option(samples_per_write, name="samples_per_write")
        options = _EvolutionOptions.from_values(
            config,
            t=t,
            dt=dt,
            output_interval=output_interval,
            output_times=output_times,
            batch_size=samples_per_write,
            rtol=rtol,
            atol=atol,
            initialize_from_equilibrium=initialize_from_equilibrium,
            sample_equilibrium=sample_equilibrium,
        )
        target_time = options.target_time
        requested_outputs = ["dynamic"] + (["equilibrium"] if options.sample_equilibrium else [])
        start_time = float(simulation.current_time)
        if options.output_times is not None:
            times = np.asarray(options.output_times, dtype=float)
            for time in times[times < start_time - time_roundoff(start_time)]:
                for key in requested_outputs:
                    dataset = output_series.datasets.get(key)
                    if dataset is None or not np.any(
                        np.abs(dataset.time.values - time) <= time_roundoff(time)
                    ):
                        raise ValueError(
                            f"Cannot add output at {time:g} s before the active checkpoint "
                            f"at {start_time:g} s; start from an earlier trajectory."
                        )
            options = replace(
                options, output_times=tuple(times[times >= start_time - time_roundoff(start_time)])
            )
        if target_time < start_time - time_roundoff(start_time) and all(
            key in output_series.datasets
            and float(output_series.datasets[key].time.values[-1])
            >= target_time - time_roundoff(target_time)
            for key in requested_outputs
        ):
            if not quiet:
                print(f"Saved output already reaches t = {target_time:.2f} s; nothing to evolve.")
            return

        pending = []
        pending_count = 0
        first = True

        def record_pending():
            """Transfer completed batches to storage."""
            if not pending:
                return
            times = np.concatenate([time for time, _ in pending])
            for key in requested_outputs:
                fields = pending[0][1][key]
                xp = get_array_module(*fields.values())
                rows = {
                    name: xp.moveaxis(
                        xp.concatenate([outputs[key][name] for _, outputs in pending], axis=-1),
                        -1,
                        0,
                    )
                    for name in fields
                }
                output_series.add_entries(key, rows, times)
            pending.clear()

        try:
            for times, outputs in self._time_evolution.iter_coefficients(options):
                pending.append((times, outputs))
                pending_count += times.size
                if first or pending_count >= samples_per_write or times[-1] == target_time:
                    record_pending()
                    simulation._save_output(*requested_outputs)
                    pending_count = 0
                    first = False
                    if not quiet:
                        print(f"Output at t = {times[-1]:.6g} / {target_time:.6g} s", flush=True)
        finally:
            # Preserve completed samples without hiding interruptions.
            record_pending()


__all__ = ["Simulation"]
