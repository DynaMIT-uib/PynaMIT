Input workflows
===============

Input preparation owns physical conversion and coefficient projection. Provider
adapters own external coordinates, units, file formats, and provenance. Neither
requires a running induction model. See :doc:`architecture` for object ownership.

Input preparation and projection
--------------------------------

Input projection is intentionally separated from ``Simulation`` in
``pynamit.simulation.input_projection``. The simulation schema declares each stream's
variables, field type, and coefficient space. ``_InputProjector`` owns sample
remapping and fitting, independently of the storage layout:

* gridded scalar and tangential projection;
* coefficient row and time-row validation;
* storage of projected input rows;
* mutual exclusivity between the alternative wind representations ``u``,
  ``Q_eff``, and ``E_neutral_wind``; and
* time-series coordination when deriving ``Q_eff`` from neutral wind.

Public setters such as ``set_boundary_jr``, ``set_resistance``,
``set_neutral_wind``, ``set_Q_eff``, and ``set_E_neutral_wind`` accept physical
samples and one ``SphericalGrid`` in the model coordinate frame. They make
physical conversions explicit and share the numerical projector. Constructing
a grid explicitly retains its shape and quadrature weights across calls::

    from kompe import SphericalGrid
    from pynamit import InputPreparation

    inputs = InputPreparation()
    grid = SphericalGrid(lat=latitude, lon=longitude)
    inputs.set_conductance(pedersen=SigmaP, hall=SigmaH, grid=grid)
    inputs.set_neutral_wind(u_theta, u_phi, grid=grid)

Use ``inputs.model_grid`` directly for values evaluated at model nodes.
Single samples default to time zero; multiple samples require explicit times.

``set_E_neutral_wind(E_r, E_theta, E_phi, grid=grid)`` requires all three
physical components. Radial E is stored in scalar coordinates including the
mean; the horizontal components use Helmholtz potentials. For direct
coefficient input, pass a dictionary with ``E_neutral_wind`` and
``E_neutral_wind_r``. Their shapes are available through
``input_series.get_field_space('E_neutral_wind', variable).shape``.
Evaluation returns the radial field as well as horizontal components;
``E_neutral_wind_mag`` remains the horizontal magnitude used for vector plots.
An input preparation does not have a running clock. For an interactive change
during evolution, use ``simulation.inputs.set_conductance(...,
time=simulation.current_time)``. This makes the physical activation time visible
and gives independent preparations and live simulations the same setter semantics.

Already-projected values use the separate
``set_coefficients(key, values, time=...)`` path, without coordinates or fitting
options. A single-variable stream takes an array. The ``conductance`` stream
takes a dictionary with ``log_conductance_magnitude`` and
``log_hall_to_pedersen_ratio`` arrays. Tangential coefficients have shape
``(2, N)`` (or ``(T, 2, N)`` for multiple times), ordered as scalar Helmholtz
potentials ``(curl-free, divergence-free)``, not physical theta/phi components.

The convenience constructors accept ``conductance_basis='SH'`` or ``'CS'``;
this defaults to ``horizontal_basis_kind``. Object-based construction accepts
the actual conductance basis on ``SimulationGeometry.from_bases``. Other streams keep their
schema-defined coefficient spaces; ``boundary_jr_remapping``,
``boundary_Br_remapping``, ``u_remapping``, ``Q_eff_remapping``, and
``E_neutral_wind_remapping`` select ``'direct'`` fitting at supplied points or
``'CS'`` remapping before fitting. Nodal coefficient bases use their own native
nodes, independently of ``model_grid``; other bases use the model grid as the
remapping target. Defaults follow the horizontal
model choice, except ``Q_eff_remapping`` inherits ``u_remapping``.
The version-4/5 settings retain historical ``*_projection_basis``
settings keys (``'SH'`` means direct fitting for non-conductance streams);
translation happens only at the settings serialization boundary. Existing
saved inputs and manifests remain readable without regeneration.

PynaMIT's input/storage boundary keeps time first. It normalizes flat or
mesh-shaped provider samples, then explicitly moves time to the last axis for
Kompe analysis and back to the first axis for storage. Kompe's transforms and
linear maps always keep scientific axes before batch axes. The coefficient
representation remains in the schema's ``input_field_spaces``.
The projector constructs the scalar or tangential remapping operator explicitly
and passes it to Kompe before fitting. It does not inspect SH/CS storage layouts.

Area weighting uses known integration weights, not a latitude-based guess.
Passing the model grid retains its cubed-sphere cell areas. A direct
area-weighted fit uses the supplied grid's ``area_weights`` or explicit
``sqrt_weights``; coordinates alone do not specify quadrature. For a grid uniform in
theta and phi these can be proportional to ``sqrt(sin(theta))``; for equal-area
samples they are constant. Statistical observation weights are a separate
choice. Remapping first uses the target grid's integration measure.

Prepared coefficients can be reused on another model grid when their actual
bases, physical frame, units, radii, and time origin remain compatible. Their
manifest fingerprints retain the original preparation grid and remapping choices
as provenance. A saved trajectory, in contrast, must restart on its original
model grid and weights.
MAGE projection and diagnostics share a reader that supplies the established
``sin(theta)`` measure for the regular TIEGCM latitude/longitude grid, checking
its uniform sampling at the file boundary. The magnetospheric grid retains
its stored solid angles. No MAGE forcing-file regeneration is needed, but
older PynaMIT electric-wind projections must be re-prepared to retain radial E.

``set_Q_eff_from_neutral_wind`` follows one coefficient-space route: it fits
the stored ``Q_eff`` so its full pointwise resistance-weighted E matches the
field from the projected wind, before electric-field projection. The model
grid's fitting weights apply to all three components.
``evaluate_Q_eff_from_neutral_wind`` is the separate
non-persisting diagnostic for callers that need the equivalent model-grid
field. That pointwise horizontal inversion remains singular at ``Br = 0``;
the coefficient fit does not introduce an inverse ``Br`` or an epsilon.

Prepared external inputs
------------------------

``pynamit.workflows.example``, ``pynamit.workflows.example_inputs``,
``pynamit.workflows.prepared_inputs``, and
``pynamit.workflows.mage`` contain reusable, script-independent orchestration
for standard simulations, prepared forcing, and MAGE/GAMERA projection. The prepared
input manifest and compatibility rules live below them in
``pynamit.simulation.input_manifest`` so the core simulation never imports a
convenience workflow. Scripts under
``scripts/simulation`` are workflow entry points: they own editable experiment
settings, paths, and directory naming while delegating reusable validation and
numerical work to package modules.

Empirical event conditions are owned by the caller. The preparation workflow
requires the event time, Kp, solar-wind and IMF values, dipole tilt, F10.7, and
Ap explicitly; PynaMIT does not define a physically privileged default event.
The regression tests keep their shared 12 May 2001 scenario under ``tests/``.

External empirical inputs use immutable value objects with separate geographic,
model-frame, library-interface, and output semantics. ``InputProviderSpec`` describes one
library adapter and independently declares its request contract, output
contract, fields, and vector basis. Hardy, AMPS, and HWM remain independently
configurable even though their current request contracts are equal.

PynaMIT's geographic grid is a geocentric spherical GEO grid at the ionospheric
radius. The external libraries describe their interfaces as geographic or
geodetic. PynaMIT deliberately applies a simple spherical-Earth approximation
at this boundary: numerical latitude and longitude are passed through
unchanged, and the same nominal 110-km altitude is supplied to the library.
The approximation is centralized in ``pynamit.geographic_approximation`` rather than being
repeated implicitly in each adapter.

``ExternalInputCoordinates`` owns the physical geocentric-GEO grid and the
model-frame view of the same ordered samples, then caches library-facing views
by coordinate-convention signature. In a GEO simulation the geographic and model grids
are the same object. A generic dipole simulation retains an additional
``centered_dipole`` model grid. Hardy, AMPS, and HWM reference one interned
``LIBRARY_GEOGRAPHIC_110KM`` contract for their shared physical sampling grid.

The PynaMIT adapter evaluates Lompe's Hardy and EUV primitives explicitly.
For a generic dipole simulation, Hardy receives the retained centered-dipole
model coordinates and magnetic local time uses the simulation's decimal-year
dipole epoch. For a GEO model frame, Hardy receives modified-Apex coordinates
derived at the full event time and MLT uses the event's decimal year. EUV
always receives the paired physical GEO positions. This avoids Lompe's
``hardy_EUV`` convenience path, which constructs its MLT dipole from the
integer event year. AMPS always starts from the physical GEO positions and
derives its QD/Apex coordinates independently. HWM is
evaluated at the same requested positions through
``pyhwm2014.hwm14_vectorized`` with the event's YYDDD date code and full UTC
time. Naive datetimes retain PynaMIT's historical UTC interpretation; aware
datetimes are normalized to UTC before any provider is called. Under the
spherical approximation, library east/north wind components map directly to
PynaMIT ``u_phi`` and ``-u_theta``. HWM therefore introduces no separate
regular grid, seam handling, or second spatial fit.

All adapters return values associated with the original geographic-grid
ordering.
Prepared-input construction stores those values at the corresponding
simulation model-grid nodes. Existing PynaMIT and Kompe caches consequently
reuse compatible projection operators according to mathematical signatures
rather than provider names.

Fallback files contain a shared registry of geographic and library-request grids.
Each ``ProviderSnapshot`` references both grid objects and its independent
provider specification. Coordinate identities hash the full coordinate
contract together with normalized ordered coordinate pairs. Equal contracts
and grids are structurally shared after loading, while different contracts
remain semantically distinct even when their numerical arrays happen to be
equal.

Empirical adapters return one snapshot for one physical event. They do not
accept simulation-relative times or manufacture a time history. The bundled
fallback file records its generating event and provider conditions alongside
the cached arrays, while the regression scenario that requests those values
lives under ``tests/``. Users provide genuine time-dependent samples or
coefficients directly through ``InputPreparation``; the test suite uses an
explicit coefficient history to exercise storage, interpolation, and
evolution.

MAGE remains on its native spherical coordinate path. Preparation aligns
GAMERA and ReMIX through Kaiju/Geopack, projection requires
``main_field_kind='kaiju_dipole'``, and reusable simulations reject projected packages
whose saved main-field kind differs. No ellipsoidal conversion is introduced
into the MAGE workflow or PynaMIT's spherical differential operators.

The MAGE workflow has three stages with different reuse boundaries.
``mage_prepare.py`` owns optional Kaiju, NetCDF, and HDF5 access, signed GAMERA
dipole-axis interpretation, time-dependent external-coordinate conversion, and
the stepwise external-data ETL loop. TIEGCM scalars and conductivity-weighted
winds remain on the native geographic grid; only the conventional
east/north-to-spherical component conversion is required. REMIX FAC and GAMERA
fields originate on timestamped SM grids, so preparation maps each history
onto fixed GEO target grids. The boundary target is the first GAMERA shell
mapped into GEO and then held fixed. GAMERA boundary positions use the same
volume-barycentric trilinear-cell quadrature as Kaiju, matching the
cell-centered magnetic data before radial projection and remapping. Boundary
fitting uses the corresponding spherical cell solid angles computed from the
true vertices, rather than treating the nonuniform GAMERA mesh as regular
latitude--longitude sampling. The output is a minimal, versioned forcing
contract independent of PynaMIT spectral resolution.
The saved main-field strength converts ``MagM0`` between GAMERA's length-scale
reference radius and PynaMIT's dipole reference radius, preserving the same
physical field. ``delta_Br`` subtracts GAMERA's split numerical ``B0`` rather
than its separately evaluated analytic dipole, so finite-volume background
representation error is not reinterpreted as an external perturbation.
Preparation validates GAMERA/TIEGCM time correspondence and atomically
publishes the HDF5 file only after every source step succeeds. The contract
converts ReMIX's parallel-positive FAC explicitly to upward-positive FAC using
Kaiju's northern and southern grid orientations, then converts it to PynaMIT's
outward radial current with ``jr = FAC_upward * abs(unit_br)``. It records both
the SM source and GEO model frames rather than exposing either as a projection
knob.

Native plasma boundary histories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To retain the plasma data needed for an explicit wave-boundary calculation,
give preparation the original GAMERA execution log::

   from pathlib import Path
   from pynamit.workflows.mage import (
       ForcingSettings, prepare_forcing, read_plasma_boundary,
   )

   source = Path.home() / "Gamera_Dong"
   prepare_forcing(ForcingSettings(
       gamera_directory=source,
       gamera_log=source / "volt-019.out",
       output_path=Path("forcing.h5"),
   ))
   plasma = read_plasma_boundary("forcing.h5", index=0)

The ordinary projected sheet inputs are unchanged. The additional
``plasma_boundary`` HDF5 group retains total ``B``, computational split ``B0``,
plasma ``velocity``, ``mass_density``, positions and cell solid angles on
``inner_index`` and the next outer shell. Vector arrays have axes
``(xyz, shell, j, k)`` in native SM coordinates, in SI units; time-dependent
datasets prepend a time axis. These samples are not remapped onto the GEO
sheet-forcing grid. Only the selected radial slices are read from the MPI
files, and one-frame HDF5 chunks allow streaming without repeatedly
compressing future samples. The retained first shell is also reused for
``delta_Br`` preparation.

Unlike the sheet-forcing schedule, the plasma history includes the initial
GAMERA frame. ``source_step``, ``source_mjd`` and ``source_time_seconds``
preserve the saved identifiers, UTC clock and original model clock;
``time`` in the returned snapshot is a convenient UTC
``datetime``. Do not identify a plasma array index with a sheet-forcing index.
The 2011-10-24 archive has approximately ten-second output intervals, not the
MHD solver's much smaller internal timestep. Interpolation does not restore
unsaved wave frequencies.

The log supplies the actual density normalization, Boris speed and
corotation/ionospheric-velocity-push settings; these are not inferred from
modern package defaults. For this run the Boris limiting speed is 1000 km/s.
The fields are cell averages outside the physical inner mesh face: its first
two cell-center shells are approximately 1.580 and 1.738 GAMERA Earth radii,
not the 1.5-radius vertex boundary.
Positions and solid angles describe sampling geometry, not boundary-face
normals. A wave calculation must choose its physical boundary surface and
outward normal explicitly; using position divided by radius assumes a
spherical boundary.

``GameraBoundaryReader`` in ``pynamit.workflows.mage.gamera`` also exposes
these selected shells directly, with arbitrary global radial cell indices.
Its number density is in m^-3; conversion to mass density belongs to the
log-normalized preparation step. It requires ghost-free, EARTH-normalized
MPI history files. It does not read the VOLT potential-derived velocity as
an independent MHD measurement.

**This is an input capability, not a new simulation evolution mode.** The
ordinary ``mage_project.py``/``mage_run.py`` path still uses the existing
electrodynamic closure. Total B, computational B0, a chosen stationary wave
reference field, and the model's current-free main field have different
roles. Neither a wave/background split nor subtraction of corotation is
performed implicitly. The assembled experimental ``DipoleGap`` now includes
magnetic reconstruction and compatible changing-normal-field evolution;
its native-data projection, frame convention and expanded restart state
are not yet part of this workflow. See :doc:`boundary_response`.

In the local field-aligned shear-wave approximation, one-way coupling
holds the reference's incoming characteristic fixed, rather than
independently prescribing a second FAC:

.. math::

   C_{\mathrm{in}}(E,b)=C_{\mathrm{in}}(E_{\mathrm{MAGE}},b_{\mathrm{MAGE}}),
   \qquad C_{\mathrm{in}}(\delta E,\delta b)=0.

``electrodynamics.alfven.alfven_boundary_operators`` constructs this local
electric/magnetic map once for supplied reference plasma coefficients.
It is not the full shear/fast response of an oblique exterior. The
uniform half-space response in :doc:`boundary_response` provides an exact
linear benchmark for that distinction, not a curved MAGE boundary.
At native samples, :math:`E_{\mathrm{MAGE}}=-v_{\mathrm{MAGE}}\times
B_{\mathrm{MAGE}}` is an ideal-MHD estimate from cell averages, not the
original edge electric field. Specify the magnetic reference being
subtracted from total B and the physical boundary normal explicitly. The
first cell's velocity is also affected by the original ionospheric velocity
push; merely using its array as independent incident velocity is incorrect.
The reference trajectory stays prescribed. Its ionospheric contribution
must be replaced or subtracted consistently before superposing a response.
See the one-way reference and radial model in :doc:`numerical_model`;
neither changes the current MAGE simulation path automatically.

Before using cell-derived E as boundary data, run the read-only diagnostic:

.. code-block:: bash

   python scripts/tools/check_gamera_faraday.py /path/to/gamera --radial-index 0

It compares the saved radial-B time differences with the surface curl of
``-velocity x B`` in the native SM sampling frame, at several SH resolutions.
It reports the shell's radius spread and uses its area-weighted mean radius
for the spherical comparison. Use ``--steps`` for explicit saved step IDs.
The electric field's endpoint samples are averaged over each actual source interval;
no nominal simulation cadence is substituted.

On the local ``Gamera_Dong`` history, steps 1098--1100 give substantial
disagreement, not one removed by raising SH degree. At degree 12 the first
cell shell gives about 0.0016--0.0017 nT/s RMS from the saved B changes but
about 0.714 nT/s from the cell-derived electric field. The next shell also
disagrees. These are **derived-data compatibility residuals**, not estimates
of GAMERA's discrete induction error: cell-averaged ``-v x B`` is not its
edge electromotive force, the shell is only approximately spherical, and
the first cell is subject to the logged ionospheric velocity push.

The actual inner boundary is at **1.5 native Earth radii**, not the first
cell centre near 1.58 radii. In the available Kaiju source, ``Ion2MHD``
forms edge E from mapped potential differences (including corotation),
and ``IonEFix`` applies its tangential components to the inner faces.
Their edge-voltage circulation cancels: a discrete curl of a discrete
gradient is zero. The cell velocity is nudged separately and has its
radial drift removed; ``-v x B`` need not recover those boundary voltages.

For the local run, the separate ``msphere.volt.h5`` **does contain**
mapped coupling ``Ex/Ey/Ez`` and ``psi``. These are cell reconstructions,
not the native edge voltages; the coupling E is not the full MHD electric
field on every edge of the first active cell. Newer Kaiju puts the coupling
diagnostics in ``.gamCpl.h5``. Select this file explicitly and supply the
original normalization log:

.. code-block:: bash

   python scripts/tools/check_gamera_faraday.py /path/to/gamera \
       --coupling-file /path/to/gamera/msphere.volt.h5 \
       --run-log /path/to/gamera/volt-019.out \
       --restarts 36 37 38

The diagnostic matches coupling and GAMERA **cell vertices, source times,
and MJD**, without choosing a nearest snapshot or an assumed shell index.
It uses the recorded B and velocity normalization to convert coupling E
from CODE units. At degree 12, this E gives about 0.0066 nT/s RMS curl on
the first cell shell, rather than 0.714 nT/s for ``-v x B``. The remaining
0.0060--0.0062 nT/s mismatch is still a reconstructed-cell diagnostic,
not an edge-based Faraday residual.

The independent restart check uses ``magFlux`` and ``omagFlux`` on the
**same inner faces**, divided by their actual internal ``t-ot`` intervals
(0.031--0.033 s), not the ten-second history cadence. Across restarts
36--38 the area-weighted face-normal change is only
2.6--3.5e-15 nT/s RMS; the perturbation normal field itself is about
4e-11 nT RMS. These are numerically zero, consistent with the
potential-driven, fixed-normal-flux reference boundary. Reported field
rates divide flux by the chord-face vector areas reconstructed from the
saved grid; they are not radial components of cell-centred B.

This does **not** measure the full discrete induction residual: the saved
restart files do not contain the time-integrated edge voltages, and the
saved run's Kaiju revision ``d8a523d9`` is not available in the inspected
local checkout. The source explanation and the measured flux invariance
agree, but the source has not been matched to that exact executable.

Do not adjust E to reproduce the cell-derived radial-B history on the
basis of the earlier mismatch. First choose the physical coupling surface
and use its appropriate magnetic and electric data. The prescribed MAGE
reference has essentially fixed inner-face normal flux; this does not by
itself prescribe zero normal-field change for a superposed PynaMIT
response. That response still requires a compatible exterior magnetic
condition as well as its outgoing Alfvén condition.

Controlled dipole-gap boundary histories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The current/voltage workflow below uses a prescribed outer normal field.
The separate dynamic-normal, full E--B impedance experiment and its
unresolved convergence checks are documented under
:ref:`full-impedance-acceptance`. Both use ``evolve_gap_history`` with an
explicitly assembled forcing history; neither changes the ordinary MAGE
simulation default.

``workflows.mage.remix.read_remix_boundary`` reads saved ReMIX convection
potential and FAC, maps them along centered-dipole lines to a declared
sphere, and returns volts and outward A/m². It preserves the saved step IDs,
seconds and MJD. The potential excludes Kaiju's added corotation potential;
it is not obtained by taking ``-v x B`` from cell centres. The current map
retains both ``j_parallel/B`` conservation and the radial projection at the
new sphere. Missing mapped samples raise an error.

``workflows.mage.gap.project_gap_reference`` fits the scalar voltage in
the gap's finite-energy voltage space and integrates current against the
same basis. It returns the incoming voltage ``chi = phi - solve(Y_A, J)``,
as well as the voltage/current remainders, voltage gauge and net source
current. Only chi drives the gap; potential and FAC are not two independent
boundary conditions. There is no damping or SVD cutoff in this projection.
Pass ``grid=input_grid`` to integrate the source data independently of
``gap.grid``. A small magnetic space does not justify undersampling native
FAC before projecting it; that would alias unresolved input into retained
modes. The default remains ``gap.grid`` for inputs already resolved there.

For a ``DipoleGap`` with ``outer_normal="prescribed"``, source quadrature
``input_grid``, fixed scalar boundary load and sheet resistance, the
current-input workflow is (it requires
complete current coverage on the input grid):

.. code-block:: python

   from pynamit.workflows.mage.remix import read_remix_boundary
   from pynamit.workflows.mage.gap import project_gap_reference, evolve_gap_history
   from kompe.math import get_array_module

   samples = read_remix_boundary(
       remix_file, steps, input_grid.theta, input_grid.phi,
       ionosphere_radius=gap.inner_radius, boundary_radius=gap.outer_radius,
   )
   reference = project_gap_reference(
       gap, boundary, samples["potential"], samples["radial_current"],
       grid=input_grid,
   )
   operators = gap.evolution_operators(sheet_resistance, boundary)
   chi = reference["incoming_voltage"]
   xp = get_array_module(chi)
   # Explicit initial choice: this reduced model's first equilibrium,
   # NOT a reconstruction of MAGE's interior magnetic state.
   initial = xp.linalg.solve(
       operators["state"].to_matrix(), -operators["incoming"](chi[:, 0]),
   )
   states = evolve_gap_history(
       operators["state"], samples["time_seconds"],
       operators["incoming"](chi), initial, sample_times,
   )

This narrow experiment has zero wind and a **fixed zero outer perturbation
normal field**. It neglects corotation/flow advection in the stationary load.
The incoming voltage is held from each exact input timestamp to the next;
changing output times does not move input events. The final input bounds
the history; no extrapolation is performed. These are experimental tools,
not a new MAGE ``Simulation`` mode or a general transparent MHD boundary.

The history integrator itself is independent of the scalar load: supply
the prepared state operator and an assembled forcing array with shape
``state_operator.input_shape + (number_of_input_times,)``. A full E–B
boundary response can therefore use the same input-knot timing without
converting its forcing to an incoming scalar voltage.

An equilibrium initial state also requires resolved boundary traces, not
merely a positive magnetic-energy matrix. In a small test with two patches
per flux region and two longitude sectors, degree 4 retained two magnetic
modes invisible at both boundaries; degree 6 resolved them. A singular
steady-state equation must not be repaired with an implicit pseudoinverse.
Choose sufficient spatial resolution and an explicit initial state or
prior driving history. A positive energy metric alone does not certify
spatial convergence.

The local history has an important coverage limitation at its true
1.5-Earth-radius boundary. For the recorded ionospheric radius 6.5e6 m, the
boundary equator maps to 34.4862 degrees magnetic latitude, but the saved
ReMIX field nodes stop at 35.2643 degrees. This leaves a belt approximately
14 percent of the boundary's area without observed FAC. A coarse
quadrature may miss this belt; successful sampling on that grid does not
establish complete physical coverage. Moving the boundary to the first
cell centre would change the model, not recover the missing data.

The inspected Kaiju potential mapping uses zero outside its source grid.
That does not supply an observed zero FAC there. A native full-sphere
benchmark therefore needs additional information or a declared
reconstruction and its sensitivity study. The following experiment uses
GAMERA's magnetic data, not an assumed FAC continuation.

Magnetic boundary reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/check_mage_gap.py`` now uses the native magnetic field to
supply the shear-current moments over the whole inner boundary. It no
longer extrapolates ReMIX FAC across the missing belt. At the same physical
sphere, it combines ReMIX potential with weak Ampere moments:

.. math::

   J_k=\frac{1}{\mu_0}\int_{S_M}
       \nabla_S Y_k\cdot(\widehat{\mathbf r}\times\mathbf b)\,dS,
   \qquad
   \chi=\Phi-Y_A^{-1}J.

The potential and current are dual coordinates of the same voltage space.
Only the incoming characteristic chi is prescribed. The magnetic state
determines the outgoing contribution, so voltage and current are not two
independent boundary conditions. The scalar load does not use the magnetic
normal or surface-gradient parts; the omitted magnetic field is reported
explicitly. Zero net current is the closed-surface curl identity, not a
subtracted mean or an invented return current.

GAMERA saves volume-cell B, not a tangential trace on the inner face.
``GameraBoundaryReader.reconstruct_inner_magnetic_field`` subtracts the
saved volume-averaged background dipole first, then extrapolates the
Cartesian perturbation along each logical radial cell line. Constant,
linear and quadratic reconstructions use one, two and three cell layers.
The grid is curvilinear and the data are volume averages: their differences
are an **input sensitivity**, not evidence of converged face observations.
The native face vertices supply the target radius, directions and
solid-angle weights. No native file is changed.

Potential-only ReMIX mapping uses its native zero extension outside source
coverage. It need not read FAC at all. Current-based projection remains
available for complete current observations, and the current reader still
rejects missing coverage. These are distinct contracts.

This is a controlled native-driven experiment, not the complete native
ionospheric model:

* The background is a fixed centered dipole; the gap is linear, ideal and
  inertia-free. Outer perturbation Br is fixed at zero for both runs,
  including their correction. The reference constraint agrees with the
  inspected native inner-face flux; the **correction constraint is an
  additional model assumption**, not something those native data imply.
  This is the prescribed-normal experiment, not the unrestricted
  superposition target in :ref:`gap-boundary-contract`.
* The stationary shear load uses the first cell's area-mean mass density
  at the first snapshot and the logged Boris correction. That density is
  a near-boundary estimate, not a face measurement. Corotation and flow
  advection are excluded from this linearization.
  No gap inertia profile establishes a transit time here; the sudden
  conductance step tests the numerics, not physical quasistatic validity.
* Sheet conductances are uniform, SigmaP=5 S and SigmaH=3 S, with zero wind.
  Both increase by 25 percent in the response. This isolates gap/boundary
  behavior before introducing native conductance and wind variations.
* Each reference starts at its own reduced equilibrium. It is not a
  reconstruction of the native MAGE interior.
* The separating current sheet is retained as independent magnetic Fourier
  amplitudes. It has self/cross magnetic energy and participates in sheet
  and boundary work. Reported finite volume jr excludes this distributional
  current; ``junction_B`` records its amplitudes separately.

Operators are prepared before integration. Every saved native timestamp is
an input event, irrespective of requested output spacing. The incoming
drive is held until the next native sample. The final sample bounds the
history; it does not retroactively drive the preceding interval.

For input-reconstruction sensitivity at fixed model resolution:

.. code-block:: bash

   python -m scripts.tools.check_mage_gap /path/to/gamera \
       --run-log /path/to/gamera/volt-019.out \
       --ionosphere-radius 6500000 --steps 1098 1099 1100 \
       --cases radial48 --radial-orders 0 1 2 \
       --output /tmp/mage_gap_input.json

For the entire saved history:

.. code-block:: bash

   python -m scripts.tools.check_mage_gap /path/to/gamera \
       --run-log /path/to/gamera/volt-019.out \
       --ionosphere-radius 6500000 --all-steps \
       --samples-per-interval 1 --cases flux8_sh94 flux16_sh94 \
       --radial-orders 1 --check-ribbons \
       --output /tmp/mage_gap_history.json

JSON records assumptions, parameters, projection losses, energy and
time-integration checks, current reconstruction, ribbon endpoint errors
and refinement differences. NPZ retains reference, response and correction
histories on one comparison grid. A failed later case leaves completed-case
diagnostics with ``completed=false``; complete runs also save the histories.
Incoming voltage and reference current moments use ``input_time_seconds``;
the response state/rate, boundary voltage and current moments use
``time_seconds``. These retained boundary variables allow the closure to be
inspected directly instead of inferred from plots. ``--ribbon-order``
refines the independent field-line quadrature used by ``--check-ribbons``.

.. _gap-spatial-convergence:

Controlled spatial refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default voltage/load space is fixed at degree 6, order 3, independently
of magnetic degree. This keeps both input projection and the outgoing
load fixed while refining the magnetic/current state. It is a useful
control, **not convergence of the native input or the boundary load**.
``--voltage-degree`` and ``--voltage-order`` change that separate
approximation. Degree alone is not a longitude refinement.

Here longitude is azimuth about the aligned dipole axis: in this native
SM benchmark it is **magnetic longitude**, not geographic longitude.
The magnetic representation already uses global spherical harmonics.
The extra flux/longitude patches represent the invariant current amplitude
``alpha=j_parallel/|B0|``, with one amplitude on each connected segment.
Closed segments share it between ionospheres; the two cap segments do not.
These are not independent longitude simulations: their magnetic fields,
energies and evolution are coupled globally.

The longitude partition has 2M+1 sectors for magnetic order M. An even 2M
partition would lose one phase of the highest Fourier mode. The default
seven sectors therefore retain both m=3 phases. Cap/closed flux partitions
are nested on doubling. ``--flux-spacing colatitude`` allocates them in
footpoint colatitude instead of flux label without moving the physical
separator; the actual edges are recorded.

At fixed retained longitude orders, these uniform sectors could instead
be expressed by their real Fourier coefficients. The analytic sector
integrals already use those Fourier factors. A change of coordinates alone
does not improve the resolved field or cure current-space convergence.
A genuinely smoother current representation must also preserve independent
cap currents, conjugate continuity and the separating current sheet.
No assumption of a globally invariant IGRF longitude is used in the
separate :ref:`igrf-inductive-mapping` check.

For the local first-three-frame history (19.5579 seconds), linear magnetic
trace and fixed degree-6/order-3 load, final relative RMS differences in the
**conductance-change correction** were:

.. list-table:: Independent spatial controls
   :header-rows: 1

   * - Refinement
     - Radial B
     - Sheet current
     - Finite volume jr
   * - 24 to 48 shells; degree 62, eight/four cap/closed bins
     - 0.0943%
     - 0.102%
     - 0.280%
   * - Degree 62 to 94; 48 shells, eight/four bins
     - 1.25%
     - 1.24%
     - 11.4%
   * - Eight/four to sixteen/eight bins; degree 94, 48 shells
     - 20.8%
     - 21.4%
     - 87.9%

These errors are normalized to the finer correction, not to the much
larger native/reference field. They show that the current space remains
unconverged. Radial refinement alone is not a remedy. Numerical conditioning
is reported; no mode is removed, damped or regularized to pass the study.

The independent ribbon check uses both components of the full magnetic
rate, including its potential contribution. Sheet Ohm's law supplies one
endpoint; the upper algebraic voltage or conjugate sheet supplies the
other. At four fixed off-grid probes, the degree-94, sixteen/eight-bin run
gave endpoint-E discrepancies of 0.686% on the caps and 0.338% on closed
lines. These are local probes, not global error bounds. The diagnostic
also measures reconstructed current and its perpendicular component on
three interior spheres, independently of energy balance.
Doubling ribbon quadrature from 48 to 96 changes those endpoint error
fractions by less than 7e-8; it does not remove the spatial discrepancy.
At the same resolution, replacing the linear cell-to-face magnetic trace
by constant or quadratic extrapolation changes the final radial-B
correction by 1.09% or 2.14%, respectively. The corresponding sheet-current
changes are 1.20% and 1.99%. These are reconstruction sensitivities, not
confidence intervals for unknown face data.

The native input/load resolution also matters. At fixed degree-94 magnetic
space and sixteen/eight current bins, raising voltage degree 6 to 14
reduces the potential fit residual from about 67% to 19% over these three
frames. It changes the radial-B and sheet-current corrections by about
86% and 85%, normalized to the degree-14 result. This changes both the
projected incoming drive and the outgoing load; it is **not** an isolated
test of either one. With degree 14 the cap/closed endpoint discrepancies
are 0.712% and 4.63%. A coarse input/load fit must not be promoted to a
native-event prediction merely because a fixed-driver spatial test passes.

The full 361-frame history spans 3599.5463 seconds and runs with its original
timestamps. Repeating it at degree 94 with eight/four and sixteen/eight
current bins gives energy errors below 1.2e-14, exponential/adaptive
differences below 1.2e-13, and output-refinement differences below 2e-15.
The finest run's final endpoint discrepancies are 1.10% on cap lines and
3.71% on closed lines. Yet bin doubling changes the final radial-B and
sheet-current corrections by 22.9% and 24.1%, and finite volume jr by
93.1%. Over the hour, the radial-B correction difference ranges from
6.9% to 50.4%. The successful algebraic/time checks therefore do not
establish spatial convergence or the full local physics.
The degree-6 input potential fit omits 30.5--93.3% RMS over that hour,
depending on time. This explicit projection loss is separate from internal
spatial error; the magnetic remainder also contains physically inactive
normal/gradient parts, so it is not solely unresolved shear.

These results apply to the earlier MAGE pilot. For the separate
common-current calculation see :doc:`gamera_interface`. For the
pilot, current-space, load/input and local
Faraday convergence, native ionospheric loads, and the inertia-free
timescale regime must still be established. No additional magnetospheric
states, artificial sheet width, singularity shift or hidden smoothing has
been introduced to disguise those limitations.
In particular, the native data do not supply a density profile throughout
the gap. The instantaneous conductance change deliberately excites fast
transients for numerical testing; agreement between integrators does not
prove that those transients lie within the inertia-free physical regime.

.. _gap-current-basis-convergence:

Connected-current and independent load refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--current-degree P`` replaces finite current patches with
``DipoleCurrentBasis``: regionwise Legendre polynomials and both real
Fourier phases, with independent caps and conjugate closed-line continuity.
The magnetic field still uses global SH. Longitude is the same dipole/SM
azimuth as above; there is no independent longitude simulation and no
assumption of a conserved longitude in general IGRF geometry.
The cap coordinate resolves regular upper normal current, including the
possible integrable grazing behavior of alpha. See
:ref:`dipole-current-basis` for its definition and limitations. Patch counts
and ``--flux-spacing`` have no effect with this option.

``--load-degrees`` refines the outgoing voltage space in one magnetic case.
The first degree defines the incoming MAGE projection, which is then
embedded exactly in each larger space. No input refitting is allowed during
this comparison. It is therefore a test of the outgoing approximation,
unlike changing both the input and load with ``--voltage-degree``.
In the saved histories, ``input/incoming_voltage`` is expressed in the
current case's load space, as is ``response/voltage``. Source
``input/voltage`` and ``input/current_moments`` retain the first projection
space, recorded by ``input_voltage_degree`` and ``input_voltage_order``.
They need not have the same coefficient count when the load is refined.

.. code-block:: bash

   python -m scripts.tools.check_mage_gap /path/to/gamera \
       --run-log /path/to/gamera/volt-019.out \
       --ionosphere-radius 6500000 --current-degree 6 \
       --cases flux8_sh94 --load-degrees 6 14 30 \
       --radial-orders 1 --check-ribbons \
       --output /tmp/mage_gap_current_basis.json

The ``flux8_sh94`` preset supplies magnetic degree 94, 48 radial shells
and quadrature order 64; its patch counts are unused in this experiment.
Magnetic/Fourier order is 3. These runs retain the same first-three-frame,
19.5579-second input and the same sheet/load assumptions as the preceding
study. They are **not a rerun or certification of the full native hour**.

The following recorded runs used the earlier linear inverse-radius
interpolation. The separately refined reconstruction below uses the current
local cubic interpolant; neither introduces damping or changes the equations.
The table gives final relative RMS changes of the conductance-change correction.

.. list-table:: Connected-current refinement, fixed incoming projection
   :header-rows: 1

   * - Change
     - Radial B
     - Sheet current
   * - P=4: magnetic 62/24 shells to 94/48 shells, load 6
     - 4.19%
     - 4.38%
   * - Current degree 4 to 6, magnetic 94, 48 shells, load 6
     - 4.28%
     - 4.39%
   * - Load degree 6 to 14, current degree 6
     - 8.64%
     - 8.85%
   * - Load degree 14 to 30, current degree 6
     - 2.99%
     - 3.05%
   * - Current degree 6 to 8, magnetic 94, 48 shells, load 30
     - 0.598%
     - 0.635%
   * - Load degree 14 to 30, current degree 8
     - 3.47%
     - 3.55%

The new current space improves the tested load sensitivity, but does not
establish coupled spatial convergence. For current degree 6, endpoint-E
errors on the fixed cap probes are 0.716%, 1.80% and 7.68% at load degrees
6, 14 and 30; closed-line errors are 2.50%, 0.813% and 0.671%. Small changes
in an output field do not imply pointwise satisfaction of every equation.
The analytic current modes preserve field alignment, but their finite
SH/radial magnetic reconstruction does not preserve it exactly. At load
30 the reconstructed correction has 4.4--8.9% perpendicular current at
the diagnostic's three interior sets of probes. These are sampled local
errors, not volume norms. No damping or truncation tolerance is introduced
to conceal them.

At current degree 8 and load degree 30, the cap/closed endpoint errors are
2.44% and 3.02%. The reconstructed correction has 4.3--7.6% perpendicular
current on the three probe sets. Increasing current degree alone is not
uniformly beneficial: with the coarser degree-6 load, current degree 6 to 8
still changes radial B by 3.34%, and the closed endpoint error rises from
2.50% to 7.94%. This is why all three spaces require controlled refinement.
For the degree-8 current / degree-30 load state, doubling source projection
quadrature from 64 to 128 changes the projected current by at most 3.1e-13
in relative coefficient norm. Individual radial projection operators
change by at most 1.2e-12; horizontal operators by 5.9e-14. This rules out
that particular quadrature as the explanation, not the finite SH/radial
magnetic reconstruction or boundary approximation.

For comparison, a separate bounded-alpha flux-polynomial experiment with
the same degree-8 current dimension, magnetic resolution and fixed incoming
drive changed radial B by 15.2% on refining the load from 14 to 30. Its cap
endpoint error at load 30 was 30.1%. The boundary-adapted current basis is
therefore useful in this controlled case, but these comparisons are not
error estimates against an exact native-driven solution.

All three P=6 load cases balance energy to below 3e-15 relative error;
exponential/adaptive histories agree within 1e-12 and output refinement
within 3e-15. These algebraic checks pass despite the remaining spatial
errors. The corresponding P=8 checks give energy errors below 3.2e-15,
integrator differences below 9e-13 and output differences below 1.6e-14.
Current-space and magnetic reconstruction must be refined together
before enabling production curved evolution. Increasing Fourier resolution
alone or adding exterior fluid variables is not justified by these tests.

Independent magnetic-reconstruction refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--current-field-degrees`` changes the auxiliary SH reconstruction of
volume-current fields without enlarging the normal-field state, current
space or outgoing load. This separates magnetic-reconstruction error from
the physics admitted by an enlarged state space. Combining this option with
``--load-degrees`` changes one control at a time in the reported comparisons;
all cases retain the first incoming projection exactly.

.. code-block:: bash

   python -m scripts.tools.check_mage_gap /path/to/gamera \
       --run-log /path/to/gamera/volt-019.out \
       --ionosphere-radius 6500000 --current-degree 8 \
       --cases flux8_sh94 --load-degrees 6 30 \
       --current-field-degrees 94 190 --radial-orders 1 --check-ribbons \
       --output /tmp/mage_gap_magnetic_refinement.json

For the same three native frames and fixed degree-6 incoming drive, the
normal-field degree remains 94, current degree 8, Fourier order 3 and
radial shell count 48. Every case has **847 state coordinates**. The load-30
results distinguish angular refinement from the subsequent radial
interpolation improvement:

.. list-table:: Independent endpoint and local-current checks
   :header-rows: 1

   * - Auxiliary degree / radial interpolation
     - Cap endpoint E mismatch
     - Closed endpoint E mismatch
     - Perpendicular correction current, three probe sets
   * - 94 / former linear
     - 2.444%
     - 3.016%
     - 4.27--7.59%
   * - 190 / former linear
     - 2.454%
     - 0.421%
     - 7.71--26.26%
   * - 190 / local cubic
     - 2.454%
     - 0.423%
     - 6.68--18.14%

The command above uses the current cubic interpolation; the linear rows
are recorded controls, not a hidden interpolation option. At degree 190
and load 30, changing interpolation alters the final radial-B and K
corrections by only 0.0135% and 0.0291%, respectively. The curl is more
sensitive than the field. The cubic run balances energy to 5.9e-15,
but its nonzero local-current defect must not be inferred away from that
algebraic balance. The full correction-current mismatch against the
prescribed alpha*B0 is 49.5%, 49.5% and 95.1% on these same probe sets;
direction error alone understates the reconstruction problem.
Load 6 to 30 still changes the final corrections by
7.01% and 7.45%; the load approximation is not certified either.

A separate frozen-state diagnostic isolates radial error: it retains the
same current coordinates from the degree-190 linear run while refining
only their magnetic reconstruction. At degree 190, increasing the cubic
radial resolution from 48 to 192 to 384 cells changes the largest
perpendicular-current probe fraction from 18.2% to 9.38% to 9.39%.
The remaining angular error is therefore not repaired by more radial
cells alone. At degree 382 and 384 cells the three fractions are 0.58%,
1.06% and 7.49%; the full current mismatch is still substantial and
nonmonotone. These fixed off-interface probes are **not a volume norm**,
and this frozen-state check is not another coupled MAGE evolution run.

The continuum weak identity requires zero perpendicular test current.
The finite SH approximation does not have that property exactly: its
boundary-only evolution omits
:math:`-\int E\cdot(\nabla\times v/\mu_0-\alpha_vB_0)\,dV`.
The implementation must remain experimental until the defect is shown
to disappear in the relevant weak pairing and both boundary laws converge,
or a magnetic reconstruction preserving field alignment is supplied.
Neither damping the state nor adding magnetospheric fluid variables
would establish this missing consistency result.

Independent weak-Faraday checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--check-weak`` now tests the actual response and its superposed
correction at every output time, using exact magnetic test fields. It
does not use the assembled energy equation as its expected answer.
The global Fourier/flux-polynomial tests and the independent
axisymmetric cap and closed-region tests are described in
:doc:`boundary_response`. The test polynomial degree is controlled by
``--weak-test-degree``; ``--weak-radial-order`` refines diagnostic
quadrature without changing the model or its solution.

For the same three frames, degree-8 current space, degree-94 normal
field, degree-190 current-field reconstruction, load degree 30 and
fixed degree-6 incoming drive, the final **response** gives:

.. list-table:: Enlarging the independent test spaces, not the model
   :header-rows: 1

   * - Test polynomial degree
     - Global weak residual
     - Northern-cap weak residual
     - Southern-cap weak residual
   * - 4
     - 0.0000699%
     - 1.949%
     - 0.644%
   * - 6
     - 0.00674%
     - 4.533%
     - 1.506%
   * - 8
     - 0.0647%
     - 5.796%
     - 1.943%

Each percentage uses the magnetic-energy dual norm of the residual,
divided by the sum of volume and both boundary-work norms in that test
space. They are not pointwise errors, nor percentages of the assembled
energy balance. Increasing diagnostic radial order from 4 to 12 changes
the listed normalized residuals by less than 1e-10 in absolute value.
Thus the cap discrepancy is not explained by diagnostic quadrature.

The small global residual alone would have been misleading. In the
degree-6 tests, refining auxiliary magnetic degree 94 to 190 at load 30
reduces the global residual from 0.0172% to 0.00674%, while the northern
cap residual remains about 4.52--4.53%. At load 6 the latter is smaller
(1.39% at auxiliary degree 190), but that coarser outgoing load describes
a different, less-resolved solution. Reducing its reported residual is
not grounds to select that load or suppress its higher modes.

The subsequent evolution refinement increases the **current** polynomial
degree, keeping the normal-field degree 94, auxiliary degree 190,
48 radial cells, load degree 30 and the incoming voltage fixed. The
incoming coefficient arrays are identical across these three runs.
Using the same degree-6 independent tests and diagnostic radial order 12:

.. code-block:: bash

   python -m scripts.tools.check_mage_gap /path/to/gamera \
       --run-log /path/to/gamera/volt-019.out \
       --ionosphere-radius 6500000 --current-degree 16 \
       --cases flux8_sh94 --load-degrees 6 30 \
       --current-field-degrees 190 --radial-orders 1 \
       --check-weak --weak-test-degree 6 --weak-radial-order 12 \
       --check-ribbons --output /tmp/mage_gap_current16.json

Repeat with current degrees 8 and 12 and distinct output names. The
existing ``flux8_sh94`` case name selects the same normal-field and
quadrature settings; ``--current-degree`` replaces its patch partition.

.. list-table:: Current-space refinement, final response
   :header-rows: 1

   * - Current degree / state coordinates
     - Northern-cap weak residual
     - Southern-cap weak residual
     - Closed-region weak residual
   * - 8 / 847
     - 4.533%
     - 1.506%
     - 0.0843%
   * - 12 / 931
     - 0.0291%
     - 0.00936%
     - 0.0449%
   * - 16 / 1015
     - 0.0000885%
     - 0.0000370%
     - 0.0216%

The closed region must be reported separately: its smaller signal can
otherwise be hidden in a combined norm dominated by cap work. Its
quadrature is also more demanding than the cap integral; radial orders
4 to 12 change its normalized residual by up to 2.6e-7 in these cases.
That numerical integration check is distinct from current-space refinement.
Enlarging the independent test degree to 8 at current degree 16 gives
0.00810%, 0.00203% and 0.222% for north, south and closed, respectively.
The excellent degree-6 cap numbers must not be read as a complete norm.

All percentages above use the **sum of the term norms** as denominator
(``balance_relative_residual`` in new diagnostic reports). A second scale
matters when the sheet and upper powers nearly cancel. Re-evaluating the
saved degree-16/load-30 final response with test degree 8 gives:

.. list-table:: Residual relative to balanced terms versus magnetic evolution
   :header-rows: 1

   * - Independent test group
     - Balance-relative residual
     - Rate-relative residual
   * - Global smooth
     - 0.000202%
     - 0.111%
   * - Regional combined
     - 0.00323%
     - 1.67%
   * - Northern cap
     - 0.00810%
     - 2.47%
   * - Southern cap
     - 0.00203%
     - 1.19%
   * - Closed
     - 0.222%
     - 0.443%

The second denominator is the independent volume-rate norm, not a
different physical model or a new evolution run. New reports retain it as
``rate_relative_residual``, with JSON ``null`` for an exactly zero rate.
Neither ratio bounds the entire state error. The raw residuals and both
scales are needed before claiming a particular accuracy of the response.

This is meaningful weak-convergence evidence, **not complete spatial
convergence**. From current degree 8 to 12, the final radial-B and K
corrections change by 0.200% and 0.941%; from 12 to 16 they change by
0.884% and 1.426%. The off-grid cap/closed endpoint E mismatches are
2.45%/0.423%, 1.40%/0.938% and 0.772%/3.02%, respectively. At the
coarser load degree 6, the degree-16 closed endpoint mismatch is 27.5%.
Thus more current modes at a fixed load and magnetic resolution are
not an automatic route to pointwise convergence. The raw evolution
matrix condition number also rises from about 7.6e5 to 7.7e7 to 3.1e9
at load 30; this coordinate-dependent measure is a numerical warning,
not proof of physical ill-posedness. No mode cutoff was applied.
Exponential/adaptive and output-time refinement comparisons remain
below 5e-13 in these fine-load histories.

The next numerical target is **balanced current, magnetic and load
refinement**, with closed-region and longitude-dependent checks retained.
These results do not motivate adding exterior fluid variables or
altering Faraday's law to obtain a smaller residual.

These results support the continuum weak identity for substantial parts
of the solution, while identifying cap-current/load resolution as an
additional requirement. The regional tests are still only axisymmetric,
and the cap tests have zero net current; passing them would not certify arbitrary
longitude-dependent cap or interface structure. The curved model remains
experimental, without extra damping, SVD cutoffs or magnetospheric state
variables added to hide the discrepancy.

Current coverage and the coupling boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Missing ReMIX coverage is not a zero-current observation. Prepared forcing
version 14 retains ``NaN`` outside that coverage; old zero-filled forcing
must be re-prepared and re-projected. The MAGE workflow derives its physical
coupling latitude from the centered-dipole field lines and the model's
spherical radii:

.. math::

   r_{\mathrm{apex}} = \frac{R_I}{\cos^2\lambda},\qquad
   \lambda_c = \arccos\sqrt{\frac{R_I}{R_M}}.

Field lines poleward of this boundary reach the magnetospheric boundary and
use prescribed radial current. Equatorward lines close inside the gap and
use interhemispheric current and electric-field constraints. This is a
centered-dipole result, not an automatic rule for IGRF or a nonspherical outer
boundary. When GAMERA's shell is replaced by a solid-angle-weighted spherical
radius, the coupling latitude belongs to that same model approximation.

ReMIX's equatorward field-node latitude describes source coverage, not this
physical boundary. Projection checks that both model caps are covered at
every selected source time, including dipole-axis motion relative to the
fixed model epoch. Missing cap data stop projection; the workflow neither
invents zero FAC nor shifts the physical boundary to conceal the gap.

Only cap samples enter the radial-current input fit. Conductance and wind
still use their global grids. The resulting ``boundary_jr`` dataset records
``minimum_magnetic_latitude_deg``: its SH continuation at lower latitudes
is not prescribed current data. Both ``Simulation.from_inputs`` and the
saved-input workflow reject using that continuation as an external current
constraint. Projection comparison plots and errors likewise exclude it.
No new mask class, coefficient penalty, or internal smoother is involved.

The prepared configuration records the coupling domain. ``run_from_inputs``
inherits its coupling switch and latitude unless explicitly overridden;
ordinary global input preparations still default to uncoupled operation.
``mage_run.py`` uses the RI/RM boundary, replacing its independent 35-degree
setting, and rejects packages fitted under the old global-zero convention.
Reuse of other projected fields, source timestamps and input activation
times is unchanged. This fixes forcing/domain semantics; it does **not**
establish spatial convergence of the ideal sharp-interface closure.

Projection, diagnostics and reusable inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Visualization preserves the same frame boundary. Global maps are evaluated
and drawn in GEO. A timestamp-dependent Plate Carrée projection moves the map
seam so geographic noon/12 solar LT is central; fields and coastlines remain
in ordinary GEO coordinates and are transformed by the map projection.
Hemisphere maps evaluate the same model samples, transform their positions to
MAG (or apex coordinates for an IGRF main field), and use magnetic local time
for orientation and labeling. Plotting therefore does not silently reinterpret
GEO model longitudes as magnetic longitudes.
``pynamit.workflows.mage.projection`` owns forcing-schema validation, fixed
projection geometry, least-squares weighting, and construction of a reusable
coefficient-space input package. Internally, one private projector owns the
grids and numerical operators that are invariant across forcing times; the
public ``prepare_inputs`` function owns the HDF5 and manifest workflow. It
builds in a temporary sibling directory and replaces the published artifacts
only after every projected time and the package manifest succeed.
Finally, ``mage_run.py`` creates any number of named simulations from one projected
package. These boundaries prevent external-reader concerns, numerical
projection, and simulation experiments from sharing mutable state.

The simulation manifest snapshots the prepared-input manifest and selected streams.
An existing trajectory can be resumed or extended only when that identity and
its evolution policy still match; a different projection or experiment uses a
new simulation directory. This prevents newly copied inputs from being paired with
inductive outputs computed from an older forcing package.

This boundary matters because prepared-input logic is both user-facing and
testable.  If a script needs behavior that should remain correct over time,
move it into the package and test the behavior there.

A consuming simulation owns its selected inputs. The workflow removes stale,
unselected input artifacts, opens only the selected prepared streams, copies
those datasets into the simulation directory, and reloads them through the simulation's own
``ArtifactStore`` object. Lazy Zarr
arrays therefore do not leave a live simulation dependent on the preparation
directory. PFAC integration samples are re-derived from the consuming simulation's
radial domain unless that simulation supplies them explicitly; they are not part of
the prepared coefficient contract. The MAGE simulation uses
``dipole_fac_integration_radii`` with an editable point count, so this PFAC
discretization remains a simulation choice rather than a projection side effect.

For generic prepared inputs, coordinates name physical positions, not just
array axes.
Geographic wind positions and tangent-vector components are rotated into the
configured model coordinates before projection. Native providers share one
physical spherical-GEO sample grid, while Hardy may also consume the retained
centered-dipole model view. Providers may derive Apex or magnetic coordinates
internally, but their returned values remain attached to the original ordered
physical positions before projection in model coordinates. The forcing event
time is persisted as the input time origin ``t0``. By default,
``main_field_epoch`` resolves to that event's decimal year and defines both the
background-field coefficients and centered-dipole axis. An explicit epoch may
still select a deliberately fixed reference field; the resolved value is always
persisted.

Version-8 prepared-input manifests retain the dataset list, provenance, and
a fingerprint of the input-defining settings, including actual coefficient
bases. The settings artifact owns those definitions; the manifest no longer
duplicates them. Consumers validate the identity and artifact list before
loading forcing. Version-7 manifests remain readable. Explicitly rewriting a
manifest upgrades it and its settings; existing scripted trajectories still
require their original input-package identity.
