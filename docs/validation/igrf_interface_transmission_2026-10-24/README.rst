IGRF validation experiment
==========================

**Experimental; full physical validation remains incomplete.** This is
a fixed-2020, degree-13 IGRF benchmark, not a MAGE trajectory or another
public ``Simulation`` API. The equations, assumptions, current evidence
and remaining gates are in ``docs/source/igrf_validation.rst``.

The new full-validation goal and execution order are specified in
:ref:`igrf-validation-plan`. It includes a targeted coupled steady
re-solve, matching magnetic reconstruction/energy, a shared dynamic
history, and scientific visualizations after the numerical checks.

Current gate: closed circuits at the switch
-------------------------------------------

Start with :ref:`igrf-narrow-footprint-work` for the 202, 205 and 208
free-current switches and their independent geographic checks, and
:ref:`igrf-202-current-release` for the parent solve.
The test asks whether
the poloidal and toroidal flux **rates** cancel on sixteen held-out,
250 km circuits on closed IGRF lines. The switched upper voltage does
no work on them; neither magnetic contribution has to vanish alone.
This is not a time-history or MAGE acceptance test.

Read the joint solve directly from this directory. Each site retains
its sign, and the poloidal and toroidal flux rates are added *before*
taking the RMS::

   import numpy as np

   joint = "closed-families-at-193-20261203-202-free-208-free-joint-FACs"
   with np.load(joint + ".npz") as a:
       signed_mV = 1000 * (a["ring_poloidal_V"] + a["ring_toroidal_V"]) @ a["fixed_drive"]
       rms_mV = np.sqrt(np.mean(signed_mV**2, axis=1))

In file order (parent, added height, added longitude, both), the
sixteen-site RMS is 9.17, 183.55, 8.45 and 181.83 mV. The required
value is zero. ``joint_fac_switch.py`` measures the new–new coupling,
not just the two separate releases. The geographic observer gives a
different test of the same four rates.

To distinguish a bad observation from a bad solution, read
:ref:`the crossed source-resolution check <igrf-circuit-source-resolution>`.
The ``switch-work`` calculation
in ``footprint_field_resolution.py`` holds the magnetic rate fixed and
changes only the retained source density of each test. ``broad-work``
checks a longitude-independent pair and two other large-scale source
equations without reading any circuit. Neither calculation adjusts a
rate to match a voltage.

For the geometry-selected 12-cell release, use a **new** output prefix.
The six-cell source file identifies currents that are already present;
the code checks their membership before adding the missing cubics::

   parent=closed-families-at-193-20261203-202-free
   state=bisected-apex-compact-incremental-switch-20261126.npz
   grid=bisected-apex-Green-second-current-rates-20261126.npz
   coords=bisected-apex-current-differences-20261125.npz
   python apex_current_split.py complete-periodic check-sources "$state" "$parent.npz" \
       "$parent-physical-current-equations.npz" "$coords" --cell-stride 2 --order 1 \
       --refine-from complete-six-apex-cells-m8-20261127-currents.npz
   python green_apex_fields.py check-poloidal "$state" "$grid" check-sources.npz \
       --source-rule 16 384
   python apex_current_split.py shell-fields check-toroidal check-sources.npz "$parent.npz" \
       bisected-apex-toroidal-work-20261125.npz --interval 0 191

``sector-switch`` then combines these physical work matrices with the
parent. Its ``--parent-sources`` are the existing 102-current equation
packet, the Green grid, and the successive direction/spectrum pairs
that took it to 169, 172, 184, 193 and 202 currents. All of those
columns must match the parent exactly. ``observe-sector`` applies
the independent matched and geographic observers **after** the solve.
The 208 mean-only state in this sequence is not the earlier
208-pattern switch that released both drive-selected FAC families.

To measure the original sixteen circuits on these same new rates,
reuse their physical source rows on both toroidal observing meshes.
This does not assemble a new work operator or fit any voltage::

   python ribbon_source_observer.py refined_perimeters check-rings \
       closed-work-at-169-20261203-172-free-both-ring-traces.npz "$parent.npz" "$coords" \
       closed-rings-matched-T128-20261203.parts \
       eight-longitude-250km-closed-ribbons-20261127-physical-source-observer.npz \
       staggered-250km-physical-circuit-rows-20261203.npz --released check-switch.npz

Here ``check-switch.npz`` is the ``sector-switch`` result. In
``physical_ring_V`` the axes are observation mesh, circuit, rate and
drive. Apply ``fixed_drive`` before the RMS over circuits. The first
rate must reproduce the independently archived parent on each mesh.
``footprint_field_resolution.py sector-limits`` combines these rings
with the sixteen matched circuits. Its ``observed_V`` is the physical
result; ``unreachable_V`` is only the part no choice of added
amplitudes could cancel while keeping the parent equations satisfied.
Comparing them tests the chosen current space without fitting a current
to a validation circuit.

To reproduce the arithmetic control, take the active submatrix
``H``, its upper-boundary work ``U`` and its solved rates ``X`` from
the same state. This snippet refines the *stored* equations. It
does not change the source integration or the physics::

   from closed_footprint_work import dyadic, dyadic_float, dyadic_sum
   from green_switch_iteration import magnetic_span_step

   h, e = dyadic(H)
   x, f = dyadic(X)
   residual = dyadic_sum((h @ x, e + f), dyadic(U))
   correction = dyadic(np.zeros_like(X))
   for _ in range(3):
       dx = dyadic(magnetic_span_step(H, dyadic_float(residual)))
       correction = dyadic_sum(correction, dx)
       residual = dyadic_sum(residual, (h @ dx[0], e + dx[1]))
   voltage_change = observation_rows @ dyadic_float(correction)

Use physical observation rows in volts and apply the same drive
mixture as for the original measurement. Repeat with the symmetric
matrix defined by the stored lower triangle to isolate factorization
roundoff from asymmetry in the measured entries.

For larger source families, ``green_apex_fields.py --source-intervals
FIRST STOP`` saves the harmonic coefficients of the **FAC sources**
on the selected radial nodes, using the full source quadrature. The
interval ends are zero-based and half-open. Use the same grid and
source family for all intervals. Assemble the nonlocal Green integral
over the entire gap (it can be split by *harmonic degree*); do not
sum magnetic self-energies independently evaluated in radial slices.

To reproduce the joint switch from the archived parent and physical
source packets, run from this directory with the repository and its
``src`` directory on ``PYTHONPATH``. Choose new output names; the
evidence writer will not overwrite a result::

   parent=closed-families-at-193-20261203-202-free
   low=$parent-blind-fine-meridional-FACs
   high=$parent-blind-closed-longitude
   traces=closed-work-at-169-20261203-172-free-both-ring-traces.npz
   python joint_fac_switch.py toroidal check-T "$parent.npz" "$low.npz" \
       "$high-currents.npz" bisected-apex-toroidal-work-20261125.npz \
       "$traces" --interval 0 191
   python joint_fac_switch.py poloidal check-P "$parent.npz" \
       "$parent-205-free-meridional.npz" "$parent-205-free-longitude-return.npz" \
       "$low-poloidal.npz" "$high-poloidal.npz" \
       bisected-apex-Green-second-current-rates-20261126.npz "$traces" \
       bisected-apex-compact-incremental-switch-20261126.npz
   python joint_fac_switch.py solve check-joint "$parent.npz" \
       "$parent-205-free-meridional.npz" "$parent-205-free-longitude-return.npz" \
       bisected-apex-current-differences-20261125.npz check-P.npz \
       "$parent-native-and-refined-perimeters.npz" check-T.npz

The shell integral can instead be split into nonoverlapping intervals;
the solve requires each of the 191 shells exactly once.

For the remote 100 km circuit, read the case by its physical path
and both observation degrees, not by an array position::

   import numpy as np

   prefix = "closed-families-at-193-20261203-202-free-205-free-longitude-return"
   with np.load(prefix + "-geographic-voltages.npz") as check:
       remote = (check["cases"] == [3, 208, 384]).all(axis=1)
       voltage_mV = 1000 * check["fixed_drive_V"][:, remote].ravel()

This gives −45.27 and +35.08 mV for 202 and 205 free currents.
With the suffix ``-205-free-meridional`` instead of
``-205-free-longitude-return``, the same readout gives −45.27 and
−162.51 mV. These are two independent releases from the same parent,
not a sequence. The same observer measures both rate states in
each comparison. Its component rows have
been independently reconstructed, including the sheet transferring
charge between longitudes. ``poloidal_current_spectrum.py work
--switch-band`` reconstructs the *sum* of the retained and added
currents. ``poloidal_degree_switch.py rate-space`` re-solves on
the parent and increment fields at each requested angular degree.
Those higher-degree solves do not release all 205 amplitudes.

To inspect the signed 193-to-202 comparison in IPython, from this
directory (the arrays are volts; the output is millivolts)::

   import numpy as np

   with np.load("closed-families-at-193-20261203-202-free-two-ring-physical-check.npz") as a:
       before = a["parent_V"] @ a["fixed_drive"]
       after = a["observed_V"] @ a["fixed_drive"]
       longitude_deg = np.rad2deg(a["apex_longitude_rad"])

   site_rms_mV = 1000 * np.sqrt(np.mean(np.array([before, after, after - before])**2, axis=1))

This gives 16.91, 9.17, and 16.01 mV. The third number measures
the change at the *same sites*, not the difference of the first
two numbers. The angles label traced apex longitude, not geographic
longitude on the ionospheric sheet. The represented control was
excluded before writing this packet. The 100 km remote circuit is a
different test: at 193 patterns, opposite-signed errors partly cancel.
Decreasing one of them at 202 patterns makes the physical voltage worse.

To extend the actual trial, not just vary this observer, measure the
periodic current equations before using any footprint.
``green_apex_refinement.py longitude-band-sources`` takes the negative
work density above the previous longitude order for each applied drive.
It retains both the meridional redistribution and the periodic sheet
return that transfers charge between longitudes. Each new current has
zero direct upper work. The source norm selects directions; **magnetic
work** determines their amplitudes. ``green_apex_fields.py longitude-band``
computes their poloidal fields, while ``shared_switch_work.py toroidal
--added-facs`` tests their shell fields against the original currents,
sheets and FACs. ``shared_fac_coverage.py source-side-switch --retained-green``
then releases every amplitude under the same boundary law. The signed
parent work can be measured in either direction before interpreting
the flux of the new solution. ``closed_ribbon_survey.py
longitude_band_ring_check`` measures the two held-out rings at those
same amplitudes, putting the compact test circuits on the shell for
the reciprocal toroidal calculation.

For the second mapping direction see :ref:`igrf-matched-ribbon-directions`.
``ribbon_directions.py footprints`` matches the lower-leg distances of
apex-height and longitude pairs before seeing any field. ``compare``
saves both signed contributions on the same rates; ``radial_band``
attributes a change of cutoff to its original radial blocks.
``verify_shell_quadrature.py`` re-solves a work substitution only when
the actual current integration rules match the stated refinements.

Earlier cap-current comparison, 25 November
-------------------------------------------

Start with the **localized cap currents**, not the earlier smooth-current
baseline. All results here measure the *change* just as an upper gradient
is applied. The magnetic state is continuous, the ionospheric electric
increment is zero and the gradient has zero surface curl. The normal-rate
increments vanish at this instant, not throughout a time evolution.

The matched full-circle control is implemented by
``closed_exchange_currents.py`` (physical currents),
``closed_current_completion.py --exchange`` (the common magnetic
assembly and switch), and ``closed_exchange_observation.py``
(independent geographic flux). ``closed_source_energy_control.py``
reintegrates the distributed closed sources and keeps the signed
change of every mutual magnetic-energy term. Angular orders for the
current integration, poloidal field degree in the solve and angular
degree in the independent flux measurement are different controls.

For the 2,042-current result, read
``closed-exchange-{closed,cap}-check-20261125.json``. Both checks use
the same solved rates. ``closed-exchange-directional-coverage-20261125``
compares the actual *source shapes*, not their Faraday residuals.
To replay the degree-72 switch with independent *observation* degrees
up to 144 (closed) and 176 (upper-connected), and check source coverage::

   python "$case_dir/closed_exchange_observation.py" check-closed "$case_dir" /tmp/igrf-closed-replay
   python "$case_dir/closed_exchange_observation.py" check-cap "$case_dir" /tmp/igrf-upper-replay
   python "$case_dir/closed_fac_coverage.py" "$case_dir" /tmp/igrf-source-coverage

For the two-by-three magnetic comparison use
``closed-exchange-field-convergence-20261125`` (finer shell rule) and
``closed-exchange-field-shell-cross-20261125`` (coarser rule and signed
changes between them). Each switch was re-solved, not just measured at
a different cutoff. The saved arrays retain all 81 physical drive
columns; the comparisons use one common independent observer.

The independently constructed pair of finite field-line integrals in
``closed_footprint_voltage.py`` tests both directions of the closed
mapping. ``poloidal`` and ``toroidal`` prepare reusable physical
observers; ``compare`` applies both to the saved nominal rates and
repeats the previous remote longitude circuit as a signed control.
``compare-refined`` uses exactly the same observers on the rates after
the signed correction to current-source work.

Use ``closed_footprint_work.py`` for the independent localization.
Its ``poloidal`` and ``toroidal`` tasks construct the magnetic field
of each *test* on the native discretization. ``project`` and
``project-refined`` measure the upper electric work of that test's
magnetic projection before and after source reintegration. The true
test current has no upper electric work. The geographic line-integral
observer does not use these projections.

The final source-reintegrated evidence is in
``closed-exchange-refined-source-{work,switch}-20261125`` (all signed
mutuals, 81 drives, ten re-solves), ``closed-footprint-refined-check-20261125``
(geographic flux), and ``closed-footprint-refined-projection-20261125``
(native magnetic work, independent upper-gradient load and numerical
audit). All use the same refined current rates. The three 500 km defects
are 4.559, 1.727, 3.202 V; the represented 250 km control still gives
1.255 V despite zero upper work. To replay from the signed work packet::

   python "$case_dir/closed_source_energy_control.py" refine-solve "$case_dir" /tmp/igrf-source-switch
   python "$case_dir/closed_footprint_voltage.py" compare-refined "$case_dir" /tmp/igrf-closed-voltage
   python "$case_dir/closed_footprint_work.py" project-refined "$case_dir" /tmp/igrf-closed-work

The last two commands read the archived re-solve, not the temporary
output of the first. To rebuild the expensive field-pair integration
itself use ``closed_source_energy_control.py mutual``.

For the next trial, ``spline_meridional_transport`` and
``spline_meridional_shell_load`` in
``experiments/igrf/closed_tube_currents.py`` implement the bounded
apex redistributions and their two-leg shell sources. Reuse
``longitude_transport`` for the longitude return. Running
``closed_fac_coverage.py --both-directions`` now evaluates those same
physical source functions. This is a source and conservation check;
it does not assemble the periodic trial's magnetic metric.
``closed-footprint-periodic-source-and-overlap-20261125`` also bounds
the fraction of each old compact family's angular source norm outside
the retained Fourier orders. ``closed-compact-replacement-controls-20261125``
holds the four re-solves with the old quadrant and full-circle returns
independently present or absent. To reproduce those rates use
``closed_source_energy_control.py compact-controls``. The two fully
retained cases replay their archived signed operators; dropping a
current family is a control, not a physical fix.

The coefficient audit in this last command uses exact integer products
of the stored binary floating-point numbers to distinguish projection
roundoff from the residual of the saved rate. It is not part of the
magnetic model or its production integration. There is no change to
the current coordinates, cutoff, or boundary work in this audit.

Set ``case_dir`` and ``PYTHONPATH`` as shown below. Output stems for
evidence packets must not already exist.

For the preceding comparison start with
**``closed-global-5x5-faraday-comparison-20261125.json``**.
Its 38 added closed currents
preserve the five upper-connected groups' 1% pass but worsen the
four unforced closed loops (3.67 to 5.06 V independently).
``closed-global-5x5-fixed-drives-20261125`` retains the two worst
physical drives, signed fluxes and the change between observers.
``closed-switch-transport-vs-redistribution-20261125`` separates
the actual work: on the failing 250 km fixed drive, 6.63 of the
7.67 V change is on zero-apex-integral redistribution. In
``closed-switch-footprints-250-500-20261125`` the remote 500 km
loop worsens from 4.79 to 7.85 V over the unit drives; the other
equally wide loop stays at 0.38 V. Both widths use the same rates.
For the parent and the upper-connected convergence series, see
``cap-trace-faraday-and-current-20261125.json``. Neither comparison
is a time-dependent validation. The independent
flux split on the original eight is in
``cap-trace-original-flux-decomposition-20261125.json``; the replay
and physical magnetic-rate convergence are in
``cap-trace-rate-convergence-20261125.json``. For the no-induction
mapping check on both boundaries use
``cap-trace-two-boundary-ideal-mapping-20261125.json``. The four
``cap-trace-boundary-work-{lower,upper}-{coarse,refined}`` input
packets store current-by-drive work, in the same orientation as the
endpoint calculation. The earlier ``cap-trace-mapped-gradient-*``
packets stored the sampled work transposed; do not compare their
arrays element-by-element to the endpoint work.

To reproduce these checks from the saved field packets, start in the
repository root with the scientific dependencies installed and choose
unused output paths::

   case_dir=docs/validation/igrf_interface_transmission_2026-10-24
   export PYTHONPATH=".:src:$case_dir"
   python "$case_dir/grazing_current_results.py" "$case_dir" /tmp/igrf-switch-replay --verify-against "$case_dir/cap-trace-faraday-and-current-20261125.npz"
   python "$case_dir/grazing_flux_decomposition.py" "$case_dir" /tmp/igrf-switch-flux-split
   python "$case_dir/grazing_boundary_gradient.py" "$case_dir" /tmp/igrf-mapped-work --compare

For the matched grazing-trace and interior controls, start with
``grazing_current_trials.py`` (physical fields),
``grazing_current_solve.py`` (nested switches), and
``grazing_current_results.py`` (independent tests).
``grazing_current_observation.py`` measures the forty held-out
circuits. ``grazing_current_ampere.py`` measures the resolved
radial curl and direct current on three spheres. Its ``--mapped-volume``
compares the tilted current with IGRF at both physical boundaries and
in the gap; ``--sheet-enclosures`` isolates the singular sheet and its
volume return. ``grazing_current_contours.py`` compares circulation
with **all** directly enclosed FACs and sheets on the same finite
patches, at three independent shell-field resolutions.
``grazing_native_current_control.py`` distinguishes integration
of the inherited global FACs from the compact-source quadrature:
the default measures all 83 radial-current maps, ``--source-budget``
attributes their integration error on fixed physical drives, and
``--ribbon-group`` changes only that integral in observed ribbon flux.
The ``cap-trace-*`` packets retain the underlying fields, rates
and signed observations; their JSON records identify inputs and rules.

``grazing_current_observation.py --rule poloidal --degrees FIRST LAST``
isolates the radial Green-function contribution without inferring it
from Faraday's law. ``cap_toroidal_observer.py --grazing`` measures the
other magnetic component directly on the joined shells for all forty
circuits. ``grazing_flux_decomposition.py`` compares the signed
components on the eight original circuits. For the next phase,
``grazing_boundary_traces.py`` measures the two actual poloidal boundary
slopes, using both radial work and solid-harmonic continuation.
See ``cap-trace-actual-boundary-slope-check-20261125.json`` for the
comparison on the final switch rates. Its independent continuation
is checked on degrees 1--24, not on the entire magnetic spectrum.

For the five ionosphere-to-ionosphere circuits, one is represented
and four are not. ``grazing_flux_decomposition.py --closed``
reproduces the native signed poloidal and toroidal fluxes on the
81 final drives. ``--closed-quadrature`` bounds the change of the
measured poloidal voltage using the dual magnetic-energy norm;
``--closed-test-work`` compares the physical perimeter to the weak
equation of the transported test current, without fitting the circuit.
``grazing_closed_flux.py`` independently reconstructs each component
on the same closed loops from actual volume and sheet sources.
Supply those packets with ``--closed --poloidal FILE ... --toroidal
FILE ...`` to compare signs and voltages on identical drives.

``cap-trace-closed-current-equation-vs-perimeter-bound-20261125.json``
bounds the discrepancy between a withheld FAC's native magnetic
work and its physical flux measurement. Its 0.1782 V bound cannot
explain the measured 3.506 V RMS defect. To test representation,
``closed_current_completion.py`` extends the existing global closed
current return from apex/longitude orders (3,3) to (5,5). Three
parent controls check the original self, mutual and loop work. The
38 new physical currents have no upper source, and no measured
loop is inserted into the solve. From the same directory as above::

   python "$case_dir/closed_current_completion.py" toroidal "$case_dir" "$case_dir/closed-global-5x5-T-20261125"
   python "$case_dir/closed_current_completion.py" poloidal "$case_dir" "$case_dir/closed-global-5x5-P-20261125"
   python "$case_dir/closed_current_completion.py" solve "$case_dir" /tmp/igrf-closed-switch

The first two commands prepare non-overwriting field packets; skip
them if those packets already exist. The final command re-solves
the parent, the two individual refinements, their union, and their
full tensor product. These are switch rates, not trajectories.
To measure the changed currents independently, ``observe-cap --group
original|new|fresh`` prepares the three sets of physical
upper-connected paths. ``observe-closed --degree 72|144`` prepares
the independent closed-loop poloidal and toroidal fluxes. After the
solve, ``check-cap`` and ``check-closed --degree 72|144`` apply the
corresponding field maps to each updated rate; they do not reuse the
old rates' Faraday residuals. With those canonical packets present,
reproduce the cross-space comparison, including the fixed-drive
control, at fresh output stems::

   python "$case_dir/closed_current_completion.py" report "$case_dir" /tmp/igrf-closed-comparison
   python "$case_dir/closed_current_completion.py" fixed-drives "$case_dir" /tmp/igrf-closed-drives

For the two remote closed loops, ``closed_switch_work.py`` separates
the work of the longitude transfer from redistribution over apex
radius. Its poloidal and toroidal preparations act on the *new*
rates. The November 19 inputs supply traced test-current densities,
not old simulated voltages. The same driver can change the footprint
width at fixed centres and evaluate the independent geographic flux
at 72 and 144. After preparation the corresponding replays are::

   python "$case_dir/closed_switch_work.py" "$case_dir" /tmp/igrf-closed-work compare
   python "$case_dir/closed_switch_work.py" "$case_dir" /tmp/igrf-closed-widths widths

The work inputs are ``closed-switch-transport-vs-redistribution-{poloidal,toroidal}-20261125``
(use the component as the final argument); the footprint inputs are
``closed-switch-footprints-250-500-{poloidal,toroidal}-20261125``
(use ``width-poloidal`` or ``width-toroidal``). All evidence writers
require fresh output paths. The work split is specific to the
curl-free switch: the electric increment and normal-field rate
on the lower sphere vanish there. Do not omit their boundary
contributions when using a dynamical history.

The preceding **``cap-band1-tensor5-physical-comparison-20261125.json``**
and its figure record the 676--1,156-current comparison. The companion NPZ
retains signed residuals for three magnetic/source rules, three
observations, seventeen re-solved current spaces, forty physical
circuits and all 81 upper gradients (in that axis order). The last
sixteen circuits were not available when selecting the spatial trial.
The independent electric line integrals are in
``cap-band1-forty-physical-upper-arcs-20261125``. Nothing here
initializes a new equilibrium or estimates time-dependent energy.

To reproduce the comparison from its input packets, run from the repo
root with the validation dependencies available; use a new output
stem, since evidence packets are never overwritten::

   case_dir=docs/validation/igrf_interface_transmission_2026-10-24
   PYTHONPATH=.:src:$case_dir python "$case_dir/band_current_convergence.py" "$case_dir" /tmp/igrf-band-comparison

To regenerate the underlying fields use ``localized_cap_validation.py``
with ``--whole --quadratic --levels 16 --refine 1 5``.
Run ``poloidal`` at source order 48 on both field rules, then at 64
on the fine rule; ``toroidal`` uses the exact longitude moments and
14 points per spline span. Pass those two field packets to
``solve_ring`` as ``--poloidal-field`` and ``--toroidal-field``.
Run ``observe`` for the original, ``--new-paths`` and ``--prospective``
circuits at (high, 64), (higher, 64) and (higher, 80). No circuit
enters the current solve. ``band_current_convergence.py --electric-arcs``
recomputes the upper circulation directly from the physical tangents.
For the separate toroidal-field control, ``cap_toroidal_observer.py``
uses the same 118 radial spheres on both runs. It solves for the forty
virtual circuits and pairs their shell potentials with *all* model
FACs and sheets by reciprocity. Run first at the native rule, then
with ``--refined``; both flux maps can measure any saved rate without
re-solving or fitting a circuit. The ``geometry --whole`` output in
``cap-forty-grazing-current-trace-20261125`` compares the actual IGRF
magnetic-flux measure with the compact current's edge behaviour.

The preceding numerical result,
**``localized-cap-repaired-Faraday-and-work-20261125.json``**, compares
the two repaired magnetic resolutions of the 676-current baseline
and separates the changes in magnetic and electric work. The companion
**``localized-cap-same-worst-drive-20261125.json``** fixes the applied
voltage across all comparisons and identifies which current bands
were actually refined. The older ``localized-cap-whole-results-20261125``
isolates the spatial cover before the native source integration repair;
it is not the final re-solve.

* ``localized_cap_currents.py`` defines bounded current patches and
  their physical transport. ``localized_cap_validation.py`` assembles
  the two field components (``poloidal``, ``toroidal``), re-solves
  (``solve_ring``) and reconstructs the flux independently (``observe``).
  The ``geometry`` check compares the actual current tangent and
  transported magnetic flux to an independent evaluation of IGRF.
* ``localized-cap-annular-results-20261125.json`` collects the nested
  245--436-current trials. Its companion arrays contain all 81 drives,
  all signed circuit errors and the two independently normalized
  examples. The eight original and sixteen new circuits are not
  evolving current coordinates. ``localized_cap_results.py --whole``
  repeats the comparison with 240 extra currents in three more bands;
  it checks that the old space and its magnetic energy are preserved.
* The native shell should integrate each meridional spline piece with
  the actual Fourier moment of the compact current. Use ``--sampled-shell``
  **only** to reproduce the earlier toroidal point-sampling control.
  ``localized_cap_work_budget.py --source-check`` compares one fixed
  current on three spheres. Without that flag it attributes the
  changes between re-solves to applied work, poloidal work and toroidal
  work on the same held-out circuits. ``--fixed-drive`` reads that
  result to check signed changes on the same normalized drive.
  None of these switch tests requires a time integrator.

The smooth-current baseline is ``regular-cap-switch-validation-20261125.json``
and the figure of the same name:

* ``regular_cap_weak_faraday.py`` measures the work of smooth retained
  and withheld currents from volume sources, independently of the solve.
  ``open_cap_observer.py`` measures the original sharp ribbons and the
  same eight circuits with finite 500 km upper footprints (``flux``).
  Its ``voltage`` check measures how much of the applied voltage is
  outside the regular current space on those very footprints, without
  using magnetic induction. See ``open-cap-500km-voltage-projection-20261125.json``.
* ``regular_cap_magnetic_work.py`` measures all toroidal self, mutual
  and circuit work with one Poisson factor per sphere.
  ``common_poloidal_field.py`` uses one radial Dirichlet field for all
  poloidal self and mutual work and for the ribbon vector potential.
  The older mixed-block calculation is a diagnostic comparison, not
  the full common-field assembly.
* ``regular_cap_enrichment.py`` defines the drive-independent current
  spaces and independent smooth source tests. ``regular_cap_switch.py``
  re-solves every independent current row for all 81 upper voltages;
  it removes only the analytically identified overlaps.
  ``regular_cap_validation.py`` compares nested trials and both magnetic
  rules on the same physical paths and identifies every input packet.

The two drives' previously missing smooth current tests and individual
ribbon voltages measure different things. The source-space overlap,
the positive magnetic energy, and a small residual on the represented
equations are **not** acceptance tests for general local induction.

Previous comparison, 19 November
--------------------------------

Start with **``rotation-drive-same-trajectory-validation-20261119.json``**
and its figure. The previous z-axis benchmark does not generalize to
two independent rotations at the same initial equilibrium. This record
links both magnetic shell rules, the same-trajectory field-energy and
current tests, and the separate fixed-state normal-rate and virtual
circuit controls. ``upper_fac_transfer.py`` tests the signed upper
volume and line current against the magnetic trace. It reproduces the
coupling of the retained FACs; it does not establish their completeness.

**``smooth-upper-gradient-current-coverage-k64-m80-20261119.json``**
demonstrates a large-scale source-space blind spot by counting independent
upper-gradient loads, then actually solving two manufactured steps.
The voltages are selected without using the observing ribbons.
**``regular-open-cap-current-coverage-20261119.json``** records nested
bounded FAC shapes in the existing native current basis, their
physical transfer between boundaries and their upper work. This
last file is a source preparation, not an enlarged magnetic solution.
The ``regular-open-cap-shell-pilot-k{24,40}`` records contain toroidal
self work, every parent-current cross term, and sharp and finite ribbon
fluxes on three interior spheres. ``regular-open-cap-spectral-shell-q{40,80}``
independently checks the new-current energy there using spherical harmonics.
Both calculations are in ``regular_cap_magnetic_work.py``; neither uses a
new trajectory or supplies the missing poloidal energy.
See the opening section of ``docs/source/igrf_validation.rst`` for the
equations, physical units, and what these tests do and do not establish.

For the z-axis refinement use **``periodic-current-four-trajectory-validation-20261119.json``**
and its convergence and physical-check figures. The trial adds periodic
FAC orders 9–16 without removing meridional currents or sheets. The
``periodic-FAC-m9-16-joint-*`` records cross both current families
on fixed paths. The upper-drive overlap tests explain why a closed
circuit can still have a nonzero startup error in the discretization;
they are not a substitute for measuring its electric field and flux.
The two native toroidal observations, independent time integrator,
lower-sheet continuation and separate field integrals all name their
own trajectory. The new equilibria and evolutions do not constitute
full physical acceptance.

For the preceding comparison, see **``global-current-four-trajectory-physical-validation-20261119.json``**
and the adjacent figure. It compares the 144-current trial with global
apex-only, longitude-only, combined, and combined-with-potential-partner
re-solves, across four magnetic-shell and source rules. Each energy,
interface, current and ribbon measurement identifies its own trajectory.
The distant 100 km and 250 km Faraday failures are not cured by these
13 new currents; the local three-circuit RMS does improve.
For the independent work of a divergence-free sheet versus the returns
carrying FAC see ``global-meridional-3x3-sheet-stream-and-transport-q10-20261119.json``
and the lower-order ``q6`` comparison. Neither is a new fitted solution.

``two-closed-circuits-apex-integrated-FAC-and-redistribution-20261119.json``
splits the remote circuit work on the same 157-current trajectory. It
crosses two native toroidal, two poloidal and two surface quadratures,
calibrates against the original circuits, and separates the purely
ionospheric longitude-mean return. See
``apex-integrated-FAC-retained-longitude-work-k64-20261119.json`` for
the orders 1–8 control and ``five-circuits-native-lower-field-with-leg-tail-r52-20261119.json``
for the full solid-harmonic lower-scalar correction around each circuit.

For the preceding *local* current refinement see
``local-current-balanced-four-trajectory-validation-20261119.json``
and its figure. Four trajectories cross two magnetic shell rules with
two poloidal source rules. Each is re-equilibrated and actually evolved.
Each record identifies both field-energy measurements, the boundary and
volume current checks, and the electric and magnetic contributions on the
same fifteen physical paths. The 162-shell-only scorecard is historical.

The ``local-8x32-energy-coordinate-time-check-*`` packets change the
time integrator, and ``local-8x32-all-boundary-harmonics-*`` restores
all boundary-normal rates at a fixed state. Neither experiment replaces
the primary trajectory. The ``local-current-tests-and-physical-flux-split-*``
records compare independently measured work on each of the 25 current
tests before and after inclusion. They also separate ribbon changes into
the harmonic field of the *total* two-sphere normals and its zero-normal
complement. The finer field map is ``local-refinement-physical-fields-k64m80-20261119.png``.

For finite spatial scales outside the refined quadrant use
``five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640-20261119.json``.
It keeps five physical footprints fixed on all 24 histories and also
reports a separate frozen-state rate control. Its degree 640 is an
**observer** degree, not the magnetic degree of the solve (192).
The independent direct integrations, single-layer tail bounds and
three native controls at all times are in the two
``off-patch-five-ribbon-history-native-scalar-L*-20261119`` packets.
``native-toroidal-twelve-thin-five-finite-on-saved-histories-20261119.json``
contains the separate 144-current toroidal measurement (12 + 5 circuits).
For the two remote circuits the full transient Faraday check fails,
although energy and current checks on the same trajectory are accurate.

For the preceding potential and current-coverage control see
``paired-potentials-and-independent-current-coverage-20261119.json``
and the figure of the same name. It compares ten re-equilibrated histories,
including actual degree-176 and degree-192 boundary fields, and separately
links the leave-one-current-out and unrestricted surface-rate controls.
The degree-192, seven-extra-field solution still misses the three independent
250 km Faraday circuits by 5.63 mV RMS at 0.5 s. The independent current
and energy tests on that history pass at the reported scales.

``periodic-dyadic-closed-return-and-FAC-coverage-20261119.json`` tests
source representation alone. It supersedes ``independent-dyadic-*``:
the earlier diagnostic wrapped the two edges of a longitude arc independently,
which introduced a spurious second arc. No trajectory used that diagnostic.
For equivalence of the four older potential coordinates, use
``four-unmixed-physical-potential-coordinates-on-P176-and-P192-20261119.json``,
not the obsolete single-column ``donor36_representative_errors`` comparison.

For the 119-direction current space and its freely evolving boundary
potentials start with the opening results in ``docs/source/igrf_validation.rst``.
``equilibrated-longitude-current-step-{k48-m48,k64-m80}`` are the two
time histories. Each independent observer binds its report to the
SHA-256 of that exact numerical history:

* ``longitude-step-independent-fifteen-physical-ribbons-*`` records
  signed magnetic flux and electric voltage, pre-step, at each time,
  and integrated over each interval.
* ``longitude-step-independent-boundaries-currents-interfaces-*``
  covers 52 surface patches, both footprint limits and 96 interior
  current loops. ``longitude-step-resolved-boundary-fields-and-currents-*``
  also contains the actual two-sphere harmonic field coefficients.
* ``longitude-step-total-and-induced-energy-*`` includes both
  electrical boundaries, all magnetic cross terms, and the separately
  evaluated energy of the perturbation and its steady mutual.
* ``longitude-normal-band-edge-and-current-work-increments-*`` isolates
  free-potential bandwidth and successive current directions at
  **switch-on only**. It is not a time-dependent degree-192 solve.
  ``plot_longitude_current_validation.py`` reproduces the field and
  signed-error figures from the finer time trajectory.

For the crossed two-by-two study start with
``joint-four-trajectory-physical-validation-20261119.json`` and
``plot_joint_refinement.py``. Four re-solves share the physical step
and current space. Each entry identifies its own boundary, interface,
current, finite-width circuit and full-volume magnetic energy evidence.
``longitude_current_switch.py`` is a separate experiment: it changes the
current space, checks the old eight switch voltages before enrichment,
and keeps the same three withheld circuits throughout. Its
``closed-longitude-current-enrichment-switch-*`` records are switch
rates, not dynamic trajectories.

For the earlier free-potential study see ``same-trajectory-harmonic-partners-physical-validation-20261119.json``
and the opening section of ``docs/source/igrf_validation.rst``. The scorecard
identifies the actual trajectories used for boundary, current, energy and
finite-width ribbon tests. It distinguishes freely evolving potentials from
the separate exact switch-on elimination. The broad physical circuits used
as current tests and those withheld from the solve are identified separately.
For the effect of the toroidal field on the solution versus its measurement,
see ``crossed-toroidal-energy-and-physical-flux-on-eight-closed-tests-20261119.json``
and ``time-dependent-crossed-toroidal-field-on-eight-closed-tests-20261119.json``.
The two figures in the current summary are reproduced by
``plot_free_harmonic_validation.py``.

The preceding scorecard,
``crossed-poloidal-refinement-same-trajectory-scorecard-20261119.json``,
crosses actual evolution and flux-observation degrees 128/160/192 with free
potential degrees 13/24. It includes both current spaces, twelve sharp
circuits, three withheld 250 km circuits, boundary patches, volume currents,
footprint traces and independently measured interval energy on each history.
The independent high-band shell/slab check uses the finest history. A steady
endpoint measurement is reused only after verifying identical initial
coefficients, work matrix and forcing. The earlier degree-96/128 index is
``same-trajectory-boundary-current-ribbon-and-energy-scorecard-20261119.json``.

For the independent magnetic-work calibration at degrees 97–128 and its
first-order extension through 192, and for the separately re-solved lower
and upper potential controls, see :ref:`igrf-angular-work-control`. Those
two experiments change different things; only the latter supplies four
complete trajectories.

For the earlier radial-integration repair, use
``same-478-or-493-unknowns-only-radial-quadrature-changed-global48-local4-20261119.json``
and ``independent-twelve-ribbon-Faraday-balanced48-D13-refined-20261119.json``.
They compare an upper-only step with unchanged physical current, sheet and
potential spaces. For the distinct experiment with a known magnetic rate,
use ``independently-forced-exact-three-axis-rotation-balanced48-D13-20261119.json``
and ``exact-rotation-work-return-versus-transported-FAC-q208-20261119.json``.
Its load is imposed on both boundaries; it is not another time point on
the upper-only trajectory. Its re-solve with corrected current-generated
boundary fields is ``exact-rotation-with-direct-tube-normal-work-angle64-20261119.json``.
Each evidence file names its inputs and units.

For the upper-only step after repairing the interior poloidal reconstruction,
use ``crossed-Faraday-current-and-energy-on-the-same-upper-step-after-volume-repair-20261119.json``.
It compares two interior energy rules and two independent flux measurements
on fixed circuits, together with the current, boundary and energy checks on
each history. Changing the energy used to evolve the state matters far more
here than changing the integration rule used to read the flux. It is a localization
of the error, not an accepted transient.

The next controlled re-solves are in
``balanced-evolution-with-physical-poloidal-flux-and-independent-boundary-current-energy-20261119.json``.
This is the signed, fixed-circuit comparison after separating the analytic
normal-potential energy from the volume energy of the zero-normal current
field. It includes the independent curl, contour, footprint and physical
power checks on that same trajectory. Its worked figure is
``signed-physical-ribbon-convergence-with-orthogonal-current-energy-20261119.png``.

Do not use the first interior Green re-solves as validation results.
``rejected-initial-interior-Green-splits-not-validation-evidence-20261119.json``
identifies their failed magnetic boundary check and the affected history.
An interior reconstruction must reproduce the independently integrated
normal field on both spheres before it is used to evolve a state.

Earlier controls, 18 November
-----------------------------

For the signed source of the remaining lower voltage, start with
``coupled-sheet-cutoff-diagnosis-20261118.json``.
The independent sheet-to-field transfer and predictions made from the
paired trajectory's currents are in :ref:`igrf-poloidal-sheet-cutoff`.

For the fixed-rate comparison separating the temporal work error from
the remaining physical patch voltage, use
``coupled-fixed-rate-faraday-separation-20261118.json``.
It includes both signed terms and both magnetic observation cutoffs.
The diagnostic pairs are not new solutions; see :ref:`igrf-fixed-rate-boundary-test`.

For the interior currents, magnetic sheet jump, and the actual electric
line term on a failing lower patch, use
``coupled-interior-and-footprint-transmission-summary-20261118.json``.
It distinguishes exact finite-loop equalities from limiting trace laws,
and from ordinary differences between separated points. It identifies
the trajectory of every comparison; see :ref:`igrf-physical-interface-tests`.

Start with ``coupled-same-trajectory-boundary-work-and-energy-20261118.json``.
It compares all 28 sharp boundary patches on the 24- and 32-direction
histories at both magnetic bands; it also separates the projected
local Faraday voltage from the full scalar work and the unfiltered
edge terms. ``coupled-energy-polynomial-gram-n032-20261118.json``
checks the complete energy on the 32-direction history. The native
sectors are unchanged between its observers; the magnetic mixed
terms are not. The interpretation is in :ref:`igrf-local-work-test`.
The paired mass re-solve is a **different history**. Its early
boundary/current checks are specified in
``coupled-paired-checkpoint-boundary-plan-20261118.json``; they do
not replace the independent volume-field, ribbon or energy gates.
The two complementary local Faraday tests on the paired trajectory
are in ``coupled-paired-local-faraday-plan-20261118.json``. The
unchanged-trajectory test-fit control is
``coupled-local-work-fit-oversampling-control-20261118.json``.
The fourth corner (32 directions, degree 256) is now measured for
all twelve ribbons in ``coupled-crossed-native-ribbons-n032-20261118.json``.
For the signed whole-sphere degree-80 test and the independent
higher-cutoff scalar-work replay see
``coupled-crossed-global-weak-faraday-n024-n032-20261118.json`` and
``coupled-local-work-two-magnetic-bands-n032-20261118.json``.
The native toroidal and own-potential endpoint check for this same
trial is ``coupled-crossed-pointwise-native-sectors-n032-20261118.json``.
The later sheet-only replacement, including each cutoff's own upper
magnetic image, is ``coupled-sheet-poloidal-pointwise-crossed-n024-n032-20261118.json``.
It keeps the two trajectories separate and records three direct sheet
quadratures. It removes most of the endpoint cutoff dependence but
does not close the physical electric-field mismatch.
For the **current finite-width** Faraday comparison, use
``coupled-sheet-poloidal-ribbons-n024-20261118.json`` and
``coupled-sheet-poloidal-ribbons-n032-20261118.json``. Both contain
twelve oriented loops, four instantaneous voltages and three actual
endpoint-state flux changes, before and after replacing the poloidal
sheet term. The earlier ribbon reports below still use that term's
finite harmonic sum.
The first actual paired checkpoint is
``coupled-paired-mass-boundary-n004-20261118.json``; its global
dissipative-load comparison is in
``coupled-paired-mass-global-boundary-load-n004-20261118.json``.

There are two different experiments. First, hold the solved trajectory
fixed and change only the magnetic reconstruction. At the same twelve
upper endpoints and six closed-line matches, the degree-192 versus
degree-256 comparison uses the *same* native toroidal current field
and subtracts each band's own finite contribution. The signed vectors
are in ``coupled-crossed-native-pointwise-band-n024-20261118.json``.
``coupled-crossed-pointwise-native-sectors-n024-20261118.json`` also
re-evaluates both boundaries' own potentials, subtracting the matching
projection at each band. These do not explain away the band difference.
The direct source split at 0.5 s is in
``coupled-crossed-poloidal-endpoint-attribution-n024-20261118.json``:
it separately integrates fields from the lower potential jump, upper
total potential, and gap currents (including the sheets and their
upper-trace compensation). At the cap and closed probes most affected
by refinement, the gap-current field dominates the signed difference.
This identifies the source of a change between two reconstructions,
not the continuum error.
``coupled-poloidal-current-band-split-n024-20261118.json`` integrates
the two added degree bands directly. Each contributes with the same
sign at the most affected cap and closed probes; changes within the
shared 1--192 band are below 0.000005 microvolts per metre throughout
this set. Do not extrapolate this result to degrees above 256.
The source attribution in
``coupled-sheet-vs-volume-poloidal-tail-n024-20261118.json`` and
``coupled-sheet-vs-volume-poloidal-patches-n024-20261118.json``
integrates both physical sheets with their signs and includes the
upper potential correction. It separates their contributions from
the distributed FAC remainder at the same endpoints and patches.
The untruncated test on the two preselected, off-sheet perimeters is
``scripts/tools/observe_sheet_patch_flux.py``. The analytic free/image
benchmarks are in ``coupled-sheet-patch-kernel-20261118.xml``; the
initial physical comparisons on both trajectories and the one-at-a-time
integration controls are in
``coupled-direct-sheet-patch-balance-through-n032-20261118.json`` and
``coupled-direct-sheet-quadrature-n024-20261118.json``. These are
geometry and magnetic-observation checks, not an altered time evolution.
The resolved along-sheet and joint controls, direct endpoint-state
versus voltage comparisons, and both 24/32-direction results are
collected in ``coupled-direct-sheet-patch-convergence-20261118.json``.

For all 24 lower patches, including the 16 that cross the separator,
start with ``coupled-lower-native-sheet-faraday-through-n032-20261118.json``.
It groups crossing and disjoint patches separately and retains both
instantaneous and finite-interval Faraday defects. At 0.5 s the
24-to-32-direction RMS improves but the worst patch does not. The
signed change on the narrow leg-0 patch is dominated by the electric
circulation and lower-potential rate, not by the sheet quadrature.
``coupled-lower-electric-sector-change-n024-n032-20261118.json``
resolves that electric change into the Pedersen and Hall terms of
the actual horizontal ionospheric current on each oriented path.
``scripts/tools/crossing_sheet_flux.py`` prepares the reusable sheet
flux weights from the geometry alone; the independent dipole area-flux
test is in ``tests/test_igrf_crossing_sheet_flux.py``.

For finite physical loops, start with
``coupled-crossed-boundary-and-ribbon-controls-20261118.json``
(16/24 temporal directions crossed with magnetic degrees 192/256)
and ``coupled-matched-native-ribbons-through-n032-20261118.json``
(a third independent trajectory at degree 192). The latter tests
the earlier temporal prediction as recorded, without fitting the new
physical results. ``coupled-matched-native-endpoints-through-n032-20261118.json``
retains the signed mapped electric-field mismatches at the same probes.
The separate endpoint-state flux versus integrated voltage checks are
in ``coupled-integrated-native-ribbon-bands-n024-20261118.json``,
``coupled-integrated-surface-faraday-n016-n024-20261118.json`` and
``coupled-integrated-surface-faraday-n032-L192-20261118.json``.
Where older native observations contain only rates, the endpoint check
is marked unavailable, not filled in from the voltage.

Second, change the poloidal/mixed energy integration in the ODE itself.
``coupled-refined-mass-comparison-plan-20261118.json`` records the
paired solve and the independent observations to run on its trajectory.
Its two manifests have 293 shared, identical input digests. Do not
use a measurement from the first experiment as validation of the second.

Previous execution, 17 November
-------------------------------

The 32-direction history and full temporal audit are now saved. The
24-direction matched physical tests are recorded in
``coupled-matched-physical-through-n024-20261117.json`` and
``coupled-ribbon-flux-change-comparison-through-n024-20261117.json``.
For the specific cap-ribbon discrepancy, start with
``coupled-cap-ribbon-cause-n024-20261117.json``. It holds the
trajectory and electric loads fixed, compares integrated endpoint E
with magnetic Stokes flux, and then changes only the toroidal magnetic
observation. It records both instantaneous voltage and flux change
over finite time intervals for all 12 paths, including those that
worsen. The completed refined energy control in that record is for
16 directions **only**; it does not validate the later trajectories.

The comparison using the same native current flux and both boundary
self-flux contributions at 8, 16 and 24 temporal directions is in
``coupled-matched-native-ribbons-through-n024-20261117.json``.
At 0.5 s the largest defect over the same 12 physical ribbons is
9.588, 0.242 and 0.0316 V, respectively. The original cap leg 1
defect is now -0.00203 V; a longitude-oriented cap leg 0 ribbon
has the largest remaining defect. Its initial value is -0.249 V.
The spatial trial, loads and history at each dimension were not
changed to obtain these observations.

``coupled-held-out-native-ribbon-profile-through-n024-20261117.json``
tests whether the remaining defect follows the unresolved evolution.
Calibrating each ribbon at the initial instant only, the full ODE
residual predicts all later 24-direction voltages within 0.334 mV
and all three interval flux defects within 0.00163 Wb. This explains
a time dependence; the predictions are not subtracted and the initial
amplitudes are not independently predicted.

For the pointwise alternative to the finite-harmonic toroidal field,
see ``coupled-pointwise-native-sector-comparison-n024-q016-20261117.json``
and ``coupled-pointwise-own-boundary-arcs-n024-20261117.json``. The
Cartesian mismatch on the fixed probes also decreases; it is not just
cancellation around whole ribbons. The independently refined current
space on the original, integrated cap check changes its 0.5 s voltage
by only 8.31 microvolts at fixed radial order 16; see
``coupled-native-toroidal-angular-refinement-n024-q016-20261117.json``.
That angular test is not an error bound for a pointwise derivative.

``coupled-analytic-initial-rate-crossed-n016-n024-n032-20261117.json``
checks both boundary normal rates against the known initial forcing
and repeats the 16/24 tests with a finer magnetic observer. The
24-direction magnetic-band change of the completed energy rate is
126.66, 116.47, 49.12 and 2.08 W; unchanged native self terms cancel
exactly in this comparison. See
``coupled-poloidal-mixed-energy-band-sensitivity-n024-20261117.json``.
This does not give the absolute full energy error on trajectory 32.

The 32-direction finite magnetic, current and Faraday observations
are in ``coupled-matched-physical-through-n032-20261117.json``.
``coupled-surface-loop-band-separation-n024-n032-20261117.json``
separates the signed retained-band defect from unresolved electric
circulation on every patch. The full physical loop is still reported.
Do not infer a refined mass by differencing the energies of four
almost dependent stored states and rates: see
``coupled-refined-mass-snapshot-conditioning-n024-20261117.json``.
Evaluate mass changes directly on well-scaled trial directions.

The active continuation is
``coupled-temporal-continuation-n032-20261117.json``: resume the same
run from sixteen to thirty-two response directions, preserve all
earlier checkpoints, and automatically observe the resulting history.
The initial condition and all frozen numerical controls are unchanged.
Its first continuation attempt exhausted disk space while an automatic
Git checkpoint copied historical arrays. All saved directions and
trajectories survived. After verified unused Git objects were removed,
the unchanged run resumed and passed its steady gate again. The
automatic sequence includes magnetic, Faraday/current, electric
endpoint/interface, and complete baseline-energy observations on the
same resulting trajectory; completion is not itself acceptance.
The refined native-energy observation on ``trajectory-016`` is a
separate operator-error control, not acceptance of the future history.

The 28-direction trajectory and interval audit are saved in
``coupled-equilibrated-temporal-n028-20261117.json`` and its referenced
checkpoint. The scaled initial full ODE defects at 16, 20, 24 and 28
directions are 14.41, 4.07, 2.94 and 1.62. These are not Faraday
percentages. The intermediate 24-direction field, current, ribbon and
interface checks use the same physical paths and numerical controls as
the planned 32-direction observations; see
``coupled-intermediate-observations-n024-20261117.json``.

The independent degree-1--13 initial normal-rate errors decrease from
0.157 to 0.0627 pT/s below and from 0.0859 to 0.0376 pT/s above at
16 versus 20 directions. The upper analytic signal is 5.024 pT/s; the
lower analytic signal is zero. Refining the magnetic observer on the
same 16-direction history changes these signed low-band rates by less
than eight millionths of the corresponding 16-to-20 change at each
saved time. This is evidence for temporal improvement on those scales,
not a bound on the higher degrees. See
``coupled-analytic-initial-rate-n016-n020-L013-20261117.json`` and
``coupled-initial-low-band-observer-control-20261117.json``.

The actual 16-direction magnetic flux change also fails an independent
time-integrated ribbon test: over 0--0.5, 0.5--5 and 5--20 s the worst
absolute defects are 0.191, 1.067 and 0.606 Wb, respectively. They use
the magnetic endpoint states, not a time derivative. Jointly refining
both path quadratures changes the defects by at most 0.0062, 0.033 and
0.018 Wb on those intervals. Neither those differences nor the older
trajectory establish final convergence. The signed records are in
``coupled-ribbon-flux-change-n016-L192-r128-20261117.json``.

The inexpensive earlier
``coupled-joined-moment-temporal-n023-20261117.json`` tracks the same
interface-crossing test moments from saved operator products. Their
sampled maximum predicted defects decrease by factors 4.06 below and
12.52 above from direction 16 to 23. This is not an independent
physical observation of the new history. The full initial ODE defect
increases from 3.71 at direction 22 to 4.62 at 23; convergence cannot
be judged from one norm, one time, or one favorable test alone.

``coupled-potential-row-faraday-n016-20261117.json`` independently
checks the signed boundary Faraday moments predicted by the unmet
potential rows of that earlier history's full ODE. The largest
relative disagreements are 0.0114 percent below and 0.000112 percent
above at degree/radial order 192/128; doubling boundary quadrature
has negligible effect. The 256/192 magnetic control improves the
lower comparison but slightly worsens the much smaller upper one.
No multiplier, time profile, field or initial condition is fitted.
These smooth tests vanish at chart joins and do not replace the
separate interface-crossing and full-ribbon checks. The report embeds
its source; ``coupled-boundary-row-interval-sources-20261117.tar.gz``
also preserves the driver and the associated checker/regression code.

The reusable driver is now ``scripts/tools/check_coupled_boundary_rows.py``.
Its joined-polynomial control is
``coupled-joined-boundary-row-faraday-n016-20261117.json``: tests cross
the chart joins instead of vanishing there. The lower disagreement
is at most 0.110 percent, improving to 0.0700 percent with the finer
magnetic observer; the smaller upper disagreement worsens. Both
signed results and quadrature controls remain recorded. No physical
state, current, interface law or tolerance is changed by this check.

``coupled-analytic-initial-normal-rate-n016-20261117.json`` supplies
an independent initial target from the benchmark's actual rigid
rotation of IGRF: lower normal rate zero, upper rate the negative
longitude derivative of the background normal field times the angular
speed and drive change. The old lower rate has 0.922 pT/s RMS error,
including 0.157 pT/s in degrees 1--13. It is not merely a fine-scale
interface error. The drive's electric curl passes this separate
analytic check; the solved magnetic rates are not changed to match it.

The current initialization is ``joined-full-work-steady-20261117``.
It retains the 64/56 current spaces and both independent potentials
of the spatial-refinement baseline below. Two full-work residual
corrections meet the original ``1e-10`` target, reaching ``5.00e-11``.
The equations, physical loads and spatial resolution are unchanged.
The separate physical comparison improves both boundary-loop maxima
and the ribbon RMS, but not the worst ribbon. See
``coupled-full-work-steady-comparison-20261117.json`` for signed results.

The broad independent steady checks are
``corrected-steady-domain-mapping-20261117.json`` and
``corrected-steady-domain-curl-20261117.json``. They test both boundary
regions, with 8,192 labels per region and 576 fixed physical loops.
The largest loop circulation is 5.50 nanovolts. They exclude the exact
singular curves and do not validate the later dynamic history.

``coupled-equilibrated-followup-recipe-20261117.json`` records the
fresh full-state dynamics and its automatic magnetic/Faraday observers.
All checkpoints from the earlier stopped or failed runs are preserved;
none supplies an accepted dynamic trajectory. The fresh driver has
independently rebuilt and passed its steady-initialization gate.
Full energy preparation and the sixteen-direction trajectory have
finished. Its twelve-to-sixteen-direction magnetic-rate changes are
0.55--1.02 percent at the saved times in the computed energy norm,
and reach 1.87 percent on a denser temporal grid. Independent magnetic
and Faraday/current observations are complete. Eight-to-sixteen
refinement reduces the worst sampled ribbon defect from 14.09 to
0.556 V and boundary-patch defect from 2.779 to 0.623 V. These raw
defects are not yet accepted. See
``coupled-temporal-physical-comparison-n004-n008-n016-20261117.json``.
Earlier saved histories' audits confirm
initial magnetic
continuity and mass reciprocity, but their rates are not yet converged.
Independent 192/128 magnetic and Faraday/current observations have
completed on both. The
four-direction history has large local Faraday defects despite its
small projected energy balance. Refining magnetic ribbon quadrature
to orders 96/192 changes those voltages by at most ``8.31e-9 V``;
path integration is not their dominant error. The observation avoids
redundant sampling-array copies without changing fields or precision.

``coupled-faraday-time-profile-n004-20261117.json`` compares those
physical defects with the full ODE's unfulfilled temporal equation.
Most share its time profile, as the inverse-Krylov residual identity
predicts. The nonmatching part is still reported, reaching ``0.124 V``
on a ribbon. This diagnostic does not correct the trajectory or prove
spatial convergence. Matched temporal refinements and independent
energy/interface checks remain necessary before acceptance. The
eight-direction comparison improves most sampled times but worsens
the five-second result, which was close to an accidental zero of the
coarser temporal residual. Neither history is accepted.

``coupled_work.py`` and ``coupled_energy.py`` define the current work
and magnetic operators on the same independent state.
``coupled_dynamics.py`` evolves it without statically eliminating a
potential. ``observe_coupled_fields.py`` and
``observe_coupled_faraday.py`` independently reconstruct the fields
and observe physical paths; the latter checks both transverse ribbon
directions. ``check_coupled_trajectory.py`` separately inspects saved
temporal refinement and quadratic-energy reciprocity. None of these
diagnostics declares full physical acceptance on its own.
The import boundary is not yet the final structure. An import-only
audit of this driver on 17 November loads 53 modules from this
validation directory and 18 ``scripts/tools`` modules, many for shared
calculations rather than their historical experiments. Importing them
does not execute those old solves. After the frozen comparison, move
the actively reused geometry, current, load and energy calculations
into the experimental package, update their consumers directly, and
leave historical drivers outside the active dependency path. Preserve
independently implemented physical checks: removing duplication must
not make an equation verify itself. Check the saved operator products
and physical observations before and after that restructuring.
The staged Faraday observer also reports volume/sheet current-rate
balance directly from ODE rates; the running numerical solve is unchanged.
The magnetic observer independently integrates both loads' ``J.E`` at
two meridional orders, separating boundary-work quadrature differences
from the finite-band magnetic-energy difference. Its observer revision
does not change the frozen evolution sources.

``observe_coupled_energy.py`` separately completes both scalar self
energies and native toroidal energy on the same saved states and rates,
retaining all mixed terms from the independent harmonic observation.
It streams one sphere at a time and reports physical/source work,
net-current and raw reciprocity checks. Its baseline observation has
completed on the hash-linked eight-direction history: the energy-rate
plus boundary-power balance is 0.00812--0.00956 W. The same observation
has completed on the sixteen-direction history with a similar balance.
Refining the remaining finite-band angular/radial contribution to
256/192 changes its rates by 2.07--127.34 W (1.33--2.23 parts per
million). Coordinated native auxiliary refinement and a refined-mass
re-solve remain separate. This accumulation shares the
mass's fractional-sphere and Poisson identities; the tiny balance is
not independent evidence of local Faraday convergence. The
remaining poloidal/mixed harmonic
tail is explicitly outside this completion's acceptance scope.

``observe_native_ribbon_flux.py`` separately checks the complete
toroidal ribbon flux through ``A_T=psi*n`` and ``A_T.dl=psi*dr``.
The joined shell source includes all FAC and separating currents;
the paths remain traced field lines, not radial conductors. Analytic
volume, sheet, logarithmic and non-axisymmetric field tests precede
the unchanged-trajectory observation. A completed one-sphere control
isolates an angular harmonic-tail error from source quadrature and
radial interpolation. Its full-ribbon order-8/16 control is complete:
the part not sharing the full-ODE temporal defect's profile decreases,
but the total initial maximum worsens slightly. No boundary E,
poloidal field or evolution is changed. See the current plan for
magnitudes, provenance and limits of this control.

``observe_native_boundary_flux.py`` isolates the corresponding
potential-self contribution on each boundary. Its vector potential is
obtained from the same fractional-sphere identity as the self energy,
checked against independent solid-harmonic fluxes and a dense spectrum.
It retains the other-boundary and current contributions from the finite
observer; it is a sector control, not a complete volume reconstruction
or a replacement trajectory. Both eight-direction baseline controls
have completed and substantially reduce the part not sharing the
unmet temporal equation's profile. Both auxiliary refinements have
completed: maximum lower/upper flux changes are 182/22 nanovolts.
The sixteen-direction baseline controls have also completed; their
lower/upper auxiliary refinements change flux by at most 162/51.4
nanovolts, while the full boundary discrepancies remain 0.6984/0.2476 V.
Native toroidal auxiliary
refinement at radial order 16 changes flux by at most 79.0 microvolts;
the completed order-32 radial control adds a maximum change of
32.7 microvolts. Earlier-history refinements
do not automatically bound the final history's errors.
The endpoint-arc control further isolates this same contribution in
the ribbons without changing their finite-band interior poloidal field.
On dimension sixteen, native toroidal flux plus native potential-self
endpoint arcs reduces the largest nonmatching-profile component from
180 to 0.175 millivolts, while the total maximum remains 0.574 V.
This is a component-isolation control, not full Faraday acceptance.
See ``coupled-native-sector-comparison-n016-20261117.json`` and
``coupled-native-potential-ribbon-arcs-n016-20261117.json``.

``coupled-coordinated-observation-refinement-20261117.json`` records
the completed angular/radial 256/192 reconstruction and Faraday
observation on that same sixteen-direction history. Source,
boundary, Green and energy quadrature are refined with the field band.
This checks observation error without changing the trajectory; a
refined-mass evolution remains a separate requirement.
``coupled-completed-observation-controls-n016-20261117.json`` records
the signed comparisons: refinement is nonmonotone, and the original
history remains unaccepted. A separately solved instantaneous
state/rate pair has much smaller independent Faraday defects, without
fitting them, but changes the initial condition. It is a compatibility
control, not a corrected trajectory.
Its remaining poloidal reconstruction control is
``coupled-native-poloidal-band-control-n016-20261117.json``. Refinement
increases that snapshot's worst defect from 0.369 to 4.18 millivolts,
with the native toroidal and own-boundary potential terms fixed.
The original trajectory's maximum remains about 0.574 V. The snapshot
does not establish spatial convergence; the mass and reconstructed
field must be refined consistently as well as the temporal response.
``coupled-poloidal-sector-split-n016-20261117.json`` and
``coupled-poloidal-angular-band-n016-20261117.json`` localize the
worst ribbon's initial change: -4.172 millivolts from the current field
and -5.18 microvolts from the remaining potential contribution.
Degrees 193--256 reproduce the current change within 27.3 nanovolts.
This isolates angular current-field truncation, not a remaining-tail
bound or a corrected trajectory. No load, state or rate was changed.
``coupled-ribbon-electric-scales-n016-20261117.json`` adds physical
path-length and tangential-electric norm scales without changing any
saved circulation. The complete observer now reports those scales for
both ribbons and patches, with total and response fields kept separate.
The old history's worst initial ribbon defect is still 5.88 percent of
its local total-electric scale; normalization does not validate it.
The analytic/path/observer suite passes all 87 tests in
``coupled-ribbon-scale-contracts-final-20261117.xml``. The source archive
is ``coupled-ribbon-scale-sources-20261117.tar.gz``; the preceding
observer remains preserved in the independent-power source archive.
The current observer also adds whole-boundary weak Faraday
moments in all retained harmonics, independently pairing the physical
electric load with rotated harmonic gradients. An analytic
discontinuous-electric-field test checks the interface contribution;
the focused suite passes all 91 tests in
``coupled-weak-faraday-contracts-20261117.xml``. Its source archive is
``coupled-weak-faraday-sources-20261117.tar.gz``. This adds an independent
observation, not a changed current, boundary condition or evolution.
The completed ``coupled-whole-boundary-faraday-n016-20261117.json``
shows that doubling meridional quadrature changes the resolved curl
by at most ``2.04e-23 T/s`` RMS, far below the remaining boundary
defects. The initial lower load remains at its curl-free steady value
in this upper-drive-only step; its nonzero computed magnetic normal
rate must therefore disappear with temporal refinement.
``coupled-whole-boundary-attribution-n016-20261117.json`` retains both
the total coefficient defects and their parts orthogonal to the
independent full-ODE residual's time profile. The latter are 0.0238
percent below and 0.1445 percent above in the four-sample norm through
degree 192. This is evidence for the dominant temporal error, not
permission to subtract it, acceptance of the trajectory, or a bound
on omitted harmonics. Longitude integration is a separate control.
That longitude control has completed on both boundaries in
``coupled-weak-faraday-longitude-n016-20261117.json``: changing 640 to
960 samples changes the resolved curl RMS by at most ``4.70e-23 T/s``.
The main observer now batches its pre-step reference with its state
columns, avoiding duplicate geometry traversal. The full 100-test
observer/time suite passes in ``coupled-batched-boundary-contracts-20261117.xml``;
its source archive is ``coupled-batched-boundary-observer-sources-20261117.tar.gz``.
This optimization changes neither fields nor the frozen evolution.
The energy comparison reused the unchanged native self sectors after
both observations completed. Its same-input identity and
different-trajectory rejection have been checked independently; this
avoids another identical native-energy integration, not a physical term.

An analytic energy bound now separates the exponentially small
pure-potential mutual/reflection tail from the still-uncontrolled
current/potential and poloidal-current tails. The independent radial
integration tests and actual-history gradient norms are recorded in
``coupled-potential-energy-tail-contract-20261117.xml`` and
``coupled-potential-mutual-tail-bound-n016-20261117.json``. This bound
does not certify local fields or Faraday.

``observe_coupled_electric.py`` separately reconstructs interior ideal
electric fields and checks the other-end loads and finite-offset
interface covectors. Both eight- and sixteen-direction dynamic
observations are complete at path orders 24/48. Their electric
endpoint mismatches decrease. The sixteen-direction 96/192 control
has now converged at fixed magnetic representation: its maximum
change is below 0.44 picovolts/metre, while endpoint mismatches still
reach 3.275/5.142 microvolts/metre on closed/cap lines. This excludes
path quadrature, not temporal or magnetic-representation error.
Its steady limit
has been evaluated against both
equilibria in ``corrected-steady-pointwise-electric-20261117.json``;
this is not a dynamic trajectory. The analytic observer/temporal tests
pass in ``coupled-electric-and-temporal-contract-20261117.xml``.

The older ``coupled_current_solve.py`` uses explicit steady scalar
condensation. Its latest correction attempt worsened the recomputed
residual and was stopped. It is not the source of the new initialization;
that control uses the same full work as the dynamic driver. The full
control's executed source and checkpoints are retained in
``joined-full-work-steady-20261117.parts``. Historical paths remain
available for reproducing their results, not as alternative current
equations. Do not change numerical sources during the frozen run.

Cause-isolation controls
------------------------

Generated NPY/NPZ validation payloads remain on disk but are excluded
from ordinary Git additions. Primary coupled directions, trajectories
and required inputs are explicit exceptions; source and reports remain
versionable. Already tracked files are unaffected. This prevents
automatic checkpoints from duplicating regenerable multi-GB preparation
arrays. ``coupled-storage-interruption-1559-20261117.json`` records the
verified unused Git cleanup; no source or validation result was deleted.

The current cause-isolation record is
``cause_investigation_2026-11-13.rst`` (updated 16 November). It separates
missing current/potential directions from a demonstrated numerical
failure in aggressive potential enrichment. The identity-controlled
counter-tests are diagnostic, not adopted coupled trajectories.

The preceding isolated controls have distinct roles:

* ``upper_current_rule.py`` repairs the source integral's polar and
  grazing panels, with an analytic current-field test on IGRF charts.
* ``upper_current_poisson.py`` independently reconstructs the same
  complete current from its divergence, curl and separating sheets.
* ``upper_source_work.py --reconstructed-current`` checks complete
  work duality after replacing only that evaluated current. It reduces
  the identified 0.287% discrepancy to 0.000631% on a fixed state.
* ``upper_potential_equation.py --reconstructed-current`` re-solves
  the existing upper block; it does not remove the boundary circulation.
* ``upper_chart_closure.py`` instead solves the same fixed-current
  boundary equation in one joined-chart scalar space. Independent
  physical loops and interface traces converge; neither the lower
  boundary nor the coupled currents are re-solved by this control.
* ``lower_current_inverse_check.py`` separates the lower source
  inverse from direct Green evaluation at the same fixed coefficients.
  It refines inverse resolution and, independently, the direct source
  quadrature on the critical lower-apex arc. This is distinct from
  checking the subsequent electric Hodge reconstruction.
* ``lower_curl_isolation.py`` assembles and solves the forward lower
  potential equation while holding FACs and sheets fixed. It supports
  exact nested knot insertion on either region and adds the analytic
  load correction to the same saved physical paths. This is not a
  coupled equilibrium or a modification of the original observations.
* ``lower_surface_closure.py`` checks that equation in a separate
  continuous scalar space, using the same FAC/sheet source inverse.
  Its banded solve retains Hall asymmetry. Independent loops and
  interface traces, not the algebraic residual, judge approximation
  quality; it is not a replacement coupled or dynamic model.
  ``lower_surface_checks.py`` evaluates those physical fields with
  quadrature split at both spaces' actual knots. The reports ending
  ``-knots-20261115`` supersede the earlier ad hoc path observations.
* ``closed_scalar_correction.py`` adds specified omitted closed FAC
  modes and readjusts the lower scalar for each. Its small condensed
  current solve retains the nonsymmetric Hall load. No ribbon value
  enters its forcing. ``closed_scalar_checks.py`` then observes physical
  loops, current continuity and all previously retained current rows;
  the old upper work is unchanged. This conditional control holds the
  old FACs and sheets fixed, so it is not a complete coupled solve.
  The response-work matrix is a boundary-load form, not magnetic energy.
* ``closed_current_solve.py`` instead frees all old and new regular
  closed FAC modes together, eliminating the lower scalar exactly in
  its chosen space. ``surface_form.py`` prepares the fixed gradient
  adjoints and band factors once. Its longitude-averaged Poisson
  preconditioner does not replace the physical IGRF/Hall action.
  Cap FACs, sheets and upper loads remain fixed in this intermediate
  control; ``closed_scalar_checks.py`` still checks their old work
  rows as well as the physical ribbons. It is not full validation.
* ``boundary_current.py`` extends the cached physical source/adjoint
  pair to every current family on both boundaries. It retains the cap
  pole envelope, logarithmic product quadrature, mean-free inverse and
  both separating-line source components. ``coupled_current_solve.py``
  then eliminates both free scalars and solves all current equations.
  ``coupled_current_checks.py`` observes independent physical paths,
  transported currents and closed/cap ribbons on that same state.
  The free scalars use joined spline/Fourier spaces; this is an explicit
  spatial representation change, not just a different matrix solver.
  Source and interface approximation still require independent checks.
* ``ribbon_geometry_check.py`` retraces the same labelled arcs, holds
  the physical source field fixed, and separates endpoint-position,
  path-tangent and boundary-load-direction effects. Source coordinates
  are inverted at displaced physical points; they are not reused as
  though the points had stayed fixed.
  Its ``--coupled-solve`` mode covers the current cached boundary
  states, including closed paths and full tighter-tracer controls.
* ``geometry_refinement_check.py`` separates longitude interpolation
  from meridional/along-line interpolation. Adoption of its selected
  cache is through the full preparation below, not an observer-only
  geometry substitution.

The controls preserve their original states and operators. Their saved
reports, scope and numerical uncertainties are in the cause record.

Spatial-refinement baseline and component checks
------------------------------------------------

The preserved baseline is ``joined-angle-tail-p64-cap56-20261116``.
The targeted 64/56 versus 56/48 meridional-current re-solve improves all
thirty fixed physical ribbons: maximum/RMS defects fall from
3.13665/1.37184 to 0.712424/0.299284 microvolts. Whole-domain cap/closed
CF mismatch RMS falls from 1.19426/0.0616292 to 0.310411/0.0341055
microvolts. Lower surface-loop errors worsen slightly. Geometry,
source/scalar spaces and longitude orders remain fixed; this is a
targeted causal comparison, not full balanced convergence.

``targeted-current-refinement-comparison-20261116.json`` records the
signed observations, normalized errors, path quadrature, retraced
geometry, finite-offset interfaces and same-state volume-current
checks. The geometry control improves some probes and worsens others.
The steady recipe completed; no coupled calculation from it remains
running. Complete magnetic reconstruction, energy and dynamics on
this state are still required; the completed finite-band magnetic
controls below are a separate intermediate check.

``scalar_resolution_check.py`` observes free-scalar approximation on
the same physical paths. ``matching-free-scalar-solve-recipe-20261116``
then re-solves all currents and both potentials at 32/64 free-scalar
intervals, retaining the fine source inverses. A fitted scalar is not
a new equilibrium. Both re-solves and their independent checks have
finished; ``matching-free-scalar-solve-comparison-20261116.json``
keeps the signed observations and common-point field comparisons.
These controls do not yet replace the baseline. The separate
``--quantity total_potential`` diagnostic does not justify removing
the current-tied traces; fitting the total lower trace coarsely is
less accurate than retaining the tied part explicitly.

``small-free-scalar-solve-recipe-20261116`` continues that comparison
at 8/16 intervals without reducing any current, source or longitude
space. It records its completed stages explicitly; it is not a blanket
acceptance of a smaller dynamic state. The completed 8-interval control
misses its work tolerance and gives millivolt-scale ribbon/loop errors;
it has not replaced the baseline. All three restart checkpoints and the
independent boundary/current checks are preserved. The 16-interval
stage also finished: work is ``1.37e-10`` and maximum ribbon/lower/
upper defects are 29.0/572/340 microvolts. Neither coarse state has
replaced the 32/64/192 comparisons or the verified baseline.

``scalar_energy_check.py`` independently verifies the complete scalar
self-energy identity using squared potential differences on the sphere.
It tests continuous traces with slope jumps and logarithmically singular
slopes, all mixed pairings and the constant gauge. Interface-aware
positive quadrature, including its exact coordinate Jacobians, resolves
the logarithmic example to about ``1.1e-9`` relative energy error at
order 64. The current report is
``potential-difference-log-interface-compensated-energy-20261116.json``;
earlier ``potential-difference-`` reports retain the less efficient rules
and the uncompensated reference as diagnostics. This is not yet the
complete IGRF surface action. ``spectral_energy.py`` now accepts both
complete scalar self Grams without dropping reflected or current cross
terms; its finite scalar-harmonic map retains the exact weighted adjoint.
No partially constrained dynamic history has been launched.

``coupled_energy.py`` assembles the complete mass with independent FAC,
sheet and two free-potential states. Full scalar self energies and the
separately resolved harmonic continuation share the same physical traces
by exact knot insertion; current and potential cross terms are retained.
Its small dipole dynamic test checks positive rank and physical boundary
power, not full IGRF acceptance. ``harmonic_trace_check.py`` separately
checks the saved IGRF scalar/gradient moments and their integration
rules before those projection maps enter the full energy operator.

``coupled_work.py`` prepares the unchanged lower/upper load laws and
their full current/free-scalar work, with a separate block solver
preconditioner. ``coupled_dynamics.py`` uses it with the complete mass,
the saved steady state's actual source breakpoints, and explicit
controls from ``coupled-dynamic-controls-20261117.json``. It preserves
each expensive magnetic product, supports temporal-space refinement
without recomputing those products, and exports both scalar states and
their rates. ``coupled_time.py`` computes a temporally projected
exponential and its full-space defect; it is not claimed to solve the
complete ODE exactly. Completed refinements are immutable records;
read-only operator scratch is separate and regenerable. See the plan
for the distinction between temporal, spatial, quadrature and physical
validation. No partially statically constrained dynamics is introduced.

``igrf-composed-energy-and-mode-controls-20261116.json`` records the
subsequent full-scalar composition, corrected surface-work quadrature
and isolated four-thread native controls. ``current_energy_resolution.py``
checks highest retained current directions separately from the saved
state: their magnetic bandwidth is substantially larger. Common
harmonics agree after independent source refinement, ruling out source
quadrature as the cause of that particular energy deficit.

``shell_current.py`` tests a joined Poisson reconstruction of toroidal
magnetic energy using the unchanged FAC/sheet measures. It reuses
``SurfaceForm`` and ``BoundaryCurrent`` with an inspectable source
adjoint; no new state class or boundary load is introduced.
``current_energy_poisson.py`` compares the same current directions and
shells with the harmonic evidence. ``--radial-order`` instead integrates
the toroidal form through the gap, with a checkpoint after each sphere;
``--resume`` requires unchanged inputs, code and numerical controls.
``--poisson-tolerance`` uses the separately checked FFT/CG inverse of
that same Poisson equation, without retaining a large band factor.
The reusable ``shell_toroidal_form`` always uses that iterative inverse;
direct-factor comparisons are explicit diagnostics, not a fallback.

The shell-only cap trial now uses normalized reference-dipole
colatitude, with the unchanged IGRF physical metric and current
measures. ``toroidal_coordinate_check.py`` compares the old and new
source snapshots against exact dipole volume/sheet energies.
``toroidal_coordinate_comparison.py`` checks fixed IGRF shell fields
in a nonsingular whole-gap current norm; its shell-density differences
are not whole-gap error bounds. ``cap_current_energy_check.py`` uses
independent dipole current primitives and separated sphere Green
functions to diagnose remaining cap-current angular errors.
The cap scalar knots now follow the source's endpoint-clustered angle
rule, while the closed-chart knots remain unchanged. ``SurfaceForm``
owns those per-chart knots and one sparse joining/evaluation operation
shared by quadrature and scalar observations. No interface unknown or
derivative condition is introduced. The degree/order-56 dipole control
and the eighteen-direction IGRF refinement identify and resolve the
formerly slow cap convergence; see the current plan for numerical scope.
The matched whole-gap and dynamic controls must follow this correction;
no old radial uncertainty is transferred automatically.

``toroidal_operator_check.py`` verifies prepared full-current actions,
their physical gradient energy, complex/batched adjoints, retained
storage and release of preparation geometry. ``--integrate`` tests
their reusable radial sum. Its eight-shell report is a composition
and performance control, not adoption of that coarse quadrature.
The current steady state and both boundary-source operators are unchanged.
Each sphere records its actual residuals and independent field/work
checks. ``poisson_iteration_check.py`` compares against the direct
inverse; ``current-poisson-compact-controls-20261116.json`` records
three-radius mixed-current checks, memory costs and limitations.
``current_energy_resolution.py --all-families`` includes logarithmic
FACs, grazing residues, sheets and the saved state. Its own
``--radial-order`` observes poloidal gap-plus-ball energy at Chebyshev
radii. Angular and radial magnetic resolution must be checked together:
accurate Green quadrature does not certify the interpolated source.
The shell source reuses the lower boundary's logarithmic product rule,
using the exact interior-shell transformation of the same logarithm.
This is a current-energy control,
not yet a full-gap dynamic operator or a new accepted trajectory.
The independent analytic volume/sheet/logarithm tests are in
``tests/test_igrf_shell_current.py``.

``current_radial_check.py`` independently integrates the same physical
currents at fixed radii, then tests the saved interpolants and the
radial-flux/Ampere continuity identity. ``current_energy_quadrature.py``
instead holds the interpolant fixed and refines only its Green and
energy integration. Together these separate source aliasing from
integration error; their completed comparison is
``current-radial-refinement-comparison-20261116.json``. Current norms
refer to declared finite harmonic bands, not pointwise sheet values.
``closed_polynomial_radial_check.py`` supplies the separate analytic
dipole reference, now including the actual high meridional degrees.

``poloidal_current_refinement.py`` performs coordinated radial/angular
refinement with bounded memory. It stores only the tangential-DF
source needed by poloidal energy, preserving both raw physical samples
and their radial expansion. Its field/energy primitives share radial
Green kernels by harmonic degree; no physical current or cross term
is discarded. Source checkpoints are resumable with identical inputs.
``poloidal_radial_check.py`` independently observes that DF expansion
away from its interpolation nodes, with separately refined physical
source quadrature. It does not replace the radial/CF continuity checks.
``current_operator_check.py`` checks the reusable full-current source
and its adjoint against those saved samples before caching many shells.
All current coordinates remain available; identical cap profiles share
storage. Smaller source rules are explicit diagnostic choices, not
automatic approximations or fallbacks.
``toroidal_radial_comparison.py`` compares the full mixed toroidal forms
and their independent analytic benchmark, retaining signed changes
and distinguishing the saved state from other current directions.

``surface_resolvent.py`` is the isolated full-scalar self-energy
candidate based on the sphere Laplacian. ``fractional_igrf_check.py``
holds the saved trace fixed while refining the auxiliary space;
``fractional_surface_comparison.py`` compares identical physical tests
by exact knot insertion and its transpose. Refinement uses each chart's
actual spline basis; interval counts alone do not determine a field.
Non-nested knots fail explicitly rather than triggering a fit. The
existing lower/upper boundary refinement maps remain bit-for-bit
unchanged in ``actual-knot-refinement-equivalence-20261116.json``.
The manufactured references
remain in ``fractional_surface_check.py``. Same-state IGRF work now
converges where the coarse singular-kernel quadrature did not. This
candidate has not yet supplied an accepted dynamic trajectory, and
does not replace current, reflection or mutual terms.

``fractional_current_work.py`` returns that saved scalar work through
the exact refinement and physical-source adjoints to all current and
free-potential coordinates. It checks composition on the same trace,
not a new trajectory. Independent volume-field and adjoint tests of
the complete composition pass in the twenty-test report
``igrf-fractional-composed-tests-20261116.xml``. The initial near-zero
entrywise source check and its replacement by coefficient/physical
gradient norms are recorded separately; no physical operator changed.

The shared numerical regression run
``igrf-shared-energy-composed-tests-20261116.xml`` passes 575 tests,
including the explicit NumPy/JAX operator tests and independent
physical identities. Two warnings concern JUnit property metadata,
not numerical failures. This is code verification, not acceptance of
a new dynamic trajectory.

``poloidal_refinement_comparison.py`` separates common-band source
refinement, angular tails and Green/energy integration on the same
eighteen current directions. It also checks the zero-normal and
zero-total-scalar associated current fields, retaining their potential
liftings and cross energies. Two independent volume-integration tests
pass in ``igrf-poloidal-component-tests-20261116.xml``.
The completed ``poloidal-joint-refinement-comparison-20261116`` and
``poloidal-df-r256-offnode-20261116`` separate a decreasing angular
increment (7.25 to 1.83 percent) from much smaller source and energy
quadrature changes. These are same-current component checks; no new
dynamic trajectory or complete-model acceptance follows from them.

``interval-assembly-comparison-20261116.json`` preserves a verified
algebraic assembly acceleration and its slower rejected prototype.
The isolated faster copy supplied the completed 64-radius toroidal
control; the completed 32-radius control retains its original code.
The verified interval assembly is now installed in the active source.
Neither is a new accepted dynamic trajectory.
``current-toroidal-radial-comparison-20261116.json`` records the
nonmonotone mixed-form change and its independent analytic explanation:
the logarithmic current coordinate is a high-order remainder, not a
plain logarithm. Its conditioning does not change the physical space.
The follow-on ``current-toroidal-r64-comparison-20261116.json`` shows
the same mixed 32-to-64-node quadrature error in analytic dipole fields
and IGRF. ``closed_polynomial_radial_check.py --mixed --log-remainder``
keeps all polynomial/logarithm cross terms; individual self energies
alone had hidden this error. The 128-shell IGRF control uses the
verified compact inverse. Its running status is not an acceptance.

``fractional_surface_check.py`` is an isolated manufactured alternative
for the scalar self energies: exact sphere operator identities lead to
shifted surface Poisson integrals. It separates Galerkin-space error,
source quadrature and resolvent quadrature against independent analytic
Legendre energy sums. The auxiliary Laplacian retains the true sphere
gauge; no point Dirichlet condition, spectral clipping or fitted shift
is substituted. ``fractional-surface-energy-control-20261116.json``
records cusp/logarithmic-slope tests. This is not an adopted IGRF mass,
and does not omit any current or mutual term from the complete energy.

``potential-single-layer-controls-20261116.json`` records an isolated
fast-integration evaluation of the equivalent surface-curl/Coulomb
energy identity. It preserves smooth and logarithmic-interface
controls, both forward and transpose checks, external library commits
and an executable source archive. FMM3DBIE has not been added as a
PynaMIT dependency or substituted into a running solve. Its test sphere
patches are not the IGRF trial; the full matching surface action remains
to be completed. No clipping, smoothing or spectral floor is used.

``igrf-surface-energy-controls-20261116.json`` continues with the actual
saved IGRF state and geometry. It preserves both-boundary integrations,
upper current/potential cross terms and matrix-free trace/energy actions.
The polar integration triangles are noncollapsed, lie on the same
sphere and invert into the original field-line chart; they do not change
the physical scalar basis. Both current-tied and free traces remain.
Source scalars use their existing Poisson factor and source adjoint,
not a steady boundary-load elimination. Fine-mesh integrations agree
with independent finite-harmonic mixed pairings and expose the remaining
scalar self-energy tails. This does not yet establish a full-rank mass
or validate a new dynamic trajectory. Individual coefficient work and
its quadrature asymmetry are checked separately from total energy.

The reusable volume-current maps are in
``experiments/igrf/current_harmonics.py``. They keep the field-line
geometry, separable FAC profiles and exact forward/adjoint pair,
including logarithmic and independent sheet currents. The common
turning-point/grazing quadrature lives in ``shell_volume_rule``;
the older streaming calculation remains an independent observer.
``current_shell_operator_check.py`` and
``radial_current_operator_check.py`` compare the actual saved state,
an independent mixed direction, repeated application and the transpose.
The complete 64-shell source action uses about 1.82 GB of geometry/
profile arrays instead of a 312 GB dense map. Neither it nor the
finite-band radial energy kernel is the missing full scalar mass.

``current_voltage_spectrum.py`` now uses orthogonal projections onto
the actual nested spaces. Earlier coefficient-index slices incorrectly
treated the reorthogonalized grazing mode as unchanged by enrichment.
The corrected ``balanced-angle-nested-moment-ribbons-20261116`` and
``tail-angle-nested-moment-ribbons-20261116`` reports supersede those
partition labels, not the solved fields or complete reconstructed
voltages. Independent prescribed-field tests cover this distinction.

``coupled_volume_check.py`` uses the saved stable FAC/sheet coordinates
directly and contracts the state before radial-sphere integration.
The degree-12/24 continuity controls test independent radial current
samples and refine source quadrature separately. Their success is not
a substitute for the magnetic-energy or dynamic Faraday checks.

``coupled_magnetic_check.py`` reconstructs the same potential/current
field, including the lower ball, and compares direct volume energy
with Green's identity without omitting cross terms. Its independent
boundary projections and current samples test traces and Ampere's
law. The 12/24, 12/48 and 24/48 harmonic/radial controls are preserved
in ``matching-magnetic-comparison-20261116.json``. They separate radial
interpolation from the additional harmonic energy; the unresolved
tail and dynamic boundary-work identity remain open. Source snapshots
are in ``matching-magnetic-sources-20261116.tar.gz``.

The shared Hodge observer now contracts meridional coefficients first,
reusing repeated latitudes in bounded batches. Archived-source tests
verify identical values and both gradients, including arbitrary paths.
``factorized-hodge-equivalence-20261116.json`` records the numerical
and timing comparison. This is an exact evaluation optimization, not
a new trial space or changed coupled equation.

``normal_coordinate_check.py`` verifies the potential/zero-normal-current
energy decomposition on the same saved magnetic observations. It is an
exact coordinate change, with neither total normal trace clamped.
``source_pairings`` optionally uses DUCC adjoints on the unchanged
quadrature nodes; the degree-24 whole-observer comparison is 2.30 times
faster, with energy unchanged within ``1.5e-15`` relatively.
The observer option ``--harmonic-method ducc`` requires the optional
``ducc0`` package (tested with 0.41.0); direct sums remain the default.

``sheet_energy_check.py`` integrates the sheet--sheet toroidal sector
by its known spherical Green function. ``magnetic_convergence_check.py``
compares component spectra and adds only the exact sheet field above
the harmonic cutoff. All retained cross terms remain; missing volume
tails and their cross terms remain approximation errors. The degree
48-to-96 energy change falls from 0.446 to 0.00385 percent. The input
state is unchanged; this is not a new dynamic trajectory. Results are
in ``matching-energy-tail-comparison-20261116.json``; the source and
radial controls remain separate from harmonic-space increments.
``matching-energy-balanced-comparison-20261116.json`` additionally
increases all observer quadratures together at degree 96: energy
changes by ``1.7e-9`` and the sampled field by ``2.0e-8`` relatively.

``magnetic_action_check.py`` checks reusable radial energy blocks
against the saved volume integral and every mixed potential/current
term. ``source_synthesis`` is the verified adjoint of source pairings;
quadrature weights are not applied twice. The block action is a
portable NumPy/JAX ``LinearMap``; its source/Green preparation is CPU.
``matching-magnetic-energy-action-portable-20261116.json`` records
the numerical, timing, storage and full-trial rank checks.

``sheet_energy_action.py`` prepares complete and finite-band toroidal
forms for all 226 sheet coordinates. The addition theorem evaluates
the finite kernel without a point-by-harmonic-by-source array. The
three-rule report is
``matching-sheet-tail-action-balanced-comparison-20261116.json``.
These actions do not yet constitute the full dynamic mass. In
particular, the complete scalar trace self energy cannot be replaced
by an under-ranked harmonic observer. The exact Coulomb surface-work
route and its independent physical-kernel test are documented in
:ref:`igrf-validation-plan`; the matched full-state action remains open.

Earlier coordinated controls
-----------------------------

The following paragraphs retain earlier states and their limited scope.
Their results are preserved, but are not the current trajectory.

The preceding same-count controlled state is
``joined-angle-current-p48-cap40-20261116``. At unchanged current
count and all other numerical settings, its less restrictive polar
current space reduces the largest global cap CF mismatch from 91.2
to 11.5 microvolts. The cap RMS improves from 4.15 to 2.99 microvolts,
but the same thirty physical ribbons' RMS worsens from 0.464 to
0.538 microvolts. This is a useful partial attribution, **not a repair
of the whole ribbon discrepancy or a convergence demonstration**.
Its source snapshot, exact run recipe and signed observations are
recorded in the cause investigation. Independent finite-distance
interface checks approach the electric/current jump conditions,
without establishing exact limiting traces or full volume Faraday.

Whole-domain CF potential observations now supplement the selected
ribbons. The three coordinated states' cap RMS mismatches decrease
from 26.2955 to 9.40232 to 4.15218 microvolts, but sampled polar maxima
are larger (369.146, 168.674, 91.2079 microvolts). Only one common cap
gauge offset is removed. These are measured endpoint potentials, not
substituted fields or complete physical interface checks.

An independent tilted-dipole current control demonstrates a limitation
of the retained ``cos(a)**m`` cap envelope: geographic apex longitude
is not magnetic polar azimuth, so a smooth physical linear current
needs higher geographic Fourier modes with *linear*, not m-th-order,
polar vanishing. Increasing radial degree cannot repair the limiting
polar slope. A common polar envelope with angle polynomials removes
this restriction in the analytic control. The controlled angle-space
solve above tests that change, without explaining all of the residual.
See ``polar-current-space-control-20261116.json`` and the cause record.

The preceding coordinated solve and independent checks are
``joined-stable-balanced-p48-cap40-20261116`` and its ``-checks`` record.
Both are complete. Across ten fixed longitudes the largest of 30
ribbon defects decreases from 14.4351 to 3.28061 to 1.15681 microvolts
over three coordinated stages; the RMS decreases from 6.52477 to
1.17906 to 0.463728. The final lower/upper surface-loop maxima are
0.0100804/0.000043776 microvolts. Most, but not every, individual
probe improves. The solve meets its ``1e-10`` target in 727 seconds.
See the cause record and ``coordinated-boundary-comparison-20261116.json``
for exact scopes, normalized errors and quadrature uncertainties.
Geometry and other approximation controls remain separate; this is
not dynamic, volume-Faraday or full magnetic-energy acceptance.
The completed same-state geometry controls explain up to 0.445
microvolts on the nine checked ribbons, improving some and worsening
others. The worst original ribbon still has about 0.979 microvolts
after independent retracing. These observations do not change the
solved geometry or fields. The bounded, fixed-space tighter-iteration
control has also completed, meeting ``1e-11``. Its ribbons change by
at most 0.166214 microvolts; the maximum becomes 1.26107 microvolts,
so extra iterations do not remove the remaining physical discrepancy.
The cause record separates these measurements and their exact states.

The earlier fixed-space solve and independent checks are
``joined-stable-current-p32-m40-20261116`` and its ``-checks`` record.
Both have completed, but full validation remains incomplete.
The largest physical ribbon error falls from 74.7 to 11.3 microvolts;
all six checked ribbons improve. Lower/upper surface-loop maxima are
21.4/0.172 microvolts, with negligible path-quadrature changes.
The solve reaches ``1.41004e-10``, just above its requested ``1e-10``;
the first-to-final cycle changes ribbons by up to 0.744 microvolts.
Thus numerical conditioning accounted for a substantial discrepancy,
but the remaining scalar/current approximation is not yet certified.
``current_basis.py`` now represents the complete
6,117-dimensional balanced current space directly. Cap numerators use
stable orthogonal recurrences, with their actual grazing residues kept
in the tied interface sources. Closed logarithms are orthogonalized
against the retained regular polynomials. The physical span, current
balance, load laws and boundary resolutions are unchanged.

The complete current preconditioner uses both boundary source maps;
it no longer imports historical nested border factors. Independent
observers evaluate the same stable functions directly, without an
ill-conditioned conversion back to old coefficients. All 35 focused
coordinate/source/work tests pass, including high-precision cap
polynomials, actual interface residues, both boundary fields and
adjoints, the exact isotropic dipole current metric, and independent
volume/log/sheet flux integration. These tests support the repair;
they are not a coupled Faraday or dynamic acceptance. The broader
89-test source/scalar/equation set also passes. The solve started
from the preceding completed state. Its changed coordinate norm must
not be compared numerically with the older residual norm; the fixed
physical paths and current checks remain the comparison.

``lower_surface_closure.py --coupled-solve`` now permits a conditional
refinement of only the saved lower scalar. It preserves FACs, sheets,
both source inverses and every upper-boundary array exactly, and reuses
``SurfaceForm`` rather than introducing another assembly. Forty tests
pass, including an analytic cancellation on independent points and
exact preservation of the frozen arrays. The completed
``joined-stable-lower-k192-20261116`` doubles lower scalar intervals
from 96 to 192 at unchanged order 56/degree five and source quadrature.
The same physical observer finds a 45.7-fold reduction in the largest
lower surface loop, from 21.3641 to 0.467910 microvolts. Ribbons change
by at most 0.0526 microvolts: their largest error remains 11.35
microvolts. Thus the surface-curl error is strongly scalar-resolution
dependent, whereas this refinement does not explain the remaining
field-line compatibility error. This is explicitly not a new coupled
equilibrium: current work must subsequently be re-solved.

That re-solve, ``joined-stable-recoupled-k192-20261116``, and its
independent observer have now completed. The final relative work is
``1.18294e-10`` (cycle limit, not the ``1e-10`` target). Lower/upper
loop maxima are 0.413631/0.160157 microvolts, and the largest ribbon is
10.5387 microvolts. Recoupling retains the surface-curl improvement but
does not remove endpoint incompatibility. This steady boundary result
does not establish dynamic or magnetic volume-energy acceptance.

``coupled_voltage_check.py`` observes both full electric Hodge fields
on a saved boundary state, then keeps CF, DF and reconstruction-error
contributions separate on the same ribbons. On the fixed-current
192-interval state, the worst -11.3526-microvolt ribbon splits into
-11.4031 microvolts of CF endpoint mismatch, +0.050746 of DF, and
-0.000209 of reconstruction error. Across all six ribbons the latter
is at most 0.007114 microvolts. Thus the remaining defect is primarily
endpoint-potential compatibility, not unresolved rotational E.
Its optional current tests pair the observed parts with retained and
extended physical FAC/sheet directions without modifying the state.
Twenty-one tests pass, including analytic Hodge recovery, complete
source-work pairings, signs, source means and independent gauges.
The original observation and work-extension sources are preserved in
``coupled-voltage-sources-20261116.tar.gz`` and
``coupled-voltage-work-sources-20261116.tar.gz``.

The extended tests find their largest CF moments just beyond the
retained current cutoffs: closed degree 33, cap degrees 26/27, and
sheet longitude order 33. A coordinated refinement is now supported
by an exact nested warm start in ``CurrentBasis.project``. Within one
coordinate family it retains
physical currents, residues, logarithms and sheets instead of padding
orthogonal coefficients. Twenty-seven basis tests and the broader
162-test source/current/error-budget suite pass. The completed
``joined-stable-balanced-p40-cap32-20261116`` enlarges closed and
cap/sheet currents together with the upper scalar. It reaches its
``1e-10`` target in 439 seconds. The largest independent ribbon drops
from 10.5387 to 1.98451 microvolts, with five of six ribbons improving.
One smaller closed ribbon and the lower-loop maximum worsen, so this
is not uniform convergence. Upper loops fall to 0.000879501 microvolts
and current conservation remains essentially unchanged. No boundary
law or forcing is altered. Broader longitude checks and decomposition
on this exact new state remain necessary; see the cause investigation
for signed values, path quadrature errors and the source snapshot.

The broader eight-longitude comparison is now complete: 20 of 24
ribbons improve, RMS decreases from 6.38810 to 1.20543 microvolts,
and the maximum from 14.4351 to 3.28061. All closed ribbons and upper
surface loops improve, but most lower surface loops worsen slightly.
The new electric decomposition still locates the ribbon residual in
endpoint potentials; extended tests peak just beyond the new closed
and cap cutoffs. A further coordinated stage raises current, source,
scalar and logarithmic orders, retaining the geometry and boundary
laws. Its exact settings and remaining limitations are recorded in
``cause_investigation_2026-11-13.rst``. That stage is now complete, with
the physical comparisons summarized above, but not full acceptance.

``joined-all-current-logarithmic-r240-p32-m40-20261115`` and its independent
observer have completed. This fixed-resolution comparison treats polynomial and log
closed currents together in its Poisson inverse and uses right
preconditioning, retaining every equation and physical space. Eighty
focused tests pass, including independent polynomial/log energy and
coordinate-map checks. This is not a new physical approximation or a
full physical convergence result. The preceding 60-direction run reduced
the checked work residual from ``3.93e-6`` to ``1.26e-8`` in three
cycles. Its checkpoints are preserved under
``joined-all-current-logarithmic-p32-m40-20261115.parts``. The new run
resumed cycle three and changed only the Krylov restart length to 240,
not any spatial resolution. It reached ``5.70e-9`` rather than the requested
``1e-9`` work residual. The largest independently measured ribbon defect
fell from 7.04 mV in the preceding overlap attempt to 74.7 microvolts;
the two closed ribbons are now -3.68/-0.991 microvolts. One cap ribbon
worsened, so this is not uniform improvement. Source-current conservation
and path quadrature remain much more accurate than those residuals.
Sources are archived in
``all-current-logarithmic-inverse-sources-20261115.tar.gz``; see the
cause record for exact scope and the failed preceding attempt.

``cap-current-coordinate-check-20261115.json`` records a separate
coordinate-conditioning test, including executable reproduction code
and a 100-digit analytic-moment reference. The actual high-order bounded
cap columns are nearly dependent. A stable orthogonal basis represents
the same polynomial space accurately, without truncation or refinement;
it has now been substituted into the completed comparison above.
Its measured improvement does not account for every remaining ribbon.

``joined-all-current-overlap-p32-m40-20261115`` and its independent
observer have completed, but the current solve **did not converge**.
Its scaled work residual is ``3.71e-5`` versus the requested ``1e-9``.
The same state's largest cap ribbon is 7.04 mV, with closed ribbons
of +3.88/-0.358 mV. Path quadrature is resolved; surface-loop errors
and current-continuity defects are much smaller. This is not an
accepted equilibrium or a coupled confirmation of the earlier isolated
improvement. The cause record gives the measurements and the remaining
algebraic/representation distinction.

This run frees the
5,269 saved regular/logarithmic FAC and sheet coordinates plus 848
previously omitted closed modes. Both lower and upper scalar responses
are solved on every action. The lower scalar has 96 intervals,
Fourier order 56 and degree five; the upper has 96/36/five. Their source
inverses retain the preceding degree-seven rules. No physical source,
cross work, interface lifting or current equation is removed. The
historical factor and the closed Poisson metric only precondition the
new, fully evaluated operator.

The first ``joined-all-current-p32-m40-20261115`` attempt prepared in
287 seconds and applied complete current work in about 2.6 seconds.
Its split old/new closed-current preconditioner plateaued between
``3.93e-6`` and ``7.23e-6``. That worker was stopped after preserving
five complete cycles; its ``termination.json`` records the decision.
The replacement resumed the best saved cycle with an overlapping inverse
that treats old and new closed modes together. Equations, coordinate
scales, physical spaces and loads were unchanged. That preconditioner
did not improve the checked residual. The independent observer then
checked the exact final state; no full Faraday or energy acceptance is
claimed. Both versions are
archived in ``all-current-cached-sources-20261115.tar.gz`` and
``all-current-overlap-sources-20261115.tar.gz``. Neither changed the
numerical dependencies of the older, separate native-potential run.
The 78 focused source/work/scalar tests and 242 independent-equation
tests pass. An analytic common-voltage test distinguishes surface curl
from endpoint compatibility; a separate dipole control recovers the
Hall-eliminated grazing resistance and records polynomial/logarithmic
current conditioning. These validate identities, not the failed solve.

The conditional lower-surface controls now separate surface curl from
closed-line endpoint compatibility. The latter is dominated by voltage
moments outside the current trial's degree-24/order-36 cutoffs, verified
on the physical ribbons in
``joined-lower-surface-ribbon-spectrum-20261115``. Refining boundary
potentials alone therefore cannot certify convergence of this residual.
See the cause record for the signed attribution and its uncertainty;
the control is not a new coupled equilibrium.

``joined-closed-p32-m40-joint-20261115`` is the coordinated closed-current
control: all 2673 regular closed FAC coefficients are free, with the
lower scalar readjusted on every action. The degree is in normalized
apex radius, not spherical-harmonic degree. The source and free-scalar
spaces retain the preceding 192/96 intervals and longitude orders
64/56. Nine focused tests verify cached/streaming equivalence, both
Hall signs, physical adjoints, a manufactured joint solve, and the
preconditioner's exact uniform-isotropic dipole limit. Sixty-five
related surface/current-work tests pass. The solve and independent
``-checks`` have now completed: closed-line voltage RMS falls from
25.403 to 2.788 microvolts, and both fixed ribbons improve. However,
the unreleased cap-current equations worsen. The ``-partition`` record
separates these effects and the remaining omitted current bands. This
is useful causal evidence, not a complete new magnetic equilibrium.
The next coupled solve must release cap/sheet currents and both
boundary scalar responses; further closed-only refinement is not a
complete repair. The original sources are preserved in
``joined-closed-current-cached-sources-20261115.tar.gz``.

The completed ``joined-boundary-refined-preparation-20261115`` carries
the successful conditional boundary refinements into a 33,404-coordinate
coupled problem. ``joined-boundary-refined-solve-20261115`` has completed
after 32,378 seconds, retaining every FAC/sheet mode and evaluating
complete physical work. It reached ``3.03419e-10``, not its requested
``1e-12``. Its final state still needs independent path checks; the
joined free-scalar results above do not validate this different state.
The saved lower block only accelerates convergence. See the cause
record for provenance, coordinate-conversion checks and the 179-test
setup verification.

``observe_steady_iterate.py --electric-only`` can inspect a completed
checkpoint while the solve continues. It checks saved CF/DF electric
fields on the same paths, without claiming independent magnetic
reconstruction. The first refined iterate retains a roughly
60-microvolt cap ribbon and changes the paths negligibly; its work
residual has not converged. The cause record gives the separate path
quadrature control and the 14-test observer verification.

The independent steady-voltage reference has also been re-solved on
this exact geometry. Its quadrature control changes path voltages by
only 7.20 nanovolts. The completed 32-to-64-interval spatial control
reduces the largest finite-patch current defect from ``1.20e-4`` to
``3.14e-5`` in the stated perimeter-current normalization; individual
interface checks are not uniformly improving. Some common endpoint
voltages change by 0.53 mV, but the reference changes by only 1.63
microvolts on the worst 405-microvolt magnetic ribbon. The cause record
separates those errors and the fixed-current boundary improvements.
These references are not new magnetic equilibria or dynamic acceptance.
It also identifies the observer-degree fixes; no active solve source
was changed.

``joined-independent-current-interfaces-20261115`` compares the old
magnetic FACs with the new voltage references on finite physical
patches, including the separating sheets. Resolved closed-patch
currents still differ by 0.23--0.54%, beyond the measured reference
sensitivity. Cap and sheet-crossing comparisons remain limited by
the reference's own spatial error. These controls explain why a
fixed-current potential improvement alone cannot validate the model.

The earlier coupled solution is ``joined-refined-solve-20261114``;
its independent ``joined-refined-validation-20261114`` has completed.
Its fresh work residual is ``5.50273e-10`` and its maximum cap ribbon
is 0.404644 mV. The newer fixed-current upper controls on 15 November
demonstrate meridional potential-space convergence: maximum circulation
falls from 316.5 to 17.5 to 0.224 microvolts for 24/48/96 intervals.
Work-quadrature refinement does not explain that reduction; the electric
interface jump converges too. These are boundary-isolation controls,
not new coupled solutions. The cause record gives the full table,
signed ribbon attribution, commands, qualifications and remaining gates.

The same-space lower control ``joined-lower-closure-20261115`` reduces
its scaled work norm by about eight orders of magnitude, but the largest
lower circulation changes from 308.754 to 326.522 microvolts. Its fresh
work agrees with the coupled audit. More accurate solution of that
existing block is therefore not sufficient. The nested cap control
``joined-lower-cap-refined-20261115`` lowers its maximum cap circulation
to 29.539 microvolts; the coarser ``joined-lower-cap-native-20261115``
gives 1164.477 microvolts. These are three fixed-current potential
resolutions, not three coupled trajectories. The independent
``joined-lower-circulation-spectrum-20261115`` attributes the large
cap defect mainly to retained longitude modes. The completed
``joined-lower-work-quadrature-20261115`` and its sensitivity check
find effects far below this circulation. The combined evidence is in
``joined-boundary-space-isolation-20261115``; all coupled equations,
magnetic energy and dynamics still need to follow these controls.

The following paragraphs describe the preceding preparations and runs.

The corrected same-space solve and its independent validation have
finished. ``corrected-source-solve-20261114`` retains 19,824 coordinates;
its fresh work residual is ``4.04902e-10``, not the requested ``1e-13``.
``corrected-source-validation-20261114`` reports maximum cap-ribbon,
lower-loop and upper-loop errors of 0.729416, 0.320744 and 0.532503 mV.
Compared with the independently re-evaluated seed, the boundary loops
improve but the worst ribbon worsens. This is not full convergence.

The next preparation is ``joined-refined-geometry-20261114``. It uses
the verified angle/along-line/longitude geometry orders 32/24/80 and
one continuous upper spline/Fourier scalar trace: 24 intervals,
spline degree 5 and longitude order 36. The upper scalar is continuous
across grazing; its transverse derivatives are independent. The pole
conditions and one scalar gauge remove no magnetic field. There is
no mixed SH/regional coordinate inversion. The diagonal identity map
is stored as a vector rather than a dense matrix.

``joined_steady_prepare.py`` rebalances current coordinates using only
the bounded constant-alpha direction and rebuilds their tied potential
liftings. Singular-current residues and sheet coefficients are retained.
The normalized net-current error is ``2.39e-17``. Both source inverses,
physical boundary work, field observation and magnetic-energy evaluation
use the same geometry. No old work or energy is inherited. The upper
trace has 4,016 coefficients (2,244 previously); the total is 21,596.
This preparation is an initial guess, **not a coupled equilibrium**.

``joined-refined-upper-check-20261114`` independently checks that
prepared upper block. Superposition, fresh evaluation and physical
power agree to ``8.23e-16``, ``2.57e-15`` and ``1.38e-15``, respectively,
in the recorded physical-contribution normalizations. Upper equilibrium
is ``2.86e-13`` relative to its separate forcing contributions, or
``6.17e-13`` relative to the drive-only work. These controls establish
stable assembly; they do not establish ribbon or dynamic convergence.

The completed coupled run is ``joined-refined-solve-20261114``. It uses static
condensation of the upper weighted-Poisson block: each correction solves
that boundary equation, while the coupled iteration determines currents
and lower potentials. This is exact block elimination of the selected
steady equations, **not** an additional constraint on dynamics. Every
upper coefficient is saved, and fresh upper work is checked separately.
The old factorization is used only on matching retained axes as an
approximate preconditioner; its geometry defines no physical action.
The numerical target is ``1e-12`` with at most eight corrections for
this bounded comparison, not a physical-acceptance threshold.

After the solve, ``joined-refined-validation-20261114`` completed
automatically on the prepared and re-solved states using independent
Green boundary fields, current balances, loops and ribbons. All paths
and flux rules split at both boundaries' scalar knots; upper knots are
converted from chart angle to the path's mu coordinate. The energy
continuation uses the same scalar gradients and knot-split auxiliary
sources, including interface line terms. Full magnetic-energy assembly
and matching dynamics have not yet been rerun.

The post-solve observer also runs ``potential_trace_check`` on the
prepared and corrected free potentials together, at degrees 24/48/72
with order 12 and 256 longitudes (independent observation rule 14/272).
It preserves both sets of scalar/gradient harmonic coefficients and
their cross-energy Gram matrices. Completion requires these checks
as well as the physical paths; ``full_model_accepted`` remains false.
These free-potential bounds are not substitutes for current energy
or dynamic Faraday checks on a matching trajectory.

Numerical sources before this change are preserved in
``pre-joined-upper-sources-20261114.tar.gz``; the adopted sources are in
``joined-refined-active-sources-20261114.tar.gz``. Reports record exact
geometry and state hashes. Do not relabel an old energy or trajectory
as belonging to the new geometry.

Boundary traces versus harmonic continuation
---------------------------------------------

``potential_trace_check.py`` holds a saved physical field fixed and
checks the free lower jump and upper scalar independently of the work
matrix. Scalar-value moments check the gradient projection; a finer
quadrature measures the actual tangential-field error. Harmonic degree
and integration accuracy are separate controls. The output explicitly
excludes tied potentials, FAC energy and coupled dynamic acceptance.
For a continuous boundary scalar f, both projections must give

.. math::

   c_{\ell m} = \frac{\int_{S_r} Y_{\ell m} f\,dS}{r^2 N_{\ell m}}
   = \frac{\int_{S_r}\nabla_S Y_{\ell m}\cdot\nabla_S f\,dS}
          {\ell(\ell+1)N_{\ell m}},\qquad \ell\geq 1.

Here ``N_lm = integral Y_lm^2 dOmega``. This follows from the spherical
harmonic eigenvalue and integration by parts, with consistent traces
across regional interfaces; it is not an extra physical boundary law.
See the `NIST harmonic definitions and orthogonality
<https://dlmf.nist.gov/14.30>`_. The magnetic Gram matrices below use
the experiment's nondimensional units (energy is half the Gram
quadratic form), not joules.

For the prepared joined upper potential, the ``q8`` and ``q12`` reports
``joined-upper-trace-check-*-20261114`` agree. The finer rule gives
scalar-versus-gradient projection error ``3.65e-13``. Tangential L2
errors at harmonic degrees 24, 48 and 72 are respectively 0.0342%,
0.0116% and 0.00636%. The conditional upper free-energy tail bound
at degree 72 is ``1.17e-10`` relative to retained energy. This is a
bound for this particular field, subject to quadrature uncertainty,
not an operator-norm bound over every trial direction or magnetic rate.
No boundary law, coefficient or running solve was changed by the check.

The lower control exposed quadrature aliasing, distinct from physical
SH truncation. With the native panels alone, the ``q8`` projection and
independent scalar moments disagreed by ``1.89e-3``; ``q12`` reduced this
to ``1.73e-7``. On the same IGRF geometry, projecting an exact degree-one
field into degree 72 produced spurious higher modes up to ``6.64e-4``
in relative gradient norm. Increasing quadrature order from 8 to 16
reduced those artificial modes to ``1.21e-12``. No interface singularity
or new equation is involved in that manufactured counterexample.

``potential_trace_quadrature`` now retains every native knot and splits
only panels too wide in chart angle to resolve the harmonic test
functions. Uniform mu panels can be wide near a pole. The same physical
scalar, gradient and trial coordinates are retained; no high modes are
filtered and no physical resolution is added. For the degree-one control,
each region needs 21 rather than 16 integration panels at order 8.
Projection and observation still use independent integration orders
and longitude counts. Their refinement, not the panel estimate alone,
establishes numerical accuracy.

For the actual prepared lower field, the repaired ``panel-q8`` check
reduces scalar-versus-gradient disagreement to ``1.10e-10``, with the
same physical field, harmonic cutoff, Gauss order and longitude count
as the original ``q8`` control. The degree-72 free-energy Gram differs
from the original finer ``q12`` control by less than ``2e-14`` relative.
This is an integration repair, not a new fit to the boundary field.
The repaired ``panel-q12`` repeat reduces projection disagreement
further to ``2.96e-13``. Its projected gradient differs from ``panel-q8``
by ``1.12e-10`` relative, and their free-energy Grams agree to
``3.51e-14`` relative. The unchanged-field tangential errors at degrees
24/48/72 are 0.946%/0.407%/0.245%. These are now clearly separated from
the much smaller quadrature error. Reports are
``joined-lower-trace-check-panel-q8-20261114`` and
``joined-lower-trace-check-panel-q12-20261114``. The final source snapshot
is ``potential-trace-repair-sources-20261114.tar.gz``.

This repair concerns magnetic continuation and its energy pairings.
The coupled steady work action does not use this harmonic projection,
so it cannot by itself cure a nonzero steady ribbon circulation. The
refined lower ``q12`` field has a degree-72 tangential tail of 0.245%,
separate from its much smaller projection-quadrature error. Its
conditional free-energy tail bound is ``1.32e-7`` relative to retained
energy. Full current energy and potential/current cross terms are not
certified by this small free-potential tail.

The coherence contract is one scalar trace and one magnetic field.
With ``b=grad(psi)``, ``chi=psi_gap(a)-psi_ball(a)`` and
``U=psi_gap(R)``, the solid-harmonic continuation satisfies

.. math::

   R B_{\mathrm{cf}}(R)=U,\qquad
   a\left(B_{\mathrm{cf}}(a)-B_r(a)/\ell\right)=\chi.

These identities apply to the potential correction. The particular
current field must also be added, and its upper CF scalar subtracted
from the desired total upper scalar. The lower jump, total upper trace
and gap-plus-ball energy then refer to the same field. A truncated
SH observer is an approximation to these traces, not their definition.
Source-integrated free energies do not make truncated current cross
terms exact; those remain separate checks.

For a projected scalar through degree L, the unresolved surface
gradient norm bounds its free magnetic Gram tail by ``a/(2L+3)``
for the lower jump, or ``R/(L+2)`` for the upper regular field.
The audit records the signed unresolved norm rather than clipping
negative quadrature errors. Independent harmonic tests verify the
radius factors, mixed-field energy and both bounds.

Ionospheric labels are a natural common description of connected
segments, but do not identify the two endpoint field values. An upper
scalar pulled back to a footpoint keeps its independent amplitude;
its covector satisfies ``J_I.T grad_I(U_pullback)=J_M.T grad_M(U)``.
The code checks that identity on both legs. Its work-conjugate current
also carries the surface-area Jacobian: this preserves boundary power,
whereas copying vector components or mapping both factors as covectors
does not. In a dipole, ionospheric
distance from the separator is quadratic in upper latitude near
grazing. Consequently a smooth upper trace need not be smooth in
ordinary footpoint latitude. Using footpoint labels must retain this
Jacobian and regularity; forcing both endpoints into the same smooth
lower-latitude polynomial space would be an additional approximation.

The active commands, using the documented validation environment, are::

    python "$validation_dir/corrected_steady_solve.py" \
        --steady "$validation_dir/joined-refined-geometry-20261114.npz" \
        --preconditioner "$validation_dir/cap-current-p24-m32-log32-solve-20261113-joint-preconditioner.json" \
        --iterations 8 --tolerance 1e-12 \
        --output "$validation_dir/joined-refined-solve-20261114.json"
    python "$validation_dir/steady_validation.py" \
        --steady "$validation_dir/joined-refined-solve-20261114.npz" \
        --parent "$validation_dir/joined-refined-geometry-20261114.npz" \
        --workers 3 --output "$validation_dir/joined-refined-validation-20261114.json"

The upper source action avoids rebuilding thousands of unit-current
fields. Direct surface integrals verify its full cross-work, reciprocity,
passivity and affine drive at spline degrees three and seven. Free
potential tests are paired directly with the physical electric field;
they are not restricted to the auxiliary electric Hodge space. Source
hashes and every physical action are checkpointed, and a fresh final
work evaluation checks the predicted residual. Details and commands
are in ``cause_investigation_2026-11-13.rst``.

The completed starting candidate's old-operator work residual is
``1.46914e-10``. Its previous independent maximum cap-ribbon,
lower-loop and upper-loop errors were 0.568086, 0.604323 and
0.985722 mV. Those numbers are a baseline, not validation of the
repaired operator.

``observe_steady_iterate.py`` now observes the source-work checkpoints
directly: it freezes the recorded coefficients, combines the driven
seed with homogeneous directions, and calls the same independent
physical-path checker as final validation. It does not rebuild a
sample-factor observer or impose conjugacy. State coefficients use
the solver's contraction order; quadratic powers are not combined as
though they were affine fields. The earlier factor-based observer is
preserved in ``pre-source-iterate-observer-20261114.tar.gz`` for its
historical reports. The running solver imports neither observer.

``corrected-source-step5-observations-20261114`` is the completed
independent check of the first five corrections. Its worst lower and
upper physical-loop errors decrease from 0.604/0.986 to 0.273/0.430 mV,
but the worst cap ribbon changes from 0.568 to 0.596 mV. Eleven cap
ribbons improve and five worsen. Its closed-line CF-voltage RMS changes
from 22.7 to 24.9 microvolts despite a smaller predicted work residual.
These are independent Green-field observations on the existing cached
geometry, not a converged equilibrium or independent tracing check.

``corrected-source-ribbon-geometry-20261114`` supplies that tracing
check for four critical cap arcs, on the seed and frozen corrections
5 and 14. Tightening the direct tracer is negligible here; interpolation
of its cached path tangents is not. At correction 14, retracing changes
the two sensitive ribbon residuals from 0.689/0.0749 to 0.763/0.542 mV.
It therefore does not remove the mapping defect. The change is nearly
constant across the three states and comes mainly from tangents, not
shifted-point field evaluation. Changing only the background direction
in the load is recorded separately and is not adopted as a physical fix.
The ``-q48-`` repeat changes the two sensitive ribbon voltages by less
than ``1.1e-10`` V compared with source order 32; the attribution is
stable under this independent source-quadrature refinement.

``corrected-geometry-refinement-20261114`` reproduces the old error
at the same geometry resolution, then reduces the critical-arc position
error from 1.23 m to 6.4 mm by increasing longitude samples 56 to 80.
Increasing meridional/along-line orders 24/16 to 32/24 additionally
improves the sampled polar geometry. No physical modes are added.
``corrected-geometry-tangent-bias-20261114`` holds the directly observed
fields fixed: the largest tangent-only voltage bias on these arcs drops
from 468 to 0.364 microvolts. This does not bound the effect of changing
geometry in the coupled solve. Any adoption must rebuild sources,
boundary work, interface traces and energy on the same new geometry.

Artifact retention and recovery
-------------------------------

Completed volume preparations retain their final ``.npz`` coefficient
archive, ``.json`` report and ``.parts/inputs.json`` provenance. Their
raw ``.parts/sphere-NNN.npy`` samples are restart caches, not additional
scientific results. On 14 November these caches were checked entry by
entry against the retained coefficients using the producer's radial
DCT-II before removal. The audit and exact removal receipt are
``radial-cache-cleanup-20261114.json`` and
``radial-cache-removal-20261114.json``. They record hashes, numerical
comparison errors, deleted paths and byte counts. Incomplete preparations
without a complete retained archive are not eligible for this cleanup.
The completed audit removed 624 files from 20 preparations (24.78 GiB);
the forward transform comparison was exactly equal for every entry.
All 80 provenance inputs of the running solve and interim observer
remain present, with unchanged numerical source hashes. A separate
``unused-git-pack-cleanup-20261114.json`` records 4.20 GiB of unopened
temporary packs explicitly identified as garbage by Git; indexed
history was preserved.
``unused-git-pack-cleanup-geometry-20261114.json`` records a further
19.21 GiB of verified unopened Git garbage packs removed during the
geometry audit. No indexed history or validation evidence was removed.

The transform is invertible: for a retained coefficient block ``c`` with
radial order ``n`` on axis zero, the original sphere samples are::

    from scipy.fft import idct

    transformed = c.copy()
    transformed[0] *= 2
    samples = idct(n * transformed, type=2, axis=0)

Recover harmonic blocks separately when the full array is large. These
are the original Gauss--Chebyshev radial nodes, in stored order; recovery
is numerical to floating-point precision, not a promise of identical
file bytes. No physical state, final coefficient archive, source snapshot,
failure diagnostic or active solver/preconditioner input was removed.

Consolidation after the corrected baseline
--------------------------------------------

The numerical sources of the active solve stay fixed until its
checkpoint and independent observations are preserved. Subsequent
consolidation should keep four visible scientific roles:

* Physical coordinates: FAC, separating-sheet and free-potential
  coefficients, with their units and interface traces.
* Geometry and numerical preparation: joined charts, quadrature,
  source maps and reusable Poisson factorizations. Reuse the common
  surface solver, but retain distinct physical upper/lower sources.
* Boundary calculation: reconstruct currents and magnetic traces,
  apply the explicit physical load, and evaluate its matching work.
* Evolution and validation: magnetic-energy dynamics and independent
  Green, ribbon, current and energy observations on one saved state.

Avoid moving all experimental paths into production. The current
historical preconditioner chain is not a permanent public API; a
production preconditioner should be buildable from the chosen problem
without reproducing past experiments. Keep physical-space resolution,
inverse accuracy and quadrature accuracy distinguishable, but provide
tested coordinated defaults instead of exposing every diagnostic
knob in the ordinary workflow. Numerical equivalence to the saved
baseline and independent physical checks are prerequisites for
adopting each consolidation. Reusing a factorization must not silently
change its geometry, metric, quadrature, degree or interface traces.

Earlier completed comparisons
-----------------------------

The preceding candidate is ``cap-meridional-k4-solve-20261113-joint.npz``.
Its solve and independent checks have finished. Lower/upper loop
errors change from 0.262/0.178 to 0.132/0.175 mV, but the worst ribbon
changes from 0.670 to 0.911 mV. The targeted omitted potential test is
resolved; the original ribbon discrepancy is not. The work residual is
``5.67363e-12``, above the requested ``1e-13`` after twenty corrections.

``cap-meridional-endpoint-attribution-20261113.json`` explains the
worsening on the worst ribbon: upper-total-minus-lower-CF remains about
-0.784 mV, while minus-lower-DF changes from +0.117 to -0.129 mV.
Reconstruction contributes only -0.00190/+0.00139 mV. The previous
smaller total benefited from cancellation. Upper circulation remains
nonzero; this is not yet a pure CF-to-CF mapping defect. Reproduce the
attribution without new Green integrals or a solve::

    validation_dir=docs/validation/igrf_interface_transmission_2026-10-24
    python "$validation_dir/boundary_error_budget.py" \
      --endpoint-attribution "$validation_dir/cap-meridional-k4-solve-20261113-validation.json" \
      --output /private/tmp/cap-meridional-endpoint-attribution.json

All original fields and work audits are immutable inputs. Only a new
23-KB attribution report is written. No dynamic trajectory or matching
full magnetic-energy validation has been completed.

The completed two-boundary separation is
``cap-meridional-mapping-attribution-20261113.json/.npz``. On that
worst final ribbon, CF mismatch contributes -0.754233 mV, upper DF
-0.029880 mV, minus lower DF -0.129150 mV, and the reconstruction
remainders +0.002181 mV. Of the CF mismatch, -0.739738 mV (98.1%)
lies at chart-longitude orders 25--32, above the cap-current cutoff 24.
Retained orders contribute only -0.007489 mV. This uses physical
gradient metrics, not Fourier filtering of Cartesian vector components.

Mean-free bounded current tests independently detect content immediately
beyond cap degree/order 20/24. For tested retained degrees 4--20/orders
0--24 the maximum normalized CF voltage is 0.000646 mV; added degree
and order directions reach 0.028673 and 0.066358 mV. These use a
source-flux L2 norm, not a ribbon voltage or full work-residual norm.
Knot-split integration and observer/interpolation controls support the
separation. They do not prove full convergence or eliminate the remaining
rotational fields. The next comparison should extend currents and
compatible potentials together, not only lower cap potentials.

The original upper samples come from the hash-checked rectangular
work factors; no new Green integrals or coupled solve are needed::

    python "$validation_dir/upper_chart_hodge.py" \
      --validation "$validation_dir/cap-meridional-k4-solve-20261113-validation.json" \
      --samples "$validation_dir/cap-meridional-upper-hodge-20261113.json" \
      --intervals 96 128 --longitude-degree 56 --quadrature-order 12 \
      --interpolation-order 12 --current-tests 48 32 --current-quadrature 10 \
      --output /private/tmp/cap-meridional-mapping-attribution.json

``upper_chart_hodge.py`` reuses ``closed_hodge_check.py``'s surface
Poisson solve on two upper charts; the default four-chart lower
calculation is unchanged. ``cap-meridional-mapping-separation-i8-20261113``
controls interpolation; ``cap-meridional-cf-current-tests-q6-20261113``
and ``-q10-`` control moment integration. All are fixed-state diagnostics.
The complete signed budgets, normalizations, scope and limitations are
documented in ``docs/source/igrf_validation.rst``.
The focused regression suite passes 452 NumPy tests, with nine further
JAX work-factor checks. Ruff and strict Sphinx dummy builds pass.
These verify the diagnostic and reusable numerical paths, not full
physical acceptance of the experimental model.

The global-SH split and initial physical-latitude interpolation controls
are **superseded diagnostic attempts**, not evidence of a changed model.
The latter was ill-conditioned near grazing; native-coordinate
interpolation fixes it and has a regression test. Original sources are
in ``upper-hodge-harmonic-control-sources-20261113.tar.gz``,
``upper-chart-angle-interpolation-sources-20261113.tar.gz``,
``upper-native-hodge-producers-20261113.tar.gz`` and
``upper-mapping-separation-producers-20261113.tar.gz``. Preserve their
original hashes and results instead of silently relabelling old reports.

The preceding parent is
``balanced-cap-p20-m24-crossed-20261112-joint.npz``. Its complete work
audit has residual ``6.97740e-12``; the requested ``1e-13`` target remains
unmet. The independent observer
``balanced-cap-p20-m24-crossed-20261112-validation`` has completed 160
boundary/current/ribbon checks on the parent, current-only,
potential-only and joint states. Maximum ribbon errors are respectively
1.763, 0.710, 1.785 and 0.670 mV. Lower/upper loop errors worsen in the
joint case to 0.262/0.178 mV. Boundary power closes, but no
matching dynamic trajectory or full magnetic-energy solve is running.

The corrected upper work uses a sampled rectangular factor, not the
rounded dense Gram matrix that loses passivity on weak directions.
The matrix remains useful as a preconditioner. Current factor/solve
sources are preserved in
``passivity-factor-drivers-20261112T1455.tar.gz`` and
``factor-active-sources-20261112T1505.tar.gz``. The 2.2-GB factor cache
is regenerable and excluded from Git; its manifests, hashes, states and
validation results remain visible.

Fixed-current spline, paired-current and leading-cusp/SH trials are diagnostics,
**not adopted replacements**. Their tiny retained residuals do not
establish improved independent closure. The finer split-work integration
and independent endpoint-panel controls are complete. On the unchanged
native equations they give ``7.46e-9`` relative upper work and a maximum
fixed-current voltage response of 0.002345 mV. This is not a bound on a
coupled re-solve. Those attribution controls are complete; the new
coupled cap/interface comparison below is complete.

``upper-work-endpoint-summary-20261112`` combines the independent polar
and grazing refinements; ``upper-work-cell-differences-20261112`` locates
the coarse integration error. ``boundary-direction-control-20261112``
measures a separate geometry sensitivity: at most 0.0293 mV on critical
ribbons, but 0.157 mV on one smaller lower loop. It does not replace
IGRF with an adjusted background field. The related driver snapshots are
``upper-work-attribution-drivers-20261112T1720.tar.gz`` and
``upper-endpoint-controls-20261112T1730.tar.gz``. Source, field and
quadrature provenance remains in each report.

Ordinary sequence: prepare fields/work, solve all coupled unknowns,
re-evaluate physical work, and observe the exact saved state independently.
Only after an adequate steady error budget should matching magnetic-energy
and dynamic checks proceed. No old trajectory's acceptance is inherited.

The detailed preceding controls are preserved in
``readme_2026-11-12T1655.rst`` and
``overview_2026-11-12T1645.rst``, with earlier work in
``DEVELOPMENT_HISTORY.rst``. They are evidence, not instructions to run
every historical numerical path.

Earlier coupled comparison
--------------------------

``balanced-cap-p20-m24-potentials-m40-m36-20261112.json/.npz``
retains the 16,008-coordinate parent exactly and adds 680 currents,
1,152 lower potentials and 96 upper potentials. The prepared space
has 17,936 coordinates. Closed-current resolution, geometry and the
cap's 16-interval meridional potential mesh remain unchanged. The
potential extension changes longitude support, not that mesh; this
comparison does not establish balanced convergence of every scale.

``balanced_boundary_refinement.py`` owns the nested coordinate transfer.
``balanced_boundary_work.py`` prepares the lower border and upper sample
factors. Retained upper columns and drive are copied exactly; new columns
are evaluated physically. Zero potential coefficients are not multiplied
at every quadrature ring. The complete preparations are
``balanced-cap-p20-m24-lower-v3-20261112.parts`` and
``balanced-cap-p20-m24-upper-v3-20261112.parts``. Earlier timing batches
and their executed source snapshots remain evidence, not solve inputs.
``balanced-factor-reuse-check-20261112`` confirms exact reuse of retained
columns and agreement of the incremental and full evaluation at the
first longitude. ``balanced-lower-border-check-20261112`` checks all
1,832 lower columns, preserving Hall asymmetry; the normalized
forward/transpose consistency defect is ``1.81e-15``.

``balanced_steady_solve.py`` reuses
``balanced-parent-preconditioner-20261112`` and one shared bordered
preconditioner for current-only, potential-only and joint cases. It
audits all retained physical equations and also reports the residual
in omitted extension directions. The coarser lower border is never
mistaken for the final physical operator. Homogeneous correction actions
avoid subtracting nearly identical driven totals. Each completed state
has its own final-audit Hodge fields and boundary power.
The identical initial state's physical work is hash-checked and shared
between the three cases, but final audits are never substituted. The
one-off historical preconditioner reconstruction is preserved in
``balanced-preconditioner-producer-20261112.tar.gz``; current solves
consume its verified factor, not that historical assembly chain.

``steady_validation.py --comparisons ...`` observes the saved cases
together, sharing geometry and source integrations. It accepts the
producer's nested transfer and reads sample-factor powers directly from
the hash-checked final audit; no rounded Gram matrix is reconstructed
for validation. The independent paths remain fixed. The new boundary,
current and ribbon observations are complete; no new trajectory or full
magnetic-energy validation has been completed.

``balanced_validation_run.py`` waits for the named preparations, runs
all three solves, then performs the shared physical observation. It
stops on a numerical/input failure and keeps an unmet solve tolerance
visible. The completed run used::

    validation_dir=docs/validation/igrf_interface_transmission_2026-10-24
    python "$validation_dir/balanced_validation_run.py" \
      --preparation "$validation_dir/balanced-cap-p20-m24-potentials-m40-m36-20261112.json" \
      --lower-work "$validation_dir/balanced-cap-p20-m24-lower-v3-20261112.parts" \
      --upper-work "$validation_dir/balanced-cap-p20-m24-upper-v3-20261112.parts" \
      --parent-preconditioner "$validation_dir/balanced-parent-preconditioner-20261112.json" \
      --output-prefix "$validation_dir/balanced-cap-p20-m24-crossed-20261112"

Fixed-state error localization
------------------------------

``boundary_error_budget.py`` compares direct Green fields, electric
Hodge reconstruction, source inversions, independent integration rules
and late solver updates without fitting a correction or changing the
state. ``cap_radial_closure.py`` tests omitted meridional functions with
an independent zero-work gradient control. These are diagnostics, not
replacement physical models or coupled solutions.

``balanced-cap-radial-split-tests-20261113`` finds normalized axisymmetric
test residuals of ``5.48e-12`` on the retained 16-interval cap mesh, but
``3.06e-7`` on a 32-interval mesh. Splitting every native and diagnostic
knot makes orders 6 and 8 agree to roundoff; the CF gradient control is
below ``2.5e-18``. The reference norm is the CF/DF root-sum-square,
not the small DF field alone.

``balanced-cap-radial-load-split-tests-20261113`` applies the same tests
to the physical load before electric Hodge projection, using the saved
source inverse and unchanged native potential. It finds ``6.50e-13``
on retained tests and ``2.824e-7`` on finer tests, normalized by the
actual electric-field L2 norm. The CF control is below ``2e-18``.
Earlier orders 6 and 8 and the final knot-split control agree within
``3.5e-8`` relative. The two differently normalized diagnostics should
not be subtracted. Both identify omitted meridional test freedom,
not an electric-decomposition artifact or a need for more longitude
modes. They do not prove that adding those potential modes alone will
close all ribbons: any adopted correction must re-solve the coupled
current/potential problem, including the upper boundary and interfaces.

All fixed-state controls have finished. Use the corrected reductions:

* ``balanced-boundary-error-budget-20261113-corrected.json``:
  perimeter 12 to 24 changes ribbon voltage by at most ``5.5e-10`` mV;
  source order 32 to 48 changes it by at most ``3.7e-7`` mV. The
  remaining worst ribbon error is 0.670 mV. Late-iterate sensitivities
  are at most 0.00168/0.0128/0.0118 mV for lower/upper/ribbon checks,
  not rigorous bounds on unresolved solver directions.
* ``balanced-source-inverse-budget-20261113-corrected.json`` and
  ``balanced-source-inverse-fine-budget-20261113-corrected.json``:
  source rules 192/64/256/8 and 256/80/320/8 disagree with direct Green
  edge integration by at most 0.02073 and 0.001314 mV respectively.
  This is a fixed-state evaluation test, not a coupled re-solve.

The initial ``boundary_error_budget.py`` used discontinuous chart
angle to partition edges of patches crossing the separator. This
affected only its four crossing Hodge summaries. Continuous apex radius
fixes the partition; the resulting loops match the original independent
observer, and every non-crossing row is unchanged. No saved physical
field or trajectory was changed. The original reports are historical
reductions, superseded by the three ``-corrected`` reports. Their field
provenance remains intact, with separate summary-replay provenance.
``boundary-budget-initial-producers-20261113.tar.gz`` preserves the
original code. The corrected reductions are reproduced with::

    python "$validation_dir/boundary_error_budget.py" \
      --replay-summary "$validation_dir/balanced-boundary-error-budget-20261113.json" \
      --output /path/to/fresh-summary.json

The source-inverse reports use the same replay command with their own
names. Arrays and original observation manifests are hash-checked;
replay never reevaluates or substitutes physical fields. Fourteen diagnostic
tests include closed/cap/crossing edge partitions, affine drive handling,
saved-field integrity, gradient annihilation, chain-rule checks and
seed/final endpoint attribution with separate CF/DF contributions.

Use the configured numerical environment and single-threaded BLAS for
each worker, as in the preparation manifests. Do not launch a duplicate
against the same output prefix while that workflow is running.

Where to work
-------------

The completed meridional follow-up is ``cap-meridional-k4-20261113``.
The attribution is complete. The targeted current correction below is now running.
``cap_potential_refinement.py`` uses the same exact regional insertion
as the closed-belt refinement, now also retaining cap polar envelopes.
Four new knots ``1/32, 3/32, 5/32, 7/32`` add 648 coordinates, giving
18,584 total. All retained fields agree to ``8.0e-17`` relative.
Both lower scalar/gradient evaluation and every active source/observer
quadrature include the cap knots. No interface condition is changed.

``balanced_boundary_work.py`` prepares only the added lower cross
blocks; the unchanged upper samples are hard-linked and reindexed.
``balanced_steady_solve.py`` composes the saved parent block solve with
the new border, preserving both Hall directions. No dense parent LU
rebuild, eigenvalue repair or fitted electric-field correction is used.
The verified parent descriptor is
``balanced-cap-p20-m24-joint-preconditioner-20261113.json``. The archived
executed sources are ``cap-meridional-sources-20261113.tar.gz``.

The automatic workflow waits for the seven named lower batches and
then runs a coupled solve followed by the independent observer::

    python "$validation_dir/balanced_validation_run.py" \
      --preparation "$validation_dir/cap-meridional-k4-20261113.json" \
      --lower-work "$validation_dir/cap-meridional-k4-lower-20261113.parts" \
      --upper-work "$validation_dir/cap-meridional-k4-upper-20261113.parts" \
      --parent-preconditioner "$validation_dir/balanced-cap-p20-m24-joint-preconditioner-20261113.json" \
      --joint-only --iterations 20 \
      --output-prefix "$validation_dir/cap-meridional-k4-solve-20261113"

``--joint-only`` avoids redundant crossed cases for this lower-only
extension; all old current/upper amplitudes are still solved. Current
assembly uses 96-column batches and rule 64/48/128/6 for the border,
with full physical rule 192/64/256/8 in the actual solve. No new dynamic
trajectory or full magnetic energy is being computed by this runner.

Current correction
-------------------

``cap-current-p24-m32-log32-20261113`` retains the latest 18,584-coordinate
candidate and adds 1,240 current coordinates. Cap degree/order is 24/32;
residues, separating sheets and closed logarithmic currents all reach
order 32. Lower/upper potential spaces remain at orders 40/36, but all
their amplitudes are re-solved with the currents. Including the closed
logarithmic trace avoids retaining a hidden lower cutoff across the
same physical footprint.

The run is assembling added boundary work, then automatically solving
and independently observing the new state. Start from the repository
root with the same configured numerical environment::

    PYTHON=/path/to/python bash "$validation_dir/cap-current-p24-m32-log32-20261113-run.sh"

The recipe uses two upper preparation workers and one lower worker,
each with one native numerical thread. It checkpoints each block;
both preparations must succeed before the solve. The existing border
preconditioner is reused. The actual solve uses the unchanged full
physical rules, not the coarser border quadrature. The named output
prefix is ``cap-current-p24-m32-log32-solve-20261113``; its independent
checks and ``cap-current-p24-m32-log32-20261113-mapping-attribution``
must be assessed before claiming improvement. No corrected result is
available yet, and this recipe does not perform full magnetic energy
or dynamic validation.

The preliminary ``cap-current-p24-m32-20261113`` preparation and its
single lower/upper blocks are timing controls without the added closed
logarithmic band; they are not used by this solve. Completed baseline
evidence is unchanged. The current producer snapshot is
``cap-current-p24-m32-log32-sources-20261113.tar.gz``.

Code ownership
---------------

* ``experiments/igrf`` owns reusable experimental field, boundary and
  energy calculations; ``scripts/tools/check_igrf_*.py`` contains the
  underlying geometry/source checks. This directory owns the recorded
  validation experiments and their resumable drivers.
* ``closed_potential_refinement.py`` adds exact nested potential
  directions, retains both Hall work directions, and re-solves all
  unknowns. ``potential_refinement.py`` constructs the scalar spaces.
* ``coordinated_steady_check.py`` crosses FAC and potential resolution
  in one coupled form, with direct boundary, current and ribbon checks.
  With ``--work-audit``, each retained equation is independently
  re-evaluated on the audit's lower rule and cached upper form; the
  inherited matrix is only a preconditioner. Physical evaluations are
  batched across all subspaces and checkpointed before each update.
  New checkpoints also retain the electric Hodge fields, lower power
  and integrated sources already computed by that evaluation. Modal
  attribution can reuse them rather than repeat expensive work; older
  work-only checkpoints are preserved without inventing those fields.
  This separates spatial refinement from inherited work-integration
  error without changing any boundary law or fitting a ribbon.
  ``--closed-longitudes`` additionally crosses closed-current Fourier
  support with FAC degree and potential knots; it does not silently
  hold longitude fixed in a claimed joint current refinement.
* ``steady_patch_checks.py`` and ``steady_ribbon_checks.py`` observe a
  saved state independently through physical Green fields. Keep the
  diagnostic path sizes fixed while refining the numerical spaces.
  ``upper_closure_check.py`` additionally varies upper work quadrature.
  With no ``--cases``, it leaves the saved state unchanged; an explicit
  ``--norm-reference`` can supply a matching matrix for norms and
  assembly comparison only, never a replacement physical solve.
  ``steady_validation.py`` combines the matched parent/final-state
  path checks with final-audit Hodge fields and boundary power. It
  requires the producer's exact nested transfer and explicitly named
  upper operator. A missed work-iteration target remains visible even
  when the independent physical observations finish.
* ``interface_current_refinement.py`` assembles either an enlarged
  interface Fourier band or bounded-cap radial family, retaining every
  old physical coordinate. ``cap_upper_check.py`` reuses that one border
  to cross cap degree and upper-potential support. It embeds both
  corrected parents exactly, checks their physical-work identity,
  and re-evaluates every retained equation in both coupled solves.
  Its boundary/current/ribbon observers share the same saved state
  batch. No prior magnetic-energy or dynamic acceptance is transferred.
* ``steady_current_comparison.py`` compares transported FAC integrals
  with the independent steady voltage/current solve. It reads either
  matching saved steady states, a coordinated report, or its completed
  state checkpoint with verified preparation inputs. ``--cell-reference``
  reuses independent finite-cell currents without re-solving the reference.
  Keep
  its original narrow interface patches separate from the wider ribbon
  patches; both reference resolution and perimeter quadrature are
  reported. Neither automatic current continuity nor imposed electric
  mapping is treated as independent physical acceptance.
* ``closed_current_approximation.py`` separates approximation capacity
  from the currents selected by the magnetic equilibrium. It fits
  independent voltage-reference cell currents with polynomial and
  logarithmic FACs, and tests different held-out patches. The fit is
  never substituted into a physical state. Keep endpoint disagreement,
  reference sensitivity, integration accuracy and held-out failures
  visible; the interior band does not validate the separating sheet.
* ``steady_closed_log_control.py`` is a diagnostic subspace screen,
  not the current model. It omits only closed logarithmic coordinates
  and reports the omitted work. It did not improve the wider current
  diagnostics and does not justify deleting that physical family.
* ``sheet_source_work.py`` checks lower work by source reciprocity;
  its ``lower_cross_work`` also assembles new current and potential
  directions with the same three-component law and both Hall signs.
  ``circuit_sheet_work.py`` reconstructs the physical sheet current
  before applying its load law. Neither substitutes an old state.
  ``closed_gradient_work.py`` independently tests this reconstructed
  current against prescribed conjugate gradients. It separates CF
  source-inversion error from tied/free DF work and retains the source
  mean contribution. Its compact closed tests do not certify the cap
  or interface traces, nor Faraday for the solved electric field.
* ``local_curl_check.py`` tests compact bulk Faraday moments directly
  from the load field. ``steady_closure_check.py`` separates gradient
  mapping error, circulating fields and reconstruction uncertainty;
  ``--work-reports`` reuses verified electric Hodge arrays.
  It also accepts a completed work-refinement report directly and
  verifies the final checkpoint against the observed state's hash.
* ``closed_work_response.py`` propagates independently measured work
  discrepancies through the coupled operator and observes their
  physical ribbon response. It is a sensitivity calculation, not a
  replacement equilibrium or a correction fitted to the ribbon.
  Upper-closure reports supply consecutive quadrature differences,
  rather than assuming the inherited matrix is erroneous. For a state
  without a matrix, ``--preconditioner`` identifies an approximate
  response operator in exactly the same physical coordinates.
  Complete-work reports propagate the unfinished physical residual,
  separating iteration uncertainty from spatial approximation error.
* ``steady_work_refinement.py`` re-solves those audited rows and
  re-evaluates the physical work after every update. A partial audit
  yields a mixed-quadrature control. A complete-work audit plus an
  explicit ``--preconditioner`` instead replaces every physical row;
  its fixed upper impedance block is assembled once and reused.
  Neither mode saves the old matrix as though it were the new operator.
* ``steady_work.py`` and ``manufactured_steady.py`` provide small,
  complete-assembly controls and physical manufactured forcing. They
  distinguish assembly accuracy from finite-space approximation.
  ``steady_work.py --steady ... --state-only`` evaluates every lower
  and upper work row of one state, without constructing an entire new
  matrix or assuming it is attached to that state's archive.
  The state audit now saves the fixed upper block for reuse by
  ``steady_work_refinement.py``. ``--workers`` parallelizes independent
  upper longitudes in bounded batches, preserving summation order;
  it does not enable concurrent native BLAS threads.

Field exports retain ``closed_log_steady_lifting``: despite its name,
this flag selects a tied physical potential, not a solved equilibrium.
After the balanced run finished, source reconstruction and its work
adjoint were corrected to honor ``False`` as well as ``True``. The
completed run used ``True``; its numerical branch is unchanged. Tests
now independently require zero tied DF fields/work for unpaired logs.
The earlier ``regional-closed-m28-magnetic-fields-l96.npz`` export
omitted that flag. Its already computed paired-potential energies are
unchanged, but the old export alone must not be used to infer an
unpaired boundary field. Fresh exports preserve the flag; archived
evidence is not silently rewritten. The current steady runs read their
original physical-state archives and are unaffected by this export fix.

Evidence and execution
----------------------

The 14 November shared repair follows the completed P24/M32/log32
run; that run is an immutable old-operator baseline, not a repaired
trajectory. ``endpoint_sheet_current`` now uses the metric-scaled
upper cap rule. Joined Poisson inverses accept explicit spline degree;
their field evaluation and work adjoint must use that same degree.
Old cubic checkpoints retain their meaning. Higher-degree frozen-
source controls and the remaining coupled acceptance requirements are
listed in ``cause_investigation_2026-11-13.rst``. No old results were
overwritten or relabelled as corrected results.

Each completed calculation file has a JSON companion with its state
hash, geometry, numerical controls and scope. ``.parts`` directories
are resumable preparations, not automatically completed results.
Do not overwrite or silently repurpose them. Old energy checks do
not validate a new state or trajectory.

Historical path-worker experiments use ``OPENBLAS_NUM_THREADS=1``,
``OMP_NUM_THREADS=1`` and ``VECLIB_MAXIMUM_THREADS=1``. Parallelism is
at independent physical paths; native concurrent BLAS corruption was
separately reproduced and must not be reintroduced. The isolated
native single-layer comparison above explicitly verifies one versus
four OpenMP threads. New single-process shell-form controls also
record physical gradient/work and raw reciprocity checks; they are
not permission to enable nested native threading in old path workers.
Add the repository,
``src`` and the matching Kompe source to ``PYTHONPATH``.

The current work targets steady Faraday and mapping first. At steady
state, both zero surface circulation and equal oriented field-line
endpoint voltages follow from Faraday and ``E.B0=0``; no displacement
current or time differencing is involved. Dynamic acceptance additionally
requires magnetic energy, both boundary powers, volume/interface
checks and ribbon flux rates on the same re-solved trajectory.
