.. note::

   Frozen implementation record, before the 7 November 2026 cleanup.
   The original text below is preserved, including completed-run and
   deferred-cleanup statements. Use README.rst for current code roles
   and docs/source/igrf_validation.rst for physical acceptance status.

IGRF experimental implementation
================================

This directory holds the active direct-source IGRF validation trial.
It is not another public simulation API. The physical equations,
current evidence and acceptance limits are in
``docs/source/igrf_validation.rst``. This page describes the implementation
and how to distinguish its inputs, unfinished work and completed checks.

Current calculation, 7 November
-------------------------------

The latest completed trajectory is
``regional-current-gram-20261106-r64-l192-history.npz``; its SHA256 is
``557aa87102562f9bbaf9d16dbbb4a45d272b18d28bdb02c144d3f4011b9dae24``.
The ``-direct-patch-comparison.json`` and ``-direct-patch-audit.json``
reports use its identical states, rates and electric perimeters.
They reduce the largest lower-patch discrepancy from 96.773 to
3.686 mV by changing the flux observer, not the physical model.
This does not close the remaining steady or off-surface equations.

``ribbon_potential_check.py`` holds that trajectory and all other
ribbon terms fixed. Its ``--relative-orders`` refine source longitude
around the physical ribbon, independently of the source and path
rules. The ``-ribbon-potential-relative-*`` reports retain each
footprint and the gap contributions, including changes that worsen a
residual. ``nested_ribbon_balance.py --relative-order`` uses this
same integral when comparing re-solved spatial trials. Only a report
with ``complete: true`` contains every requested potential control.

The corrected-energy nested trajectories and both physical ribbon
halves at 5/20 s are complete. Their signed comparisons, actual
energy gates, observer refinements and input hashes are collected in
``regional-current-gram-20261106-r64-l192-convergence-20261107.json``.
The farther half improves strongly as closed FAC degree increases;
the nearer half still has a millivolt-scale plateau. All results are
diagnostics, not full physical acceptance. The executed comparison
source is embedded in the report; no temporary script is needed to
inspect its evidence.

Earlier completed calculation, 4–5 November
-------------------------------------------

The latest completed history is
``regional-closed-m28-dynamic-relative-current-l96.npz``, SHA256
``14d4f4b00121932116bea05565ad16c1eb725ff11bf122da30431011e29f2b1c``.
It retains all 5997 coordinates. The corrected relative-current assembly,
energy, replacement trajectory and initial/refined Faraday reports are
complete. The broader continuation has also completed on that same
saved trajectory. Its command
and stage exits are in
``regional-closed-m28-relative-current-broader-runner-20261104.log``.

The third-refinement order-6 discrepancy at 1 s is 0.00187626%, versus
0.0229551% on the preceding history. The worst individual component is
0.00244411%, versus 0.393576%. The earlier corrected-history estimate
of 0.0000768048% used an under-resolved sheet integral; do not quote it
as the final accuracy. These substantial improvements do not establish
a complete integration uncertainty budget or full validation.

The completed recipe is ``continue_source_completion.py --relative-current``.
It performs the following sequence, stopping on a failed stage:

1. Rebuild the complete lower potential/current coupling with fixed
   relative-longitude quadrature. Reuse the separately verified sheet
   contribution; retain every volume FAC, current sheet and scalar test.
2. Assemble complete energy from explicit component forms and field maps,
   not by modifying a previous energy matrix.
3. Apply the unchanged energy-rank gate and evolve from the same
   equilibrium, with the same prescribed drive.
4. Independently integrate magnetic rates and electric work on that
   **new** history at initial/refined quadrature, and write the signed
   Faraday comparisons.
5. Stop for review. Full off-test boundary, ribbon, volume-energy and
   boundary-power checks require the explicit ``--full-checks`` option.
   The current continuation opts into these checks after the review.

The continuation command is::

    python docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py \
        --relative-current --full-checks \
        --resume-at regional-closed-m28-dynamic-relative-current-l96-lower-patches.json

It verifies and reuses completed earlier artifacts, then automatically
runs lower patches, upper patches, ribbons, volume energy at orders
80/120, and boundary power at two surface/source rules. Existing outputs
are not overwritten. The stages stop on an error or if fewer than
28 GiB remain free at a stage boundary. Do not launch a second writer
while this continuation is active. The previous lower-patch check took
1827 s and upper patches 191 s on the preceding history; these are
runtime references, not deadlines for the full continuation.

Completing this recipe is not automatic physical acceptance. Its
retained tests do not certify all equations, interface traces or spatial
scales. No eigenvalue repair, smoothing, residual subtraction or removal
of physical modes is authorized by a successful stage.

The completed targeted checks reuse this saved trajectory.
``volume_current_pairing.py`` compares relative Gauss and adaptive
longitude rules at matched source
order, then refines the closed-current source angle. ``sheet_flux_check.py``
holds the scalar sources and current amplitudes fixed while refining
sheet along-line quadrature. It records every requested level separately;
incomplete levels are not usable results. This supplies the missing
sheet control: both preceding Faraday reports used the same sheet rule.
``dynamic_faraday_balance.py --sheet-report`` consumes the last requested
level only after every level is complete and its fixed-field fingerprint
matches. It replaces the sheet contribution once, not the volume terms
or the history. Raw signed terms remain available in each report.

Scientific responsibilities
----------------------------

For the 6 November closed-ribbon checks, ``closed_ribbon_observer.py``
replaces the free lower potential in the recorded degree-96 flux and
re-evaluates the two endpoint voltages. ``toroidal_ribbon_flux.py``
observes the toroidal magnetic rate directly from conserved currents;
its three source terms are closed FAC, cap FAC and separator sheets.
``closed_ribbon_band.py`` instead resolves an additional disjoint
harmonic band of *all* fields at fixed rates, reporting each part
separately. Its order-24 surface totals are historical quadrature
controls. For the final comparison, sum each component independently:
the higher-order surface and Stokes reports retain every component and
their executed source. Never infer the poloidal term by subtracting a
perimeter-evaluated toroidal term from an under-resolved surface total.
``closed-ribbon-20261106-component-balance.json`` identifies the
inputs to the final comparison. See ``docs/source/igrf_validation.rst``
for the signed results and remaining limitations.

To isolate the poloidal field, ``poloidal_ribbon_flux.py`` integrates
the vector potential of the actual FACs and sheets on both ribbons. It
uses neither the energy matrix nor its radial current tables. The two
returned columns are the free particular flux and its regular upper
image: replacing the former alone does not preserve the upper trace.
The five orders control path, source angle, distance along a source
line, longitude and image integration, not the physical trial size.

``nested_ribbon_histories.py`` re-solves exact subspaces of the same
work and energy forms. ``nested_ribbon_balance.py`` observes their
embedded states and rates together, at 5 or 20 seconds. Its second
quadrature rule is selected with ``--refined``; it does not evolve a
different trajectory. Both rules retain individual signed terms and
the initial voltage difference as a steady-state control.

The finite-width circuit control uses the original trajectory at both
5 and 20 seconds, with one normalized, exactly representable closed FAC.
``closed_circuit_work.py`` defines the test, reconstructs the fields
and evaluates both the magnetic-volume and current/vector-potential
identities. Its ``--min-degree`` option reports a disjoint harmonic
band, not the total work. ``circuit_toroidal_work.py --poisson-rule``
resolves the toroidal work without a harmonic cutoff or coincident
Green point pairs; ``--rule`` retains the direct Green comparison.
``circuit_sheet_work.py`` observes the electric work on the actual
lower sphere with both sheet sources. The independent sum, signed
matrix comparisons and their input hashes are collected in
``closed-circuit-20261106-comparison.json``. Its inputs include the
matched longitude substitution and the executed diagnostic sources.

For an observer with the *original* ionospheric return, use
``nested_ribbon_balance.py --history ... --time 5 20 --longitudes ...``.
This evaluates the same complete circuits on several original states.
Its ``--histories`` option instead compares re-solved nested spaces.
``ribbon_width_check.py`` integrates those signed physical voltages and
flux rates over a specified full apex-longitude width. The individual
loop RMS, angular sampling control and field-rule control are distinct
from that signed sum. ``circuit_sheet_work.py --ribbon-longitudes``
independently evaluates the two return-arc voltages from the joined
sheet Poisson solution. No voltage or initial mismatch is subtracted
to bring the curves into agreement.

For meridional attribution, ``--split-apex-at 1.45625`` divides the
original complete loop into two adjacent complete loops. Use both
values, not their difference: the common field-line side has opposite
orientations and cancels when rejoining them. The summary reads
the closed FAC degree from the verified reference: 7, not 24 (the
padded common storage degree mislabelled in the first longitude-only
raw reports). The state and all integrations use the correct saved
coordinates.

The matched-FAC return comparison is ``return-path-20261106-comparison.json``.
``nested_ribbon_balance.py`` retains magnetic work separately on the
two oriented footprint arcs and the rest of the loop. ``return_path_work.py``
measures the corresponding curl-free electrical return from endpoint
potential differences. ``return_surface_fields.py`` instead integrates
the load against explicit Green source/sink currents and the lower
solenoidal sheet against the Coulomb kernel. ``return_normal_flux.py``
checks the FAC and regular magnetic surface work from normal fields
without using the gap-side flux. Signed per-leg terms, multiple
integration rules and the comparison recipe are in the report.

``apex_line_work.py`` prepares the lower sources, magnetic traces
and electric potentials at 5 and 20 s once per integration rule.
Its sampling stage observes the same complete closed lines for every
radial profile: the electric endpoint difference, toroidal field,
free lower potential, regular potential, FAC particular and upper
image are saved separately. ``apex_width_check.py`` integrates the
profiles, checks radial representability in the actual tube-flux
measure and verifies the positivity bound for the regular degree.
Only the observer changes. The longitude remains 0.7 rad; the pure
regular radial fit is not a full two-dimensional retained test.

The signed results and Radau/Gauss centroid certificates are in
``apex-width-20261106-comparison.json``. To replay, prepare
``apex_line_work.py --history ... --output base.npz`` and again
with ``--refined``. Sample either preparation using ``--fields``
and the indices of ``apex_grid()``. The additional open-grid
samples use ``--global-order N --nodes k ...``, with
:math:`1\leq k<N`; the saved receipts contain the actual apex radii.
The temporary field preparations are regenerable and are not needed
to read the line measurements or check their sums.

The next observation, ``retained-fac-20261106-comparison.json``,
uses the same broadest regular radial projection, now with a longitude
window exactly in the saved Fourier space. It records the two signed
work terms separately, the magnetic split, successive rules, hashes of
all inputs, and the executable comparison recipe. Raw work programs
orient positive current out of leg 0; the summary reverses both terms
to use the earlier ribbon orientation.

To reproduce, pass the same ``--history`` and
``--projection apex-width-20261106-comparison.json`` to:

* ``circuit_matrix_work.py`` for the actual magnetic and electric rows;
* ``circuit_sheet_work.py`` and ``circuit_toroidal_work.py`` for
  independent surface electrical work and shell magnetic work;
* ``closed_circuit_work.py`` for the dense low-degree magnetic control;
* ``circuit_poloidal_tail.py`` for the poloidal terms by harmonic degree.
  Pass the refined ``apex_line_work.py`` preparation as ``--lower-fields``.
  Its ``--rule`` gives harmonic cutoff, radial shells, meridional order
  and longitudes. The largest observation used ``384 80 240 816``.
  This observer alone uses the optional CPU transform library
  ``ducc0`` (tested with 0.41.0); the simulation does not require it.

Use fresh ``--output`` paths. The split sheet-longitude and conjugate
endpoint controls also retain the executed source in their JSON files.
No program in this comparison evolves or corrects the state.

The full-current correction retains all 1588 current coordinates.
``toroidal_current_gram.py`` integrates the joined-sphere Poisson
energy of the complete set of volume and line currents; the sheets
are on their actual traces. ``poloidal_current_gram.py`` integrates
the current and its upper image over a disjoint harmonic band. With
:math:`A_\ell(r)=\int_a^r(s/r)^{\ell+2}j_{\rm df}(s)\,ds`, its
positive radial form, apart from the Schmidt normalization, is

.. math::

   (2\ell+1)\int_a^R r^2 A_\ell(r)^2\,dr
   +\left(1+\frac{\ell}{\ell+1}\right)R^3 A_\ell(R)^2 .

The image is already in the endpoint coefficient. Adding a second
image or subtracting an observed voltage would give a different form.
Both programs checkpoint the accumulating matrix; neither uses an
evolved state. ``current_energy_assembly.py`` joins the toroidal
matrix, original low-degree field and consecutive disjoint current
bands. Pass that output as ``--current-energy`` to
``source_completed_energy.py``, then run ``dynamic_history.py``
without changing the steady state, drive or energy rank gate.
The high-degree data are current energies, **not** higher-degree
potential traces. Volume checks that reuse these energy bands say so.

For the degree-192 lower-sphere comparison, use the saved 24:32
electric perimeters in ``regional-current-gram-20261106-r64-l192-lower.parts``
for both observations. ``dynamic_potential_flux.py`` replaces the free
lower-potential flux, then ``dynamic_current_flux.py`` replaces the flux
from closed and cap FACs and separating sheets. The regular continuation
from the upper sphere is shared with the harmonic observer (degree 96).
The ``-direct-patch-v*-leg*-base/fine`` reports specify their actual
source, along-line, perimeter and area rules. ``lower_patch_comparison.py``
joins the two sets of current reports to the original patch report by
longitude, leg and apex interval. It checks the time history and electric
circulation before comparing fluxes, and retains signed volts as well
as the perimeter-field and net-induction scales. No observer evolves
the state or removes the steady circulation.

``poloidal_band_check.py --rule RADII ANGLES LONGITUDES`` evaluates
the closed test and two saved rates directly, recording work by degree.
It also integrates the same radial interpolation with twice as many
energy nodes, without evaluating another physical shell. Compare
``regional-current-gram-20261106-isolate-{base,radial,angular}-l192.json``.
With ``--matrix`` and ``--observer`` it instead contracts the full Gram
and enforces the 5-microvolt pre-solve gate. The fresh-artifact recipe
is ``regional-current-gram-20261106-r64-run.sh``; it checks the matrix
before evolving and the new history before comparing ribbons and power.

For parallel source, patch or boundary-power integration set
``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1``
before starting Python. The two-thread control
``regional-current-gram-20261106-blas2.json`` reproduces an error on
an immutable matrix product without any geometry or model input;
the corresponding single-thread control passes. The rejected
``-power-l128.log`` ended in a nonfinite direction; it is not a power
result. Only the ``-power-safe*`` and ``-lower-safe*`` runs qualify
as evidence for these threaded checks.

The bounded upper-potential control is ``upper_refinement.py``.
It preserves every old work entry and adds only the upper potential
cross terms and new block. It solves the full nonsymmetric system in
five SH/Fourier subspaces of one common fine space; FAC and sheet amplitudes remain free.
The output states use one common basis and are checked together by
``steady_spatial_check.py --state-batch``. Source and observer hashes
prevent resuming a checkpoint after a code or input change. The
checkpoints and logs are named
``regional-closed-m28-upper-refined-20261105``. This experiment does
not build energy or evolve another trajectory. Its original-space
baseline must recover the existing solution exactly to solve accuracy.
The work preparation is complete. The first solve stopped because
unnecessary equation reordering changed sensitive raw coefficients.
Preserving equation order restores the saved baseline exactly; the
verification and original sources are in
``upper-refinement-sources-20261105/``. The ``-resume.log`` records
continuation from verified work blocks, not repeated integration.
All five coupled states and the complete four-strip/ribbon observations
are saved. In the original and joint finest spaces respectively, the
maximum absolute lower/upper loops are 2.74349/9.50690 and
2.69376/5.26524 mV; closed/cap ribbons are 1.05222/7.57898 and
1.01803/3.95708 mV. Intermediate results are nonmonotonic. The early
``.upper-pilot.json`` also records the much smaller effect of equation
reordering. The completed results are in ``.checks.json`` and
``.checks.parts``. This is partial evidence, not a resolution of the
Faraday discrepancy or full model acceptance.

The following targeted controls keep the finest upper space fixed:

* ``regional-upper24-m20-lower-longitude-control-20261105`` restricts
  the lower potential to Fourier degrees 12/16/20/24, retaining every
  radial shape, FAC and sheet. ``steady_spatial_check.py
  --longitude-degrees`` performs fully coupled solves and the same
  physical perimeter/current/ribbon checks. Patch geometry is reusable
  across trials only on identical traced geometry and subdivisions
  covering the current spline knots; old physical fields are not reused.
* ``regional-upper24-m20-closed-mapping-spectrum-20261105`` evaluates
  the two endpoint laws on the closed ring at apex offset -0.0125.
  ``steady_mapping_spectrum.py`` uses nested 64/128 longitude samples
  to distinguish observation aliasing from the remaining defect's
  spectral content. It is a fixed-state diagnostic, not another solve.

The spectrum is complete. At 128 samples, the longitude covector has
81.4117% of its mismatch power above lower-potential degree 24, mostly
in modes 25--28. The apex-radius covector has only 0.913948% above 24
and 58.0579% in mode 1. Thus longitude refinement alone cannot address
both components. The nested sampling changes the combined low-mode
coefficients by 0.699%; it supports this split, not arbitrary precision.
The coupled lower-longitude perimeter checks are complete. At degrees
12/16/20/24, maximum lower loops are 63.4423/29.8700/9.95369/2.69376 mV
and closed ribbons are 70.3103/7.61604/4.99117/1.01803 mV. These are
re-solves inside the old space, not an improved degree-24 solution.

``lower_longitude_refinement.py`` now extends that space to degrees
24/28/32 with exact old scalar/gradient embedding. All radial shapes,
currents, sheets, upper potentials and old work entries are retained.
It reuses verified older source samples and reconstructs/caches the
512 later cap/closed source columns. Both Hall cross directions are
kept. Only the new coordinates are normalized by their positive
diagonal work; no mode is discarded. An accumulated work checkpoint
avoids storing one large work matrix per longitude. Its first block
took 177.3 seconds and reproduced the older closed fields exactly,
with old cross-work differences below 4.2e-17 relative norm.
The ``.reuse-check.json`` report preserves that calculation, its
executed source and input hashes.

The full continuation is complete, including reproduction of the
degree-24 state. For 24/28/32, maximum lower loops are
2.69376/0.955861/0.669798 mV; upper loops are
5.26524/4.90901/4.84986 mV; closed ribbons are
1.01803/1.27805/0.970767 mV; cap ribbons are
3.95708/3.47007/3.34616 mV. Current balances remain small.
The finest closed-ring covector RMS values are 0.0875975 and
0.00750254 V in their respective apex-coordinate/longitude units.
The former barely changes while the latter improves by 54.0%.
Nested 128/256 sampling changes low modes by 5.27e-8 relative norm.
Thus longitude enrichment helps but does not fix closed mapping.
No new energy assembly or evolution is queued.

Run with the single-native-thread environment specified below::

   python -u docs/validation/igrf_interface_transmission_2026-10-24/lower_longitude_refinement.py \
     --steady docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-upper-refined-20261105.npz \
     --current-source docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-cap-m20-complete.npz \
     --degrees 24 28 32 --workers 4 \
     --patch-report docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-dynamic-relative-current-l96-lower-patches.json \
     --output docs/validation/igrf_interface_transmission_2026-10-24/regional-upper24-m20-lower-fourier32-20261105.npz

``--stop-after 1`` prepared the initial benchmark. Omitting it resumes
from that verified work checkpoint rather than repeating the block.
Exact source snapshots for the completed coarsening/spectrum controls
are in ``lower-refinement-sources-20261105/``. Their hashes still match
the original reports despite the subsequent shared-index cleanup and
the stronger sampling-rule check in the active scripts.

``steady_spatial_check.py --radial-spaces 16:3 16:5 8:5 8:7 16:7``
now provides joint lower-spline/closed-current restrictions of the
finest state. It preserves cap and sheet families, solves the full
nonsymmetric retained work form, and uses exact spline embedding.
The output is ``regional-lower32-closed-radial-controls-20261105.json``.
``steady_mapping_spectrum.py --spatial-report`` reads those same
states and shares Green integration across the batch. The state hash,
case names and solve records are frozen in its manifest; concurrent
boundary reporting does not alter that state identity. Closed rings
at apex offsets -0.25, -0.075 and -0.0125 use nested 128/256 sampling.
These are diagnostics within the existing space, not a resolution
increase or a new physical approximation. The preceding exact source
versions are preserved in ``radial-control-sources-20261105/``.

That five-state control is complete. At closed degree 7, lower spline
refinement 8 to 16 reduces the maximum lower loop from 13.5226 to
0.669798 mV. At fixed lower intervals 16, closed degrees 3/5/7 give
near-ring apex-covector RMS 0.123081/0.0240153/0.0875975 V per apex
Earth-radius coordinate: the mapping trend is non-monotonic.

``closed_mode_response.py`` now attributes the 5-to-7 increment to
the added current-test bands without modifying the solution. Each
band's actual new amplitudes induces a full retained-system response;
the drive cancels. The sum is checked against saved state and physical
field differences. Its report is
``closed-p5-p7-mode-response-20261106.json``; ``complete`` distinguishes
prepared responses from completed independent field observations.
The driver resumes its saved response arrays and per-longitude fields.
This isolates which current tests cause the change; it does not by
itself establish convergence or create a new validated equilibrium.

For the voltage/slope diagnosis, use ``closed-hodge-voltage-balance-20261106``:
the degree-5 near-separator slope was small because voltage degrees
6--7 and 8--15 largely cancelled. At degree 7 the first band is
suppressed, leaving a predominantly curl-free mapping discrepancy.
See ``docs/source/igrf_validation.rst`` for the quantitative comparison
and limits. No model state or integration law has changed.

Reproduce from this directory's artifacts, running from the repository
root with the single-native-thread environment below. Here ``B`` denotes
``docs/validation/igrf_interface_transmission_2026-10-24``. Choose fresh
output names to preserve the original reports::

   python "$B/lower_work_fields.py" \
     --attribution "$B/closed-p5-p7-mode-response-20261106.json" \
     --output "$B/reproduced-hodge-fields.npz"
   python "$B/closed_hodge_check.py" --surface "$B/reproduced-hodge-fields.npz" \
     --rule 160 60 224 8 --source-order 12 \
     --output "$B/reproduced-hodge-balance.json"

The four rule entries are observer spline intervals per chart, Fourier
degree, longitude integration nodes and Gauss order. Source order here
counts interpolation nodes within each original panel, not a change
to the model's Green integration. Uniform-knot ``k*`` pilots did not
resolve the near-ring derivative. The ``g*`` controls grade observer
knots toward chart ends and test resolution separately from the solve.

The equal-dimension comparison is in ``equal-size-closed-fac-20261106/``.
``results.json`` describes the four equilibria; ``knot-split-verified.json`` and
its adjacent arrays contain three-ring voltages, both slopes and
independently evaluated off-grid Green checks. Columns are original
global, coarse-source local, global numerical control, fine-source
local. See ``docs/source/igrf_validation.rst`` for the comparison and
why the local option is not adopted as a default.

The knot-split report supersedes the original ``verified.json`` for
the off-grid Green checks only. A dipole cap-flux test exposed a small
integration error where far rectangles crossed the compact-cubic
knots. The final check splits the physical source panels at both
knots. Neither the coupled solves nor their Hodge observers used those
Green holdout integrals.

Use fresh output names; retain one native BLAS thread per worker.
The two source preparations use rules 72:44:160:6 and 128:56:192:8
(spline intervals, Fourier degree, longitudes, Gauss order)::

   python "$B/closed_local_sources.py" --geometry "$B/shared-geometry-control.npz" \
     --rule 72 44 160 6 --output "$B/reproduced-local-coarse.npz"
   python "$B/closed_local_sources.py" --geometry "$B/shared-geometry-control.npz" \
     --rule 128 56 192 8 --output "$B/reproduced-local-fine.npz"
   python "$B/closed_local_comparison.py" \
     --steady "$B/regional-upper24-m20-lower-fourier32-20261105.npz" \
     --sources "$B/reproduced-local-coarse.npz" "$B/reproduced-local-fine.npz" \
     --workers 3 --output "$B/reproduced-equal-size"
   python "$B/closed_local_check.py" --run "$B/reproduced-equal-size" \
     --rule 160 60 224 8 --green-checks --output "$B/reproduced-equal-size/verified.json"

The direct-conjugacy A/B is separate: ``steady-conjugacy-ab-20261106``
holds the original degree-7 magnetic space fixed. ``results.json``
records fits on complementary longitude folds, full rank and the
original work residuals. ``check160.json`` and its adjacent arrays
contain ring fields, original voltage moments and patch FAC comparisons
against two independently re-solved voltage states. The magnetic
endpoint map is polynomial, so do not substitute the historical
``constrained`` voltage geometry or reinterpret older voltage states
with a newer basis definition. Reproduce with fresh paths::

   for k in 16 32; do
     python "$B/steady_voltage.py" --geometry "$B/shared-geometry-control.npz" \
       --geometry-evaluation polynomial --case benchmark --intervals "$k" \
       --longitude-degree 36 --order 16 --longitudes 160 \
       --output "$B/reproduced-ab-voltage-k${k}.json"
   done
   python "$B/direct_conjugacy.py" \
     --steady "$B/regional-upper24-m20-lower-fourier32-20261105.npz" \
     --output "$B/reproduced-ab"
   python "$B/direct_conjugacy_check.py" --run "$B/reproduced-ab" \
     --references "$B/reproduced-ab-voltage-k16.npz" "$B/reproduced-ab-voltage-k32.npz" \
     --rule 160 60 224 8 --direct --output "$B/reproduced-ab/check160.json"

The upper scalar/gradient definition is
``steady_geometry.py:upper_potential_traces``. Boundary evaluation,
dual work and harmonic energy projection use that same definition.
The two saved degrees are interpreted at one file-format boundary;
they are not inferred independently from array shapes. The source
loaded by the earlier power calculation is preserved in
``boundary-power-sources-20261105/``. It is complete: the two boundary
rules give worst normalized balance defects 3.93e-11 and 1.51e-11.
It remains evidence for its original history only, with volume source
forms shared with assembly rather than independently refined.

Read the physics-facing forms before the experiment recipe:

* **Field definitions and sources:** ``magnetic_fields.py`` persists
  trial coordinates and harmonic traces separately from solutions.
  ``sources.py``, ``volume_sources.py`` and
  ``weak_potential_energy.py:potential_sources`` evaluate their physical
  fields and source measures. Traced IGRF geometry determines FAC
  transport; integration points are not extra state or radial conducting
  field lines.
* **Boundary work:** ``work.py:direct_boundary_work`` constructs
  ``D, f`` from the lower sheet law, upper load and prescribed drive,
  retaining Hall cross terms. The steady solve uses the full
  nonsymmetric equation ``D*x = -f``.
* **Potential/current coupling:** ``lower_current_coupling.py`` assembles
  the bilinear form ``integral chi*Br_J dS``, separating closed volume,
  cap volume and sheet contributions. ``potential_current_energy.py``
  owns the analytically summed Poisson kernel;
  ``volume_current_pairing.py`` owns its integration along the actual
  curved currents. Full matrices and contracted diagnostics use the
  same physical field definitions.
* **Magnetic energy:** ``source_completed_energy.py`` reads explicit
  lower/upper potential, current self-energy and coupling artifacts.
  ``magnetic_forms.py:magnetic_energy`` states the physical sum. In
  audit units ``mu0=1``, the quadratic energy is ``x.T*H*x/2`` and

  .. math::

     H=H_P+H_J+C+C^T,\qquad
     C=-\int_{S_a}\chi b_{Jr}\,dS+\int_{S_R}U b_{Jr}\,dS.

  Both directed cross terms, including current-tied diagonal terms,
  are retained. The lower ball, upper field and reflection are part
  of the complete form. Explicit integration of some terms does not
  eliminate the finite harmonic degree of the remaining terms.
* **Evolution:** ``dynamic_history.py`` integrates
  ``H*xdot = -D*x - f*a(t)``. The drive is
  ``a(t)=1+0.5*(1-exp(-t/20))`` for nonnegative time.
  Source QR and energy coordinates are invertible transformations.
  The symmetric energy part defines coordinates, but the raw
  nonsymmetric mass remains in the ODE. Its skew contribution is
  reported, not silently discarded.
* **Retained-equation checks:** ``dynamic_potential_pairing.py``
  integrates the lower potential flux, ``dynamic_weak_check.py``
  independently integrates electric work, and
  ``volume_current_pairing.py`` refines the volume-current terms.
  ``dynamic_faraday_balance.py`` requires matching history, geometry,
  test columns and current rates, then adds free-potential, current
  and upper/reflected flux once each.
* **Broader physical checks:** ``dynamic_patch_checks.py``,
  ``dynamic_upper_checks.py`` and ``dynamic_ribbon_checks.py``
  evaluate off-test boundaries and mapping. ``dynamic_volume_energy.py``
  and ``dynamic_boundary_power.py`` compare full energy and boundary
  power on the named trajectory. The steady checkers supply separate
  local, finite-patch and interface controls. Their finite-difference
  probes are diagnostics, not the evolution discretization.

What the numerical controls mean
--------------------------------

The current saved state has 3821 lower potential, 588 upper potential
and 1588 current coordinates (1539 regular/sheet and 49 logarithmic
current coordinates), in that order. The lower potential is a regional
spline/Fourier space, not a global SH expansion. The 11 diagnostic
columns select one axisymmetric test and cosine/sine pairs at apex
longitude indices ``m=1,6,12,20,24``. Selecting these tests does not
truncate the 5997-coordinate solution.

The saved trial defines the physical state. Its regional potential
coordinates, current coordinates, logarithmic interface terms and
geographic apex-longitude modes are not enlarged by raising a
quadrature count. Logarithmic functions represent allowed interface
regularity; they are not residual-fitting corrections.

The current assembly uses:

* lower scalar-source order 16, 256 target longitudes and tied-source
  order 80;
* transverse current-source order 40 and 48 along-line nodes in each
  of the closed/cap regions;
* relative-longitude Gauss order 96 on each half-period, using
  ``delta=+/-pi*t**4``.

The relative variable resolves the near-contact kernel without moving
sources, adding physical modes or globally increasing longitude
resolution. For full matrices, Fourier kernel moments are integrated
before applying current coefficients. Sparse scalar sources retain
their exact support; only supported local blocks become dense.

Four longitude workers own separate accumulators and reduce them in
fixed order. The full assembly requires ``OPENBLAS_NUM_THREADS=1``,
``OMP_NUM_THREADS=1`` and ``VECLIB_MAXIMUM_THREADS=1`` before launch.
This is a measured restriction of the local OpenMP OpenBLAS build,
not a mathematical requirement or a claim about every BLAS library.
Other serial recipe stages retain their explicit native-thread counts.

The queued observer refinements vary potential-source integration,
electric-work sampling and adaptive current integration. They hold
along-line order 48, the physical trial and the upper/reflected
harmonic degree 96 fixed. Agreement cannot establish convergence in
those unchanged directions. Shared source definitions also mean that
quadrature independence alone cannot detect every representation bug.

Audit units and conventions
---------------------------

The experimental arrays use length scale ``L=6371200 m`` and magnetic
scale ``B_scale=3e-5 T``; time remains in seconds. The lower sphere has radius
6500000 m, the upper sphere ``1.5*L``. Currents scale as
``B_scale/(mu0*L)`` in volume and ``B_scale/mu0`` on sheets; electric fields scale
as ``B_scale*L/(1 s)``. The energy unit is ``B_scale**2*L**3/mu0``. Thus the audit's
``mu0=1`` magnetic formulas do not drop the SI conversion from the
load law: ``boundary_electric`` explicitly uses ``mu0*L`` below and
``speed/L`` above. Do not interpret stored audit fields directly as
tesla, amperes or volts per metre.

Boundary vectors in this path use Cartesian components. Sphere normals
point radially outward from Earth's centre on both boundaries. Tube
labels use geographic longitude at the traced apex, not magnetic local
time; the field line need not keep that longitude along its length.

Independence of the later checks
--------------------------------

The full-check option is not a second, wholly independent solver:

.. list-table:: What each comparison changes and reuses
   :header-rows: 1

   * - Check
     - Independently evaluated
     - Still shared or fixed
   * - Retained Faraday
     - Source flux integrals and boundary electric work
     - Trial, source definitions, along-line rule and reflected harmonics
   * - Patches and ribbons
     - Off-test electric circulation, flux and endpoint mapping
     - Saved state/rate and field reconstruction
   * - Volume energy
     - Radial mixed-field integration, including potential/current terms
     - Complete potential forms, toroidal form and selected lower/current coupling
   * - Boundary power
     - Physical lower/upper currents and electric fields on fresh rules
     - Companion volume report and the same source definitions

In particular, the queued broad recipe supplies the newly assembled
lower/current coupling to ``dynamic_volume_energy.py``. Its report marks
``shared_lower_current_pairing=True`` and
``independently_refined_source_forms=False`` when that artifact is reused.
Agreement checks the assembly and the separately integrated portions;
it cannot certify the accuracy of that shared coupling or of the shared
potential/toroidal forms. Those need their own convergence evidence.
The current retained-Faraday observers independently reintegrate the
coupling only on their selected tests and saved rates, not all mixed
energy directions.

Even ``--full-checks`` has a bounded scope; its name means the broader
recipe, not every acceptance gate:

* Lower patches compare perimeter/source rules while holding flux
  quadrature at order 32 and magnetic reconstruction at the saved
  harmonic degree. That comparison does not establish convergence of
  either fixed control.
* Upper patches vary perimeter/interior quadrature, but retain source
  order 32 and the saved magnetic degree.
* Ribbons cover both closed and cap connections, at degrees 64/96 and
  orders 12/24. They stay within one connection region: the report
  explicitly records ``interface_crossing_ribbons=False``. Lower
  interface-crossing patches do not replace a three-dimensional
  transmission check across the separating surface.
* Volume energy varies radial order 80/120 while retaining its listed
  shared source forms and Green order 112. Boundary power varies its
  own surface/source rules and uses the finer volume report.

Review these controls on the same trajectory, then identify any remaining
interface, harmonic-tail or source-form checks needed for the intended
observables. Do not equate successful process exits, or the mere presence
of all recipe outputs, with a complete model-validation certificate.

Active artifacts
-----------------

All names below are relative to this directory; companion JSON files
record hashes and options. Existence of an output name in this list
does not claim that the calculation has finished.

**Prepared inputs**

* ``regional-closed-m28-cap-m20-complete.npz``: reference trial,
  equilibrium, work and drive.
* ``regional-closed-m28-magnetic-fields-l96.npz``: reusable field maps.
* ``regional-closed-m28-lower-relative-q16-n192-r96-t80.npz``:
  lower potential form.
* ``regional-closed-m28-upper-shear-q48-n256-k160.npz``:
  upper free-potential form.
* ``regional-closed-m28-current-field-l96-r40.npz``:
  particular-current self-energy.
* ``regional-closed-m28-lower-current-full-q16-s40-n128-near2048-f48.npz``:
  preceding coupling; only its verified sheet component is reused
  in the new full coupling.

**Completed preparation**

* ``regional-closed-m28-relative-current-parallel-runner-20261104.log``:
  parent recipe, commands, stage exits and disk checks.
* ``regional-closed-m28-lower-current-relative-q16-n256-s40-r96-f48-20261104.log``:
  numerical progress.
* The same coupling stem with ``.progress.npz``:
  atomic per-slice checkpoint, not a finished form.
* The same stem with ``.npz`` and ``.json``:
  completed coupling and report.

**Completed downstream outputs**

* ``regional-closed-m28-magnetic-energy-relative-current-l96.npz``:
  newly assembled energy.
* ``regional-closed-m28-dynamic-relative-current-l96.npz``:
  newly solved trajectory.
* That history stem with ``-faraday-initial.json`` and
  ``-faraday-refined.json``: signed balances joining the matching
  ``-potential-*``, ``-electric-*`` and ``-relative-{closed,cap}-*``
  reports. Read these terms together, not just one normalized maximum.

**Targeted observation refinements** (same history stem)

* ``-closed-s64-r128-control.json``: ten slices at matched source-angle
  order 64, comparing relative Gauss longitude integration with the
  completed adaptive observer.
* ``-closed-s96-r128.json`` and ``-cap-s96-r128.json``: all 48 slices
  in each volume region at source-angle order 96. A complete region,
  not a few favorable slices, enters the Faraday balance.
* ``-closed-s96-r192-control.json``: six slices, including the difficult
  lower endpoints, checking relative-longitude order 128 against 192
  after changing the source-angle nodes.
* ``-sheet-f48-64-96.json``: identical scalar sources and current rates,
  relative-longitude tolerance ``1e-10``, and sheet along-line orders
  48, 64 and 96. Check ``complete`` and individual levels before use.
* ``-faraday-third.json``: completed signed comparison using both full
  order-96 volume sweeps and the order-96 sheet integral, with the same
  refined potential/electric reports and the same saved history.

The closed-current sweep took 277 s; all three sheet levels together
took 759 s. At order 6 and 1 s, the sheet changes by 0.00157729
percentage points from 48 to 64 and 0.000306827 from 64 to 96. This
is a decreasing integration error indicator, not a rigorous bound.
The evolution's installed sheet form still uses order 48, explaining
most of the remaining retained-equation discrepancy. The third observer
does not update that form or re-solve the trajectory.

These controls refine integration only. They do not increase the state
space, move the separating surface or suppress its current. Volume
along-line order remains 48; potential-source order remains 16. No
agreement here certifies those unchanged integration directions.

**Off-test patch attribution** (same history and unchanged electric loops)

* ``-patch-flux-order48.json`` raises only the magnetic patch-area
  quadrature from 32 to 48. The largest flux change is below
  ``2e-14 V``; this does not address the harmonic cutoff.
* ``-patch-flux-cutoffs32-96.json`` uses
  ``dynamic_flux_check.py --degrees 32 48 64 80 96`` with one energy
  artifact. It selects existing coefficients rather than comparing
  differently prepared energy forms. The worst patch's reconstructed
  flux is not converged at degree 96.
* ``-patch-source-potential-q16-n384.json`` and
  ``-patch-source-potential-q24-n768-p48.json`` replace the free/tied
  lower potential flux with its untruncated source-kernel integral.
  They retain the same saved electric circulation and ODE rates.
* ``-patch-source-current-s64-n384-f48.json`` and
  ``-patch-source-current-s64-n768-f80-p48.json`` additionally replace
  the normal current flux with direct volume-FAC and sheet integrals.
  The regular upper/reflected contribution retains its stated harmonic
  degree. These observers do not change the installed evolution forms.
* ``-patch-source-potential-v{v}-leg{leg}-{level}-20261105.json`` and
  the corresponding ``-patch-source-current-...`` reports extend both
  rules to the three other saved strips. ``level`` is ``initial`` or
  ``refined``; all 24 patches and five times are covered. The full
  commands and source snapshots are recorded in each report. Their
  largest direct residual is ``3.65060 mV``, versus ``97.0205 mV``
  with the harmonic observer over the same patch/time set.
* ``-patch-source-current-s96-n768-f80-p48-20261105.json`` changes
  only the first strip's volume source-angle quadrature from 64 to 96.
  Its largest flux change is ``0.0728 mV``; the originally worst
  normalized patch changes by ``0.00138 mV`` at 5 s. This is a
  separate control, not a finer physical trial or an all-strip bound.

The perimeter RMS normalization is not the net induction-term scale.
At the worst original patch and 5 s, circulation is ``0.826514 V`` and
harmonic flux rate ``-0.908399 V``. The ``-0.0818852 V`` discrepancy is
0.174921% of the ``46.8126 V`` perimeter scale, but 9.01423% of the
larger net induction term. Report the voltages and both interpretations;
the smaller percentage alone understates the induction discrepancy.

The finer direct potential/current observer gives ``-0.827289657 V``
flux rate and ``-0.000775577 V`` residual on this same patch at 5 s.
The potential substitution changes flux by ``+0.099913481 V``;
the current substitution changes it by ``-0.018803823 V``. Together
they account for 99.05% of the original absolute defect. The two direct
rules differ by ``0.0000342 V`` there and at most ``0.0004435 V`` over
the six patches and five times of this selected strip. These differences
measure sensitivity, not rigorous error bounds. The unchanged steady
electric circulation is ``-0.000628209 V``; do not subtract it from the
reported dynamic residual or claim it is explained by magnetic-rate
truncation. Other strips, ribbons, the remaining harmonic terms and
independent energy balance are separate checks.

``dynamic_electric_check.py`` independently refines the electric side
on selected saved patches. ``--rules 24:32 24:48 48:48`` changes source
integration first, then perimeter integration. The report retains FAC,
tied-potential, free-potential and driving contributions, all saved
times and the original circulation. Individual contributions need not
vanish: only their physical sum is constrained by Faraday. This control
uses no magnetic reconstruction or assembled work matrix. For example::

    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        python docs/validation/igrf_interface_transmission_2026-10-24/dynamic_electric_check.py \
        --patch-report docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-dynamic-relative-current-l96-lower-patches.json \
        --field-file docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-dynamic-relative-current-l96-lower-patches.parts/v0.7-leg0-q24-s32.npz \
        --patches 0 --rules 24:32 24:48 48:48 --workers 2 \
        --output /private/tmp/igrf-electric-loop-control.json

As with the other Python-worker diagnostics, set all native numerical
thread counts to one. Preserve an existing report; use a new output
path for each changed control.

The completed ``-electric-loop-v0.7-leg0-20261105.json`` retains the
same trajectory and original patch. Source refinement 32 to 48 changes
its steady circulation by ``2.81e-12 V``; perimeter refinement 24 to 48
changes it by ``2.58e-14 V``. The residual remains ``-0.628209 mV``.
The FAC/sheet, tied-potential and free-potential contributions are
``+354.798174``, ``+369.937044`` and ``-725.363427 mV``. The lower drive
is zero. Their sum reproduces the independently integrated total to
better than ``7e-14 V``. This rules out those integration directions
as an explanation of the residual, not every possible spatial or
assembly error. No corrective voltage or residual subtraction is used.

``regional-closed-m28-steady-local-weak-strong-20261105.json`` checks
the same equilibrium on the closed-side window used by the original
worst patch. At order 6, weak work and weighted curl are ``+0.168730``
and ``-0.168264 mV``. Their ``0.0004652 mV`` identity defect is 0.276%
of the nonzero work. Order 4 was inadequate for this small quantity;
its identity defect was ``0.175376 mV``. This compares two physical
integrals, not an assembled equation. It identifies a nonzero curl in
the represented field, but neither certifies spatial convergence nor
tests a window crossing the singular interface.

The stopped serial run's ``...-f48-20261103.progress.npz`` preserves
16 completed slices. It is not the active checkpoint and must not be
resumed using changed source hashes. Its source is preserved in
``relative-current-serial-source-20261104.json`` and
``relative-current-serial-drivers-20261104.json``.

Coupled steady spatial control
------------------------------

``steady_spatial_check.py`` restricts only the free lower-potential
space to nested meshes. For the exact knot-insertion map
``T=diag(T_lower,I)``, it solves ``(T.T D T)y=-T.T f`` and evaluates
``x=T y`` in the original physical coordinates. All FAC, sheet and
upper-potential amplitudes respond; both Hall cross directions remain.
This differs from the older ``potential_space_check.py`` experiment,
which held the currents fixed while correcting the potential block.

The 4/8/16-interval study uses 3645/4429/5997 coordinates. The original
16-interval equilibrium is retained; the two restricted systems are
re-solved. All three retained residuals are below ``2.6e-15``. Random
coarse scalar fields and physical gradients match their fine embedding
to below ``5.1e-16`` relative norm. The 4- and 8-interval states differ
from the 16-interval state by ``1.03880e-4`` and ``1.66723e-5`` in the
relative dissipation norm. These are algebraic and embedding checks,
not evidence that the off-test electric loops converge.

The physical checks are complete. Every state is evaluated in one batch
on the same four lower strips and mapped upper paths. Outputs retain
electric circulation, volume/sheet current continuity and steady
closed/cap endpoint voltages. Steady magnetic rates vanish, so this
comparison uses no magnetic-flux reconstruction or energy matrix.
The work quadrature, longitude bandwidths and current spaces are fixed;
agreement cannot certify those directions or dynamic accuracy.
Maximum absolute lower loops decrease from 162.108 to 14.984 to
2.74349 mV; closed ribbon defects decrease from 255.472 to 26.709 to
1.05222 mV. Upper loops instead give 26.590/9.06736/9.50690 mV and
cap ribbons 33.415/8.20959/7.57898 mV. These probe-set maxima do not
imply monotonic improvement on every individual patch. Current
continuity remains below ``7.2e-10`` below and ``5.2e-12`` above in
the respective perimeter current norms.

Run with one native numerical thread per Python worker::

    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        python docs/validation/igrf_interface_transmission_2026-10-24/steady_spatial_check.py \
        --steady docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-cap-m20-complete.npz \
        --patch-report docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-dynamic-relative-current-l96-lower-patches.json \
        --intervals 4 8 16 --workers 4 \
        --output /private/tmp/igrf-coupled-steady-spatial.json

``--prepare-only`` saves the states before field integration. Repeating
the same command without that flag resumes the states and any completed
strips, provided inputs and code hashes match. Completed reports are
not overwritten. The active artifact is
``regional-closed-m28-steady-spatial-4-8-16-20261105.json``; do not
launch another writer to it. Source, geometry and results of the
separate boundary-power job are unchanged.

Upper/cap plateau control
-------------------------

``upper_closure_check.py`` changes one physical space at a time and
re-solves the complete work form. Its upper controls select native
harmonic or regional scalar columns before mapping back through the
saved invertible coordinate matrix. Its cap controls reuse
``cap_ladder.py:nested_cap_space``, preserving whole balanced FAC
columns, closed currents, logarithmic FACs and separating sheets.
The shared ``coupled_steady_state`` operation now accepts the position
of the restricted block; all other coordinates remain free.

The active ``regional-closed-m28-upper-closure-20261105.json`` contains
ten saved controls and the original baseline. Retained residuals are
below ``1.3e-14``; raw upper-coordinate embedding errors are below
``5e-14``. Physical loop observations are complete. The first perimeter/source
rule evaluates all states together; subsequent rules refine only the
unchanged baseline. Two global area/longitude rules independently
reintegrate its retained upper potential equations. These have no
lower-boundary load, so their work discrepancy isolates upper assembly
accuracy without using a total power cancellation; these global work
rules are still running.

The largest upper loop falls from 102.054 to 19.6280 to 9.50690 mV
as SH degree increases 8/12/16. Interface longitude orders 4/8/12 give
107.519/46.1198/9.50690 mV. Cap longitude orders 12/16/20 instead give
7.47280/9.81957/9.50690 mV. Radial controls are nonmonotonic on these
probes; do not select a coarser state because of favorable cancellation.
Baseline source refinement 32 to 48 changes loops by at most
``1.81e-13 V``; perimeter refinement 24 to 48 changes them by at most
``2.76e-13 V``. The maximum normalized current defect is ``5.15e-12``.
This isolates a real spatial/assembly residual rather than either
tested observation quadrature, but does not yet distinguish remaining
upper approximation error from work-integration error.

The reproduction command is::

    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        python docs/validation/igrf_interface_transmission_2026-10-24/upper_closure_check.py \
        --steady docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-cap-m20-complete.npz \
        --cases upper-degree:8 upper-degree:12 upper-radial:4 upper-radial:6 \
            upper-longitude:4 upper-longitude:8 cap-degree:6 cap-degree:9 \
            cap-longitude:12 cap-longitude:16 \
        --rules 24:32 24:48 48:48 --work-rules 48:128 72:192 --workers 4 \
        --output /private/tmp/igrf-upper-closure-control.json

Use ``--prepare-only`` to stop after saving states. Matching incomplete
runs reuse those states, completed patch fields and per-longitude
work moments. Do not launch another writer to the active output.
This control adds no physical mode and supplies no energy or dynamic
acceptance claim; coarser-space sensitivity alone cannot prove the
finest available upper representation is sufficient.

Reproduction and preservation
-----------------------------

Run from the repository root in the project's numerical environment.
To inspect the exact current sequence without starting work::

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:../kompe/src \
        python docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py \
        --relative-current --dry-run

**Do not launch a second writer.** The active runner already owns its
outputs. After a verified interruption, inspect the dry run and use
``--resume-at`` with the exact output basename. Numerical checkpoint
signatures require matching inputs, code and quadrature. Execution
worker count and slice budget may change; physical options may not.
Source preparation repeats on resume, but completed volume slices do
not. A partial checkpoint or an NPZ without its final report is not a
completed validation artifact.

The recipe refuses existing completed outputs and stops for low disk
space. Preserve source snapshots, manifests and results, including
failed controls: they distinguish causes that have already been tested.
Documentation edits do not authorize new numerical runs or relabelling
old evidence.

Focused component checks do not start a full physical solve::

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:../kompe/src \
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        pytest -q -p no:cacheprovider --backend numpy --data-source fallback \
        tests/test_igrf_current_flux.py \
        tests/test_igrf_validation_workflow.py \
        tests/test_igrf_potential_current_energy.py \
        tests/test_igrf_dynamic_validation.py \
        tests/test_manufactured_singular_induction.py

Read-only implementation review, 4 November
-------------------------------------------

The review covered current coupling integration, checkpoint/component
reuse, explicit energy assembly, evolution and signed Faraday accounting.
It did not re-audit all PynaMIT/Kompe code or establish continuum validity.
No new defect invalidating the active recipe was identified in those
paths.

The five-file component selection above passed 267 tests during this
review. It covers current integration, worker equivalence, energy signs
and cross terms, matched-history Faraday accounting, workflow boundaries
and the singular manufactured benchmark. This is a NumPy/CPU experimental
path check, not a full PynaMIT/Kompe or JAX regression run.

Remaining cleanup, deferred until the current results are frozen:

* The standalone ``volume_current_pairing.py --workers`` diagnostic
  documents single-threaded native BLAS but does not enforce it at its
  CLI boundary. ``dynamic_weak_check.py`` and
  ``dynamic_boundary_power.py`` likewise rely on their launcher for
  thread settings. The full current assembly does enforce them. The
  current recipe configures its threaded electric checks with one
  native thread, and its adaptive volume observers use one Python
  worker. This does not invalidate this run; align these standalone
  entry points afterward without spreading checks into inner kernels.
* Active calculations still import reusable geometry/source code from
  ``../igrf_interface_potential_audit_2026-10-14/`` and
  ``scripts/tools/check_igrf_*.py``. ``steady_check.py`` installs those
  import paths. These are live dependencies, not obsolete directories.
  Consolidate them by scientific role after the present results are
  frozen, with import and provenance tests.
* ``dynamic_potential_pairing.py --weak-report`` is an older CLI
  adapter. The active recipe already supplies history, fields and
  columns directly. Remove the adapter only after checking archived
  reproduction needs; it is not another numerical formulation.
* The recipe intentionally hardcodes this benchmark's artifact names
  and 11 retained scalar tests. Keep it an explicit experiment, not
  a general workflow framework. Do not describe its selected tests
  as coverage of every row or the full model.

Review the completed initial/refined comparisons before structural
changes, rather than waiting indefinitely for every validation gate.
A correctness defect would take precedence over that pause.
Independent periodic/adaptive and manufactured checks should survive
cleanup: deleting a different formulation merely because it looks
duplicated can remove the independent evidence.

Historical evidence
--------------------

The former overviews are preserved in full, beneath snapshot notices:

* ``overview_2026-11-04.rst`` and ``implementation_2026-11-04.rst``:
  the public and implementation pages before this documentation review.
  These retain the detailed quadrature ladders, failed candidates,
  benchmark timings and older reproduction commands.
* ``HISTORY.rst`` and ``overview_2026-10-28.rst``: earlier records.
* ``current-block-benchmark-20261104.json`` and
  ``current-block-full-pilot-20261104.{npz,json}``: performance and full
  slice equivalence controls.
* ``cap-slice47-angle40-target128-relative96-blocked-workers4-20261104.json``:
  the independent near-contact worker control.
* The named ``cap-slice*`` and ``{closed,cap}-slices*`` reports in the
  snapshots retain fixed-field quadrature evidence and executed sources.

Historical commands reproduce their named trials, not necessarily the
active one. New summaries belong in the current pages and new numerical
evidence in its own reports; do not append contradictory status claims
to frozen snapshots.
