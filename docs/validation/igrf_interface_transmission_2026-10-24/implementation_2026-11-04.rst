.. warning::

   Historical snapshot, preserved on 2026-11-04 before the documentation
   review. The original text below is unchanged. References to "current",
   "running" or "complete" concern the named experiment, not today's
   acceptance status. Start with docs/source/igrf_validation.rst and this
   directory's README.rst for the selected model and active workflow.

IGRF experimental implementation
================================

This directory holds the active direct-source IGRF validation trial and
its development evidence. It is not a second public simulation API.
The selected equations, current acceptance status and remaining gates
are in ``docs/source/igrf_validation.rst``.

Start here
----------

**Current status, 4 November: the direct-relative potential rebuild and
new trajectory are complete. Retained Faraday checks locate the remaining
order-6 discrepancy primarily in cap-volume current coupling, not the
potential term or electric work. A verified four-worker implementation
is now rebuilding the current coupling on a fresh output; the earlier
16-slice checkpoint is preserved. Full physical acceptance remains open.**
The current trajectory is
``regional-closed-m28-dynamic-relative-potential-l96`` (SHA256
``787297633599919471c278f669efcf5147dbe11fe08f9531e2a3f7b6b5746422``).
It retains all 5997 coordinates and passes the unchanged energy-rank gate.

On this trajectory, the refined order-6 Faraday discrepancy at 1 s is
0.0229551% of the paired equation scale. Its cap-current assembly/observer
difference is 0.0223982%; the corresponding potential difference is
0.0000005623%. The signed source-family ledger closes to roundoff.
These are differences between independently evaluated forms, not proof
of which current quadrature is accurate. The largest individual-component
Faraday discrepancy remains 0.393576% (column 823 at 5 s); paired norms
must not hide it. Not every retained moment improves under refinement.

At the user's request, continuation PID 30066 and ribbon-check PID 91808
were stopped before the full boundary-power calculation. All completed
results, source preparations and the trajectory are preserved. Lower
and upper patch reports completed; the interrupted ribbon log is partial
evidence, not a completed check. Volume-energy and full boundary-power
checks were not run on this history. Their completion would not by itself
resolve the known cap-current discrepancy.

The immediate diagnostic uses selected along-line slices of the saved
cap currents. Compare source angle, absolute target longitude and relative
source longitude separately, with the same tests, current amplitudes and
trajectory. The assembled coupling uses source order 40 and 2048 source
longitudes near the lower endpoint; the refined observer uses order 64
and adaptive relative longitude. A different result after changing both
is not yet a one-parameter convergence result. Do not rebuild the complete
form or restart the broad queue until these cheaper controls identify a
supported correction. The continuation now stops after retained-equation
comparisons by default; ``--full-checks`` explicitly enables the broader
boundary, ribbon and energy stages. This is a review point, not an
automated assertion that a chosen residual threshold certifies the model.

Focused cap-current controls, 2 November
------------------------------------------------------------

The dominant order-6 discrepancy is now localized to the assembled
source-longitude quadrature near the lower endpoint. On the unchanged
trajectory, the last along-line node (index 47, fraction
``0.9993855036262131``) accounts for 94.57% of the cap discrepancy's
magnitude at 1 s, with signed-vector alignment ``0.9999906``. This is
not a replacement of the trajectory or a fitted correction.

With source-angle order 40 fixed, the last-slice discrepancy from
adaptive relative-longitude integration is:

.. list-table:: Order-6 pair at 1 s, percentage of the complete equation scale
   :header-rows: 1

   * - Periodic source longitudes
     - Discrepancy
     - Integration time, excluding preparation
   * - 2048
     - 0.0211826%
     - 18.2 s
   * - 4096
     - 0.00187962%
     - 45.2 s
   * - 8192
     - 0.0000549644%
     - 85.2 s

The adaptive integral took 99.6 s. All five tested longitude-order pairs
at all four nonzero times improve on this ladder. The largest paired
last-slice discrepancy at 8192 is 0.000201165% (order 24 at 1 s), so
neither 8192 nor any other count is declared universally sufficient.
Doubling target longitudes from 128 to the assembly's 256 changes the
2048-source order-6 result by only ``6.61e-12`` percentage points.
The records are ``cap-slice47-angle40-target128-periodic{2048,4096,8192}-20261102.json``,
``cap-slice47-angle40-target256-periodic2048-20261102.json`` and
``cap-slice47-angle40-target128-adaptive-20261102.json``. They preserve
the original tests, rates, geometry hashes, quadrature and executed code.

Slice 45 supplies separate angle/target controls: source-angle order
40-to-64 changes the order-6 moment at 1 s by ``6.26e-6`` percentage
points, and 64-to-96 by ``1.36e-8``. Doubling target longitudes at order
40 changes it by ``4.50e-12``. These use
``cap-slice45-angle96-target128-adaptive-20261102.json`` and
``cap-slice45-angle40-target256-adaptive-20261102.json`` alongside the
saved initial/refined cap observers. These small differences and the
adaptive error estimates are not full-volume accuracy bounds.

The near-source kernel needs finer integration than the smooth current
field itself. No new FAC modes, field-line displacement, excluded region,
regularization or changed boundary law was used. A low-degree dipole
regression reproduces this periodic-to-adaptive convergence on unchanged
curved currents. The focused current/workflow suite passes 148 tests;
Ruff formatting/checks and the warning-as-error Sphinx dummy build pass.

The correction below addresses this localized integration. Do not
subtract these measured residuals from a history or equate observer
convergence with a corrected evolution. All potential rows and the
complete same-trajectory validation remain to be checked. The bounded
one-slice full-matrix pilot has completed; the focused continuation below
does not launch the broad validation queue.

Direct relative-longitude current coupling
------------------------------------------------------------

The numerical correction is implemented in ``volume_flux_pairing`` and
available to full preparation as ``lower_current_coupling.py --relative-order``.
It integrates the unchanged current kernel with
``delta = +/-pi*t**4`` and ``d|delta| = 4*pi*t**3 dt``, on both halves
of the period. This is the same change of variable as the direct
potential-source energy form. There is no special endpoint fraction,
source displacement, local model distance, smoothing or extra state.

For Fourier current coefficients ``j_k``, integrate the actual kernel's
moments ``integral K(delta)*exp(i*k*(v_target+delta)) ddelta`` first,
then apply ``j_k``. This preserves every current column without
expanding all current fields at every kernel point. Point/source-angle
blocks bound memory, and sparse scalar tests retain their exact support.
Dense/sparse full-matrix versus contracted-field identities are tested.
Periodic and adaptive rules remain explicit independent controls.

Current coefficients are applied after all target-point blocks have
contributed to a kernel moment, not repeatedly inside that loop. The
real endpoint control ``cap-slice47-angle40-target128-relative96-factored-20261102.json``
changes by at most ``1.36e-24`` absolute under this reassociation.
The full-basis pilot also exposed unnecessary sparse multiplication:
408 of 689 sampled main-thread stacks were in ``csc_matvecs``. Global
charges remain sparse, but each small supported point/column block is
now made dense for BLAS. A representative 128-by-1000 block with 968
Fourier moments took 4.63 ms instead of 51.6 ms, including conversion,
and changed by ``2.25e-16`` relative. This is a block benchmark, not
an end-to-end assembly speed claim.

On the endpoint slice above, relative order 96 (192 total Gauss nodes)
agrees with the adaptive observer to ``3.27e-10`` percentage points or
better across the tested longitude pairs and times. It takes 19.2 s
versus 99.6 s for the adaptive check. Order 48 is not sufficient for
every tested moment: its largest difference is 0.000468757%.
The saved reports are ``cap-slice47-angle40-target128-relative{48,96}-20261102.json``.
Increasing the fixed order from 96 to 128 changes the tested pairs by
at most ``5.92e-10`` percentage points (maximum absolute change
``2.53e-25``). The finer report is
``cap-slice47-angle40-target128-relative128-20261102.json``; its
integration took 31.0 s. This adds a fixed-rule refinement check rather
than relying solely on agreement with the adaptive integrator.

At source-angle order 64, additional relative-order-96 controls cover
closed fractions 0/40/44/47 and cap fractions 40/44/46/47 of the existing
48-point along-line rule. Maximum paired differences from the matching
adaptive reports are ``2.16e-11`` and ``1.29e-9`` percentage points,
respectively. These controls are saved as
``{closed,cap}-slices-angle64-target128-relative96-20261102.json``.
They validate the changed longitude quadrature on fixed fields, not
the unchanged angle/along-line rules or a new trajectory.

Full preparation now visits geometric panels once, emitting sparse
source blocks directly. It does not repeat the same geometric/basis
evaluation for successive blocks of potential columns, or compute
unused scalar harmonic moments. A regression compares this preparation
with independently prepared individual columns.
The full source table contains 639488 points and 271402240 nonzeros.
Single-pass preparation took 275.8 s; complete preparation took 283.5 s.
The initial complex-Fourier full-matrix pilot completed one closed
slice in 1350.5 s, including 271.8 s preparation. Its contraction with
the saved IGRF current rates agrees with direct field integration to
``4.54e-15`` relative norm. The preserved checkpoint is
``regional-closed-m28-lower-current-relative-q16-n256-s40-r96-f48.npz``
with suffix ``.progress.npz``. Its driver source is archived in
``relative-current-pilot-20261102-source.json`` and its kernel driver
in the completed ``closed-slice0-angle40-target256-relative96-20261102.json``.
This historical checkpoint is not resumed with changed implementation
hashes and is not a complete coupling form.

The optimized implementation uses real cosine/sine coefficients and
groups targets with the same longitude. Their source geometry is
identical, allowing the existing shared-source Cartesian-product kernel
instead of expanding geometry separately for each target. No integration
node, coefficient or physical mode changes. The actual closed-slice
control falls from 45.0 s to 7.0 s; the cap endpoint control takes 3.5 s
instead of 19--23 s. Maximum paired changes are ``1.68e-12`` and
``2.61e-11`` percentage points, respectively. The records are
``{closed-slice0-angle40-target256,cap-slice47-angle40-target128}-relative96-real-20261103.json``.
These are contracted controls, not whole-assembly speed claims.

The first optimized pilot was stopped during source preparation when
large temporary regional-basis arrays caused memory pressure. No new
volume slice or trajectory was saved by that attempt. Preparation now
evaluates basis traces in blocks of at most 1024 points and differentiates
fluxes in blocks of at most 256 fields, while retaining a single geometry
traversal and the identical quadrature. Tests span both block boundaries,
continuous/nodal sources, individual columns and combined fields. The
440-test selection passed before this last memory change; the 199-test
current/source-potential selection passed afterward. The full source
table's mathematical size is unchanged; these are workspace bounds,
not physical resolution settings.

The new bounded full-matrix pilot uses
``regional-closed-m28-lower-current-relative-q16-n256-s40-r96-f48-20261103.npz``
with ``--stop-after-volume-slices 1``. This budget writes an unfinished
checkpoint, never a completed form. Removing the budget resumes the
same quadrature; tests verify that doing so neither invalidates nor
repeats completed slices. ``--sheet-pairing`` reuses the unchanged sheet
term from the verified completed coupling. It checks the trial, geometry,
quadrature and actual potential/current maps, and retains that component
across volume checkpoints. This is reuse of an independent term, not
deletion of sheets or their cross energy.

The first bounded-workspace attempt later disappeared without a saved
slice or completed output; its exit cause was not captured. The logged
restart on 3 November uses ``continue_source_completion.py
--relative-current --pilot`` in a separate process session. Its parent
log is ``regional-closed-m28-relative-current-pilot-runner-20261103.log``;
the numerical log is
``regional-closed-m28-lower-current-relative-q16-n256-s40-r96-f48-20261103.log``.
The parent records stage success or a nonzero child exit, and the
numerical process enables Python's fault handler. Each preparation block
and source-angle integration block reports progress with elapsed time.
These log messages are progress evidence, not resumable source data:
the numerical checkpoint is still written after a complete volume slice.
The logging/pilot regression selection passes 202 tests.

The optimized pilot finished successfully in 685.5 s, including 279.6 s
preparation; the first closed-slice integration took 402.8 s. The
corresponding earlier pilot took 1350.5 s overall, with about 1079 s
after preparation. The complete closed-slice matrices agree to
``1.02496e-13`` relative Frobenius difference (maximum absolute
``1.75437e-17``). All checkpoint entries are finite, the cap contribution
is still zero, and the reused sheet contribution is exactly unchanged.
This verifies the optimization, not a new trajectory or Faraday residual.

On 4 November, all 21 checkpoint provenance files were verified unchanged
and the focused continuation was started in a separate process session.
Its parent log is ``regional-closed-m28-relative-current-runner-20261104.log``;
the numerical stage appends to the existing 20261103 log. The first
completed slice and the sheet contribution are reused; source preparation
is repeated. Preflight found 26.36 GiB free and the runner logged 29.6 GiB
at stage start, both above its 24 GiB requirement. This serial run was
later stopped at 16 completed slices after the full optimization control
below passed. Its command is preserved in the parent log.

The current four-worker continuation uses a fresh coupling basename
ending ``20261104.npz`` and is launched with::

    python docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py \
        --relative-current

It reuses the completed potential energy, rebuilds the volume coupling,
checks the unmodified energy-rank gate, re-solves, and independently
checks retained Faraday equations on the new trajectory. Full off-test
checks remain opt-in. The saved trajectory is still unchanged until
this preparation and re-solve finish. Do not launch a second writer;
after an interruption, ``--resume-at`` must name the new output, with
its unchanged implementation and inputs.

Block reuse and longitude workers, 4 November
------------------------------------------------------

A six-second sample of the running serial assembly found substantial
indexed copying and repeated sparse support preparation. Each fixed
charge block was extracted and densified again for each of ten angle
blocks. The revised loop prepares it once and accumulates contiguous
support runs through slice views, without gathering and writing back
``tested[columns]``. All nonzero support, quadrature nodes and physical
current columns are retained. One longitude group at a time bounds
the dense scalar workspace; there is no full dense source table cache.

Optional longitude workers accumulate private kernel moments and
combine them in fixed order before applying the current map. Their
moment storage scales as tests times angles times legs times Fourier
coordinates per worker, not as a point-by-source kernel. Native BLAS
must use one thread with multiple workers, following the independently
reproduced local OpenMP concurrency restriction. Single-worker use
remains the default, including small diagnostic calculations.

``current-block-benchmark-20261104.json`` records all 4219 scalar tests
and 1588 current coordinates at eight of the unchanged 256 target
longitudes (19984 source-test points). The serial baseline with eight
BLAS threads took 12.48 s, the reused-block version with eight BLAS
threads took 10.34 s, and two/four longitude workers with one BLAS
thread took 10.05/7.19 s. The maximum relative difference from the
baseline was ``1.88e-16``. These include current-map application but
exclude source preparation; they are not whole-slice speed claims.
The original assembly continued concurrently during these benchmarks.

The independent near-contact cap endpoint control also passes:
``cap-slice47-angle40-target128-relative96-blocked-workers4-20261104.json``
changes by ``4.41e-14`` relative norm from the previous real-Fourier
implementation, or at most ``2.37e-10`` percentage points of the paired
equation scale. Integration took 2.92 s. This compares fixed fields,
not a corrected trajectory or a new Faraday acceptance result.

The current/workflow/energy regression selection passes 209 tests.
The new concurrent test launches a fresh one-BLAS-thread process and
checks both current regions, logarithmic fields, sparse/dense tests,
gapped support, empty groups and repeatability with two/four workers.
Driver tests also check the safe native-thread configuration and
resuming unchanged quadrature with a different worker count.
Ruff formatting and checks pass. The complete-slice control,
``current-block-full-pilot-20261104.{npz,json}``, took 148.15 s, versus
about 403 s for the preceding serial implementation. Its entire
4219-by-1588 matrix agrees with the preserved original pilot to
``1.02491e-13`` relative difference (maximum absolute ``1.75437e-17``).
This is an approximately 2.7-fold integration speedup, not an assumed
speedup of source preparation or every subsequent validation stage.

The 20261103 assembly was stopped after verifying its finite 16-slice
checkpoint. ``relative-current-serial-source-20261104.json`` and
``relative-current-serial-drivers-20261104.json`` preserve its exact
source. Its checkpoint has not been changed or relabelled: do not
resume it with the revised source hashes. All prior evidence remains.

The fresh four-worker run is recorded in
``regional-closed-m28-relative-current-parallel-runner-20261104.log``;
the numerical stage log ends ``-f48-20261104.log``. Preparation uses
one native thread, followed by four longitude workers; the complete
control's source preparation took about 16.5 minutes. Other serial
recipe stages retain their previous native-thread settings. The
single-slice rate suggests about 4.25 hours for fresh assembly including
preparation, but is not a bound for the unmeasured cap slices or checks.

The overlapping control increased swap use. Before restarting, two
unused regular files explicitly reported by Git as garbage,
``.git/objects/pack/tmp_pack_PAsRqz`` and ``tmp_pack_6P1WLu``, were
verified not open and removed under the existing cleanup approval.
This reclaimed about 7.53 GiB; the 14 indexed packs, 36043 packed
objects, source files and validation evidence were unchanged. These
abandoned temporary files are regenerable, not saved results.
The new runner recorded 25.83 GiB free at launch.

Previous trajectory and potential-quadrature diagnosis
------------------------------------------------------

The preceding trajectory,
``regional-closed-m28-dynamic-near-source-l96`` uses the complete
near-endpoint current-coupling rebuild, retains all 5997 coordinates,
and starts from the same actual equilibrium. The energy gate passes
without clipping or truncation (minimum ``1.15777e-10`` against
``3.48863e-11``); the conditioning margin remains narrow.

The same-trajectory ``-faraday-refined.json`` includes independently
integrated electric work, both complete volume-current regions and
the separating sheets. Its paired Faraday discrepancies, as percentages
of the respective equation scales, are:

.. list-table:: Near-source trajectory: historical, nonconverged observations
   :header-rows: 1

   * - Longitude order
     - 1 s
     - 5 s
     - 20 s
     - 60 s
   * - 6
     - 0.02055%
     - 0.002837%
     - 0.0003827%
     - 0.0001466%
   * - 12
     - 0.006615%
     - 0.001430%
     - 0.0004422%
     - 0.00009571%
   * - 20
     - 0.01144%
     - 0.001897%
     - 0.001497%
     - 0.001958%
   * - 24
     - 0.03528%
     - 0.007368%
     - 0.01004%
     - 0.01039%

The order-6 error at 1 s was 10.7022% on the preceding trajectory.
This improvement also holds in absolute units, not only after
normalization. The largest individual-component relative error is
0.3395% (column 823 at 5 s, absolute defect ``1.4143e-17``); paired
norms must not conceal it. Equilibrium rates are checked in absolute
units rather than normalized by nearly zero values.

Some discrepancies grow between the initial and refined observations.
The dominant tested sensitivity is now potential integration, so the
four completed controls vary its source order, longitude sampling, kernel order
and FAC-tied source order separately. They freeze this trajectory and
reuse the same refined current/electric observations, producing a new
signed Faraday ledger for each control. Commands and the executed
one-off driver are preserved in
``regional-closed-m28-dynamic-near-source-l96-potential-controls.launch.json``;
the matching ``.log`` records progress. No new magnetic assembly or
physical resolution increase is part of these controls.

The largest paired changes, as percentages of the equation scale, are
``0.003867%`` for source order 16-to-20, ``0.000003456%`` for kernel
order 336-to-672, ``0.171823%`` for longitude sampling 384-to-512,
and ``0.002280%`` for FAC-tied order 80-to-160. In particular, longitude
refinement raises the order-6 discrepancy at 1 s from 0.02055% to
**0.189366%** on the unchanged trajectory. The earlier result is not a
quadrature certificate. The summary and all signed comparisons are
preserved under ``-potential-controls-summary.json`` and the individual
``-faraday-control-*`` reports. No control changes the physical trial.

The source-only ladder 12/16/20 has decreasing increments (for order 24
at 60 s, 0.01085% then 0.001447%), but this does not certify the other
axes. The evolution used source order 12: a better observer can expose
the assembly error rather than reduce the residual. Resolve longitude
integration before choosing a joint source/tied refinement and rebuilding
the affected form. Early-time cap-current integration remains a separate
contribution; potential refinement alone cannot certify Faraday.

``potential-controls-regressions-20261102.xml`` records 110 passing
source-energy tests, including independent solid-harmonic and Fourier
integrals, sheared nearby curves, signs, cross terms and exact-support
compression. These checks validate components, not the full trajectory.

Full acceptance remains open: these retained-test results do not
certify off-test boundaries, complete ribbons, interfaces, independent
full energy, the unchanged along-line quadrature or the finite-degree
upper/reflected contribution.

Direct physical-term assembly
-----------------------------

``magnetic_forms.py`` now states the energy and lower flux as their
physical contributions. ``source_completed_energy.py`` reads the saved
field traces and component forms, **not the old energy matrix** or a
history of corrections. With audit units ``mu0=1``, it assembles

.. math::

   H = H_P + H_J + C + C^T, \qquad
   C = -\int_{S_a}\chi b_{Jr}\,dS
       +\int_{S_R}U b_{Jr}\,dS.

The potential form includes the all-space lower energy, finite-domain
reflection and upper contribution. The current-tied potentials enter
the same forms, including their diagonal cross terms. No symmetry,
positivity correction, physical cutoff or new state is imposed.
The lower flux is the sum of the free lower potential, particular
current, and upper/reflected regular field. It no longer needs a
truncated observer as a baseline with successive replacements.
``dynamic_faraday_balance.py`` now uses that direct sum too. The former
subtract/add identity is covered by a focused regression test, rather
than recomputed as a dependency of every new source observation.
On the saved near-source trajectory, ``-faraday-direct-formatted-20261102.json``
agrees with the earlier refined ledger to ``2.98e-23`` absolute.
This simplifies the diagnostic; it does not reduce its physical error
or constitute a new independent validation.

The potential observer takes ``--history``, ``--fields`` and ``--columns``
directly. It integrates only the lower free-space potential contribution,
including current-tied potentials, and compares it with the exact lower
form recorded by the evolution. It does not open the solution ancestor,
need harmonic field traces, or read an earlier Faraday result. Its report
is not itself a complete Faraday test: the current, reflected field and
independent electric work are joined in ``dynamic_faraday_balance.py``.
The alternative vector-potential current observer also adds the physical
terms directly; it no longer repairs a truncated magnetic observer.

The now-stopped continuation supplied ``--weak-report``. A
temporary CLI adapter reads only its history, test indices and identity,
then obtains the declared field file from the energy manifest. It does
not use the old report's numerical moments or implementation hashes.
That temporary adapter can now be removed in a separate cleanup.
New and resumed recipes already use the direct inputs. No numerical
source-integration change was made when the continuation was stopped.

The real saved near-source history passes the direct-input preflight,
including hashes of its evolution energy, energy manifest and installed
lower source form. Rejoining its existing physical moments produces
bit-for-bit identical Faraday terms in
``-faraday-independent-inputs-20261102.json``. This checks the refactor,
not new quadrature or convergence. The final focused suite records
597 passing tests in ``direct-observer-input-final-regressions-20261102.xml``;
Ruff formatting/checks and the warning-as-error documentation build pass.

``regional-closed-m28-magnetic-energy-direct-l96`` reproduces the
previously completed matrix to ``9.16e-18`` relative Frobenius norm;
the maximum entry difference is ``1.11e-16``. Assembly, writing and
its spectrum diagnostic took 37.3 seconds, reusing the expensive
component integrals. The saved ``-direct-forms-check.json`` on the
corrected history also checks state/rate energy pairings and all
three flux terms. Its maximum absolute flux reassociation difference
is ``2.98e-23``. This is algebraic equivalence, not an independent
physical-validation result; no new trajectory was needed.

Independent tests additionally integrate Cartesian potential fields
through the lower ball and the gap, and check the reflected flux
against a differentiated regular solid-harmonic field. The four potential
controls completed before the shared drivers were refactored; their
recorded executed sources and results are unchanged.
``direct-forms-full-regressions-20261102.xml`` records 289 passing
focused tests. Ruff and the warning-as-error Sphinx dummy build pass.

``benchmark_local_quadrature.py`` compares fixed periodic and adaptive
relative-longitude integration on small fixed IGRF probes. The saved
``-longitude-benchmark.json`` contains both legs, both current regions,
and the four nonzero-time rate fields. Away from the endpoint, 128
periodic nodes agree with the adaptive result to roundoff. Near it,
2048 nodes differ by about 0.002% of the probe maximum norm; tightening
adaptive tolerance from ``1e-8`` to ``1e-10`` gives unchanged results.
However, the adaptive rule costs about 0.18--0.24 seconds per near
case versus 0.009 seconds for 2048 periodic nodes. These deliberately
small probes fix transverse order at four and are **not** whole-volume
accuracy or assembly-speed certificates. They do not justify replacing
the fast batched assembly by adaptive integration everywhere.

Panel endpoint source terms also remain intact: they carry the signed
integration-by-parts traces, including real interface jumps. Merging
nearby Cartesian points or assuming those terms cancel would change
the discrete source, not simply remove duplicate work.

Reusable fields and a single pairing path
---------------------------------------------

``magnetic_fields.py`` exports the trial coordinates and harmonic field
maps into a standalone artifact. It excludes the steady state, forcing,
work and energy matrices. Geometry stays separately hash-verified.
The original experiment is export provenance, not a runtime dependency.
The saved ``regional-closed-m28-magnetic-fields-l96`` is reusable after
that experiment's solution files are archived.

``source_completed_energy.py`` now requires ``--fields``,
``--lower-energy``, ``--upper-free-energy``, ``--current-energy`` and
``--coupling`` explicitly. It no longer discovers components through a
previous energy file. The real-case result
``regional-closed-m28-magnetic-energy-explicit-l96`` is bit-for-bit
identical to the preceding direct assembly, including every field map.
Field-equivalent reuse across different trial spaces is not implicit.

The shared ``source_pairing.curve_pairing`` accepts physical field
charges on both sides of the integral. Basis charges produce a matrix;
charges multiplied by state/rate coefficients produce contracted
diagnostics through the same calculation. Dense and sparse inputs,
unequal field counts, both cross directions and tiny nonzero fields
remain supported. Full preparation and contracted checks now share its
block progress and checkpointing, rather than separate execution paths.
Checkpoint signatures cover actual arrays, quadrature and kernel code;
different inputs require a fresh checkpoint, never a silent restart.

Use the following explicit refinement sequence:

1. Keep the physical field definitions fixed and converge individual
   integrals on representative states/rates. Source, longitude, kernel
   and tied-source settings are integration controls, not new unknowns.
2. Prepare only affected forms. Full lower-potential preparation accepts
   ``weak_potential_energy.py --fields ... --all-potentials`` without
   reading a steady solution. The historical ``--reference`` mode is
   retained explicitly for old state-based experiments.
3. Assemble from the named component forms and re-solve with
   ``dynamic_history.py``. It still requires the initial equilibrium and
   physical work/drive; those are experiment inputs, not field definitions.
4. Check that exact trajectory independently. The potential observer
   accepts ``--fields`` too and checkpoints its contracted integrals.
   Algebraic agreement with assembly is not independent validation.

The continuation recipe uses this explicit assembly. It is still a
named experiment, not a new generic scheduler or public Simulation API.
No new physical class, regularization, unknown or smoothing is introduced.
``explicit-fields-regressions-20261102.xml`` records 300 passing focused
tests, including preparation from independent fields, dense/sparse
contracted pairings and interrupted-run recovery.

Longitude integration: isolating the remainder
---------------------------------------------------

The source-only check ``potential-longitude-sources-20261102.json``
holds the physical trial and the order-6 test/rate at 1 s fixed. Fourier
interpolation between 384 and 512 samples changes the free source
densities by at most ``9.85e-15`` relative norm and the FAC-tied density
by ``7.53e-16``. Geometry agrees at roundoff too. Thus the large control
change is not caused by missing physical longitude modes or changed
source fields.

The per-curve controls isolate it in the trapezoidal remainder of the
local chord-model subtraction. For example, on curves 1030/1033,
doubling Gaussian kernel order at 512 longitudes changes the pairing
by about ``1e-24``, whereas increasing longitude count from 384 to 512
changes it by about ``3e-17``. These small integration errors are
amplified by cancellation between the signed Poisson sources in the
complete moment. This is not evidence of a divergent continuum model.

``source_pairing.relative_curve_pairing`` provides an independent,
direct alternative. With source longitude ``v+delta``, the same
integral is

.. math::

   \int_{-\pi}^{\pi} d\delta\int_0^{2\pi}dv\;
   \rho_i(v)T\bigl(x_i(v),x_j(v+\delta)\bigr)\rho_j(v+\delta).

FFT phase shifts evaluate the existing periodic fields; adaptive
Gauss integration resolves relative longitude. The bounded physical
kernel is evaluated directly, without a model distance, displacement,
small-distance floor or added physical resolution. The absolute
longitude and transverse quadratures still need separate checks.
The reported sum of adaptive error estimates covers only the relative
integral, not those other axes. Absolute tolerances are explicit and
budgeted over active blocks; no failed integration silently succeeds.

Independent tests use analytically known Fourier integrals on circles
with unequal nonlinear parametrizations, coincident and nearly
coincident curves, sparse contractions and arbitrarily small fields.
A curvature/subtraction variant was investigated but removed: its
improvement on one close pair did not justify its extra machinery and
poor behavior on other pairs. The physical kernel is unchanged.

The complete order-6 moment at 1 s has now been integrated at 128 and
192 absolute longitudes, with every free and FAC-tied source curve
retained. The two ``potential-moment-relative-n*-20261102`` reports
give Faraday discrepancies **0.308491614%** and **0.308491613%** on
the unchanged trajectory. Their change is ``1.07e-9`` percentage
points. The summed adaptive integration error estimate is
``0.000184`` percentage points (this does not include transverse or
current quadrature uncertainty). The runs took 239 and 362 seconds.

The signed comparison is reproducible directly from those reports:
for columns 795/796 at 1 s, let ``P`` be ``direct_free_pairing`` in
the old potential report and ``P_new`` the new ``totals[0]``. The new
Faraday residual is ``R_new = R_old - (P_new - P)`` because the free
potential contribution to the flux has the opposite sign to its
energy pairing. Keep the existing current/electric terms and equation
scale unchanged. The paired equation norm is ``2.157734643030233e-12``.
``potential-longitude-resolution-20261102.json`` records that accounting.

Thus the earlier 0.02055% and 0.18937% results were not converged
longitude observations. This does **not** repair the old evolution
matrix: the affected lower-potential form must be rebuilt, checked for
quadrature accuracy and then used in a new solve. Neither the new
integral nor this comparison supplies an additional physical constraint.
Other longitude orders, times, transverse quadrature and current/energy
acceptance gates remain open.

The ordinary diagnostic ``dynamic_potential_pairing.py`` now accepts
``--relative-tolerance`` and an explicit ``--absolute-tolerance``
instead of ``--kernel-order`` for this direct rule, retaining the old
rule as a control. ``relative-longitude-regressions-20261102.xml``
records 314 passing focused tests for that observer.

Direct relative-longitude energy assembly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``relative_source_curve_energy`` integrates Fourier moments of the
same kernel, then applies them to every source-field column. Relative
longitude uses an open Gauss rule with ``delta = +/-pi*t**4`` on the
two half-periods. This change of integration variable resolves the
close-curve cusp without changing the physical geometry or smoothing
the fields. Absolute longitude sampling remains a separate control.
Geometry integration is reused across all field columns; inactive
target fields require no kernel evaluation.

The complete order-6 moment on the old trajectory agrees with the
independent adaptive integral to ``5.27e-7`` percentage points of the
equation scale at 192 absolute longitudes and relative order 96.
The 128/order-72 control differs by ``5.23e-7`` percentage points.
These are measured differences, not rigorous error bounds; both are
well below the adaptive estimate quoted above. The reports are
``potential-moment-gauss-n128-r72-20261102.json`` and
``potential-moment-gauss-n192-r96-20261102.json``. Analytic Fourier
integrals, sparse and dense fields, cross terms and restart behavior
are also tested. ``relative-energy-regressions-20261102.xml`` records
334 passing focused tests.

The explicit continuation is::

    python docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py --relative-potential

It rebuilds ``regional-closed-m28-lower-relative-q16-n192-r96-t80``
from saved field definitions, including all free/current-tied and
directed cross terms. Source order is 16, absolute longitude count
192, relative order 96 and tied-source order 80. The other physical
forms, all 5997 coordinates, drive and equilibrium remain unchanged.
The new history is ``regional-closed-m28-dynamic-relative-potential-l96``;
old histories and evidence are preserved.

After the energy gate and re-solve, the recipe independently integrates
retained Faraday equations with adaptive relative longitude and stops
for review. With ``--full-checks``, it also checks lower/upper boundary
patches, FAC/sheet continuity, ribbons, radial energy and boundary power
on that same history. Every stage
has a separate log, stops on failure and checks available disk space.
Running this recipe is not acceptance: source order 80, along-line
order 48, finite-degree field traces and shared energy forms still
need their uncertainty accounted for. In particular, a radial energy
check reusing source forms cannot independently certify those forms.

Restarting and paired output files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After a stopped continuation, ``--resume-at OUTPUT_NAME`` selects the
output basename of the first stage to execute; ``--dry-run`` lists
the names. Earlier stages must have reports and matching data hashes,
and explicitly incomplete reports are rejected. Existing outputs are
never overwritten. Logs are appended on an explicit resume, while
the numerical stage applies its own checkpoint validation. This is
stage selection, not automatic acceptance or a new job scheduler.
Use it only after the previous writer has stopped.

For example, after the lower form finishes but a later stage stops,
restart at ``regional-closed-m28-magnetic-energy-relative-potential-l96.npz``
to reuse the completed source integration. Resuming the lower form
itself still repeats source sampling before loading its matrix
checkpoint. Source sampling has not been modified during the live run.

The volume-energy checker accepts either a ``.npz`` data filename or
the matching ``.json`` report filename, resolving both paths before
computation and checking that neither already exists. This also fixes
the already-running continuation's old ``.json`` command without
interrupting its child process. New recipes name the ``.npz`` output.
Energy-block comparisons use the explicit trial/geometry identities
in new forms; the older recorded metadata remains readable without
requiring a solution ancestor for new field-based forms. Neither fix
changes an integral, physical coordinate, state or equation.
``workflow-repair-regressions-20261102.xml`` records 360 passing
focused tests, including real paired-artifact save/load tests, mixed
old/new metadata, changed-input rejection and stage-resume behavior.

Diagnostic edge cases
~~~~~~~~~~~~~~~~~~~~~

The current directory's state readers count upper-potential **columns**,
not raw basis rows, when locating the FAC coefficients. The active
trial's upper map is square (588 by 588), so this repair does not change
its state layout. Rectangular-map tests cover both empty upper spaces
and physical FAC transport on the two closed legs and two caps.
Archived executed scripts and the earlier frozen geometry implementation
are unchanged during the live preparation.

The volume-energy report keeps signed absolute energy and rate-norm
differences. A zero reference norm produces JSON ``null`` for the
undefined relative difference, not a numerical floor or an artificial
zero error. Exact equilibrium and zero-field cases therefore save
usable reports, including a nonzero discrepancy against a zero reference.
The boundary-power check already follows the same convention.
These reporting changes do not modify any energy form or trajectory.
``physical-form-cleanup-regressions-20261102.xml`` records 542 passing
focused tests, including independent solid-harmonic identities and
current/patch conservation checks. Ruff checks and formatting pass.

How the near-endpoint defect was located
----------------------------------------

The following diagnostics belong to the preceding
``regional-closed-m28-dynamic-shear-poisson-l96`` trajectory, not the
corrected trajectory above.
The complete ``-balance-relative-volume.json`` accounting locates the
tested Faraday mismatch in magnetic volume-current integration, not
electric boundary work. At 5 s the order-6/12/20/24 Faraday defects are
0.78952%, 0.18470%, 0.35642% and 0.47168% of their paired equation scales.
The order-6 defect at 1 s is 10.7022%; it must not be hidden by reporting
only later times or a global energy norm. These are checks of the old
trajectory with improved integration, not a corrected trajectory.

``regional-closed-m28-dynamic-shear-poisson-l96`` completed in 57.5 s,
retaining all 5997 coordinates and the same equilibrium initial state.
Its energy rank gate passes with minimum ``1.15768e-10`` versus threshold
``3.48863e-11``; this remains a narrow conditioning margin. The maximum
matrix energy-balance discrepancy is ``1.15e-11`` relative. The magnetic
weak check and independent potential pairing on this NEW history have
finished under ``-potential-q12-n384``. The separate fixed-field finer
coupling check has also finished. No full-model acceptance is claimed.

The matched-equation audit has finished without another trajectory.
``lower_current_coupling.py --columns ... --history ...`` contracts the
saved rates before integrating volume FAC and separating-sheet moments.
``dynamic_weak_check.py --electric-order ...`` independently evaluates
boundary electric work. ``dynamic_faraday_balance.py`` joins these with
the completed potential moments and explicitly separates magnetic,
electric and algebraic errors, including cancellations. The physical
trial remains fixed while integration rules change. Each contracted
current result occupies about 64 KiB; no large source table is saved.
The 240 focused regression tests are recorded in
``matched-faraday-ledger-regressions-20261101.xml``.

**Decision from the completed audit.** The current comparisons use
``-current-q12-n192-s20-n64-f24``, ``-current-q12-n192-s40-n128-f48``
and ``-current-q16-n384-s40-n128-f48`` on the same history. The exact
assembly-rule repeat is ``-current-q16-n256-s40-n128-f48``. It
reproduces the closed/cap volume pairings to roundoff; the separately
adaptive sheet comparison has maximum absolute difference ``7.69e-19``.
The independent electric work is ``-electric-q12-n96-s24`` and uses
four Python workers with all native thread counts set to one. Its
initial two-worker attempt was stopped before any result was written.

The ``-balance-*`` reports retain every signed contribution. At 5 s,
the order-6/12/20/24 electric-work discrepancies are
``2.28e-7%``, ``8.61e-7%``, ``4.68e-5%`` and ``8.37e-4%`` of their
paired equation scales. Using the assembly's magnetic quadrature gives
Faraday discrepancies ``1.17e-6%``, ``5.23e-6%``, ``9.16e-5%`` and
``8.94e-4%``. This verifies matching definitions and implementation,
not convergence of the assembly's quadrature.

Changing the magnetic rule to 384 scalar longitudes gives instead
``0.463%``, ``0.0992%``, ``0.183%`` and ``0.315%``. The source-family
comparison locates this change mainly in cap volume currents, not in
the sheet or the boundary electric law. The full current contribution
removes the earlier 41%/208% order-20/24 magnetic discrepancies, but
the smaller remaining differences are not quadrature-certified.

Periodic product rules also need origin controls. The independent
closed-ring regression shows that 24/48 target nodes with 16 source
nodes share the same 48 relative longitudes: their agreement is not
independent convergence evidence. The IGRF ``-shift`` control changes
only the volume-source quadrature origin by pi/256. Nearby source
counts 127/129 were also tested, with all fields unchanged. They do
NOT cure the issue: their order-6 and order-24 differences are 2.25%
and 2.97% at 5 s. No shifted rule or favourable node count has been
installed as a repair.

**Near-contact localization and repair pilot.** The two
``-current-slices-q16-n256-s40-n128-f48`` controls (nominal and
``-shift``) now retain each along-line contribution. For the order-6
test at 5 s, shifting cap-source longitude changes the total by
1.28910% of the paired equation scale. The part at field-line fraction
``f<0.95`` changes by only 0.0000511%; the last three slices contribute
0.322%, 0.545% and 0.363% individually. Here ``f=1`` is the actual
ionospheric endpoint, not a radial conducting line. Closed-line
sensitivity is also concentrated near that endpoint.

``volume_current_pairing.py`` integrates source longitude continuously
as target longitude plus an adaptive offset. It restricts the same
traced Fourier geometry and conserved current density to each slice;
it does not alter fields, source support, sheet strengths or the
trajectory. The Poisson kernel remains bounded and unsoftened.
For the nearest cap slice, ``f=0.9993855036262131``, the
``-relative-cap-q16-n128-s40-f47`` pilot and its ``-tight`` control
agree when longitude tolerance changes from ``1e-5`` to ``1e-8``.
The ``-n256-`` target-longitude control agrees as well. Both changes
are below ``4e-10%`` of each tested order-0/1/6/12/20/24 equation
scale at 5 s. Increasing transverse source order 40 to 64 gives a
largest change of ``1.56e-7%``. In contrast, replacing the original
fixed-longitude rule changes this single slice by 0.247% for order 6
and 0.179% for order 24. This demonstrates a quadrature repair on
that slice, not yet on the complete magnetic form.

The same nearest-slice check on closed lines changes by at most
``4.31e-5%`` when transverse order increases from 40 to 64. The complete
cap sum has finished: combining ``-f0-46`` and ``-f47-tight`` changes
the order-6/12/20/24 cap contributions by 0.79367%, 0.21803%, 0.47402%
and 0.66350% of their paired equation scales at 5 s. The sum of the
weighted adaptive maximum-norm error estimates is ``2.87e-17``;
these are not component-relative errors or estimates of the other
quadrature directions. The complete closed sum has now finished. Its
``-f0-46`` sweep was stopped after indices 0--4, preserving those
results; ``-f46-5`` completed the other slices near-boundary-first.
At 5 s, its order-6/12/20/24 contributions change by 0.02645%, 0.03895%,
0.11771% and 0.20068%. Cap and closed changes partially cancel in some
equations; the signed ledger retains both rather than adding their norms.
These are diagnostics of the unchanged trajectory, not new solves.
Their reports explicitly record completion.

``dynamic_faraday_balance.py --volume-reports ...`` can join these
controls now that every slice is available. It checks the fixed-field
provenance, quadrature fractions and weights, axes and nonoverlapping
coverage of BOTH volume regions. A stopped prefix is reusable, but
missing slices are never silently filled from the old quadrature.
Sheets are retained separately. A converged observer may expose a
larger defect of the old trajectory: a repair of the evolution still
requires the same accurate integration in its magnetic operator,
followed by re-solving and independent checks.

The completed comparison was produced with the following command
(use a fresh output path when repeating it)::

   audit_dir=docs/validation/igrf_interface_transmission_2026-10-24
   trajectory=regional-closed-m28-dynamic-shear-poisson-l96
   python "$audit_dir/dynamic_faraday_balance.py" \
     --potential-report "$audit_dir/$trajectory-potential-q12-n384.json" \
     --current-pairing "$audit_dir/$trajectory-current-q16-n256-s40-n128-f48.npz" \
     --electric-report "$audit_dir/$trajectory-electric-q12-n96-s24.json" \
     --volume-reports \
       "$audit_dir/$trajectory-relative-cap-q16-n128-s40-f0-46.json" \
       "$audit_dir/$trajectory-relative-cap-q16-n128-s40-f47-tight.json" \
       "$audit_dir/$trajectory-relative-closed-q16-n128-s40-f0-46.json" \
       "$audit_dir/$trajectory-relative-closed-q16-n128-s40-f46-5.json" \
       "$audit_dir/$trajectory-relative-closed-q16-n128-s40-f47.json" \
     --output "$audit_dir/$trajectory-balance-relative-volume.json"

The 268 focused tests pass in
``near-volume-final-regressions-20261101.xml``, including curved
source sums, logarithmic FACs and a near-boundary integration-origin
check. The preceding test record exposed an import-order dependency in
``negative_energy_check.py``; its legacy numerical-helper location is
now explicit, with no changed formulas. The lower-coupling driver's
default now matches the selected bounded Poisson integration; gradient
integration remains an explicit independent control.
FFT evaluation of the same finite longitude series agrees with direct
synthesis to ``2.31e-14`` in norm on the nearest cap slice; it does not
discard modes above the sampling Nyquist. The single-slice integration
times were 100.1 s and 92.2 s, respectively, not a general speedup claim.

**Full-form implementation and performance check.**
The fixed-rule branch of ``volume_current_pairing.py`` now integrates
scalar tests and takes their discrete Fourier moments before expanding
all current coordinates. ``lower_current_coupling.py`` uses this branch
for the selected Poisson form. This preserves the exact periodic sum,
including aliased modes and shifted origins; it is not a spectral cutoff.
Source-angle batches bound memory without changing quadrature nodes.
The explicit gradient control still evaluates its vector-potential form.
``-fourier-current-benchmark.json`` evaluates all 1588 unit currents on
11 scalar tests at the nearest cap slice with 2048 source longitudes.
It took 21.2 s; contracting afterward agrees with the separately
contracted five-field calculation to ``2.79e-13`` in norm. This is not
a timing estimate for all 4219 free/tied scalar tests.

The nearest-slice ``-periodic-*`` controls compare uniform rules with
the adaptive result. For the cap order-6 equation at 5 s, the difference
falls from 0.06559% at 512 source longitudes to 0.001802% at 2048;
at 1 s the latter is still 0.02188%. The complete 2048-node cap and
closed sums finished under ``-n2048-f47-0``, taking 910 s each while
running concurrently. Against the adaptive totals their largest
differences across the tested modes at 1/5/20/60 s are 0.02312% (cap)
and 0.000856% (closed) of the corresponding equation scales.
``-balance-periodic-volume-n2048.json`` records the resulting full
signed comparison on the unchanged history. This is quadrature
agreement, not a claim that the old trajectory's Faraday defect is
0.02312%. Physical field resolution is unchanged.

Uniform refinement is unnecessary away from the lower endpoints.
For ``f<0.9``, the old 128-source-longitude sum differs from adaptive
integration by at most ``3.42e-6%`` (cap) and ``4.95e-9%`` (closed)
of the tested equation scales across 1/5/20/60 s. The assembler's
explicit ``--near-source-longitudes 2048 --near-source-fraction 0.9``
option therefore refines only that part of the quadrature. The base
rule still integrates every other source and every physical field.
This is an integration control, not a current cutoff or spatial
regularization; convergence on new histories remains to be checked.
Combining the fine slices with the old far-slice sums changes the
complete adaptive volume result by at most 0.02373% across those same
dynamic equation scales. The completed full rebuild is saved under
``regional-closed-m28-lower-current-full-q16-s40-n128-near2048-f48``
with the following explicit rules::

   python docs/validation/igrf_interface_transmission_2026-10-24/lower_current_coupling.py \
     --reference docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-cap-m20-complete.npz \
     --energy docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-magnetic-energy-shear-poisson-l96.npz \
     --potential-order 16 --potential-longitudes 256 --free-potential-form poisson \
     --tied-order 80 --source-order 40 --source-longitudes 128 \
     --near-source-longitudes 2048 --near-source-fraction 0.9 --along-order 48 \
     --output docs/validation/igrf_interface_transmission_2026-10-24/regional-closed-m28-lower-current-full-q16-s40-n128-near2048-f48.npz

It covers all free/tied scalar and current coordinates; no correction
is inferred from selected residuals. The continuation installed this
coupling, passed the unchanged energy/rank checks, re-solved, and
completed both retained-test Faraday passes on that new trajectory.
Broader boundary/current/ribbon/energy checks still remain.
No automatic positivity repair or acceptance of other energy blocks
is implied by this source-coupling improvement.

**Completed automatic follow-up.** ``continue_source_completion.py`` targets
this near-source rebuild, not the preceding shear/gradient experiment.
Do not rerun the completed recipe over its existing evidence.
For a fresh calculation, ``--coupling-pid`` identifies the assembly;
``--dry-run``
prints all commands without launching anything. It waits for that process
to exit and requires both final files before proceeding. It replaces the
installed cross form, checks energy through the unchanged evolution
gate, and saves ``regional-closed-m28-dynamic-near-source-l96``.

Two independent signed Faraday reports follow on that single history:
``-faraday-initial.json`` and ``-faraday-refined.json``. Both include all
closed/cap volume slices, separately integrated sheets, and physical
electric boundary work. The first report is saved before refinement;
the second increases potential order 12 to 16, electric longitudes
96 to 192 and source order 24 to 32, and transverse current order
40 to 64 with adaptive tolerance ``1e-6`` to ``1e-8``. The magnetic
volume check uses observation-relative adaptive longitude integration,
not the periodic rule used to assemble evolution. Along-line order 48,
the residual harmonic degree 96, and other unchanged integration axes
are not certified by these two passes. Nor do retained-test comparisons
replace off-test boundaries, ribbons or complete energy checks.

Each stage has a fresh output and log. Failed commands, unresolved
energy, existing outputs or less than 28 GiB free stop the recipe;
there is no retry with altered mathematics or automatic acceptance.
Python-threaded electric checks explicitly use one native BLAS thread.
``near-source-continuation-regressions-20261101.xml`` records 282 passing
tests, including workflow order, matching histories and stop conditions.
The master execution log is
``regional-closed-m28-near-source-continuation.log``.

**Runtime audit, 1 November.** Each fine volume slice pairs 639488
scalar-source points with 163840 current-source points, about 105 billion
point pairs. The first two fine slices took 1770 and 1774 s with two
native CPU threads, compared with about 135 s for coarse slices. A live
profile located most sampled time in dense matrix products, not I/O.
A representative ``(425,256) @ (256,16384)`` contraction took median
0.0795/0.0422/0.0251/0.0150 s with 1/2/4/8 native threads; independent
scalar-dot checks differed by at most ``2.85e-14``. This is not an
end-to-end speedup measurement, nor permission to combine Python
thread workers with multi-threaded BLAS.

The separate dynamic driver now rejects nonfinite sample times and
uses direct exponential evaluation outside the signed integer tick
range. Previously such inputs could make integer-time reuse loop
indefinitely; the saved 0/1/5/20/60 s histories are unaffected.
``runtime-audit-regressions-20261101.xml`` records 278 passing tests,
including the new time-input and scalar-decay checks. No source used by
the running magnetic assembly was changed in this audit. Passing these
tests does not establish full physical convergence.

``-relative-*-error-control.json`` repeats the three largest adaptive
error-estimate slices in each region at tolerance ``1e-10`` instead of
``1e-6``. The largest observed change is ``1.41e-9%`` of a tested
dynamic equation scale. These controls support the reference values,
without treating the original global error estimate as a per-equation
relative guarantee. On the nearest cap slice, 4096 source longitudes
reduce the order-6 difference to 0.0001626% at 5 s and 0.001962% at 1 s.
The shifted 2048-node control is retained separately.

At this historical stage, ``source_completed_energy.py`` was changed to
replace the source coupling actually installed in its input energy.
Previously a *second* completion would
incorrectly subtract the harmonic baseline again, double-counting the
first correction. Both existing completed candidates started from the
harmonic baseline, so their evidence is unaffected. Tests verify the
first replacement, a subsequent refinement, exact same-form reinstallation
and rejection of a changed archived coupling. The direct assembly above
now removes this replacement bookkeeping altogether, without changing
the saved candidates. Neither approach symmetrizes the form or clips
eigenvalues.

The current gate therefore remains magnetic-coupling integration
accuracy. Do not
start another full trajectory or enlarge the physical trial solely
because of these retained-equation errors. The existing comparisons
do not establish local interface/ribbon convergence or full IGRF
acceptance. Approximately 25 GiB remained free; no evidence was deleted.

**Preceding gradient-coupled attempt: stopped before evolution.**
All three preparations below finished. The assembled
``regional-closed-m28-magnetic-energy-shear-gradient-l96`` has eight
negative directions after current-source and diagonal conditioning:
minimum ``-1.94649e-5``, versus roundoff ``3.48863e-11``.
The one-shot continuation stopped; no trajectory exists for that candidate.
Do not restart the unchanged sequence or reuse old trajectory checks
as validation of this candidate. All previous evidence is preserved.

``negative_energy_check.py`` exports precisely these eight fields in
original state/current coordinates. The completed
``regional-closed-m28-negative-energy-l96`` report records positive
direct volume norms at degrees 32, 64 and 96, with radial rules 40/80.
For the most negative field, degree-96 volume energy is ``2.35686e-5``;
complete self-form replacements give ``2.63775e-5``; substituting the
direct lower cross term gives ``-1.94649e-5``. This last result shares
the source forms and reproduces their failure, not independent proof
of a negative physical energy. The free-scalar cross pairing changes
from ``-0.00468021`` to ``-0.00470312``; the tied-scalar change is only
``-4.38e-9``. Near cancellation amplifies the free-scalar discrepancy.
``negative_pairing_check.py`` separates these contributions and compares
individual physical current sources against analytically integrated
harmonic kernels. This diagnosis does not remove states, clip energy
eigenvalues, or increase physical resolution. The focused regression
record ``negative-energy-regressions-20261101.xml`` has 95 passing tests.

The isolated-source reports are ``regional-closed-m28-negative-pairing-``
``q12-48-n192.json`` and ``q24-n384-poisson12.json``. At fixed 192
longitudes, the near-endpoint Stokes discrepancy is 2.59%, 3.32%,
3.13% for transverse orders 12/24/48 against the degree-96 analytic
harmonic kernel. Increasing only that order does not resolve it.
At 384 longitudes the Stokes discrepancy is 1.02%, whereas the bounded
Poisson form gives 0.0107%. The degree-64/96 comparator change is
0.0200%, so the latter is not a certified absolute error.

An independent elementary example removes that comparator uncertainty:
``chi=n_y`` and a unit ``j=ex`` source at ``1.0006*ez`` on a unit
observation sphere have exact pairing ``1/(3*1.0006**2)``. At order 24
Stokes quadrature errs by 5.25%, versus 0.00421% for the bounded kernel;
the bounded error falls to 0.0000686% at order 96. This is now a
manufactured regression test, not an inference from a model residual.

``lower_current_coupling.py --field-amplitudes`` contracts all free,
tied and physical current fields before integration. It preserves
their cross terms without pretending the eight probes are a full
energy preparation. The manufactured workflow test checks equality
with contraction of the full bilinear form. Coarse/fine whole-current
probe controls use ``regional-closed-m28-negative-coupling-``
``poisson-q6-n96`` and ``poisson-q12-n192``; neither changes a trajectory.
The coarse control finished in 352 seconds. Replacing only its cross
pairing makes the entire eight-field span positive: quadratic
eigenvalues range from ``4.97331e-6`` to ``2.67110e-5``.
``negative-coupling-coarse-comparison.json`` records every pairing,
input hash and the reproduction command. The harmonic/candidate cross
differences are only ``0.67e-9`` to ``4.37e-9``, versus the gradient
candidate's approximately ``2.3e-5`` defect in the worst direction.
The finer control has finished: all mixtures remain positive and the
largest observed coarse/fine quadratic change in this span is below
0.097%. This does not establish positivity
of the other trial directions or convergence of the inherited self forms.
``negative-pairing-regressions-20261101.xml`` records 113 passing tests.

The follow-up also fixes a separate band-accounting bug in
``energy_band_check.py``: a baseline with a completed lower source
cross term must not receive that term again in each new harmonic band.
The diagnostic now derives this exclusion from the baseline metadata;
new current self energy and upper/reflected terms remain included.
This was not used to produce the failed candidate and therefore does
not explain its negative directions. The independent volume-integral
test covers both baseline types. ``source-energy-regressions-20261101.xml``
records 98 passing source-energy tests.
The parent-provenance checks bring that file to 100 passing cases in
``source-energy-provenance-regressions-20261101.xml``.

**Bounded-kernel candidate.** Reusing the already saved full Poisson
coupling (potential order 16, 256 longitudes, identical physical trial)
with the newly completed self forms gives
``regional-closed-m28-magnetic-energy-shear-poisson-l96``. Its full
5997-coordinate quadratic form has no negative eigenvalues. Current
source conditioning also passes the unchanged evolution rank gate;
``regional-closed-m28-dynamic-shear-poisson-l96`` has completed.
This reuses verified preparations, not the previous trajectory. The
new fixed-field refinement remains an independent integration check.
The old/new bounded source kernel and volume-source generator are
identical in the preserved source archive; contraction order and sparse
block handling changed without changing their mathematical integrals.
Do not interpret a nominal-resolution Stokes observer as a certified
cross-term check: the near-source controls above apply to it too.

**Completed preparations.** The 4219-by-1588 gradient
coupling is complete; its independent contracted-field comparisons
agree to about ``4e-14`` relative. The upper potential form is also
complete under ``regional-closed-m28-upper-shear-q48-n256-k160``.
Its native-harmonic energy comparison has maximum scaled error
``5.64e-4``; completion is not exactness or physical acceptance.
The lower full-potential form is complete under
``regional-closed-m28-lower-shear-q12-n384-k336-t80``. Exact sparse
support avoids a dense 19.5 GB source table. No small coefficient is
dropped, and the dense/sparse equivalence tests pass.

The preceding version of ``continue_source_completion.py`` described
this shear/gradient experiment, not the source-cross run. It waited for
those preparations, assembled fresh energy, installed the gradient
coupling and re-solved into
``regional-closed-m28-dynamic-shear-gradient-l96``.
Its follow-up commands specify retained magnetic equations, transverse and
longitude potential rules, current pairings, mixed-field volume energy,
dynamic ribbons, refined electric work, lower/upper patches, direct
patch-flux completion and total boundary power. All consume the same
new history; none silently reuses an old trajectory. The preserved log is
``regional-closed-m28-shear-gradient-continuation-approved.log``.
The unsuffixed log records the sandbox-denied read-only process check;
that attempt launched no downstream calculations.

Two previously missing checks are explicit:

* ``dynamic_ribbon_checks.py`` compares endpoint voltage differences
  with the complete potential-plus-current magnetic rate integrated
  through closed and cap ribbons. Its 64/96 harmonic observers and
  12/24 ribbon rules vary independently. It does **not** certify the
  omitted harmonic tail or ribbons crossing the separating interface.
* ``dynamic_boundary_power.py`` independently integrates the physical
  ``K.E`` and ``g.E`` at both spheres, retaining every cross term and
  the affine drive, and compares them with the matching volume-energy
  rate. It does not use the evolution matrix to define boundary power.
  The volume source forms remain shared with evolution and are labelled
  accordingly; this is not independent proof of their quadrature.

The manufactured checks verify ribbon orientation, potential and
toroidal contributions, total-field power cross terms, and rejection
of mismatched histories. ``same-trajectory-regressions.xml`` records
195 passing focused tests. The broader IGRF, symbolic, radial-induction
and singular-manufactured suite has now completed: **1237 passed** in
654 seconds (``full-physics-regressions-20261031.xml``). Its 19 warnings
concern JUnit ``record_property`` metadata, not numerical failures.
The additional driver workflow checks pass too: nine focused cases in
``dynamic-driver-regressions-20261031.xml`` (overlapping the broader
suite, not nine additional independent physical validations).
Ruff and the warning-as-error Sphinx dummy build pass.
The full-model acceptance gates below still apply; successful execution
of the sequence is not automatic acceptance.

**Current follow-up: quadrature repair, not another physical model.**
``shear-gradient-comparison.json`` compares completed controls on the
same saved history. The source-energy curve rule now accounts for
tangential shear between nearby longitude curves. Independent shifted
circle integrals test the cosine/sine signs, accuracy and reciprocity.
No physical source is moved and the kernel is unchanged.
With 256 longitudes fixed, potential transverse orders 12 and 16 differ
by 0.000321%, 0.00260% and 0.000815% of the order-1/6/12 equation scales
at 5 seconds. Longitude refinement is a separate control; the 384-point
check has its own report when complete. Do not treat a small transverse
difference as convergence in both directions.

The current-pairing control isolates a surface-integration problem.
With identical volume-current nodes, doubling scalar-source longitudes
256 to 512 reduces the cap order-6 discrepancy against Stokes from
0.751% to 0.124%. Independently doubling Stokes longitudes 192 to 384
changes that cap pairing by only ``9.7e-8`` percent of the equation
scale; transverse refinement 12 to 24 changes it by 0.000128%.
This is evidence against inadequate state resolution as the cause of
that particular difference, not a general validity proof.

``lower_current_coupling.py`` now uses the actual first derivatives of
free potentials in Stokes' identity. It keeps the source formula for
FAC-tied potentials, whose Poisson source defines the field. The optional
``--free-potential-form poisson`` is an independent numerical control,
not a different boundary condition. The new sparse, factored assembly
agrees with independent vector-potential integration at approximately
``1e-14`` relative on the saved IGRF fields. Its unit-field ownership
matches the earlier full form exactly, without loading an old energy
Gram to determine which current coordinates own tied potentials.

The whole-trial preparation is
``regional-closed-m28-lower-current-gradient-q24-n192-s40-n128-f48-bounded``.
The initial unbounded-point attempt was stopped during preparation;
its log is retained without the ``-bounded`` suffix. Batching only
coefficient columns still created the whole regional basis on the full
surface. The corrected preparation batches surface points and prepares
coefficient maps once. Its contracted real-IGRF repeat is bitwise
identical in all saved pairings and field maps (``-current-gradient-q12-n192-batched``).
A progress file alone is not a finished form. The bounded gradient
preparation is complete, but the energy-positivity failure described
above prevents a new trajectory. The sparse potential preparation
is also complete.
The earlier focused tests are in ``shear-gradient-regressions.xml``:
187 pass.

**New history saved; independent validation incomplete.** The repaired
whole-trial lower potential/current coupling is implemented by
``lower_current_coupling.py`` and ``potential_current_energy.py``.
It retains all free/tied scalar fields, volume FACs and separating
sheets without adding evolved variables.

The 65--96 current-field integration band is complete under
``regional-closed-m28-volume-l65-96-r40-q64-n256``. The active complete
lower coupling is also complete under
``regional-closed-m28-lower-current-full-q16-s40-n128-f48-batched``.
``source_completed_energy.py`` verified whole-trial coverage and replaced
both cross terms; it preserved original asymmetry without repairing
negative energy. The new history is
``regional-closed-m28-dynamic-source-cross-l96.npz``. It starts from the
same equilibrium and retains all 5997 coordinates. Its matrix energy
balance is within ``1.36e-11`` relative, but that is not independent
physical acceptance. The smallest energy-coordinate eigenvalue is
``1.17e-10``, only about 3.4 times the roundoff rank threshold: this
conditioning still matters when interpreting small residuals.
The equation-repair source snapshot is
``regional-closed-m28-poisson-coupling-sources.tar.gz``.

The preceding one-shot recipe run is preserved in
``regional-closed-m28-source-continuation-batched.log``.
It assembled the degree-96 current energy, installed the completed cross
form and re-solved. Its remaining stages check retained equations,
radial energy, lower patches and the upper boundary on that history.
The initial sandbox-denied launch is preserved in the unsuffixed log.
Each stage has a separate log and fresh output. A failure stops the
recipe; no eigenvalue repair or automatic acceptance is permitted.
The next stage requires 28 GiB free: an 8 GiB output allowance above
a 20 GiB reserve. Existing preparations have a separate peak-space
budget; these stage checks cannot reserve space against other programs.

The first independent electric check stopped with invalid geometry.
The captured endpoint coefficients were read-only, yet repeating the
identical inputs gave different answers. ``check_blas_concurrency.py``
now reproduces the corruption with only random, immutable NumPy arrays:
no geometry, IGRF, SciPy or JAX is needed. On this machine's OpenMP
OpenBLAS 0.3.33/VORTEX build, simultaneous real/complex products with
four native threads give relative error 1.76; one native thread agrees
with a literal contraction to ``3.51e-16`` through 200 repetitions.
``native-blas-concurrency-*.json`` records these tests. This identifies
the failed check's execution problem, not the cause of every historical
Faraday residual.

Set **all three** ``OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1`` before launching Python-threaded checks.
``OPENBLAS_NUM_THREADS`` alone does not control the observed OpenMP
build. The recipe sets these explicitly for electric and patch checks;
serial matrix assembly can retain native parallelism. No endpoint
clipping, altered geometry, discarded source or physical equation
change is used. The independent check completed all 96 longitude groups
without invalid geometry under this execution policy. Its result is
``regional-closed-m28-dynamic-source-cross-l96-weak-safe.json``;
``native-blas-geometry-probe-execution.json`` records the read-only
geometry guards and their source hash. Earlier evidence must be judged by its actual
execution configuration; the failure does not by itself invalidate
serial assembly or establish the safety of every older run.
This is consistent with OpenBLAS's documented
`OpenMP buffer-sharing restrictions <https://www.openmathlib.org/OpenBLAS/docs/build_system/#threading-options>`_
and `runtime thread controls <https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/>`_.
The exact native race is not inferred from residuals: the NumPy-only
reproduction isolates it from the model, while the internal buffer
mechanism is an interpretation supported by those build restrictions.

The new history's volume check is complete under
``regional-closed-m28-dynamic-source-cross-l96-volume-energy``. Summing
the fields before radial integration recovers assembled energy within
``1.12e-15`` relative and the nonzero-time magnetic-rate norm within
``3.45e-15``. At equilibrium the magnetic rate is roundoff-sized, so its
relative norm difference is not a useful accuracy measure. The lower
potential/current source form is explicitly shared with evolution;
this checks mixed-field assembly, not source-quadrature convergence.
The upper-sphere check is complete under
``regional-closed-m28-dynamic-source-cross-l96-upper``: four interior
cap patches at five times give maximum normalized Faraday discrepancy
0.00560% and current discrepancy ``6.0e-12``. Doubling perimeter
quadrature from 12 to 24 leaves these results essentially unchanged.
These patches do not cover grazing or ribbon interfaces.

The finer scalar-source check is complete under
``regional-closed-m28-dynamic-source-cross-l96-potential-work``. At
5 seconds, its potential-energy pairing differs from the assembled
form by 0.381%, 1.11% and 4.87% of the paired equation scale for
longitude orders 1, 6 and 12. These are differences between quadrature
rules, not certified error bounds. At the same time, independently
reintegrated electric work differs from assembled work by 0.00436%,
0.0185% and 0.0291% for those three groups. Orders 20 and 24 have much
smaller equation scales and larger relative electric disagreements,
2.06% and 3.39%; they are not accepted by the lower-order results.
The direct current/sheet, lower-boundary and intermediate potential
checks are now complete. ``regional-closed-m28-dynamic-source-cross-l96-current-work.json``
gives total independent Faraday differences of 0.378%, 1.50% and 5.06%
of the paired equation scale at 5 seconds for orders 1, 6 and 12.
The discrepancies decompose into the independently measured potential,
current and electric integration differences; they are not removed by
the small matrix energy residual.

The lower-patch report, with suffix ``-patches.json``, contains all 48
rows. Its maximum normalized Faraday difference is 0.197%, using the
finite-harmonic magnetic observer. The repeated perimeter/source rule
changes this normalized result by only ``2.5e-9``, and the current
continuity discrepancy improves from ``1.54e-9`` to ``2.07e-10``.
This does not certify the magnetic observer: direct source completion
is still required on these patches, as are the dynamic ribbons.

There are 259 passing focused tests in ``native-blas-launch-regressions.xml`` and
``native-blas-geometry-regressions.xml`` (three existing JUnit-property
warnings); Ruff and the warning-as-error Sphinx dummy build pass.

The earlier 153 focused regressions are recorded in
``regional-closed-m28-source-continuation-regressions.xml``.
Dynamic ribbon closure and the full quadrature uncertainty budget are
still separate acceptance gates; finishing the recipe is not acceptance.

The contraction optimization preserves ``Q.T @ K @ J`` exactly apart
from floating-point summation order. For the full trial it accumulates
``Q.T @ K`` before expanding current coefficients, instead of repeating
that expansion in every target batch. Local supported scalar blocks
use dense BLAS; the global sparse source table and all nonzero entries
are retained. Small diagnostic current sets still contract ``K @ J``
first. Continuous-sheet quadrature similarly reuses a dense local
weight block; its integration rule and tolerance are unchanged.

``regional-closed-m28-pairing-contraction-benchmark.json`` records a
7.04-fold speedup at four BLAS threads on actual IGRF quadrature sources
(scalar rule 3/32, current rule 40/128/48), with relative difference
``4.58e-16``. This is not a timing or convergence claim for the complete
production-size quadrature. The original seven-slice checkpoint and
source are preserved in ``regional-closed-m28-coupling-before-optimization.tar.gz``.
The fresh run repeats those slices rather than bypassing source-hash
checks. ``regional-closed-m28-coupling-prefix-comparison.log`` belongs
to the identical-prefix comparison, which passed at ``4.89e-15`` relative
difference. There are 172 passing focused regressions in
``regional-closed-m28-pairing-optimization-regressions.xml``.

The new dynamic result is **not accepted**. The preceding history's
diagnosis is in
``regional-closed-m28-dynamic-longitude-summary.json``: order-1 and
order-6 retained test pairs fail Faraday by 6.44% and 12.53% at 5 s,
while independent electric work agrees to about 0.005%. The saved
65--96 current band explains most of the discrepancy. This identifies
an insufficiently converged potential/current energy cross term inside
the solved space, not just a difficult extra patch test. Lower-potential
energy quadrature also affects small equations. See the opening section
of ``docs/source/igrf_validation.rst`` for terms and qualifications.
Those comparisons kept the old states and rates fixed. They must not
be attributed to the new source-completed trajectory.

Continuous sheet-longitude integration removed a periodic-grid
artifact in that earlier fixed-rate study: at order 6 the independent
sheet agreement improved from 5.54% to 0.00271% of the equation scale
after also refining the Stokes test. Total coupling agreement was
0.645%, dominated by the cap-volume contribution. See
``regional-closed-m28-poisson-current-convergence.json``.

``dynamic_current_pairing.py`` now integrates the separating sheet
continuously in observation-relative longitude. Old fixed-grid weak-
sheet comparisons remain evidence, not the active method. All volume
FACs, closed logarithmic FACs and physical sheets remain.
``--longitude-shift`` changes only the volume integration origin to
test sampling error; it is not a physical field rotation.
``regional-closed-m28-longitude-zero-regressions.xml`` records 140
passes, including exact-zero and symmetry-zero quadrature cases.
The preceding source snapshot is
``regional-closed-m28-dynamic-longitude-final-sources.tar.gz``.

The preceding patch study is in
``regional-closed-m28-dynamic-source-observer-summary.json``: direct
potential/current flux leaves a 7.82% lower Faraday defect on the
original northern patch at 5 s. Smaller earlier results partly
reflected cancellation; historical minima are not accuracy claims.

The latest steady state is ``regional-closed-m28-cap-m20-complete.npz``
(5997 coordinates, algebraic residual ``2.54e-15``). Its independent
patch/current checks are complete under ``regional-closed-m28-patches``.
The completed ``regional-closed-m28-fixed-ribbon`` check reduces the
previous worst closed-ribbon mismatch from 0.068635% to 0.007112%,
with source-order-24/32 agreement to ``1.14e-12`` in normalized defect.
This is one fixed path, not uniform or dynamic acceptance. A small
algebraic residual is not a Faraday certificate.

The complete closed-only set, ``regional-closed-m28-closed-ribbons``,
has eight ribbons per line rule with maximum mismatch 0.021079%
(previously 0.068635%); the 12/24 rule difference is below ``2.14e-13``.
The worst location moves. The 24 patches per rule give maximum lower
circulation 0.006864%, slightly above the preceding 0.006751%, and
normalized current balance below ``2.02e-10`` at order 24.
``regional-closed-m28-ribbons`` completes both rules at the upper
endpoints too: the 16 cap ribbons have maximum mismatch 0.011758%,
up from 0.008571%. Their 12/24 rule difference is below ``7.84e-15``.
Closed mapping improves overall, but the cap and lower-circulation
maxima increase slightly. This is not uniform convergence.

Matching full-current energy is complete under
``regional-closed-m28-volume-*``, ``regional-closed-m28-toroidal-*``
and ``regional-closed-m28-magnetic-energy-l32/l64``.
``magnetic_energy.py --reuse-potential-forms`` can reuse the identical
unit-potential integrals after exact trial, geometry and source checks.
It only relocates the tied-current indices; current energy, cross terms
involving changed fields, and trajectories are not transferred.
Fresh dynamic histories are saved as ``regional-closed-m28-dynamic-l32``
and ``regional-closed-m28-dynamic-l64``. Their initial condition is the
same solved steady state; neither history inherits older validation.

``dynamic_history.py`` evolves the raw H and D in invertible energy
coordinates. ``dynamic_comparison.py`` compares fields using a common
physical norm, not raw coefficient differences. The matched 32/64
histories differ by at most 0.00261% in magnetic norm and 0.0442% in
nonzero magnetic-rate norm. Their quadratic-energy balance closes
to ``1.36e-11`` relative, but that is a matrix check.
``dynamic_volume_energy.py`` independently integrates the mixed fields
radially, agreeing with the boundary-trace assembly to roundoff. Its
free-potential and toroidal source forms are reused, not independently
refined; this does not finish the uncertainty budget.

``dynamic_patch_checks.py`` evaluates all saved times together, so
each source Green kernel is integrated once. It saves each strip's
physical fields and residuals before completing the whole set.
The redundant unbatched pilot was stopped before any strip completed;
its source and log remain under
``regional-closed-m28-dynamic-patches-unbatched-sources.tar.gz``
and ``regional-closed-m28-dynamic-l32-patches.log``. The active batched
checks use the degree-64 trajectory. The first rule's maximum lower
Faraday defect is 0.317922% of the perimeter electric-field scale,
at 5 seconds. The induction terms there are +0.763893 V and -0.912638 V:
their -0.148745 V mismatch is 16.3% of the larger term, not 0.317922%.
The finer source/perimeter checks are complete at both longitudes and
hemispheres. Their largest circulation change is below ``6.59e-7`` V.
Independent flux-area orders 32/40 change rates by less than
``1.14e-14`` V; quadrature does not explain the observed mismatch.
``dynamic_upper_checks.py`` uses the same
history and preserves mapped line/area orientation. Its completed
cap-interior checks give maximum Faraday error 0.0055943% and current
defect below ``6e-12`` at both line orders 12/24.

``dynamic_reconstruction.py`` contracts the saved states/rates before
the existing volume-source, poloidal-energy and mixed-band checks.
The completed 65--96 band is an observer refinement, not a larger
simulation or changed state. At the same patch/time the defect changes
only to -0.145701 V, still 16.0% of the induction term. The current
moment interpolation errors are below ``4.39e-5`` and source-rule
changes below ``5.5e-10`` on the independently checked radii.
More quadrature or a modest harmonic increase has not cured the
dynamic lower-boundary equation. Retained weak equations and additional
local/interface tests must now be distinguished explicitly.
``dynamic_flux_check.py`` compares these observers on the identical
saved electric perimeters. It retains the particular upper-trace
subtraction when evaluating each added potential/current band.
``regional-closed-m28-dynamic-l64-flux-observers`` saves both
electric-field-scale and induction-term-scale defects. Relative
induction accuracy at the initial steady state is not meaningful;
the absolute voltages remain available. The ``*-q40`` repeat verifies
flux-area integration. The earlier immutable ``*-v0.7`` report records
only a subset; the broad report is now complete.
Do not infer dynamic ribbon closure from steady endpoint voltages:
the magnetic ribbon-flux rate must also enter that check.

The newest checks isolate the lower-potential observation mismatch:

* ``dynamic_weak_check.py`` checks individual retained scalar tests,
  with optional independently integrated electric work. For column
  784, the electric side agrees to ``7.76e-7`` relative at 5 s, while
  the harmonic magnetic observer disagrees by 14.93% at degree 64.
* ``dynamic_potential_pairing.py`` directly pairs the actual test and
  rate sources, including their tied-potential cross terms. The
  finer source rule reduces that test's mismatch to 0.121%.
* ``dynamic_potential_flux.py`` uses the surface divergence theorem
  and the exact source kernel's first derivative to observe patch
  flux without truncating the free potential. It changes neither
  the trajectory nor the electric field. The original worst patch
  improves from -0.148745 V to -0.011303 V at 5 s (16.3% to 1.46%
  of its induction term). Fixed-longitude transverse refinement
  changes the six patch fluxes by at most 0.0000567 V at that time.
  The optional next harmonic band tests the remaining current and
  reflected/upper fields separately. Adding degrees 65--96 raises
  this northern residual to -0.045943 V (5.67%); its smaller degree-64
  result partly reflects cancellation. The southern strip is below
  0.471% at 5 s, but has not had its source-rule repeat. No fitted
  residual is added.

These checks use the same saved history. They do not make the
remaining local discrepancy vanish or certify full validation.
The apparent harmonic-only plateau is now separated explicitly:
at the original worst patch/time, band 65--96 gives -0.0346399912 V
from the current field and +0.0376839906 V from the free potential;
upper/reflected terms contribute only about ``-1.44e-14`` V.
That cancellation must not be used as a convergence certificate.
The next check, ``dynamic_current_flux.py``, now evaluates the vector-
potential loop integral of all volume FACs (including closed logarithms)
and separating sheets directly. It streams source fractions to bound
memory; radial source components have analytically zero closed flux on
the observation sphere. This does not remove physical FACs or construct
radial conducting field lines. The exact source integral agrees with
the saved low-degree current moments to ``4.38e-8`` relative during
the evolution, independently of radial-shell interpolation.

The northern reports ``*-current-flux-q*`` separately vary transverse,
longitude, along-line and perimeter quadrature. With both potential
and current magnetic perimeters refined to 48, the first 5-second
defect is -0.064808 V (7.82%), while the adjacent patch gives +0.060440 V
(7.75%). Their union has only -0.004368 V (0.282%): cancellation does
not make the two local equations accurate. The first patch changes by
``1.08e-5`` V under along-line refinement, ``3.92e-5`` V under longitude
refinement and ``4.18e-5`` V under joint magnetic-perimeter refinement.
These changes are much smaller than its defect, but not formal error
bounds. Current and potential observations share the identical history,
electric perimeter and physical sources throughout.

``dynamic_current_pairing.py`` checks the same untruncated current field
against retained scalar test 784, complementing its existing direct
potential pairing. At 5 s the finer result is -0.0809% of that test's
mass pairing, but the two rules differ by 0.190%, mostly in the sheet
integral. This test is not yet quadrature-certified and does not cover
the other retained tests or local/interface equations. Further tests
with longitude dependence are needed before calling the remaining
patch defect purely a finite-space approximation error.
``regional-closed-m28-direct-current-regressions.xml`` records 134
passing current-flux, patch and potential-source tests, including
analytic dipole measures and direct Cartesian Biot--Savart identities.
The observer source snapshot is
``regional-closed-m28-dynamic-current-observer-sources.tar.gz``.

``regional-closed-m28-dynamic-source-flux-regressions.xml`` records
125 passing source-energy and patch tests, including analytic source
positions inside/outside a cap, radius factors and both orientations.

``regional-closed-m28-dynamic-upper-regressions.xml`` records 202
passing focused tests, including a manufactured two-time upper-sphere
workflow with independent flux, both orientations and sheared endpoint
metrics. Source snapshots accompany the numerical artifacts.
The broader ``regional-closed-m28-dynamic-complete-regressions.xml``
records 329 passing tests. Here "complete" identifies the test run,
not physical acceptance of the experimental model.
``regional-closed-m28-dynamic-physics-regressions.xml`` records another
189 passing volume-field, radial-current, spectral-energy and magnetic-
energy tests. These tests do not certify the saved IGRF trajectory.

The degree-32 poloidal preparation is complete in
``regional-closed-m28-poloidal-l32-r40``. At independent radii 1.1,
1.25 and 1.45, the largest current-moment interpolation error is
``2.95e-5`` and source-order-48/64 changes are below ``1.59e-12``.
These are current-source checks, not an omitted-harmonic energy bound.
The separate degree-33--64 preparation,
``regional-closed-m28-volume-l33-64-r40-q64-n192``, is complete.
The band changes some individual current self energies by up to 18.83%,
not the total trajectory by that amount. It does not add simulation
coordinates or alter the solved FAC/potential trial.
``energy_direction_check.py`` directly integrates three small lower
potential fields before forming their energy. Its order-8 and order-12
calculations use identical amplitudes; they do not modify the trial.
The completed ``regional-closed-m28-potential-direction-energy-q8``
gives positive symmetric energies ``1.17183e-10``, ``1.23845e-10`` and
``2.09108e-10`` in the saved diagnostic normalization. The relative
Frobenius difference from the contracted unit-field form is
``4.995e-6``; maximum diagonal change is ``4.715e-6``. This supports
genuinely small fields rather than dominant matrix cancellation in
these three directions. It does not bound other directions or the
quadrature error. The independent order-12 repeat is complete:
the three generalized energy differences span 0.31--0.51%.
Those values do not bound errors on all potential fields.

``energy_conditioning.trajectory_energy_balance`` distinguishes the
raw weak ODE residual from the derivative of the quadratic magnetic
energy. It retains the raw form and reports its antisymmetric rate
contribution separately. A manufactured test shows that a zero ODE
residual need not imply zero energy defect when quadrature makes H
nonsymmetric. The older ``check_igrf_source_solve.energy_check`` and
``check_igrf_loaded`` energy-coordinate helpers still assume exact
symmetry; do not use them unchanged to certify the new history.
Their source files remain frozen while the full-current integration
records their provenance. This limitation does not affect its current
reconstruction functions or the completed steady solve.
``regional-closed-m28-energy-reuse-regressions.xml`` records 179
passing tests for source assembly, refinement, energy and reuse.
``regional-closed-m28-energy-diagnostics-regressions.xml`` repeats
those 179 tests with an additional independent adaptive-ODE check of
the diagnostic. Sources are preserved in
``regional-closed-m28-energy-audit-sources.tar.gz``.

The preceding state is ``regional-cap-m20-refined.npz`` (5869
coordinates). It is **not** an accepted dynamic trajectory. Its
``-patches`` / ``-ribbons`` reports and the energy records below must
identify that state, not the older reference. Completed controls:

* ``regional-cap-m20-ribbon``: 0.004401% on the original worst cap
  ribbon, versus 0.1864% at order 12.
* ``regional-cap-m20-longitude-spectrum``: ring RMS 0.034678 V/radian,
  versus 0.64347 at order 12.
* ``regional-cap-boundary-convergence``: complete order-12/16 sets,
  separately checking line quadrature and spatial changes.
* ``regional-cap-m20-patches`` / ``regional-cap-m20-ribbons``: complete
  line-order-12/24 sets. Maximum lower circulation 0.006751%, closed
  ribbon mismatch 0.068635%, cap ribbon mismatch 0.008571%; current
  balance below ``2.02e-10``. These remain steady-state checks.
* ``regional-cap-m20-closed-spectrum``: 97.51% of the longitude
  mismatch power is above closed-current order 20. The apex-radius
  component is mostly in retained longitude modes. This is a
  diagnostic, not evidence that one refinement fixes both components.
* ``regional-cap-m20-closed-source-control``: source orders 32/48
  differ by ``1.58e-13`` in the fixed closed-ribbon defect.

``steady_mapping_spectrum.py`` uses one endpoint/covector calculation
for closed and cap lines. Negative/positive ``--apex-offset`` selects
the connectivity region; positions and metrics remain physical.
``--state-key steady`` in energy diagnostics explicitly selects the
new state. Full unit-field forms need no contracted state assumption.
The lower-energy trace-degree contract was corrected for regional
potentials: tied moments must cover the requested degree even when
there are no native harmonics. ``regional-cap-m20-lower-full-*`` and
``regional-cap-m20-toroidal-*`` are new preparations, not older energy
checks relabelled as validation. Check their final reports before
interpreting any partial matrices. The first matched complete-term
energy is ``regional-cap-m20-magnetic-energy-l32-q48-n192``. All
cross terms are present, but integration/harmonic convergence and
dynamic validation remain required. Its ``energy-conditioning-l32``
record distinguishes near-dependent raw current coordinates from
energy accuracy without discarding any mode. The upper-free
quadrature comparison is ``regional-cap-m20-upper-free-convergence``.
``regional-cap-m20-energy-upper-refinement`` checks that refinement
inside the complete energy, including mixed directions. The remaining
near-dependent directions are localized to lower potentials in
``regional-cap-m20-energy-directions``. Their independent physical
work check, ``regional-cap-m20-potential-direction-work``, agrees with
the matrix to ``2.66e-8`` in self-work-scaled entries. These two reports
embed their executed diagnostic scripts; physical amplitudes are saved
for independent energy integration. Neither check removes a mode or
certifies the small energy remainders.

The completed longitude-only closed-current refinement is
``regional-closed-m28-cap-m20-complete`` (final ``.npz`` and ``.json``;
``.parts`` and logs preserve the work preparation). It retains
all order-20 cap fields and adds 128 closed modes at radial degree 7.
``closed_longitude_refinement.py`` and ``cap_longitude_refinement.py``
share the verified regional source reader. A fresh source archive and
171-test report accompany this run. The separate
``regional-closed-m28-cap-m20.parts`` contains only a two-block pilot,
not a completed or accepted solve. Its sources are archived separately.

``regional-cap-m20-lower-steady-q12-n192-k160-t64`` is an independent
contracted lower-energy refinement on the already completed m20 state.
It must not be relabelled as validation of the new closed-order-28
state, which will need its own same-state checks.

The older workflow and controls below explain the construction:

* **Completed coupled solve:** ``work.py --steady`` rebuilds both boundary laws
  on ``unrestricted-potential-reference.npz`` and solves for one coupled
  equilibrium. It does not inherit a previous work matrix or energy.
* **First independent checks:** ``steady_check.py`` and
  ``steady_patch_checks.py`` evaluate that exact saved state, not a
  lower-potential correction with older fixed currents.
  ``steady_solve_check.py`` separately checks linear-solve arithmetic
  by invertible equilibration and direct physical-field comparisons.
  ``steady_ribbon_checks.py`` reuses saved patch fields to check
  conjugate footpoint voltages. ``--include-upper`` additionally
  evaluates the same state's upper load at mapped cap endpoints;
  that requires upper-field integration, not new lower fields.
* **Energy:** ``magnetic_energy.py`` combines matching source-integrated
  potential and current forms, including all cross terms. Existing
  complete-term candidates still require convergence checks.
* **Historical experiments:** ``HISTORY.rst`` preserves the laboratory
  record through 2026-10-28. Its older commands, timings and "running"
  statements are not the current workflow or live process status.

At the 2026-10-29 update the first coupled solve and its broad steady
checks are complete. Near-footprint local Faraday and endpoint-mapping
defects remain. A refined coupled control has also completed, but its
inherited work rule is not split at the added spline knots. Its worse
local curls are not clean evidence of spatial convergence. A complete
split-rule rebuild is complete in ``coupled-potential-mesh16-split-work``.
Its ``-probes.json`` and ``-stress.json`` checks show substantially
smaller local curls but persistent endpoint mapping discrepancies.
No accepted dynamic IGRF trajectory exists on these trials.

The current focused controls are:

* ``remainder_enrichment.py --steady`` tests the analytically motivated
  closed ``x^3 log(x)`` potential remainder in the coupled problem.
  It retains every current and both Hall cross directions. The new
  ``closed-current-p7-remainder-complement`` solve is **rejected as a
  Faraday repair**: its near-dependent scalar basis gives severe
  arithmetic sensitivity and worse independent curls. Positive work
  and a small algebraic residual did not detect this. The exact
  coordinate change passes its independent field check; the numerical
  conditioning does not. ``coupled-remainder-work-audit.json`` compares
  physical work with the assembled matrix and a second solve scaling.
  ``coupled-remainder-dissipation-fields.json`` shows that improved
  arithmetic alone does not repair the spatial equations. Original
  failed assembly, solved fields and diagnostic sources are preserved.
* ``regional_potential_solve.py`` tests a single lower scalar space:
  local splines, shared Hermite endpoint traces, and the retained
  logarithmic families. It removes only the exactly known constant
  gauge, and does not add the rejected remainder. All FACs, sheets,
  tied potentials and upper loads are unchanged. This is a different
  finite approximation space, not an exact embedding of the old
  harmonic/regional sum. Its 8/16-interval controls reuse the same
  source work rule, split at all knots. The finer solve has 5485
  coordinates instead of 6574. ``regional-potential-work-audit.json``
  finds matrix/field dual disagreement ``1.18e-11`` and relative
  dissipation disagreement ``1.45e-15``. An independent invertible
  solve scaling changes electric fields by ``1.77e-10`` in sampled
  ``L2`` norm. This fixes the observed arithmetic instability, not
  the full Faraday problem. The matrix is boundary dissipation/work,
  not magnetic energy. Physical probes are saved separately in
  ``closed-current-p7-regional-potential*-fields.json``.
  Exact solve sources are in ``regional-potential-solve-sources.tar.gz``
  and ``regional-potential-mesh8-sources.tar.gz``; the earlier enrichment
  diagnostics are in ``coupled-remainder-audits-sources.tar.gz``.
  The completed ``regional-potential-summary.json`` collects arithmetic
  and spatial results. Refining 8 to 16 intervals reduces the largest
  sampled radius-normalized curl by about 17-fold; derivative-step
  uncertainty is below ``4e-8`` in that ratio. The largest mapping
  defect decreases only from 1.654% to 1.550%. These stress points are
  1.3--1.6 km from the footprint, finer than the intended resolved scale.
  Same-state finite-patch/ribbon, magnetic-energy and dynamic checks
  are still required. The follow-on ``regional-mesh8/16-patches``
  compare fixed physical patches at longitudes 0.7 and 4.6 in both
  hemispheres, line orders 12/24 and source order 32. Their progress
  snapshots preserve partial results; only the final report establishes
  completion. ``regional-potential-work-audit-sources.tar.gz``
  and ``regional-potential-summary-sources.tar.gz`` preserve the
  exact diagnostic drivers.
  ``regional-resolution-scales.json`` distinguishes surface distance
  from height. The finer interface-adjacent cells span 255--304 km
  on the closed side and 17--21 km on the cap side. A degree-70/80
  decaying solid harmonic has radial field scale ``r/(l+2)`` of
  90/79 km, not a hard sampling interval. These local/singular bases
  are not globally band-limited SH fields.
  ``regional-balance-summary.json`` preserves the completed
  order-12/24 comparison at both longitudes: 24 patches and 24
  ribbons per rule and state. Maximum patch defect decreases from 0.03012% to
  0.008002%, closed ribbon defect from 0.1084% to 0.07498%, and
  cap ribbon defect only from 0.1904% to 0.1864%. Current balance
  is below ``2.19e-10`` on the finer state. Line-rule changes are
  below ``2.7e-13`` for ribbons and ``2.7e-9`` for fine patch ratios.
  These are not magnetic-energy/dynamic acceptance. The cap ribbons use the
  actual affine upper load, not a fit to the lower electric field.
  ``regional-mesh16-ribbon-source-control.json`` independently changes
  source orders 24/32/48 on the worst ribbon; its defect changes by
  less than ``5.3e-13``. The cap loops separately have much smaller
  circulation than the endpoint voltage mismatch.
* ``cap_ladder.py`` now also retains all trailing logarithmic currents
  when solving nested cap spaces. Its ``regional-cap-control`` re-solves
  preserve both Hall cross directions and all potential/sheet fields.
  Cap radial degrees 8/10/12 and longitude degrees 8/12 leave almost
  the same worst ribbon discrepancy. ``regional-upper-control`` keeps
  every current and grazing shape while selecting native harmonic
  degrees 8/12/16. Their ribbon checks are nonmonotone; a smaller
  defect at one point is not a preferred model or full convergence.
  These exact subspace controls introduce no new physical laws and
  no accepted energy/trajectory. ``regional-boundary-controls-sources.tar.gz``
  preserves the diagnostic drivers and 23 cap-ladder contract tests
  pass in ``regional-cap-ladder-contract-tests.xml``.
  ``regional-upper-work-quadrature.json`` completes the separate
  area-integration check of retained upper equations. Order-48/72
  relative dual residuals are ``1.12e-12``/``5.08e-11`` on the unchanged
  state: not the observed ribbon-error floor, but not energy acceptance.
  ``regional-ribbon-longitude-spectrum.json`` finds 99.733% of the
  longitude-covector mismatch power above the cap-current cutoff 12,
  with 97.229% in orders 13--16. Nested 64/128 sampling agrees.
* ``cap_longitude_refinement.py`` tests that identified missing band
  using direct Green sources and the same work quadrature. Unlike
  the older ``cap_refinement.py``, it also supplies radial degrees
  1--3 in the new longitude orders: those are not covered by the
  original cubic-current family, which stops at order 12. Every added
  FAC is bounded and has zero net flux on its leg. Existing potentials,
  FACs, sheets and logarithmic terms are unchanged; both Hall cross
  directions and the upper load are assembled. Extending 12 to 16
  adds 192 coordinates, about 3.5%, without changing radial resolution.
  Its completed steady output, not partial source checkpoints, is
  required before testing whether the ribbon mismatch improves.
  ``regional-cap-m16.parts`` is only the two-longitude pilot; the full
  preparation uses ``regional-cap-m16-refined.parts``. Its final solve
  is followed by ``regional-cap-m16-ribbon.json`` on the unchanged
  physical ribbon. Twenty-nine focused tests pass in
  ``regional-cap-longitude-contract-tests.xml``. Independent net-current
  rules (48 by 160 and 80 by 192) give relative imbalances below
  ``4.6e-16`` for the added modes, recorded in
  ``regional-cap-longitude-flux.json``. This is a source identity,
  not acceptance of the re-solved electric field. Exact pilot and
  final driver sources are in ``regional-cap-longitude-sources.tar.gz``.
  The completed ``regional-cap-m16-refined`` state has 5677 coordinates.
  Its first fixed-ribbon check improves 0.1864% to 0.005980%; the
  intermediate ``regional-cap-complete-control-p12-m14`` solve gives
  0.07294%. The updated ladder selects exact column support and
  retains the new low-radial-degree modes correctly. These are
  complete re-solves, not projections of the fine solution.
  ``regional-cap-m16-patches`` and ``regional-cap-m16-ribbons`` check
  the wider set on this same state; ``regional-cap-m16-source-control``
  and ``regional-cap-m16-longitude-spectrum`` separate integration
  and residual spatial content. A partial checkpoint is not a pass.
  The source control is complete: orders 32/48 change the selected
  normalized ribbon defect by ``6.6e-14``. The complete ring RMS drops
  0.64347 to 0.11941 V/radian, with 96.29% of remaining power above
  order 16. This motivates ``regional-cap-m20-refined``; that assembly
  retains radial degree 12 and the identical work rule.
  ``regional-cap-m16-arithmetic.json`` records relative electric L2
  sensitivity ``3.97e-9`` to an independent invertible solve scaling.
  ``regional-cap-m16-closed-ribbons-q12.json`` checks the eight closed
  ribbons of the completed first line rule (maximum 0.072650%).
  ``regional-cap-validation-contract-tests.xml`` records 109 passed
  tests; drivers are archived in ``regional-cap-validation-sources.tar.gz``.
  ``regional-cap-m16-upper-free-energy.json`` applies unchanged
  unit-field energy forms to the new upper amplitudes after verifying
  exact geometry/map equality. Its last quadrature change is
  ``4.11e-7``; it does not include tied/reflected/current cross terms.
* ``voltage-current-duality-p9.json``: the common voltage does nearly
  zero work on all magnetic current tests (relative dual norm
  ``1.42e-5``). Magnetic currents differ from the required voltage
  currents by ``2.106e-4`` in dissipation norm; their best fit in the
  existing trial differs by ``1.782e-4``. This comparison shares the
  magnetic endpoint map and is not a local Faraday certificate.
  The exact driver is in ``voltage-current-duality-sources.tar.gz``.
  ``best-current-projection-p9-probes.json`` confirms that the best
  global current fit can have worse local electric curl. This saved
  projection is not an equilibrium or a proposed replacement model.
* ``closed_current_refinement.py``: retain the complete direct-source
  trial and extend only closed FAC degrees from five to seven. The
  storage degree twenty-four is padding, not the active closed degree.
  The driver reuses unchanged work blocks and computes both new Hall
  cross directions. ``--prepare`` permits disjoint longitude batches;
  their final accumulation is ordered. The degree-seven and nested
  degree-six solves and independent checks are complete. The summary
  ``closed-current-refinement-summary.json`` retains spatial changes,
  line-rule uncertainty and the individual source reports. Near-footprint
  mapping improves only 7--8%, and curls and finite-patch balances are
  nonmonotone. This is not a successful full Faraday repair. The actual
  closed degree is five/seven, not the padded storage degree twenty-four.
* ``current_refinement_check.py`` evaluates nested states together at
  identical physical points, without projection. Both endpoint loads,
  current continuity, electric curl and mapping are checked independently
  of the assembled work matrix. Saved lower/upper fields preserve
  expensive evaluations even when a later check fails.
  ``closed-current-p5-p6-p7-fields.json`` retains a failed ``1e-8``
  batch/single arithmetic gate (largest difference ``5.00e-8``).
  ``batched-field-arithmetic-audit.json`` isolates this to the free
  potential coordinate transform, not the FAC or sheet integrals.
  It is far smaller than the remaining mapping errors, but is not hidden.
  ``closed-current-refinement-log-curvature.json`` decomposes the saved
  independent curls: free logarithmic and remaining contributions are
  large and partly cancel. Deleting the logarithmic part after solving
  would worsen the sampled error, not repair the physical equations.
  Its exact source is in ``current-refinement-log-curvature-sources.tar.gz``.
* ``closed-current-p5/p7-patches.json`` and matching ``-ribbons.json``
  are complete at line orders 12/24 and source order 32. The maximum
  normalized ribbon mismatch is about ``2e-4``, with line-rule changes
  below ``5.7e-14``. Current balances include separating sheets and
  are below ``2.23e-10``. These sampled finite balances are not full
  spatial or dynamic acceptance. No job from this comparison remains
  running. Exact final diagnostic sources are preserved in
  ``current-refinement-final-diagnostics-sources.tar.gz``.
* ``voltage-angle-rule-p9-k3-m18-q*-n128``: an independent voltage-work
  quadrature comparison. Ordinary angle Gauss rules split at the same
  physical spline knots; singular-source integration is unchanged.
  Exact-dipole controls validate this change independently of IGRF.
  ``voltage-angle-rule-quadrature.json`` passes the existing cross-field
  quadrature criteria (operator change ``2.15e-4``; sampled field changes
  below ``8e-7``). The physical patch-current defect remains ``1.67e-4``.
  Prepared geometry and sources are retained. This is integration
  acceptance, not full magnetic-model or dynamic acceptance.

The latest potential-contract record is
``regional-potential-contract-tests.xml`` (220 passed), including empty
harmonic spaces, scalar/gradient consistency, dual work, and exact gauge
identities. Earlier targeted records are ``current-refinement-final-tests.xml``
(129 passed) and ``faraday-physical-identities-tests.xml`` (195 passed).
The extended ribbon/patch contracts have 33 passing checks in each
``regional-ribbon-final-contract-tests-numpy/jax.xml`` run. These
independent CPU diagnostics preserve units, orientation, unequal
endpoint metrics, an imposed nonzero voltage defect, and source/state
provenance. Running under both backend configurations is not a claim
that the SciPy diagnostic quadrature itself executes on JAX.
``regional-balance-diagnostic-sources.tar.gz`` and
``regional-resolution-scales-sources.tar.gz`` preserve these drivers.
No production ``Simulation`` code changed in this refinement round.

The independent steady reference is ``steady_voltage.py``, reusing
the voltage/current equations in the earlier ``steady_electric.py``.
It does not use the magnetic work or energy matrix. Its manufactured
case has analytic nonzero IGRF FAC and prescribed boundary drives;
its benchmark case retains the original forcing. Finite-patch current
checks integrate separately across spline knots, without dividing
by B_r. ``grazing_geometry.py`` preserves actual grazing values and
tangents in this boundary-only reference; it does not alter the
magnetic solve or supply a corrected volume map. The constrained and
polynomial modes are diagnostic comparisons, not alternate physics.

``voltage-grazing-and-convergence.json`` records the geometric defect
and reference refinement. The two ``voltage-*-sources.tar.gz`` archives
preserve the source versions of earlier controls. For a fresh result::

   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 \
     VECLIB_MAXIMUM_THREADS=1 python \
     docs/validation/igrf_interface_transmission_2026-10-24/steady_voltage.py \
     --geometry docs/validation/igrf_interface_transmission_2026-10-24/shared-geometry-control.npz \
     --geometry-evaluation traced \
     --case manufactured --intervals 4 --longitude-degree 4 \
     --order 16 --longitudes 64 --output /private/tmp/igrf-voltage-manufactured.json

The geometry choice is now explicit: ``traced`` integrates the field-line
flow and its variations and is slower; ``polynomial`` and ``constrained``
remain diagnostic controls, not validated replacements for that flow.
Use small controls before the larger example above. No saved magnetic
state is silently moved to the new geometry.

The subsequent mathematical audit identified a wrong polar regularity
assumption in the voltage reference. Geographic apex longitude is not
physical polar azimuth; Fourier order does not determine radial vanishing
order. The active voltage space now uses splines in polar distance, with
one potential value at each pole and finite gradient energy. Both even
and odd radial powers remain available to every nonconstant longitude
mode. This does not assert pointwise smoothness of every trial function.
``voltage-before-polar-fix-sources.tar.gz`` preserves the earlier source;
previous voltage coefficients must not be interpreted in the new space.

``field_line_geometry.py`` supplies one consistent volume/endpoint map
from arclength flow and its variational equations. It preserves the
actual apex tangency without an endpoint-only repair. ``geometry_checks.py``
compares conserved magnetic flux and independently refines ODE tolerance
and background derivatives. The sampled ``variational-geometry-checks.json``
finds flux defects of order 1e-10 to 1e-11, versus 1e-5 to 1e-7 for the
interpolated/control maps. Its source archive preserves the exact run.
These are geometry checks, not magnetic-state or energy acceptance.

The exact tilted-dipole tests independently check positions, derivatives,
near-grazing limits, polar approximation and a complete driven steady
voltage solve. Magnetic comparisons now invert endpoint labels to compare
the same physical Cartesian points, rather than unchanged labels on
different maps.

Four completed ``voltage-traced-*`` controls and their source archive
record the first new solves. The 74-coordinate manufactured solution
improves under integration refinement: maximum sampled E error decreases
from 2.53 percent to 0.00864 percent, and finite-patch current defect from
0.905 percent to 0.00282 percent. The original-forcing controls remain
unconverged (about 4 percent patch-current defects). These results must
not be presented as a resolution of the magnetic Faraday discrepancy.
All four controls finished; no new trajectory or energy is accepted.

The subsequent fixed-space study keeps the original-forcing space at
272 coordinates and varies integration only. Its comparison driver is
``quadrature_convergence.py``. The completed order-6/10/14 controls at
32 longitudes are summarized in ``voltage-fixed-space-q6-q14.json``.
Order 10 to 14 passes the predeclared sampled integration criteria:
maximum electric-field change is ``4.64e-6`` relative, but the
near-equatorial patch current defect remains ``0.0415236``. The
independent perimeter rule is stable to about ``1.51e-12``. The separate
64-longitude control has also completed. Its largest individual patch
change, ``1.085e-4``, narrowly fails the predeclared ``1e-4`` criterion;
the maximum patch defect remains about 4.16 percent. All four comparisons
are in ``voltage-fixed-space-quadrature.json``, with exact sources in
``voltage-quadrature-study-sources.tar.gz``. None are dynamic acceptance.

The comparison also evaluates the coefficient of the inverse lower
law's ``1/(h.n)`` current term directly at the equator. It is a
diagnostic of current amplification, not a new boundary condition or
removal of modes. The derivation and current status are in the main
validation document. Geometry batching preserves the old sampled
positions and derivatives exactly; ``variational-geometry-batched-checks.json``
and ``field-line-geometry-before-batching-sources.tar.gz`` retain that
optimization's evidence.

A subsequent exact-dipole polar check found cancellation in the
unprojected flow variations. The active ``field_line_geometry.py`` now
transports transverse variations in log-apex-radius coordinates. This
is an equivalent geometric derivative, not a changed field or load.
At the actual most polar order-14 node, tangent error decreases from
``5.07e-4`` to ``1.12e-9`` at the same tolerance. The extended IGRF
checks are in ``transverse-variational-geometry-checks.json``; the
regression report is ``quadrature-and-transverse-geometry-tests.xml``.
The ``voltage-transverse-benchmark-k3-m6-q10-n32`` control is a fresh
re-solve, separate from the completed pre-correction quadrature study.
Do not transfer acceptance from an old state to this corrected geometry.

That corrected solve completed with essentially unchanged patch defect
``0.04152360848``. Its equatorial residue is overwhelmingly outside the
retained longitude space: 99.535 percent of its squared amplitude is in
modes above six. The necessary steady current-continuity limit and its
coordinate form are derived in the main validation document.

``voltage_refinement.py`` now separates this spatial error from integration:
it solves degrees 6/9/12/18 on the same radial space and saved traced
boundary tables, using both 48- and 96-longitude rules. Lower-degree
systems are exact principal subspaces, not projections of a solved state.
The ``voltage-longitude-refinement-k3-q10`` artifacts contain the common
quadrature, matrices/states, incremental checks and final report when
complete. Physical current checks, not the automatically curl-free
voltage representation, determine whether the refinement helped.

That longitude study is now complete. On the 96-longitude rule, worst
sampled patch defects at degrees 6/9/12/18 are respectively
4.161/0.2948/0.5612/0.4517 percent. The equatorial residue decreases
monotonically by a factor of 14.3 overall, but the patch maximum does
not decrease monotonically. At degree 18, 97.912 percent of the residue
power is now in retained modes, prompting a separate radial-degree
check. The degree-18 state changes by ``7.44e-7`` in work norm between
longitude rules; the full operator change ``1.47e-3`` narrowly fails
the original ``1e-3`` criterion. No acceptance threshold was changed.

The same driver accepts ``--radial-degree`` and reuses the saved rule
when its geometry inputs, source files and spline knots match. The
``voltage-radial-p7-k3-m18-q10`` and ``voltage-radial-p9-k3-m18-q10``
controls retain the same physical model; their progress/final reports
distinguish completed checks from pending ones. Source snapshots and
85 passing focused tests are in ``voltage-radial-refinement-sources.tar.gz``
and ``voltage-radial-refinement-tests.xml``. Radial degree changes are
not nested spline embeddings and do not inherit the old quadrature
acceptance. Dynamic Faraday and magnetic energy remain separate gates.

Both radial controls have completed. The maximum near-equatorial patch
defect decreases from 0.4517 percent (radial degree five) to 0.01530 and
0.005872 percent (degrees seven and nine). The worst overall patch moves
to the cap, at 0.1123 and 0.1063 percent. These are 998- and 1220-coordinate
solutions; the independent checks take about four minutes once geometry
is available. Local near-equatorial derivative checks remain less
accurate than finite-patch balances, so the latter are not full acceptance.

A new exact dipole endpoint check identified a concrete restriction in
the old cap space: ``x=1-cos(a)`` admits only even powers near
grazing, whereas the joint lower/upper current equation can require an
independent cubic voltage term. The derivation is in the main validation
document and the regression evidence in ``voltage-cap-balance-tests.xml``.
The active cap basis now uses ``x=2*a/pi`` and equates its first two
coefficients. It retains zero grazing slope but permits independent
cubic and higher odd terms, with no changed impedance or zero-FAC
condition. The closed basis and physical interval boundaries are
unchanged. Old cap coefficients must be evaluated with their archived
source, not the new basis.

The ``voltage-cap-angle-p7/p9/p11-k3-m18-q10`` controls are complete;
their worst patch-current defects are 0.1364/0.01684/0.009542 percent.
At degree nine the formerly worst cap patch improves about 108-fold,
but other patches and the junction do not all improve monotonically.
The order-14 controls are also complete: the degree-nine/eleven patch
maxima are 0.01670/0.009477 percent. The degree-nine rule change gives
state work-norm change ``1.144e-5`` and maximum sampled current change
``5.075e-5``, but full operator change ``0.0129962`` fails the original
``0.001`` criterion. These results are in
``cap-angle-quadrature-convergence.json``. The independent decomposition
in ``cap-angle-quadrature-location.json`` reproduces that worst operator
direction's error and locates over 99.9999 percent in the first cap
interval, mainly its lower-boundary work. This does not explain away
the separate closed near-equatorial spatial error or establish complete
integration acceptance.
Geometry-only cache reuse is verified by the exact archived recipe and
unchanged dependencies; the original rule is preserved and the new
metadata copy has bitwise-identical physical arrays. Sources and this
one-time provenance update are in ``cap-angle-sources.tar.gz``; all
87 focused tests pass (``cap-angle-tests.xml``), together with 82
neighboring interface, manufactured-closure and workflow tests. The
comparison/location drivers are preserved in
``cap-angle-rule-check-sources.tar.gz`` and
``cap-angle-work-location-sources.tar.gz``. No calculation from this
cap-angle round is still running. The new solves still require
integration acceptance and do not validate the magnetic reconstruction
or a dynamic trajectory.

Scientific responsibilities
---------------------------

The important path through the code is:

1. **Geometry and magnetic trial.** The saved reference defines all
   current 5997 coordinates and its exact geometry. ``sources.py`` evaluates
   regular/logarithmic FAC potentials, gradients and upper current
   fields directly. Shared tracing and Green operators remain in
   ``scripts/tools/check_igrf_*.py``. FAC transport follows IGRF, not
   radial conducting paths.
2. **Physical boundary work.** ``work.py:direct_boundary_work`` integrates
   the lower sheet law, upper load and prescribed drive into ``D, f``.
   All Hall cross directions use the same fields and quadrature.
   ``direct_steady_solve`` saves the complete work before its positivity
   check and solves the full nonsymmetric ``D x = -f``.
3. **Independent steady equations.** ``steady_check.py`` checks both
   boundary currents, local Faraday, endpoint mapping and interface
   traces. Its finite differences are diagnostic stencils, not the
   evolution discretization. ``steady_patch_checks.py`` checks lower
   finite-patch electric circulation and current balance with separately
   integrated volume FAC and sheet-line flux. ``patch_grid.py`` owns
   their common oriented patch geometry. ``steady_ribbon_checks.py``
   compares corresponding closed-region paths on the two ionospheres:
   ideality makes the intervening field-line sides contribute no voltage.
4. **Complete magnetic energy.** ``potential_source_energy.py`` integrates
   the lower free/tied potential form; ``upper_potential_energy.py``
   supplies the source-integrated upper free/free form.
   ``volume_sources.py`` and ``poloidal_energy.py`` prepare and integrate
   current contributions. ``magnetic_energy.py`` combines the matching
   forms, upper reflection and every potential/current cross term.
   The full particular-current input includes toroidal energy as well
   as poloidal energy and the lower ball.
5. **Accuracy versus conditioning.** ``energy_conditioning.py`` changes
   regular-current coordinates invertibly, without deleting physical
   directions. ``energy_band_check.py`` evaluates additional harmonic
   bands of fixed mixed fields. Neither routine certifies a trajectory.

Some active routines still live in
``../igrf_interface_potential_audit_2026-10-14/``, notably
``steady_geometry.py``, ``conforming_sources.py`` and ``trace_energy.py``.
They are dependencies, not abandoned physics. Likewise,
``potential_space_check.py:normal_current_flux`` is reused by the current
patch checker even though that module's command-line experiment is a
fixed-current control.

These cross-directory imports are remaining organizational debt.
Their paths and numerical code are deliberately unchanged during the
running checks. After their evidence is frozen, reusable calculations can
be relocated together with import, checkpoint and reproduction checks;
moving dated folders wholesale would break the active path.

Artifacts and what they mean
--------------------------------------------------------------------------------

All names here are relative to this directory. The adjacent JSON
reports and checkpoint ``inputs.json`` record options and SHA256
provenance; a familiar filename is not sufficient to match two trials.

* ``shared-geometry-control.npz``: traced geometry shared by both source
  families, including the common footprint derivative.
* ``unrestricted-potential-reference.npz`` and ``.json``: the complete
  trial with 3342 lower free, 588 upper free, 945 regular-current and
  49 logarithmic-current coordinates. Its embedded ``reference_state``
  is not a new solved equilibrium; it carries no inherited ``D, f, H``
  or trajectory.
* ``unrestricted-work-q24-s32-n128.parts/``: resumable work samples and
  the assembly's input/code manifest. Do not edit or mix checkpoints.
* ``unrestricted-work-q24-s32-n128.work.npz``: complete ``D, f``,
  saved before solve checks. Its existence alone does not mean a solve
  succeeded.
* ``unrestricted-work-q24-s32-n128.npz`` and ``.json``: saved solved
  state, physical trial and work, plus the residual and provenance.
  Even a successful solve is not independent physical validation.
  State SHA256:
  ``16073a4e0c2571c9f98ed2c117d16d0b85dca885fda469077bbf63f6ce136773``.
* ``unrestricted-steady-arithmetic.json``: full-Hall-system diagonal
  equilibration changes sampled boundary electric fields by at most
  ``1.04e-8`` relative and the physical dissipation norm by ``2.04e-11``.
  Coefficients themselves change by ``7.14e-5`` relative. This separates
  coefficient conditioning from physical-field sensitivity; it is not
  a spatial-accuracy or Faraday test.
* ``unrestricted-steady-check-s32.json`` and
  ``unrestricted-steady-stress-s48.json``: local, mapping and interface
  diagnostics and a focused source-order check. Reports are written
  only when their respective checks finish; a listed name alone does
  not assert completion.
* ``unrestricted-steady-patches.progress.json`` and the adjacent
  ``.parts/`` directory: completed strip evidence during the patch
  run. ``unrestricted-steady-patches.json`` is its final report.
* ``unrestricted-steady-log-balance.json``: the focused interface
  diagnostic. ``faraday_scale_check.py`` keeps
  the current, tied potential and free-potential contributions separate.
  Its total logarithmic prediction now includes the paired FAC lifting;
  older predictions that omitted this term do not describe that trial.
  The prediction derives the current curvature from ``-Delta psi=j_r``;
  it requires no obsolete scalar-interpolant coefficient cache.
  On the two sampled closed legs the predicted free-potential logarithm
  agrees with measured curl growth to about 0.3% and 1.2%. The FAC and
  its paired lifting cancel their leading contributions.
* ``steady-paired-interface-control.npz`` and ``.json``: a completed
  restricted steady-domain comparison. It
  retains all FACs and sheets and re-solves the coupled system with
  zero independent logarithmic potential curvature. Its original,
  unrestricted weak-equation residual is explicitly reported. This
  control is not the canonical solved state or a dynamic initializer.
  ``steady-paired-interface-control-distance.json`` records the
  dissipation-norm difference and full dual-work residual; the
  adjacent ``-check.json`` is written when its physical checks finish.
* ``unrestricted-steady-ribbons-initial.json``: a frozen snapshot of
  12 closed-region ribbons at perimeter order 12, plus the first four
  repeated at order 24. Sampled path lengths are 196--846 km. The
  largest normalized voltage mismatch is ``4.74e-4``. Neither this
  partial quadrature comparison nor cancellation along a finite path
  establishes pointwise or dynamic Faraday accuracy.
  ``unrestricted-steady-ribbons-q24.json`` completes the repeated
  order-24 rule on all twelve ribbons: the largest normalized change
  is ``1.79e-12``, holding source order 24 fixed.
* ``magnetic-energy-source-upper-q64-l64.npz`` and ``.json``: complete-term
  candidate energy on this trial, not yet accepted for evolution.
  ``energy-source-coordinates-q64.npz`` stores its matching invertible
  source-coordinate factor; that factor is not an energy correction.
* ``unrestricted-steady-energy-trace-control.json``: contraction of the
  degree-32/64 trace-energy candidates against this exact steady state.
  The change is ``4.93e-7`` relative, with particular-current energy
  held fixed at degree 64. It is not coordinated energy convergence,
  an inverse-operator check or permission to start dynamics.
* ``manufactured-singular-induction.json``: an exact periodic Cartesian
  transient with volume FAC, an explicit FAC sheet, a logarithmic
  magnetic footprint, and both boundary laws. Independent integration
  checks volume energy and boundary power. The accompanying tests also
  check curl, divergence, sheet measures and a one-mode evolution.
  This is not an IGRF or closed/open-junction trajectory; its orthogonal
  poloidal/toroidal fields do not exercise IGRF cross energies.
* ``unrestricted-steady-ribbons-source32.json``: completed ribbon checks
  using all three patch integration rules. The maximum normalized
  mismatch remains ``4.74e-4`` after source-order refinement 24 to 32.
* ``coupled-potential-mesh16.npz``: unrestricted coupled refinement with
  1568 additional lower potential coordinates. Every FAC, sheet, load
  and free logarithmic function remains. The inherited work nodes do
  not split at the new knots, so this is a spatial/integration control,
  not a validated replacement. Its ``-quadrature.json`` compares the
  full potential work **action**, not just total dissipated power, on
  properly split rules. ``-probes.json`` and ``-arithmetic.json`` are
  written when their respective independent checks finish.
* ``weak_faraday_check.py`` compares compact-test work with separately
  differentiated curl on the same represented field. A nonzero common
  value is a real residual, not a passed Faraday test. Its one-sided
  windows do not test a distributional interface jump.
* ``coupled-potential-mesh16-split-work.parts/``: immutable, resumable
  source preparation for a fresh full boundary assembly on the refined
  knot-split rule. It uses 12 Gauss points per new interval instead of
  24 per old interval, retaining the same total lower node count.
  All potential/current Hall cross terms are rebuilt together. A
  partly populated directory is not a finished solve or validation.
* ``mixed-sensitive-l32-l64-l96-controls.json``: coordinated energy
  refinements of fixed diagnostic fields, not a simulation history.
  ``log-patch-igrf-quadrature.json`` and
  ``log-patch-quadrature-tests.xml`` check source-flux quadrature, not
  the solved model.

Physical basis choices belong to the saved trial. Work/source quadrature
orders and the harmonic degrees used to integrate energy are accuracy
controls, not extra evolving degrees of freedom. Inspect the actual
saved trial and report rather than inferring its size from a filename.

Reproduction and next checks
----------------------------

Run from the repository root in the project's numerical environment.
The commands below reproduce the calculation; **do not launch a
second writer while a check is running**. An interrupted
run can reuse its checkpoints only with matching inputs, code and options.

The completed work assembly used::

   IGRF_AUDIT=docs/validation/igrf_interface_transmission_2026-10-24
   env PYTHONPATH=.:src:../kompe/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 python "$IGRF_AUDIT/work.py" \
       --steady "$IGRF_AUDIT/unrestricted-potential-reference.npz" \
       --lower-order 24 --lower-longitudes 128 --longitudes 128 \
       --upper-order 48 --source-order 32 --workers 4 \
       --output "$IGRF_AUDIT/unrestricted-work-q24-s32-n128.npz"

Only after the solved NPZ and its matching JSON exist, check that same
state. Choose fresh report paths if any inputs or options change::

   IGRF_AUDIT=docs/validation/igrf_interface_transmission_2026-10-24
   IGRF_STEADY="$IGRF_AUDIT/unrestricted-work-q24-s32-n128.npz"
   env PYTHONPATH=.:src:../kompe/src python "$IGRF_AUDIT/steady_check.py" \
       --steady "$IGRF_STEADY" --source-order 32 \
       --longitudes 0.7 2.7 4.6 --steps 0.0002 0.0001 \
       --interface-angles 0.01 0.005 --interface-longitudes 16 \
       --output "$IGRF_AUDIT/unrestricted-steady-check-s32.json"
   env PYTHONPATH=.:src:../kompe/src python "$IGRF_AUDIT/steady_patch_checks.py" \
       --steady "$IGRF_STEADY" --rules 12:24 24:24 24:32 \
       --flux-orders 24 48 --workers 4 \
       --output "$IGRF_AUDIT/unrestricted-steady-patches.json"

The arithmetic control, which does not replace the saved state, is::

   env PYTHONPATH=.:src:../kompe/src python "$IGRF_AUDIT/steady_solve_check.py" \
       --steady "$IGRF_STEADY" --source-order 32 \
       --output "$IGRF_AUDIT/unrestricted-steady-arithmetic.json"

Completed pairs in the patch progress report can already supply steady
ribbon checks. Use a new output for each snapshot::

   env PYTHONPATH=.:src:../kompe/src python "$IGRF_AUDIT/steady_ribbon_checks.py" \
       --patch-report "$IGRF_AUDIT/unrestricted-steady-patches.progress.json" \
       --output "$IGRF_AUDIT/unrestricted-steady-ribbons-initial.json"

The first physical check includes local stress and interface checks;
the second integrates resolved-scale lower patches with shared edges.
They complement one another. Neither supplies dynamic magnetic-flux
rates or accepts the energy. Independent upper/mapping refinement and
matching energy remain required before evolving a new history.

Focused diagnostic tests, without starting another physical solve::

   env PYTHONPATH=.:src:../kompe/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 pytest -q \
       tests/test_igrf_validation_workflow.py \
       tests/test_igrf_patch_balance.py \
       tests/test_igrf_interface_transmission.py

Historical controls and preservation
--------------------------------------------------------------------------------

``physical_loop_checks.py``, ``physical_patch_checks.py`` and
``resolved_scale_checks.py`` retain the fixed-current lower-potential
experiments. They help distinguish quadrature, representation and
equation errors, but cannot stand in for the coupled checker.
``work.py --lower/--upper`` reproduces the older interpolated-source
assembly; it is not the selected direct-source route.

The detailed old results, unsuccessful representations and reproduction
commands are preserved in ``HISTORY.rst``. The former public overview is
retained verbatim as ``overview_2026-10-28.rst`` for provenance, not as
another current status page. Earlier evidence remains in the other
dated validation directories and the published IGRF development record.

Do not delete a failed experiment merely because its result was rejected:
it may be the control that excludes a suspected cause. Preserve executed
source snapshots, manifests, partial checkpoints and named result files.
New results should update the current status and their own reports,
rather than appending another contradictory "current" statement to the
frozen history.
