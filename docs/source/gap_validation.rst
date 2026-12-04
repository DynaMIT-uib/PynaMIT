.. _gap-validation-contract:

Curved-gap validation contract
==============================

.. note::

   Archived record of the dipole pilot, kept unchanged below this note. The
   pilot is parked, not accepted (see :doc:`inductive_gap_status`). The
   current model is :doc:`inductive_gap_model`.

This page specifies the retained equations and finite acceptance criteria
for the **dipole/MAGE pilot toward a supported curved inductive workflow**.
It is not a claim of completed validation. Pilot status reviewed on 2026-10-12:
**the ordinary curved Alfvén-loaded Simulation remains disabled**.

The separate :doc:`igrf_validation` page records the active direct-source
IGRF benchmark, its current trajectory and remaining checks. The dated
histories, numerical thresholds and measurements below belong to this
dipole pilot: neither its passes nor its acceptance thresholds transfer
automatically to the IGRF trial, or vice versa.

Dipole pilot formulation and recorded status
--------------------------------------------

The experimental finite-dimensional system is closed: its magnetic
state, prescribed incoming drive, sheet law and upper impedance determine
its evolution. This does not prove existence of a compatible ideal
electric field across every interface of the continuous problem.
No extra magnetospheric state or gap density is required to solve the
selected reduction. Its physical timescale regime remains an additional
qualification, not something numerical convergence can establish.

The current target is ``mage_panel_green_P256_history_2026-10-11.npz``:
one native m=6 sector, both real phases, two total load solutions and
all thirty rate samples, including both sides of input knots. It uses
1104 evolving coordinates: current degree 32, lower closed/cap potential
degrees 128/64 and upper degree 192 with two quadratic cusp coordinates.
Field-evaluation cutoffs up to 5120 are not additional evolved states.
Both loads start from their own equilibrium.

.. _gap-pilot-finish-line:

Fixed finish line for this pilot
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The checklist below answers one bounded question: **is the selected m=6
dipole experiment a numerically consistent realization of the retained
equations at the declared accuracy?** It does not enable the ordinary
curved Simulation or qualify other native sectors and loads. Those retain
the separate G1--G6 release requirements below.

Freeze the two loads, eleven input knots, thirty rate samples, both real
phases, equilibrium initialization, input fit and holding convention stated
on this page. Check the total reference, total response and their difference.
Use the existing :ref:`fixed measurements <gap-fixed-measurements>` and
frozen dimensional scales, not newly selected probes or denominators.
All final equation and energy checks must use the **same identified
candidate history**. A geometric operator may be reused on its state/rate;
an older trajectory's residual or pass may not.

The existing :ref:`accuracy contract <gap-accuracy-target>` supplies the
unchanged stopping thresholds:

* Equation residual plus estimated diagnostic uncertainty: at most
  **0.1%** of the frozen physical scale; uncertainty alone: at most
  **0.01%**. Combine the independent controls, rather than passing them
  one at a time. Each control needs three levels and both final increments.
* Resolved-observable stability target: **1%**. Each of the last two
  refinement increments, including observer uncertainty, must be at most
  **0.25%**; the candidate-to-combined-finer comparison must be at most
  **0.5%**. These are empirical convergence criteria, not a proven bound
  on error relative to an unknown exact solution.

.. list-table:: Pilot completion checklist, reviewed 2026-10-12
   :header-rows: 1
   :widths: 6 19 42 33

   * - Item
     - Requirement
     - Done when
     - Current evidence / remaining work
   * - P1
     - Equations, conventions and independent benchmarks
     - The retained equations below, full magnetic/rate reconstruction,
       signs, units, component order and affine drive agree with the
       named independent G1 benchmarks at their existing tolerances.
       No equation is silently replaced by a projection or fitted correction.
     - **Covered for the named finite benchmarks.** Preserve these tests;
       no general reconstruction theorem is being claimed.
   * - P2
     - Boundary and volume equations away from interfaces
     - Both boundary normal-Faraday laws, all three connection families
       and the volume equations pass at the fixed probes and weak tests.
       Complete the combined source, surface, image, potential, ribbon
       and derivative uncertainty controls on this candidate. Check the
       two physical sides independently, not just an assembly identity.
     - **Partial; the named endpoint controls now pass.** All 720 lower
       finite-area checks and 1440 volume derivative-control comparisons
       pass. Refining the northern current ribbons resolves the seven
       uncertainty failures: all 360 northern measurements pass, with
       maximum combined uncertainty 0.00727%, below 0.01%. The southern
       and closed-family checks passed the earlier three-control budget.
       The same candidate's 540 whole-sphere band checks now also pass
       with three-level quadrature and sheet-current source uncertainty,
       using original-pilot scales.
       Source/image and interface qualifications remain; see
       :ref:`gap-p256-refined-endpoints` and
       :ref:`gap-p256-whole-sphere`.
   * - P3
     - Separator, footprints and grazing boundary
     - The declared weak interface tests, one-sided traces and all three
       connection limits agree within their fixed budgets. Include the
       southern closed-endpoint defect and the total driven ideal field
       at grazing. An analytically persistent unmatched interface source
       fails, even if its global average is small. Use the distributional
       requirements below, not bounded-field assumptions at singular sheets.
     - **Partial.** Independent one-sided fields confirm the footprint
       jump; it decreases under joint state refinement. The interior
       separator still needs its qualified comparison. All 720 driven
       upper-grazing limit comparisons now pass, including the imposed
       drive and the two one-sided normal fields; see
       :ref:`gap-p256-grazing-limit`.
   * - P4
     - Independent magnetic energy and work
     - The rate of the independently integrated gap-plus-lower magnetic
       energy agrees with the separate sheet, upper-load and drive powers
       within the equation budgets. Qualify source/field tails and
       potential/current orthogonality rather than assuming them. The
       evolution matrix's own energy identity is not the independent test.
     - **Partial.** All 90 checks pass six finite-field controls, with a
       maximum residual plus uncertainty of 2.43e-8%. The independent
       source-layer calculation has produced three complete angular rules;
       its full uncertainty and work comparison remain outstanding.
   * - P5
     - Convergence of the solution, not just its evaluator
     - Re-solve the current, closed-potential, cap-potential and upper
       coordinate refinements separately, then a combined finer space.
       Every declared Br/K/E observer meets the 0.25% increment and 0.5%
       combined-comparison budgets. Fix observer geometry and input
       throughout; qualify the final candidate's equations separately.
     - **Passed for this candidate.** Current,
       closed and cap refinements pass all five fields. The failed
       coarse upper ladder is retained; new 192/256/384 P256 histories
       pass, with worst Br increment plus uncertainty 0.001184%.
       The degree-192 candidate is unchanged. Joint 672/888/1104
       checks also pass. The combined 1384-coordinate refinement passes
       all 160200 Br/K/E comparisons, with worst change plus uncertainty
       0.089363% against 0.5%. See :ref:`gap-p256-upper-audit` and
       :ref:`gap-p256-combined-refinement`.
   * - P6
     - Time convention, continuity and experimental restart
     - Retain every knot and midpoint and the declared left/right rates.
       Verify continuous magnetic state and K across held-input updates;
       E and rates may jump. Restart this experimental solution at an
       input knot and an interior time: persisted arrays agree exactly,
       and subsequent observables meet the existing 0.1% restart budget.
     - **Passed for this candidate.** Five P256 restarts preserve saved
       arrays exactly; peak energy-norm state/rate error fractions are
       9.57e-16 / 9.02e-13. Independent negative controls detect a wrong
       knot-side rate and a magnetic-state jump. All 491280 physical
       Br/K/E replay comparisons pass, including observer uncertainty;
       the worst fraction is 1.30e-11 against 0.001. See
       :ref:`gap-p256-restart` and :ref:`gap-p256-restart-fields`.
   * - P7
     - Reproducible acceptance record
     - One final checklist links signed measurements, fixed scales,
       candidate/comparison hashes, commands, source and uncommitted
       patch, dependencies and input provenance. Inputs and checkpoints
       have durable retrieval or regeneration instructions. Preserve
       failures. No missing control is represented as zero uncertainty.
     - **Partial.** Reports and source archives exist; consolidate their
       complete same-candidate chain into the final reproducibility record.

**Stopping rule:** once P1--P7 pass, report this named pilot as numerically
validated at the stated measurements and empirical accuracy targets, and
stop refining it. Close a passing item; reopen it only if a relevant
input, equation, implementation or candidate changes, or a concrete
contradiction is found. A smaller residual by itself is not new required
work. If a qualified discrepancy persists above budget, report the
candidate as failed and identify which equation or approximation is at
issue; do not relax the threshold or describe it indefinitely as pending.

This checklist bounds the remaining work; it is not a promise to prove
arbitrary continuous solutions. Other longitude sectors, additional loads,
native-input fidelity, IGRF evolution and the ordinary researcher workflow
belong to the broader release/application work. The slow-evolution physical
regime, full Maxwell electrodynamics and a general continuum reconstruction
theorem are **not** prerequisites for this narrowly labelled numerical
acceptance. None of those exclusions removes a retained equation or an
interface check from this pilot. The ordinary curved Simulation stays
disabled until the separate release requirements are met.

No threshold, physical equation, load, input fit or clock has been changed
to make this checklist. The :download:`same-history review
<../validation/mage_panel_green_validation_2026-10-11.json>` records the
signed physical terms, source hashes, completed controls and missing
qualifications. See :ref:`gap-improved-history-validation`.

**The footprint discontinuity is small but real.** Independent
one-sided fields approach the analytic jump; it is not removed by the
small off-interface Faraday residual. Joint Galerkin re-solves with
672, 888 and 1104 coordinates give worst jumps of 4.41e-11, 1.19e-11
and 3.76e-12 V/m. This supports a spatial-discretization explanation,
not a proof of zero limiting jump or of the entire separating
surface's compatibility. The southern limit also requires the
closed-line endpoint defect, not just its local footprint jump.
All five finite-area Br/K/E observables on these new re-solves pass
both successive-increment budgets, with observer uncertainty included.
The worst is 0.228898%, against the unchanged 0.25% allowance.
No older history's pass is transferred. The separately combined
1384-coordinate comparison now also passes, and reduces the worst
footprint jump to 1.83e-12 V/m. This is not complete interface acceptance.

**Why the current trajectory differs from earlier candidates.**
Panel-accumulated radial Green integrals improved the magnetic-energy
assembly without changing the current source or physical trial space.
The re-solved 64/128/256-panel histories reduce the worst northern
meridional residual from 0.248333% to 0.0257460% to 0.00732383%.
See :ref:`gap-panel-green-assembly`. A separate diagnostic error was
also corrected: the old near-footprint surface-curl stencil crossed
the interface. Local stencils now remain within their region.
This does not alter ribbon integration or prove interface continuity.

The chronological successes, failures, manufactured tests and source
archives are retained in :doc:`gap_validation_history`; the formulation
record is :doc:`boundary_response`. They support this work but do not
combine automatically into acceptance of a different trajectory.

The checklist separates the current pilot's remaining numerical work
from the other native loads/sectors and ordinary researcher workflow.
The G1--G6 release contract below remains in force. Neither pilot nor
release acceptance establishes the unquantified physical slow-evolution
regime or a continuum reconstruction theorem.

Scope of the first acceptance
-----------------------------

Validate the selected fixed, axis-aligned dipole, linearized, inertia-free
gap with a potential lower region and the local, memoryless full tangential
upper impedance. Both normal magnetic traces evolve. Closed segments join
the two ionospheres; segments reaching the upper sphere terminate at its
load. The prescribed incoming datum is the single MAGE E--B combination,
not that combination plus an independently clamped outer normal field.
Retain the full magnetic rate in ribbon induction and the drive contribution
to the ideal normal electric field.

This is consistency of the retained **magnetoquasistatic** equations:
displacement current is neglected, Faraday induction is not. It is not
validation of full Maxwell electrodynamics. At an abrupt load change,
E may have a finite temporal step while b and the finite-space sheet
current K remain continuous. A spatial tangential E jump at a footprint
is a different issue, tested through distributional Faraday below.

The initial native claim is deliberately limited to the recorded input fit,
spatial scales, loads and time interval below. It does **not** cover arbitrary
IGRF evolution, exact reproduction of the native MAGE volume, a transparent
exterior, the width or point value of a singular sheet, or all admissible
singular weak solutions. Tests of IGRF mapping remain useful independent
checks, not a substitute for a closed IGRF evolution benchmark.

No gap density is needed for this numerical acceptance. Interpreting a run
as a physical prediction additionally requires a stated slow-evolution
regime, or exclusion of the unresolved propagation transient. Without a gap
travel-time estimate that physical qualification stays **unquantified**;
neither boundary density nor a converged numerical timestep supplies it.

Consistency chain and physical approximations
----------------------------------------------

The selected model uses a **fixed, potential** background B0 in the gap.
MAGE supplies an incoming boundary history, not a time-dependent
replacement for B0.
In the smooth parts of the gap the equations to be checked together are

.. math::

   \nabla\cdot b=0,\qquad \nabla\times b=\mu_0\alpha B_0,
   \qquad B_0\cdot\nabla\alpha=0,
   \qquad E\cdot B_0=0,\qquad \dot b=-\nabla\times E.

Because B0 is stationary, the same current mapping acts on alpha and
its time derivative. The magnetic reconstruction includes the full
current-generated field and the harmonic fields required by both
normal traces. The same reconstruction acts on the state and its rate;
neither the potential contribution nor the poloidal part of the
current-generated field may be omitted from ribbon induction.
If the background carried current j0, linearized force balance would
also contain :math:`j_0\times b`; the present aligned-current equation
would not be its general linearization. That is outside this dipole
pilot, not a term silently discarded for an arbitrary background.

At the sheet and upper boundary, respectively,

.. math::

   K={\widehat r\times(b^+-b^-)\over\mu_0},\qquad
   E_I=R_\perp K+E_{\rm wind},\qquad
   g=-{n\times b\over\mu_0},\qquad E_{M,t}=Zg+d.

Here K is a tangential sheet current embedded in three dimensions;
``E_I`` retains all three components. The field below the sheet is
potential and regular, under the no-ground-induction assumption.
The prescribed datum is :math:`d=E_{\rm ref,t}-Zg_{\rm ref}`.
The two total gap solutions compared in the pilot share d; the
``reference`` gap solution is **not** a reproduction of MAGE's volume.
Do not superpose a second copy of its incoming drive or independently
clamp the upper normal field to the native data.

For :math:`c=\widehat B_0\cdot n\ne0`, total-field ideality requires

.. math::

   E_{M,n}=-{t\cdot(Zg+d)\over c},\qquad
   t=\widehat B_0-cn.

Keeping only the homogeneous Zg contribution would omit a real forcing
term. A bounded ideal extension at grazing additionally requires
:math:`t\cdot d=O(c)` for bounded g; satisfying an equation at c=0
alone does not establish that limit or determine the normal E there.
The prepared pilot drive imposes a grazing constraint, which changes
the input fit and must stay in its provenance.

The physical work identity is

.. math::

   {d\over dt}{1\over2\mu_0}\int_{\rm gap+below}|b|^2\,dV
     =-\int_I K\cdot(R_\perp K+E_{\rm wind})\,dS
      -\int_M g\cdot(Zg+d)\,dS.

It uses both ideality and aligned **test** currents to eliminate volume
work. Hall contributes no self-dissipation. Nonaligned approximate test
currents instead leave the explicit volume term described in
:doc:`equation_verification`; it cannot be discarded by calling an
assembly passive. The selected boundary stores no exterior energy.
Adding an exterior inductance without specifying and matching a
continuation would change the model, not close a numerical residual.

The main assumptions and their limits are:

* Thin sheet, effectively infinite parallel conductivity, and fixed
  B0 through the dynamo-layer height integral are inherited reductions.
  The finite forward resistance is valid at the dip equator, but its
  horizontal inverse really is singular there. A forward formulation
  avoids an invalid inverse; it does not prove uniqueness or remove
  the need to check the limiting field. No small Br floor is justified.
* Retaining inductive ribbon flux and evolving FAC is a physical
  extension of the original mapping approximation, not merely a code
  refactor. Compare the retained loop flux in equation (27) with the
  approximation leading to (29) in
  `Laundal et al. (2025) <https://angeo.copernicus.org/articles/43/803/2025/>`_.
* The local upper impedance replaces the exterior by an independently
  terminated load at the existing sphere. Its uniform cold-plasma,
  zero-tangential-wavenumber derivation does not make it transparent
  for general curved or static fields. Joining its two crossings
  through a remote dipole segment would be a different model.
* Inertia-free, fixed-background linearization does not describe
  propagation transients or establish :math:`|b|\ll|B_0|` everywhere.
  Idealized logarithmic footprint singularities preclude a uniform
  pointwise small-perturbation claim arbitrarily close to the sheet.
  Resolved fields and finite-area observables need their own check.
* The native pilot uses a fitted ReMIX potential, a reconstructed
  tangential perturbation field, frozen density/Boris load coefficients,
  and no mean-flow correction. It is not the native constrained-transport
  electric field or the complete MAGE characteristic boundary. The
  13.816% zero-extended potential-area fraction, finite input band and
  grazing constraint are input approximations, not solver convergence.

There is a precise remaining logical gap: ideal ribbon transport and a
solenoidal magnetic rate imply, on a regular field-line chart,

.. math::

   \dot b+\nabla\times E=\lambda B_0,\qquad B_0\cdot\nabla\lambda=0.

The two ribbon equations remove the components transverse to B0.
Taking the divergence of the remaining defect, with both B0 and
b-dot solenoidal, makes lambda constant along each connected segment.
At a regular seed boundary its value is
:math:`\lambda=(\dot b_n+\operatorname{curl}_S E_t)/(B_0\cdot n)`.
Thus the ribbon construction transports a seed defect; it cannot
repair it.

The lower normal-Faraday equation removes lambda only where its seed
trace is satisfied and B0 crosses that boundary. The other endpoint law
must also hold. Grazing sets, singular interfaces and a discontinuous
startup require their separate weak/jump checks. This is why neither
accurate ribbon integration nor an exact matrix work balance alone
completes the model's consistency argument. The gates below retain
these requirements; no omitted equation is replaced by a fitted
correction, startup ramp, artificial sheet width or regularization.

.. _gap-accuracy-target:

Accuracy target and stopping rule
---------------------------------

The initial engineering target is **1% stability of the declared resolved
observables**, with **0.1% scaled equation residuals**. These are selected
numerical acceptance targets, not new physical constants, solver tolerances
or a theorem bounding solution error by residual. They are fixed before the
remaining acceptance runs. A different scientific accuracy requirement
needs a new, explicitly named contract, not a silently relaxed threshold.

For each case, hemisphere, observable and reported Fourier band, save a
nonzero dimensional scale S from the peak-in-time RMS of that observable
in the frozen pilot total history. For an equation residual use the larger
scale of its two physical sides, evaluated separately, not their cancelling
difference. The reference and response each retain their own scales. Use
the larger of those two for their correction: acceptance then describes
an absolute error relative to the total fields, **not** 1% relative accuracy
of an arbitrarily small correction. Publish that detection limit.

For a zero or symmetry-forbidden observable, declare a nonzero absolute
budget from the manufactured amplitude or the corresponding total-field
scale before refinement. Never divide by zero, insert a machine-epsilon
denominator, or treat an unmeasured quantity as passing. Save the actual
scales and units alongside the results; do not renormalize each resolution
or each instant. The existing final-time reports are evidence for choosing
and testing this procedure, not retrospectively preregistered acceptance.

For observable budget B = 0.01 S and residual budget D = 0.001 S:

* Refine one approximation at a time with physical inputs and measurements
  fixed. Use at least three levels; the last two increments must each
  change every declared observable by at most B/4. A separately combined
  finer run must differ from the proposed release run by at most B/2.
* Every independent equation check must satisfy
  :math:`\|r\| + u \leq D`. For each independently refined diagnostic
  quadrature or field representation, take the larger of its last two
  increment norms; u is their sum. Require :math:`u\leq D/10`, retaining
  the signed terms and their units. Two final refinement increments are required for each
  diagnostic; cancellation at just one integration rule is not enough.
* These increments estimate numerical uncertainty; they are not rigorous
  infinite-tail bounds. Confirm the rules with analytic or manufactured
  cases and a different evaluation method where available. Record both
  an RMS/norm and the worst declared probe or test, so an average does not
  conceal a local failure. Do not mix components or hemispheres with
  different scales in one normalization.
* Test the total reference, total response and their difference separately.
  A good correction cannot waive a failed total solution. A small correction
  below its stated error budget is unresolved, not relatively accurate.

Thus 30% uncertainty in a residual already many orders below D is not a
reason to keep refining it. Conversely, a tiny energy or algebraic residual
does not pass a missing spatial-equation check. Once a gate passes with the
required independent checks, stop refining that gate and address the next.

Keep diagnostic uncertainty separate from a changed solution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The word ``refinement`` covers different experiments. State what is
held fixed before interpreting a difference:

* **Fixed-history diagnostics:** hold states, rates, input and loads
  fixed, then refine the evaluator, derivatives or quadrature. The
  separate physical-side increments estimate diagnostic uncertainty
  u and must meet the unchanged D/10 allowance. The endpoint and
  volume acceptance tools require the same saved history and label
  their output ``fixed_history_diagnostic``.
* **Re-solved assembly or state refinement:** change the energy/work
  matrices or state space, then solve again. Changes in a fixed
  observer now measure solution sensitivity. They are not estimates
  of diagnostic uncertainty on either individual trajectory. Test
  the declared observables against their existing B/4 and B/2
  criteria, and independently qualify equation diagnostics on the
  final trajectory. Neither check substitutes for the other.
* **Mixed refinement:** changing both a trajectory and its evaluator
  confounds the two. Freeze each in turn or report the result as mixed;
  do not call it a qualified fixed-history uncertainty estimate.

In particular, the 2026-10-08 cubic/quintic footprint comparisons
change H and re-solve the histories, while evaluating their analytic
interface terms with the same linear observer. Their physical-side
increments (including 0.080285% for the last quintic step) are therefore
**assembly/solution changes**, not uncertainty in that observer.
The earlier reports' stricter combined checks remain recorded as
failed; their numbers, scales and 0.01% comparison have not changed.
This clarification does not turn them into passing observable studies:
those interface sides are not the declared finite-area observables,
and all final-history diagnostic checks still need qualification.
The 0.030223% endpoint uncertainty is genuinely a fixed-history
diagnostic estimate and still fails its 0.01% allowance.

The explicit :download:`comparison audit
<../validation/gap_error_classification_2026-10-08.json>` records these
distinctions without rewriting or removing the previous failed reports.

.. _gap-fixed-measurements:

Fixed measurements
------------------

Record magnetic field, sheet current K and tangential E as finite-area
averages, plus magnetic energy and the separate Pedersen, Hall, upper-load
and forcing work. Do not use squared volume-current norms where the allowed
grazing singularity makes them divergent. Integrated current and finite
magnetic energy remain meaningful there.

The native spatial measurement set is:

* The existing 2- and 5-degree latitude half-width C2 footprint tests in
  both hemispheres, retaining both real longitude phases. At a=6500 km
  these half-widths are about 227 and 567 km. They are diagnostic scales,
  not smoothing inserted into the equations and not an isotropic spatial
  resolution claim.
* The same compact latitude kernels centred at colatitudes 2, 4, ..., 178
  degrees wherever their support remains on the sphere, plus the equator
  and both footprints explicitly. Resolve longitude phases m=0 through 12,
  including modes outside the native input band. Keep each hemisphere,
  width, field component and phase visible in the report.
* Independent whole-sphere weak normal-Faraday tests through degree 3072,
  grouped into low, middle and high bands (1--384, 385--1536, 1537--3072),
  and a separate monopole check. Tests must not merely be the evolution's
  own Galerkin equations. The finite band is stated, not a claim about
  every untested harmonic.
* The archived off-interface surface and volume probes, including their
  near-footprint additions, plus fixed probes in both caps, both polarities
  and closed lines through their apex. Store their coordinates before the
  acceptance refinements. Never move a failing probe with resolution.
  Singular interfaces themselves use the weak tests and jump checks below.

Compare every input knot and interval midpoint, not only the final time.
Under held input, magnetic state is continuous while rates can jump. Record
the left and right rates at interior knots and the last interval's left
rate at the final endpoint; do not compare different holding conventions.
For a smooth manufactured driver also halve the input sampling interval
against its known continuous solution. For native data, cadence coarsening
is a sensitivity check only: missing faster native samples cannot be
manufactured by numerical interpolation.

Acceptance gates and present evidence
-------------------------------------

``Covered`` means the named finite tests exist and pass, not a universal
proof. ``Partial`` means relevant evidence exists but the gate has not
passed in full. ``Failed`` identifies a measured failure on the stated
candidate. ``Pending`` means required evidence or integration is missing.
None of these labels silently enables a workflow.

.. list-table:: Release checklist
   :header-rows: 1
   :widths: 8 23 15 54

   * - Gate
     - Required result
     - Status
     - Evidence and remaining condition
   * - G1
     - Independent equations and signs
     - Covered for the named benchmarks
     - Symbolic identities, radial boundary replay, manufactured
       nonaxisymmetric Faraday/Ampere, passive impedance, potential-test
       identities, and discontinuous-interface negative controls pass.
       Their existing stricter tolerances remain unchanged. These are
       independent finite benchmarks, not a continuum reconstruction theorem.
   * - G2
     - Resolved magnetic and electric histories
     - Partial
     - The improved P256 trajectory now has joint 672/888/1104-state
       Galerkin re-solves, with an exactly reproduced full-space state.
       Its electric footprint jump decreases at both refinement steps.
       All five finite-area fields pass both nested increments with
       observer uncertainty included. Separate current, closed and
       cap refinements pass. Updated 192/256/384 upper histories also
       pass all five fields, retaining the current degree-192 candidate;
       see :ref:`gap-p256-upper-audit`. This is a new re-solve under P256,
       not a transferred earlier pass. The separately combined finer
       parent passes all 160200 declared Br/K/E comparisons; the broader
       load/sector checks remain.
   * - G3
     - Surface, volume and interface equations
     - Partial
     - On P256, all 720 lower finite-area Faraday checks and all 1440
       volume derivative-control checks pass. Both cap families and the
       closed connection have small finite-offset endpoint residuals.
       Three-level current-ribbon/source and potential controls pass
       at the northern probes after diagnostic refinement; the seven
       earlier uncertainty failures are resolved. Southern and closed
       probes passed the earlier budget. The remaining volume,
       boundary and interface controls must be combined on this same
       history. One-sided sheet fields confirm a nonzero
       analytic footprint jump, decreasing under joint state refinement.
       The separator limit and southern endpoint contribution are not
       yet qualified. The driven grazing-circle limit passes all 720
       comparisons. Earlier eight-control volume
       budgets are reference evidence, not a current pass.
       Ribbon transport, endpoint matching, interface compatibility
       and energy balance cannot replace one another.
   * - G4
     - Passive energy and driving work
     - Partial
     - The P256 finite-field energy/work audit passes six three-level
       controls at all 90 sample/total/correction checks. The direct
       source-layer energy calculation on P256 is running and saves
       full geometric matrices for reuse. Its completed predecessor
       concerns a different trajectory. Green/source/projection
       controls, direct-field tails and potential/current orthogonality
       remain separate. Independent Gram and potential-energy benchmarks
       test the formulas; a matrix balance alone is insufficient.
   * - G5
     - Native coverage beyond the pilot
     - Partial
     - The current enriched candidate covers one m=6 sector, eleven
       input knots and both totals/rate sides. Earlier longitude-varying
       load and sheet-drive replays in :ref:`gap-native-load-extensions`
       establish assembly/clock tests, not coverage of this candidate.
       Re-solve and qualify the other native sectors and both additional
       loads with the same observer/equation budgets. Tiny algebraic replay
       residuals do not pass those checks.
       Numerical consistency does not establish fidelity of the native
       input fit, frame, coverage or ideal boundary trace.
   * - G6
     - Researcher workflow and reproducibility
     - Partial, experimental checkpoint only
     - Prepare/evolve/inspect/save/restart must preserve both normal traces
       and connected-current coordinates. Earlier midpoint and input-knot
       restart checks in :ref:`gap-unified-reconstruction` do not qualify
       the new enriched workflow. The P256 system/history export is
       bitwise faithful. Five earlier enriched midpoint/input-knot
       restarts preserve state and subsequent rate sides; see
       :ref:`gap-lifted-restart`. These five checks now also pass on
       P256, including exact persistence of its energy factor,
       generators, forcing and checkpoint states; see
       :ref:`gap-p256-restart`. All 491280 physical-observer restart
       comparisons now also pass; see :ref:`gap-p256-restart-fields`.
       This is experimental replay, not the
       ordinary curved Simulation workflow, which remains disabled. Archive the input, source,
       checkpoint and diagnostic chain durably. Temporary paths and
       unrecorded patches are not a reproducible release artifact.

Next work in dependency order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These are specific missing checks, not an instruction to keep increasing
every resolution indefinitely:

1. Finish the **common** boundary/volume reconstruction budget and
   separating-interface tests on the enriched history. A small seed
   defect, endpoint mismatch and footprint jump are distinct requirements.
   Recompute the remaining controls on P256; the earlier eight-control
   volume budget is a tested recipe, not a transferred pass.
   Check all three connections
   as they approach the separator: north cap, south cap and closed line.
   A southern conjugate-endpoint mismatch contributes to the interior
   jump even when both ionospheric footprint jumps are small.
   Keep already qualified controls fixed instead of refining all orders
   indefinitely. Earlier histories' results remain reference evidence,
   not passes for this history.
2. **Completed:** the separately combined finer parent and independent
   current, closed, cap and upper comparisons now pass P5. Preserve the
   earlier coarse failures alongside those results. Do not reopen these
   comparisons without a relevant change or a concrete contradiction;
   they do not substitute for the candidate's remaining equation checks.
3. Audit the two additional native loads, including the sheet drive
   explicitly in E, work and rate-side reconstruction. Refine longitude
   state order with the original input fit fixed. The analytic longitude
   work integral removes an integration error, not a state truncation.
4. Only after those numerical gates pass, enable the ordinary workflow,
   verify its save/restart and backend contracts, and archive the complete
   reproducibility chain outside temporary storage. The physical
   slow-evolution qualification remains separate and explicit.

G3 includes the distributional equations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fixed separating interface with finite one-sided electric traces,
the coefficient :math:`n_\Sigma\times[E]` of the surface delta in curl E
must vanish in the limiting equations when b-dot has no corresponding
delta. Check the computed one-sided coefficient separately from integrated
weak balance. A permitted magnetic current sheet does not waive spatial
tangential electric continuity. For singular electric traces use the
weak identity and its analytic singular terms, not an assumed finite
point limit.

Nonzero discretization errors are judged against the fixed budgets, but
an analytically persistent unmatched interface source fails the model's
equations regardless of a small global average. Retain the discontinuous
negative control: zero off-interface curl must not falsely pass G3.
Test ribbon endpoint mismatch and the inherited seed Faraday defect
separately; successful ribbon transport alone cannot pass volume Faraday.

For this dipole separator, :math:`r=R\sin^2\theta`, ideality sets the
electric component along its meridional tangent B0 to zero. Its remaining
tangential trace is E_phi. If the magnetic rate's poloidal trace is
continuous across the separator, define J_N and J_S as the two sheet
E_phi jumps in increasing theta, and D_S as the limiting closed-line
mapped E_phi minus the southern sheet law. Covariant ribbon transport gives

.. math::

   [E_\phi]_N(r)=\left({a\over r}\right)^{3/2}J_N,
   \qquad
   [E_\phi]_S(r)=\left({a\over r}\right)^{3/2}(J_S-D_S).

The factor is the ratio of cylindrical radii along the separator.
The second expression contains D_S because closed lines use the northern
seed whereas the south cap uses its southern seed. Omitting it would
incorrectly claim a global interface pass from small sheet jumps alone.
These identities are conditional on the magnetic one-sided traces and
integrable ribbon limits; the grazing circle and singular endpoint
behavior must still be checked. The native ``--separator-offsets`` audit
keeps all three connected-segment families and both real Fourier phases.

The conditional distributional reduction in
:ref:`gap-distributional-transport` also transports line sources in that
seed defect; it does not remove them. Its smooth-chart assumptions are
not a proof of singular reconstruction for the whole energy space.

For the instantaneous load-switch pilot, retain the initial state and
the measured right-hand electric jump. If that state is outside the new
operator's classical domain, do not claim a bounded classical initial
rate. Testing a weak initial layer would instead require independent
time-integrated Faraday balance down to the same initial state, resolved
positive-time interface traces and convergence as the first time window
shrinks. This distinction follows from the equation's regularity, not a
relaxed error threshold. Direct state continuity and a finite set of
integrated lower-surface tests are now available in
:ref:`gap-integrated-startup`, using t times the frozen rate budget.
That finite lower-surface subset meets both the residual and diagnostic
uncertainty allowances after the additional normal-field refinement.
The complete weak-startup verification remains incomplete; neither a
load ramp nor an adjusted initial state would validate the unchanged
step experiment.

This is a finite-scale numerical acceptance, not the missing theorem that
every magnetic weak solution admits the required singular ideal electric
reconstruction. That general theorem remains an explicitly unproved claim,
not an indefinitely moving prerequisite for a narrowly labelled numerical
workflow. Independent distributional tests for the accepted cases are
nevertheless mandatory.

Finite native extension for G5
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The existing three-knot m<=3 replay remains a small pilot. The current
native candidate uses eleven consecutive snapshots starting at step 1098, native
timestamps, and one frozen degree-20, order-6 input fit. If these snapshots
are unavailable, report G5 pending rather than silently substitute another
window. This tests a longer interval and more longitude structure, not
convergence to unfiltered native data.

G5 requires the following three load comparisons, always checking both
totals. The current candidate covers the first; the other two remain
pending:

1. The original zero-wind reference (Pedersen/Hall 5/3 S) and the
   6.25/2.25 S response multiplied by :math:`1+0.4\cos\theta`.
2. The same response multiplied instead by
   :math:`1+0.4\cos\theta+0.2\sin\theta\cos\phi`, exercising coupling
   between longitude modes. Refine state longitude order independently
   with the input fit fixed; refine diagnostic longitude quadrature too.
3. Case 2 with an explicitly synthetic smooth sheet drive
   :math:`E_f=A(t)\sin\theta\,\widehat\phi`, where
   :math:`A(t)=10^{-3}\sin^2(\pi(t-t_0)/(t_1-t_0))` V/m.
   This tests nonzero distributed forcing, not native wind fidelity.

The current candidate starts each load in its own equilibrium. A separate
instantaneous load-switch experiment must retain its original initial
state and be labelled as a numerical step test; changing its initialization
would change that experiment. Report its early transients without claiming
that the inertia-free physical approximation resolves them.
Keep the incoming data identical between the reference and
each response. Fix the native voltage fit, grazing constraint, zero-extension
coverage, boundary B reconstruction and density-to-load convention in the
manifest. Report their discrepancies independently of the solver residual;
do not retune them while refining the numerical solution.

For this first acceptance, zero-order-held **prepared** driving is the
numerical contract. Coarsening those native samples need not pass a 1%
invariance test: it changes the specified input problem. No fidelity to
unobserved between-sample driving is claimed. Smooth-driver sampling
convergence belongs to the independent manufactured replay instead.

Workflow and evidence required for G6
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Save/reload must preserve input ownership, units, frame, all state
coordinates, geometry, continuation, load and holding convention. Restart
at both an input knot and an interior output time and compare with an
uninterrupted run using the same prepared history. Require differences
below one tenth of the observable budget; for identical persisted arrays,
require exact equality. Check NumPy and JAX, matrix-free and materialized
applications where supported, with the same mathematical state. Explicit
CPU quadrature remains a CPU boundary, not a second model.

The durable record must contain versioned drivers, exact commands, source
revisions **and the uncommitted patch when relevant**, dependencies, native
step/time/frame metadata, hashes of input files and tables, frozen scales,
probe coordinates, all signed diagnostics and the pass/fail checklist.
Large native inputs/checkpoints may live outside Git, but must have a stable
archive location and retrieval/generation instructions. A path under
``/private/tmp`` is insufficient. A failed check stays in the record.

Reading the implementation and its diagnostics
-----------------------------------------------

Keep three operations distinct when reading the experimental code:

* **Solve:** ``check_mage_reconstruction.py`` assembles magnetic energy
  and boundary work, then evolves the state. ``check_mage_resolution.py``
  performs declared re-solves. ``check_mage_subspaces.py`` independently
  restricts current, cap and upper spaces using the physical energy/work
  forms, not a principal submatrix of the generator. Changing the state space or physical
  forms requires this step; an evaluation override does not perform it.
* **Reconstruct:** ``check_mage_gap_history.py`` reads that fixed history.
  Its ``sheet`` and ``upper`` functions state the two physical electric
  laws; ``magnetic_rate`` evaluates the full potential and current rate.
  Ribbon transport consumes that same rate and the sheet electric field.
* **Test:** independently differentiate the reconstructed volume fields,
  compare the other endpoint with its own law, and integrate magnetic
  flux and boundary-law circulation. ``check_mage_convergence.py``
  compares signed physical measurements using fixed per-probe scales.
  It does not alter fields, refit the input, or solve a corrected model.

The reusable ribbon geometry and linear induction maps are in
``pynamit.simulation.electrodynamics.field_line_induction``. The independent
CPU derivative and quadrature diagnostics are in the experimental
``scripts/tools`` modules; their finite differences are **not** spatial
operators used in the evolution. NumPy/JAX operator tests remain separate
from this explicit SciPy/NumPy validation boundary.

Preparation and reuse
~~~~~~~~~~~~~~~~~~~~~

Magnetic source integration and electric ribbon mapping have different
roles. The former reconstructs B from the magnetic state; the latter
integrates its rate to obtain the inductive endpoint difference in E.
Radial/SH source integration is still supported. Direct flux-sheet
integration is an independently refinable reconstruction, not a
requirement to replace radial integration throughout the simulator.

For fixed background field, radii and numerical spaces, prepare magnetic
evaluation, energy and ribbon maps once. Conductance changes affect the
ionospheric resistance and assembled boundary work, not these magnetic
integrals. Upper impedance changes affect its load work. Changing the
background geometry or numerical representation requires new maps.
The present native histories have fixed loads: evolution uses their
already assembled matrices and held forcing, with no field integration
inside the time-step loop. A time-dependent-conductance experiment would
need to update that load-dependent evolution; the fixed-matrix helper
does not do so implicitly.

For a fixed ribbon, the existing LinearMap composition is sufficient.
Here ``magnetic_field(points, radii)`` denotes the selected **full-state**
magnetic evaluator, returning spherical (r, theta, phi) B, including both
potential and current contributions::

   points = SphericalGrid(theta=ribbon["theta"].ravel(),
                          phi=ribbon["phi"].ravel())
   G = magnetic_field(points, ribbon["r"].ravel())
   transport, induction = ribbon_electric_field_operators(ribbon)
   L = induction @ G
   L.to_array()  # Retain the compact state-rate -> endpoint-E map.

   # Repeated states/rates use the same integral, including batch axes.
   E_end = transport(E_start) + L(state_rate)

Materialize the composed map when repeated use warrants it; do not
materialize the much larger bare quadrature matrix. This introduces no
new evolving state or wrapper class. Independent analytic tests cover
both potential-field and torsional-current flux, reversed directions,
an apex, NumPy/JAX application, adjoints and reuse after materialization.
For a small, one-off set of histories, applying the field to the batched
rates before quadrature can be cheaper than building every state column;
the independent audit retains that option.

The experimental ``prepare_current_layer_field`` also retains a bounded
cache of zero-longitude magnetic maps. It reuses exact (colatitude,
radius, backend) entries across calls, with analytic Fourier rotation
for longitude. The default 256 cached points occupy about 6 MiB for the
pilot's 1,000 current coordinates in float64. This is a bound on retained
map data, not all temporary allocations. Cache ownership is local to
the fixed evaluator. Conductance/state/rate changes reuse it; changes
to geometry, current space or quadrature require a new evaluator.
``cache_size=0`` disables it for a cold comparison. No coordinate rounding,
interpolation, tolerance change, disk cache or shared reference result is
introduced. The current-field cache does not cache the adaptive potential
reference integrals or turn a wiring check into independent validation.

An explicit ``current_indices`` selection limits setup and cached columns
to the requested volume/paired-sheet/grazing coordinates. Both real
Fourier phases required for longitude rotation are retained internally;
grazing modes still include their volume current and both half-sheets.
Without a selection, the full current space is unchanged. The native
m=6 audit now requests its 202 coordinates instead of building all 1312.
The same-quadrature, saved-rate comparison is in
:ref:`gap-current-layer-performance`; this is a computational selection,
not a new harmonic cutoff, projection or physical approximation.

Common reconstruction and independent checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--current-field`` selects the current reconstruction inside the gap;
``--current-boundary`` selects the current trace used by **both** electric
laws. Different evaluators can approximate the same continuum Neumann
field, but their agreement must be measured. With both set to ``layers``,
the same prepared evaluator is reused at the spheres and in the gap.
Agreement of these identical evaluations is a wiring check, not independent
evidence of quadrature accuracy. The diagnostic records that distinction.
To compare a direct volume field with the harmonic/analytic boundary
trace, explicitly select ``--current-boundary harmonic``.

A common reconstruction means one physical Neumann field, not a requirement
to use its volume quadrature at a singular boundary. A separate stable
analytic trace is legitimate only when its agreement with the volume
limit is demonstrated. Conversely, evaluating the same function twice
cannot establish that agreement independently. The reported potential
jump identity and shared-current-evaluator flags expose such construction
checks instead of treating roundoff agreement as convergence.

The full-volume diagnostic saves E, its parallel component, B-dot,
curl(E), curl(B-dot), divergence(B-dot), and the unprojected current-rate
source. ``check_mage_convergence.py --volume`` takes at least three reports
that vary exactly one evaluation control. It retains every point, time,
both totals and their correction. The correction uses the larger total
scale, not its possibly vanishing own amplitude. Uncertainty is estimated
from changes in the physical sides separately, not changes of their
possibly cancelling residual.
The existing 0.1% residual and 0.01% diagnostic-uncertainty budgets are
unchanged. Passing one control is not full acceptance.

To combine controls, give a pilot report followed by repeated
``--volume-refinement`` groups, each with at least three levels. Every
group must end at the same evaluator and the same measured fields.
The comparison freezes all scales from the pilot and sums each control's
larger final two increments, separately for each physical side. It rejects
mixing final configurations or counting a control twice. Unmeasured
controls and the surface/interface gates remain unqualified even if all
the supplied volume refinements pass.

``check_endpoint_acceptance.py`` performs the corresponding normal-Faraday
calculation on the spheres. It excludes ribbon subdivision and integration
order from its control comparison because that test integrates no ribbon.
Those controls are still retained and tested in full-volume comparisons;
different unused defaults cannot serve as evidence of surface convergence.
With ``--equation mapped_electric``, the same comparison instead checks
the full vector difference between ribbon-transported E and the other
endpoint's independently evaluated sheet or upper-boundary law. Its
pilot scales use the larger peak vector norm of those two physical sides
for each ribbon and total state. The correction again uses the larger
total scale. Refinement uncertainties are measured on the two sides
separately before addition; cancelling errors cannot establish accuracy.
Spatial derivative controls are unused by this endpoint mapping test and
cannot qualify it. Passing mapping, normal Faraday, or a volume equation
separately cannot substitute for passing the other conditions.

The independent checks follow the physical chain

.. math::

   b=Mx,\quad \dot b=M\dot x,\qquad
   E_I=\mathcal R K(x),\quad E_M=Zg(x)+d,
   \qquad E_{\rm gap}=T E_I+L\dot b.

Here T transports the ideal electric covector from the sheet and L
integrates the full magnetic-rate ribbon flux. The other endpoint must
still agree with its own boundary law, and the seed normal Faraday
equation must still hold. Differentiating the reconstructed E tests
all three volume Faraday components; comparing only the along-line
ribbon identity would partly recheck its construction. The fixed-history
audit does not replace the separately required state-space re-solves.

Development record
------------------

The chronological studies are kept separately so their original candidates,
controls and partial or failed decisions remain inspectable without
obscuring the current model and acceptance requirements.

.. toctree::
   :maxdepth: 1

   gap_validation_history

Decision to enable the workflow
-------------------------------

Enable only the declared dipole/load/input scope after G1--G6 have recorded
passing evidence and the corresponding automated regressions pass. Missing
evidence is pending, not passing. Failure of a refinement check calls first
for diagnosis of that specific approximation; it does not authorize fitted
damping, discarded modes, a new exterior model or a changed acceptance
scale. A change to the governing equations requires a new physical argument
and renewed validation.

Passing this contract means a reproducible, finite-scale numerically
validated reduced workflow. It does not mean a universal well-posedness
proof, a guaranteed 1% physical prediction, or validation of omitted
magnetospheric dynamics. Further refinement after acceptance should be
driven by a new observable or accuracy requirement, not perfection of an
idealized singular point value.
