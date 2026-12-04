IGRF development history through 2026-11-10
==========================================

This is the preserved development log, not the current entry point.
Statements such as "current" and "latest" below refer to their original
experiments. Use ``README.rst`` and ``docs/source/igrf_validation.rst``
for the active implementation and current acceptance status. Historical
results remain evidence for their own state hashes, not later solves.

This is the direct-source IGRF validation experiment, **not a second
public Simulation API**. It uses fixed-2020 IGRF13 geometry and explicit
NumPy/SciPy CPU calculations. The equations, physical scope and numerical
acceptance limits are in ``docs/source/igrf_validation.rst``.

Current evidence
----------------

The broad refinement on 2026-11-10 uncovered a badly conditioned
sequential spline-coordinate map (condition number 1.77e13), not an
accepted steady state. Its symmetric work failed inside the potential
block. The rejected preparation is labelled in
``closed-p15-potential-broad-20261110.parts/README.rst``.
Exact old-space embedding plus complementary fine B-splines restores
conditioning to 1284 without changing the mesh, physical space or
interface traces. New checkpoints store those spline coefficients.
The fresh assembly is ``closed-p15-potential-broad-stable-20261110``;
conditioning alone is not physical validation. See the validation
page for the current results and scope.

The direct ``local_curl_check.py --steady ... --rule ...`` avoids an
extra electric Hodge reconstruction. On the preceding state it agrees
with the Hodge diagnostic's dual norm within 0.004%, confirming the
bulk-curl localization. The same script retains ``--reports`` for
explicit comparisons with saved Hodge fields. The focused tests now
have 272 passes, including spherical weak Faraday and the broad-mesh
conditioning regression.

The latest coupled study is ``coordinated_steady_check.py``. It crosses
FAC degree 7/11/15 with zero/three/five added potential knots, re-solving
all retained potentials, FACs and sheets. The original P15 ribbon
changes from -18.0512 to +3.04695/+3.06941 mV. This is substantial
improvement, **not convergence**; lower-degree results are nonmonotone.
The last two knots do not split the cell containing that ribbon.
``closed-p15-potential-bisected-20261109`` therefore targets the three
remaining larger cross-field cells, without changing interface traces.
That coupled re-solve reduces the original edge to +0.33658 mV,
but worsens the opposite edge to +2.34199 mV. The whole closed-region
circulating-field norm nevertheless falls by 24%; see
``coupled-potential-hodge-norms-20261109``. Keep both the local and
whole-region evidence, rather than selecting the best probe.
The refinement driver can append knots to an already refined state;
old conditioned scalar and gradient columns remain unchanged.

The second bisection is complete too. Across the same closed paths
at both longitudes, maximum ribbon/loop defects (mV) are:
original 18.0512/8.6399, five knots 3.0694/2.4316, first bisection
2.3420/1.8642, second bisection 1.0895/1.1640. Individual edges and
the whole-region Hodge norm are not monotone. The first bisection's
independent path/source/flux refinement at longitude 4.6 changes
each ribbon by less than 0.332 nV. Closed current balance remains
below 1.16e-11 relative.

``local_curl_check.py`` now locates genuine bulk weak Faraday defects,
using compact C1 test functions, not spatial bins of a nonlocal Hodge
field. For the second-bisection state, 99.254% of this test family's
squared dual norm lies outside the refined band; 72.296% lies in two
ordinary cross-field bands on both legs, with roughly 259--286 km
cell chords at the checked longitude. Observer refinement changes
the combined dual norm by only 0.00493%. This is not a norm of every
possible continuum curl test, nor an interface delta check. It does
identify local test-space coverage beyond the separator band as a
specific target for coordinated potential/FAC refinement.

The current evidence is ``coupled-bisected-twice-{patches,ribbons}-20261109``,
``coupled-bisected-twice-lower-work-k128-20261109``,
``coupled-bisected-twice-hodge-fine-20261109`` and
``coupled-local-curl-confirmed-20261109``. The local diagnostic's
manufactured tests distinguish a nonzero curl-free field from a
known nonzero local curl. Its numerical source is durable here;
temporary exploratory scripts and their recorded results are not
the canonical implementation.

The five-knot direct ribbon is stable below a nanovolt under perimeter
order doubling. Independent Hodge reconstruction locates most of the
remaining defect in surface curl within the retained longitude band,
with 0.00867 mV reconstruction discrepancy on the 3.06940 mV edge.
The complete lower potential/closed-current work audit is stable under
source/inverse refinement; its combined-span dual work norm is 9.61e-7.
Lower physical power and its source-moment identity also agree, but
**these do not validate upper power, magnetic energy or dynamics**.
The summary and resolution table are at the start of
``docs/source/igrf_validation.rst``. Reports are
``coordinated-potential-fac-20261109``,
``coupled-five-knots-direct-{patches,ribbons}-20261109``,
``coupled-five-knots-lower-work-k{128,192}-20261109``,
``coupled-five-knots-work-dual-20261109`` and
``coupled-five-knots-hodge-audit-20261109``.
The focused suite has 269 passes in
``local-curl-confirmation-tests-final-20261109.xml``.

``lower_curl_isolation.py`` is the preceding fixed-current discriminator.
It rebuilds all lower-potential work from physical fields while
holding FACs, sheets and upper coefficients fixed. Rebuilding in the
unchanged space barely changes the worst ribbon (-18.0512 to
-18.0298 mV). Adding three/five closed-region potential knots changes
it to +3.5306/+2.8874 mV; the maximum lower-loop magnitude falls from
8.6399 to 3.7526/2.0313 mV. The finer work-integration control agrees
to a few nanovolts. Knot-split analytic path corrections agree under
order doubling, with current outflow below 2.5e-14 A.

This identifies an important potential-resolution limitation, not
a completed fix: **these are fixed-current diagnostics, not coupled
equilibria**, and both residual loops and the FAC-test equations
are tested by the subsequent coordinated coupled solves above.
No dynamic or energy claim follows. The reports are ``lower-curl-isolation-q6-20261109``,
``lower-curl-isolation-q8-20261109``,
``lower-curl-isolation-path-control-20261109`` and
``lower-curl-isolation-five-knots-20261109``. The focused suite now
has 264 passes in ``lower-curl-isolation-tests-20261109.xml``.

``steady_closure_check.py`` is the current fixed-state discriminator.
It measures the whole-sphere electric Hodge parts independently and
compares their ribbon integrals against saved direct-Green fields.
The corrected 936-coordinate state's worst closed ribbon is principally
a conjugate scalar-potential mismatch: +3.384358 V from the gradient
part and -0.301710 V from the circulating part, versus +3.082666 V
directly. Their sum differs by only -18.1 microvolts in the refined
observer. The largest flux-weighted voltage mode is longitude order 7,
outside this trial's order-6 FAC space. See
``lower-hodge-closure-refined-20261109``; this does not by itself
explain the older P15 state or establish model validity.

``steady_work.py --longitude-orders 6 8 10 12`` therefore refines all
longitude spaces together, with one complete assembled form and exact
restriction to smaller trials. It keeps the source inverse and work
quadrature identical while changing physical longitude resolution.
``complete-work-longitude-m12-20261109`` and its ``-m6/-m8/-m10``
controls are completed steady solves, not dynamic trajectories.
Their independent fixed-path maxima fall with order 6/8/10/12:
closed ribbons 3.083/1.190/0.391/0.249 V, cap ribbons
3.350/1.024/0.438/0.292 V, and lower loops
0.515/0.227/0.164/0.063 V. The signed results and sampled fields are
in ``coupled-longitude-paths-20261109``. This demonstrates a reducible
longitude error in the small controlled trial, not full convergence.

The older P15 discrepancy is different. Its independent Hodge split
(``original-p15-hodge-closure-20261109``) gives -0.1671 mV from the
gradient field and -17.9267 mV from the circulating field on the
original -18.0512 mV ribbon, with a 0.0426 mV reconstruction difference.
The signed-edge ``original-p15-hodge-bands-20261109`` control locates
-18.1026 mV inside its retained streamfunction longitude orders and
only +0.1759 mV above them.
The target there is the lower surface-curl equation and its potential
test space/work, not another FAC-only or longitude-only refinement.
Do not transfer the small-trial explanation to this older state.
The focused suite has 262 passes in
``coupled-longitude-tests-20261109.xml`` (eight known XML warnings).

The latest fixed-trial isolation identifies **logarithmic source-RHS
quadrature** as the dominant manufactured lower-inverse error, not
outer work quadrature. ``lower_work_convergence.py`` varies these
independently, retaining the physical trial and independent Green-field
forcing. ``circuit_sheet_work.lower_source_rule`` now uses exact
logarithmic product weights on the last closed panel, at the same Gauss
nodes. The adjoint work uses the identical weights. No physical source,
equation, endpoint or number of quadrature points is changed.

This reduces logarithmic-FAC recovery error from 4.07568% to 0.0180271%
at the same inverse size and sampling. Afterward, source orders 10 and
24 agree at 0.0179964%; further inverse-space refinement has only a
small effect. The independent reports are
``lower-work-isolation-20261109``,
``lower-inverse-quadrature-isolation-20261109`` and
``lower-log-product-20261109``. The focused suite has **260 passes**,
recorded in ``log-source-quadrature-tests-20261109.xml`` (eight known
XML warnings).

**This does not fix the original ribbon discrepancy.** Full corrected
lower-work re-solves at 936 physical coordinates change the worst
closed ribbon from 3.082204 to 3.082615 V; inverse refinement gives
3.082666 V, not convergence. Independent Green observation is recorded
in ``lower-log-product-ribbons-20261109``. The old P15 state's fresh
12:24 check still gives -18.0512233 mV on the original worst ribbon
(``original-p15-ribbons-after-log-fix-20261109``). Its logarithmic
columns used direct Green fields, so they are not corrected by this
Poisson-RHS change. No new dynamic history or energy assembly follows
from this result.

``lower-log-product-L3-20261109`` contains valid corrected original
equilibria, but its auxiliary manufactured columns used historical
finite-inverse forcing; those recovery errors must not be presented
as independent physical accuracy. Its README preserves this distinction.
The driver now rejects such forcing for the manufactured comparison.
The remaining target is coupled current/potential approximation and
local closure, with inherited-work error still separate in the old
P15 state. Full validation remains incomplete.

``manufactured_steady.py`` constructs steady forcing from known boundary
fields, never ``-D @ x_exact``. A represented state with all source
families is recovered to roundoff for zero electric scalar; a nonzero
mapped scalar tests the combined endpoint-current work identity. A
separate analytic geographic target converges at 6.03/2.01/0.593% in
the 192/460/936 spaces, close to the best available representation error.
This is evidence separating approximation from contradictory equations,
not acceptance of the original forcing or a dynamic IGRF solution.
Independent Green paths and the separate direct-Green forcing control
are preserved. ``geographic_potential_check.py`` tests adding one exact
smooth mode to the original problem without changing its physics.
That control improves lower loops but worsens the closed/cap ribbons;
the added mode is not adopted as a fix. The refined independent Green
forcing control reduces recovery error from 0.161% to 0.000503%.
The finest manufactured loop/ribbon checks are below 0.24 microvolts.
The fixed-trial lower/upper split further isolates a lower numerical
current/work error: logarithmic-FAC amplitude error falls from 4.076%
to 0.3522% with lower refinement, but does not improve with upper
refinement. See ``manufactured-L1-boundary-isolation-20261109``.
This separates a numerical contributor; it does not finish original
forcing, source-trace, volume-energy or dynamic validation.
Eleven new independent contracts bring the focused suite to 255 passes,
recorded in ``manufactured-final-interface-tests-20261109.xml``
(eight known XML warnings).
See the validation page for formulas, units, scope and numerical results.
The ``manufactured-L1-green-initial-units`` pair is rejected development
evidence, not a validation result; subsequent reports correct the scalar
voltage conversion and have independent unit/line-integral tests.

The active isolation study is ``steady_work.py``: rebuild every lower
and upper work block from fields, then solve nested 192/460/936-state
trials at two integration rules. No old D, energy or trajectory is
inherited. All six solves have finished. An all-column source-adjoint
audit of the first complete operator agrees to ``2.44e-15`` in scaled
entries; this is a discrete assembly check, not continuum acceptance.
The independent complete direct-Green assembly and the fixed-path
``steady_work_checks.py`` comparisons distinguish inverse/integration
errors from physical-space errors. Both scripts record their exact
inputs and retain signed results. Batched observations embed nested
states exactly; they neither fit nor smooth fields. The fixed paths
have width pi/24. See the validation page for the physical resolution
table and remaining qualifications. The focused suite records 244
passes in ``complete-work-tests-final-20261109.xml``.

All fixed-path observations have now finished at perimeter/source
rules 8:16 and 12:24. Maximum closed-ribbon defects of the fine-work
192/460/936-coordinate solutions are 20.546/3.066/3.082 V; cap defects
are 22.556/2.846/3.350 V. Observer changes are below 1.11 microvolts.
A third full work refinement changes the last original closed edge
by 0.431 mV, not enough to explain its 3.08 V defect. The spatial
sequence has **not** demonstrated convergence. These are deliberately
small complete trials, not the older P15 state or a dynamic history.

The full direct-Green reference also finished. Its largest matrix
discrepancy is analytically isolated as coarse native-potential work
quadrature: refining that block alone reduces the scaled difference
from 0.0231 to 6.89e-8, without a current inverse. Do not mistake the
coarse Green reference for an exact operator. The durable decision
record is ``complete-work-summary-20261109.json``. The next useful
discriminator is representation/weak-form compatibility, not another
unqualified quadrature or energy rebuild.

The preceding controlled re-solves use ``closed_potential_refinement.py``:
one additional closed spline knot on each leg, retaining every old
potential, FAC, sheet and interface trace. Both added-work resolutions
have completed. On the original worst ribbon, direct Green integration
changes -18.05122 mV to -17.59258 / -17.59156 mV. This small improvement
does not fix the discrepancy. No new energy or trajectory is implied.

Both broader patch/ribbon checks are also complete, but use narrower
paths (longitude width pi/32, not the original pi/24). Compare these
coarse/fine reports with each other, not their absolute maxima against
the old wider-patch maxima. ``steady_patch_checks.py`` now requires
``--longitude-width`` explicitly; keep that physical scale fixed while
changing representation or integration resolution.

``sheet_source_work.py`` computes current-test work by the Poisson
adjoint identity, pairing physical FAC/line sources with the electric
Hodge scalars. This avoids a large unit-current field table while
retaining both Hall directions and all transmission terms. Its source
quadrature is shared with ``circuit_sheet_work.py``. Old work entries
are unchanged, so the extension does not repair their measured bias.
The coarse/fine solves and preparation checkpoints are
``closed-p15-potential-knot-{coarse,fine}-20261109``. The focused
reciprocity, gauge and scalar/gradient tests record 181 passes in
``closed-source-adjoint-tests-20261109.xml``.

The same module's CLI independently audits every closed-current work
equation, now including the logarithmic family. Its saved tested rows
can be passed to ``closed_work_response.py``; use
``--split-current-families`` to separate their coupled sensitivities.
Neither small normalized work nor a sensitivity correction is an
acceptance criterion or a replacement for a reassembled equilibrium.
The completed regular/logarithmic split predicts -12.39917/+4.27722 mV
on the original worst ribbon, a net worsening. These opposing effects
require coupled work consistency, not removal of a source family.
The ``256:80:320:8`` control has finished; the logarithmic work changes
less but has not yet stabilized under inverse refinement. The matched
degree-192/256 physical sensitivity comparison is complete: net
changes are -8.12194 / -5.59344 mV, differing by 2.5285 mV. These are
not converged corrections or reassembled equilibria. No dynamic solve is
queued from these still-inadequate equilibria. The final focused suite
records 239 passing tests in ``closed-source-adjoint-final-20261109.xml``.

The latest completed trajectory is
``regional-current-gram-20261107-l256-history.npz``, SHA256
``03c9e0f5c852749e4737a23162b50735e994d8a5c176f495ca068ad6da03bdc1``.
Its retained-current residual improves to -0.30015/-0.25620 mV at
5/20 s, but both physical ribbon halves worsen: the farther half is
-1.20093/-0.77618 mV and the nearer +3.46620/+2.62825 mV. Direct-source
lower-patch errors remain essentially unchanged, including a 2.74 mV
initial steady circulation defect. Current continuity and integrated
power pass their recorded checks; these do not certify local Faraday.
The recipe has finished, not merely started. Full model validation is
**incomplete**. See the validation page's current summary for exact
observer qualifications and the same-history comparisons.

``steady-lower-isolation-20261108.py`` isolates the lower-potential
space at fixed upper space using the saved larger work form. It first
recovers the original matrix and physical coordinates exactly, then
re-solves lower degrees 24/28/32. The completed independent comparison
reduces the maximum lower circulation from 2.74349 to 0.68020 mV, but
the maximum closed-ribbon defect stays near 1 mV. Enlarging the upper
space improves the upper/cap checks, not this closed-ribbon limit.
All FACs and sheets remain. No energy or trajectory is changed.

``closed_degree_comparison.py`` next tests closed FAC degrees 7/11/15
with both potential spaces fixed. Prepared surface-Poisson currents
use two resolutions, with retained-mode and off-grid Green controls
in ``closed_source_check.py``. The existing spatial checker observes
the coupled states using direct Green currents. This is an isolated
steady representation study, not a changed physical closure or a new
dynamic acceptance claim.

That comparison is complete and fails lower/closed-ribbon convergence:
P7/P11/P15 give maximum closed-ribbon defects 0.971/3.031/18.051 mV
with the fine added-current source inverse. No dynamics are built from
the P15 trial. ``closed_work_check.py`` now separates exact assembly
reproduction, independent full-state source reconstruction and work
quadrature on that fixed state. Refined work rules split at every
source-inverse and native-potential knot. Original-node agreement alone
does not validate the physical integral.

``closed_source_check.py --work-checks ... --spatial-check ...`` compares
these full-state source inverses with saved direct-Green paths. Their
worst ribbon converges toward the same erroneous value. The script's
``--sources`` mode remains the independent unit-current comparison.
``closed_work_response.py`` propagates measured row errors through the
unchanged coupled system to measure their physical effect. It is a
sensitivity diagnostic, not an accepted corrected equilibrium; untested
rows and the full operator perturbation remain outside that estimate.

The preceding degree-192 nested-trial and observer controls are collected
in ``regional-current-gram-20261106-r64-l192-convergence-20261107.json``.

In the earlier nested-trial comparison, both physical ribbon halves
were checked at 5 and 20 s. The farther half improved strongly with
closed FAC degree; the nearer half retained a millivolt-scale defect.
That older result is not the latest P15 steady comparison above.
Full model validation is **incomplete**.
Small assembled ODE or energy residuals do not independently certify the
physical fields. This cleanup changes neither that conclusion nor the
saved fields, energy forms, work forms or trajectories.

The subsequent ``poloidal_source_integral.py`` experiment checks
continuous current kernels through coincident source cells. It does
not yet assemble or replace the magnetic-energy matrix. Its fixed-point
reports and remaining limitations are described in the current
validation page. In particular, the first
``coincident-current-probe-20261107-a135.json`` double-converted the
reference's units and is a rejected diagnostic, not evidence about
the model. Later reports retain explicit source snapshots and units.

The newer ``retained-energy-summary-20261107.json`` separates the
original test's current-energy tail by source family. The separating
sheets dominate that tail. A distinct retained sheet test has a
cutoff-free self-pairing and sheet-rate check; even degree 384 misses
approximately 5.06/4.00 mV of that rate pairing at 5/20 s. These are
selected energy checks, not a corrected evolution or full validation.

``closed-sheet-energy-summary-20261107.json`` tracks the subsequent
volume--sheet controls. Source-only refinement did not converge their
reciprocal integrals. Crossed image-only rules locate a large error in
the outer closed-volume integration: its apex coordinate resolved only
one of two square-root endpoints. The active two-endpoint rule resolves
the image contribution at moderate orders without changing the current
or geometry. Free-field integration remains a separate control; none
of these diagnostic results has been installed in the energy matrix.
The free-field source-cell checks identify thin-strip integration error.
The complete graded source-24/source-32 rules now differ by only
4.80/4.27 microvolts at 5/20 s; outer refinement with the same partition
changes it by 0.427/0.293 microvolts. These are successive changes, not a
rigorous error bound or a corrected Faraday trajectory.
Source order 40 changes the forward value by a further
0.337/0.167 microvolts. The refined reciprocal calculation agrees within
3.514 microvolts; its own larger, nonmonotone rule changes still prevent
treating that agreement as a rigorous uncertainty bound.

The completed finite-cutoff energy refinement is band 193--256,
on all 1588 existing current coordinates and their mutual terms. The
contracted preflight agrees with the independent closed-test observer
within 0.00002 microvolts. ``poloidal_band_check.py`` now also checks
the retained sheet test with all three rate families; both older bands
pass this stronger check. ``regional-current-gram-20261107-run.sh``
requires the new completed band and a passing check before re-solving.
Its same-history diagnostics include direct lower-source fluxes, both
physical ribbon halves, retained-current work, upper checks and power.
All recipe stages finished; the residuals above prevent full acceptance.

Where the calculations live
---------------------------

Follow the governing sequence rather than the chronological filenames:

* **Physical fields:** ``sources.py`` constructs balanced FAC/sheet
  coordinates and their scalar sources, evaluates boundary currents and
  electric loads (``boundary_values``), and transports
  :math:`j_r=\alpha B_r` (``radial_current``). The same functions serve
  steady and time-dependent diagnostics; they are not defined by a test.
* **Persisted definitions:** ``magnetic_fields.py`` separates field maps
  and traces from an experiment's solution and loads. Its readers verify
  artifact identity at the file boundary.
* **Magnetic work:** ``weak_potential_energy.py``,
  ``potential_source_energy.py``, ``potential_current_energy.py`` and
  ``volume_current_pairing.py`` assemble distinct physical contributions.
  ``source_pairing.py`` holds shared source kernels and quadratures.
  ``source_completed_energy.py`` combines explicit component forms,
  retaining cross terms.
* **Evolution:** ``nested_ribbon_histories.py`` restricts both test and
  trial axes, solves each equilibrium and evolves each spatial trial.
  It does not just truncate a previously evolved trajectory.
* **Independent boundary checks:** ``steady_check.py`` checks local
  steady equations; ``dynamic_patch_checks.py`` and
  ``dynamic_upper_checks.py`` check evolving boundaries. Field
  evaluation is shared, but the diagnostic equations remain explicit.
* **Independent ribbons:** ``closed_ribbon_observer.py``,
  ``toroidal_ribbon_flux.py`` and ``poloidal_ribbon_flux.py`` evaluate
  physical loop terms. ``nested_ribbon_balance.py`` applies them to
  saved states and rates. ``ribbon_potential_check.py`` holds the
  trajectory fixed while refining lower-potential integration.
  ``poloidal_source_integral.py`` independently tests source-cell
  integration of the poloidal kernel, including its equal-radius kink;
  it is not another ribbon balance or evolution path.
* **Independent work and energy:** ``dynamic_potential_pairing.py``,
  ``dynamic_current_flux.py`` and ``dynamic_faraday_balance.py`` keep
  selected-test magnetic and electric terms separate.
  ``dynamic_boundary_power.py`` and ``dynamic_volume_energy.py`` check
  power and energy on an identified history. Shared forms must still
  be distinguished from genuinely independent integrations.
  ``retained_current_energy.py`` keeps each current source family's
  work against two retained tests, using explicit harmonic/radial
  refinement. ``sheet_current_energy.py`` supplies the separate
  cutoff-free sheet self/cross integral. Its counterpart is the
  same poloidal current sector, not the full model's total energy.
  ``closed_sheet_energy.py`` adds reciprocal source integrals for
  the original regular closed-volume test against separating-sheet
  rates. Its native-apex quadrature changes no trial coordinates.
  The source diagnostics share ``periodic_current_elements``
  in ``poloidal_source_integral.py``. It synthesizes the existing
  Fourier geometry and regular closed/sheet current on shifted rings;
  the original general point evaluator remains an independent control.
  ``tube_direction_modes`` shares exact polynomial contractions with
  ``tube_curve``; this optimization does not refit the traced geometry.
  ``--reverse`` switches the independently integrated source/observer
  roles, not the physical orientation or sign of either current.
  ``--image-rule DEGREE OUTER LONGITUDE`` uses separable solid-harmonic
  moments and crosses the volume/sheet quadratures independently.
  ``--free-rule OUTER LONGITUDE SOURCE`` omits the expensive pairwise
  image evaluation, not the physical image contribution; that must be
  added separately. ``--rule`` retains the complete pair-kernel control.
  ``--slice ANGLE FRACTION LONGITUDES SOURCE IMAGE`` exposes ring work
  before outer integration, including its source-cell decomposition.
  Those work densities are not the complete energy or Faraday residual.
  The forward volume/sheet check uses ``sheet_source_rule``: square
  near-source corners and geometrically widening longitude panels
  resolve thin strips without deleting or softening any source.
  It is a diagnostic, not an installed energy-matrix correction.

Shared numerical functions now live in ``experiments/igrf/``:
boundary geometry and traces, scalar sources, spectral and toroidal
energy, and independent boundary/energy identities. Import from the
owning module; there are no compatibility wrappers or new state classes.
Active calculations no longer add the older audit directory to
``sys.path`` to obtain these functions.

The older audit commands remain substantive historical controls, not
the owners of these shared calculations. Lower-level functions in
``scripts/tools/check_igrf_*.py`` are still **live dependencies**.
Consolidating those and the remaining direct-source commands is unfinished;
do not remove them or a dated directory based on its name.

Running checks
--------------

Run from the repository root with ``PYTHONPATH=.:src:../kompe/src`` and
the environment that provides the experiment's numerical dependencies.
``ducc0`` is needed for harmonic source calculations. This experiment
does not install packages or choose a different numerical backend.

When using Python workers, set native threading before starting Python::

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1

The standalone volume-current and dynamic weak-work checks now enforce
the same restriction as boundary power and the full current assembly.
``check_blas_concurrency.py`` preserves the independent reproducer for
the measured concurrent-product corruption. This is an environment
constraint, not a physical regularization or an inner-kernel fallback.

The lower-potential moment command takes three explicit inputs:
``--history``, ``--fields`` and ``--columns``. It no longer derives them
from an old ``--weak-report``. The original adapter is preserved in the
source archive below, not retained as another current interface.

For ribbon checks use either ``--history`` for one trajectory or
``--histories`` for nested trials. Both require explicit ``--time`` and
``--longitudes``. Times must be saved samples; the observer does not
interpolate. Longitudes are field-line apex longitudes in radians and
are never inferred from time. For example, append::

    --time 5 20 --longitudes 0.7 4.6 --split-apex-at 1.45625

Every trial/time pair is contracted into a shared field batch before
integrating source geometry. ``--refined`` changes observer quadrature,
not the physical trial. ``--relative-order`` selects the
observation-relative potential integral. Keep both ribbon halves and
their signed sum; cancellation in the whole loop is not convergence of
each half. A ``ribbon_potential_check.py`` report is finished only when
``complete`` is true.

``continue_source_completion.py`` remains an explicit benchmark recipe,
not a general workflow framework. Inspect ``--dry-run`` first. It uses
fixed artifact names and selected scalar tests; ``--full-checks`` adds
off-test checks but does not assert full physical acceptance. Reusing a
recipe is not permission to overwrite evidence or bypass checkpoint
source signatures.

Frozen evidence and cleanup
---------------------------

The 7 November cleanup:

* moved boundary field equations from the diagnostic command into
  ``sources.py``, without changing their arithmetic;
* removed the temporary weak-report input adapter and its duplicate
  test parametrization;
* enforced native-thread settings at two missing CLI boundaries;
* removed time-specific ribbon sampling choices and shared integration
  across requested trial/time pairs;
* separated this implementation guide from the chronological record;
* extracted 40 shared functions from seven historical scripts into six
  scientific modules in ``experiments/igrf/``, preserving their bodies;
* moved the cohesive steady-voltage reference into
  ``experiments/igrf/steady_voltage.py``; its nine numerical functions
  and substantive CLI remain together;
* updated imports, test ownership and new-run source fingerprints;
* archived and removed ``green_probe_check.py`` and
  ``lower_source_interpolation.py`` from the older audit. They rebuilt
  incompatible source conventions and rejected the current scalar inputs.
  Their two rejection-only tests were removed with the obsolete commands.

No numerical result, trajectory, matrix, source snapshot or independent
current scientific check was deleted. Historical reproduction remains tied to
the original implementation, not to today's source hashes:

* ``implementation_2026-11-07.rst`` preserves the previous guide,
  including detailed controls and commands.
* ``implementation-before-cleanup-20261107.tar.gz`` preserves the
  pre-cleanup experimental Python files, their historical helper files,
  IGRF tool scripts and tests. Archive SHA256:
  ``4167085b9a04e9c4dacd3e9ccd24359a7ecaf032c60b5447b01672d8d6dbeb8a``.
  Restore it in a separate checkout when replaying old commands; do not
  extract it over ongoing work.
* Earlier snapshots and detailed laboratory records are indexed by
  ``docs/source/igrf_validation_controls.rst``. Their words "running"
  and "current" describe their own dates, not today's status.
* ``implementation-before-library-cleanup-20261107.tar.gz`` preserves
  the implementation immediately before the shared-function extraction,
  including both deleted commands and their tests. Archive SHA256:
  ``529cbf1883b95577d91a94b3ff150b6c7cddca8942a0c395eec28b37c9061d89``.

Fresh checks use fresh outputs and record the actual implementation.
The archive preserves old interfaces; it is not a compatibility layer
on the active numerical path.

First-pass verification: all 1467 IGRF and manufactured-singularity tests
passed on the NumPy/fallback path; 47 affected CLI imports, Ruff and the
Sphinx documentation check also passed. The complete test receipt is
``cleanup-igrf-suite-20261107.xml``. The moved boundary functions retain
identical arithmetic, and the corrected trajectory retains the SHA256
above. These checks validate the cleanup, not full physical acceptance.

Shared-function extraction verification: all 1465 retained IGRF and
manufactured-singularity tests passed on the NumPy/fallback path in
628.71 seconds. Its receipt is ``library-cleanup-igrf-suite-20261107.xml``.
All 49 relocated numerical function bodies are AST-identical to the
source archive after canonicalizing imports, and the trajectory SHA256
is unchanged. All 132 active command modules import without the
historical directory on the search path. The seven retained historical
command entrypoints and the relocated steady-voltage CLI also import
successfully. Ruff, formatting and the warning-as-error Sphinx check
pass. No retained scientific test lost assertions; the count decreases
only by the two obsolete-command rejection tests described above.
